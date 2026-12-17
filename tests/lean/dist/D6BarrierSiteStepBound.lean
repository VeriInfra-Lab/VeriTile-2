import bench.dist.moe.allgather_group_gemm.Proofs.BarrierSiteStepBound
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 barrier-site run-length step bounds (#1967 / #1786 / #1446)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.BarrierSiteStepBound`.
Closed client checks covering:

1. `barrier_and_raw_symbolic_grid_instance`: unconditional `cs.length ≤ 5 * gridSize` bound on
   both `barrierLaunch` and `rawFrontendLaunch` for arbitrary `gridSize` and initial state `σ₀`
   (`#print_trust_assumptions`: `none`).
2. `barrier_step_bound_valState_instance`: non-vacuous concrete instantiation on `valState`
   (`gridSize = 2`, `nbm = 2`, `nbn = 1`, `ntp = 2`) for `barrierLaunch` — upper bound `≤ 10`,
   exact equality `= 10` on every completed run, existence of a completed run attaining `10`, and
   formal refutation of `cs.length ≤ 9` (`#print_trust_assumptions`: `none`).
3. `raw_frontend_step_bound_valState_instance`: the matching non-vacuous concrete instantiation
   for `rawFrontendLaunch : Launch Cursor` (`#print_trust_assumptions`: `none`).
4. `barrier_and_raw_sharpness_instance`: direct invocation of `barrierLaunch_step_bound_sharp`
   and `rawFrontendLaunch_step_bound_sharp` (`#print_trust_assumptions`: `none`). -/

namespace VeriTile.Tests.Dist.D6BarrierSiteStepBound

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer

/-- Unconditional `5 * gridSize` step bound on both `barrierLaunch` and `rawFrontendLaunch` for
an arbitrary symbolic `gridSize` and initial state `σ₀`. -/
theorem barrier_and_raw_symbolic_grid_instance
    (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState) :
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 rank gridSize
      symm reach w
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 rank gridSize
      symm reach w
    (∀ cs f, Run lB (lB.initial σ₀) cs f → cs.length ≤ 5 * gridSize) ∧
    (∀ cs f, Run lR (lR.initial σ₀) cs f → cs.length ≤ 5 * gridSize) := by
  intro lB lR
  exact ⟨fun cs f hrun => barrierLaunch_run_length_le ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
      tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 rank gridSize symm reach w σ₀ hrun,
    fun cs f hrun => rawFrontendLaunch_run_length_le ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
      tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 rank gridSize symm reach w σ₀ hrun⟩

private theorem valState_client_premises :
    HostLaunch fixture 1 1 1 1 1 ∧
    LaunchBuffers ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR ∧
    (∀ p < 2 * ((1 + 1 - 1) / 1),
      ((DistState.single valState).view (gridAgent 0 p)).numPids 0 = 2 * ((1 + 1 - 1) / 1)) ∧
    tbl ((DistState.single valState).view (gridAgent 0 0)) ntilesR 0 = 2 ∧
    RoutingTables fixture.M 1 2 2
      (tbl ((DistState.single valState).view (gridAgent 0 0)) tiledR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) sortedR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) expertsR) (fun _ => 0) := by
  have hv : ∀ p, ((DistState.single valState).view (gridAgent 0 p)).mem = valState.mem :=
    view_single_mem valState
  have htbl : tbl ((DistState.single valState).view (gridAgent 0 0)) = tbl valState :=
    tbl_congr (hv 0)
  have hs : tbl valState sortedR = tbl tileState sortedR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have ht : tbl valState tiledR = tbl tileState tiledR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have he : tbl valState expertsR = tbl tileState expertsR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  refine ⟨⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩,
    ⟨by
      intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩,
    fun _ _ => rfl,
    by rw [htbl, tbl_valState (by decide) (by decide), tbl_gridState,
      if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)],
    by rw [htbl, hs, ht, he]; exact tileState_routing⟩

/-- Non-vacuous concrete `barrierLaunch` step-bound, exactness, attainment, and `bound - 1`
refutation on `valState` (`gridSize = 2`, exact length `10 = 5 * 2`, refutes `≤ 9`). -/
theorem barrier_step_bound_valState_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → cs.length ≤ 10) ∧
    (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → Complete f → cs.length = 10) ∧
    (∃ cs f, Run lB (lB.initial (DistState.single valState)) cs f ∧ Complete f ∧ cs.length = 10) ∧
    ¬ (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → cs.length ≤ 9) := by
  intro lB
  obtain ⟨hhost, hbufs, hgrid, hntp, hroute⟩ := valState_client_premises
  have hplain := hbufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨-, -, pc_plain, -, -, -, pn_plain⟩ := hplain
  have hout := hbufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨-, -, -, -, -, cn⟩ := hout
  have hex := barrierLaunch_exists_complete_exact (DistState.single valState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2 (fun _ => 0) symm reach w hhost hbufs hgrid hntp hroute
  refine ⟨fun cs f hrun => barrierLaunch_run_length_le ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
      tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w (DistState.single valState) hrun,
    fun cs f hrun hdone => ?_, ?_, ?_⟩
  · have h := (barrierLaunch_exact_steps ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR
      ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 2 2 symm reach w (DistState.single valState)
      hhost.posN hhost.posBN hhost.posG pc_plain pn_plain cn hgrid hntp hrun).2 hdone
    simpa using h
  · obtain ⟨cs, f, hrun, hdone, hlen⟩ := hex
    exact ⟨cs, f, hrun, hdone, by simpa using hlen⟩
  · intro htight
    obtain ⟨cs, f, hrun, -, hlen⟩ := hex
    have hle := htight cs f hrun
    omega

/-- Non-vacuous concrete `rawFrontendLaunch` step-bound, exactness, attainment, and `bound - 1`
refutation on `valState` (`gridSize = 2`, exact length `10 = 5 * 2`, refutes `≤ 9`). -/
theorem raw_frontend_step_bound_valState_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → cs.length ≤ 10) ∧
    (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → Complete f → cs.length = 10) ∧
    (∃ cs f, Run lR (lR.initial (DistState.single valState)) cs f ∧ Complete f ∧ cs.length = 10) ∧
    ¬ (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → cs.length ≤ 9) := by
  intro lR
  obtain ⟨hhost, hbufs, hgrid, hntp, hroute⟩ := valState_client_premises
  have hplain := hbufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨-, -, pc_plain, -, -, -, pn_plain⟩ := hplain
  have hout := hbufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨-, -, -, -, -, cn⟩ := hout
  have hex := rawFrontendLaunch_exists_complete_exact (DistState.single valState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2 (fun _ => 0) symm reach w hhost hbufs hgrid hntp hroute
  refine ⟨fun cs f hrun => rawFrontendLaunch_run_length_le ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
      tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w (DistState.single valState) hrun,
    fun cs f hrun hdone => ?_, ?_, ?_⟩
  · have h := (rawFrontendLaunch_exact_steps ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR
      ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 2 2 symm reach w (DistState.single valState)
      hhost.posN hhost.posBN hhost.posG pc_plain pn_plain cn hgrid hntp hrun).2 hdone
    simpa using h
  · obtain ⟨cs, f, hrun, hdone, hlen⟩ := hex
    exact ⟨cs, f, hrun, hdone, by simpa using hlen⟩
  · intro htight
    obtain ⟨cs, f, hrun, -, hlen⟩ := hex
    have hle := htight cs f hrun
    omega

/-- Direct public invocation of `barrierLaunch_step_bound_sharp` and
`rawFrontendLaunch_step_bound_sharp` on `valState` (`gridSize = 2`). -/
theorem barrier_and_raw_sharpness_instance
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    ((∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2) ∧
      (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → Complete f → cs.length = 5 * 2) ∧
      (∃ cs f, Run lB (lB.initial (DistState.single valState)) cs f ∧ Complete f ∧ cs.length = 5 * 2) ∧
      ¬ (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2 - 1)) ∧
    ((∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2) ∧
      (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → Complete f → cs.length = 5 * 2) ∧
      (∃ cs f, Run lR (lR.initial (DistState.single valState)) cs f ∧ Complete f ∧ cs.length = 5 * 2) ∧
      ¬ (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2 - 1)) :=
  ⟨barrierLaunch_step_bound_sharp symm reach w, rawFrontendLaunch_step_bound_sharp symm reach w⟩

#axiomsClean barrier_and_raw_symbolic_grid_instance
#axiomsClean barrier_step_bound_valState_instance
#axiomsClean raw_frontend_step_bound_valState_instance
#axiomsClean barrier_and_raw_sharpness_instance

/--
info: Trust assumptions used by barrier_and_raw_symbolic_grid_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions barrier_and_raw_symbolic_grid_instance

/--
info: Trust assumptions used by barrier_step_bound_valState_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions barrier_step_bound_valState_instance

/--
info: Trust assumptions used by raw_frontend_step_bound_valState_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions raw_frontend_step_bound_valState_instance

/--
info: Trust assumptions used by barrier_and_raw_sharpness_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions barrier_and_raw_sharpness_instance

end VeriTile.Tests.Dist.D6BarrierSiteStepBound
