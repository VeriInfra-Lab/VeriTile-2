import VeriTile.Staging.Equiv.CrossFrontendSegments
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #247 (V2.2) public client exercising the frozen V2.1 cross-frontend
interface (`VeriTile.Staging.Equiv.CrossFrontendSpec`: `FrontendSemantics`,
`Projection`, `CrossFrontendEquiv`, `crossFrontend_of_sameAlg`) and the V-1
segment/distributed extensions (`VeriTile.Staging.Equiv.CrossFrontendSegments`:
`crossFrontend_of_segmentAgree`, `DistCrossFrontendEquiv`,
`distCrossFrontend_of_sameSegments`, `distCrossFrontend_of_segmentAgree`) on
private Triton (`triton { ... }` `ComputeKernel`) and TileLang (`tilelang { ... }`
`TileLang.Program`) adapters over kernels proved in `VeriTile.Equiv.CrossFrontend`.

**Adequacy boundary:** Every adapter below defines its source semantics by its
lowering (adequacy by construction), so these theorems compare lowered kernels
and launches only; no source-level semantics independent of lowering and no TIR
or source correspondence is claimed.

**FP and rule-table boundary:** `CrossFrontendEquiv` has no rule-table parameter
and compares `MemCell`s under one `RoundingModel`. The positive
`reductionOrder_crossFrontend_triv_all` holds under exact real arithmetic
(`RoundingModel.triv`, no IEEE or bitwise claim) with no rule table, while
`reductionOrder_crossFrontend_not_floor` / `_not_universal` separates the two
reduction-order projections using `SixLanes.floorModel` (a non-associative
stand-in rounding the FP32 channel down to the integer grid with the real
channel exact; not IEEE fp32/bf16 rounding). The separate rule-table theorems
`reductionOrder_not_related_without_R` / `reductionOrder_related_with_R` relate
the terms `leftTerm3`/`rightTerm3` and `KernelIO₁` specs
`leftReduceIO`/`rightReduceIO`; the positive holds only given an explicit opaque
`Spec.EvidenceValidated` hypothesis (not displayed by `#print_trust_assumptions`).

Every headline theorem and witness below is audited with `#axiomsClean` and
`#guard_msgs in #print_trust_assumptions` pinning `none`. -/

namespace VeriTile.Tests.Equiv.CrossFrontend
open VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.Triton.FP.Equational
open VeriTile.Equiv.Optimization.Reduction

noncomputable section

/-! ### 1. Private Triton and TileLang `FrontendSemantics` / `Projection` adapters (adequacy by construction) -/

/-- Triton single-block frontend over `ComputeKernel`, with source semantics
defined by lowering through `ComputeKernel.toAlgorithm?` (adequacy by construction;
no source-level semantics independent of lowering). -/
private def tritonSem : FrontendSemantics ComputeKernel where
  inputs p := (p.toAlgorithm?.toOption.map (·.inputs)).getD []
  outputs p := (p.toAlgorithm?.toOption.map (·.outputs)).getD []
  run p R s := p.toAlgorithm?.toOption.bind fun k => execR R k s

/-- Projection from Triton `ComputeKernel` to `AlgKernel` whose source semantics
is defined by its lowering (adequacy by construction). -/
private def tritonProj : Projection tritonSem where
  lower p := p.toAlgorithm?.toOption
  ports p k h := by
    simp [tritonSem, h]
  adequate p k h R s := by
    simp [tritonSem, h]

/-- TileLang single-block frontend over `TileLang.Program`, with source semantics
defined by lowering through `TileLang.Program.lower` (adequacy by construction;
no source-level semantics independent of lowering). -/
private def tilelangSem : FrontendSemantics TileLang.Program where
  inputs p := (p.lower.toOption.map (·.kernel.inputs)).getD []
  outputs p := (p.lower.toOption.map (·.kernel.outputs)).getD []
  run p R s := p.lower.toOption.bind fun lo => execR R lo.kernel s

/-- Projection from TileLang `TileLang.Program` to `AlgKernel` whose source
semantics is defined by its lowering (adequacy by construction). -/
private def tilelangProj : Projection tilelangSem where
  lower p := p.lower.toOption.map (·.kernel)
  ports p k h := by
    cases hlo : p.lower with
    | error e => simp [hlo, Except.toOption] at h
    | ok lo =>
      simp [hlo, Except.toOption] at h
      subst h
      simp [tilelangSem, hlo, Except.toOption]
  adequate p k h R s := by
    cases hlo : p.lower with
    | error e => simp [hlo, Except.toOption] at h
    | ok lo =>
      simp [hlo, Except.toOption] at h
      subst h
      simp [tilelangSem, hlo, Except.toOption]

private theorem tritonProj_copy : tritonProj.lower tritonCopy = some sharedCopyKernel := by
  change tritonCopy.toAlgorithm?.toOption = some sharedCopyKernel
  rw [tritonCopy_lowers]
  rfl

private theorem tilelangProj_copy : tilelangProj.lower tilelangCopy = some sharedCopyKernel := by
  change tilelangCopy.lower.toOption.map (·.kernel) = some sharedCopyKernel
  have h := tilelangCopy_lowers
  cases hlo : tilelangCopy.lower with
  | error e => simp [hlo, Except.map] at h
  | ok lo =>
    simp [hlo, Except.map] at h
    simp [Except.toOption, h]

/-- Positive (same-algorithm, universal): concrete Triton `tritonCopy` and concrete
TileLang `tilelangCopy` lower to the exact same `AlgKernel` (`sharedCopyKernel`)
and satisfy frozen `CrossFrontendEquiv` via `crossFrontend_of_sameAlg` for every
rounding model and block state. -/
theorem triton_tilelang_sameAlg_all (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tritonProj tilelangProj tritonCopy tilelangCopy R s :=
  crossFrontend_of_sameAlg tritonProj tilelangProj tritonProj_copy tilelangProj_copy
    (sharedCopyKernel_execR R s)

/-- Closed zero-premise positive witness exercising frozen `crossFrontend_of_sameAlg`
on `tritonCopy` vs `tilelangCopy` at `copyInitState` (where `X[0] = 42` is copied to `Y[0]`). -/
theorem triton_tilelang_sameAlg_closed :
    CrossFrontendEquiv tritonProj tilelangProj tritonCopy tilelangCopy .triv copyInitState :=
  triton_tilelang_sameAlg_all .triv copyInitState

/-! ### 2. Distinct-but-agreeing sequential segments (`crossFrontend_of_segmentAgree`) -/

private theorem tilelangProj_redundant :
    tilelangProj.lower tilelangRedundantStore = some tilelangRedundantKernel := by
  change tilelangRedundantStore.lower.toOption.map (·.kernel) = some tilelangRedundantKernel
  have h := tilelangRedundantStore_lowers
  cases hlo : tilelangRedundantStore.lower with
  | error e => simp [hlo, Except.map] at h
  | ok lo =>
    simp [hlo, Except.map] at h
    simp [Except.toOption, h]

private theorem tritonProj_single :
    tritonProj.lower tritonSingleStore = some tritonSingleKernel := by
  change tritonSingleStore.toAlgorithm?.toOption = some tritonSingleKernel
  rw [tritonSingleStore_lowers]
  rfl

/-- Positive (distinct segments, universal): concrete TileLang `tilelangRedundantStore`
and concrete Triton `tritonSingleStore` lower to distinct `AlgKernel`s whose middle
segments agree after their shared prefix, satisfying `CrossFrontendEquiv` via
`crossFrontend_of_segmentAgree`. -/
theorem tilelang_triton_segmentAgree_all (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tilelangProj tritonProj tilelangRedundantStore tritonSingleStore R s := by
  apply crossFrontend_of_segmentAgree tilelangProj tritonProj segBaseKernel
    [storeIntY 7] [storeIntY 7] [] []
    tilelangProj_redundant tritonProj_single
    (tilelangRedundantKernel_execR R s)
  intro t hbefore
  exact segmentPair_agree_after_prefix R s t hbefore

/-- Closed zero-premise positive witness exercising `crossFrontend_of_segmentAgree`
on distinct TileLang and Triton programs at `segZeroState`. -/
theorem tilelang_triton_segmentAgree_closed :
    CrossFrontendEquiv tilelangProj tritonProj tilelangRedundantStore tritonSingleStore
      .triv segZeroState :=
  tilelang_triton_segmentAgree_all .triv segZeroState

/-! ### 3. Distributed cross-frontend pairs (`distCrossFrontend_of_sameSegments` & `_of_segmentAgree`) -/

/-- Distributed Triton frontend whose source semantics is defined by lowering
`ComputeKernel` to its one-actor launch at `s0` (adequacy by construction). -/
private def distTritonSem (s0 : BlockState) : DistFrontendSemantics ComputeKernel where
  outputs _ := [outAddrY]
  complete p s mem :=
    match p.toAlgorithm?.toOption with
    | none => False
    | some k =>
      let l := singleLaunch distWrites .triv k s0
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Distributed Triton projection whose source semantics is defined by its
lowering (adequacy by construction). -/
private def distTritonProj (s0 : BlockState) : DistSegmentProjection (P := Unit) (distTritonSem s0) where
  lower p := p.toAlgorithm?.toOption.map fun k => singleLaunch distWrites .triv k s0
  adequate p l hl s mem := by
    cases hk : p.toAlgorithm?.toOption with
    | none => simp [hk] at hl
    | some k =>
      simp [hk] at hl
      subst hl
      simp [distTritonSem, hk]

/-- Distributed TileLang frontend whose source semantics is defined by lowering
`TileLang.Program` to its one-actor launch at `s0` (adequacy by construction). -/
private def distTileLangSem (s0 : BlockState) : DistFrontendSemantics TileLang.Program where
  outputs _ := [outAddrY]
  complete p s mem :=
    match p.lower.toOption with
    | none => False
    | some lo =>
      let l := singleLaunch distWrites .triv lo.kernel s0
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Distributed TileLang projection whose source semantics is defined by its
lowering (adequacy by construction). -/
private def distTileLangProj (s0 : BlockState) :
    DistSegmentProjection (P := Unit) (distTileLangSem s0) where
  lower p := p.lower.toOption.map fun lo => singleLaunch distWrites .triv lo.kernel s0
  adequate p l hl s mem := by
    cases hlo : p.lower.toOption with
    | none => simp [hlo] at hl
    | some lo =>
      simp [hlo] at hl
      subst hl
      simp [distTileLangSem, hlo]

private theorem distTritonProj_copy (s0 : BlockState) :
    (distTritonProj s0).lower tritonCopy = some (singleLaunch distWrites .triv sharedCopyKernel s0) := by
  simp [distTritonProj, tritonCopy_lowers, Except.toOption]

private theorem distTileLangProj_copy (s0 : BlockState) :
    (distTileLangProj s0).lower tilelangCopy = some (singleLaunch distWrites .triv sharedCopyKernel s0) := by
  have h := tilelangCopy_lowers
  cases hlo : tilelangCopy.lower with
  | error e => simp [hlo, Except.map] at h
  | ok lo =>
    simp [hlo, Except.map] at h
    simp [distTileLangProj, hlo, Except.toOption, h]

private theorem distTritonProj_single (s0 : BlockState) :
    (distTritonProj s0).lower tritonSingleStore =
      some (singleLaunch distWrites .triv tritonSingleKernel s0) := by
  simp [distTritonProj, tritonSingleStore_lowers, Except.toOption]

/-- Closed zero-premise distributed positive witness exercising `distCrossFrontend_of_sameSegments`
on `tritonCopy` vs `tilelangCopy` at `singleInitial copyInitState`. -/
theorem triton_tilelang_dist_sameSegments :
    DistCrossFrontendEquiv (distTritonProj copyInitState) (distTileLangProj copyInitState)
      tritonCopy tilelangCopy (singleInitial copyInitState) := by
  obtain ⟨sched, final, hRun, hComp, -⟩ := distCopyLaunch_completes
  have lp : (distTritonProj copyInitState).lower tritonCopy =
      some (replaceSegments (distCopyLaunch .triv copyInitState) (distCopySeg .triv copyInitState)) := by
    rw [replaceSegments_distCopyLaunch]
    exact distTritonProj_copy copyInitState
  have rq : (distTileLangProj copyInitState).lower tilelangCopy =
      some (replaceSegments (distCopyLaunch .triv copyInitState) (distCopySeg .triv copyInitState)) := by
    rw [replaceSegments_distCopyLaunch]
    exact distTileLangProj_copy copyInitState
  exact distCrossFrontend_of_sameSegments (sched := sched)
    (distTritonProj copyInitState) (distTileLangProj copyInitState)
    (distCopyLaunch .triv copyInitState) (distCopySeg .triv copyInitState)
    lp rq rfl (by simpa only [replaceSegments_distCopyLaunch] using hRun) hComp

/-- Closed zero-premise distributed positive witness exercising `distCrossFrontend_of_segmentAgree`
on genuinely distinct TileLang (`tilelangCopy`) and Triton (`tritonSingleStore`) segments
that agree at `singleInitial distInitSeven`. -/
theorem tilelang_triton_dist_segmentAgree :
    DistCrossFrontendEquiv (distTileLangProj distInitSeven) (distTritonProj distInitSeven)
      tilelangCopy tritonSingleStore (singleInitial distInitSeven) := by
  obtain ⟨sched, final, hRun, hComp⟩ := distTileLangLaunch_seven_completes
  have lp : (distTileLangProj distInitSeven).lower tilelangCopy =
      some (replaceSegments (distTileLangLaunch distInitSeven) (distTileLangSeg distInitSeven)) := by
    rw [replaceSegments_distTileLang]
    exact distTileLangProj_copy distInitSeven
  have rq : (distTritonProj distInitSeven).lower tritonSingleStore =
      some (replaceSegments (distTileLangLaunch distInitSeven) (distTritonSeg distInitSeven)) := by
    rw [replaceSegments_distTriton]
    exact distTritonProj_single distInitSeven
  refine distCrossFrontend_of_segmentAgree (sched := sched)
    (distTileLangProj distInitSeven) (distTritonProj distInitSeven)
    (distTileLangLaunch distInitSeven) (distTileLangSeg distInitSeven) (distTritonSeg distInitSeven)
    lp rq rfl (by simpa only [replaceSegments_distTileLang] using hRun) hComp ?_
  intro path c run a pc ready
  have hmem := distTileLangLaunch_ready_initial
    (by simpa only [replaceSegments_distTileLang] using run) ready
  rw [hmem]
  cases pc
  exact distPair_segmentAgrees_at_seven a

/-- Closed zero-premise distributed negative witness: at `singleInitial distInitZero`,
`tilelangCopy` (writing `0`) and `tritonSingleStore` (writing `7`) do NOT satisfy
`DistCrossFrontendEquiv`. -/
theorem tilelang_triton_dist_segmentAgree_negative :
    ¬ DistCrossFrontendEquiv (distTileLangProj distInitZero) (distTritonProj distInitZero)
      tilelangCopy tritonSingleStore (singleInitial distInitZero) := by
  rintro ⟨l₁, l₂, hl, hr, -, -, -, hequiv⟩
  have hL := distTileLangProj_copy distInitZero
  have hR := distTritonProj_single distInitZero
  rw [hL] at hl
  rw [hR] at hr
  cases hl
  cases hr
  exact distPair_not_equiv_at_zero hequiv

/-! ### 4. Required acceptance negative example: reduction order without `R` -/

/-- Left-associated 3-lane rounded reduction frontend `((x₀ + x₁) + x₂)`. -/
private def leftReduceSem : FrontendSemantics Unit where
  inputs _ := ["x"]
  outputs _ := ["y"]
  run _ R s := execR R (roundedReduceKernel leftTree3) s

/-- Right-associated 3-lane rounded reduction frontend `(x₀ + (x₁ + x₂))`. -/
private def rightReduceSem : FrontendSemantics Unit where
  inputs _ := ["x"]
  outputs _ := ["y"]
  run _ R s := execR R (roundedReduceKernel rightTree3) s

private def leftReduceProj : Projection leftReduceSem where
  lower _ := some (roundedReduceKernel leftTree3)
  ports _ _ h := by cases h; exact ⟨rfl, rfl⟩
  adequate _ _ h := by cases h; intros; rfl

private def rightReduceProj : Projection rightReduceSem where
  lower _ := some (roundedReduceKernel rightTree3)
  ports _ _ h := by cases h; exact ⟨rfl, rfl⟩
  adequate _ _ h := by cases h; intros; rfl

private theorem reduceObs_eq :
    (fun (m : RegionName → Nat → MemCell) (i : Fin (leftReduceSem.outputs ()).length) (n : Nat) =>
        m ((leftReduceSem.outputs ()).get i) n) =
      (fun (m : RegionName → Nat → MemCell) (i : Fin 1) (n : Nat) =>
        m (["y"].get i) n) := by
  funext m i n
  fin_cases i
  rfl

/-- Positive under exact real arithmetic (`RoundingModel.triv`, no IEEE or
bitwise claim): the left- and right-associated projections satisfy frozen
`CrossFrontendEquiv` on every `BlockState` with no rule table (`CrossFrontendEquiv`
has no rule-table parameter; separation at this layer is per rounding model). -/
theorem reductionOrder_crossFrontend_triv_all (s : BlockState) :
    CrossFrontendEquiv leftReduceProj rightReduceProj () () .triv s :=
  ⟨roundedReduceKernel leftTree3, roundedReduceKernel rightTree3,
    rfl, rfl, rfl, rfl,
    ⟨_, execR_roundedReduceKernel .triv s leftTree3⟩,
    ⟨_, execR_roundedReduceKernel .triv s rightTree3⟩,
    by rw [reduceObs_eq]; exact reductionOrder_triv_gridEquiv s⟩

/-- Closed zero-premise positive witness under exact real arithmetic
(`RoundingModel.triv`, no IEEE or bitwise claim) at `halves3State`. -/
theorem reductionOrder_crossFrontend_triv :
    CrossFrontendEquiv leftReduceProj rightReduceProj () () .triv halves3State :=
  reductionOrder_crossFrontend_triv_all halves3State

/-- Acceptance negative witness at the operational `CrossFrontendEquiv` layer:
two projections differing only in reduction order (`((x₀ + x₁) + x₂)` vs
`(x₀ + (x₁ + x₂))`) are NOT related by frozen `CrossFrontendEquiv` under
`SixLanes.floorModel`—a non-associative stand-in that rounds the FP32 channel
down to the integer grid while keeping the real channel exact (not IEEE
fp32/bf16 rounding)—at `halves3State` (`x = (0, 1/2, 1/2)`). -/
theorem reductionOrder_crossFrontend_not_floor :
    ¬ CrossFrontendEquiv leftReduceProj rightReduceProj () () SixLanes.floorModel halves3State := by
  rintro ⟨k, l, hl, hr, -, -, -, -, hequiv⟩
  cases hl
  cases hr
  rw [reduceObs_eq] at hequiv
  exact reductionOrder_floor_not_gridEquiv hequiv

/-- Direct universal-negation acceptance form at the `CrossFrontendEquiv` layer:
`leftReduceProj` and `rightReduceProj` are NOT `CrossFrontendEquiv` across all
rounding models `R` and block states `s` (witnessed by `SixLanes.floorModel` at
`halves3State`). -/
theorem reductionOrder_crossFrontend_not_universal :
    ¬ ∀ R s, CrossFrontendEquiv leftReduceProj rightReduceProj () () R s :=
  fun h => reductionOrder_crossFrontend_not_floor (h SixLanes.floorModel halves3State)

/-- Negative witness in the separate structural rule-table layer: under the
empty rule table `[]`, the terms `leftTerm3` / `rightTerm3` are not related by
`TermEq []` and the `KernelIO₁` specs `leftReduceIO` / `rightReduceIO` are not
related by `Spec.Equiv ... []`. (These objects live in the rule-table layer,
separate from `leftReduceProj` / `rightReduceProj`.) -/
theorem reductionOrder_not_related_without_R :
    ¬ TermEq ([] : Spec.Assumptions ComputeStmt) leftTerm3 rightTerm3 ∧
    ¬ Spec.Equiv leftReduceIO rightReduceIO [] :=
  ⟨reductionOrder_not_termEq_without_R, reductionOrder_not_specEquiv_without_R⟩

/-- Positive counterpart in the structural rule-table layer: given validated
evidence for `fp32_add_assoc` (`Spec.EvidenceValidated reportedRule.rule
reportedRule.evidence`, an explicit opaque hypothesis not displayed by
`#print_trust_assumptions`), `R = [reportedRule]` relates `leftTerm3` /
`rightTerm3` in `TermEq` and `leftReduceIO` / `rightReduceIO` in `Spec.Equiv`. -/
theorem reductionOrder_related_with_R
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    TermEq [reportedRule] leftTerm3 rightTerm3 ∧
    Spec.Equiv leftReduceIO rightReduceIO [reportedRule] :=
  ⟨reductionOrder_termEq_with_R evidence, reductionOrder_specEquiv_with_R evidence⟩

/-! ### 5. Axiom and trust-assumption audits -/

#axiomsClean triton_tilelang_sameAlg_all
#axiomsClean triton_tilelang_sameAlg_closed
#axiomsClean tilelang_triton_segmentAgree_all
#axiomsClean tilelang_triton_segmentAgree_closed
#axiomsClean triton_tilelang_dist_sameSegments
#axiomsClean tilelang_triton_dist_segmentAgree
#axiomsClean tilelang_triton_dist_segmentAgree_negative
#axiomsClean reductionOrder_crossFrontend_triv_all
#axiomsClean reductionOrder_crossFrontend_triv
#axiomsClean reductionOrder_crossFrontend_not_floor
#axiomsClean reductionOrder_crossFrontend_not_universal
#axiomsClean reductionOrder_not_related_without_R
#axiomsClean reductionOrder_related_with_R

/--
info: Trust assumptions used by triton_tilelang_sameAlg_all:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_tilelang_sameAlg_all

/--
info: Trust assumptions used by triton_tilelang_sameAlg_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_tilelang_sameAlg_closed

/--
info: Trust assumptions used by tilelang_triton_segmentAgree_all:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_segmentAgree_all

/--
info: Trust assumptions used by tilelang_triton_segmentAgree_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_segmentAgree_closed

/--
info: Trust assumptions used by triton_tilelang_dist_sameSegments:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_tilelang_dist_sameSegments

/--
info: Trust assumptions used by tilelang_triton_dist_segmentAgree:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_dist_segmentAgree

/--
info: Trust assumptions used by tilelang_triton_dist_segmentAgree_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_dist_segmentAgree_negative

/--
info: Trust assumptions used by reductionOrder_crossFrontend_triv_all:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_triv_all

/--
info: Trust assumptions used by reductionOrder_crossFrontend_triv:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_triv

/--
info: Trust assumptions used by reductionOrder_crossFrontend_not_floor:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_not_floor

/--
info: Trust assumptions used by reductionOrder_crossFrontend_not_universal:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_not_universal

/--
info: Trust assumptions used by reductionOrder_not_related_without_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_not_related_without_R

/--
info: Trust assumptions used by reductionOrder_related_with_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_related_with_R

end
end VeriTile.Tests.Equiv.CrossFrontend
