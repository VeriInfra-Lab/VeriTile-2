import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #247 (V2.2) & #2211 public client exercising the frozen V2.1 cross-frontend
interface (`VeriTile.Equiv.CrossFrontendSpec`: `FrontendSemantics`,
`Projection`, `CrossFrontendEquiv`, `crossFrontend_of_sameAlg`), the V-1
segment/distributed extensions (`VeriTile.Equiv.CrossFrontendSegments`:
`crossFrontend_of_segmentAgree`, `DistCrossFrontendEquiv`,
`distCrossFrontend_of_sameSegments`, `distCrossFrontend_of_segmentAgree`), and
the public Triton (`tritonFrontend`, `tritonProjection`, `distTritonFrontend`,
`distTritonProjection`) and TileLang (`tileLangFrontend`, `tileLangProjection`,
`distTileLangFrontend`, `distTileLangProjection`) adapters exported from
`VeriTile.Equiv.CrossFrontend` (with zero `VeriTile.Staging` imports).

**Adequacy boundary:** Every adapter in `VeriTile.Equiv.CrossFrontend` defines
its source semantics by its lowering (adequacy by construction), so these
theorems compare lowered kernels and launches only; no source-level semantics
independent of lowering and no TIR or source correspondence is claimed.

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

/-! ### 1. Same-algorithm pair exercising public `tritonProjection` / `tileLangProjection` -/

/-- Positive (same-algorithm, universal): concrete Triton `tritonCopy` and concrete
TileLang `tilelangCopy` lower through public `tritonProjection` and
`tileLangProjection` to `sharedCopyKernel`, satisfying frozen `CrossFrontendEquiv`
via `crossFrontend_of_sameAlg` for every rounding model and block state. -/
theorem triton_tilelang_sameAlg_all (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tritonProjection tileLangProjection tritonCopy tilelangCopy R s :=
  VeriTile.Equiv.CrossFrontend.triton_tilelang_sameAlg_all R s

/-- Closed zero-premise positive witness exercising frozen `crossFrontend_of_sameAlg`
on public `tritonProjection` vs `tileLangProjection` at `copyInitState`
(where `X[0] = 42` is copied to `Y[0]`). -/
theorem triton_tilelang_sameAlg_closed :
    CrossFrontendEquiv tritonProjection tileLangProjection tritonCopy tilelangCopy
      .triv copyInitState :=
  VeriTile.Equiv.CrossFrontend.triton_tilelang_sameAlg_closed

/-! ### 2. Distinct-but-agreeing sequential segments (`crossFrontend_of_segmentAgree`) -/

/-- Positive (distinct segments, universal): concrete TileLang `tilelangRedundantStore`
and concrete Triton `tritonSingleStore` lower through public `tileLangProjection`
and `tritonProjection` to distinct `AlgKernel`s whose middle segments agree after
their shared prefix, satisfying `CrossFrontendEquiv` via `crossFrontend_of_segmentAgree`. -/
theorem tilelang_triton_segmentAgree_all (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tileLangProjection tritonProjection
      tilelangRedundantStore tritonSingleStore R s :=
  VeriTile.Equiv.CrossFrontend.tilelang_triton_segmentAgree_all R s

/-- Closed zero-premise positive witness exercising `crossFrontend_of_segmentAgree`
on distinct TileLang and Triton programs at `segZeroState`. -/
theorem tilelang_triton_segmentAgree_closed :
    CrossFrontendEquiv tileLangProjection tritonProjection
      tilelangRedundantStore tritonSingleStore .triv segZeroState :=
  VeriTile.Equiv.CrossFrontend.tilelang_triton_segmentAgree_closed

/-! ### 3. Distributed cross-frontend pairs (`distTritonProjection` / `distTileLangProjection`) -/

/-- Closed zero-premise distributed positive witness exercising `distCrossFrontend_of_sameSegments`
on public `distTritonProjection` and `distTileLangProjection` at `singleInitial copyInitState`. -/
theorem triton_tilelang_dist_sameSegments :
    DistCrossFrontendEquiv (distTritonProjection copyInitState)
      (distTileLangProjection copyInitState)
      tritonCopy tilelangCopy (singleInitial copyInitState) :=
  VeriTile.Equiv.CrossFrontend.triton_tilelang_dist_sameSegments

/-- Closed zero-premise distributed positive witness exercising `distCrossFrontend_of_segmentAgree`
on genuinely distinct TileLang (`tilelangCopy`) and Triton (`tritonSingleStore`) segments
that agree at `singleInitial distInitSeven`. -/
theorem tilelang_triton_dist_segmentAgree :
    DistCrossFrontendEquiv (distTileLangProjection distInitSeven)
      (distTritonProjection distInitSeven)
      tilelangCopy tritonSingleStore (singleInitial distInitSeven) :=
  VeriTile.Equiv.CrossFrontend.tilelang_triton_dist_segmentAgree

/-- Closed zero-premise distributed negative witness: at `singleInitial distInitZero`,
`tilelangCopy` (writing `0`) and `tritonSingleStore` (writing `7`) do NOT satisfy
`DistCrossFrontendEquiv`. -/
theorem tilelang_triton_dist_segmentAgree_negative :
    ¬ DistCrossFrontendEquiv (distTileLangProjection distInitZero)
      (distTritonProjection distInitZero)
      tilelangCopy tritonSingleStore (singleInitial distInitZero) :=
  VeriTile.Equiv.CrossFrontend.tilelang_triton_dist_segmentAgree_negative

/-! ### 4. Required acceptance negative example: reduction order without `R` -/

/-- Positive under exact real arithmetic (`RoundingModel.triv`, no IEEE or
bitwise claim): the public left- and right-associated projections satisfy frozen
`CrossFrontendEquiv` on every `BlockState` with no rule table. -/
theorem reductionOrder_crossFrontend_triv_all (s : BlockState) :
    CrossFrontendEquiv leftReduceProjection rightReduceProjection () () .triv s :=
  VeriTile.Equiv.CrossFrontend.reductionOrder_crossFrontend_triv_all s

/-- Closed zero-premise positive witness under exact real arithmetic
(`RoundingModel.triv`, no IEEE or bitwise claim) at `halves3State`. -/
theorem reductionOrder_crossFrontend_triv :
    CrossFrontendEquiv leftReduceProjection rightReduceProjection () () .triv halves3State :=
  VeriTile.Equiv.CrossFrontend.reductionOrder_crossFrontend_triv

/-- Acceptance negative witness at the operational `CrossFrontendEquiv` layer:
two projections differing only in reduction order (`((x₀ + x₁) + x₂)` vs
`(x₀ + (x₁ + x₂))`) are NOT related by frozen `CrossFrontendEquiv` under
`SixLanes.floorModel` at `halves3State` (`x = (0, 1/2, 1/2)`). -/
theorem reductionOrder_crossFrontend_not_floor :
    ¬ CrossFrontendEquiv leftReduceProjection rightReduceProjection () ()
      SixLanes.floorModel halves3State :=
  VeriTile.Equiv.CrossFrontend.reductionOrder_crossFrontend_not_floor

/-- Direct universal-negation acceptance form at the `CrossFrontendEquiv` layer:
`leftReduceProjection` and `rightReduceProjection` are NOT `CrossFrontendEquiv`
across all rounding models `R` and block states `s`. -/
theorem reductionOrder_crossFrontend_not_universal :
    ¬ ∀ R s, CrossFrontendEquiv leftReduceProjection rightReduceProjection () () R s :=
  VeriTile.Equiv.CrossFrontend.reductionOrder_crossFrontend_not_universal

/-- Negative witness in the separate structural rule-table layer: under the
empty rule table `[]`, the terms `leftTerm3` / `rightTerm3` are not related by
`TermEq []` and the `KernelIO₁` specs `leftReduceIO` / `rightReduceIO` are not
related by `Spec.Equiv ... []`. -/
theorem reductionOrder_not_related_without_R :
    ¬ TermEq ([] : Spec.Assumptions ComputeStmt) leftTerm3 rightTerm3 ∧
    ¬ Spec.Equiv leftReduceIO rightReduceIO [] :=
  VeriTile.Equiv.CrossFrontend.reductionOrder_not_related_without_R

/-- Positive counterpart in the structural rule-table layer: given validated
evidence for `fp32_add_assoc` (`Spec.EvidenceValidated reportedRule.rule
reportedRule.evidence`, an explicit opaque hypothesis not displayed by
`#print_trust_assumptions`), `R = [reportedRule]` relates `leftTerm3` /
`rightTerm3` in `TermEq` and `leftReduceIO` / `rightReduceIO` in `Spec.Equiv`. -/
theorem reductionOrder_related_with_R
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    TermEq [reportedRule] leftTerm3 rightTerm3 ∧
    Spec.Equiv leftReduceIO rightReduceIO [reportedRule] :=
  VeriTile.Equiv.CrossFrontend.reductionOrder_related_with_R evidence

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
