import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Dist.Assumption

def unregisteredFixture : Prop := True

def translationFixture (programsAgree : Prop) : Prop := programsAgree

def translationMetadata (programsAgree : Prop) : TrustAssumption where
  name := `translationFixture
  statement := translationFixture programsAgree
  sourceOrRationale := "Regression fixture"
  affectedKernels := []
  assumptionClass := .translationCorrectness

attribute [trust_assumption translationMetadata] translationFixture

-- The registered definition below reuses the matcher created here.
def firstMatcherUser : Nat → Prop
  | 0 => False
  | _ + 1 => True

def rewriteFixture : Nat → Prop
  | 0 => True
  | _ + 1 => False

def rewriteMetadata (n : Nat) : TrustAssumption where
  name := `rewriteFixture
  statement := rewriteFixture n
  sourceOrRationale := "Regression fixture"
  affectedKernels := []
  assumptionClass := .translationCorrectness

attribute [trust_assumption rewriteMetadata] rewriteFixture

def rewriteFixture.unregistered : Prop := True
opaque notify_atomic_release.match_9 : Prop
def translationFixture.match_9 : Prop := unregisteredFixture

-- The namespace check depends on declaration kind, not just reserved names.
opaque forwardOpaque.eq_2 : Prop := True
def forwardOpaque : Nat → Prop
  | 0 => True
  | _ + 1 => False

inductive forwardInductive.eq_2 : Prop
def forwardInductive : Nat → Prop
  | 0 => True
  | _ + 1 => False

opaque forwardCongruence.congr_simp : Prop := True
def forwardCongruence : Nat → Prop
  | 0 => True
  | _ + 1 => False

opaque forwardData.eq_2 : Nat := 0
def forwardData : Nat → Prop
  | 0 => True
  | _ + 1 => False

theorem ordinaryProof : True := True.intro

def proofFixture : Prop :=
  (fun (_ : True) => True) (by
    as_aux_lemma => exact ordinaryProof)

def proofMetadata : TrustAssumption where
  name := `proofFixture
  statement := proofFixture
  sourceOrRationale := "Regression fixture"
  affectedKernels := []
  assumptionClass := .translationCorrectness

attribute [trust_assumption proofMetadata] proofFixture

-- Unlike a theorem, this definition must still pass the namespace check.
def unregisteredProof : True ∧ True := ⟨True.intro, True.intro⟩

def badProofFixture : Prop :=
  (fun (_ : True ∧ True) => True) (by
    as_aux_lemma => exact unregisteredProof)

def badProofMetadata : TrustAssumption where
  name := `badProofFixture
  statement := badProofFixture
  sourceOrRationale := "Regression fixture"
  affectedKernels := []
  assumptionClass := .translationCorrectness

attribute [trust_assumption badProofMetadata] badProofFixture

end VeriTile.Dist.Assumption

namespace VeriTile.Tests.TrustAssumptions

open VeriTile.Dist

example : TrustAssumptions.t05_current_stream_order.affectedKernels = ["K10", "K11"] := rfl

theorem usingT05CurrentStream (h : Assumption.t05_current_stream_order) :
    Assumption.t05_current_stream_order := h

/--
info: Trust assumptions used by usingT05CurrentStream:
  t05_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingT05CurrentStream

theorem usingSignalReadings (abi : Assumption.nvshmem_signal_uint64)
    (flag : Assumption.typed_flag_bounded_count) :
    Assumption.nvshmem_signal_uint64 ∧ Assumption.typed_flag_bounded_count := ⟨abi, flag⟩

/--
info: Trust assumptions used by usingSignalReadings:
  nvshmem_signal_uint64 (semantic source)
  typed_flag_bounded_count (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingSignalReadings

theorem usingA13 (h : Assumption.triton_cta_single_barrier_participant) :
    Assumption.triton_cta_single_barrier_participant := h

/--
info: Trust assumptions used by usingA13:
  triton_cta_single_barrier_participant (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA13

-- A13 reading 3 (#1476, owner list 18 item 1b): D3 is an affected kernel of A14.
example : TrustAssumptions.simt_region_handoff.affectedKernels =
    ["D1 cp_from_recv_buf", "K3", "K4", "D2 all_to_all_v_2d_kernel",
      "D3 all_to_all_v_2d_inter_node_kernel"] := rfl

-- A13 reading 3 is signed (2026-12-15, owner list 34); reading (b′) is signed
-- (2026-12-14, owner list 29; D3 row 5, C16 accepted).
example : TrustAssumptions.simt_region_handoff.sourceOrRationale =
    ("PrimitiveSources.md A14, signed on #840; lane-source call clause signed on #183 " ++
     "(2026-12-06); A13 readings 1-2 for lane-source paths signed on #1476 (2026-12-12); " ++
     "A13 reading 3 for lane-source paths signed on #1534 (2026-12-15) (D3 repairs C8 and C11: thread 0's SET " ++
     "signals precede, in the CTA's program order, the quiet that immediately follows them). " ++
     "A13 reading (b′) for lane-source paths signed on #1534 (2026-12-14) (D3 repair C16: a " ++
     "__syncthreads immediately after thread 0's branch closes the implicit region A14 reads there). " ++
     "Same-CTA entry and exit handoffs for explicit regions, " ++
     "source-checked implicit regions and checked lane-source calls at 7908e4ea.") := rfl

-- Reading 4's second assumption (G3, presented for signature with reading 4): the
-- metadata text carries no status or PR reference, so signing does not change it.
example : TrustAssumptions.warp_quiet_completes_warp_calls.sourceOrRationale =
    ("PrimitiveSources.md A14, reading 4 for lane-source paths (warp-strided puts), second " ++
     "assumption: a warp's earlier warp-scope calls complete only once every thread of that " ++
     "warp has called quiet. NVSHMEM 3.6.5 does not contain this sentence; D7 is unchanged.") := rfl

theorem usingA14 (h : Assumption.simt_region_handoff) : Assumption.simt_region_handoff := h

/--
info: Trust assumptions used by usingA14:
  simt_region_handoff (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA14

example : TrustAssumptions.t05_host_scatter_copy.affectedKernels = ["K10"] := rfl

theorem usingA15 (h : Assumption.t05_host_scatter_copy) : Assumption.t05_host_scatter_copy := h

/--
info: Trust assumptions used by usingA15:
  t05_host_scatter_copy (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA15

example : TrustAssumptions.d6_fixed_allgather_gathered.affectedKernels =
    ["D6 kernel_consumer_m_parallel_scatter_group_gemm"] := rfl

theorem usingA20 (h : Assumption.d6_fixed_allgather_gathered) : Assumption.d6_fixed_allgather_gathered := h

/--
info: Trust assumptions used by usingA20:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA20

example : TrustAssumptions.d4_ring_signal_fence_cumulative.affectedKernels =
    ["D4 reduce_topk_reduce_scatter_ring_intra_node_kernel"] := rfl

example : TrustAssumptions.d4_ring_signal_wait_acquire.affectedKernels =
    ["D4 reduce_topk_reduce_scatter_ring_intra_node_kernel"] := rfl

theorem usingA21A22 (hf : Assumption.d4_ring_signal_fence_cumulative)
    (hw : Assumption.d4_ring_signal_wait_acquire) :
    Assumption.d4_ring_signal_fence_cumulative ∧ Assumption.d4_ring_signal_wait_acquire := ⟨hf, hw⟩

/--
info: Trust assumptions used by usingA21A22:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA21A22

example : TrustAssumptions.d3_signal_wait_acquire.affectedKernels =
    ["D3 all_to_all_v_2d_inter_node_kernel"] := rfl

theorem usingA23 (h : Assumption.d3_signal_wait_acquire) : Assumption.d3_signal_wait_acquire := h

/--
info: Trust assumptions used by usingA23:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA23

example : TrustAssumptions.t08_ring_wait_acquire.affectedKernels = ["K21"] := rfl

theorem usingA24 (h : Assumption.t08_ring_wait_acquire) : Assumption.t08_ring_wait_acquire := h

/--
info: Trust assumptions used by usingA24:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA24

example : TrustAssumptions.cuda_warp_shuffle_premise.sourceOrRationale = "PrimitiveSources.md §7 A16" := rfl

example : TrustAssumptions.cuda_warp_shuffle_premise.affectedKernels = ["K-M D2"] := rfl

theorem usingA16 (h : Assumption.cuda_warp_shuffle_premise) :
    Assumption.cuda_warp_shuffle_premise := h

/--
info: Trust assumptions used by usingA16:
  cuda_warp_shuffle_premise (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA16

theorem usingA2 (h : Assumption.notify_atomic_release) :
    Assumption.notify_atomic_release := h

/--
info: Trust assumptions used by usingA2:
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA2

theorem usingA2AndA9
    (hNotify : Assumption.notify_atomic_release)
    (hGrid : Assumption.grid_barrier_cooperative_sync)
    (hAgain : Assumption.notify_atomic_release) :
    Assumption.notify_atomic_release ∧
      Assumption.grid_barrier_cooperative_sync ∧
      Assumption.notify_atomic_release :=
  ⟨hNotify, hGrid, hAgain⟩

/--
info: Trust assumptions used by usingA2AndA9:
  grid_barrier_cooperative_sync (semantic source)
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingA2AndA9

theorem quantified (_h : ∀ _ : Nat, Assumption.notify_atomic_release) : True := True.intro

/--
info: Trust assumptions used by quantified:
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions quantified

theorem bundled (_h : Assumption.notify_atomic_release ∧ Assumption.grid_barrier_cooperative_sync) :
    True := True.intro

/--
info: Trust assumptions used by bundled:
  grid_barrier_cooperative_sync (semantic source)
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions bundled

def NotifyBundle : Prop := Assumption.notify_atomic_release

theorem definedBundle (_h : NotifyBundle) : True := True.intro

/--
info: Trust assumptions used by definedBundle:
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions definedBundle

class HasNotify : Prop where
  premise : Assumption.notify_atomic_release

theorem classPremise [_h : HasNotify] : True := True.intro

/--
info: Trust assumptions used by classPremise:
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions classPremise

theorem implyNotify (_h : Assumption.notify_atomic_release → True) : True := True.intro

theorem throughLemma : True := implyNotify (fun _ => True.intro)

/--
info: Trust assumptions used by throughLemma:
  notify_atomic_release (semantic source)
-/
#guard_msgs in
#print_trust_assumptions throughLemma

theorem usingNone : True := True.intro

/--
info: Trust assumptions used by usingNone:
  none
-/
#guard_msgs in
#print_trust_assumptions usingNone

theorem usingTranslation (claim : Prop) (h : Assumption.translationFixture claim) : claim := h

/--
info: Trust assumptions used by usingTranslation:
  translationFixture (translation correctness)
-/
#guard_msgs in
#print_trust_assumptions usingTranslation

theorem usingRewrite (h : Assumption.rewriteFixture 0) : True := by
  rw [Assumption.rewriteFixture] at h
  exact h

/--
info: Trust assumptions used by usingRewrite:
  rewriteFixture (translation correctness)
-/
#guard_msgs in
#print_trust_assumptions usingRewrite

theorem usingSplit (n : Nat) (h : Assumption.rewriteFixture n) : n = 0 := by
  unfold Assumption.rewriteFixture at h
  split at h
  · rfl
  · contradiction

/--
info: Trust assumptions used by usingSplit:
  rewriteFixture (translation correctness)
-/
#guard_msgs in
#print_trust_assumptions usingSplit

def ordinaryMatch : Nat → Prop
  | 0 => True
  | _ + 1 => False

theorem usingOrdinaryMatch (h : ordinaryMatch 0) : True := by
  rw [ordinaryMatch] at h
  exact h

/--
info: Trust assumptions used by usingOrdinaryMatch:
  none
-/
#guard_msgs in
#print_trust_assumptions usingOrdinaryMatch

theorem usingFakeMatcher (_h : Assumption.notify_atomic_release.match_9) : True := True.intro

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.notify_atomic_release.match_9' -/
#guard_msgs (error) in
#print_trust_assumptions usingFakeMatcher

theorem usingFakeMatcherDefinition (h : Assumption.translationFixture.match_9) : True := h

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.translationFixture.match_9' -/
#guard_msgs (error) in
#print_trust_assumptions usingFakeMatcherDefinition

theorem usingForwardOpaque (_h : Assumption.forwardOpaque.eq_2) : True := True.intro

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.forwardOpaque.eq_2' -/
#guard_msgs (error) in
#print_trust_assumptions usingForwardOpaque

theorem usingForwardInductive (_h : Assumption.forwardInductive.eq_2) : True := True.intro

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.forwardInductive.eq_2' -/
#guard_msgs (error) in
#print_trust_assumptions usingForwardInductive

theorem usingForwardCongruence (_h : Assumption.forwardCongruence.congr_simp) : True := True.intro

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.forwardCongruence.congr_simp' -/
#guard_msgs (error) in
#print_trust_assumptions usingForwardCongruence

theorem usingForwardData (_h : Assumption.forwardData.eq_2 = 0) : True := True.intro

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.forwardData.eq_2' -/
#guard_msgs (error) in
#print_trust_assumptions usingForwardData

theorem usingGeneratedProof (_h : Assumption.badProofFixture) : True := True.intro

-- The helper's type is True ∧ True. The unregistered dependency occurs only in its proof.
/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.unregisteredProof' -/
#guard_msgs (error) in
#print_trust_assumptions usingGeneratedProof

theorem usingUnregisteredDescendant (h : Assumption.rewriteFixture.unregistered) : True := h

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.rewriteFixture.unregistered' -/
#guard_msgs (error) in
#print_trust_assumptions usingUnregisteredDescendant

theorem usingDocumentedAtomicUpdate (h : Assumption.documented_atomic_update_lowering) :
    Assumption.documented_atomic_update_lowering := h

/--
info: Trust assumptions used by usingDocumentedAtomicUpdate:
  documented_atomic_update_lowering (translation correctness)
-/
#guard_msgs in
#print_trust_assumptions usingDocumentedAtomicUpdate

example : VeriTile.Dist.TrustAssumptions.deepep_v1_cta_scope_is_block.affectedKernels = ["K28"] := rfl

theorem usingDeepEPCtaScope (h : Assumption.deepep_v1_cta_scope_is_block) :
    Assumption.deepep_v1_cta_scope_is_block := h

/--
info: Trust assumptions used by usingDeepEPCtaScope:
  deepep_v1_cta_scope_is_block (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingDeepEPCtaScope

example : VeriTile.Dist.TrustAssumptions.deepep_v1_poll_loop_bounded.affectedKernels =
    ["K25", "K26", "K28"] := rfl

theorem usingDeepEPPollLoop (h : Assumption.deepep_v1_poll_loop_bounded) :
    Assumption.deepep_v1_poll_loop_bounded := h

/--
info: Trust assumptions used by usingDeepEPPollLoop:
  deepep_v1_poll_loop_bounded (semantic source)
-/
#guard_msgs in
#print_trust_assumptions usingDeepEPPollLoop

theorem usingUnregistered (h : Assumption.unregisteredFixture) : True := h

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.unregisteredFixture' -/
#guard_msgs (error) in
#print_trust_assumptions usingUnregistered

theorem unregisteredQuantified
    (h : ∀ n : Nat, n = n → Assumption.unregisteredFixture) : True := h 0 rfl

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.unregisteredFixture' -/
#guard_msgs (error) in
#print_trust_assumptions unregisteredQuantified

def UnregisteredBundle : Prop := Assumption.unregisteredFixture ∧ True

theorem unregisteredWrapped (h : UnregisteredBundle) : True := h.2

/-- error: unregistered trust assumption 'VeriTile.Dist.Assumption.unregisteredFixture' -/
#guard_msgs (error) in
#print_trust_assumptions unregisteredWrapped

/-- error: trust assumption 'notify_atomic_release' is already registered -/
#guard_msgs (error) in
attribute [trust_assumption TrustAssumptions.notify_atomic_release] Assumption.notify_atomic_release

def naturalFixture : Nat := 0

/-- error: trust assumption 'VeriTile.Tests.TrustAssumptions.naturalFixture' must be Prop-valued -/
#guard_msgs (error) in
attribute [trust_assumption TrustAssumptions.notify_atomic_release] naturalFixture

def falseFixture : Prop := False

def mismatchedMetadata : TrustAssumption where
  name := `falseFixture
  statement := True
  sourceOrRationale := "Regression fixture"
  affectedKernels := []
  assumptionClass := .semanticSource

/--
error: trust metadata 'VeriTile.Tests.TrustAssumptions.mismatchedMetadata' does not state 'VeriTile.Tests.TrustAssumptions.falseFixture'
-/
#guard_msgs (error) in
attribute [trust_assumption mismatchedMetadata] falseFixture

-- #1301: every opaque guard of a defined registry entry must be listed as one
-- of its components, or a theorem using only the guard would print `none`.
-- The fixture reuses an existing opaque guard rather than declaring a new one.
def guardedFixture (u : CurrentStreamOrder.Use) : Prop := True ∧ CurrentStreamOrder.ordered u

def builtinOwners : Array Lean.Name := TrustAssumptions.builtinTrustAssumptionDeclarations.map Prod.fst

/-- The built-in components with the B3(b) join guard left out. -/
def withoutJoinGuard : Array (Lean.Name × Lean.Name) :=
  TrustAssumptions.builtinTrustAssumptionComponents.filter (·.2 != ``StreamJoinOrder.ordered)

/--
error: guard 'VeriTile.Dist.CurrentStreamOrder.ordered' of trust assumption 'VeriTile.Tests.TrustAssumptions.guardedFixture' is not a registered component
-/
#guard_msgs (error) in
run_meta checkGuardsAreComponents #[``guardedFixture] #[]

#guard_msgs in
run_meta checkGuardsAreComponents #[``guardedFixture] #[(``guardedFixture, ``CurrentStreamOrder.ordered)]

#guard_msgs in
run_meta checkGuardsAreComponents builtinOwners TrustAssumptions.builtinTrustAssumptionComponents

/--
error: guard 'VeriTile.Dist.StreamJoinOrder.ordered' of trust assumption 'VeriTile.Dist.Assumption.same_rank_stream_join_order' is not a registered component
-/
#guard_msgs (error) in
run_meta checkGuardsAreComponents builtinOwners withoutJoinGuard

#axiomsClean usingA2AndA9
#axiomsClean usingTranslation

end VeriTile.Tests.TrustAssumptions
