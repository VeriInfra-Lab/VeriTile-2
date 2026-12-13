/-
Copyright (c) 2026 VeriTile. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingSafety
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D3 All-to-All Inter-Node Forwarding Model (61-Step `fwdLaunch`, Shared Core)

Instantiates the shared parameterized D3 forwarding proof stack (`ForwardingBase`,
`ForwardingInv`, `ForwardingHB`, `ForwardingSafety`) at `wb = true` (61 meta steps/round,
including the `intraBar` barrier at steps 42–43) for `fwdLaunch`, `forwardingLaunch`, and
`multiForwardingLaunch`.
-/

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel

open VeriTile.Dist VeriTile.Triton

/-- Parameterized `K`-launch D3 forwarding protocol (`FwdFlags.repaired` enables all repairs;
works for arbitrary `K : Nat` and arbitrary `reach : ShmemReach`, with `.ownRank` as headline). -/
noncomputable def fwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc => match (planOf K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (planOf K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fwdRoster
  cells := w

/-- Single-launch (`K = 1`) repaired forwarding launch. -/
noncomputable abbrev forwardingLaunch (reach : ShmemReach) (p : Params) (w : CellWrites) : Launch Nat :=
  fwdLaunch 1 .repaired reach p w

/-- Multi-launch (`K` consecutive launches in one `History`) repaired forwarding launch. -/
noncomputable abbrev multiForwardingLaunch (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    Launch Nat :=
  fwdLaunch K .repaired reach p w

private theorem metaPlan_eq_core (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    metaPlan K flags p r = Core.metaPlanAt true false K flags p r := by
  unfold metaPlan Core.metaPlanAt Core.metaStepAt
  simp only [Core.metaSteps_true, Bool.false_eq_true, ↓reduceIte, Core.metaEmbed]

private theorem planOf_eq_core (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) :
    planOf K flags p a = Core.planOfAt true false K flags p a := by
  unfold planOf Core.planOfAt
  cases agentRole a with
  | none => rfl
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    cases isMeta with
    | true => exact metaPlan_eq_core K flags p r
    | false => rfl

private theorem fwdRoster_eq_core : fwdRoster = Core.fwdRosterAt true := by
  funext c
  cases c <;> simp [fwdRoster, Core.fwdRosterAt]

private theorem fwdLaunch_isFwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    Core.IsFwdLaunch true false K flags reach p w (fwdLaunch K flags reach p w) where
  program_eq := by
    funext a
    simp only [fwdLaunch, planOf_eq_core]
    rfl
  start_eq := rfl
  symm_eq := rfl
  reach_eq := rfl
  gridRank_eq := rfl
  abstractInitial_eq := rfl
  roster_eq := fwdRoster_eq_core
  cells_eq := rfl

/-! ## 6. Unconditional `SoundLaunch` -/

theorem fwdLaunch_sound (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (fwdLaunch K flags reach p w) :=
  Core.fwdLaunchAt_sound true false K flags reach p w (fwdLaunch_isFwdLaunch K flags reach p w)

theorem forwarding_sound (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (forwardingLaunch reach p w) :=
  fwdLaunch_sound 1 .repaired reach p w

theorem multiForwarding_sound (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (multiForwardingLaunch K reach p w) :=
  fwdLaunch_sound K .repaired reach p w

/-! ## 8. C8 Signal Reuse, P8 Agreement & Zero-`CountingEdge` DRF -/

theorem multiForwarding_c8_zeroing_shmem_only (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaRepStep p r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final, Run (multiForwardingLaunch K reach p w)
        ((multiForwardingLaunch K reach p w).initial init) sched final →
      ∀ (i : Nat) (x : Occurrence), final.history[i]? = some x → ∀ r idx k m,
        x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) := by
  have h := Core.fwdAt_c8_zeroing_shmem_only true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit
  refine ⟨fun r l idx => ?_, h.2⟩
  simpa [metaRepStep, Core.metaRepStepAt, Core.metaStepAt, Core.metaEmbed, Core.metaSteps_true] using h.1 r l idx

theorem multiForwarding_c8_prior_access_hb_next_zero (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {i j : Nat} {xi xj : Occurrence} {k : AccessKind} {m : Mode}
    (hlt : i < j)
    (hi : final.history[i]? = some xi)
    (hj : final.history[j]? = some xj)
    (haccI : xi.access (sigCellOf r idx) k m)
    (hzeroJ : xj = .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    HB (multiForwardingLaunch K reach p w) final.history (sigCellOf r idx) i j :=
  Core.fwdAt_c8_prior_access_hb_next_zero true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w)
    hfits hinit run hlt hi hj haccI hzeroJ

theorem multiForwarding_c8_zero_before_peer_write (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {j : Nat} {xj : Occurrence} {k : AccessKind} {m : Mode}
    (hj : final.history[j]? = some xj)
    (haccJ : xj.access (sigCellOf r idx) k m) (hwr : k.writes = true)
    (hnotZero : xj ≠ .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    ∃ i < j, final.history[i]? = some (.issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :=
  Core.fwdAt_c8_zero_before_peer_write true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w)
    hfits hinit run hj haccJ hwr hnotZero

theorem multiForwarding_p8_complete (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree (K - 1) p final.mem ∧ OffsetsAgree (K - 1) p final.mem :=
  Core.fwdAt_p8_complete true K hK reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w)
    hfits hinit run hcomp

theorem forwarding_p8_complete (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree 0 p final.mem ∧ OffsetsAgree 0 p final.mem :=
  multiForwarding_p8_complete 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

theorem multiForwarding_drf (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (multiForwardingLaunch K reach p w) init :=
  Core.fwdAt_drf true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwarding_drf (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (forwardingLaunch reach p w) init :=
  multiForwarding_drf 1 reach p w hfits hinit

/-! ## 9. Fault Freedom, Safety, and Liveness -/

theorem multiForwarding_no_fault (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final →
      ¬ Fault (multiForwardingLaunch K reach p w) final :=
  Core.fwdAt_no_fault true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem multiForwarding_safe (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (multiForwardingLaunch K reach p w) init :=
  Core.fwdAt_safe true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwarding_no_fault (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init) sched final →
      ¬ Fault (forwardingLaunch reach p w) final :=
  multiForwarding_no_fault 1 reach p w hfits hinit

theorem forwarding_safe (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (forwardingLaunch reach p w) init :=
  multiForwarding_safe 1 reach p w hfits hinit

theorem multiForwarding_can_complete_from_every_prefix (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (multiForwardingLaunch K reach p w) init :=
  Core.fwdAt_can_complete_from_every_prefix true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem multiForwarding_completes (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (multiForwardingLaunch K reach p w) init :=
  Core.fwdAt_completes true K reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwarding_can_complete_from_every_prefix (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (forwardingLaunch reach p w) init :=
  multiForwarding_can_complete_from_every_prefix 1 reach p w hfits hinit

theorem forwarding_completes (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (forwardingLaunch reach p w) init :=
  multiForwarding_completes 1 reach p w hfits hinit

/-! ## 10. Full Postcondition, `ImplementsAll`, and Sequential 2-Launch Physical Reuse -/

theorem multiForwarding_post (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingLaunch K reach p w)
      ((multiForwardingLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition K p init final :=
  Core.fwdAt_post true K hK reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit run hcomp

theorem multiForwarding_implements_all (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (multiForwardingLaunch K reach p w) init (Postcondition K p init) :=
  Core.fwdAt_implements_all true K hK reach p w (fwdLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwarding_post (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition 1 p init final :=
  multiForwarding_post 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

theorem forwarding_implements_all (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (forwardingLaunch reach p w) init (Postcondition 1 p init) :=
  multiForwarding_implements_all 1 Nat.zero_lt_one reach p w hfits hinit

theorem forwarding_sequential_two_launch_reuse (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init₀ : DistState} (hinit₀ : ValidInit p init₀)
    {sched₀ : Schedule} {f₀ : Config Nat}
    (run₀ : Run (forwardingLaunch reach p w) ((forwardingLaunch reach p w).initial init₀) sched₀ f₀)
    (hcomp₀ : Complete f₀) :
    ValidInit p f₀.mem ∧
    (∀ r : Fin 4, ∀ idx : Fin 12, f₀.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
    Safe (forwardingLaunch reach p w) f₀.mem ∧
    CanCompleteFromEveryPrefix (forwardingLaunch reach p w) f₀.mem ∧
    Completes (forwardingLaunch reach p w) f₀.mem ∧
    ImplementsAll (forwardingLaunch reach p w) f₀.mem (Postcondition 1 p init₀) :=
  Core.fwdAt_sequential_two_launch_reuse true reach p w (fwdLaunch_isFwdLaunch 1 .repaired reach p w)
    hfits hinit₀ run₀ hcomp₀

/-! ### Axiom and trust-assumption verification on all headline theorems -/

#axiomsClean fwdLaunch_sound
#axiomsClean multiForwarding_sound
#axiomsClean forwarding_sound
#axiomsClean multiForwarding_c8_zeroing_shmem_only
#axiomsClean multiForwarding_c8_prior_access_hb_next_zero
#axiomsClean multiForwarding_c8_zero_before_peer_write
#axiomsClean multiForwarding_p8_complete
#axiomsClean forwarding_p8_complete
#axiomsClean multiForwarding_drf
#axiomsClean forwarding_drf
#axiomsClean multiForwarding_no_fault
#axiomsClean multiForwarding_safe
#axiomsClean forwarding_no_fault
#axiomsClean forwarding_safe
#axiomsClean multiForwarding_can_complete_from_every_prefix
#axiomsClean multiForwarding_completes
#axiomsClean forwarding_can_complete_from_every_prefix
#axiomsClean forwarding_completes
#axiomsClean multiForwarding_post
#axiomsClean multiForwarding_implements_all
#axiomsClean forwarding_post
#axiomsClean forwarding_implements_all
#axiomsClean forwarding_sequential_two_launch_reuse

#print_trust_assumptions fwdLaunch_sound
#print_trust_assumptions multiForwarding_sound
#print_trust_assumptions forwarding_sound
#print_trust_assumptions multiForwarding_c8_zeroing_shmem_only
#print_trust_assumptions multiForwarding_c8_prior_access_hb_next_zero
#print_trust_assumptions multiForwarding_c8_zero_before_peer_write
#print_trust_assumptions multiForwarding_p8_complete
#print_trust_assumptions forwarding_p8_complete
#print_trust_assumptions multiForwarding_drf
#print_trust_assumptions forwarding_drf
#print_trust_assumptions multiForwarding_no_fault
#print_trust_assumptions multiForwarding_safe
#print_trust_assumptions forwarding_no_fault
#print_trust_assumptions forwarding_safe
#print_trust_assumptions multiForwarding_can_complete_from_every_prefix
#print_trust_assumptions multiForwarding_completes
#print_trust_assumptions forwarding_can_complete_from_every_prefix
#print_trust_assumptions forwarding_completes
#print_trust_assumptions multiForwarding_post
#print_trust_assumptions multiForwarding_implements_all
#print_trust_assumptions forwarding_post
#print_trust_assumptions forwarding_implements_all
#print_trust_assumptions forwarding_sequential_two_launch_reuse

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
