/-
D3 (`all_to_all_vdev_2d_offset_inter_node`) Two-Hop Forwarding Protocol **WITHOUT `intraBar`**
(`#1506` / `#1451` Q-a (b)).

This module constructs `fwdNoIntraBarLaunch` directly from `ForwardingModel`'s round plan with
the two L272/L313 `intraBar` steps (`MetaStepKind.intraBarBump`, `MetaStepKind.intraBarWait`)
erased (`59` `metaCta` steps/round instead of `61`; `27` `pushCta` steps/round unchanged) and
with `fwdNoIntraBarRoster` containing **only** `peBar` and `gridBar 0..3` (zero `intraBar`
counters!). It corresponds to deleting `#1451` L272 / repaired L313 (`barrier_all_intra_node_atomic_cas_block`)
and the masked CAS-word clear at repaired L146.

Verified contents (all `#axiomsClean`, `#print_trust_assumptions: none`, zero `CountingEdge`s,
reusing all public geometry, addresses, segments, transfers, `FwdFlags`, `ValidInit`, `CountsAgree`,
`OffsetsAgree`, `Postcondition`, and `WrittenCell` directly from `ForwardingModel`):
1. **Verified plan erasure equivalence (`noIntraBar_kinds_eq_filter`, `noIntraBar_plan_eq_filter`,
   `noIntraBar_multiPlan_eq_filter`, plus `#guard`s):** proves that the 59-step no-`intraBar` round
   and `K`-launch plans equal `ForwardingModel`'s 61-step plans with **strictly** `intraBarBump`
   and `intraBarWait` filtered out, preserving every other `PlanStep` verbatim in order.
2. **Unconditional 7-field `SoundLaunch` (`fwdNoIntraBar_sound`, `fwdNoIntraBarDropRelay_sound`):**
   including M2 `RosterDiscipline` on `peBar` and `gridBar 0..3` (zero `intraBar`).
3. **Direct re-proofs with the exact same premises as `ForwardingModel` (`K` launches, arbitrary
   `reach : ShmemReach`, including headline `reach = .ownRank`):**
   - `fwdNoIntraBar_c8_zeroing_shmem_only`, `fwdNoIntraBar_c8_prior_access_hb_next_zero`,
     `fwdNoIntraBar_c8_zero_before_peer_write`
   - `fwdNoIntraBar_p8_complete`
   - `fwdNoIntraBar_drf`
   - `fwdNoIntraBar_no_fault`, `fwdNoIntraBar_safe`
   - `fwdNoIntraBar_can_complete`, `fwdNoIntraBar_completes`
   - `fwdNoIntraBar_post`, `fwdNoIntraBar_implements_all`
   - `fwdNoIntraBar_sequential_two_launch_reuse`
4. **Must-fail control on `fwdNoIntraBarLaunch` (`fwdNoIntraBarDropRelayWaitLaunch`):**
   drops only `metaCta`'s C4 relay-signal waits (`computeOutRelayWait0`'s `.wait` and
   `relayWait1`'s `.wait`) while keeping `computeOutMetaSeg`, Hop-1/Hop-2 `quiet`, and every other
   repair enabled; proves `SoundLaunch`, a concrete reachable `DataRace`, and `¬ DRF` (plus
   `¬ Safe`, `¬ ImplementsAll`) for arbitrary `reach : ShmemReach`.
-/
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingModel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## 1. Roster without `intraBar`, 59-step embedding, verified erasure equivalence, and launches -/

/-- Barrier roster for the no-`intraBar` forwarding protocol: **only** `peBar` and `gridBar 0..3`
(zero `intraBar` counters!). -/
def fwdNoIntraBarRoster : Counter → Option (List Agent)
  | .rendezvous 1 => some peRoster
  | .rendezvous 4 => some (gridRoster 0)
  | .rendezvous 8 => some (gridRoster 1)
  | .rendezvous 12 => some (gridRoster 2)
  | .rendezvous 16 => some (gridRoster 3)
  | _ => none

theorem fwdNoIntraBarRoster_peBar : fwdNoIntraBarRoster peBar = some peRoster := rfl
theorem fwdNoIntraBarRoster_intraBar (n : Fin 2) : fwdNoIntraBarRoster (intraBar n) = none := by
  fin_cases n <;> rfl
theorem fwdNoIntraBarRoster_gridBar (r : Fin 4) : fwdNoIntraBarRoster (gridBar r) = some (gridRoster r) := by
  fin_cases r <;> rfl

/-- Embed a 59-step no-`intraBar` round index into `ForwardingModel`'s 61-step round index,
erasing strictly steps `42` (`intraBarBump`) and `43` (`intraBarWait`). -/
def embedNoIntra (s : Fin 59) : Fin 61 :=
  if h : s.val < 42 then ⟨s.val, by omega⟩ else ⟨s.val + 2, by omega⟩

/-- Logical step kind for `metaCta r` in `fwdNoIntraBarLaunch` (`59` steps/round). -/
def metaNoIntraStepKind (s : Fin 59) : MetaStepKind :=
  metaStepKind (embedNoIntra s)

/-- Exact step index of each non-`intraBar` `MetaStepKind` in the 59-step round plan. -/
def stepValNoIntra : MetaStepKind → Nat
  | .c8Zero idx => idx.val
  | .peOpenBump => 12
  | .peOpenWait => 13
  | .buildMetaGr1Bump => 14
  | .gr1Wait => 15
  | .metaPut d k => 16 + 2 * d.val + k.val
  | .metaWait src k => 24 + 2 * src.val + k.val
  | .computeOutRelayWait0 => 32
  | .relayWait1 => 33
  | .fwdPut sn dLr => (if dLr = 0 then 34 else 38) + sn.val
  | .fwdQuiet dLr => if dLr = 0 then 36 else 40
  | .fwdSig dLr => if dLr = 0 then 37 else 41
  | .intraBarBump => 42
  | .intraBarWait => 43
  | .gr2Bump => 42
  | .gr2Wait => 43
  | .fwdWait srcLr => 44 + srcLr.val
  | .c14MetaWait src k => 46 + 2 * src.val + k.val
  | .localCopy0C7Quiet => 54
  | .gr3Bump => 55
  | .gr3Wait => 56
  | .peCloseBump => 57
  | .peCloseWait => 58

theorem metaNoIntraStepKind_stepValNoIntra (s : Fin 59) :
    stepValNoIntra (metaStepKind (embedNoIntra s)) = s.val := by
  fin_cases s <;> decide

theorem metaNoIntraStepKind_ne_intraBar (s : Fin 59) :
    metaStepKind (embedNoIntra s) ≠ .intraBarBump ∧ metaStepKind (embedNoIntra s) ≠ .intraBarWait := by
  fin_cases s <;> decide

/-- Predicate selecting every `MetaStepKind` except `intraBarBump` and `intraBarWait`. -/
def isNotIntraBar : MetaStepKind → Bool
  | .intraBarBump | .intraBarWait => false
  | _ => true

/-- Index-level filter predicate on `Fin 61` erasing strictly `intraBarBump` (42) and `intraBarWait` (43). -/
def isNotIntraBarIdx (s : Fin 61) : Bool :=
  isNotIntraBar (metaStepKind s)

/-- `PlanStep`-level filter predicate erasing any step whose event touches `intraBar 0` or `intraBar 1`. -/
def isNotIntraBarStep (st : PlanStep) : Bool :=
  match st.emit.event with
  | .bump b => decide (b.counter ≠ intraBar 0 ∧ b.counter ≠ intraBar 1)
  | .wait c _ _ _ => decide (c ≠ intraBar 0 ∧ c ≠ intraBar 1)
  | _ => true

/-- Single-round `MetaStepKind` list in `ForwardingModel` (61 steps). -/
def metaRoundKinds : List MetaStepKind := (List.finRange 61).map metaStepKind

/-- Single-round `MetaStepKind` list in `ForwardingNoIntraBar` (59 steps). -/
def metaNoIntraRoundKinds : List MetaStepKind := (List.finRange 59).map metaNoIntraStepKind

#guard metaRoundKinds.length == 61
#guard metaNoIntraRoundKinds.length == 59
#guard (List.finRange 59).map embedNoIntra == (List.finRange 61).filter isNotIntraBarIdx
#guard metaNoIntraRoundKinds == metaRoundKinds.filter isNotIntraBar

/-- Verified step-kind erasure equivalence: the 59-step no-`intraBar` round equals `ForwardingModel`'s
61-step round with strictly `intraBarBump` and `intraBarWait` filtered out. -/
theorem noIntraBar_kinds_eq_filter :
    metaNoIntraRoundKinds = metaRoundKinds.filter isNotIntraBar := by
  decide

/-- Single-launch step for `metaCta r` without `intraBar` (`59` steps/round): literally
`ForwardingModel.metaFlagStep` evaluated at `embedNoIntra s`. -/
noncomputable def metaNoIntraStep (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 59) : PlanStep :=
  metaFlagStep flags p r l (embedNoIntra s)

/-- Repaired single-launch step for `metaCta r` without `intraBar`. -/
noncomputable abbrev metaNoIntraRepStep (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) : PlanStep :=
  metaNoIntraStep .repaired p r l s

theorem metaNoIntraStep_repaired (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) :
    metaNoIntraStep .repaired p r l s = metaNoIntraRepStep p r l s := rfl

/-- Single-round `PlanStep` list of `metaCta r` in `ForwardingModel` (`61` steps). -/
noncomputable def metaRoundSteps (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) : List PlanStep :=
  (List.finRange 61).map (metaFlagStep flags p r l)

/-- Single-round `PlanStep` list of `metaCta r` in `ForwardingNoIntraBar` (`59` steps). -/
noncomputable def metaNoIntraRoundSteps (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) : List PlanStep :=
  (List.finRange 59).map (metaNoIntraStep flags p r l)

theorem isNotIntraBarStep_metaFlagStep (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 61) :
    isNotIntraBarStep (metaFlagStep flags p r l s) = isNotIntraBarIdx s := by
  unfold isNotIntraBarStep isNotIntraBarIdx isNotIntraBar metaFlagStep
  cases hk : metaStepKind s <;> dsimp only <;> (try split_ifs) <;>
    simp [mkStep, peBar, intraBar, gridBar, nodeOf]
  all_goals fin_cases r <;> decide

/-- **Verified `PlanStep`-level erasure equivalence (single round):** the 59-step no-`intraBar`
round step list equals `ForwardingModel`'s 61-step round step list with **strictly** the two
`intraBar` steps (`intraBarBump`, `intraBarWait`) erased, preserving every other `PlanStep`
verbatim in order. -/
theorem noIntraBar_plan_eq_filter (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) :
    metaNoIntraRoundSteps flags p r l =
      (metaRoundSteps flags p r l).filter isNotIntraBarStep := by
  unfold metaNoIntraRoundSteps metaRoundSteps metaNoIntraStep
  have hidx : (List.finRange 59).map embedNoIntra = (List.finRange 61).filter isNotIntraBarIdx := by
    decide
  rw [List.filter_map]
  have hcomp : (isNotIntraBarStep ∘ metaFlagStep flags p r l) = isNotIntraBarIdx := by
    funext s; exact isNotIntraBarStep_metaFlagStep flags p r l s
  rw [hcomp, ← hidx, List.map_map]
  rfl

/-- Complete `K`-launch plan of `metaCta r` without `intraBar` (`K * 59` steps). -/
noncomputable def metaNoIntraPlan (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) : List PlanStep :=
  (List.range (K * 59)).map fun k =>
    metaNoIntraStep flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩

@[simp] theorem metaNoIntraPlan_length (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    (metaNoIntraPlan K flags p r).length = K * 59 := by simp [metaNoIntraPlan]

theorem metaNoIntraPlan_getElem? (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (metaNoIntraPlan K flags p r)[k]? =
      if k < K * 59 then some (metaNoIntraStep flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩)
      else none := by
  by_cases hk : k < K * 59 <;> simp [metaNoIntraPlan, hk]

private theorem map_range_add_eq_finRange {α : Type _} (l m : Nat) (hm : 0 < m) (f : Nat → Fin m → α) :
    ((List.range m).map fun j => f ((l * m + j) / m) ⟨(l * m + j) % m, Nat.mod_lt _ hm⟩) =
      (List.finRange m).map (f l) := by
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp only [List.getElem_map, List.getElem_range, List.getElem_finRange]
    have hi : i < m := by simpa using h1
    have hdiv : (l * m + i) / m = l := by
      rw [Nat.mul_comm, Nat.mul_add_div hm, Nat.div_eq_of_lt hi, Nat.add_zero]
    have hmod : (l * m + i) % m = i := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
    congr 1
    exact Fin.ext hmod

/-- **Verified `PlanStep`-level erasure equivalence (all `K` launches):** for every `K`, `flags`,
`p`, `r`, `metaNoIntraPlan K flags p r` equals `(metaPlan K flags p r).filter isNotIntraBarStep`. -/
theorem noIntraBar_multiPlan_eq_filter (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    metaNoIntraPlan K flags p r = (metaPlan K flags p r).filter isNotIntraBarStep := by
  induction K with
  | zero => simp [metaNoIntraPlan, metaPlan]
  | succ K ih =>
    unfold metaNoIntraPlan metaPlan at ih ⊢
    rw [Nat.succ_mul, List.range_add, List.map_append, ih]
    rw [Nat.succ_mul, List.range_add, List.map_append, List.filter_append]
    congr 1
    rw [List.map_map, List.map_map]
    change ((List.range 59).map fun j => metaNoIntraStep flags p r ((K * 59 + j) / 59) ⟨(K * 59 + j) % 59, Nat.mod_lt _ (by decide)⟩) =
      (((List.range 61).map fun j => metaFlagStep flags p r ((K * 61 + j) / 61) ⟨(K * 61 + j) % 61, Nat.mod_lt _ (by decide)⟩)).filter isNotIntraBarStep
    have h1 := map_range_add_eq_finRange K 59 (by decide) (fun l s => metaNoIntraStep flags p r l s)
    have h2 := map_range_add_eq_finRange K 61 (by decide) (fun l s => metaFlagStep flags p r l s)
    exact h1.trans ((noIntraBar_plan_eq_filter flags p r K).trans (congrArg (List.filter isNotIntraBarStep) h2.symm))

/-- Program step list for agent `a` without `intraBar`. -/
noncomputable def planNoIntraOf (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) : List PlanStep :=
  match agentRole a with
  | some (true, r) => metaNoIntraPlan K flags p r
  | some (false, r) => pushPlan K flags p r
  | none => []

/-- Parameterized `K`-launch D3 forwarding protocol **without `intraBar`** (`59` meta steps/round,
`27` push steps/round; roster contains ONLY `peBar` and `gridBar 0..3`, zero `intraBar`!). -/
noncomputable def fwdNoIntraBarLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc => match (planNoIntraOf K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (planNoIntraOf K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fwdNoIntraBarRoster
  cells := w

/-- Multi-launch (`K` consecutive launches) repaired forwarding launch without `intraBar`. -/
noncomputable abbrev multiForwardingNoIntraBarLaunch (K : Nat) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  fwdNoIntraBarLaunch K .repaired reach p w

/-- Single-launch (`K = 1`) repaired forwarding launch without `intraBar`. -/
noncomputable abbrev forwardingNoIntraBarLaunch (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat :=
  multiForwardingNoIntraBarLaunch 1 reach p w

/-- Must-fail control step for `metaCta r`: identical to `metaNoIntraStep` EXCEPT the two C4
relay-signal waits (`computeOutRelayWait0`'s `.wait` at step 32, keeping `computeOutMetaSeg l r`
intact, and `relayWait1`'s `.wait` at step 33) are replaced by no-op `.fence .plain`. -/
noncomputable def metaNoIntraDropRelayStep (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 59) : PlanStep :=
  match metaNoIntraStepKind s with
  | .computeOutRelayWait0 => ⟨computeOutMetaSeg l r, ⟨metaCta r, .fence .plain, .noValue⟩⟩
  | .relayWait1 => mkStep (metaCta r) (.fence .plain)
  | _ => metaNoIntraStep flags p r l s

/-- Complete `K`-launch plan of `metaCta r` for the must-fail control (relay waits dropped). -/
noncomputable def metaNoIntraDropRelayPlan (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) : List PlanStep :=
  (List.range (K * 59)).map fun k =>
    metaNoIntraDropRelayStep flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩

@[simp] theorem metaNoIntraDropRelayPlan_length (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    (metaNoIntraDropRelayPlan K flags p r).length = K * 59 := by simp [metaNoIntraDropRelayPlan]

theorem metaNoIntraDropRelayPlan_getElem? (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (metaNoIntraDropRelayPlan K flags p r)[k]? =
      if k < K * 59 then some (metaNoIntraDropRelayStep flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩)
      else none := by
  by_cases hk : k < K * 59 <;> simp [metaNoIntraDropRelayPlan, hk]

noncomputable def planNoIntraDropRelayOf (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) : List PlanStep :=
  match agentRole a with
  | some (true, r) => metaNoIntraDropRelayPlan K flags p r
  | some (false, r) => pushPlan K flags p r
  | none => []

/-- Must-fail control on `fwdNoIntraBarLaunch`: drops ONLY `metaCta`'s C4 relay-signal waits
(`computeOutRelayWait0` and `relayWait1`, replaced with `.fence .plain`, keeping `computeOutMetaSeg`,
Hop-1/Hop-2 `quiet`, C8/C12/C14, and all barrier rosters identical to `fwdNoIntraBarLaunch`). -/
noncomputable def fwdNoIntraBarDropRelayWaitLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun pc => match (planNoIntraDropRelayOf K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a
      next := fun pc _ => match (planNoIntraDropRelayOf K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (agentRole a).isSome then some 0 else none
  symm := isSymm
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fwdNoIntraBarRoster
  cells := w

/-- Unified step selector for `SoundLaunch` covering both `fwdNoIntraBarLaunch` (`dropRelay = false`)
and `fwdNoIntraBarDropRelayWaitLaunch` (`dropRelay = true`). -/
private noncomputable def metaCoreStep (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4)
    (l : Nat) (s : Fin 59) : PlanStep :=
  if dropRelay then metaNoIntraDropRelayStep flags p r l s else metaNoIntraStep flags p r l s

private noncomputable def metaCorePlan (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (r : Fin 4) : List PlanStep :=
  if dropRelay then metaNoIntraDropRelayPlan K flags p r else metaNoIntraPlan K flags p r

private noncomputable def planCoreOf (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (a : Agent) : List PlanStep :=
  if dropRelay then planNoIntraDropRelayOf K flags p a else planNoIntraOf K flags p a

private noncomputable def coreLaunch (dropRelay : Bool) (K : Nat) (flags : FwdFlags)
    (reach : ShmemReach) (p : Params) (w : CellWrites) : Launch Nat :=
  if dropRelay then fwdNoIntraBarDropRelayWaitLaunch K flags reach p w
  else fwdNoIntraBarLaunch K flags reach p w

@[simp] private theorem metaCorePlan_length (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    (metaCorePlan dropRelay K flags p r).length = K * 59 := by
  cases dropRelay <;> simp [metaCorePlan]

private theorem metaCorePlan_getElem? (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) (k : Nat) :
    (metaCorePlan dropRelay K flags p r)[k]? =
      if k < K * 59 then some (metaCoreStep dropRelay flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩)
      else none := by
  cases dropRelay <;> simp [metaCorePlan, metaCoreStep, metaNoIntraPlan_getElem?, metaNoIntraDropRelayPlan_getElem?]

private theorem metaCorePlan_eq_map (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    metaCorePlan dropRelay K flags p r =
      (List.range (K * 59)).map fun k =>
        metaCoreStep dropRelay flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩ := by
  cases dropRelay <;> rfl

private theorem planCoreOf_eq (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) :
    planCoreOf dropRelay K flags p a =
      match agentRole a with
      | some (true, r) => metaCorePlan dropRelay K flags p r
      | some (false, r) => pushPlan K flags p r
      | none => [] := by
  cases dropRelay <;> cases h : agentRole a <;> simp [planCoreOf, planNoIntraOf, planNoIntraDropRelayOf, metaCorePlan, h]

/-! ## 2. Generic plan invariants and unconditional 7-field `SoundLaunch` (both launches, zero `intraBar`) -/

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem metaCoreStep_props (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) :
    (metaCoreStep dropRelay flags p r l s).seg.FootprintSound ∧
    (metaCoreStep dropRelay flags p r l s).seg.agent = metaCta r ∧
    (metaCoreStep dropRelay flags p r l s).emit.actor = metaCta r := by
  generalize hst : metaCoreStep dropRelay flags p r l s = st
  unfold metaCoreStep at hst
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at hst
    unfold metaNoIntraStep metaFlagStep at hst
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hst <;> dsimp only at hst
    case buildMetaGr1Bump => subst hst; exact ⟨buildMetaSeg_footprintSound r, rfl, rfl⟩
    case computeOutRelayWait0 => subst hst; exact ⟨computeOutMetaSeg_footprintSound l r, rfl, rfl⟩
    case localCopy0C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 0, rfl, rfl⟩
    all_goals (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩
  · simp only [↓reduceIte] at hst
    unfold metaNoIntraDropRelayStep metaNoIntraStepKind metaNoIntraStep metaFlagStep at hst
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hst <;> dsimp only at hst
    case buildMetaGr1Bump => subst hst; exact ⟨buildMetaSeg_footprintSound r, rfl, rfl⟩
    case computeOutRelayWait0 => subst hst; exact ⟨computeOutMetaSeg_footprintSound l r, rfl, rfl⟩
    case localCopy0C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 0, rfl, rfl⟩
    all_goals (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩

private theorem pushFlagStep_props (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushFlagStep flags p r l s).seg.FootprintSound ∧
    (pushFlagStep flags p r l s).seg.agent = pushCta r ∧
    (pushFlagStep flags p r l s).emit.actor = pushCta r := by
  generalize hst : pushFlagStep flags p r l s = st
  unfold pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst <;> dsimp only at hst
  case dataPut tn dLr => subst hst; exact ⟨readOnlySeg_footprintSound _ _, rfl, rfl⟩
  case localCopy1C7Quiet => subst hst; exact ⟨localCopySeg_footprintSound l p r 1, rfl, rfl⟩
  all_goals (try split_ifs at hst) <;> subst hst <;> exact ⟨idleSeg_footprintSound _, rfl, rfl⟩

private theorem planCoreOf_step_props (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent)
    {st : PlanStep} (hst : st ∈ planCoreOf dropRelay K flags p a) :
    st.seg.FootprintSound ∧ st.seg.agent = a ∧ st.emit.actor = a := by
  rw [planCoreOf_eq] at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; simp at hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      dsimp only at hst
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact pushFlagStep_props flags p r _ _
    · simp only [↓reduceIte] at ha; subst ha
      dsimp only at hst
      rw [metaCorePlan_eq_map] at hst
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact metaCoreStep_props dropRelay flags p r _ _

private theorem metaCoreStep_noComplete (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 59) (t : Transfer) : (metaCoreStep dropRelay flags p r l s).emit.event ≠ .complete t := by
  unfold metaCoreStep
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte]
    unfold metaNoIntraStep metaFlagStep; generalize metaStepKind (embedNoIntra s) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]
  · simp only [↓reduceIte]
    unfold metaNoIntraDropRelayStep metaNoIntraStepKind metaNoIntraStep metaFlagStep
    generalize metaStepKind (embedNoIntra s) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]

private theorem pushFlagStep_noComplete (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    (t : Transfer) : (pushFlagStep flags p r l s).emit.event ≠ .complete t := by
  unfold pushFlagStep; generalize pushStepKind s = kind
  cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep]

private theorem metaCoreStep_transfer_noBar (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 59) {t : Transfer} (ht : (metaCoreStep dropRelay flags p r l s).emit.event = .initiate t)
    {b : Bump} (hb : t.completion = some b) : ¬ b.counter.IsBarrier := by
  unfold metaCoreStep at ht
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at ht
    unfold metaNoIntraStep metaFlagStep at ht
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at ht <;> dsimp only at ht <;>
      (try split_ifs at ht) <;> simp [mkStep] at ht
    all_goals subst ht; simp [splitPut, offsetPut, fwdPut] at hb; subst hb; exact id
  · simp only [↓reduceIte] at ht
    unfold metaNoIntraDropRelayStep metaNoIntraStepKind metaNoIntraStep metaFlagStep at ht
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at ht <;> dsimp only at ht <;>
      (try split_ifs at ht) <;> simp [mkStep] at ht
    all_goals subst ht; simp [splitPut, offsetPut, fwdPut] at hb; subst hb; exact id

private theorem pushFlagStep_transfer_noBar (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    {t : Transfer} (ht : (pushFlagStep flags p r l s).emit.event = .initiate t)
    {b : Bump} (hb : t.completion = some b) : ¬ b.counter.IsBarrier := by
  unfold pushFlagStep at ht
  cases hk : pushStepKind s <;> rw [hk] at ht <;> dsimp only at ht <;> (try split_ifs at ht) <;> simp [mkStep] at ht
  all_goals subst ht; simp [dataPut] at hb; subst hb; exact id

private theorem planCoreOf_transfer_not_barrier (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params)
    (a : Agent) {st : PlanStep} (hst : st ∈ planCoreOf dropRelay K flags p a) {t : Transfer}
    (ht : st.emit.event = .initiate t) {b : Bump} (hb : t.completion = some b) :
    ¬ b.counter.IsBarrier := by
  rw [planCoreOf_eq] at hst
  cases hr : agentRole a with
  | none => rw [hr] at hst; simp at hst
  | some pair =>
    rw [hr] at hst; rcases pair with ⟨isMeta, r⟩
    cases isMeta
    · dsimp only at hst
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact pushFlagStep_transfer_noBar flags p r _ _ ht hb
    · dsimp only at hst
      rw [metaCorePlan_eq_map] at hst
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hst
      exact metaCoreStep_transfer_noBar dropRelay flags p r _ _ ht hb

/-- Lightweight cursor/prefix invariant holding for EVERY `K`, `flags`, and `dropRelay`. -/
def PlanPosInvNoIntra (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (s : Config Nat) : Prop :=
  (∀ a, match s.pc a with
    | none =>
      (agentRole a = none ∧ progEmits s.history a = []) ∨
      ((agentRole a).isSome ∧ progEmits s.history a = (planCoreOf dropRelay K flags p a).map PlanStep.emit)
    | some (.ready k) =>
      (agentRole a).isSome ∧ k ≤ (planCoreOf dropRelay K flags p a).length ∧
      progEmits s.history a = ((planCoreOf dropRelay K flags p a).map PlanStep.emit).take k
    | some (.waiting h t cont) =>
      (agentRole a).isSome ∧ ∃ k st, (planCoreOf dropRelay K flags p a)[k]? = some st ∧
        h = st.emit ∧ t = [] ∧ cont = (fun _ => k + 1) ∧
        progEmits s.history a = ((planCoreOf dropRelay K flags p a).map PlanStep.emit).take k) ∧
  (∀ o ∈ s.history, ∀ a, o.program? = some a → (agentRole a).isSome ∧ o.owner = a) ∧
  (∀ o ∈ s.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier)

/-- Closed-form `peBar` arrival count in the first `k` steps of `metaNoIntraPlan K flags p r` (59 steps/round). -/
def metaPeArr59 (withOpen : Bool) (k : Nat) : Nat :=
  if withOpen then
    2 * (k / 59) + (if 12 < k % 59 then 1 else 0) + (if 57 < k % 59 then 1 else 0)
  else
    k / 59 + (if 57 < k % 59 then 1 else 0)

/-- Closed-form `gridBar r` arrival count in the first `k` steps of `metaNoIntraPlan K flags p r` (59 steps/round). -/
def metaGridArr59 (k : Nat) : Nat :=
  3 * (k / 59) + (if 14 < k % 59 then 1 else 0) +
    (if 42 < k % 59 then 1 else 0) + (if 55 < k % 59 then 1 else 0)

private theorem metaCoreStep_bar_bump (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 59) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (metaCoreStep dropRelay flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    (c = peBar ∧ b = ⟨peBar, .add, 1, .shmem .release⟩ ∧
      ((flags.withOpenPeBar = true ∧ s.val = 12) ∨ s.val = 57)) ∨
    (c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧
      (s.val = 14 ∨ s.val = 42 ∨ s.val = 55)) := by
  have hval := metaNoIntraStepKind_stepValNoIntra s
  have hneIntra := metaNoIntraStepKind_ne_intraBar s
  unfold metaCoreStep at hb
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at hb
    unfold metaNoIntraStep metaFlagStep at hb
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hb hval hneIntra <;> dsimp only at hb <;>
      (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
    case intraBarBump => exact absurd rfl hneIntra.1
    all_goals
      subst hb; subst hbc
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval; first | (left; exact ⟨by assumption, hval.symm⟩) | (right; exact hval.symm))
      | (right; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval; omega)
  · simp only [↓reduceIte] at hb
    unfold metaNoIntraDropRelayStep metaNoIntraStepKind metaNoIntraStep metaFlagStep at hb
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hb hval hneIntra <;> dsimp only at hb <;>
      (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
    case intraBarBump => exact absurd rfl hneIntra.1
    all_goals
      subst hb; subst hbc
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval; first | (left; exact ⟨by assumption, hval.symm⟩) | (right; exact hval.symm))
      | (right; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval; omega)

private theorem pushFlagStep_bar_bump (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 27) {c : Counter} (hc : c.IsBarrier) {b : Bump}
    (hb : (pushFlagStep flags p r l s).emit.event.bump? = some b) (hbc : b.counter = c) :
    c = gridBar r ∧ b = ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ ∧
      (s.val = 0 ∨ s.val = 12 ∨ s.val = 25) := by
  have hval := pushStepKind_stepVal s
  unfold pushFlagStep at hb
  cases hk : pushStepKind s <;> rw [hk] at hb hval <;> dsimp only at hb <;>
    (try split_ifs at hb) <;> simp [mkStep, Event.bump?] at hb
  all_goals
    subst hb; subst hbc
    first
    | (simp [Counter.IsBarrier] at hc; done)
    | (refine ⟨rfl, rfl, ?_⟩; simp [PushStepKind.stepVal] at hval; omega)

private theorem metaCoreStep_bar_wait (dropRelay : Bool) (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 59) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (metaCoreStep dropRelay flags p r l s).emit.event = .wait c cmp n m) :
    (c = peBar ∧ cmp = .ge ∧
      ((flags.withOpenPeBar = true ∧ s.val = 13 ∧ n = (2 * l + 1) * 4) ∨
       (s.val = 58 ∧ n = peCloseThresh flags.withOpenPeBar l))) ∨
    (c = gridBar r ∧ cmp = .ge ∧
      ((s.val = 15 ∧ n = (3 * l + 1) * 2) ∨
       (s.val = 43 ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 56 ∧ n = (3 * l + 3) * 2))) := by
  have hval := metaNoIntraStepKind_stepValNoIntra s
  have hneIntra := metaNoIntraStepKind_ne_intraBar s
  unfold metaCoreStep at hw
  cases dropRelay
  · simp only [Bool.false_eq_true, ↓reduceIte] at hw
    unfold metaNoIntraStep metaFlagStep at hw
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hw hval hneIntra <;> dsimp only at hw <;>
      (try split_ifs at hw) <;> simp [mkStep] at hw
    case intraBarWait => exact absurd rfl hneIntra.2
    all_goals
      rcases hw with ⟨rfl, rfl, rfl, rfl⟩
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval;
         first | (left; exact ⟨by assumption, hval.symm, rfl⟩) | (right; exact ⟨hval.symm, rfl⟩))
      | (right; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval;
         first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))
  · simp only [↓reduceIte] at hw
    unfold metaNoIntraDropRelayStep metaNoIntraStepKind metaNoIntraStep metaFlagStep at hw
    cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hw hval hneIntra <;> dsimp only at hw <;>
      (try split_ifs at hw) <;> simp [mkStep] at hw
    case intraBarWait => exact absurd rfl hneIntra.2
    all_goals
      rcases hw with ⟨rfl, rfl, rfl, rfl⟩
      first
      | (simp [Counter.IsBarrier] at hc; done)
      | (left; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval;
         first | (left; exact ⟨by assumption, hval.symm, rfl⟩) | (right; exact ⟨hval.symm, rfl⟩))
      | (right; refine ⟨rfl, rfl, ?_⟩; simp [stepValNoIntra] at hval;
         first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))

private theorem pushFlagStep_bar_wait (flags : FwdFlags) (p : Params) (r : Fin 4) (l : Nat)
    (s : Fin 27) {c : Counter} (hc : c.IsBarrier) {cmp n m}
    (hw : (pushFlagStep flags p r l s).emit.event = .wait c cmp n m) :
    c = gridBar r ∧ cmp = .ge ∧
      ((s.val = 1 ∧ n = (3 * l + 1) * 2) ∨
       (s.val = 13 ∧ n = (3 * l + 2) * 2) ∨
       (s.val = 26 ∧ n = (3 * l + 3) * 2)) := by
  have hval := pushStepKind_stepVal s
  unfold pushFlagStep at hw
  cases hk : pushStepKind s <;> rw [hk] at hw hval <;> dsimp only at hw <;>
    (try split_ifs at hw) <;> simp [mkStep] at hw
  all_goals
    rcases hw with ⟨rfl, rfl, rfl, rfl⟩
    first
    | (simp [Counter.IsBarrier] at hc; done)
    | (refine ⟨rfl, rfl, ?_⟩; simp [PushStepKind.stepVal] at hval;
       first | (left; exact ⟨hval.symm, rfl⟩) | (right; left; exact ⟨hval.symm, rfl⟩) | (right; right; exact ⟨hval.symm, rfl⟩))

private theorem peBar_ne_gridBar (r : Fin 4) : peBar ≠ gridBar r := by
  fin_cases r <;> simp [peBar, gridBar]

private theorem gridBar_inj {r₁ r₂ : Fin 4} (h : gridBar r₁ = gridBar r₂) : r₁ = r₂ := by
  fin_cases r₁ <;> fin_cases r₂ <;> simp_all [gridBar]

private theorem metaPeArr59_succ (withOpen : Bool) (em : Nat) :
    metaPeArr59 withOpen (em + 1) = metaPeArr59 withOpen em +
      (if (withOpen = true ∧ em % 59 = 12) ∨ em % 59 = 57 then 1 else 0) := by
  unfold metaPeArr59
  cases withOpen <;> simp only [Bool.false_eq_true, ↓reduceIte, false_and, false_or, true_and]
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    rw [hdiv, hmod]; split_ifs <;> omega
  · have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
    have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
    rw [hdiv, hmod]; split_ifs <;> omega

private theorem metaGridArr59_succ_early (em : Nat) :
    metaGridArr59 (em + 1) = metaGridArr59 em + (if em % 59 = 14 ∨ em % 59 = 42 ∨ em % 59 = 55 then 1 else 0) := by
  unfold metaGridArr59
  have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
  have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem pushGridArr_succ_early (em : Nat) :
    pushGridArr (em + 1) = pushGridArr em + (if em % 27 = 0 ∨ em % 27 = 12 ∨ em % 27 = 25 then 1 else 0) := by
  unfold pushGridArr
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem countP_metaCorePlan_bar (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {c : Counter} (hc : c.IsBarrier) (k : Nat) (hk : k ≤ K * 59) :
    (((metaCorePlan dropRelay K flags p r).take k).map fun st => (metaCta r, st.emit.event)).countP
      (fun e => e.1 = metaCta r ∧ e.2.bump?.map Bump.counter = some c) =
      if c = peBar then metaPeArr59 flags.withOpenPeBar k
      else if c = gridBar r then metaGridArr59 k
      else 0 := by
  induction k with
  | zero =>
    simp [metaPeArr59, metaGridArr59]
  | succ k ih =>
    have hlt : k < K * 59 := by omega
    have htake : (metaCorePlan dropRelay K flags p r).take (k + 1) =
        (metaCorePlan dropRelay K flags p r).take k ++ [metaCoreStep dropRelay flags p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩] := by
      rw [List.take_add_one, metaCorePlan_getElem?, if_pos hlt]; rfl
    rw [htake, List.map_append, List.countP_append, ih (by omega)]
    simp only [List.map_cons, List.map_nil, List.countP_cons, List.countP_nil, true_and]
    set s : Fin 59 := ⟨k % 59, Nat.mod_lt _ (by decide)⟩
    by_cases hpe : c = peBar
    · subst hpe
      simp only [↓reduceIte, metaPeArr59_succ]
      by_cases hb : (metaCoreStep dropRelay flags p r (k / 59) s).emit.event.bump?.map Bump.counter = some peBar
      · obtain ⟨b, hbm, hbc⟩ := Option.map_eq_some_iff.mp hb
        rcases metaCoreStep_bar_bump dropRelay flags p r (k / 59) s hc hbm hbc with ⟨_, _, hcond⟩ | ⟨hne, _⟩
        · have hcond' : (flags.withOpenPeBar = true ∧ k % 59 = 12) ∨ k % 59 = 57 := hcond
          rw [if_pos hcond', decide_eq_true hb, if_pos rfl]
        · exact absurd hne (peBar_ne_gridBar r)
      · rw [decide_eq_false hb, if_neg (by simp)]
        have hnc : ¬ ((flags.withOpenPeBar = true ∧ k % 59 = 12) ∨ k % 59 = 57) := by
          rintro (⟨ho, h12⟩ | h57)
          · apply hb
            have hsEq : s = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq]; cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, ho, mkStep, Event.bump?]
          · apply hb
            have hsEq : s = ⟨57, by decide⟩ := Fin.ext h57
            rw [hsEq]; cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?]
        rw [if_neg hnc]; try omega
    · simp only [hpe, ↓reduceIte]
      by_cases hgr : c = gridBar r
      · subst hgr
        simp only [↓reduceIte, metaGridArr59_succ_early]
        by_cases hb : (metaCoreStep dropRelay flags p r (k / 59) s).emit.event.bump?.map Bump.counter = some (gridBar r)
        · obtain ⟨b, hbm, hbc⟩ := Option.map_eq_some_iff.mp hb
          rcases metaCoreStep_bar_bump dropRelay flags p r (k / 59) s hc hbm hbc with ⟨hne, _⟩ | ⟨_, _, hs⟩
          · exact absurd hne.symm (peBar_ne_gridBar r)
          · have hs' : k % 59 = 14 ∨ k % 59 = 42 ∨ k % 59 = 55 := hs
            rw [if_pos hs', decide_eq_true hb, if_pos rfl]
        · rw [decide_eq_false hb, if_neg (by simp)]
          have hnc : ¬ (k % 59 = 14 ∨ k % 59 = 42 ∨ k % 59 = 55) := by
            rintro (h14 | h42 | h55)
            · apply hb; have hsEq : s = ⟨14, by decide⟩ := Fin.ext h14
              rw [hsEq]; cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, Event.bump?]
            · apply hb; have hsEq : s = ⟨42, by decide⟩ := Fin.ext h42
              rw [hsEq]; cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?]
            · apply hb; have hsEq : s = ⟨55, by decide⟩ := Fin.ext h55
              rw [hsEq]; cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?]
          rw [if_neg hnc]; try omega
      · simp only [hgr, ↓reduceIte]
        have hnb : ¬ ((metaCoreStep dropRelay flags p r (k / 59) s).emit.event.bump?.map Bump.counter = some c) := by
          intro hb
          obtain ⟨b, hbm, hbc⟩ := Option.map_eq_some_iff.mp hb
          rcases metaCoreStep_bar_bump dropRelay flags p r (k / 59) s hc hbm hbc with ⟨h1, _⟩ | ⟨h1, _⟩
          · exact hpe h1
          · exact hgr h1
        rw [decide_eq_false hnb]; simp

private theorem countP_pushPlan_bar (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {c : Counter} (hc : c.IsBarrier) (k : Nat) (hk : k ≤ K * 27) :
    (((pushPlan K flags p r).take k).map fun st => (pushCta r, st.emit.event)).countP
      (fun e => e.1 = pushCta r ∧ e.2.bump?.map Bump.counter = some c) =
      if c = gridBar r then pushGridArr k else 0 := by
  induction k with
  | zero => simp [pushGridArr]
  | succ k ih =>
    have hlt : k < K * 27 := by omega
    have htake : (pushPlan K flags p r).take (k + 1) =
        (pushPlan K flags p r).take k ++ [pushFlagStep flags p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩] := by
      rw [List.take_add_one, pushPlan_getElem?, if_pos hlt]; rfl
    rw [htake, List.map_append, List.countP_append, ih (by omega)]
    simp only [List.map_cons, List.map_nil, List.countP_cons, List.countP_nil, true_and]
    set s : Fin 27 := ⟨k % 27, Nat.mod_lt _ (by decide)⟩
    by_cases hgr : c = gridBar r
    · subst hgr
      simp only [↓reduceIte, pushGridArr_succ_early]
      by_cases hb : (pushFlagStep flags p r (k / 27) s).emit.event.bump?.map Bump.counter = some (gridBar r)
      · obtain ⟨b, hbm, hbc⟩ := Option.map_eq_some_iff.mp hb
        obtain ⟨_, _, hs⟩ := pushFlagStep_bar_bump flags p r (k / 27) s hc hbm hbc
        have hs' : k % 27 = 0 ∨ k % 27 = 12 ∨ k % 27 = 25 := hs
        rw [if_pos hs', decide_eq_true hb, if_pos rfl]
      · rw [decide_eq_false hb, if_neg (by simp)]
        have hnc : ¬ (k % 27 = 0 ∨ k % 27 = 12 ∨ k % 27 = 25) := by
          rintro (h0 | h12 | h25)
          · apply hb; have hsEq : s = ⟨0, by decide⟩ := Fin.ext h0
            rw [hsEq]; simp [pushFlagStep, pushStepKind, mkStep, Event.bump?]
          · apply hb; have hsEq : s = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq]; simp [pushFlagStep, pushStepKind, mkStep, Event.bump?]
          · apply hb; have hsEq : s = ⟨25, by decide⟩ := Fin.ext h25
            rw [hsEq]; simp [pushFlagStep, pushStepKind, mkStep, Event.bump?]
        rw [if_neg hnc]; try omega
    · simp only [hgr, ↓reduceIte]
      have hnb : ¬ ((pushFlagStep flags p r (k / 27) s).emit.event.bump?.map Bump.counter = some c) := by
        intro hb
        obtain ⟨b, hbm, hbc⟩ := Option.map_eq_some_iff.mp hb
        exact hgr (pushFlagStep_bar_bump flags p r (k / 27) s hc hbm hbc).1
      rw [decide_eq_false hnb]; simp

private theorem mem_take_of_lt {α : Type _} {xs : List α} {j k : Nat} {x : α}
    (hjk : j < k) (hget : xs[j]? = some x) : x ∈ xs.take k := by
  have hlt : j < (xs.take k).length := by
    have hjx : j < xs.length := (List.getElem?_eq_some_iff.mp hget).1
    simp [List.length_take]; omega
  refine List.mem_of_getElem (i := j) (h := hlt) ?_
  rw [List.getElem_take]
  exact Option.some.inj (by rw [← List.getElem?_eq_getElem, hget])

private def StepBarrierOk (a : Agent) (steps : List PlanStep) (k : Nat) (st : PlanStep) : Prop :=
  let pref := (steps.take k).map fun st' => (a, st'.emit.event)
  ∀ c, c.IsBarrier →
    (∀ b, st.emit.event.bump? = some b → b.counter = c →
      ∃ members m, fwdNoIntraBarRoster c = some members ∧ members.Nodup ∧ a ∈ members ∧
        b = ⟨c, .add, 1, m⟩ ∧
        (let arr := pref.countP (fun e => e.1 = a ∧ e.2.bump?.map Bump.counter = some c)
         arr = 0 ∨ ∃ m', (a, .wait c .ge (arr * members.length) m') ∈ pref)) ∧
    (∀ cmp n m members, st.emit.event = .wait c cmp n m → fwdNoIntraBarRoster c = some members →
      a ∈ members ∧ cmp = .ge ∧
        let arr := pref.countP (fun e => e.1 = a ∧ e.2.bump?.map Bump.counter = some c)
        0 < arr ∧ n = arr * members.length)

private theorem metaCorePlan_barrierOk (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (metaCorePlan dropRelay K flags p r)[k]? = some st) :
    StepBarrierOk (metaCta r) (metaCorePlan dropRelay K flags p r) k st := by
  rw [metaCorePlan_getElem?] at hget
  split_ifs at hget with hlt
  cases hget
  set s : Fin 59 := ⟨k % 59, Nat.mod_lt _ (by decide)⟩
  have hrMemPe : metaCta r ∈ peRoster := by fin_cases r <;> decide
  have hrMemGr : metaCta r ∈ gridRoster r := by simp [gridRoster]
  intro c hc
  have hcnt := countP_metaCorePlan_bar dropRelay K flags p r hc k (by omega)
  constructor
  · intro b hb hbc
    rcases metaCoreStep_bar_bump dropRelay flags p r (k / 59) s hc hb hbc with
      ⟨rfl, hbeq, ⟨ho, h12⟩ | h57⟩ | ⟨rfl, hbeq, h14 | h42 | h55⟩
    · have h12' : k % 59 = 12 := h12
      refine ⟨peRoster, .shmem .release, fwdNoIntraBarRoster_peBar, peRoster_nodup, hrMemPe, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_pos rfl]
      simp only [metaPeArr59, ho, ↓reduceIte, h12', show ¬ (12 < 12) by omega, show ¬ (57 < 12) by omega, Nat.add_zero]
      cases hdiv : k / 59 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaCoreStep dropRelay flags p r l' ⟨58, by decide⟩,
          mem_take_of_lt (j := l' * 59 + 58) (by omega) ?_, ?_⟩⟩
        · rw [metaCorePlan_getElem?, if_pos (by omega)]
          have hd : (l' * 59 + 58) / 59 = l' := by omega
          have hm : (l' * 59 + 58) % 59 = 58 := by omega
          simp [hd, hm]
        · cases dropRelay <;> (simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, peCloseThresh, ho, mkStep, peRoster]; try omega)
    · have h57' : k % 59 = 57 := h57
      refine ⟨peRoster, .shmem .release, fwdNoIntraBarRoster_peBar, peRoster_nodup, hrMemPe, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_pos rfl]
      cases ho : flags.withOpenPeBar with
      | true =>
        simp only [metaPeArr59, ho, ↓reduceIte, h57', show 12 < 57 by decide, show ¬ (57 < 57) by omega, Nat.add_zero]
        right
        refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaCoreStep dropRelay flags p r (k / 59) ⟨13, by decide⟩,
          mem_take_of_lt (j := (k / 59) * 59 + 13) (by omega) ?_, ?_⟩⟩
        · rw [metaCorePlan_getElem?, if_pos (by omega)]
          have hd : ((k / 59) * 59 + 13) / 59 = k / 59 := by omega
          have hm : ((k / 59) * 59 + 13) % 59 = 13 := by omega
          simp [hd, hm]
        · cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, ho, mkStep, peRoster]
      | false =>
        simp only [metaPeArr59, ho, Bool.false_eq_true, ↓reduceIte, h57', show ¬ (57 < 57) by omega, Nat.add_zero]
        cases hdiv : k / 59 with
        | zero => left; rfl
        | succ l' =>
          right
          refine ⟨.shmem .acquire, List.mem_map.mpr ⟨metaCoreStep dropRelay flags p r l' ⟨58, by decide⟩,
            mem_take_of_lt (j := l' * 59 + 58) (by omega) ?_, ?_⟩⟩
          · rw [metaCorePlan_getElem?, if_pos (by omega)]
            have hd : (l' * 59 + 58) / 59 = l' := by omega
            have hm : (l' * 59 + 58) % 59 = 58 := by omega
            simp [hd, hm]
          · cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, peCloseThresh, ho, mkStep, peRoster]
    · have h14' : k % 59 = 14 := h14
      refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrMemGr, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_neg (peBar_ne_gridBar r).symm, if_pos rfl]
      simp only [metaGridArr59, h14', show ¬ (14 < 14) by omega, show ¬ (42 < 14) by omega,
        show ¬ (55 < 14) by omega, Nat.add_zero]
      cases hdiv : k / 59 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaCoreStep dropRelay flags p r l' ⟨56, by decide⟩,
          mem_take_of_lt (j := l' * 59 + 56) (by omega) ?_, ?_⟩⟩
        · rw [metaCorePlan_getElem?, if_pos (by omega)]
          have hd : (l' * 59 + 56) / 59 = l' := by omega
          have hm : (l' * 59 + 56) % 59 = 56 := by omega
          simp [hd, hm]
        · cases dropRelay <;> (simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, gridRoster]; try omega)
    · have h42' : k % 59 = 42 := h42
      refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrMemGr, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_neg (peBar_ne_gridBar r).symm, if_pos rfl]
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaCoreStep dropRelay flags p r (k / 59) ⟨15, by decide⟩,
        mem_take_of_lt (j := (k / 59) * 59 + 15) (by omega) ?_, ?_⟩⟩
      · rw [metaCorePlan_getElem?, if_pos (by omega)]
        have hd : ((k / 59) * 59 + 15) / 59 = k / 59 := by omega
        have hm : ((k / 59) * 59 + 15) % 59 = 15 := by omega
        simp [hd, hm]
      · cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, gridRoster, metaGridArr59, h42']
    · have h55' : k % 59 = 55 := h55
      refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrMemGr, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_neg (peBar_ne_gridBar r).symm, if_pos rfl]
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨metaCoreStep dropRelay flags p r (k / 59) ⟨43, by decide⟩,
        mem_take_of_lt (j := (k / 59) * 59 + 43) (by omega) ?_, ?_⟩⟩
      · rw [metaCorePlan_getElem?, if_pos (by omega)]
        have hd : ((k / 59) * 59 + 43) / 59 = k / 59 := by omega
        have hm : ((k / 59) * 59 + 43) % 59 = 43 := by omega
        simp [hd, hm]
      · cases dropRelay <;> simp [metaCoreStep, metaNoIntraDropRelayStep, metaNoIntraStepKind, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, gridRoster, metaGridArr59, h55']
  · intro cmp n m members hw hros
    rcases metaCoreStep_bar_wait dropRelay flags p r (k / 59) s hc hw with
      ⟨rfl, rfl, ⟨ho, h13, rfl⟩ | ⟨h58, rfl⟩⟩ | ⟨rfl, rfl, ⟨h15, rfl⟩ | ⟨h43, rfl⟩ | ⟨h56, rfl⟩⟩
    · have h13' : k % 59 = 13 := h13
      rw [fwdNoIntraBarRoster_peBar] at hros; cases hros
      dsimp only; rw [hcnt, if_pos rfl]
      refine ⟨hrMemPe, rfl, ?_, ?_⟩ <;> simp [metaPeArr59, ho, h13', peRoster]
    · have h58' : k % 59 = 58 := h58
      rw [fwdNoIntraBarRoster_peBar] at hros; cases hros
      dsimp only; rw [hcnt, if_pos rfl]
      cases ho : flags.withOpenPeBar <;>
        (refine ⟨hrMemPe, rfl, ?_, ?_⟩ <;> simp [metaPeArr59, peCloseThresh, ho, h58', peRoster] <;> try omega)
    · have h15' : k % 59 = 15 := h15
      rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      dsimp only; rw [hcnt, if_neg (peBar_ne_gridBar r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [metaGridArr59, h15', gridRoster]
    · have h43' : k % 59 = 43 := h43
      rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      dsimp only; rw [hcnt, if_neg (peBar_ne_gridBar r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [metaGridArr59, h43', gridRoster]
    · have h56' : k % 59 = 56 := h56
      rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      dsimp only; rw [hcnt, if_neg (peBar_ne_gridBar r).symm, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [metaGridArr59, h56', gridRoster]

private theorem pushPlan_barrierOk (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4)
    {k : Nat} {st : PlanStep} (hget : (pushPlan K flags p r)[k]? = some st) :
    StepBarrierOk (pushCta r) (pushPlan K flags p r) k st := by
  rw [pushPlan_getElem?] at hget
  split_ifs at hget with hlt
  cases hget
  set s : Fin 27 := ⟨k % 27, Nat.mod_lt _ (by decide)⟩
  have hrMemGr : pushCta r ∈ gridRoster r := by simp [gridRoster]
  intro c hc
  have hcnt := countP_pushPlan_bar K flags p r hc k (by omega)
  constructor
  · intro b hb hbc
    obtain ⟨rfl, hbeq, h0 | h12 | h25⟩ := pushFlagStep_bar_bump flags p r (k / 27) s hc hb hbc
    · have h0' : k % 27 = 0 := h0
      refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrMemGr, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_pos rfl]
      simp only [pushGridArr, h0', show ¬ (0 < 0) by omega, show ¬ (12 < 0) by omega,
        show ¬ (25 < 0) by omega, Nat.add_zero]
      cases hdiv : k / 27 with
      | zero => left; simp
      | succ l' =>
        right
        refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r l' ⟨26, by decide⟩,
          mem_take_of_lt (j := l' * 27 + 26) (by omega) ?_, ?_⟩⟩
        · rw [pushPlan_getElem?, if_pos (by omega)]
          have hd : (l' * 27 + 26) / 27 = l' := by omega
          have hm : (l' * 27 + 26) % 27 = 26 := by omega
          simp [hd, hm]
        · simp [pushFlagStep, pushStepKind, mkStep, gridRoster]; try omega
    · have h12' : k % 27 = 12 := h12
      refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrMemGr, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_pos rfl]
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r (k / 27) ⟨1, by decide⟩,
        mem_take_of_lt (j := (k / 27) * 27 + 1) (by omega) ?_, ?_⟩⟩
      · rw [pushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 27) * 27 + 1) / 27 = k / 27 := by omega
        have hm : ((k / 27) * 27 + 1) % 27 = 1 := by omega
        simp [hd, hm]
      · simp [pushFlagStep, pushStepKind, mkStep, gridRoster, pushGridArr, h12']
    · have h25' : k % 27 = 25 := h25
      refine ⟨gridRoster r, .atomic .gpu .release, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, hrMemGr, hbeq, ?_⟩
      dsimp only; rw [hcnt, if_pos rfl]
      right
      refine ⟨.atomic .gpu .acquire, List.mem_map.mpr ⟨pushFlagStep flags p r (k / 27) ⟨13, by decide⟩,
        mem_take_of_lt (j := (k / 27) * 27 + 13) (by omega) ?_, ?_⟩⟩
      · rw [pushPlan_getElem?, if_pos (by omega)]
        have hd : ((k / 27) * 27 + 13) / 27 = k / 27 := by omega
        have hm : ((k / 27) * 27 + 13) % 27 = 13 := by omega
        simp [hd, hm]
      · simp [pushFlagStep, pushStepKind, mkStep, gridRoster, pushGridArr, h25']
  · intro cmp n m members hw hros
    obtain ⟨rfl, rfl, ⟨h1, rfl⟩ | ⟨h13, rfl⟩ | ⟨h26, rfl⟩⟩ := pushFlagStep_bar_wait flags p r (k / 27) s hc hw
    · have h1' : k % 27 = 1 := h1
      rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      dsimp only; rw [hcnt, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArr, h1', gridRoster]
    · have h13' : k % 27 = 13 := h13
      rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      dsimp only; rw [hcnt, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArr, h13', gridRoster]
    · have h26' : k % 27 = 26 := h26
      rw [fwdNoIntraBarRoster_gridBar] at hros; cases hros
      dsimp only; rw [hcnt, if_pos rfl]
      refine ⟨hrMemGr, rfl, ?_, ?_⟩ <;> simp [pushGridArr, h26', gridRoster]

private theorem planCoreOf_barrierOk (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent)
    {k : Nat} {st : PlanStep} (hget : (planCoreOf dropRelay K flags p a)[k]? = some st) :
    StepBarrierOk a (planCoreOf dropRelay K flags p a) k st := by
  rw [planCoreOf_eq] at hget ⊢
  cases hr : agentRole a with
  | none => rw [hr] at hget; simp at hget
  | some pair =>
    rw [hr] at hget; rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta
    · simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      exact pushPlan_barrierOk K flags p r hget
    · simp only [↓reduceIte] at ha; subst ha
      exact metaCorePlan_barrierOk dropRelay K flags p r hget

private theorem rosterDiscipline_append_one {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hpre : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have heq' : tr ++ [x] = pre ++ [y] := by simpa using heq
    have htr : tr = pre := List.append_inj_left' heq' rfl
    have hxy : x = y := (List.cons.inj (List.append_inj_right' heq' rfl)).1
    subst htr; subst hxy; exact hnew c hc
  | append_singleton post' z =>
    have heq' : tr ++ [x] = (pre ++ y :: post') ++ [z] := by simpa [List.append_assoc] using heq
    exact hpre pre y post' (List.append_inj_left' heq' rfl) c hc

private theorem trace_arrivals_eq_progEmits {dropRelay K flags p s a c}
    (hinv : PlanPosInvNoIntra dropRelay K flags p s) (hc : c.IsBarrier)
    (hdeliv : ∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) :
    Trace.arrivals s.trace a c =
      ((progEmits s.history a).map (fun e => (a, e.event))).countP
        (fun x => decide (x.1 = a ∧ x.2.bump?.map Bump.counter = some c)) := by
  unfold Trace.arrivals Machine.trace progEmits
  have hown := hinv.2.1; clear hinv
  generalize s.history = hist at hown hdeliv ⊢
  induction hist with
  | nil => rfl
  | cons o os ih =>
    specialize ih (fun o' ho' => hown o' (List.mem_cons_of_mem _ ho'))
      (fun o' ho' => hdeliv o' (List.mem_cons_of_mem _ ho'))
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a' t st =>
      have hnb : ¬ (a' = a ∧ (Event.complete t).bump?.map Bump.counter = some c) := by
        rintro ⟨_, hb⟩
        simp only [Event.bump?, Option.map_eq_some_iff] at hb
        obtain ⟨b, htb, rfl⟩ := hb
        exact hdeliv (.delivered a' t st) List.mem_cons_self a' t st b rfl htb hc
      simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons]
      rw [if_neg (by simpa using hnb)]; exact ih
    | issued prog e =>
      have heqActor : e.actor = prog := (hown (.issued prog e) List.mem_cons_self prog rfl).2
      by_cases hp : prog = a
      · subst hp
        simp only [List.filterMap_cons, Occurrence.event?, ↓reduceIte, List.map_cons,
          List.countP_cons, heqActor]
        exact congrArg (· + _) ih
      · simp only [List.filterMap_cons, Occurrence.event?, hp, ↓reduceIte, List.countP_cons, heqActor]
        rw [if_neg (by simp)]; exact ih

private theorem mem_trace_of_mem_progEmits {dropRelay K flags p s a e}
    (hinv : PlanPosInvNoIntra dropRelay K flags p s) (he : e ∈ progEmits s.history a) :
    (a, e.event) ∈ s.trace := by
  unfold progEmits at he
  obtain ⟨o, ho, hsome⟩ := List.mem_filterMap.mp he
  cases o with
  | segment _ _ _ | delivered _ _ _ => simp at hsome
  | issued prog x =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hsome
    obtain ⟨rfl, rfl⟩ := hsome
    have hact : x.actor = prog := (hinv.2.1 _ ho prog rfl).2
    exact List.mem_filterMap.mpr ⟨.issued prog x, ho, by simp [Occurrence.event?, hact]⟩

private theorem planPos_and_roster_run (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (coreLaunch dropRelay K flags reach p w) ((coreLaunch dropRelay K flags reach p w).initial init) sched f) :
    PlanPosInvNoIntra dropRelay K flags p f ∧
    (∀ o ∈ f.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
    RosterDiscipline (coreLaunch dropRelay K flags reach p w) f.trace := by
  have hprog_next : ∀ a pc x, ((coreLaunch dropRelay K flags reach p w).program a).next pc x =
      match (planCoreOf dropRelay K flags p a)[pc]? with
      | some st => .emitGroup st.emit [] (fun _ => pc + 1)
      | none => .finish := fun a pc x => by cases dropRelay <;> rfl
  have hrosEq : (coreLaunch dropRelay K flags reach p w).roster = fwdNoIntraBarRoster := by
    cases dropRelay <;> rfl
  have hinit0 : ∀ c : Counter, c.IsBarrier → (coreLaunch dropRelay K flags reach p w).initialCount c = 0 := by
    intro c hc; cases c with
    | word _ => simp [Counter.IsBarrier] at hc
    | phase _ | rendezvous _ | delivered _ => cases dropRelay <;> simp [Launch.initialCount, coreLaunch, fwdNoIntraBarLaunch, fwdNoIntraBarDropRelayWaitLaunch]
  suffices h : ∀ {s t : Config Nat} {cs}, Run (coreLaunch dropRelay K flags reach p w) s cs t →
      (PlanPosInvNoIntra dropRelay K flags p s ∧
       (∀ o ∈ s.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline (coreLaunch dropRelay K flags reach p w) s.trace) →
      (PlanPosInvNoIntra dropRelay K flags p t ∧
       (∀ o ∈ t.history, ∀ a' t st b, o = .delivered a' t st → t.completion = some b → ¬ b.counter.IsBarrier) ∧
       RosterDiscipline (coreLaunch dropRelay K flags reach p w) t.trace) by
    refine h run ⟨⟨?_, by simp [Launch.initial], by simp [Launch.initial]⟩,
      by simp [Launch.initial], fun pre x post heq => by simp [Launch.initial, Machine.trace] at heq⟩
    intro a
    have hst : (coreLaunch dropRelay K flags reach p w).start a = if (agentRole a).isSome then some 0 else none := by
      cases dropRelay <;> rfl
    simp only [Launch.initial, hst]
    cases hr : agentRole a <;> simp
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    intro ⟨hpos, hdel, hros⟩
    apply ih
    cases stp with
    | @segment a pc seg mem atPC hcode hown _ _ =>
      have hpa := hpos.1 a; rw [atPC] at hpa
      obtain ⟨hact, hle, hpref⟩ := hpa
      refine ⟨⟨?_, ?_, hpos.2.2⟩, ?_, ?_⟩
      · intro b
        by_cases hba : b = a
        · subst hba; simp only [Function.update_self, hprog_next]
          cases hget : (planCoreOf dropRelay K flags p b)[pc]? with
          | none =>
            simp only [Next.cursor]; right
            have heqLen : pc = (planCoreOf dropRelay K flags p b).length := by
              have := List.getElem?_eq_none_iff.mp hget; omega
            refine ⟨hact, ?_⟩; rw [progEmits_append, hpref, heqLen]; simp [progEmits]
          | some st =>
            simp only [Next.cursor]
            exact ⟨hact, pc, st, hget, rfl, trivial, rfl, by rw [progEmits_append, hpref]; simp [progEmits]⟩
        · simp only [Function.update_of_ne hba]
          have hpb := hpos.1 b
          cases hpc : s.pc b with
          | none => rw [hpc] at hpb; simpa [progEmits_append, progEmits] using hpb
          | some cur => rw [hpc] at hpb; cases cur <;> simpa [progEmits_append, progEmits] using hpb
      · intro o ho b hprog
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hpos.2.1 o ho b hprog
        · simp [Occurrence.program?] at hprog; subst hprog; exact ⟨hact, rfl⟩
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hdel o ho
        · intro _ _ _ _ heq; cases heq
      · simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hros
    | @fire a h t cont final vals atPC _ fg =>
      have hpa := hpos.1 a; rw [atPC] at hpa
      obtain ⟨hact, k, st', hget, rfl, rfl, rfl, hpref⟩ := hpa
      cases fg with
      | @cons _ _ mem1 pend1 v _ final' _ _ _ _ fire1 rest1 =>
        cases rest1
        have hprops := planCoreOf_step_props dropRelay K flags p a (List.mem_of_getElem? hget)
        have hbarOk := planCoreOf_barrierOk dropRelay K flags p a hget
        have hlt : k < (planCoreOf dropRelay K flags p a).length := (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
        · intro b
          by_cases hba : b = a
          · subst hba
            simp only [Function.update_self]
            refine ⟨hact, by omega, ?_⟩
            rw [progEmits_append, hpref]
            simp only [progEmits, List.filterMap_cons, List.filterMap_nil, ↓reduceIte]
            rw [List.take_add_one, List.getElem?_map, hget]; rfl
          · simp only [Function.update_of_ne hba]
            have hpeq : progEmits (s.history ++ [.issued a st'.emit]) b = progEmits s.history b := by
              rw [progEmits_append]; simp [progEmits, Ne.symm hba]
            have hpb := hpos.1 b
            cases hpc : s.pc b with
            | none => rw [hpc] at hpb; simpa [hpeq] using hpb
            | some cur => rw [hpc] at hpb; cases cur <;> simpa [hpeq] using hpb
        · intro o ho b hprog
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hpos.2.1 o ho b hprog
          · simp [Occurrence.program?] at hprog; subst hprog
            exact ⟨hact, hprops.2.2⟩
        · intro o ho b hb
          generalize hem : st'.emit = em at fire1
          cases fire1 with
          | initiate act tr _ =>
            simp only [List.mem_cons] at ho
            rcases ho with rfl | ho'
            · exact planCoreOf_transfer_not_barrier dropRelay K flags p a (List.mem_of_getElem? hget) (congrArg Emission.event hem) hb
            · exact hpos.2.2 o ho' b hb
          | load | store | update | fence | wait | bump | discardAdd =>
            exact hpos.2.2 o ho b hb
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hdel o ho
          · intro _ _ _ _ heq; cases heq
        · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
            Occurrence.event?, hprops.2.2]
          apply rosterDiscipline_append_one hros
          intro c hc
          have hbar := hbarOk c hc
          have harrEq : Trace.arrivals s.trace a c =
              (((planCoreOf dropRelay K flags p a).take k).map fun st0 => (a, st0.emit.event)).countP
                (fun e => e.1 = a ∧ e.2.bump?.map Bump.counter = some c) := by
            rw [trace_arrivals_eq_progEmits hpos hc hdel, hpref, ← List.map_take, List.map_map]; rfl
          constructor
          · intro b hb hbc
            obtain ⟨members, m, hrm, hnd, ham, hbeq, hprev⟩ := hbar.1 b hb hbc
            refine ⟨members, m, hrosEq ▸ hrm, hnd, hinit0 c hc, ham, hbeq, ?_⟩
            rw [harrEq]
            rcases hprev with h0 | ⟨m', hm'⟩
            · exact Or.inl h0
            · right; refine ⟨m', ?_⟩
              obtain ⟨st0, hst0, hpair⟩ := List.mem_map.mp hm'
              have hEm : st0.emit ∈ progEmits s.history a := by
                rw [hpref, ← List.map_take]; exact List.mem_map.mpr ⟨st0, hst0, rfl⟩
              have htrMem := mem_trace_of_mem_progEmits hpos hEm
              have heqEv : st0.emit.event = .wait c .ge _ m' := congrArg Prod.snd hpair
              simpa [heqEv] using htrMem
          · intro cmp n m members hw hrm
            rw [harrEq]; exact hbar.2 cmp n m members hw (hrosEq ▸ hrm)
    | @deliver pre post o b old hout hbound _ _ _ _ _ =>
      have hnb : ¬ b.counter.IsBarrier := hpos.2.2 o (by rw [hout]; simp) b hbound
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro a'
        have hpa := hpos.1 a'
        have hpeq : progEmits (s.history ++ [.delivered o.owner o.transfer o.start]) a' = progEmits s.history a' := by
          rw [progEmits_append]; simp [progEmits]
        cases hpc : s.pc a' with
        | none => rw [hpc] at hpa; simpa [hpeq] using hpa
        | some cur => rw [hpc] at hpa; cases cur <;> simpa [hpeq] using hpa
      · intro x hx a' hprog
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hpos.2.1 x hx a' hprog
        · simp [Occurrence.program?] at hprog
      · intro x hx b' hb'
        exact hpos.2.2 x (by rw [hout]; simp at hx ⊢; tauto) b' hb'
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hdel x hx
        · intro a' t st b' heq htb; cases heq; rw [hbound] at htb; cases htb; exact hnb
      · simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?]
        apply rosterDiscipline_append_one hros
        intro c hc
        constructor
        · intro b' hb' hbc
          simp only [Event.bump?, hbound, Option.some.injEq] at hb'
          subst hb'; subst hbc; exact absurd hc hnb
        · intro _ _ _ _ hw; cases hw

private theorem coreLaunch_sound (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (coreLaunch dropRelay K flags reach p w) where
  localNext _ _ _ _ _ _ := by cases dropRelay <;> rfl
  footprints a pc := by
    have hseg : ((coreLaunch dropRelay K flags reach p w).program a).segment pc =
        match (planCoreOf dropRelay K flags p a)[pc]? with
        | some st => st.seg
        | none => idleSeg a := by cases dropRelay <;> rfl
    rw [hseg]
    cases hget : (planCoreOf dropRelay K flags p a)[pc]? with
    | none => exact idleSeg_footprintSound a
    | some st => exact (planCoreOf_step_props dropRelay K flags p a (List.mem_of_getElem? hget)).1
  pidLength a c hstart hcta := by
    have hstEq : (coreLaunch dropRelay K flags reach p w).start a = if (agentRole a).isSome then some 0 else none := by
      cases dropRelay <;> rfl
    rw [hstEq] at hstart
    split_ifs at hstart with hr
    · obtain ⟨⟨isMeta, r⟩, hrole⟩ := Option.isSome_iff_exists.mp hr
      have ha := agentRole_eq_some_iff.mp hrole
      cases isMeta <;> simp [metaCta, pushCta] at ha <;> subst ha <;> simp [Agent.cta?] at hcta <;> subst hcta <;>
        (cases dropRelay <;> rfl)
    · cases hstart
  groups a pc mem h t k hnext := by
    have hnx : ((coreLaunch dropRelay K flags reach p w).program a).next pc mem =
        match (planCoreOf dropRelay K flags p a)[pc]? with
        | some st => .emitGroup st.emit [] (fun _ => pc + 1)
        | none => .finish := by cases dropRelay <;> rfl
    rw [hnx] at hnext
    cases hg : (planCoreOf dropRelay K flags p a)[pc]? with
    | none => simp [hg] at hnext
    | some st =>
      simp only [hg, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, fun x hx => ?_⟩
      simp only [List.mem_singleton] at hx; subst hx
      rw [(planCoreOf_step_props dropRelay K flags p a (List.mem_of_getElem? hg)).2.2]
      exact agent_within_refl a
  nestedPath _ _ _ run x hx y hy a hpx hpy := by
    have hinv := (planPos_and_roster_run dropRelay K flags reach p w run).1
    have hx' := (hinv.2.1 x hx a hpx).2
    have hy' := (hinv.2.1 y hy a hpy).2
    rw [hx', hy']; exact Or.inl (agent_within_refl a)
  uniqueThreadPath _ _ _ run x hx _ _ c g t hxo _ a _ hpx _ := by
    have hinv := (planPos_and_roster_run dropRelay K flags reach p w run).1
    obtain ⟨hact, hown⟩ := hinv.2.1 x hx a hpx
    rw [hxo] at hown; subst hown
    simp [agentRole] at hact
  rosters _ _ _ run := (planPos_and_roster_run dropRelay K flags reach p w run).2.2

/-- Unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline` on `peBar` and `gridBar 0..3`,
ZERO `intraBar`!) for `fwdNoIntraBarLaunch` for every `K`, `flags`, and `reach`. -/
theorem fwdNoIntraBar_sound (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (fwdNoIntraBarLaunch K flags reach p w) :=
  coreLaunch_sound false K flags reach p w

theorem multiForwardingNoIntraBar_sound (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (multiForwardingNoIntraBarLaunch K reach p w) :=
  fwdNoIntraBar_sound K .repaired reach p w

theorem forwardingNoIntraBar_sound (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (forwardingNoIntraBarLaunch reach p w) :=
  fwdNoIntraBar_sound 1 .repaired reach p w

/-- Unconditional 7-field `SoundLaunch` for the must-fail control `fwdNoIntraBarDropRelayWaitLaunch`,
establishing that it does not fail for a trivial launch-soundness reason. -/
theorem fwdNoIntraBarDropRelay_sound (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (fwdNoIntraBarDropRelayWaitLaunch K flags reach p w) :=
  coreLaunch_sound true K flags reach p w

/-! ## 3. Transfer tags, ghost state, and step-by-step invariant `FwdNoIntraInv` (`K ≥ 1`, arbitrary `reach`) -/
def txInitStep59 : TxTag → Nat
  | .split l _ d => l * 59 + 16 + 2 * d.val
  | .offset l _ d => l * 59 + 17 + 2 * d.val
  | .data l _ d => l * 27 + (if nodeOf d = 0 then 2 else 7) + (localRankOf d).val
  | .fwd l s d => l * 59 + (if localRankOf d = 0 then 34 else 38) + (nodeOf s).val

private theorem txInitStep59_div_mod (tag : TxTag) :
    (tag.isMeta = true → (txInitStep59 tag) / 59 = tag.launch) ∧
    (tag.isMeta = false → (txInitStep59 tag) / 27 = tag.launch) := by
  cases tag with
  | split l s d => simp [TxTag.isMeta, txInitStep59, TxTag.launch]; omega
  | offset l s d => simp [TxTag.isMeta, txInitStep59, TxTag.launch]; omega
  | data l s d =>
    simp only [TxTag.isMeta, txInitStep59, TxTag.launch, Bool.false_eq_true, false_implies, true_implies, true_and]
    fin_cases d <;> simp [nodeOf, localRankOf] <;> omega
  | fwd l s d =>
    simp only [TxTag.isMeta, txInitStep59, TxTag.launch, true_implies, Bool.true_eq_false, false_implies, and_true]
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> omega

private theorem txInitStep59_lt {K : Nat} (tag : TxTag) (hl : tag.launch < K) :
    (tag.isMeta = true → (txInitStep59 tag) < K * 59) ∧
    (tag.isMeta = false → (txInitStep59 tag) < K * 27) := by
  cases tag with
  | split l s d => simp [TxTag.isMeta, txInitStep59, TxTag.launch] at hl ⊢; omega
  | offset l s d => simp [TxTag.isMeta, txInitStep59, TxTag.launch] at hl ⊢; omega
  | data l s d =>
    simp only [TxTag.isMeta, txInitStep59, TxTag.launch, Bool.false_eq_true, false_implies, true_implies, true_and] at hl ⊢
    fin_cases d <;> simp [nodeOf, localRankOf] <;> omega
  | fwd l s d =>
    simp only [TxTag.isMeta, txInitStep59, TxTag.launch, true_implies, Bool.true_eq_false, false_implies, and_true] at hl ⊢
    fin_cases s <;> fin_cases d <;> simp [nodeOf, localRankOf] <;> omega

private theorem txTag_inj_of_owner_step59 {t₁ t₂ : TxTag}
    (hm : t₁.isMeta = t₂.isMeta) (hr : t₁.rank = t₂.rank) (hs : (txInitStep59 t₁) = (txInitStep59 t₂)) :
    t₁ = t₂ := by
  have hl : t₁.launch = t₂.launch := by
    cases h : t₁.isMeta
    · rw [← (txInitStep59_div_mod t₁).2 h, ← (txInitStep59_div_mod t₂).2 (hm.symm.trans h), hs]
    · rw [← (txInitStep59_div_mod t₁).1 h, ← (txInitStep59_div_mod t₂).1 (hm.symm.trans h), hs]
  cases t₁ with
  | split l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStep59] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.split l₁ s₁) (Fin.ext (by omega))
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStep59] at hl hs; omega
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStep59] at hl hs
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> omega
  | offset l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ => simp only [TxTag.launch, txInitStep59] at hl hs; omega
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStep59] at hl hr hs
      subst hl; subst hr; exact congrArg (TxTag.offset l₁ s₁) (Fin.ext (by omega))
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStep59] at hl hs
      fin_cases s₂ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> omega
  | data l₁ s₁ d₁ =>
    cases t₂ with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [TxTag.isMeta] at hm
    | data l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStep59] at hl hr hs
      subst hl; subst hr
      have hd : d₁ = d₂ := by
        fin_cases d₁ <;> fin_cases d₂ <;> simp [nodeOf, localRankOf] at hs <;> try rfl
        all_goals omega
      subst hd; rfl
  | fwd l₁ s₁ d₁ =>
    cases t₂ with
    | split l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStep59] at hl hs
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> omega
    | offset l₂ s₂ d₂ =>
      simp only [TxTag.launch, txInitStep59] at hl hs
      fin_cases s₁ <;> fin_cases d₁ <;> simp [nodeOf, localRankOf] at hs <;> omega
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd l₂ s₂ d₂ =>
      simp only [TxTag.launch, TxTag.rank, txInitStep59] at hl hr hs
      subst hl
      obtain ⟨hnd, hlrs⟩ := relayOf_eq_iff.mp hr
      have hpair : nodeOf s₁ = nodeOf s₂ ∧ localRankOf d₁ = localRankOf d₂ := by
        fin_cases s₁ <;> fin_cases d₁ <;> fin_cases s₂ <;> fin_cases d₂ <;>
          simp [nodeOf, localRankOf] at hs ⊢ <;> omega
      have hsEq : s₁ = s₂ := by rw [← rankOf_node_local s₁, ← rankOf_node_local s₂, hpair.1, hlrs]
      have hdEq : d₁ = d₂ := by rw [← rankOf_node_local d₁, ← rankOf_node_local d₂, hnd, hpair.2]
      subst hsEq; subst hdEq; rfl

private theorem txInitStep59_step_emit (p : Params) (tag : TxTag) :
    (tag.isMeta = true →
      (metaNoIntraRepStep p tag.rank tag.launch ⟨(txInitStep59 tag) % 59, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) ∧
    (tag.isMeta = false →
      (pushRepStep p tag.rank tag.launch ⟨(txInitStep59 tag) % 27, Nat.mod_lt _ (by decide)⟩).emit =
        ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
  cases tag with
  | split l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * 59 + 16 + 2 * d.val) % 59 = 16 + 2 * d.val := by omega
    simp only [TxTag.rank, TxTag.launch, txInitStep59, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      hm, ↓reduceIte]
    fin_cases d <;> simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep]
  | offset l s d =>
    refine ⟨fun _ => ?_, fun h => by cases h⟩
    have hm : (l * 59 + 17 + 2 * d.val) % 59 = 17 + 2 * d.val := by omega
    simp only [TxTag.rank, TxTag.launch, txInitStep59, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      hm, ↓reduceIte]
    fin_cases d <;> simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep]
  | data l s d =>
    refine ⟨(fun h => by cases h), fun _ => ?_⟩
    simp only [TxTag.rank, TxTag.launch, txInitStep59, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      Bool.false_eq_true, ↓reduceIte]
    have hmod : ∀ b : Nat, b < 27 → (l * 27 + b) % 27 = b := fun b hb => by omega
    fin_cases d <;> simp [nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod, pushRepStep, pushFlagStep, pushStepKind, mkStep]
  | fwd l s d =>
    refine ⟨fun _ => ?_, (fun h => by cases h)⟩
    simp only [TxTag.rank, TxTag.launch, txInitStep59, TxTag.owner, TxTag.isMeta, TxTag.transfer,
      ↓reduceIte]
    have hmod : ∀ b : Nat, b < 59 → (l * 59 + b) % 59 = b := fun b hb => by omega
    fin_cases s <;> fin_cases d <;>
      simp [relayOf, nodeOf, localRankOf, rankOf, Nat.add_assoc, hmod, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep]

private def b2n (b : Bool) : Nat := if b then 1 else 0

def tagInit59 (g : Ghost) (tag : TxTag) : Bool :=
  if tag.isMeta then decide ((txInitStep59 tag) < g.mEmit tag.rank)
  else decide ((txInitStep59 tag) < g.pEmit tag.rank)

def tagInitIdx59 (g : Ghost) (tag : TxTag) : Nat :=
  if tag.isMeta then g.mEmitIdx tag.rank (txInitStep59 tag)
  else g.pEmitIdx tag.rank (txInitStep59 tag)

def peBarCount59 (g : Ghost) : Nat :=
  metaPeArr59 true (g.mEmit 0) + metaPeArr59 true (g.mEmit 1) +
  metaPeArr59 true (g.mEmit 2) + metaPeArr59 true (g.mEmit 3)

def gridBarCount59 (g : Ghost) (r : Fin 4) : Nat :=
  metaGridArr59 (g.mEmit r) + pushGridArr (g.pEmit r)

/-- Number of times `metaCta r` has fired L139 C8 `SET 0` on `sigCellOf r idx`. -/
def sigZeroCnt59 (em : Nat) (idx : Fin 12) : Nat :=
  em / 59 + if idx.val < em % 59 then 1 else 0

/-- Number of times `metaCta rl` has bumped `fwdSigCell (rankOf (nodeOf rl) dLr) (localRankOf rl)`. -/
def fwdBumpCnt59 (em : Nat) (dLr : Fin 2) : Nat :=
  em / 59 + if (if dLr = 0 then 37 else 41) < em % 59 then 1 else 0

/-- Number of times rank `r`'s signal word `sigCellOf r idx` has been written by its peer producer. -/
def sigWriteCnt59 (g : Ghost) (r : Fin 4) (idx : Fin 12) : Nat :=
  if h8 : idx.val < 8 then
    g.metaDelivCnt r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩
  else if h10 : idx.val < 10 then
    relayBumpCnt (g.pEmit (rankOf ⟨idx.val - 8, by omega⟩ (localRankOf r))) (nodeOf r)
  else
    fwdBumpCnt59 (g.mEmit (rankOf (nodeOf r) ⟨idx.val - 10, by omega⟩)) (localRankOf r)

private def pushDelivSum (K : Nat) (g : Ghost) (s : Fin 4) : Nat :=
  ((List.range K).map fun l =>
    b2n (g.deliv (.data l s 0)) + b2n (g.deliv (.data l s 1)) +
    b2n (g.deliv (.data l s 2)) + b2n (g.deliv (.data l s 3))).sum

private def fwdDelivSum (K : Nat) (g : Ghost) (rl : Fin 4) : Nat :=
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  ((List.range K).map fun l =>
    b2n (g.deliv (.fwd l s0 d0)) + b2n (g.deliv (.fwd l s1 d0)) +
    b2n (g.deliv (.fwd l s0 d1)) + b2n (g.deliv (.fwd l s1 d1))).sum

/-- Master step-by-step invariant for `multiForwardingNoIntraBarLaunch K reach p w` (`K ≥ 1`, arbitrary
`reach : ShmemReach`, arbitrary dirty initial signals!). -/
private structure FwdNoIntraInv (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (init : DistState) (g : Ghost) (s : Config Nat) : Prop where
  mBounds : ∀ r : Fin 4, g.mEmit r ≤ g.mSeg r ∧ g.mSeg r ≤ g.mEmit r + 1 ∧ g.mEmit r ≤ K * 59
  pBounds : ∀ r : Fin 4, g.pEmit r ≤ g.pSeg r ∧ g.pSeg r ≤ g.pEmit r + 1 ∧ g.pEmit r ≤ K * 27
  pcMeta : ∀ r : Fin 4,
    (g.mSeg r = g.mEmit r ∧ s.pc (metaCta r) = some (.ready (g.mEmit r))) ∨
    (g.mEmit r < K * 59 ∧ g.mSeg r = g.mEmit r + 1 ∧
      s.pc (metaCta r) = some (.waiting
        (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.mEmit r + 1))) ∨
    (g.mEmit r = K * 59 ∧ g.mSeg r = K * 59 + 1 ∧ s.pc (metaCta r) = none)
  pcPush : ∀ r : Fin 4,
    (g.pSeg r = g.pEmit r ∧ s.pc (pushCta r) = some (.ready (g.pEmit r))) ∨
    (g.pEmit r < K * 27 ∧ g.pSeg r = g.pEmit r + 1 ∧
      s.pc (pushCta r) = some (.waiting
        (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit
        [] (fun _ => g.pEmit r + 1))) ∨
    (g.pEmit r = K * 27 ∧ g.pSeg r = K * 27 + 1 ∧ s.pc (pushCta r) = none)
  pcNone : ∀ a, agentRole a = none → s.pc a = none
  mSegAt : ∀ (r : Fin 4) (k : Nat), k < g.mSeg r →
    g.mSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.mSegIdx r k]? = some (.segment (metaCta r) R W) ∧
      ((k < K * 59 ∧
        R = (metaNoIntraRepStep p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (metaNoIntraRepStep p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 59 ∧ R = ∅ ∧ W = ∅))
  mEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.mEmit r →
    g.mEmitIdx r k < s.history.length ∧
    s.history[g.mEmitIdx r k]? =
      some (.issued (metaCta r) (metaNoIntraRepStep p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩).emit)
  pSegAt : ∀ (r : Fin 4) (k : Nat), k < g.pSeg r →
    g.pSegIdx r k < s.history.length ∧
    ∃ R W, s.history[g.pSegIdx r k]? = some (.segment (pushCta r) R W) ∧
      ((k < K * 27 ∧
        R = (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).seg.reads s.mem ∧
        W = (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).seg.writes s.mem) ∨
       (k = K * 27 ∧ R = ∅ ∧ W = ∅))
  pEmitAt : ∀ (r : Fin 4) (k : Nat), k < g.pEmit r →
    g.pEmitIdx r k < s.history.length ∧
    s.history[g.pEmitIdx r k]? =
      some (.issued (pushCta r) (pushRepStep p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩).emit)
  delivAt : ∀ tag : TxTag, g.deliv tag = true →
    tag.launch < K ∧ (tagInit59 g) tag = true ∧
    g.delivIdx tag < s.history.length ∧ (tagInitIdx59 g) tag < g.delivIdx tag ∧
    s.history[g.delivIdx tag]? = some (.delivered tag.owner (tag.transfer p) ((tagInitIdx59 g) tag))
  mMono : ∀ r : Fin 4,
    (∀ k, k < g.mEmit r → g.mSegIdx r k < g.mEmitIdx r k) ∧
    (∀ k, k + 1 < g.mSeg r → g.mEmitIdx r k < g.mSegIdx r (k + 1))
  pMono : ∀ r : Fin 4,
    (∀ k, k < g.pEmit r → g.pSegIdx r k < g.pEmitIdx r k) ∧
    (∀ k, k + 1 < g.pSeg r → g.pEmitIdx r k < g.pSegIdx r (k + 1))
  histExhaust : ∀ idx x, s.history[idx]? = some x →
    (∃ r k, k < g.mSeg r ∧ idx = g.mSegIdx r k) ∨
    (∃ r k, k < g.mEmit r ∧ idx = g.mEmitIdx r k) ∨
    (∃ r k, k < g.pSeg r ∧ idx = g.pSegIdx r k) ∨
    (∃ r k, k < g.pEmit r ∧ idx = g.pEmitIdx r k) ∨
    (∃ tag, g.deliv tag = true ∧ idx = g.delivIdx tag)
  pendingAll : ∀ o ∈ s.pending,
    ∃ tag : TxTag, tag.launch < K ∧ (tagInit59 g) tag = true ∧ g.deliv tag = false ∧
      o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (tagInitIdx59 g) tag ∧ o.values = none
  pendingOfTag : ∀ tag : TxTag, tag.launch < K → (tagInit59 g) tag = true → g.deliv tag = false →
    ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧ o.start = (tagInitIdx59 g) tag
  pendingNodup : ∀ pre o mid o' post,
    s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start
  cntPeBar : Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount s.trace peBar = (peBarCount59 g)
  cntGridBar : ∀ r : Fin 4,
    Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount s.trace (gridBar r) = (gridBarCount59 g) r
  cntPushDeliv : ∀ r : Fin 4,
    Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount s.trace (.delivered (pushCta r)) = g.pushDelivCnt r
  cntFwdDeliv : ∀ r : Fin 4,
    Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount s.trace (.delivered (metaCta r)) = g.fwdDelivCnt r
  metaDelivEq : ∀ d s0 : Fin 4, ∀ k : Fin 2,
    g.metaDelivCnt d s0 k ≤ K ∧
    ∀ l < K, g.deliv (metaTag l s0 d k) = true ↔ l < g.metaDelivCnt d s0 k
  pushDelivEq : ∀ r : Fin 4, g.pushDelivCnt r = pushDelivSum K g r
  fwdDelivEq : ∀ r : Fin 4, g.fwdDelivCnt r = fwdDelivSum K g r
  -- Barrier & synchronization ordering (NOTE: ZERO `ordIntraBar` — `intraBar` carries NO payload!)
  ordPeOpen : ∀ l r₁ r₂, l * 59 + 13 < g.mEmit r₁ →
    l * 59 + 12 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * 59 + 12) < g.mEmitIdx r₁ (l * 59 + 13)
  ordPeClose : ∀ l r₁ r₂, l * 59 + 58 < g.mEmit r₁ →
    l * 59 + 57 < g.mEmit r₂ ∧ g.mEmitIdx r₂ (l * 59 + 57) < g.mEmitIdx r₁ (l * 59 + 58)
  ordGr1M : ∀ l r, l * 59 + 15 < g.mEmit r →
    l * 27 + 0 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 0) < g.mEmitIdx r (l * 59 + 15)
  ordGr1P : ∀ l r, l * 27 + 1 < g.pEmit r →
    l * 59 + 14 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + 14) < g.pEmitIdx r (l * 27 + 1)
  ordGr2M : ∀ l r, l * 59 + 43 < g.mEmit r →
    l * 27 + 12 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 12) < g.mEmitIdx r (l * 59 + 43)
  ordGr2P : ∀ l r, l * 27 + 13 < g.pEmit r →
    l * 59 + 42 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + 42) < g.pEmitIdx r (l * 27 + 13)
  ordGr3M : ∀ l r, l * 59 + 56 < g.mEmit r →
    l * 27 + 25 < g.pEmit r ∧ g.pEmitIdx r (l * 27 + 25) < g.mEmitIdx r (l * 59 + 56)
  ordGr3P : ∀ l r, l * 27 + 26 < g.pEmit r →
    l * 59 + 55 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + 55) < g.pEmitIdx r (l * 27 + 26)
  ordMetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 59 + 24 + 2 * s0.val + k.val < g.mEmit d →
    g.deliv (metaTag l s0 d k) = true ∧
    g.delivIdx (metaTag l s0 d k) < g.mEmitIdx d (l * 59 + 24 + 2 * s0.val + k.val)
  ordPushQuiet0 : ∀ l (s0 d : Fin 4), nodeOf d = 0 → l * 27 + 5 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 27 + 5)
  ordPushQuiet1 : ∀ l (s0 d : Fin 4), nodeOf d = 1 → l * 27 + 10 < g.pEmit s0 →
    g.deliv (.data l s0 d) = true ∧ g.delivIdx (.data l s0 d) < g.pEmitIdx s0 (l * 27 + 10)
  ordRelayWait : ∀ l (rl : Fin 4) (sn : Fin 2),
    l * 59 + 32 + sn.val < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 27 + (if nodeOf rl = 0 then 6 else 11)
    st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g.mEmitIdx rl (l * 59 + 32 + sn.val)
  ordFwdQuiet0 : ∀ l (rl : Fin 4) (sn : Fin 2), l * 59 + 36 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d0 := rankOf (nodeOf rl) 0
    g.deliv (.fwd l s0 d0) = true ∧ g.delivIdx (.fwd l s0 d0) < g.mEmitIdx rl (l * 59 + 36)
  ordFwdQuiet1 : ∀ l (rl : Fin 4) (sn : Fin 2), l * 59 + 40 < g.mEmit rl →
    let s0 := rankOf sn (localRankOf rl)
    let d1 := rankOf (nodeOf rl) 1
    g.deliv (.fwd l s0 d1) = true ∧ g.delivIdx (.fwd l s0 d1) < g.mEmitIdx rl (l * 59 + 40)
  ordFwdWait : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 59 + 44 + srcLr.val < g.mEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 59 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.mEmitIdx d (l * 59 + 44 + srcLr.val)
  ordPushFwdWait : ∀ l (d : Fin 4) (srcLr : Fin 2),
    l * 27 + 14 + srcLr.val < g.pEmit d →
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 59 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧ g.mEmitIdx rl st < g.pEmitIdx d (l * 27 + 14 + srcLr.val)
  ordPushMetaWait : ∀ l (d s0 : Fin 4) (k : Fin 2),
    l * 27 + 16 + 2 * s0.val + k.val < g.pEmit d →
    g.deliv (metaTag l s0 d k) = true ∧
    g.delivIdx (metaTag l s0 d k) < g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)
  -- Lockstep C8 signal invariant + memory invariants
  sigLockstep : ∀ (r : Fin 4) (idx : Fin 12),
    sigWriteCnt59 g r idx ≤ sigZeroCnt59 (g.mEmit r) idx ∧
    sigZeroCnt59 (g.mEmit r) idx ≤ sigWriteCnt59 g r idx + 1
  memSig : ∀ (r : Fin 4) (idx : Fin 12),
    s.mem.cell (sigCellOf r idx) =
      if sigZeroCnt59 (g.mEmit r) idx = 0 then init.cell (sigCellOf r idx)
      else .of .nat (if sigWriteCnt59 g r idx = sigZeroCnt59 (g.mEmit r) idx then 1 else 0)
  memInSplits : ∀ s0 d : Fin 4, s.mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)
  memInput : ∀ s0 : Fin 4, ∀ idx : Nat, s.mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)
  memPerNodeOff : ∀ r d : Fin 4, 14 < g.mSeg r → s.mem.cell (perNodeOffCell r d) = .of .nat (p.perNodeOffset r d)
  memInOff : ∀ r d : Fin 4, 14 < g.mSeg r → s.mem.cell (inOffCell r d) = .of .nat (p.sendOffset r d)
  memRecvSplits : ∀ l (d s0 : Fin 4), g.deliv (.split l s0 d) = true →
    s.mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)
  memRecvOffsets : ∀ l (d s0 : Fin 4), g.deliv (.offset l s0 d) = true →
    s.mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)
  memOutSplits : ∀ d s0 : Fin 4, 32 < g.mSeg d → s.mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)
  memOutOff : ∀ d s0 : Fin 4, 32 < g.mSeg d → s.mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)
  memRelayData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.data l s0 d) = true → s.mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memRecvData : ∀ l (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    g.deliv (.fwd l s0 d) = true → s.mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)
  memOutputData : ∀ (s0 d : Fin 4), ∀ k < p.count s0 d * p.H,
    ((localRankOf s0 = 0 ∧ 54 < g.mSeg d) ∨ (localRankOf s0 = 1 ∧ 24 < g.pSeg d)) →
    s.mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)
  memFrame : ∀ q, ¬ WrittenCell K p q → s.mem.cell q = init.cell q

/-! ### Helper arithmetic & list lemmas for `FwdNoIntraInv` -/

private theorem mEmitIdx_mono {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ n ih =>
    have hns : n + 1 < g.mSeg r := by have := (inv.mBounds r).1; omega
    have hstep : g.mEmitIdx r n < g.mEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.mMono r).2 n hns) ((inv.mMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem pEmitIdx_mono {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ := by
  induction k₂ with
  | zero => omega
  | succ n ih =>
    have hns : n + 1 < g.pSeg r := by have := (inv.pBounds r).1; omega
    have hstep : g.pEmitIdx r n < g.pEmitIdx r (n + 1) :=
      Nat.lt_trans ((inv.pMono r).2 n hns) ((inv.pMono r).1 (n + 1) hk₂)
    by_cases heq : k₁ = n
    · subst heq; exact hstep
    · exact Nat.lt_trans (ih (by omega) (by omega)) hstep

private theorem mSegIdx_lt_mEmitIdx {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.mEmit r) :
    g.mSegIdx r k₁ < g.mEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.mMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.mMono r).1 k₁ (by omega)) (mEmitIdx_mono inv (by omega) hk₂)

private theorem mEmitIdx_lt_mSegIdx {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.mSeg r) :
    g.mEmitIdx r k₁ < g.mSegIdx r k₂ := by
  cases k₂ with
  | zero => omega
  | succ n =>
    by_cases heq : k₁ = n
    · subst k₁; exact (inv.mMono r).2 n hk₂
    · exact Nat.lt_trans (mEmitIdx_mono inv (by omega) (by have := (inv.mBounds r).2.1; omega)) ((inv.mMono r).2 n hk₂)

private theorem pSegIdx_lt_pEmitIdx {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hk₂ : k₂ < g.pEmit r) :
    g.pSegIdx r k₁ < g.pEmitIdx r k₂ := by
  by_cases heq : k₁ = k₂
  · subst heq; exact (inv.pMono r).1 k₁ hk₂
  · exact Nat.lt_trans ((inv.pMono r).1 k₁ (by omega)) (pEmitIdx_mono inv (by omega) hk₂)

private theorem pEmitIdx_lt_pSegIdx {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hk₂ : k₂ < g.pSeg r) :
    g.pEmitIdx r k₁ < g.pSegIdx r k₂ := by
  cases k₂ with
  | zero => omega
  | succ n =>
    by_cases heq : k₁ = n
    · subst k₁; exact (inv.pMono r).2 n hk₂
    · exact Nat.lt_trans (pEmitIdx_mono inv (by omega) (by have := (inv.pBounds r).2.1; omega)) ((inv.pMono r).2 n hk₂)

private theorem hist_getElem?_append_left {h : History} {o : Occurrence} {idx : Nat}
    (hlt : idx < h.length) : (h ++ [o])[idx]? = h[idx]? :=
  List.getElem?_append_left hlt

private theorem hist_getElem?_append_self {h : History} {o : Occurrence} :
    (h ++ [o])[h.length]? = some o := by
  rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl

private theorem sigZeroCnt_succ (em : Nat) (idx : Fin 12) :
    sigZeroCnt59 (em + 1) idx = sigZeroCnt59 em idx + (if em % 59 = idx.val then 1 else 0) := by
  unfold sigZeroCnt59
  have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
  have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
  have h12 := idx.isLt
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem relayBumpCnt_succ (em : Nat) (tn : Fin 2) :
    relayBumpCnt (em + 1) tn =
      relayBumpCnt em tn + (if em % 27 = (if tn = 0 then 6 else 11) then 1 else 0) := by
  unfold relayBumpCnt
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; rcases fin2_cases tn with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)

private theorem fwdBumpCnt_succ (em : Nat) (dLr : Fin 2) :
    fwdBumpCnt59 (em + 1) dLr =
      fwdBumpCnt59 em dLr + (if em % 59 = (if dLr = 0 then 37 else 41) then 1 else 0) := by
  unfold fwdBumpCnt59
  have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
  have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; rcases fin2_cases dLr with rfl | rfl <;> (simp only [↓reduceIte, show (1 : Fin 2) ≠ 0 by decide]; split_ifs <;> omega)

private theorem metaPeArr_succ_true (em : Nat) :
    metaPeArr59 true (em + 1) = metaPeArr59 true em + (if em % 59 = 12 ∨ em % 59 = 57 then 1 else 0) := by
  unfold metaPeArr59
  have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
  have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
  simp only [↓reduceIte, hdiv, hmod]; split_ifs <;> omega

private theorem metaGridArr_succ (em : Nat) :
    metaGridArr59 (em + 1) = metaGridArr59 em + (if em % 59 = 14 ∨ em % 59 = 42 ∨ em % 59 = 55 then 1 else 0) := by
  unfold metaGridArr59
  have hdiv : (em + 1) / 59 = if em % 59 = 58 then em / 59 + 1 else em / 59 := by split_ifs <;> omega
  have hmod : (em + 1) % 59 = if em % 59 = 58 then 0 else em % 59 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem pushGridArr_succ (em : Nat) :
    pushGridArr (em + 1) = pushGridArr em + (if em % 27 = 0 ∨ em % 27 = 12 ∨ em % 27 = 25 then 1 else 0) := by
  unfold pushGridArr
  have hdiv : (em + 1) / 27 = if em % 27 = 26 then em / 27 + 1 else em / 27 := by split_ifs <;> omega
  have hmod : (em + 1) % 27 = if em % 27 = 26 then 0 else em % 27 + 1 := by split_ifs <;> omega
  rw [hdiv, hmod]; split_ifs <;> omega

private theorem list_sum_map_update {K l : Nat} (hl : l < K) (f g : Nat → Nat)
    (hother : ∀ j < K, j ≠ l → g j = f j) (hat : g l = f l + 1) :
    ((List.range K).map g).sum = ((List.range K).map f).sum + 1 := by
  induction K with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    by_cases heq : l = n
    · subst heq
      have hmap : (List.range l).map g = (List.range l).map f :=
        List.map_congr_left fun j hj => hother j (by have := List.mem_range.mp hj; omega) (by have := List.mem_range.mp hj; omega)
      rw [hmap, hat]; omega
    · rw [ih (by omega) (fun j hj hne => hother j (by omega) hne), hother n (by omega) (Ne.symm heq)]
      omega

private theorem list_sum_map_le_bound {K : Nat} (f g : Nat → Nat) (h : ∀ j < K, f j ≤ g j) :
    ((List.range K).map f).sum ≤ ((List.range K).map g).sum := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.map_append, List.sum_append, List.sum_append]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    exact Nat.add_le_add (ih fun j hj => h j (by omega)) (h n (by omega))

private theorem list_sum_range_const (K c : Nat) :
    ((List.range K).map fun _ => c).sum = K * c := by
  induction K with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp [Nat.succ_mul]

private theorem list_sum_split_at {K l : Nat} (hl : l < K) (f : Nat → Nat)
    (hbefore : ∀ j < l, f j ≤ 4) (hafter : ∀ j, l < j → j < K → f j = 0) :
    ((List.range K).map f).sum ≤ 4 * l + f l := by
  have h1 : ∀ j < K, f j ≤ (if j < l then 4 else if j = l then f l else 0) := by
    intro j hj
    split_ifs with hlt heq
    · exact hbefore j hlt
    · subst heq; exact Nat.le_refl _
    · rw [hafter j (by omega) hj]
  have hle := list_sum_map_le_bound f _ h1
  have hval : ∀ n, l < n → ((List.range n).map (fun j => if j < l then 4 else if j = l then f l else 0)).sum = 4 * l + f l := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      by_cases hlm : l < m
      · rw [ih hlm, if_neg (by omega), if_neg (by omega), Nat.add_zero]
      · have heq : m = l := by omega
        subst heq
        rw [if_neg (by omega), if_pos rfl]
        have hpre : (List.range m).map (fun j => if j < m then 4 else if j = m then f m else 0) =
            (List.range m).map (fun _ => 4) :=
          List.map_congr_left fun j hj => by simp [List.mem_range.mp hj]
        rw [hpre, list_sum_range_const]; omega
  rw [hval K hl] at hle; exact hle

private theorem pushDelivSum_le_at {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {l : Nat} (hl : l < K) (hle : g.pEmit r ≤ l * 27 + 10) :
    g.pushDelivCnt r ≤ 4 * l +
      b2n (g.deliv (.data l r 0)) + b2n (g.deliv (.data l r 1)) +
      b2n (g.deliv (.data l r 2)) + b2n (g.deliv (.data l r 3)) := by
  rw [inv.pushDelivEq r]
  have h := list_sum_split_at (K := K) (l := l) hl
    (fun j => b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
              b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3)))
    (fun j _ => by simp [b2n]; split_ifs <;> omega)
    (fun j hlj hjK => by
      have hnd : ∀ d : Fin 4, g.deliv (.data j r d) = false := fun d => by
        cases hd : g.deliv (.data j r d) with
        | false => rfl
        | true =>
          have hi := (inv.delivAt (.data j r d) hd).2.1
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59,
            Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi
          fin_cases d <;> simp [nodeOf, localRankOf] at hi <;> omega
      simp [hnd, b2n])
  dsimp only [pushDelivSum] at h ⊢
  omega

private theorem fwdDelivSum_le_at {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {rl : Fin 4} {l : Nat} (hl : l < K) (hle : g.mEmit rl ≤ l * 59 + 40) :
    let s0 := rankOf 0 (localRankOf rl)
    let s1 := rankOf 1 (localRankOf rl)
    let d0 := rankOf (nodeOf rl) 0
    let d1 := rankOf (nodeOf rl) 1
    g.fwdDelivCnt rl ≤ 4 * l +
      b2n (g.deliv (.fwd l s0 d0)) + b2n (g.deliv (.fwd l s1 d0)) +
      b2n (g.deliv (.fwd l s0 d1)) + b2n (g.deliv (.fwd l s1 d1)) := by
  rw [inv.fwdDelivEq rl]
  have h := list_sum_split_at (K := K) (l := l) hl
    (fun j => b2n (g.deliv (.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
              b2n (g.deliv (.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0))) +
              b2n (g.deliv (.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1))) +
              b2n (g.deliv (.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1))))
    (fun j _ => by simp [b2n]; split_ifs <;> omega)
    (fun j hlj hjK => by
      have hnd : ∀ sn dLr : Fin 2, g.deliv (.fwd j (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = false := by
        intro sn dLr
        cases hd : g.deliv (.fwd j (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) with
        | false => rfl
        | true =>
          have hi := (inv.delivAt _ hd).2.1
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, relayOf,
            nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, ↓reduceIte, decide_eq_true_eq] at hi
          fin_cases sn <;> fin_cases dLr <;> simp at hi <;> omega
      simp [hnd, b2n])
  dsimp only [fwdDelivSum] at h ⊢
  omega

private theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (a : Agent) (e : Event)
    (c : Counter) :
    Counter.value init (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem foldl_put_other (w : CellWrites) (xs : List (Addr × MemCell)) (m : DistState)
    {q : Addr} (hnot : ∀ pair ∈ xs, pair.1 ≠ q) :
    (xs.foldl (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) m).cell q = m.cell q := by
  induction xs generalizing m with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [ih (w.put m hd.1 hd.2) (fun pair hp => hnot pair (List.mem_cons_of_mem _ hp))]
    exact w.read_other m hd.1 q hd.2 (Ne.symm (hnot hd List.mem_cons_self))

private theorem foldl_put_mem_nodup (w : CellWrites) (xs : List (Addr × MemCell)) (m : DistState)
    (hnd : (xs.map Prod.fst).Nodup) {p0 : Addr} {v0 : MemCell} (hmem : (p0, v0) ∈ xs) :
    (xs.foldl (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) m).cell p0 = v0 := by
  induction xs generalizing m with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with rfl | htl
    · rw [foldl_put_other w tl _ (fun pair hp heq => hnd.1 (by rw [← heq]; exact List.mem_map.mpr ⟨pair, hp, rfl⟩))]
      exact w.read_same m p0 v0
    · exact ih (w.put m hd.1 hd.2) hnd.2 htl

private theorem zip_map_mem {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α) {a : α}
    (ha : a ∈ xs) : (f a, g a) ∈ (xs.map f).zip (xs.map g) := by
  induction xs with
  | nil => cases ha
  | cons x xs ih =>
    rcases List.mem_cons.mp ha with rfl | htl
    · simp
    · exact List.mem_cons_of_mem _ (ih htl)

private theorem zip_map_fst {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α) :
    ((xs.map f).zip (xs.map g)).map Prod.fst = xs.map f := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem zip_map_mem_elim {α β γ : Type _} (f : α → β) (g : α → γ) (xs : List α)
    {pair : β × γ} (hp : pair ∈ (xs.map f).zip (xs.map g)) :
    ∃ a ∈ xs, pair = (f a, g a) := by
  induction xs with
  | nil => simp at hp
  | cons x xs ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
    rcases hp with rfl | htl
    · exact ⟨x, List.mem_cons_self, rfl⟩
    · obtain ⟨a, ha, rfl⟩ := ih htl
      exact ⟨a, List.mem_cons_of_mem _ ha, rfl⟩

/-! ### Step-by-step preservation of `FwdNoIntraInv` (`fwdInv_run`) -/

private theorem fwdInv_init (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    {init : DistState} (hinit : ValidInit p init) :
    FwdNoIntraInv K reach p w init Ghost.init ((multiForwardingNoIntraBarLaunch K reach p w).initial init) where
  mBounds _ := by simp [Ghost.init]
  pBounds _ := by simp [Ghost.init]
  pcMeta r := Or.inl ⟨rfl, by simp [Launch.initial, fwdNoIntraBarLaunch, Ghost.init]⟩
  pcPush r := Or.inl ⟨rfl, by simp [Launch.initial, fwdNoIntraBarLaunch, Ghost.init]⟩
  pcNone a ha := by simp [Launch.initial, fwdNoIntraBarLaunch, ha]
  mSegAt _ _ hk := by simp [Ghost.init] at hk
  mEmitAt _ _ hk := by simp [Ghost.init] at hk
  pSegAt _ _ hk := by simp [Ghost.init] at hk
  pEmitAt _ _ hk := by simp [Ghost.init] at hk
  delivAt _ hd := by simp [Ghost.init] at hd
  mMono _ := ⟨fun _ hk => by simp [Ghost.init] at hk, fun _ hk => by simp [Ghost.init] at hk⟩
  pMono _ := ⟨fun _ hk => by simp [Ghost.init] at hk, fun _ hk => by simp [Ghost.init] at hk⟩
  histExhaust _ _ hx := by simp [Launch.initial] at hx
  pendingAll _ ho := by simp [Launch.initial] at ho
  pendingOfTag tag _ hi _ := by
    simp [tagInit59, Ghost.init] at hi
  pendingNodup _ _ _ _ _ h := by simp [Launch.initial] at h
  cntPeBar := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdNoIntraBarLaunch, peBar, peBarCount59, Ghost.init, metaPeArr59]
  cntGridBar _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdNoIntraBarLaunch, gridBar, gridBarCount59, Ghost.init, metaGridArr59, pushGridArr]
  cntPushDeliv _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdNoIntraBarLaunch, Ghost.init]
  cntFwdDeliv _ := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, fwdNoIntraBarLaunch, Ghost.init]
  metaDelivEq _ _ _ := ⟨Nat.zero_le _, fun _ _ => by simp [Ghost.init]⟩
  pushDelivEq _ := by
    simp only [Ghost.init, pushDelivSum, b2n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [list_sum_range_const]; simp
  fwdDelivEq _ := by
    simp only [Ghost.init, fwdDelivSum, b2n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [list_sum_range_const]; simp
  ordPeOpen _ _ _ h := by simp [Ghost.init] at h
  ordPeClose _ _ _ h := by simp [Ghost.init] at h
  ordGr1M _ _ h := by simp [Ghost.init] at h
  ordGr1P _ _ h := by simp [Ghost.init] at h
  ordGr2M _ _ h := by simp [Ghost.init] at h
  ordGr2P _ _ h := by simp [Ghost.init] at h
  ordGr3M _ _ h := by simp [Ghost.init] at h
  ordGr3P _ _ h := by simp [Ghost.init] at h
  ordMetaWait _ _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet0 _ _ _ _ h := by simp [Ghost.init] at h
  ordPushQuiet1 _ _ _ _ h := by simp [Ghost.init] at h
  ordRelayWait _ _ _ h := by simp [Ghost.init] at h
  ordFwdQuiet0 _ _ _ h := by simp [Ghost.init] at h
  ordFwdQuiet1 _ _ _ h := by simp [Ghost.init] at h
  ordFwdWait _ _ _ h := by simp [Ghost.init] at h
  ordPushFwdWait _ _ _ h := by simp [Ghost.init] at h
  ordPushMetaWait _ _ _ _ h := by simp [Ghost.init] at h
  sigLockstep r idx := by
    unfold sigWriteCnt59 sigZeroCnt59
    simp only [Ghost.init, Nat.zero_div, Nat.zero_mod, Nat.not_lt_zero, ↓reduceIte, Nat.add_zero,
      relayBumpCnt, fwdBumpCnt59]
    split_ifs <;> omega
  memSig r idx := by simp [Launch.initial, Ghost.init, sigZeroCnt59]
  memInSplits s0 d := hinit s0 d
  memInput _ _ := rfl
  memPerNodeOff _ _ h := by simp [Ghost.init] at h
  memInOff _ _ h := by simp [Ghost.init] at h
  memRecvSplits _ _ _ h := by simp [Ghost.init] at h
  memRecvOffsets _ _ _ h := by simp [Ghost.init] at h
  memOutSplits _ _ h := by simp [Ghost.init] at h
  memOutOff _ _ h := by simp [Ghost.init] at h
  memRelayData _ _ _ _ _ h := by simp [Ghost.init] at h
  memRecvData _ _ _ _ _ h := by simp [Ghost.init] at h
  memOutputData _ _ _ _ h := by rcases h with ⟨_, h⟩ | ⟨_, h⟩ <;> simp [Ghost.init] at h
  memFrame _ _ := rfl

private theorem metaRepStep_seg_reads_writes_const (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59)
    (σ₁ σ₂ : DistState) :
    (metaNoIntraRepStep p r l s).seg.reads σ₁ = (metaNoIntraRepStep p r l s).seg.reads σ₂ ∧
    (metaNoIntraRepStep p r l s).seg.writes σ₁ = (metaNoIntraRepStep p r l s).seg.writes σ₂ := by
  generalize hst : metaNoIntraRepStep p r l s = st
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hst
  cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hst <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp [mkStep, idleSeg, buildMetaSeg, computeOutMetaSeg, localCopySeg]

private theorem pushRepStep_seg_reads_writes_const (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27)
    (σ₁ σ₂ : DistState) :
    (pushRepStep p r l s).seg.reads σ₁ = (pushRepStep p r l s).seg.reads σ₂ ∧
    (pushRepStep p r l s).seg.writes σ₁ = (pushRepStep p r l s).seg.writes σ₂ := by
  generalize hst : pushRepStep p r l s = st
  unfold pushRepStep pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp [mkStep, idleSeg, readMetaForPushSeg, readOnlySeg, localCopySeg]

private theorem metaRepStep_seg_eq (p : Params) (r : Fin 4) (l : Nat) (s : Fin 59) :
    (metaNoIntraRepStep p r l s).seg =
      if s.val = 14 then buildMetaSeg r
      else if s.val = 32 then computeOutMetaSeg l r
      else if s.val = 54 then localCopySeg l p r 0
      else idleSeg (metaCta r) := by
  have hval := metaNoIntraStepKind_stepValNoIntra s
  generalize hst : metaNoIntraRepStep p r l s = st
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hst
  cases hk : metaStepKind (embedNoIntra s) <;> rw [hk] at hst hval <;>
    simp only [stepValNoIntra] at hval <;> dsimp only at hst <;>
    (try split_ifs at hst) <;> subst hst <;>
    simp only [mkStep, FwdFlags.repaired] <;>
    (try split_ifs at hval) <;>
    split_ifs <;> first | omega | rfl

private theorem pushRepStep_seg_eq (p : Params) (r : Fin 4) (l : Nat) (s : Fin 27) :
    (pushRepStep p r l s).seg =
      if s.val = 2 then readMetaForPushSeg r (rankOf 0 0)
      else if s.val = 3 then readMetaForPushSeg r (rankOf 0 1)
      else if s.val = 7 then readMetaForPushSeg r (rankOf 1 0)
      else if s.val = 8 then readMetaForPushSeg r (rankOf 1 1)
      else if s.val = 24 then localCopySeg l p r 1
      else idleSeg (pushCta r) := by
  have hval := pushStepKind_stepVal s
  generalize hst : pushRepStep p r l s = st
  unfold pushRepStep pushFlagStep at hst
  cases hk : pushStepKind s <;> rw [hk] at hst hval <;>
    simp only [PushStepKind.stepVal] at hval <;> dsimp only at hst
  case dataPut tn dLr =>
    subst hst; fin_cases tn <;> fin_cases dLr <;> simp at hval ⊢ <;> split_ifs <;> first | omega | rfl
  all_goals
    (try split_ifs at hst) <;> subst hst <;>
    simp only [mkStep, FwdFlags.repaired] <;>
    (try split_ifs at hval) <;>
    split_ifs <;> first | omega | rfl

private theorem or5_last {A B C D E : Prop} (e : E) : A ∨ B ∨ C ∨ D ∨ E := by
  tauto

private theorem mem_frame_preserve_meta {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (pc : Nat) (hseg : (metaNoIntraRepStep p r (pc / 59) ⟨pc % 59, Nat.mod_lt _ (by decide)⟩).seg.run s.mem = some mem)
    (hpc : pc < K * 59) (hemEq : g.mEmit r = pc) :
    (∀ r' idx, mem.cell (sigCellOf r' idx) = s.mem.cell (sigCellOf r' idx)) ∧
    (∀ s0 d, mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)) ∧
    (∀ s0 idx, mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)) ∧
    (∀ r' d, (r' = r ∧ pc % 59 = 14) ∨ 14 < g.mSeg r' →
      mem.cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d)) ∧
    (∀ r' d, (r' = r ∧ pc % 59 = 14) ∨ 14 < g.mSeg r' →
      mem.cell (inOffCell r' d) = .of .nat (p.sendOffset r' d)) ∧
    (∀ l d s0, g.deliv (.split l s0 d) = true → mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)) ∧
    (∀ l d s0, g.deliv (.offset l s0 d) = true → mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)) ∧
    (∀ d s0, (d = r ∧ pc % 59 = 32 ∧ g.mEmit r = pc) ∨ 32 < g.mSeg d →
      mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)) ∧
    (∀ d s0, (d = r ∧ pc % 59 = 32 ∧ g.mEmit r = pc) ∨ 32 < g.mSeg d →
      mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.data l s0 d) = true →
      mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.fwd l s0 d) = true →
      mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ s0 d k, k < p.count s0 d * p.H →
      ((localRankOf s0 = 0 ∧ ((d = r ∧ pc % 59 = 54 ∧ g.mEmit r = pc) ∨ 54 < g.mSeg d)) ∨
       (localRankOf s0 = 1 ∧ 24 < g.pSeg d)) →
      mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ q, ¬ WrittenCell K p q → mem.cell q = init.cell q) := by
  rw [metaRepStep_seg_eq] at hseg
  by_cases h14 : pc % 59 = 14
  · simp only [h14, ↓reduceIte, buildMetaSeg, Option.some.injEq] at hseg; subst hseg
    have hnf : ∀ q, q ∉ buildMetaWrites r → (buildMetaState r s.mem).cell q = s.mem.cell q :=
      fun q hq => buildMetaState_frame r s.mem hq
    refine ⟨fun r' idx => hnf _ (by rintro ⟨d, h | h⟩ <;> (unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, perNodeOffCell, inOffCell] at h)),
      fun s0 d => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inSplitsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memInSplits s0 d,
      fun s0 idx => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inputCell, perNodeOffCell, inOffCell] at h)]; exact inv.memInput s0 idx,
      fun r' d h => by
        by_cases hr : r' = r
        · subst hr; exact buildMetaState_perNodeOff p r' d s.mem (inv.memInSplits r')
        · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, inOffCell] at h'; exact hr (Fin.ext h'.1))]
          rcases h with ⟨h1, _⟩ | h2
          · exact absurd h1 hr
          · exact inv.memPerNodeOff r' d h2,
      fun r' d h => by
        by_cases hr : r' = r
        · subst hr; exact buildMetaState_inOff p r' d s.mem (inv.memInSplits r')
        · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, inOffCell] at h'; exact hr (Fin.ext h'.1))]
          rcases h with ⟨h1, _⟩ | h2
          · exact absurd h1 hr
          · exact inv.memInOff r' d h2,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvSplitsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvSplits l d s0 hd,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvOffsetsCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
      fun d s0 h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, perNodeOffCell, inOffCell] at h')]
        rcases h with ⟨_, h32, _⟩ | h2
        · omega
        · exact inv.memOutSplits d s0 h2,
      fun d s0 h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outOffCell, perNodeOffCell, inOffCell] at h')]
        rcases h with ⟨_, h32, _⟩ | h2
        · omega
        · exact inv.memOutOff d s0 h2,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.relayDataCell, relayCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.recvDataCell, recvCell, perNodeOffCell, inOffCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
      fun s0 d k hk h => by
        rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [Params.outputDataCell, outputCell, perNodeOffCell, inOffCell] at h')]
        apply inv.memOutputData s0 d k hk
        rcases h with ⟨h0, ⟨_, h46, _⟩ | h2⟩ | h1
        · omega
        · exact Or.inl ⟨h0, h2⟩
        · exact Or.inr h1,
      fun q hq => by
        rw [hnf _ (by rintro ⟨d, h | h⟩ <;> exact hq (Or.inl ⟨r, d, by simp [h]⟩))]
        exact inv.memFrame q hq⟩
  · by_cases h32 : pc % 59 = 32
    · rw [if_neg h14, if_pos h32] at hseg
      simp only [computeOutMetaSeg, Option.some.injEq] at hseg; subst hseg
      have hnf : ∀ q, q ∉ computeOutMetaWrites r → (computeOutMetaState (pc / 59) r s.mem).cell q = s.mem.cell q :=
        fun q hq => computeOutMetaState_frame (pc / 59) r s.mem hq
      have hrecv : g.mEmit r = pc → ∀ s0 : Fin 4, s.mem.cell (recvSplitsCell (pc / 59) r s0) = .of .nat (p.count s0 r) := by
        intro hem s0
        have hlt : (pc / 59) * 59 + 24 + 2 * s0.val + (0 : Fin 2).val < g.mEmit r := by omega
        have hd := (inv.ordMetaWait (pc / 59) r s0 0 hlt).1
        exact inv.memRecvSplits (pc / 59) r s0 (by simpa [metaTag] using hd)
      refine ⟨fun r' idx => hnf _ (by rintro ⟨d, h | h⟩ <;> (unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, outSplitsCell, outOffCell] at h)),
        fun s0 d => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inSplitsCell, outSplitsCell, outOffCell] at h)]; exact inv.memInSplits s0 d,
        fun s0 idx => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [inputCell, outSplitsCell, outOffCell] at h)]; exact inv.memInput s0 idx,
        fun r' d h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [perNodeOffCell, outSplitsCell, outOffCell] at h')]
          rcases h with ⟨_, h14'⟩ | h2
          · omega
          · exact inv.memPerNodeOff r' d h2,
        fun r' d h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [inOffCell, outSplitsCell, outOffCell] at h')]
          rcases h with ⟨_, h14'⟩ | h2
          · omega
          · exact inv.memInOff r' d h2,
        fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvSplitsCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvSplits l d s0 hd,
        fun l d s0 hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [recvOffsetsCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
        fun d s0 h => by
          by_cases hd : d = r
          · subst hd
            rcases h with ⟨_, _, hem⟩ | h32'
            · exact computeOutMetaState_outSplits (pc / 59) p d s0 s.mem (hrecv hem)
            · have hrec : ∀ k : Fin 4, s.mem.cell (recvSplitsCell (pc / 59) d k) = .of .nat (p.count k d) :=
                fun k => hrecv hemEq k
              exact computeOutMetaState_outSplits (pc / 59) p d s0 s.mem hrec
          · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, outOffCell] at h'; exact hd (Fin.ext h'.1))]
            rcases h with ⟨h1, _⟩ | h2
            · exact absurd h1 hd
            · exact inv.memOutSplits d s0 h2,
        fun d s0 h => by
          by_cases hd : d = r
          · subst hd
            rcases h with ⟨_, _, hem⟩ | h32'
            · exact computeOutMetaState_outOff (pc / 59) p d s0 s.mem (hrecv hem)
            · have hrec : ∀ k : Fin 4, s.mem.cell (recvSplitsCell (pc / 59) d k) = .of .nat (p.count k d) :=
                fun k => hrecv hemEq k
              exact computeOutMetaState_outOff (pc / 59) p d s0 s.mem hrec
          · rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [outSplitsCell, outOffCell] at h'; exact hd (Fin.ext h'.1))]
            rcases h with ⟨h1, _⟩ | h2
            · exact absurd h1 hd
            · exact inv.memOutOff d s0 h2,
        fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
        fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨d', h | h⟩ <;> simp [Params.recvDataCell, recvCell, outSplitsCell, outOffCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
        fun s0 d k hk h => by
          rw [hnf _ (by rintro ⟨d', h' | h'⟩ <;> simp [Params.outputDataCell, outputCell, outSplitsCell, outOffCell] at h')]
          apply inv.memOutputData s0 d k hk
          rcases h with ⟨h0, ⟨_, h48, _⟩ | h2⟩ | h1
          · omega
          · exact Or.inl ⟨h0, h2⟩
          · exact Or.inr h1,
        fun q hq => by
          rw [hnf _ (by rintro ⟨d, h | h⟩ <;> exact hq (Or.inl ⟨r, d, by simp [h]⟩))]
          exact inv.memFrame q hq⟩
    · by_cases h48 : pc % 59 = 54
      · rw [if_neg h14, if_neg h32, if_pos h48] at hseg
        simp only [localCopySeg, Option.some.injEq] at hseg; subst hseg
        have hnf : ∀ q, q ∉ localCopyWrites p r 0 → (localCopyState (pc / 59) p r 0 s.mem).cell q = s.mem.cell q :=
          fun q hq => localCopyState_frame (pc / 59) p r 0 s.mem hq
        have hfwd0 : g.mEmit r = pc → ∀ sn : Fin 2, g.deliv (.fwd (pc / 59) (rankOf sn 0) r) = true := by
          intro hem sn
          have hw : (pc / 59) * 59 + 44 + (0 : Fin 2).val < g.mEmit r := by omega
          have hrl := inv.ordFwdWait (pc / 59) r 0 hw
          dsimp only at hrl
          have hrlEq : rankOf (nodeOf r) 0 = relayOf (rankOf sn 0) (nodeOf r) := by simp [relayOf]
          rcases fin2_cases (localRankOf r) with hlr | hlr
          · simp only [hlr, ↓reduceIte] at hrl
            have hq := (inv.ordFwdQuiet0 (pc / 59) (rankOf (nodeOf r) 0) sn (by omega)).1
            simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
          · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrl
            have hq := (inv.ordFwdQuiet1 (pc / 59) (rankOf (nodeOf r) 0) sn (by omega)).1
            simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
        refine ⟨fun r' idx => hnf _ (by rintro ⟨sn, k, _, h⟩; unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, Params.outputDataCell, outputCell] at h),
          fun s0 d => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInSplits s0 d,
          fun s0 idx => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inputCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInput s0 idx,
          fun r' d h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [perNodeOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h14'⟩ | h2
            · omega
            · exact inv.memPerNodeOff r' d h2,
          fun r' d h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [inOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h14'⟩ | h2
            · omega
            · exact inv.memInOff r' d h2,
          fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvSplits l d s0 hd,
          fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
          fun d s0 h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outSplitsCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h32', _⟩ | h2
            · omega
            · exact inv.memOutSplits d s0 h2,
          fun d s0 h => by
            rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outOffCell, Params.outputDataCell, outputCell] at h')]
            rcases h with ⟨_, h32', _⟩ | h2
            · omega
            · exact inv.memOutOff d s0 h2,
          fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
          fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
          fun s0 d k hk h => by
            by_cases hmem : p.outputDataCell s0 d k ∈ localCopyWrites p r 0
            · rcases hmem with ⟨sn, k', hk', heq⟩
              have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk | succ _ => omega
              obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk' heq
              rw [localCopyState_output (pc / 59) p d sn 0 s.mem hk]
              exact inv.memRecvData (pc / 59) (rankOf sn 0) d k hk (hfwd0 hemEq sn)
            · rw [hnf _ hmem]
              apply inv.memOutputData s0 d k hk
              rcases h with ⟨h0, ⟨rfl, _, hem⟩ | h2⟩ | h1
              · exfalso; apply hmem
                refine ⟨nodeOf s0, k, ?_, ?_⟩
                · simpa [← h0, rankOf_node_local] using hk
                · simp [← h0, rankOf_node_local]
              · exact Or.inl ⟨h0, h2⟩
              · exact Or.inr h1,
          fun q hq => by
            rw [hnf _ (by rintro ⟨sn, k, hk, rfl⟩; exact hq (or5_last ⟨rankOf sn 0, r, k, hk, rfl⟩))]
            exact inv.memFrame q hq⟩
      · rw [if_neg h14, if_neg h32, if_neg h48] at hseg
        simp only [idleSeg, Option.some.injEq] at hseg; subst hseg
        refine ⟨fun _ _ => rfl, inv.memInSplits, inv.memInput,
          fun r' d h => inv.memPerNodeOff r' d (h.elim (fun ⟨_, h'⟩ => absurd h' h14) id),
          fun r' d h => inv.memInOff r' d (h.elim (fun ⟨_, h'⟩ => absurd h' h14) id),
          inv.memRecvSplits, inv.memRecvOffsets,
          fun d s0 h => inv.memOutSplits d s0 (h.elim (fun ⟨_, h', _⟩ => absurd h' h32) id),
          fun d s0 h => inv.memOutOff d s0 (h.elim (fun ⟨_, h', _⟩ => absurd h' h32) id),
          inv.memRelayData, inv.memRecvData,
          fun s0 d k hk h => inv.memOutputData s0 d k hk (by
            rcases h with ⟨h0, ⟨_, h', _⟩ | h2⟩ | h1
            · exact absurd h' h48
            · exact Or.inl ⟨h0, h2⟩
            · exact Or.inr h1),
          inv.memFrame⟩

private theorem mem_frame_preserve_push {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (pc : Nat) (hseg : (pushRepStep p r (pc / 27) ⟨pc % 27, Nat.mod_lt _ (by decide)⟩).seg.run s.mem = some mem)
    (hpc : pc < K * 27) (hem : g.pEmit r = pc) :
    (∀ r' idx, mem.cell (sigCellOf r' idx) = s.mem.cell (sigCellOf r' idx)) ∧
    (∀ s0 d, mem.cell (inSplitsCell s0 d) = .of .nat (p.count s0 d)) ∧
    (∀ s0 idx, mem.cell (inputCell s0 idx) = init.cell (inputCell s0 idx)) ∧
    (∀ r' d, 14 < g.mSeg r' → mem.cell (perNodeOffCell r' d) = .of .nat (p.perNodeOffset r' d)) ∧
    (∀ r' d, 14 < g.mSeg r' → mem.cell (inOffCell r' d) = .of .nat (p.sendOffset r' d)) ∧
    (∀ l d s0, g.deliv (.split l s0 d) = true → mem.cell (recvSplitsCell l d s0) = .of .nat (p.count s0 d)) ∧
    (∀ l d s0, g.deliv (.offset l s0 d) = true → mem.cell (recvOffsetsCell l d s0) = .of .nat (p.perNodeOffset s0 d)) ∧
    (∀ d s0, 32 < g.mSeg d → mem.cell (outSplitsCell d s0) = .of .nat (p.count s0 d)) ∧
    (∀ d s0, 32 < g.mSeg d → mem.cell (outOffCell d s0) = .of .nat (p.recvOffset d s0)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.data l s0 d) = true →
      mem.cell (p.relayDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ l s0 d k, k < p.count s0 d * p.H → g.deliv (.fwd l s0 d) = true →
      mem.cell (p.recvDataCell l s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ s0 d k, k < p.count s0 d * p.H →
      ((localRankOf s0 = 0 ∧ 54 < g.mSeg d) ∨
       (localRankOf s0 = 1 ∧ ((d = r ∧ pc % 27 = 24) ∨ 24 < g.pSeg d))) →
      mem.cell (p.outputDataCell s0 d k) = init.cell (p.sendDataCell s0 d k)) ∧
    (∀ q, ¬ WrittenCell K p q → mem.cell q = init.cell q) := by
  rw [pushRepStep_seg_eq] at hseg
  by_cases h16 : pc % 27 = 24
  · simp only [h16, ↓reduceIte, show (24 : Nat) ≠ 2 by decide, show (24 : Nat) ≠ 3 by decide,
      show (24 : Nat) ≠ 7 by decide, show (24 : Nat) ≠ 8 by decide, localCopySeg, Option.some.injEq] at hseg
    subst hseg
    have hnf : ∀ q, q ∉ localCopyWrites p r 1 → (localCopyState (pc / 27) p r 1 s.mem).cell q = s.mem.cell q :=
      fun q hq => localCopyState_frame (pc / 27) p r 1 s.mem hq
    have hfwd1 : ∀ sn : Fin 2, g.deliv (.fwd (pc / 27) (rankOf sn 1) r) = true := by
      intro sn
      have hw : (pc / 27) * 27 + 14 + (1 : Fin 2).val < g.pEmit r := by omega
      have hrl := inv.ordPushFwdWait (pc / 27) r 1 hw
      dsimp only at hrl
      rcases fin2_cases (localRankOf r) with hlr | hlr
      · simp only [hlr, ↓reduceIte] at hrl
        have hq := (inv.ordFwdQuiet0 (pc / 27) (rankOf (nodeOf r) 1) sn (by omega)).1
        simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
      · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrl
        have hq := (inv.ordFwdQuiet1 (pc / 27) (rankOf (nodeOf r) 1) sn (by omega)).1
        simpa [localRankOf_rankOf, nodeOf_rankOf, ← hlr, rankOf_node_local] using hq
    refine ⟨fun r' idx => hnf _ (by rintro ⟨sn, k, _, h⟩; unfold sigCellOf at h; split_ifs at h <;> simp [metaSigCell, relaySigCell, fwdSigCell, Params.outputDataCell, outputCell] at h),
      fun s0 d => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInSplits s0 d,
      fun s0 idx => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [inputCell, Params.outputDataCell, outputCell] at h)]; exact inv.memInput s0 idx,
      fun r' d h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [perNodeOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memPerNodeOff r' d h,
      fun r' d h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [inOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memInOff r' d h,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvSplitsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvSplits l d s0 hd,
      fun l d s0 hd => by rw [hnf _ (by rintro ⟨sn, k, _, h⟩; simp [recvOffsetsCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvOffsets l d s0 hd,
      fun d s0 h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outSplitsCell, Params.outputDataCell, outputCell] at h')]; exact inv.memOutSplits d s0 h,
      fun d s0 h => by rw [hnf _ (by rintro ⟨sn, k, _, h'⟩; simp [outOffCell, Params.outputDataCell, outputCell] at h')]; exact inv.memOutOff d s0 h,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.relayDataCell, relayCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRelayData l s0 d k hk hd,
      fun l s0 d k hk hd => by rw [hnf _ (by rintro ⟨sn, k', _, h⟩; simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell] at h)]; exact inv.memRecvData l s0 d k hk hd,
      fun s0 d k hk h => by
        by_cases hmem : p.outputDataCell s0 d k ∈ localCopyWrites p r 1
        · rcases hmem with ⟨sn, k', hk', heq⟩
          have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk | succ _ => omega
          obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk hk' heq
          rw [localCopyState_output (pc / 27) p d sn 1 s.mem hk]
          exact inv.memRecvData (pc / 27) (rankOf sn 1) d k hk (hfwd1 sn)
        · rw [hnf _ hmem]
          apply inv.memOutputData s0 d k hk
          rcases h with h0 | ⟨h1, ⟨rfl, _⟩ | h2⟩
          · exact Or.inl h0
          · exfalso; apply hmem
            refine ⟨nodeOf s0, k, ?_, ?_⟩
            · simpa [← h1, rankOf_node_local] using hk
            · simp [← h1, rankOf_node_local]
          · exact Or.inr ⟨h1, h2⟩,
      fun q hq => by
        rw [hnf _ (by rintro ⟨sn, k, hk, rfl⟩; exact hq (or5_last ⟨rankOf sn 1, r, k, hk, rfl⟩))]
        exact inv.memFrame q hq⟩
  · have hmemEq : mem = s.mem := by
      split_ifs at hseg <;> simp [readMetaForPushSeg, readOnlySeg, idleSeg] at hseg <;> exact hseg.symm
    subst hmemEq
    refine ⟨fun _ _ => rfl, inv.memInSplits, inv.memInput, inv.memPerNodeOff, inv.memInOff,
      inv.memRecvSplits, inv.memRecvOffsets, inv.memOutSplits, inv.memOutOff,
      inv.memRelayData, inv.memRecvData,
      fun s0 d k hk h => inv.memOutputData s0 d k hk (by
        rcases h with h0 | ⟨h1, ⟨_, h'⟩ | h2⟩
        · exact Or.inl h0
        · exact absurd h' h16
        · exact Or.inr ⟨h1, h2⟩),
      inv.memFrame⟩

private theorem fwdInv_step_segment {K reach p w init g s u a pc seg mem}
    (inv : FwdNoIntraInv K reach p w init g s)
    (atPC : s.pc a = some (.ready pc))
    (hcode : seg = ((multiForwardingNoIntraBarLaunch K reach p w).program a).segment pc)
    (hrun : seg.run s.mem = some mem)
    (hu : u = { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((multiForwardingNoIntraBarLaunch K reach p w).program a).next pc s.mem).cursor }) :
    ∃ g', FwdNoIntraInv K reach p w init g' u := by
  subst hu
  cases hr : agentRole a with
  | none => rw [inv.pcNone a hr] at atPC; cases atPC
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hpcEq : pc = g.mEmit r ∧ g.mSeg r = g.mEmit r := by
        rcases inv.pcMeta r with ⟨h1, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩
        · rw [h2] at atPC; cases atPC; exact ⟨rfl, h1⟩
        · rw [h2] at atPC; cases atPC
        · rw [h2] at atPC; cases atPC
      obtain ⟨rfl, hsegEq⟩ := hpcEq
      have htrEq : ({ s with
          mem := mem
          history := s.history ++ [.segment (metaCta r) (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc (metaCta r) (((multiForwardingNoIntraBarLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      let g' : Ghost := { g with
        mSeg := Function.update g.mSeg r (g.mSeg r + 1)
        mSegIdx := Function.update g.mSegIdx r (Function.update (g.mSegIdx r) (g.mSeg r) s.history.length) }
      refine ⟨g', ?_⟩
      by_cases hlt : g.mEmit r < K * 59
      · have hplanAt : (planNoIntraOf K .repaired p (metaCta r))[g.mEmit r]? =
            some (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) := by
          simp only [planNoIntraOf, agentRole_metaCta, metaNoIntraPlan_getElem?, hlt, ↓reduceIte, metaFlagStep_repaired]
        have hsegDef : seg = (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).seg := by
          simpa [fwdNoIntraBarLaunch, hplanAt] using hcode
        subst hsegDef
        have hmemP := mem_frame_preserve_meta inv r (g.mEmit r) hrun hlt rfl
        refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, ?_, hmemP.2.1, hmemP.2.2.1, ?_, ?_, hmemP.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.1, ?_, ?_, hmemP.2.2.2.2.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.2.2.2.2.1, ?_, hmemP.2.2.2.2.2.2.2.2.2.2.2.2⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; have := inv.mBounds r'; omega
          · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
        · intro r'; by_cases h : r' = r
          · subst h; right; left
            refine ⟨hlt, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdNoIntraBarLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
            exact inv.pcMeta r'
        · intro r'; simp only [g', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'
            simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.mSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              refine ⟨by omega, _, _, hist_getElem?_append_self, Or.inl ⟨by omega, ?_, ?_⟩⟩
              · rw [hsegEq]; exact (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1
              · rw [hsegEq]; exact (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k (by omega)
              refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
              rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
              · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                  (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
              · exact Or.inr hEnd
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
            refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
            rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
            · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
            · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
          refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], ?_⟩
          rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
          · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
              (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
          · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.mSeg r'
              · rw [hkn, Function.update_self]; exact (inv.mEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.mMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
        · exact inv.pMono
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | h | h | h | h
            · left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.mSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; left; refine ⟨r, g.mSeg r, by simp [g'], by simp [g']⟩
        · exact inv.pendingAll
        · exact inv.pendingOfTag
        · exact inv.pendingNodup
        · rw [htrEq]; exact inv.cntPeBar
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' idx; rw [hmemP.1]; exact inv.memSig r' idx
        · intro r' d h
          apply hmemP.2.2.2.1 r' d
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg r' = 14
            · left; exact ⟨rfl, by omega⟩
            · right; omega
          · simp only [g', Function.update_of_ne hr'] at h; exact Or.inr h
        · intro r' d h
          apply hmemP.2.2.2.2.1 r' d
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg r' = 14
            · left; exact ⟨rfl, by omega⟩
            · right; omega
          · simp only [g', Function.update_of_ne hr'] at h; exact Or.inr h
        · intro d s0 h
          apply hmemP.2.2.2.2.2.2.2.1 d s0
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg d = 32
            · left; exact ⟨rfl, by omega, rfl⟩
            · right; omega
          · simp only [g', Function.update_of_ne hd] at h; exact Or.inr h
        · intro d s0 h
          apply hmemP.2.2.2.2.2.2.2.2.1 d s0
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            by_cases heq : g.mSeg d = 32
            · left; exact ⟨rfl, by omega, rfl⟩
            · right; omega
          · simp only [g', Function.update_of_ne hd] at h; exact Or.inr h
        · intro s0 d k hk h
          apply hmemP.2.2.2.2.2.2.2.2.2.2.2.1 s0 d k hk
          rcases h with ⟨h0, hm⟩ | h1
          · left; refine ⟨h0, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hm
              by_cases heq : g.mSeg d = 54
              · left; exact ⟨rfl, by omega, rfl⟩
              · right; omega
            · simp only [g', Function.update_of_ne hd] at hm; exact Or.inr hm
          · exact Or.inr h1
      · -- Final finish segment (`g.mEmit r = K * 59`, `seg = idleSeg`)
        have heqK : g.mEmit r = K * 59 := by have := (inv.mBounds r).2.2; omega
        have hplanAt : (planNoIntraOf K .repaired p (metaCta r))[g.mEmit r]? = none := by
          simp [planNoIntraOf, metaNoIntraPlan_getElem?, heqK]
        have hsegDef : seg = idleSeg (metaCta r) := by simpa [fwdNoIntraBarLaunch, hplanAt] using hcode
        subst hsegDef
        simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
        refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
          ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, inv.memSig, inv.memInSplits, inv.memInput, ?_, ?_,
          inv.memRecvSplits, inv.memRecvOffsets, ?_, ?_,
          inv.memRelayData, inv.memRecvData, ?_, inv.memFrame⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; omega
          · simp only [g', Function.update_of_ne h]; exact inv.mBounds r'
        · intro r'; by_cases h : r' = r
          · subst h; right; right
            refine ⟨heqK, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdNoIntraBarLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (metaCta_inj heq))]
            exact inv.pcMeta r'
        · intro r'; simp only [g', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.mSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              exact ⟨by omega, ∅, ∅, hist_getElem?_append_self, Or.inr ⟨by omega, rfl, rfl⟩⟩
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k (by omega)
              exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
            exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.mSeg r'
              · rw [hkn, Function.update_self]; exact (inv.mEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.mMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.mMono r'
        · exact inv.pMono
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with ⟨r', k, hk, rfl⟩ | h | h | h | h
            · left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.mSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; left; refine ⟨r, g.mSeg r, by simp [g'], by simp [g']⟩
        · exact inv.pendingAll
        · exact inv.pendingOfTag
        · exact inv.pendingNodup
        · rw [htrEq]; exact inv.cntPeBar
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' d h
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memPerNodeOff r' d (by omega)
          · simp only [g', Function.update_of_ne hr'] at h; exact inv.memPerNodeOff r' d h
        · intro r' d h
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memInOff r' d (by omega)
          · simp only [g', Function.update_of_ne hr'] at h; exact inv.memInOff r' d h
        · intro d s0 h
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memOutSplits d s0 (by omega)
          · simp only [g', Function.update_of_ne hd] at h; exact inv.memOutSplits d s0 h
        · intro d s0 h
          by_cases hd : d = r
          · subst hd; simp only [g', Function.update_self] at h
            have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
            exact inv.memOutOff d s0 (by omega)
          · simp only [g', Function.update_of_ne hd] at h; exact inv.memOutOff d s0 h
        · intro s0 d k hk h
          apply inv.memOutputData s0 d k hk
          rcases h with ⟨h0, hm⟩ | h1
          · left; refine ⟨h0, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hm
              have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
              omega
            · simp only [g', Function.update_of_ne hd] at hm; exact hm
          · exact Or.inr h1
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hpcEq : pc = g.pEmit r ∧ g.pSeg r = g.pEmit r := by
        rcases inv.pcPush r with ⟨h1, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩
        · rw [h2] at atPC; cases atPC; exact ⟨rfl, h1⟩
        · rw [h2] at atPC; cases atPC
        · rw [h2] at atPC; cases atPC
      obtain ⟨rfl, hsegEq⟩ := hpcEq
      have htrEq : ({ s with
          mem := mem
          history := s.history ++ [.segment (pushCta r) (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc (pushCta r) (((multiForwardingNoIntraBarLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor } : Config Nat).trace = s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      let g' : Ghost := { g with
        pSeg := Function.update g.pSeg r (g.pSeg r + 1)
        pSegIdx := Function.update g.pSegIdx r (Function.update (g.pSegIdx r) (g.pSeg r) s.history.length) }
      refine ⟨g', ?_⟩
      by_cases hlt : g.pEmit r < K * 27
      · have hplanAt : (planNoIntraOf K .repaired p (pushCta r))[g.pEmit r]? =
            some (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩) := by
          simp only [planNoIntraOf, agentRole_pushCta, pushPlan_getElem?, hlt, ↓reduceIte, pushFlagStep_repaired]
        have hsegDef : seg = (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).seg := by
          simpa [fwdNoIntraBarLaunch, hplanAt] using hcode
        subst hsegDef
        have hmemP := mem_frame_preserve_push inv r (g.pEmit r) hrun hlt rfl
        refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
          inv.pendingAll, inv.pendingOfTag, inv.pendingNodup,
          ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, ?_, hmemP.2.1, hmemP.2.2.1, hmemP.2.2.2.1, hmemP.2.2.2.2.1,
          hmemP.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.1,
          hmemP.2.2.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.2.2.1, hmemP.2.2.2.2.2.2.2.2.2.2.1,
          ?_, hmemP.2.2.2.2.2.2.2.2.2.2.2.2⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; have := inv.pBounds r'; omega
          · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
        · intro r'; simp only [g', Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
        · intro r'; by_cases h : r' = r
          · subst h; right; left
            refine ⟨hlt, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdNoIntraBarLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
            exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
          refine ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], ?_⟩
          rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
          · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
              (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
          · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.pSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              refine ⟨by omega, _, _, hist_getElem?_append_self, Or.inl ⟨by omega, ?_, ?_⟩⟩
              · rw [hsegEq]; exact (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1
              · rw [hsegEq]; exact (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k (by omega)
              refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
              rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
              · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                  (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
              · exact Or.inr hEnd
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
            refine ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
            rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
            · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).1,
                (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem).2⟩
            · exact Or.inr hEnd
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.pSeg r'
              · rw [hkn, Function.update_self]; exact (inv.pEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.pMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with h | h | ⟨r', k, hk, rfl⟩ | h | h
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · right; right; left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.pSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; right; right; left; refine ⟨r, g.pSeg r, by simp [g'], by simp [g']⟩
        · rw [htrEq]; exact inv.cntPeBar
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro r' idx; rw [hmemP.1]; exact inv.memSig r' idx
        · intro s0 d k hk h
          apply hmemP.2.2.2.2.2.2.2.2.2.2.2.1 s0 d k hk
          rcases h with h0 | ⟨h1, hp⟩
          · exact Or.inl h0
          · right; refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hp
              by_cases heq : g.pSeg d = 24
              · left; exact ⟨rfl, by omega⟩
              · right; omega
            · simp only [g', Function.update_of_ne hd] at hp; exact Or.inr hp
      · -- Final finish segment on `pushCta r` (`g.pEmit r = K * 27`)
        have heqK : g.pEmit r = K * 27 := by have := (inv.pBounds r).2.2; omega
        have hplanAt : (planNoIntraOf K .repaired p (pushCta r))[g.pEmit r]? = none := by
          simp [planNoIntraOf, pushPlan_getElem?, heqK]
        have hsegDef : seg = idleSeg (pushCta r) := by simpa [fwdNoIntraBarLaunch, hplanAt] using hcode
        subst hsegDef
        simp only [idleSeg, Option.some.injEq] at hrun; subst hrun
        refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
          inv.pendingAll, inv.pendingOfTag, inv.pendingNodup,
          ?_, ?_, ?_, ?_, inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
          inv.ordPeOpen, inv.ordPeClose,
          inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
          inv.ordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1,
          inv.ordRelayWait, inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, inv.ordPushFwdWait, inv.ordPushMetaWait,
          inv.sigLockstep, inv.memSig, inv.memInSplits, inv.memInput, inv.memPerNodeOff, inv.memInOff,
          inv.memRecvSplits, inv.memRecvOffsets, inv.memOutSplits, inv.memOutOff,
          inv.memRelayData, inv.memRecvData, ?_, inv.memFrame⟩
        · intro r'; by_cases h : r' = r
          · subst h; simp only [g', Function.update_self]; omega
          · simp only [g', Function.update_of_ne h]; exact inv.pBounds r'
        · intro r'; simp only [g', Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
        · intro r'; by_cases h : r' = r
          · subst h; right; right
            refine ⟨heqK, by simp only [g', Function.update_self]; omega, ?_⟩
            simp [g', fwdNoIntraBarLaunch, hplanAt, Next.cursor]
          · simp only [g', Function.update_of_ne h, Function.update_of_ne (fun heq => h (pushCta_inj heq))]
            exact inv.pcPush r'
        · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
        · intro r' k hk; obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, R, W, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro r' k hk
          by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self] at hk ⊢
            by_cases hkEq : k = g.pSeg r'
            · subst hkEq; simp only [Function.update_self, List.length_append, List.length_singleton]
              exact ⟨by omega, ∅, ∅, hist_getElem?_append_self, Or.inr ⟨by omega, rfl, rfl⟩⟩
            · simp only [Function.update_of_ne hkEq, List.length_append, List.length_singleton]
              obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k (by omega)
              exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
          · simp only [g', Function.update_of_ne hr', List.length_append, List.length_singleton] at hk ⊢
            obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k hk
            exact ⟨by omega, R, W, by rw [hist_getElem?_append_left hidx, hat], hRW⟩
        · intro r' k hk; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k hk
          exact ⟨by dsimp only [g']; simp; omega, by dsimp only [g']; rw [hist_getElem?_append_left hidx, hat]⟩
        · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
          exact ⟨h1, h2, by dsimp only [g']; simp; omega, h4, by dsimp only [g']; rw [hist_getElem?_append_left h3, h5]; rfl⟩
        · intro r'; by_cases hr' : r' = r
          · subst hr'; simp only [g', Function.update_self]; constructor
            · intro k hk; rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').1 k hk
            · intro k hk
              by_cases hkn : k + 1 = g.pSeg r'
              · rw [hkn, Function.update_self]; exact (inv.pEmitAt r' k (by omega)).1
              · rw [Function.update_of_ne hkn]; exact (inv.pMono r').2 k (by omega)
          · simp only [g', Function.update_of_ne hr']; exact inv.pMono r'
        · intro idx x hx
          by_cases hlen : idx < s.history.length
          · rw [hist_getElem?_append_left hlen] at hx
            rcases inv.histExhaust idx x hx with h | h | ⟨r', k, hk, rfl⟩ | h | h
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · right; right; left; refine ⟨r', k, ?_, ?_⟩
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self]; omega
                · simp only [g', Function.update_of_ne hr']; exact hk
              · by_cases hr' : r' = r
                · subst hr'; simp only [g', Function.update_self, Function.update_of_ne (show k ≠ g.pSeg r' by omega)]
                · simp only [g', Function.update_of_ne hr']
            · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
            · exact or5_last h
          · have heq : idx = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
            subst heq; right; right; left; refine ⟨r, g.pSeg r, by simp [g'], by simp [g']⟩
        · rw [htrEq]; exact inv.cntPeBar
        · intro r'; rw [htrEq]; exact inv.cntGridBar r'
        · intro r'; rw [htrEq]; exact inv.cntPushDeliv r'
        · intro r'; rw [htrEq]; exact inv.cntFwdDeliv r'
        · intro s0 d k hk h
          apply inv.memOutputData s0 d k hk
          rcases h with h0 | ⟨h1, hp⟩
          · exact Or.inl h0
          · right; refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [g', Function.update_self] at hp
              have hKpos : 0 < K := by cases K with | zero => omega | succ _ => omega
              omega
            · simp only [g', Function.update_of_ne hd] at hp; exact hp

private def metaGhostNext (g : Ghost) (r : Fin 4) (histLen : Nat) : Ghost :=
  { g with
    mEmit := Function.update g.mEmit r (g.mEmit r + 1)
    mEmitIdx := Function.update g.mEmitIdx r (Function.update (g.mEmitIdx r) (g.mEmit r) histLen) }

private theorem mEmit_lt_metaGhostNext {g : Ghost} {r r' : Fin 4} {n k : Nat} (h : k < g.mEmit r') :
    k < (metaGhostNext g r n).mEmit r' := by
  by_cases hr : r' = r
  · subst hr; simp only [metaGhostNext, Function.update_self]; omega
  · simp only [metaGhostNext, Function.update_of_ne hr]; exact h

private def pushGhostNext (g : Ghost) (r : Fin 4) (histLen : Nat) : Ghost :=
  { g with
    pEmit := Function.update g.pEmit r (g.pEmit r + 1)
    pEmitIdx := Function.update g.pEmitIdx r (Function.update (g.pEmitIdx r) (g.pEmit r) histLen) }

private theorem meta_fire_cnts {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4) :
    let l := g.mEmit r / 59
    let sm : Fin 59 := ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
    let g' := metaGhostNext g r s.history.length
    Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaNoIntraRepStep p r l sm).emit.event)]) peBar = (peBarCount59 g') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaNoIntraRepStep p r l sm).emit.event)]) (gridBar r') = (gridBarCount59 g') r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaNoIntraRepStep p r l sm).emit.event)]) (.delivered (pushCta r')) = g'.pushDelivCnt r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(metaCta r, (metaNoIntraRepStep p r l sm).emit.event)]) (.delivered (metaCta r')) = g'.fwdDelivCnt r') := by
  dsimp only
  set em := g.mEmit r
  set l := em / 59
  set sm : Fin 59 := ⟨em % 59, Nat.mod_lt _ (by decide)⟩
  set g' := metaGhostNext g r s.history.length
  have hpeUpd : (peBarCount59 g') = (peBarCount59 g) + (if sm.val = 12 ∨ sm.val = 57 then 1 else 0) := by
    unfold peBarCount59
    have hstep : ∀ q : Fin 4, metaPeArr59 true (g'.mEmit q) =
        metaPeArr59 true (g.mEmit q) + (if q = r ∧ (sm.val = 12 ∨ sm.val = 57) then 1 else 0) := by
      intro q; by_cases h : q = r
      · subst h; simp only [g', metaGhostNext, Function.update_self, true_and]; exact metaPeArr_succ_true em
      · simp only [g', metaGhostNext, Function.update_of_ne h, h, false_and, ↓reduceIte, Nat.add_zero]
    rw [hstep 0, hstep 1, hstep 2, hstep 3]; fin_cases r <;> simp <;> omega
  have hgrUpd : ∀ r', (gridBarCount59 g') r' = (gridBarCount59 g) r' +
      (if r' = r ∧ (sm.val = 14 ∨ sm.val = 42 ∨ sm.val = 55) then 1 else 0) := by
    intro r'; unfold gridBarCount59
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self, true_and]
      change metaGridArr59 (em + 1) + pushGridArr (g.pEmit r') = metaGridArr59 em + pushGridArr (g.pEmit r') + _
      rw [metaGridArr_succ em]; dsimp only [sm]; omega
    · simp only [g', metaGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [counter_value_append_one, inv.cntPeBar, hpeUpd]
    cases hb : (metaNoIntraRepStep p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (sm.val = 12 ∨ sm.val = 57) := by
        rintro (h12 | h51)
        · have hsEq : sm = ⟨12, by decide⟩ := Fin.ext h12
          rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h51
          rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp [hne]
    | some b =>
      by_cases hbc : b.counter = peBar
      · have hbar := metaCoreStep_bar_bump false .repaired p r l sm (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨_, rfl, ⟨_, h12⟩ | h51⟩ | ⟨hne, _⟩
        · simp [SignalOp.apply, h12]
        · simp [SignalOp.apply, h51]
        · exact absurd hne (peBar_ne_gridBar _)
      · have hne : ¬ (sm.val = 12 ∨ sm.val = 57) := by
          rintro (h12 | h51)
          · have hsEq : sm = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sm = ⟨57, by decide⟩ := Fin.ext h51
            rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp [hbc, hne]
  · intro r'; rw [counter_value_append_one, inv.cntGridBar r', hgrUpd r']
    cases hb : (metaNoIntraRepStep p r l sm).emit.event.bump? with
    | none =>
      have hne : ¬ (r' = r ∧ (sm.val = 14 ∨ sm.val = 42 ∨ sm.val = 55)) := by
        rintro ⟨_, h14 | h44 | h49⟩
        · have hsEq : sm = ⟨14, by decide⟩ := Fin.ext h14
          rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h44
          rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sm = ⟨55, by decide⟩ := Fin.ext h49
          rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp only [hne, ↓reduceIte, Nat.add_zero]
    | some b =>
      by_cases hbc : b.counter = gridBar r'
      · have hbar := metaCoreStep_bar_bump false .repaired p r l sm (c := gridBar r') (by simp [gridBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hne, _⟩ | ⟨hrEq, rfl, h14 | h44 | h49⟩
        · exact absurd hne (peBar_ne_gridBar r').symm
        · simp [SignalOp.apply, gridBar_inj hrEq, h14]
        · simp [SignalOp.apply, gridBar_inj hrEq, h44]
        · simp [SignalOp.apply, gridBar_inj hrEq, h49]
      · have hne : ¬ (r' = r ∧ (sm.val = 14 ∨ sm.val = 42 ∨ sm.val = 55)) := by
          rintro ⟨rfl, h14 | h44 | h49⟩
          · have hsEq : sm = ⟨14, by decide⟩ := Fin.ext h14
            rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sm = ⟨42, by decide⟩ := Fin.ext h44
            rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sm = ⟨55, by decide⟩ := Fin.ext h49
            rw [hsEq] at hb; simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp only [hbc, ↓reduceIte, hne, Nat.add_zero]
  · intro r'; rw [counter_value_append_one, inv.cntPushDeliv r']
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep; generalize metaStepKind (embedNoIntra sm) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', metaGhostNext]
  · intro r'; rw [counter_value_append_one, inv.cntFwdDeliv r']
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep; generalize metaStepKind (embedNoIntra sm) = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', metaGhostNext]

private theorem push_fire_cnts {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4) :
    let l := g.pEmit r / 27
    let sp : Fin 27 := ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
    let g' := pushGhostNext g r s.history.length
    Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) peBar = (peBarCount59 g') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (gridBar r') = (gridBarCount59 g') r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (.delivered (pushCta r')) = g'.pushDelivCnt r') ∧
    (∀ r' : Fin 4, Counter.value (multiForwardingNoIntraBarLaunch K reach p w).initialCount
      (s.trace ++ [(pushCta r, (pushRepStep p r l sp).emit.event)]) (.delivered (metaCta r')) = g'.fwdDelivCnt r') := by
  dsimp only
  set em := g.pEmit r
  set l := em / 27
  set sp : Fin 27 := ⟨em % 27, Nat.mod_lt _ (by decide)⟩
  set g' := pushGhostNext g r s.history.length
  have hgrUpd : ∀ r', (gridBarCount59 g') r' = (gridBarCount59 g) r' +
      (if r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25) then 1 else 0) := by
    intro r'; unfold gridBarCount59
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self, true_and]
      change metaGridArr59 (g.mEmit r') + pushGridArr (em + 1) = metaGridArr59 (g.mEmit r') + pushGridArr em + _
      rw [pushGridArr_succ em]; dsimp only [sp]; omega
    · simp only [g', pushGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [counter_value_append_one, inv.cntPeBar]
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none => simp [g', pushGhostNext, peBarCount59]
    | some b =>
      by_cases hbc : b.counter = peBar
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
        exact absurd hbar.1 (peBar_ne_gridBar r)
      · simp [hbc, g', pushGhostNext, peBarCount59]
  · intro r'; rw [counter_value_append_one, inv.cntGridBar r', hgrUpd r']
    cases hb : (pushRepStep p r l sp).emit.event.bump? with
    | none =>
      have hne : ¬ (r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25)) := by
        rintro ⟨_, h0 | h12 | h17⟩
        · have hsEq : sp = ⟨0, by decide⟩ := Fin.ext h0
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sp = ⟨12, by decide⟩ := Fin.ext h12
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
        · have hsEq : sp = ⟨25, by decide⟩ := Fin.ext h17
          rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
      simp only [hne, ↓reduceIte, Nat.add_zero]
    | some b =>
      by_cases hbc : b.counter = gridBar r'
      · have hbar := pushFlagStep_bar_bump .repaired p r l sp (c := gridBar r') (by simp [gridBar, Counter.IsBarrier]) hb hbc
        rcases hbar with ⟨hrEq, rfl, h0 | h12 | h17⟩
        · simp [SignalOp.apply, gridBar_inj hrEq, h0]
        · simp [SignalOp.apply, gridBar_inj hrEq, h12]
        · simp [SignalOp.apply, gridBar_inj hrEq, h17]
      · have hne : ¬ (r' = r ∧ (sp.val = 0 ∨ sp.val = 12 ∨ sp.val = 25)) := by
          rintro ⟨rfl, h0 | h12 | h17⟩
          · have hsEq : sp = ⟨0, by decide⟩ := Fin.ext h0
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sp = ⟨12, by decide⟩ := Fin.ext h12
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
          · have hsEq : sp = ⟨25, by decide⟩ := Fin.ext h17
            rw [hsEq] at hb; simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, Event.bump?, FwdFlags.repaired] at hb
            subst hb; exact hbc rfl
        simp only [hbc, ↓reduceIte, hne, Nat.add_zero]
  · intro r'; rw [counter_value_append_one, inv.cntPushDeliv r']
    unfold pushRepStep pushFlagStep; generalize pushStepKind sp = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', pushGhostNext]
  · intro r'; rw [counter_value_append_one, inv.cntFwdDeliv r']
    unfold pushRepStep pushFlagStep; generalize pushStepKind sp = kind
    cases kind <;> dsimp only <;> (try split_ifs) <;> simp [mkStep, Event.bump?, peBar, intraBar, gridBar, FwdFlags.repaired, g', pushGhostNext]

private theorem fwdInv_meta_step_lift {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {mem' : DistState} {pend' : List Outstanding}
    (hltK : g.mEmit r < K * 59) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hpendAll : ∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ (tagInit59 (metaGhostNext g r s.history.length)) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (tagInitIdx59 (metaGhostNext g r s.history.length)) tag ∧ o.values = none)
    (hpendTag : ∀ tag : TxTag, tag.launch < K → (tagInit59 (metaGhostNext g r s.history.length)) tag = true →
      g.deliv tag = false →
      ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (tagInitIdx59 (metaGhostNext g r s.history.length)) tag)
    (hpendNd : ∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start)
    (hordPeOpen : ∀ l' r₁ r₂, l' * 59 + 13 < (metaGhostNext g r s.history.length).mEmit r₁ →
      l' * 59 + 12 < (metaGhostNext g r s.history.length).mEmit r₂ ∧
      (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 59 + 12) <
        (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 59 + 13))
    (hordPeClose : ∀ l' r₁ r₂, l' * 59 + 58 < (metaGhostNext g r s.history.length).mEmit r₁ →
      l' * 59 + 57 < (metaGhostNext g r s.history.length).mEmit r₂ ∧
      (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 59 + 57) <
        (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 59 + 58))
    (hordGr1M : ∀ l' r', l' * 59 + 15 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 0 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 0) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * 59 + 15))
    (hordGr2M : ∀ l' r', l' * 59 + 43 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 12 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 12) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * 59 + 43))
    (hordGr3M : ∀ l' r', l' * 59 + 56 < (metaGhostNext g r s.history.length).mEmit r' →
      l' * 27 + 25 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 25) < (metaGhostNext g r s.history.length).mEmitIdx r' (l' * 59 + 56))
    (hordMetaWait : ∀ l' (d s0 : Fin 4) (k' : Fin 2), l' * 59 + 24 + 2 * s0.val + k'.val < (metaGhostNext g r s.history.length).mEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < (metaGhostNext g r s.history.length).mEmitIdx d (l' * 59 + 24 + 2 * s0.val + k'.val))
    (hordRelayWait : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 59 + 32 + sn.val < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let st := l' * 27 + (if nodeOf rl = 0 then 6 else 11)
      st < g.pEmit s0 ∧ g.pEmitIdx s0 st < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * 59 + 32 + sn.val))
    (hordFwdQuiet0 : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 59 + 36 < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d0 := rankOf (nodeOf rl) 0
      g.deliv (.fwd l' s0 d0) = true ∧ g.delivIdx (.fwd l' s0 d0) < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * 59 + 36))
    (hordFwdQuiet1 : ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 59 + 40 < (metaGhostNext g r s.history.length).mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d1 := rankOf (nodeOf rl) 1
      g.deliv (.fwd l' s0 d1) = true ∧ g.delivIdx (.fwd l' s0 d1) < (metaGhostNext g r s.history.length).mEmitIdx rl (l' * 59 + 40))
    (hordFwdWait : ∀ l' (d : Fin 4) (srcLr : Fin 2), l' * 59 + 44 + srcLr.val < (metaGhostNext g r s.history.length).mEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 59 + (if localRankOf d = 0 then 37 else 41)
      st < (metaGhostNext g r s.history.length).mEmit rl ∧
      (metaGhostNext g r s.history.length).mEmitIdx rl st < (metaGhostNext g r s.history.length).mEmitIdx d (l' * 59 + 44 + srcLr.val))
    (hsigLock : ∀ (r' : Fin 4) (idx : Fin 12),
      sigWriteCnt59 (metaGhostNext g r s.history.length) r' idx ≤ sigZeroCnt59 ((metaGhostNext g r s.history.length).mEmit r') idx ∧
      sigZeroCnt59 ((metaGhostNext g r s.history.length).mEmit r') idx ≤ sigWriteCnt59 (metaGhostNext g r s.history.length) r' idx + 1)
    (hmemSig : ∀ (r' : Fin 4) (idx : Fin 12), mem'.cell (sigCellOf r' idx) =
      if sigZeroCnt59 ((metaGhostNext g r s.history.length).mEmit r') idx = 0 then init.cell (sigCellOf r' idx)
      else .of .nat (if sigWriteCnt59 (metaGhostNext g r s.history.length) r' idx = sigZeroCnt59 ((metaGhostNext g r s.history.length).mEmit r') idx then 1 else 0))
    (hmemNonSig : ∀ q, (∀ r' idx, q ≠ sigCellOf r' idx) → mem'.cell q = s.mem.cell q) :
    FwdNoIntraInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem'
        history := s.history ++ [.issued (metaCta r)
          (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pend'
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  let g' := metaGhostNext g r s.history.length
  let u : Config Nat :=
    { mem := mem'
      history := s.history ++ [.issued (metaCta r)
        (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit]
      pending := pend'
      pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) }
  have hact : (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit.actor = metaCta r :=
    (metaCoreStep_props false .repaired p r _ _).2.2
  have htr : u.trace = s.trace ++ [(metaCta r, (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit.event)] := by
    simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, hact]
  have hcnts := meta_fire_cnts inv r
  have hmEmit_mono : ∀ r' k', k' < g.mEmit r' → k' < g'.mEmit r' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; omega
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact hk'
  have hmEmitIdx_of_lt : ∀ r' k', k' < g.mEmit r' → g'.mEmitIdx r' k' = g.mEmitIdx r' k' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self, Function.update_of_ne (show k' ≠ g.mEmit r' by omega)]
    · simp only [g', metaGhostNext, Function.update_of_ne hr']
  have hdisj : ∀ q, q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
      q.region ≠ ("fwd_signal" : RegionName) → mem'.cell q = s.mem.cell q := fun q ⟨h1, h2, h3⟩ =>
    hmemNonSig q fun r' idx heq => by
      have := congrArg Addr.region heq
      unfold sigCellOf at this; split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell] at this <;> contradiction
  refine ⟨?_, inv.pBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.pMono, ?_,
    hpendAll, hpendTag, hpendNd,
    by rw [htr]; exact hcnts.1,
    fun r' => by rw [htr]; exact hcnts.2.1 r', fun r' => by rw [htr]; exact hcnts.2.2.1 r',
    fun r' => by rw [htr]; exact hcnts.2.2.2 r',
    inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
    hordPeOpen, hordPeClose, hordGr1M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr2M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr3M,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' hlt; exact ⟨hmEmit_mono r' _ h1, by rw [hmEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordMetaWait, inv.ordPushQuiet0, inv.ordPushQuiet1, hordRelayWait,
    hordFwdQuiet0, hordFwdQuiet1, hordFwdWait,
    fun l' d lr hlt => by obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr hlt; exact ⟨hmEmit_mono _ _ h1, by rw [hmEmitIdx_of_lt _ _ h1]; exact h2⟩,
    inv.ordPushMetaWait,
    hsigLock, hmemSig,
    fun s0 d => by rw [hdisj _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d,
    fun s0 idx => by rw [hdisj _ (by simp [inputCell])]; exact inv.memInput s0 idx,
    fun r' d h => by rw [hdisj _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h,
    fun r' d h => by rw [hdisj _ (by simp [inOffCell])]; exact inv.memInOff r' d h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvSplitsCell])]; exact inv.memRecvSplits l' d s0 h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvOffsetsCell])]; exact inv.memRecvOffsets l' d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l' s0 d k' hk' hd,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l' s0 d k' hk' hd,
    fun s0 d k' hk' h => by rw [hdisj _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s0 d k' hk' h,
    fun q hq => by rw [hmemNonSig q (fun r' idx heq => hq (Or.inr (Or.inr (Or.inl ⟨r', idx, heq⟩))))]; exact inv.memFrame q hq⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; omega
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact inv.mBounds r'
  · intro r'; by_cases hr' : r' = r
    · subst hr'; left; simp [g', metaGhostNext, hsegEq]
    · simp only [g', metaGhostNext, Function.update_of_ne hr', Function.update_of_ne (fun heq => hr' (metaCta_inj heq))]
      exact inv.pcMeta r'
  · intro r'; simp only [g', metaGhostNext, Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r'))]; exact inv.pcPush r'
  · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ metaCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self] at hk' ⊢
      by_cases heq : k' = g.mEmit r'
      · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
        exact ⟨by omega, hist_getElem?_append_self⟩
      · simp only [Function.update_of_ne heq, List.length_append, List.length_singleton]
        obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' (by omega)
        exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
    · simp only [g', metaGhostNext, Function.update_of_ne hr', List.length_append, List.length_singleton] at hk' ⊢
      obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'
      exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; dsimp only [g', metaGhostNext] at hk' ⊢
    obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'
    exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
    have hti : (tagInit59 g') tag = true := by
      unfold tagInit59 at h2 ⊢; cases hm : tag.isMeta with
      | false => simpa [hm, g', metaGhostNext] using h2
      | true => simp only [hm, ↓reduceIte, decide_eq_true_eq] at h2 ⊢; exact hmEmit_mono _ _ h2
    have htii : (tagInitIdx59 g') tag = (tagInitIdx59 g) tag := by
      unfold tagInitIdx59; cases hm : tag.isMeta with
      | false => simp [hm, g', metaGhostNext]
      | true =>
        simp only [hm, ↓reduceIte]
        simp only [tagInit59, hm, ↓reduceIte, decide_eq_true_eq] at h2
        exact hmEmitIdx_of_lt _ _ h2
    exact ⟨h1, hti, by dsimp only [g', metaGhostNext]; simp; omega, by rw [htii]; exact h4, by rw [htii]; dsimp only [g', metaGhostNext]; rw [hist_getElem?_append_left h3, h5]⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', metaGhostNext, Function.update_self]; constructor
      · intro k' hk'; by_cases heq : k' = g.mEmit r'
        · subst heq; rw [Function.update_self]; exact (inv.mSegAt r' (g.mEmit r') (by omega)).1
        · rw [Function.update_of_ne heq]; exact (inv.mMono r').1 k' (by omega)
      · intro k' hk'; rw [Function.update_of_ne (by omega)]; exact (inv.mMono r').2 k' hk'
    · simp only [g', metaGhostNext, Function.update_of_ne hr']; exact inv.mMono r'
  · intro idx x hx; by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | ⟨r', k', hk', rfl⟩ | h | h | h
      · exact Or.inl h
      · right; left; refine ⟨r', k', hmEmit_mono r' k' hk', (hmEmitIdx_of_lt r' k' hk').symm⟩
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
      · exact or5_last h
    · have heq : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
      subst heq; right; left; exact ⟨r, g.mEmit r, by simp [g', metaGhostNext], by simp [g', metaGhostNext]⟩

private theorem fwdInv_push_step_lift {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {mem' : DistState} {pend' : List Outstanding}
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hpendAll : ∀ o ∈ pend', ∃ tag : TxTag, tag.launch < K ∧ (tagInit59 (pushGhostNext g r s.history.length)) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (tagInitIdx59 (pushGhostNext g r s.history.length)) tag ∧ o.values = none)
    (hpendTag : ∀ tag : TxTag, tag.launch < K → (tagInit59 (pushGhostNext g r s.history.length)) tag = true →
      g.deliv tag = false →
      ∃ o ∈ pend', o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (tagInitIdx59 (pushGhostNext g r s.history.length)) tag)
    (hpendNd : ∀ pre o mid o' post, pend' = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start)
    (hordGr1P : ∀ l' r', l' * 27 + 1 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * 59 + 14 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 59 + 14) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 1))
    (hordGr2P : ∀ l' r', l' * 27 + 13 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * 59 + 42 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 59 + 42) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 13))
    (hordGr3P : ∀ l' r', l' * 27 + 26 < (pushGhostNext g r s.history.length).pEmit r' →
      l' * 59 + 55 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 59 + 55) < (pushGhostNext g r s.history.length).pEmitIdx r' (l' * 27 + 26))
    (hordPushQuiet0 : ∀ l' (s0 d : Fin 4), nodeOf d = 0 → l' * 27 + 5 < (pushGhostNext g r s.history.length).pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < (pushGhostNext g r s.history.length).pEmitIdx s0 (l' * 27 + 5))
    (hordPushQuiet1 : ∀ l' (s0 d : Fin 4), nodeOf d = 1 → l' * 27 + 10 < (pushGhostNext g r s.history.length).pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < (pushGhostNext g r s.history.length).pEmitIdx s0 (l' * 27 + 10))
    (hordPushFwdWait : ∀ l' (d : Fin 4) (srcLr : Fin 2), l' * 27 + 14 + srcLr.val < (pushGhostNext g r s.history.length).pEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 59 + (if localRankOf d = 0 then 37 else 41)
      st < g.mEmit rl ∧ g.mEmitIdx rl st < (pushGhostNext g r s.history.length).pEmitIdx d (l' * 27 + 14 + srcLr.val))
    (hordPushMetaWait : ∀ l' (d s0 : Fin 4) (k' : Fin 2), l' * 27 + 16 + 2 * s0.val + k'.val < (pushGhostNext g r s.history.length).pEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < (pushGhostNext g r s.history.length).pEmitIdx d (l' * 27 + 16 + 2 * s0.val + k'.val))
    (hsigLock : ∀ (r' : Fin 4) (idx : Fin 12),
      sigWriteCnt59 (pushGhostNext g r s.history.length) r' idx ≤ sigZeroCnt59 (g.mEmit r') idx ∧
      sigZeroCnt59 (g.mEmit r') idx ≤ sigWriteCnt59 (pushGhostNext g r s.history.length) r' idx + 1)
    (hmemSig : ∀ (r' : Fin 4) (idx : Fin 12), mem'.cell (sigCellOf r' idx) =
      if sigZeroCnt59 (g.mEmit r') idx = 0 then init.cell (sigCellOf r' idx)
      else .of .nat (if sigWriteCnt59 (pushGhostNext g r s.history.length) r' idx = sigZeroCnt59 (g.mEmit r') idx then 1 else 0))
    (hmemNonSig : ∀ q, (∀ r' idx, q ≠ sigCellOf r' idx) → mem'.cell q = s.mem.cell q) :
    FwdNoIntraInv K reach p w init (pushGhostNext g r s.history.length)
      { mem := mem'
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pend'
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  let g' := pushGhostNext g r s.history.length
  let u : Config Nat :=
    { mem := mem'
      history := s.history ++ [.issued (pushCta r)
        (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
      pending := pend'
      pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) }
  have hact : (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.actor = pushCta r :=
    (pushFlagStep_props .repaired p r _ _).2.2
  have htr : u.trace = s.trace ++ [(pushCta r, (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.event)] := by
    simp [u, Machine.trace, List.filterMap_append, Occurrence.event?, hact]
  have hcnts := push_fire_cnts inv r
  have hpEmit_mono : ∀ r' k', k' < g.pEmit r' → k' < g'.pEmit r' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; omega
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact hk'
  have hpEmitIdx_of_lt : ∀ r' k', k' < g.pEmit r' → g'.pEmitIdx r' k' = g.pEmitIdx r' k' := fun r' k' hk' => by
    by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self, Function.update_of_ne (show k' ≠ g.pEmit r' by omega)]
    · simp only [g', pushGhostNext, Function.update_of_ne hr']
  have hdisj : ∀ q, q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
      q.region ≠ ("fwd_signal" : RegionName) → mem'.cell q = s.mem.cell q := fun q ⟨h1, h2, h3⟩ =>
    hmemNonSig q fun r' idx heq => by
      have := congrArg Addr.region heq
      unfold sigCellOf at this; split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell] at this <;> contradiction
  refine ⟨inv.mBounds, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.mMono, ?_, ?_,
    hpendAll, hpendTag, hpendNd,
    by rw [htr]; exact hcnts.1,
    fun r' => by rw [htr]; exact hcnts.2.1 r', fun r' => by rw [htr]; exact hcnts.2.2.1 r',
    fun r' => by rw [htr]; exact hcnts.2.2.2 r',
    inv.metaDelivEq, inv.pushDelivEq, inv.fwdDelivEq,
    inv.ordPeOpen, inv.ordPeClose,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr1P,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr2P,
    fun l' r' hlt => by obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' hlt; exact ⟨hpEmit_mono r' _ h1, by rw [hpEmitIdx_of_lt r' _ h1]; exact h2⟩,
    hordGr3P,
    inv.ordMetaWait, hordPushQuiet0, hordPushQuiet1,
    fun l' rl sn hlt => by obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt; exact ⟨hpEmit_mono _ _ h1, by rw [hpEmitIdx_of_lt _ _ h1]; exact h2⟩,
    inv.ordFwdQuiet0, inv.ordFwdQuiet1, inv.ordFwdWait, hordPushFwdWait, hordPushMetaWait,
    hsigLock, hmemSig,
    fun s0 d => by rw [hdisj _ (by simp [inSplitsCell])]; exact inv.memInSplits s0 d,
    fun s0 idx => by rw [hdisj _ (by simp [inputCell])]; exact inv.memInput s0 idx,
    fun r' d h => by rw [hdisj _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d h,
    fun r' d h => by rw [hdisj _ (by simp [inOffCell])]; exact inv.memInOff r' d h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvSplitsCell])]; exact inv.memRecvSplits l' d s0 h,
    fun l' d s0 h => by rw [hdisj _ (by simp [recvOffsetsCell])]; exact inv.memRecvOffsets l' d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outSplitsCell])]; exact inv.memOutSplits d s0 h,
    fun d s0 h => by rw [hdisj _ (by simp [outOffCell])]; exact inv.memOutOff d s0 h,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.relayDataCell, relayCell])]; exact inv.memRelayData l' s0 d k' hk' hd,
    fun l' s0 d k' hk' hd => by rw [hdisj _ (by simp [Params.recvDataCell, recvCell])]; exact inv.memRecvData l' s0 d k' hk' hd,
    fun s0 d k' hk' h => by rw [hdisj _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s0 d k' hk' h,
    fun q hq => by rw [hmemNonSig q (fun r' idx heq => hq (Or.inr (Or.inr (Or.inl ⟨r', idx, heq⟩))))]; exact inv.memFrame q hq⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; omega
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact inv.pBounds r'
  · intro r'; simp only [g', pushGhostNext, Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcMeta r'
  · intro r'; by_cases hr' : r' = r
    · subst hr'; left; simp [g', pushGhostNext, hsegEq]
    · simp only [g', pushGhostNext, Function.update_of_ne hr', Function.update_of_ne (fun heq => hr' (pushCta_inj heq))]
      exact inv.pcPush r'
  · intro a' ha'; dsimp only; rw [Function.update_of_ne (show a' ≠ pushCta r by rintro rfl; simp at ha')]; exact inv.pcNone a' ha'
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (metaRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'
    exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro r' k' hk'; dsimp only [g', pushGhostNext] at hk' ⊢
    obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
    refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
    rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
    · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').1,
        (pushRepStep_seg_reads_writes_const p r' _ _ s.mem mem').2⟩
    · exact Or.inr hEnd
  · intro r' k' hk'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self] at hk' ⊢
      by_cases heq : k' = g.pEmit r'
      · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
        exact ⟨by omega, hist_getElem?_append_self⟩
      · simp only [Function.update_of_ne heq, List.length_append, List.length_singleton]
        obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' (by omega)
        exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
    · simp only [g', pushGhostNext, Function.update_of_ne hr', List.length_append, List.length_singleton] at hk' ⊢
      obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'
      exact ⟨by omega, by rw [hist_getElem?_append_left hidx, hat]⟩
  · intro tag hd; obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt tag hd
    have hti : (tagInit59 g') tag = true := by
      unfold tagInit59 at h2 ⊢; cases hm : tag.isMeta with
      | true => simpa [hm, g', pushGhostNext] using h2
      | false => simp only [hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 ⊢; exact hpEmit_mono _ _ h2
    have htii : (tagInitIdx59 g') tag = (tagInitIdx59 g) tag := by
      unfold tagInitIdx59; cases hm : tag.isMeta with
      | true => simp [hm, g', pushGhostNext]
      | false =>
        simp only [hm, Bool.false_eq_true, ↓reduceIte]
        simp only [tagInit59, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
        exact hpEmitIdx_of_lt _ _ h2
    exact ⟨h1, hti, by dsimp only [g', pushGhostNext]; simp; omega, by rw [htii]; exact h4, by rw [htii]; dsimp only [g', pushGhostNext]; rw [hist_getElem?_append_left h3, h5]⟩
  · intro r'; by_cases hr' : r' = r
    · subst hr'; simp only [g', pushGhostNext, Function.update_self]; constructor
      · intro k' hk'; by_cases heq : k' = g.pEmit r'
        · subst heq; rw [Function.update_self]; exact (inv.pSegAt r' (g.pEmit r') (by omega)).1
        · rw [Function.update_of_ne heq]; exact (inv.pMono r').1 k' (by omega)
      · intro k' hk'; rw [Function.update_of_ne (by omega)]; exact (inv.pMono r').2 k' hk'
    · simp only [g', pushGhostNext, Function.update_of_ne hr']; exact inv.pMono r'
  · intro idx x hx; by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | h | h | ⟨r', k', hk', rfl⟩ | h
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · right; right; right; left; refine ⟨r', k', hpEmit_mono r' k' hk', (hpEmitIdx_of_lt r' k' hk').symm⟩
      · exact or5_last h
    · have heq : idx = s.history.length := by have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
      subst heq; right; right; right; left; exact ⟨r, g.pEmit r, by simp [g', pushGhostNext], by simp [g', pushGhostNext]⟩

/-! ### Reusable non-triggering step helpers for `metaCta` and `pushCta` -/

private theorem meta_tagInit_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hni : ¬ (16 ≤ g.mEmit r % 59 ∧ g.mEmit r % 59 < 24) ∧
           g.mEmit r % 59 ≠ 34 ∧ g.mEmit r % 59 ≠ 35 ∧ g.mEmit r % 59 ≠ 38 ∧ g.mEmit r % 59 ≠ 39)
    (tag : TxTag) :
    (tagInit59 (metaGhostNext g r n)) tag = (tagInit59 g) tag ∧
    ((tagInit59 g) tag = true → (tagInitIdx59 (metaGhostNext g r n)) tag = (tagInitIdx59 g) tag) := by
  have hne : tag.isMeta = true → tag.rank = r → (txInitStep59 tag) ≠ g.mEmit r := by
    intro hm _ heq
    have hmod : (txInitStep59 tag) % 59 = g.mEmit r % 59 := congrArg (· % 59) heq
    cases tag with
    | split l _ d => simp only [txInitStep59] at hmod; have := d.isLt; have hmd : (l * 59 + 16 + 2 * d.val) % 59 = 16 + 2 * d.val := (by omega); omega
    | offset l _ d => simp only [txInitStep59] at hmod; have := d.isLt; have hmd : (l * 59 + 17 + 2 * d.val) % 59 = 17 + 2 * d.val := (by omega); omega
    | data _ _ _ => simp [TxTag.isMeta] at hm
    | fwd _ s d =>
      simp only [txInitStep59] at hmod
      rcases fin2_cases (localRankOf d) with h1 | h1 <;> rcases fin2_cases (nodeOf s) with h2 | h2 <;>
        simp [h1, h2] at hmod <;> omega
  constructor
  · unfold tagInit59; cases hm : tag.isMeta with
    | false => simp [hm, metaGhostNext]
    | true =>
      simp only [hm, ↓reduceIte, metaGhostNext]
      by_cases hrk : tag.rank = r
      · rw [decide_eq_decide]
        have hup : Function.update g.mEmit r (g.mEmit r + 1) tag.rank = g.mEmit r + 1 := by rw [hrk, Function.update_self]
        rw [hup, hrk]; have := hne hm hrk; omega
      · simp only [Function.update_of_ne hrk]
  · intro hti; unfold tagInitIdx59; cases hm : tag.isMeta with
    | false => simp [hm, metaGhostNext]
    | true =>
      simp only [hm, ↓reduceIte, metaGhostNext]
      by_cases hrk : tag.rank = r
      · simp only [tagInit59, hm, hrk, ↓reduceIte, decide_eq_true_eq] at hti
        rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
      · rw [Function.update_of_ne hrk]

private theorem meta_pend_same {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hni : ¬ (16 ≤ g.mEmit r % 59 ∧ g.mEmit r % 59 < 24) ∧
           g.mEmit r % 59 ≠ 34 ∧ g.mEmit r % 59 ≠ 35 ∧ g.mEmit r % 59 ≠ 38 ∧ g.mEmit r % 59 ≠ 39) :
    (∀ o ∈ s.pending, ∃ tag : TxTag, tag.launch < K ∧ (tagInit59 (metaGhostNext g r s.history.length)) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (tagInitIdx59 (metaGhostNext g r s.history.length)) tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → (tagInit59 (metaGhostNext g r s.history.length)) tag = true →
      g.deliv tag = false →
      ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (tagInitIdx59 (metaGhostNext g r s.history.length)) tag) := by
  have h := meta_tagInit_same g r s.history.length hni
  exact ⟨fun o ho => by
      obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
      exact ⟨tag, h1, by rw [(h tag).1]; exact h2, h3, h4, h5, by rw [(h tag).2 h2]; exact h6, h7⟩,
    fun tag h1 h2 h3 => by
      rw [(h tag).1] at h2
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 h2 h3
      exact ⟨o, ho, h4, h5, by rw [(h tag).2 h2]; exact h6⟩⟩

private theorem meta_pend_init {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    {tag0 : TxTag} (hK0 : tag0.launch < K) (hm0 : tag0.isMeta = true)
    (hr0 : tag0.rank = r) (hs0 : txInitStep59 tag0 = g.mEmit r) :
    let o0 : Outstanding := ⟨metaCta r, tag0.transfer p, s.history.length, none⟩
    (∀ o ∈ o0 :: s.pending, ∃ tag : TxTag, tag.launch < K ∧ (tagInit59 (metaGhostNext g r s.history.length)) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (tagInitIdx59 (metaGhostNext g r s.history.length)) tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → (tagInit59 (metaGhostNext g r s.history.length)) tag = true →
      g.deliv tag = false →
      ∃ o ∈ o0 :: s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (tagInitIdx59 (metaGhostNext g r s.history.length)) tag) ∧
    (∀ pre o mid o' post, o0 :: s.pending = pre ++ o :: mid ++ o' :: post → o.start ≠ o'.start) := by
  have hnotDel0 : g.deliv tag0 = false := by
    cases hd : g.deliv tag0 with
    | false => rfl
    | true =>
      have hi := (inv.delivAt tag0 hd).2.1
      simp only [tagInit59, hm0, hr0, hs0, ↓reduceIte, decide_eq_true_eq] at hi; omega
  have hti0 : (tagInit59 (metaGhostNext g r s.history.length)) tag0 = true := by
    simp only [tagInit59, metaGhostNext, hm0, hr0, hs0, Function.update_self, ↓reduceIte, decide_eq_true_eq]; omega
  have htii0 : (tagInitIdx59 (metaGhostNext g r s.history.length)) tag0 = s.history.length := by
    simp only [tagInitIdx59, metaGhostNext, hm0, hr0, hs0, Function.update_self, ↓reduceIte]
  have hown0 : tag0.owner = metaCta r := by simp [TxTag.owner, hm0, hr0]
  refine ⟨?_, ?_, ?_⟩
  · intro o ho; rcases List.mem_cons.mp ho with rfl | htl
    · exact ⟨tag0, hK0, hti0, hnotDel0, hown0.symm, rfl, htii0.symm, rfl⟩
    · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o htl
      have hti' : (tagInit59 (metaGhostNext g r s.history.length)) tag = true := by
        unfold tagInit59 at h2 ⊢; cases hm : tag.isMeta with
        | false => simpa [hm, metaGhostNext] using h2
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext, decide_eq_true_eq] at h2 ⊢
          by_cases hrk : tag.rank = r
          · rw [hrk, Function.update_self]; rw [hrk] at h2; omega
          · rw [Function.update_of_ne hrk]; exact h2
      have htii' : (tagInitIdx59 (metaGhostNext g r s.history.length)) tag = (tagInitIdx59 g) tag := by
        unfold tagInitIdx59; cases hm : tag.isMeta with
        | false => simp [hm, metaGhostNext]
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext]
          by_cases hrk : tag.rank = r
          · simp only [tagInit59, hm, hrk, ↓reduceIte, decide_eq_true_eq] at h2
            rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
          · rw [Function.update_of_ne hrk]
      exact ⟨tag, h1, hti', h3, h4, h5, by rw [htii']; exact h6, h7⟩
  · intro tag h1 h2 h3
    by_cases heq : tag = tag0
    · subst heq; exact ⟨_, List.mem_cons_self, hown0.symm, rfl, htii0.symm⟩
    · have hti0' : (tagInit59 g) tag = true := by
        unfold tagInit59 at h2 ⊢; cases hm : tag.isMeta with
        | false => simpa [hm, metaGhostNext] using h2
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext, decide_eq_true_eq] at h2 ⊢
          by_cases hrk : tag.rank = r
          · rw [hrk, Function.update_self] at h2
            have hneS : (txInitStep59 tag) ≠ g.mEmit r := fun hs =>
              heq (txTag_inj_of_owner_step59 (hm.trans hm0.symm) (hrk.trans hr0.symm) (hs.trans hs0.symm))
            rw [hrk]; omega
          · rwa [Function.update_of_ne hrk] at h2
      have htii' : (tagInitIdx59 (metaGhostNext g r s.history.length)) tag = (tagInitIdx59 g) tag := by
        unfold tagInitIdx59; cases hm : tag.isMeta with
        | false => simp [hm, metaGhostNext]
        | true =>
          simp only [hm, ↓reduceIte, metaGhostNext]
          by_cases hrk : tag.rank = r
          · simp only [tagInit59, hm, hrk, ↓reduceIte, decide_eq_true_eq] at hti0'
            rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
          · rw [Function.update_of_ne hrk]
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 hti0' h3
      exact ⟨o, List.mem_cons_of_mem _ ho, h4, h5, by rw [htii']; exact h6⟩
  · intro pre o mid o' post heq
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
      obtain ⟨rfl, htail⟩ := heq
      obtain ⟨tag, _, hti, _, _, _, hst, _⟩ := inv.pendingAll o' (by rw [htail]; simp)
      have hlt : o'.start < s.history.length := by
        rw [hst]; unfold tagInitIdx59
        cases hm : tag.isMeta with
        | false =>
          simp only [tagInit59, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
          exact (inv.pEmitAt tag.rank (txInitStep59 tag) hti).1
        | true =>
          simp only [tagInit59, hm, ↓reduceIte, decide_eq_true_eq] at hti
          exact (inv.mEmitAt tag.rank (txInitStep59 tag) hti).1
      dsimp only; omega
    | cons _ tl =>
      simp only [List.cons_append, List.cons.injEq] at heq
      exact inv.pendingNodup tl o mid o' post heq.2

private theorem meta_sigZero_same (g : Ghost) (r : Fin 4) (n : Nat) (h12 : 12 ≤ g.mEmit r % 59)
    (r' : Fin 4) (idx : Fin 12) :
    sigZeroCnt59 ((metaGhostNext g r n).mEmit r') idx = sigZeroCnt59 (g.mEmit r') idx := by
  by_cases hr' : r' = r
  · subst hr'; simp only [metaGhostNext, Function.update_self, sigZeroCnt_succ]
    have := idx.isLt; rw [if_neg (by omega), Nat.add_zero]
  · simp only [metaGhostNext, Function.update_of_ne hr']

private theorem meta_sigWrite_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hne : g.mEmit r % 59 ≠ 37 ∧ g.mEmit r % 59 ≠ 41) (r' : Fin 4) (idx : Fin 12) :
    sigWriteCnt59 (metaGhostNext g r n) r' idx = sigWriteCnt59 g r' idx := by
  unfold sigWriteCnt59
  by_cases c8 : idx.val < 8
  · rw [dif_pos c8, dif_pos c8]; rfl
  · rw [dif_neg c8, dif_neg c8]
    by_cases c10 : idx.val < 10
    · rw [dif_pos c10, dif_pos c10]; rfl
    · rw [dif_neg c10, dif_neg c10]
      by_cases hr' : rankOf (nodeOf r') ⟨idx.val - 10, by omega⟩ = r
      · simp only [metaGhostNext, hr', Function.update_self, fwdBumpCnt_succ]
        have : ¬ (g.mEmit r % 59 = (if localRankOf r' = 0 then 37 else 41)) := by
          rcases fin2_cases (localRankOf r') with h | h <;> simp [h] <;> omega
        rw [if_neg this, Nat.add_zero]
      · simp only [metaGhostNext, Function.update_of_ne hr']

private theorem meta_ord_noTrigger {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4) :
    let g' := metaGhostNext g r s.history.length
    (g.mEmit r % 59 ≠ 13 → ∀ l' r₁ r₂, l' * 59 + 13 < g'.mEmit r₁ →
      l' * 59 + 12 < g'.mEmit r₂ ∧ g'.mEmitIdx r₂ (l' * 59 + 12) < g'.mEmitIdx r₁ (l' * 59 + 13)) ∧
    (g.mEmit r % 59 ≠ 58 → ∀ l' r₁ r₂, l' * 59 + 58 < g'.mEmit r₁ →
      l' * 59 + 57 < g'.mEmit r₂ ∧ g'.mEmitIdx r₂ (l' * 59 + 57) < g'.mEmitIdx r₁ (l' * 59 + 58)) ∧
    (g.mEmit r % 59 ≠ 15 → ∀ l' r', l' * 59 + 15 < g'.mEmit r' →
      l' * 27 + 0 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 0) < g'.mEmitIdx r' (l' * 59 + 15)) ∧
    (g.mEmit r % 59 ≠ 43 → ∀ l' r', l' * 59 + 43 < g'.mEmit r' →
      l' * 27 + 12 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 12) < g'.mEmitIdx r' (l' * 59 + 43)) ∧
    (g.mEmit r % 59 ≠ 56 → ∀ l' r', l' * 59 + 56 < g'.mEmit r' →
      l' * 27 + 25 < g.pEmit r' ∧ g.pEmitIdx r' (l' * 27 + 25) < g'.mEmitIdx r' (l' * 59 + 56)) ∧
    ((g.mEmit r % 59 < 24 ∨ 32 ≤ g.mEmit r % 59) → ∀ l' (d s0 : Fin 4) (k' : Fin 2),
      l' * 59 + 24 + 2 * s0.val + k'.val < g'.mEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧ g.delivIdx (metaTag l' s0 d k') < g'.mEmitIdx d (l' * 59 + 24 + 2 * s0.val + k'.val)) ∧
    ((g.mEmit r % 59 ≠ 32 ∧ g.mEmit r % 59 ≠ 33) → ∀ l' (rl : Fin 4) (sn : Fin 2),
      l' * 59 + 32 + sn.val < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let st := l' * 27 + (if nodeOf rl = 0 then 6 else 11)
      st < g.pEmit s0 ∧ g.pEmitIdx s0 st < g'.mEmitIdx rl (l' * 59 + 32 + sn.val)) ∧
    (g.mEmit r % 59 ≠ 36 → ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 59 + 36 < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d0 := rankOf (nodeOf rl) 0
      g.deliv (.fwd l' s0 d0) = true ∧ g.delivIdx (.fwd l' s0 d0) < g'.mEmitIdx rl (l' * 59 + 36)) ∧
    (g.mEmit r % 59 ≠ 40 → ∀ l' (rl : Fin 4) (sn : Fin 2), l' * 59 + 40 < g'.mEmit rl →
      let s0 := rankOf sn (localRankOf rl); let d1 := rankOf (nodeOf rl) 1
      g.deliv (.fwd l' s0 d1) = true ∧ g.delivIdx (.fwd l' s0 d1) < g'.mEmitIdx rl (l' * 59 + 40)) ∧
    ((g.mEmit r % 59 ≠ 44 ∧ g.mEmit r % 59 ≠ 45) → ∀ l' (d : Fin 4) (srcLr : Fin 2),
      l' * 59 + 44 + srcLr.val < g'.mEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 59 + (if localRankOf d = 0 then 37 else 41)
      st < g'.mEmit rl ∧ g'.mEmitIdx rl st < g'.mEmitIdx d (l' * 59 + 44 + srcLr.val)) := by
  dsimp only
  have hm_mono : ∀ r' k', k' < g.mEmit r' → k' < (metaGhostNext g r s.history.length).mEmit r' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp only [metaGhostNext, Function.update_self]; omega
    · simp only [metaGhostNext, Function.update_of_ne h]; exact hk'
  have hm_idx : ∀ r' k', k' < g.mEmit r' → (metaGhostNext g r s.history.length).mEmitIdx r' k' = g.mEmitIdx r' k' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp [metaGhostNext, Function.update_of_ne (show k' ≠ g.mEmit r' by omega)]
    · simp [metaGhostNext, h]
  have hlt_prev : ∀ r' k', k' < (metaGhostNext g r s.history.length).mEmit r' →
      (r' = r → k' % 59 ≠ g.mEmit r % 59) → k' < g.mEmit r' := by
    intro r' k' hk' hne; by_cases h : r' = r
    · subst h; simp only [metaGhostNext, Function.update_self] at hk'
      have := hne rfl; omega
    · simpa [metaGhostNext, h] using hk'
  refine ⟨fun hne l' r₁ r₂ hlt => ?_, fun hne l' r₁ r₂ hlt => ?_,
    fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_,
    fun hne l' d s0 k' hlt => ?_, fun hne l' rl sn hlt => ?_,
    fun hne l' rl sn hlt => ?_, fun hne l' rl sn hlt => ?_, fun hne l' d lr hlt => ?_⟩
  · have h0 := hlt_prev r₁ _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPeOpen l' r₁ r₂ h0
    exact ⟨hm_mono r₂ _ h1, by rw [hm_idx r₂ _ h1, hm_idx r₁ _ h0]; exact h2⟩
  · have h0 := hlt_prev r₁ _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPeClose l' r₁ r₂ h0
    exact ⟨hm_mono r₂ _ h1, by rw [hm_idx r₂ _ h1, hm_idx r₁ _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' h0
    exact ⟨h1, by rw [hm_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by
      have hs0 := s0.isLt; have hk0 := k'.isLt
      have hmod : (l' * 59 + 24 + 2 * s0.val + k'.val) % 59 = 24 + 2 * s0.val + k'.val := by omega
      omega)
    obtain ⟨h1, h2⟩ := inv.ordMetaWait l' d s0 k' h0
    exact ⟨h1, by rw [hm_idx d _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by have := sn.isLt; omega)
    obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordFwdQuiet0 l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev rl _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordFwdQuiet1 l' rl sn h0
    exact ⟨h1, by rw [hm_idx rl _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by have := lr.isLt; omega)
    obtain ⟨h1, h2⟩ := inv.ordFwdWait l' d lr h0
    exact ⟨hm_mono _ _ h1, by rw [hm_idx _ _ h1, hm_idx d _ h0]; exact h2⟩

private theorem push_tagInit_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hni : g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8)
    (tag : TxTag) :
    (tagInit59 (pushGhostNext g r n)) tag = (tagInit59 g) tag ∧
    ((tagInit59 g) tag = true → (tagInitIdx59 (pushGhostNext g r n)) tag = (tagInitIdx59 g) tag) := by
  have hne : tag.isMeta = false → tag.rank = r → (txInitStep59 tag) ≠ g.pEmit r := by
    intro hm _ heq
    have hmod : (txInitStep59 tag) % 27 = g.pEmit r % 27 := congrArg (· % 27) heq
    cases tag with
    | split _ _ _ | offset _ _ _ | fwd _ _ _ => simp [TxTag.isMeta] at hm
    | data _ _ d =>
      simp only [txInitStep59] at hmod
      rcases fin2_cases (nodeOf d) with h1 | h1 <;> rcases fin2_cases (localRankOf d) with h2 | h2 <;>
        simp [h1, h2] at hmod <;> omega
  constructor
  · unfold tagInit59; cases hm : tag.isMeta with
    | true => simp [hm, pushGhostNext]
    | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
      by_cases hrk : tag.rank = r
      · rw [decide_eq_decide]
        have hup : Function.update g.pEmit r (g.pEmit r + 1) tag.rank = g.pEmit r + 1 := by rw [hrk, Function.update_self]
        rw [hup, hrk]; have := hne hm hrk; omega
      · simp only [Function.update_of_ne hrk]
  · intro hti; unfold tagInitIdx59; cases hm : tag.isMeta with
    | true => simp [hm, pushGhostNext]
    | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
      by_cases hrk : tag.rank = r
      · simp only [tagInit59, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
        rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
      · rw [Function.update_of_ne hrk]

private theorem push_pend_same {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hni : g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8) :
    (∀ o ∈ s.pending, ∃ tag : TxTag, tag.launch < K ∧ (tagInit59 (pushGhostNext g r s.history.length)) tag = true ∧
      g.deliv tag = false ∧ o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
      o.start = (tagInitIdx59 (pushGhostNext g r s.history.length)) tag ∧ o.values = none) ∧
    (∀ tag : TxTag, tag.launch < K → (tagInit59 (pushGhostNext g r s.history.length)) tag = true →
      g.deliv tag = false →
      ∃ o ∈ s.pending, o.owner = tag.owner ∧ o.transfer = tag.transfer p ∧
        o.start = (tagInitIdx59 (pushGhostNext g r s.history.length)) tag) := by
  have h := push_tagInit_same g r s.history.length hni
  exact ⟨fun o ho => by
      obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o ho
      exact ⟨tag, h1, by rw [(h tag).1]; exact h2, h3, h4, h5, by rw [(h tag).2 h2]; exact h6, h7⟩,
    fun tag h1 h2 h3 => by
      rw [(h tag).1] at h2
      obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 h2 h3
      exact ⟨o, ho, h4, h5, by rw [(h tag).2 h2]; exact h6⟩⟩

private theorem push_sigWrite_same (g : Ghost) (r : Fin 4) (n : Nat)
    (hne : g.pEmit r % 27 ≠ 6 ∧ g.pEmit r % 27 ≠ 11) (r' : Fin 4) (idx : Fin 12) :
    sigWriteCnt59 (pushGhostNext g r n) r' idx = sigWriteCnt59 g r' idx := by
  unfold sigWriteCnt59
  by_cases c8 : idx.val < 8
  · rw [dif_pos c8, dif_pos c8]; rfl
  · rw [dif_neg c8, dif_neg c8]
    by_cases c10 : idx.val < 10
    · rw [dif_pos c10, dif_pos c10]
      by_cases hr' : rankOf ⟨idx.val - 8, by omega⟩ (localRankOf r') = r
      · simp only [pushGhostNext, hr', Function.update_self, relayBumpCnt_succ]
        have : ¬ (g.pEmit r % 27 = (if nodeOf r' = 0 then 6 else 11)) := by
          rcases fin2_cases (nodeOf r') with h | h <;> simp [h] <;> omega
        rw [if_neg this, Nat.add_zero]
      · simp only [pushGhostNext, Function.update_of_ne hr']
    · rw [dif_neg c10, dif_neg c10]; rfl

private theorem push_ord_noTrigger {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4) :
    let g' := pushGhostNext g r s.history.length
    (g.pEmit r % 27 ≠ 1 → ∀ l' r', l' * 27 + 1 < g'.pEmit r' →
      l' * 59 + 14 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 59 + 14) < g'.pEmitIdx r' (l' * 27 + 1)) ∧
    (g.pEmit r % 27 ≠ 13 → ∀ l' r', l' * 27 + 13 < g'.pEmit r' →
      l' * 59 + 42 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 59 + 42) < g'.pEmitIdx r' (l' * 27 + 13)) ∧
    (g.pEmit r % 27 ≠ 26 → ∀ l' r', l' * 27 + 26 < g'.pEmit r' →
      l' * 59 + 55 < g.mEmit r' ∧ g.mEmitIdx r' (l' * 59 + 55) < g'.pEmitIdx r' (l' * 27 + 26)) ∧
    (g.pEmit r % 27 ≠ 5 → ∀ l' (s0 d : Fin 4), nodeOf d = 0 → l' * 27 + 5 < g'.pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < g'.pEmitIdx s0 (l' * 27 + 5)) ∧
    (g.pEmit r % 27 ≠ 10 → ∀ l' (s0 d : Fin 4), nodeOf d = 1 → l' * 27 + 10 < g'.pEmit s0 →
      g.deliv (.data l' s0 d) = true ∧ g.delivIdx (.data l' s0 d) < g'.pEmitIdx s0 (l' * 27 + 10)) ∧
    ((g.pEmit r % 27 ≠ 14 ∧ g.pEmit r % 27 ≠ 15) → ∀ l' (d : Fin 4) (srcLr : Fin 2),
      l' * 27 + 14 + srcLr.val < g'.pEmit d →
      let rl := rankOf (nodeOf d) srcLr; let st := l' * 59 + (if localRankOf d = 0 then 37 else 41)
      st < g.mEmit rl ∧ g.mEmitIdx rl st < g'.pEmitIdx d (l' * 27 + 14 + srcLr.val)) ∧
    ((g.pEmit r % 27 < 16 ∨ 24 ≤ g.pEmit r % 27) → ∀ l' (d s0 : Fin 4) (k' : Fin 2),
      l' * 27 + 16 + 2 * s0.val + k'.val < g'.pEmit d →
      g.deliv (metaTag l' s0 d k') = true ∧
      g.delivIdx (metaTag l' s0 d k') < g'.pEmitIdx d (l' * 27 + 16 + 2 * s0.val + k'.val)) := by
  dsimp only
  have hp_idx : ∀ r' k', k' < g.pEmit r' → (pushGhostNext g r s.history.length).pEmitIdx r' k' = g.pEmitIdx r' k' := fun r' k' hk' => by
    by_cases h : r' = r
    · subst h; simp [pushGhostNext, Function.update_of_ne (show k' ≠ g.pEmit r' by omega)]
    · simp [pushGhostNext, h]
  have hlt_prev : ∀ r' k', k' < (pushGhostNext g r s.history.length).pEmit r' →
      (r' = r → k' % 27 ≠ g.pEmit r % 27) → k' < g.pEmit r' := by
    intro r' k' hk' hne; by_cases h : r' = r
    · subst h; simp only [pushGhostNext, Function.update_self] at hk'
      have := hne rfl; omega
    · simpa [pushGhostNext, h] using hk'
  refine ⟨fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_, fun hne l' r' hlt => ?_,
    fun hne l' s0 d hnd hlt => ?_, fun hne l' s0 d hnd hlt => ?_, fun hne l' d lr hlt => ?_,
    fun hne l' d s0 k' hlt => ?_⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev r' _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' h0; exact ⟨h1, by rw [hp_idx r' _ h0]; exact h2⟩
  · have h0 := hlt_prev s0 _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPushQuiet0 l' s0 d hnd h0; exact ⟨h1, by rw [hp_idx s0 _ h0]; exact h2⟩
  · have h0 := hlt_prev s0 _ hlt (fun _ => by omega)
    obtain ⟨h1, h2⟩ := inv.ordPushQuiet1 l' s0 d hnd h0; exact ⟨h1, by rw [hp_idx s0 _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by have := lr.isLt; omega)
    obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr h0; exact ⟨h1, by rw [hp_idx d _ h0]; exact h2⟩
  · have h0 := hlt_prev d _ hlt (fun _ => by
      have hs0 := s0.isLt; have hk0 := k'.isLt
      have hmd : (l' * 27 + 16 + 2 * s0.val + k'.val) % 27 = 16 + 2 * s0.val + k'.val := by omega
      omega)
    obtain ⟨h1, h2⟩ := inv.ordPushMetaWait l' d s0 k' h0; exact ⟨h1, by rw [hp_idx d _ h0]; exact h2⟩

/-! ### Phase-split `metaCta` and `pushCta` fire step preservation -/

private theorem meta_fire_p0 {K reach p w init g s mem pending v}
    (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 59) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : g.mEmit r % 59 < 16)
    (fire_ : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine
      (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdNoIntraInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hpnd := meta_pend_same inv r (by omega)
  have hval := metaNoIntraStepKind_stepValNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hfire
  cases hk : metaStepKind (embedNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValNoIntra] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case c8Zero idx =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire
    have hzeroUpd : ∀ r' idx', sigZeroCnt59 ((metaGhostNext g r s.history.length).mEmit r') idx' =
        sigZeroCnt59 (g.mEmit r') idx' + (if r' = r ∧ idx' = idx then 1 else 0) := by
      intro r' idx'; by_cases hr' : r' = r
      · subst hr'; simp only [metaGhostNext, Function.update_self, sigZeroCnt_succ, true_and]
        by_cases hi : idx' = idx
        · subst hi; rw [if_pos rfl, if_pos (by omega)]
        · rw [if_neg hi, if_neg (fun heq => hi (Fin.ext (by omega)))]
      · simp only [metaGhostNext, Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
    have hwrSame := meta_sigWrite_same g r s.history.length (by have := idx.isLt; omega)
    have hwrGe : g.mEmit r / 59 ≤ sigWriteCnt59 g r idx := by
      cases hl0 : g.mEmit r / 59 with
      | zero => exact Nat.zero_le _
      | succ l0 =>
        have hltK' : l0 < K := by omega
        unfold sigWriteCnt59
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8]
          have hd := (inv.ordMetaWait l0 r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩ (by omega)).1
          have hlt0 := ((inv.metaDelivEq r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩).2 l0 hltK').mp hd
          omega
        · rw [dif_neg c8]
          by_cases c10 : idx.val < 10
          · rw [dif_pos c10]
            have hrw := (inv.ordRelayWait l0 r ⟨idx.val - 8, by omega⟩ (by omega)).1
            unfold relayBumpCnt
            rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hrw ⊢ <;> split_ifs <;> omega
          · rw [dif_neg c10]
            have hfw := (inv.ordFwdWait l0 r ⟨idx.val - 10, by omega⟩ (by omega)).1
            unfold fwdBumpCnt59
            rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hfw ⊢ <;> split_ifs <;> omega
    have hz0 : sigZeroCnt59 (g.mEmit r) idx = g.mEmit r / 59 := by
      unfold sigZeroCnt59; rw [if_neg (by omega), Nat.add_zero]
    have hwrEq : sigWriteCnt59 g r idx = g.mEmit r / 59 := by have := inv.sigLockstep r idx; omega
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by have := idx.isLt; omega)) (hord.2.1 (by have := idx.isLt; omega))
      (hord.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.1 (by have := idx.isLt; omega))
      (hord.2.2.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.2.2.1 (by have := idx.isLt; omega))
      (hord.2.2.2.2.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.2.2.2.2.1 (by have := idx.isLt; omega))
      (hord.2.2.2.2.2.2.2.2.1 (by have := idx.isLt; omega)) (hord.2.2.2.2.2.2.2.2.2 (by have := idx.isLt; omega))
      (fun r' idx' => by
        rw [hwrSame, hzeroUpd]; by_cases heq : r' = r ∧ idx' = idx
        · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; omega
        · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
      (fun r' idx' => by
        rw [hwrSame, hzeroUpd]; dsimp only [multiForwardingNoIntraBarLaunch, fwdNoIntraBarLaunch]
        by_cases heq : r' = r ∧ idx' = idx
        · rcases heq with ⟨rfl, rfl⟩
          simp only [bumpMem, SignalOp.apply, w.read_same, and_self, ↓reduceIte, hz0, hwrEq]
          rw [if_neg (by omega), if_neg (by omega)]
        · have hne : sigCellOf r' idx' ≠ sigCellOf r idx := fun h => heq (sigCellOf_inj h)
          simp only [bumpMem, SignalOp.apply, w.read_other _ _ _ _ hne, if_neg heq, Nat.add_zero]
          exact inv.memSig r' idx')
      (fun q hq => by dsimp only [multiForwardingNoIntraBarLaunch, fwdNoIntraBarLaunch]; simp only [bumpMem, SignalOp.apply, w.read_other _ _ _ _ (hq r idx)])
  case peOpenBump | buildMetaGr1Bump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case peOpenWait =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (2 * (g.mEmit r / 59) + 1) * 4 ≤ (peBarCount59 g) := by
        simp only [Machine.count?, peBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace peBar = _ at hcnt'
        rw [inv.cntPeBar] at hcnt'; subst hcnt'; exact hsat
      have hall12 : ∀ r₂ : Fin 4, (g.mEmit r / 59) * 59 + 12 < g.mEmit r₂ := by
        intro r₂; by_contra hle
        have hboundAll : ∀ r' : Fin 4, metaPeArr59 true (g.mEmit r') ≤ 2 * (g.mEmit r / 59) + 1 := by
          intro r'
          have hle13 : g.mEmit r' ≤ (g.mEmit r / 59) * 59 + 13 := by
            by_contra hgt; exact hle (inv.ordPeOpen (g.mEmit r / 59) r' r₂ (by omega)).1
          unfold metaPeArr59; split_ifs <;> omega
        have hboundR2 : metaPeArr59 true (g.mEmit r₂) ≤ 2 * (g.mEmit r / 59) := by
          unfold metaPeArr59; split_ifs <;> omega
        have h0 := hboundAll 0; have h1 := hboundAll 1; have h2 := hboundAll 2; have h3 := hboundAll 3
        unfold peBarCount59 at hge
        fin_cases r₂ <;> (try change metaPeArr59 true (g.mEmit 0) ≤ _ at hboundR2) <;>
          (try change metaPeArr59 true (g.mEmit 1) ≤ _ at hboundR2) <;>
          (try change metaPeArr59 true (g.mEmit 2) ≤ _ at hboundR2) <;>
          (try change metaPeArr59 true (g.mEmit 3) ≤ _ at hboundR2) <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (fun l' r₁ r₂ hlt => by
          by_cases hnew : r₁ = r ∧ l' = g.mEmit r / 59
          · rcases hnew with ⟨rfl, rfl⟩
            have h12 := hall12 r₂
            refine ⟨mEmit_lt_metaGhostNext h12, ?_⟩
            have hidx2 : (metaGhostNext g r₁ s.history.length).mEmitIdx r₂ ((g.mEmit r₁ / 59) * 59 + 12) =
                g.mEmitIdx r₂ ((g.mEmit r₁ / 59) * 59 + 12) := by
              by_cases h : r₂ = r₁
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hidx2, show (g.mEmit r₁ / 59) * 59 + 13 = g.mEmit r₁ by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt r₂ _ h12).1
          · have hlt0 : l' * 59 + 13 < g.mEmit r₁ := by
              by_cases hr1 : r₁ = r
              · subst hr1; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r₁ / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr1] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPeOpen l' r₁ r₂ hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 59 + 13) = g.mEmitIdx r₁ (l' * 59 + 13) := by
              by_cases h : r₁ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 59 + 12) = g.mEmitIdx r₂ (l' * 59 + 12) := by
              by_cases h : r₂ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr1Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / 59) + 1) * 2 ≤ (gridBarCount59 g) r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp0 : (g.mEmit r / 59) * 27 + 0 < g.pEmit r := by
        unfold gridBarCount59 metaGridArr59 pushGridArr at hge
        rw [show g.mEmit r % 59 = 15 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / 59
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp0, ?_⟩
            rw [show (g.mEmit r' / 59) * 59 + 15 = g.mEmit r' by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp0).1
          · have hlt0 : l' * 59 + 15 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr1M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem meta_fire_p12 {K reach p w init g s mem pending v}
    (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 59) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 16 ≤ g.mEmit r % 59 ∧ g.mEmit r % 59 < 34)
    (fire_ : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine
      (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdNoIntraInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hlLt : g.mEmit r / 59 < K := by omega
  have hval := metaNoIntraStepKind_stepValNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hfire
  cases hk : metaStepKind (embedNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValNoIntra] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case metaPut d k' =>
    rcases fin2_cases k' with rfl | rfl
    · simp only [↓reduceIte, mkStep] at hfire; cases hfire
      have hp := meta_pend_init inv r (tag0 := .split (g.mEmit r / 59) r d) hlLt rfl rfl (by simp only [txInitStep59]; omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by have := d.isLt; omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
    · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, mkStep] at hfire; cases hfire
      have hp := meta_pend_init inv r (tag0 := .offset (g.mEmit r / 59) r d) hlLt rfl rfl (by simp only [txInitStep59]; omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by have := d.isLt; omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case metaWait src k' =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨src.val * 2 + k'.val, by omega⟩
      have hsc : sigCellOf r idx12 = metaSigCell r src k' := sigCellOf_meta r src k'
      have hzEq : sigZeroCnt59 (g.mEmit r) idx12 = g.mEmit r / 59 + 1 := by
        unfold sigZeroCnt59; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt59 g r idx12 = g.mEmit r / 59 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 59 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (metaSigCell r src k')).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hcntEq : g.metaDelivCnt r src k' = g.mEmit r / 59 + 1 := by
        unfold sigWriteCnt59 at hwr; dsimp only [idx12] at hwr; rw [dif_pos (by omega)] at hwr
        have h1 : (src.val * 2 + k'.val) / 2 = src.val := by omega
        have h2 : (src.val * 2 + k'.val) % 2 = k'.val := by omega
        simpa [h1, h2] using hwr
      have hdel : g.deliv (metaTag (g.mEmit r / 59) src r k') = true :=
        ((inv.metaDelivEq r src k').2 (g.mEmit r / 59) hlLt).mpr (by omega)
      have hpnd := meta_pend_same inv r (by have := src.isLt; have := k'.isLt; omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega))
        (fun l' d s0 k0 hlt => by
          by_cases hnew : d = r ∧ l' = g.mEmit r / 59 ∧ s0 = src ∧ k0 = k'
          · rcases hnew with ⟨rfl, rfl, rfl, rfl⟩
            refine ⟨hdel, ?_⟩
            rw [show (g.mEmit d / 59) * 59 + 24 + 2 * s0.val + k0.val = g.mEmit d by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ hdel).2.2.1
          · have hlt0 : l' * 59 + 24 + 2 * s0.val + k0.val < g.mEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 59 + 24 + 2 * s0.val + k0.val ≠ g.mEmit d := by
                  intro heq; apply hnew
                  have := s0.isLt; have := k0.isLt; have := src.isLt; have := k'.isLt
                  have hm1 : (l' * 59 + 24 + 2 * s0.val + k0.val) % 59 = 24 + 2 * s0.val + k0.val := by omega
                  exact ⟨rfl, by omega, Fin.ext (by omega), Fin.ext (by omega)⟩
                omega
              · simpa [metaGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordMetaWait l' d s0 k0 hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hd]; exact h2)
        (hord.2.2.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case computeOutRelayWait0 =>
    simp only [waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨8, by decide⟩
      have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
      have hzEq : sigZeroCnt59 (g.mEmit r) idx12 = g.mEmit r / 59 + 1 := by
        unfold sigZeroCnt59; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt59 g r idx12 = g.mEmit r / 59 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 59 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (relaySigCell r 0)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hpLt : (g.mEmit r / 59) * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit (rankOf 0 (localRankOf r)) := by
        unfold sigWriteCnt59 relayBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_pos (by omega)] at hwr
        rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hwr ⊢ <;> split_ifs at hwr <;> omega
      have hpnd := meta_pend_same inv r (by omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (fun l' rl sn hlt => by
          by_cases hnew : rl = r ∧ l' = g.mEmit r / 59 ∧ sn = 0
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hpLt, ?_⟩
            rw [show (g.mEmit rl / 59) * 59 + 32 + (0 : Fin 2).val = g.mEmit rl by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt _ _ hpLt).1
          · have hlt0 : l' * 59 + 32 + sn.val < g.mEmit rl := by
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 59 + 32 + sn.val ≠ g.mEmit rl := by
                  intro heq; apply hnew; exact ⟨rfl, by omega, Fin.ext (by have := sn.isLt; omega)⟩
                omega
              · simpa [metaGhostNext, hrl] using hlt
            obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt0
            refine ⟨h1, ?_⟩
            by_cases hrl : rl = r
            · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hrl]; exact h2)
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case relayWait1 =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨9, by decide⟩
      have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
      have hzEq : sigZeroCnt59 (g.mEmit r) idx12 = g.mEmit r / 59 + 1 := by
        unfold sigZeroCnt59; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt59 g r idx12 = g.mEmit r / 59 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 59 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (relaySigCell r 1)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hpLt : (g.mEmit r / 59) * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit (rankOf 1 (localRankOf r)) := by
        unfold sigWriteCnt59 relayBumpCnt at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_pos (by omega)] at hwr
        rcases fin2_cases (nodeOf r) with hnd | hnd <;> simp [hnd] at hwr ⊢ <;> split_ifs at hwr <;> omega
      have hpnd := meta_pend_same inv r (by omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (fun l' rl sn hlt => by
          by_cases hnew : rl = r ∧ l' = g.mEmit r / 59 ∧ sn = 1
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hpLt, ?_⟩
            rw [show (g.mEmit rl / 59) * 59 + 32 + (1 : Fin 2).val = g.mEmit rl by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt _ _ hpLt).1
          · have hlt0 : l' * 59 + 32 + sn.val < g.mEmit rl := by
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 59 + 32 + sn.val ≠ g.mEmit rl := by
                  intro heq; apply hnew; exact ⟨rfl, by omega, Fin.ext (by have := sn.isLt; omega)⟩
                omega
              · simpa [metaGhostNext, hrl] using hlt
            obtain ⟨h1, h2⟩ := inv.ordRelayWait l' rl sn hlt0
            refine ⟨h1, ?_⟩
            by_cases hrl : rl = r
            · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hrl]; exact h2)
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem meta_fire_p3 {K reach p w init g s mem pending v}
    (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 59) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 34 ≤ g.mEmit r % 59 ∧ g.mEmit r % 59 < 42)
    (fire_ : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine
      (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdNoIntraInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hlLt : g.mEmit r / 59 < K := by omega
  have hval := metaNoIntraStepKind_stepValNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hfire
  cases hk : metaStepKind (embedNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValNoIntra] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case fwdPut sn dLr =>
    simp only [mkStep] at hfire; cases hfire
    have hmodNe : g.mEmit r % 59 ≠ 36 ∧ g.mEmit r % 59 ≠ 37 ∧ g.mEmit r % 59 ≠ 40 ∧ g.mEmit r % 59 ≠ 41 := by
      rcases fin2_cases dLr with rfl | rfl <;> rcases fin2_cases sn with rfl | rfl <;> simp at hval <;> omega
    have htagRank : (TxTag.fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)).rank = r := by
      simp [TxTag.rank, relayOf]
    have htagStep : txInitStep59 (TxTag.fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) = g.mEmit r := by
      simp only [txInitStep59, localRankOf_rankOf, nodeOf_rankOf]
      rcases fin2_cases dLr with rfl | rfl <;> simp at hval ⊢ <;> omega
    have hp := meta_pend_init inv r (tag0 := .fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)) hlLt rfl htagRank htagStep
    exact fwdInv_meta_step_lift inv hltK hsegEq hp.1 hp.2.1 hp.2.2
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 hmodNe.1) (hord.2.2.2.2.2.2.2.2.1 hmodNe.2.2.1) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same g r _ ⟨hmodNe.2.1, hmodNe.2.2.2⟩, meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same g r _ ⟨hmodNe.2.1, hmodNe.2.2.2⟩, meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case fwdQuiet dLr =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : 4 * (g.mEmit r / 59) + (if dLr = 0 then 2 else 4) ≤ g.fwdDelivCnt r := by
        simp only [Machine.count?, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (.delivered (metaCta r)) = _ at hcnt'
        rw [inv.cntFwdDeliv r] at hcnt'; subst hcnt'; exact hsat
      rcases fin2_cases dLr with rfl | rfl
      · simp only [↓reduceIte] at hval hge
        have hle := fwdDelivSum_le_at inv (rl := r) hlLt (by omega)
        dsimp only at hle
        have hnotD1 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) = false := by
          intro sn; cases hd : g.deliv (.fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, relayOf,
              nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local, show (1 : Fin 2) ≠ 0 by decide,
              ↓reduceIte, decide_eq_true_eq] at hi; omega
        rw [hnotD1 0, hnotD1 1] at hle
        have hdel0 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 0)) = true := by
          intro sn; rcases fin2_cases sn with rfl | rfl <;>
            (cases h0 : g.deliv (.fwd (g.mEmit r / 59) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h1 : g.deliv (.fwd (g.mEmit r / 59) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             simp [h0, h1, b2n] at hle ⊢ <;> omega)
        have hpnd := meta_pend_same inv r (by omega)
        exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
          (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
          (fun l' rl sn hlt => by
            by_cases hnew : rl = r ∧ l' = g.mEmit r / 59
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel0 sn, ?_⟩
              rw [show (g.mEmit rl / 59) * 59 + 36 = g.mEmit rl by omega]
              simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel0 sn)).2.2.1
            · have hlt0 : l' * 59 + 36 < g.mEmit rl := by
                by_cases hrl : rl = r
                · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.mEmit rl / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [metaGhostNext, hrl] using hlt
              obtain ⟨h1, h2⟩ := inv.ordFwdQuiet0 l' rl sn hlt0
              refine ⟨h1, ?_⟩
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [metaGhostNext, hrl]; exact h2)
          (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
      · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hval hge
        have hle := fwdDelivSum_le_at inv (rl := r) hlLt (by omega)
        dsimp only at hle
        have hdel1 : ∀ sn : Fin 2, g.deliv (.fwd (g.mEmit r / 59) (rankOf sn (localRankOf r)) (rankOf (nodeOf r) 1)) = true := by
          intro sn; rcases fin2_cases sn with rfl | rfl <;>
            (cases h0 : g.deliv (.fwd (g.mEmit r / 59) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h1 : g.deliv (.fwd (g.mEmit r / 59) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 0)) <;>
             cases h2 : g.deliv (.fwd (g.mEmit r / 59) (rankOf 0 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
             cases h3 : g.deliv (.fwd (g.mEmit r / 59) (rankOf 1 (localRankOf r)) (rankOf (nodeOf r) 1)) <;>
             simp [h0, h1, h2, h3, b2n] at hle ⊢ <;> omega)
        have hpnd := meta_pend_same inv r (by omega)
        exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
          (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
          (hord.2.2.2.2.2.2.2.1 (by omega))
          (fun l' rl sn hlt => by
            by_cases hnew : rl = r ∧ l' = g.mEmit r / 59
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel1 sn, ?_⟩
              rw [show (g.mEmit rl / 59) * 59 + 40 = g.mEmit rl by omega]
              simp only [metaGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel1 sn)).2.2.1
            · have hlt0 : l' * 59 + 40 < g.mEmit rl := by
                by_cases hrl : rl = r
                · subst hrl; simp only [metaGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.mEmit rl / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [metaGhostNext, hrl] using hlt
              obtain ⟨h1, h2⟩ := inv.ordFwdQuiet1 l' rl sn hlt0
              refine ⟨h1, ?_⟩
              by_cases hrl : rl = r
              · subst hrl; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [metaGhostNext, hrl]; exact h2)
          (hord.2.2.2.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
  case fwdSig dLr =>
    simp only [mkStep] at hfire
    cases hfire with
    | bump _ _ old hcnt' =>
      let d := rankOf (nodeOf r) dLr
      let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by omega⟩
      have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
      have hmodVal : g.mEmit r % 59 = if dLr = 0 then 37 else 41 := hval.symm
      have hmodNe : g.mEmit r % 59 ≠ 34 ∧ g.mEmit r % 59 ≠ 35 ∧ g.mEmit r % 59 ≠ 36 ∧
          g.mEmit r % 59 ≠ 38 ∧ g.mEmit r % 59 ≠ 39 ∧ g.mEmit r % 59 ≠ 40 := by
        rcases fin2_cases dLr with rfl | rfl <;> simp at hmodVal <;> omega
      have hpe : (g.mEmit r / 59) * 59 + 12 < g.mEmit d := (inv.ordPeOpen (g.mEmit r / 59) r d (by omega)).1
      have hwr0 : sigWriteCnt59 g d idx12 = g.mEmit r / 59 := by
        unfold sigWriteCnt59 fwdBumpCnt59; dsimp only [idx12]
        rw [dif_neg (by omega), dif_neg (by omega)]
        have h1 : (⟨10 + (localRankOf r).val - 10, by omega⟩ : Fin 2) = localRankOf r := Fin.ext (by dsimp only; omega)
        have h2 : rankOf (nodeOf d) ⟨10 + (localRankOf r).val - 10, by omega⟩ = r := by rw [h1]; simp [d]
        have h3 : localRankOf d = dLr := by simp [d]
        rw [h2, h3]; rcases fin2_cases dLr with rfl | rfl <;> simp at hmodVal ⊢ <;> omega
      have hzGe : g.mEmit r / 59 + 1 ≤ sigZeroCnt59 (g.mEmit d) idx12 := by
        unfold sigZeroCnt59; dsimp only [idx12]; split_ifs <;> omega
      have hzEq : sigZeroCnt59 (g.mEmit d) idx12 = g.mEmit r / 59 + 1 := by
        have := inv.sigLockstep d idx12; omega
      have hcell := inv.memSig d idx12; rw [hsc, hzEq, hwr0] at hcell
      simp only [show g.mEmit r / 59 + 1 ≠ 0 by omega, show g.mEmit r / 59 ≠ g.mEmit r / 59 + 1 by omega, ↓reduceIte] at hcell
      have hold0 : old = 0 := by
        have hr0 := hcnt' rfl
        change (s.mem.cell (fwdSigCell d (localRankOf r))).readAs .nat = some _ at hr0
        rw [hcell] at hr0; cases hr0; rfl
      have hzeroSame := meta_sigZero_same g r s.history.length (by omega)
      have hwrUpd : ∀ r' idx', sigWriteCnt59 (metaGhostNext g r s.history.length) r' idx' =
          sigWriteCnt59 g r' idx' + (if r' = d ∧ idx' = idx12 then 1 else 0) := by
        intro r' idx'; unfold sigWriteCnt59
        by_cases c8 : idx'.val < 8
        · rw [dif_pos c8, dif_pos c8]
          have hne : ¬ (r' = d ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]; rfl
        · rw [dif_neg c8, dif_neg c8]
          by_cases c10 : idx'.val < 10
          · rw [dif_pos c10, dif_pos c10]
            have hne : ¬ (r' = d ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c10; omega
            rw [if_neg hne, Nat.add_zero]; rfl
          · rw [dif_neg c10, dif_neg c10]
            by_cases hr' : rankOf (nodeOf r') ⟨idx'.val - 10, by omega⟩ = r
            · simp only [metaGhostNext, hr', Function.update_self, fwdBumpCnt_succ]
              by_cases heq : r' = d ∧ idx' = idx12
              · rcases heq with ⟨rfl, rfl⟩
                have h3 : localRankOf d = dLr := by simp [d]
                rw [h3, if_pos hmodVal, if_pos ⟨rfl, rfl⟩]
              · rw [if_neg heq, Nat.add_zero, if_neg (by
                  intro hmatch; apply heq
                  have hnr : nodeOf r' = nodeOf r := by have := congrArg nodeOf hr'; simpa using this
                  have hlr : (⟨idx'.val - 10, by omega⟩ : Fin 2) = localRankOf r := by have := congrArg localRankOf hr'; simpa using this
                  have hdlr : localRankOf r' = dLr := by
                    rcases fin2_cases dLr with rfl | rfl <;> rcases fin2_cases (localRankOf r') with hlr' | hlr' <;>
                      simp [hlr'] at hmodVal hmatch ⊢ <;> omega
                  exact ⟨by rw [← rankOf_node_local r', hnr, hdlr], Fin.ext (by have := congrArg Fin.val hlr; simp [idx12] at this ⊢; omega)⟩), Nat.add_zero]
            · simp only [metaGhostNext, Function.update_of_ne hr']
              rw [if_neg (by
                rintro ⟨rfl, rfl⟩; apply hr'
                have h1 : (⟨idx12.val - 10, by omega⟩ : Fin 2) = localRankOf r := Fin.ext (by simp [idx12])
                rw [h1]; simp [d]), Nat.add_zero]
      have hpnd := meta_pend_same inv r (by omega)
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 hmodNe.2.2.1) (hord.2.2.2.2.2.2.2.2.1 hmodNe.2.2.2.2.2) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx' => by
          rw [hzeroSame, hwrUpd]; by_cases heq : r' = d ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
          · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
        (fun r' idx' => by
          rw [hzeroSame, hwrUpd]; dsimp only [multiForwardingNoIntraBarLaunch, fwdNoIntraBarLaunch]
          by_cases heq : r' = d ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩
            rw [hsc]; simp [bumpMem, hold0, SignalOp.apply, w.read_same, hzEq, hwr0, d]
          · have hne : sigCellOf r' idx' ≠ fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r) := by
              change sigCellOf r' idx' ≠ fwdSigCell d (localRankOf r)
              rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
            simp only [bumpMem, SignalOp.apply, if_neg heq, Nat.add_zero]
            rw [w.read_other _ _ _ _ hne]
            exact inv.memSig r' idx')
        (fun q hq => by
          dsimp only [multiForwardingNoIntraBarLaunch, fwdNoIntraBarLaunch]; simp only [bumpMem, SignalOp.apply]
          have hne : q ≠ fwdSigCell (rankOf (nodeOf r) dLr) (localRankOf r) := by
            change q ≠ fwdSigCell d (localRankOf r); rw [← hsc]; exact hq d idx12
          rw [w.read_other _ _ _ _ hne])
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem meta_fire_p4 {K reach p w init g s mem pending v}
    (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hltK : g.mEmit r < K * 59) (hsegEq : g.mSeg r = g.mEmit r + 1)
    (hstep : 42 ≤ g.mEmit r % 59)
    (fire_ : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine
      (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdNoIntraInv K reach p w init (metaGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (metaCta r)
          (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) } := by
  have hord := meta_ord_noTrigger inv r
  have hpnd := meta_pend_same inv r (by omega)
  have hval := metaNoIntraStepKind_stepValNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hfire
  cases hk : metaStepKind (embedNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) <;>
    rw [hk] at hval hfire <;> simp only [stepValNoIntra] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case intraBarBump => exact absurd hk (metaNoIntraStepKind_ne_intraBar _).1
  case intraBarWait => exact absurd hk (metaNoIntraStepKind_ne_intraBar _).2
  case c14MetaWait | gr2Bump | localCopy0C7Quiet | gr3Bump | peCloseBump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
      (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
      (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr2Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / 59) + 2) * 2 ≤ (gridBarCount59 g) r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp12 : (g.mEmit r / 59) * 27 + 12 < g.pEmit r := by
        unfold gridBarCount59 metaGridArr59 pushGridArr at hge
        rw [show g.mEmit r % 59 = 43 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / 59
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp12, ?_⟩
            rw [show (g.mEmit r' / 59) * 59 + 43 = g.mEmit r' by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp12).1
          · have hlt0 : l' * 59 + 43 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr2M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case fwdWait srcLr =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨10 + srcLr.val, by omega⟩
      have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
      have hzEq : sigZeroCnt59 (g.mEmit r) idx12 = g.mEmit r / 59 + 1 := by
        unfold sigZeroCnt59; dsimp only [idx12]; rw [if_pos (by omega)]
      have hwr : sigWriteCnt59 g r idx12 = g.mEmit r / 59 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.mEmit r / 59 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (fwdSigCell r srcLr)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hmLt : (g.mEmit r / 59) * 59 + (if localRankOf r = 0 then 37 else 41) < g.mEmit (rankOf (nodeOf r) srcLr) := by
        unfold sigWriteCnt59 fwdBumpCnt59 at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_neg (by omega)] at hwr
        have h1 : (⟨10 + srcLr.val - 10, by omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only; omega)
        rw [h1] at hwr
        rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hwr ⊢ <;> split_ifs at hwr <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega))
        (fun l' d lr hlt => by
          by_cases hnew : d = r ∧ l' = g.mEmit r / 59 ∧ lr = srcLr
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨mEmit_lt_metaGhostNext hmLt, ?_⟩
            have hi : (metaGhostNext g d s.history.length).mEmitIdx (rankOf (nodeOf d) lr)
                ((g.mEmit d / 59) * 59 + (if localRankOf d = 0 then 37 else 41)) =
                g.mEmitIdx (rankOf (nodeOf d) lr) ((g.mEmit d / 59) * 59 + (if localRankOf d = 0 then 37 else 41)) := by
              by_cases h : rankOf (nodeOf d) lr = d
              · rw [h]; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by rcases fin2_cases (localRankOf d) with hlr | hlr <;> simp [hlr] <;> omega)]
              · simp [metaGhostNext, h]
            rw [hi, show (g.mEmit d / 59) * 59 + 44 + lr.val = g.mEmit d by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt _ _ hmLt).1
          · have hlt0 : l' * 59 + 44 + lr.val < g.mEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [metaGhostNext, Function.update_self] at hlt
                have hne : l' * 59 + 44 + lr.val ≠ g.mEmit d := by
                  intro heq; apply hnew; have := lr.isLt; have := srcLr.isLt
                  exact ⟨rfl, by omega, Fin.ext (by omega)⟩
                omega
              · simpa [metaGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordFwdWait l' d lr hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx (rankOf (nodeOf d) lr) (l' * 59 + (if localRankOf d = 0 then 37 else 41)) =
                g.mEmitIdx (rankOf (nodeOf d) lr) (l' * 59 + (if localRankOf d = 0 then 37 else 41)) := by
              by_cases h : rankOf (nodeOf d) lr = r
              · rw [h]; rw [h] at h1; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx d (l' * 59 + 44 + lr.val) =
                g.mEmitIdx d (l' * 59 + 44 + lr.val) := by
              by_cases h : d = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr3Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.mEmit r / 59) + 3) * 2 ≤ (gridBarCount59 g) r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hp17 : (g.mEmit r / 59) * 27 + 25 < g.pEmit r := by
        unfold gridBarCount59 metaGridArr59 pushGridArr at hge
        rw [show g.mEmit r % 59 = 56 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.mEmit r / 59
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hp17, ?_⟩
            rw [show (g.mEmit r' / 59) * 59 + 56 = g.mEmit r' by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.pEmitAt r' _ hp17).1
          · have hlt0 : l' * 59 + 56 < g.mEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r' / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr3M l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [metaGhostNext, hr']; exact h2)
        (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case peCloseWait =>
    simp only [mkStep, peCloseThresh, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (2 * (g.mEmit r / 59) + 2) * 4 ≤ (peBarCount59 g) := by
        simp only [Machine.count?, peBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace peBar = _ at hcnt'
        rw [inv.cntPeBar] at hcnt'; subst hcnt'; exact hsat
      have hall49 : ∀ r₂ : Fin 4, (g.mEmit r / 59) * 59 + 57 < g.mEmit r₂ := by
        intro r₂; by_contra hle
        have hboundAll : ∀ r' : Fin 4, metaPeArr59 true (g.mEmit r') ≤ 2 * (g.mEmit r / 59) + 2 := by
          intro r'
          have hle50 : g.mEmit r' ≤ (g.mEmit r / 59) * 59 + 58 := by
            by_contra hgt; exact hle (inv.ordPeClose (g.mEmit r / 59) r' r₂ (by omega)).1
          unfold metaPeArr59; split_ifs <;> omega
        have hboundR2 : metaPeArr59 true (g.mEmit r₂) ≤ 2 * (g.mEmit r / 59) + 1 := by
          unfold metaPeArr59; split_ifs <;> omega
        have h0 := hboundAll 0; have h1 := hboundAll 1; have h2 := hboundAll 2; have h3 := hboundAll 3
        unfold peBarCount59 at hge
        fin_cases r₂ <;> (try change metaPeArr59 true (g.mEmit 0) ≤ _ at hboundR2) <;>
          (try change metaPeArr59 true (g.mEmit 1) ≤ _ at hboundR2) <;>
          (try change metaPeArr59 true (g.mEmit 2) ≤ _ at hboundR2) <;>
          (try change metaPeArr59 true (g.mEmit 3) ≤ _ at hboundR2) <;> omega
      exact fwdInv_meta_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega))
        (fun l' r₁ r₂ hlt => by
          by_cases hnew : r₁ = r ∧ l' = g.mEmit r / 59
          · rcases hnew with ⟨rfl, rfl⟩
            have h49 := hall49 r₂
            refine ⟨mEmit_lt_metaGhostNext h49, ?_⟩
            have hi2 : (metaGhostNext g r₁ s.history.length).mEmitIdx r₂ ((g.mEmit r₁ / 59) * 59 + 57) =
                g.mEmitIdx r₂ ((g.mEmit r₁ / 59) * 59 + 57) := by
              by_cases h : r₂ = r₁
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi2, show (g.mEmit r₁ / 59) * 59 + 58 = g.mEmit r₁ by omega]
            simp only [metaGhostNext, Function.update_self]; exact (inv.mEmitAt r₂ _ h49).1
          · have hlt0 : l' * 59 + 58 < g.mEmit r₁ := by
              by_cases hr1 : r₁ = r
              · subst hr1; simp only [metaGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.mEmit r₁ / 59 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [metaGhostNext, hr1] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPeClose l' r₁ r₂ hlt0
            refine ⟨mEmit_lt_metaGhostNext h1, ?_⟩
            have hi1 : (metaGhostNext g r s.history.length).mEmitIdx r₁ (l' * 59 + 58) = g.mEmitIdx r₁ (l' * 59 + 58) := by
              by_cases h : r₁ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            have hi2 : (metaGhostNext g r s.history.length).mEmitIdx r₂ (l' * 59 + 57) = g.mEmitIdx r₂ (l' * 59 + 57) := by
              by_cases h : r₂ = r
              · subst h; simp only [metaGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]
              · simp [metaGhostNext, h]
            rw [hi1, hi2]; exact h2)
        (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.1 (by omega))
        (hord.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [meta_sigWrite_same g r _ (by omega), meta_sigZero_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 12›.isLt) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem push_fire_p1 {K reach p w init g s mem pending v}
    (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hstep : g.pEmit r % 27 < 12)
    (fire_ : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine
      (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdNoIntraInv K reach p w init (pushGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  have hord := push_ord_noTrigger inv r
  have hlLt : g.pEmit r / 27 < K := by omega
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold pushRepStep pushFlagStep at hfire
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [PushStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case gr1Bump | fence =>
    simp only [mkStep] at hfire; cases hfire
    have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧ g.pEmit r % 27 ≠ 5 ∧
        g.pEmit r % 27 ≠ 6 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8 ∧ g.pEmit r % 27 ≠ 10 ∧ g.pEmit r % 27 ≠ 11 := by
      (try split_ifs at hval) <;> omega
    have hpnd := push_pend_same inv r ⟨hmodNe.2.1, hmodNe.2.2.1, hmodNe.2.2.2.2.2.1, hmodNe.2.2.2.2.2.2.1⟩
    exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 hmodNe.1) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
      (hord.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.2.2.2.2.1) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.2.2.2⟩]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.2.2.2⟩]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr1Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 1) * 2 ≤ (gridBarCount59 g) r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm14 : (g.pEmit r / 27) * 59 + 14 < g.mEmit r := by
        unfold gridBarCount59 metaGridArr59 pushGridArr at hge
        rw [show g.pEmit r % 27 = 1 by omega] at hge; split_ifs at hge <;> omega
      have hpnd := push_pend_same inv r (by omega)
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm14, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 1 = g.pEmit r' by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm14).1
          · have hlt0 : l' * 27 + 1 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr1P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.1 (by omega)) (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case dataPut tn dLr =>
    cases hfire
    have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 5 ∧ g.pEmit r % 27 ≠ 6 ∧
        g.pEmit r % 27 ≠ 10 ∧ g.pEmit r % 27 ≠ 11 := by
      rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases dLr with rfl | rfl <;> simp at hval <;> omega
    let tag0 : TxTag := .data (g.pEmit r / 27) r (rankOf tn dLr)
    have hs0 : txInitStep59 tag0 = g.pEmit r := by
      simp only [tag0, txInitStep59, nodeOf_rankOf, localRankOf_rankOf]
      rcases fin2_cases tn with rfl | rfl <;> simp at hval ⊢ <;> omega
    have hnotDel0 : g.deliv tag0 = false := by
      cases hd : g.deliv tag0 with
      | false => rfl
      | true =>
        have hi := (inv.delivAt tag0 hd).2.1
        simp only [tagInit59, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi
        rw [show txInitStep59 (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)) = g.pEmit r from hs0] at hi; omega
    have hti0 : (tagInit59 (pushGhostNext g r s.history.length)) tag0 = true := by
      simp only [tagInit59, pushGhostNext, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [show txInitStep59 (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)) = g.pEmit r from hs0, Function.update_self]; omega
    have htii0 : (tagInitIdx59 (pushGhostNext g r s.history.length)) tag0 = s.history.length := by
      simp only [tagInitIdx59, pushGhostNext, tag0, TxTag.isMeta, TxTag.rank, Bool.false_eq_true, ↓reduceIte]
      rw [show txInitStep59 (TxTag.data (g.pEmit r / 27) r (rankOf tn dLr)) = g.pEmit r from hs0, Function.update_self, Function.update_self]
    exact fwdInv_push_step_lift inv hltK hsegEq
      (fun o ho => by
        rcases List.mem_cons.mp ho with rfl | htl
        · exact ⟨tag0, hlLt, hti0, hnotDel0, rfl, rfl, htii0.symm, rfl⟩
        · obtain ⟨tag, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o htl
          have hti' : (tagInit59 (pushGhostNext g r s.history.length)) tag = true := by
            unfold tagInit59 at h2 ⊢; cases hm : tag.isMeta with
            | true => simpa [hm, pushGhostNext] using h2
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext, decide_eq_true_eq] at h2 ⊢
              by_cases hrk : tag.rank = r
              · rw [hrk, Function.update_self]; rw [hrk] at h2; omega
              · rw [Function.update_of_ne hrk]; exact h2
          have htii' : (tagInitIdx59 (pushGhostNext g r s.history.length)) tag = (tagInitIdx59 g) tag := by
            unfold tagInitIdx59; cases hm : tag.isMeta with
            | true => simp [hm, pushGhostNext]
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
              by_cases hrk : tag.rank = r
              · simp only [tagInit59, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2
                rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
              · rw [Function.update_of_ne hrk]
          exact ⟨tag, h1, hti', h3, h4, h5, by rw [htii']; exact h6, h7⟩)
      (fun tag h1 h2 h3 => by
        by_cases heq : tag = tag0
        · subst heq; exact ⟨_, List.mem_cons_self, rfl, rfl, htii0.symm⟩
        · have hti0' : (tagInit59 g) tag = true := by
            unfold tagInit59 at h2 ⊢; cases hm : tag.isMeta with
            | true => simpa [hm, pushGhostNext] using h2
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext, decide_eq_true_eq] at h2 ⊢
              by_cases hrk : tag.rank = r
              · rw [hrk, Function.update_self] at h2
                have hneS : (txInitStep59 tag) ≠ g.pEmit r := fun hs =>
                  heq (txTag_inj_of_owner_step59 hm hrk (hs.trans hs0.symm))
                rw [hrk]; omega
              · rwa [Function.update_of_ne hrk] at h2
          have htii' : (tagInitIdx59 (pushGhostNext g r s.history.length)) tag = (tagInitIdx59 g) tag := by
            unfold tagInitIdx59; cases hm : tag.isMeta with
            | true => simp [hm, pushGhostNext]
            | false =>
              simp only [hm, Bool.false_eq_true, ↓reduceIte, pushGhostNext]
              by_cases hrk : tag.rank = r
              · simp only [tagInit59, hm, hrk, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti0'
                rw [hrk, Function.update_self, Function.update_of_ne (by omega)]
              · rw [Function.update_of_ne hrk]
          obtain ⟨o, ho, h4, h5, h6⟩ := inv.pendingOfTag tag h1 hti0' h3
          exact ⟨o, List.mem_cons_of_mem _ ho, h4, h5, by rw [htii']; exact h6⟩)
      (fun pre o mid o' post heq => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
          obtain ⟨rfl, htail⟩ := heq
          obtain ⟨tag, _, hti, _, _, _, hst, _⟩ := inv.pendingAll o' (by rw [htail]; simp)
          have hlt : o'.start < s.history.length := by
            rw [hst]; unfold tagInitIdx59
            cases hm : tag.isMeta with
            | false =>
              simp only [tagInit59, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hti
              exact (inv.pEmitAt tag.rank (txInitStep59 tag) hti).1
            | true =>
              simp only [tagInit59, hm, ↓reduceIte, decide_eq_true_eq] at hti
              exact (inv.mEmitAt tag.rank (txInitStep59 tag) hti).1
          dsimp only; omega
        | cons _ tl =>
          simp only [List.cons_append, List.cons.injEq] at heq
          exact inv.pendingNodup tl o mid o' post heq.2)
      (hord.1 hmodNe.1) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
      (hord.2.2.2.1 hmodNe.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.1, hmodNe.2.2.2.2⟩]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same g r _ ⟨hmodNe.2.2.1, hmodNe.2.2.2.2⟩]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case hop1Quiet tn =>
    simp only [↓reduceIte, mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : 4 * (g.pEmit r / 27) + (if tn = 0 then 2 else 4) ≤ g.pushDelivCnt r := by
        simp only [Machine.count?, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (.delivered (pushCta r)) = _ at hcnt'
        rw [inv.cntPushDeliv r] at hcnt'; subst hcnt'; exact hsat
      rcases fin2_cases tn with rfl | rfl
      · simp only [↓reduceIte] at hval hge
        have hle := pushDelivSum_le_at inv (r := r) hlLt (by omega)
        have hnot2 : g.deliv (.data (g.pEmit r / 27) r 2) = false := by
          cases hd : g.deliv (.data (g.pEmit r / 27) r 2) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59,
              show nodeOf 2 = 1 by decide, show nodeOf 3 = 1 by decide,
              show localRankOf 2 = 0 by decide, show localRankOf 3 = 1 by decide,
              show (1 : Fin 2) ≠ 0 by decide, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi; omega
        have hnot3 : g.deliv (.data (g.pEmit r / 27) r 3) = false := by
          cases hd : g.deliv (.data (g.pEmit r / 27) r 3) with
          | false => rfl
          | true =>
            have hi := (inv.delivAt _ hd).2.1
            simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59,
              show nodeOf 2 = 1 by decide, show nodeOf 3 = 1 by decide,
              show localRankOf 2 = 0 by decide, show localRankOf 3 = 1 by decide,
              show (1 : Fin 2) ≠ 0 by decide, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hi; omega
        rw [hnot2, hnot3] at hle
        have hdel0 : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data (g.pEmit r / 27) r d) = true := by
          intro d hnd; fin_cases d <;> simp [nodeOf] at hnd <;>
            (cases h0 : g.deliv (.data (g.pEmit r / 27) r 0) <;> cases h1 : g.deliv (.data (g.pEmit r / 27) r 1) <;> simp [h0, h1, b2n] at hle ⊢ <;> omega)
        have hpnd := push_pend_same inv r (by omega)
        exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
          (fun l' s0 d hnd hlt => by
            by_cases hnew : s0 = r ∧ l' = g.pEmit r / 27
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel0 d hnd, ?_⟩
              rw [show (g.pEmit s0 / 27) * 27 + 5 = g.pEmit s0 by omega]
              simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel0 d hnd)).2.2.1
            · have hlt0 : l' * 27 + 5 < g.pEmit s0 := by
                by_cases hs : s0 = r
                · subst hs; simp only [pushGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.pEmit s0 / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [pushGhostNext, hs] using hlt
              obtain ⟨h1, h2⟩ := inv.ordPushQuiet0 l' s0 d hnd hlt0
              refine ⟨h1, ?_⟩
              by_cases hs : s0 = r
              · subst hs; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [pushGhostNext, hs]; exact h2)
          (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
      · simp only [show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hval hge
        have hle := pushDelivSum_le_at inv (r := r) hlLt (by omega)
        have hdel1 : ∀ d : Fin 4, nodeOf d = 1 → g.deliv (.data (g.pEmit r / 27) r d) = true := by
          intro d hnd; fin_cases d <;> simp [nodeOf] at hnd <;>
            (cases h0 : g.deliv (.data (g.pEmit r / 27) r 0) <;> cases h1 : g.deliv (.data (g.pEmit r / 27) r 1) <;>
             cases h2 : g.deliv (.data (g.pEmit r / 27) r 2) <;> cases h3 : g.deliv (.data (g.pEmit r / 27) r 3) <;>
             simp [h0, h1, h2, h3, b2n] at hle ⊢ <;> omega)
        have hpnd := push_pend_same inv r (by omega)
        exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
          (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
          (hord.2.2.2.1 (by omega))
          (fun l' s0 d hnd hlt => by
            by_cases hnew : s0 = r ∧ l' = g.pEmit r / 27
            · rcases hnew with ⟨rfl, rfl⟩
              refine ⟨hdel1 d hnd, ?_⟩
              rw [show (g.pEmit s0 / 27) * 27 + 10 = g.pEmit s0 by omega]
              simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ (hdel1 d hnd)).2.2.1
            · have hlt0 : l' * 27 + 10 < g.pEmit s0 := by
                by_cases hs : s0 = r
                · subst hs; simp only [pushGhostNext, Function.update_self] at hlt
                  have hneL : l' ≠ g.pEmit s0 / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
                · simpa [pushGhostNext, hs] using hlt
              obtain ⟨h1, h2⟩ := inv.ordPushQuiet1 l' s0 d hnd hlt0
              refine ⟨h1, ?_⟩
              by_cases hs : s0 = r
              · subst hs; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
              · simp [pushGhostNext, hs]; exact h2)
          (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
          (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
          (fun _ _ => rfl)
  case relaySig tn =>
    simp only [mkStep] at hfire
    cases hfire with
    | bump _ _ old hcnt' =>
      let rl := relayOf r tn
      let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
      have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r) := sigCellOf_relay rl (nodeOf r)
      have hmodVal : g.pEmit r % 27 = if tn = 0 then 6 else 11 := hval.symm
      have hmodNe : g.pEmit r % 27 ≠ 1 ∧ g.pEmit r % 27 ≠ 2 ∧ g.pEmit r % 27 ≠ 3 ∧
          g.pEmit r % 27 ≠ 5 ∧ g.pEmit r % 27 ≠ 7 ∧ g.pEmit r % 27 ≠ 8 ∧ g.pEmit r % 27 ≠ 10 := by
        rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal <;> omega
      have hm14 : (g.pEmit r / 27) * 59 + 14 < g.mEmit r :=
        (inv.ordGr1P (g.pEmit r / 27) r (by rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal <;> omega)).1
      have hpe : (g.pEmit r / 27) * 59 + 12 < g.mEmit rl := (inv.ordPeOpen (g.pEmit r / 27) r rl (by omega)).1
      have hwr0 : sigWriteCnt59 g rl idx12 = g.pEmit r / 27 := by
        unfold sigWriteCnt59 relayBumpCnt; dsimp only [idx12]
        rw [dif_neg (by omega), dif_pos (by omega)]
        have h1 : (⟨8 + (nodeOf r).val - 8, by omega⟩ : Fin 2) = nodeOf r := Fin.ext (by dsimp only; omega)
        have h2 : rankOf ⟨8 + (nodeOf r).val - 8, by omega⟩ (localRankOf rl) = r := by rw [h1]; simp [rl, relayOf]
        have h3 : nodeOf rl = tn := by simp [rl, relayOf]
        rw [h2, h3]; rcases fin2_cases tn with rfl | rfl <;> simp at hmodVal ⊢ <;> omega
      have hzGe : g.pEmit r / 27 + 1 ≤ sigZeroCnt59 (g.mEmit rl) idx12 := by
        unfold sigZeroCnt59; dsimp only [idx12]; split_ifs <;> omega
      have hzEq : sigZeroCnt59 (g.mEmit rl) idx12 = g.pEmit r / 27 + 1 := by
        have := inv.sigLockstep rl idx12; omega
      have hcell := inv.memSig rl idx12; rw [hsc, hzEq, hwr0] at hcell
      simp only [show g.pEmit r / 27 + 1 ≠ 0 by omega, show g.pEmit r / 27 ≠ g.pEmit r / 27 + 1 by omega, ↓reduceIte] at hcell
      have hold0 : old = 0 := by
        have hr0 := hcnt' rfl
        change (s.mem.cell (relaySigCell rl (nodeOf r))).readAs .nat = some _ at hr0
        rw [hcell] at hr0; cases hr0; rfl
      have hwrUpd : ∀ r' idx', sigWriteCnt59 (pushGhostNext g r s.history.length) r' idx' =
          sigWriteCnt59 g r' idx' + (if r' = rl ∧ idx' = idx12 then 1 else 0) := by
        intro r' idx'; unfold sigWriteCnt59
        by_cases c8 : idx'.val < 8
        · rw [dif_pos c8, dif_pos c8]
          have hne : ¬ (r' = rl ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]; rfl
        · rw [dif_neg c8, dif_neg c8]
          by_cases c10 : idx'.val < 10
          · rw [dif_pos c10, dif_pos c10]
            by_cases hr' : rankOf ⟨idx'.val - 8, by omega⟩ (localRankOf r') = r
            · simp only [pushGhostNext, hr', Function.update_self, relayBumpCnt_succ]
              by_cases heq : r' = rl ∧ idx' = idx12
              · rcases heq with ⟨rfl, rfl⟩
                have h3 : nodeOf rl = tn := by simp [rl, relayOf]
                rw [h3, if_pos hmodVal, if_pos ⟨rfl, rfl⟩]
              · rw [if_neg heq, Nat.add_zero, if_neg (by
                  intro hmatch; apply heq
                  have hlr : localRankOf r' = localRankOf r := by have := congrArg localRankOf hr'; simpa using this
                  have hnr : (⟨idx'.val - 8, by omega⟩ : Fin 2) = nodeOf r := by have := congrArg nodeOf hr'; simpa using this
                  have htn : nodeOf r' = tn := by
                    rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases (nodeOf r') with hn' | hn' <;>
                      simp [hn'] at hmodVal hmatch ⊢ <;> omega
                  exact ⟨by rw [← rankOf_node_local r', htn, hlr]; rfl, Fin.ext (by have := congrArg Fin.val hnr; simp [idx12] at this ⊢; omega)⟩), Nat.add_zero]
            · simp only [pushGhostNext, Function.update_of_ne hr']
              rw [if_neg (by
                rintro ⟨rfl, rfl⟩; apply hr'
                have h1 : (⟨idx12.val - 8, by omega⟩ : Fin 2) = nodeOf r := Fin.ext (by simp [idx12])
                rw [h1]; simp [rl, relayOf]), Nat.add_zero]
          · rw [dif_neg c10, dif_neg c10]
            have hne : ¬ (r' = rl ∧ idx' = idx12) := by rintro ⟨_, rfl⟩; dsimp only [idx12] at c10; omega
            rw [if_neg hne, Nat.add_zero]; rfl
      have hpnd := push_pend_same inv r ⟨hmodNe.2.1, hmodNe.2.2.1, hmodNe.2.2.2.2.1, hmodNe.2.2.2.2.2.1⟩
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 hmodNe.1) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (hord.2.2.2.1 hmodNe.2.2.2.1) (hord.2.2.2.2.1 hmodNe.2.2.2.2.2.2) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx' => by
          rw [hwrUpd]; by_cases heq : r' = rl ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
          · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx')
        (fun r' idx' => by
          rw [hwrUpd]; dsimp only [multiForwardingNoIntraBarLaunch, fwdNoIntraBarLaunch]
          by_cases heq : r' = rl ∧ idx' = idx12
          · rcases heq with ⟨rfl, rfl⟩
            rw [hsc]; simp [bumpMem, hold0, SignalOp.apply, w.read_same, hzEq, hwr0, rl]
          · have hne : sigCellOf r' idx' ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
              change sigCellOf r' idx' ≠ relaySigCell rl (nodeOf r)
              rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
            simp only [bumpMem, SignalOp.apply, if_neg heq, Nat.add_zero]
            rw [w.read_other _ _ _ _ hne]
            exact inv.memSig r' idx')
        (fun q hq => by
          dsimp only [multiForwardingNoIntraBarLaunch, fwdNoIntraBarLaunch]; simp only [bumpMem, SignalOp.apply]
          have hne : q ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
            change q ≠ relaySigCell rl (nodeOf r); rw [← hsc]; exact hq rl idx12
          rw [w.read_other _ _ _ _ hne])
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem push_fire_p2 {K reach p w init g s mem pending v}
    (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    (hltK : g.pEmit r < K * 27) (hsegEq : g.pSeg r = g.pEmit r + 1)
    (hstep : 12 ≤ g.pEmit r % 27)
    (fire_ : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine
      (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit mem pending v) :
    FwdNoIntraInv K reach p w init (pushGhostNext g r s.history.length)
      { mem := mem
        history := s.history ++ [.issued (pushCta r)
          (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit]
        pending := pending
        pc := Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) } := by
  have hord := push_ord_noTrigger inv r
  have hpnd := push_pend_same inv r (by omega)
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  have hfire := fire_
  unfold pushRepStep pushFlagStep at hfire
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hfire <;> simp only [PushStepKind.stepVal] at hval <;> dsimp only [FwdFlags.repaired] at hfire
  case gr2Bump | localCopy1C7Quiet | gr3Bump =>
    (try simp only [↓reduceIte, mkStep, waitMode] at hfire); cases hfire
    exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
      (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
      (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
      (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
      (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
      (fun _ _ => rfl)
  case gr2Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 2) * 2 ≤ (gridBarCount59 g) r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm42 : (g.pEmit r / 27) * 59 + 42 < g.mEmit r := by
        unfold gridBarCount59 metaGridArr59 pushGridArr at hge
        rw [show g.pEmit r % 27 = 13 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm42, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 13 = g.pEmit r' by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm42).1
          · have hlt0 : l' * 27 + 13 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr2P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.2.1 (by omega)) (hord.2.2.2.1 (by omega))
        (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case fwdWait srcLr =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨10 + srcLr.val, by omega⟩
      have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
      have hm42 : (g.pEmit r / 27) * 59 + 42 < g.mEmit r :=
        (inv.ordGr2P (g.pEmit r / 27) r (by omega)).1
      have hmLe48 : g.mEmit r ≤ (g.pEmit r / 27) * 59 + 56 := by
        by_contra hgt
        have hp17 := (inv.ordGr3M (g.pEmit r / 27) r (by omega)).1; omega
      have hzEq : sigZeroCnt59 (g.mEmit r) idx12 = g.pEmit r / 27 + 1 := by
        unfold sigZeroCnt59; dsimp only [idx12]; split_ifs <;> omega
      have hwr : sigWriteCnt59 g r idx12 = g.pEmit r / 27 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.pEmit r / 27 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (fwdSigCell r srcLr)).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hmLt : (g.pEmit r / 27) * 59 + (if localRankOf r = 0 then 37 else 41) < g.mEmit (rankOf (nodeOf r) srcLr) := by
        unfold sigWriteCnt59 fwdBumpCnt59 at hwr; dsimp only [idx12] at hwr
        rw [dif_neg (by omega), dif_neg (by omega)] at hwr
        have h1 : (⟨10 + srcLr.val - 10, by omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only; omega)
        rw [h1] at hwr
        rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hwr ⊢ <;> split_ifs at hwr <;> omega
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega)) (hord.2.2.1 (by omega))
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega))
        (fun l' d lr hlt => by
          by_cases hnew : d = r ∧ l' = g.pEmit r / 27 ∧ lr = srcLr
          · rcases hnew with ⟨rfl, rfl, rfl⟩
            refine ⟨hmLt, ?_⟩
            rw [show (g.pEmit d / 27) * 27 + 14 + lr.val = g.pEmit d by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt _ _ hmLt).1
          · have hlt0 : l' * 27 + 14 + lr.val < g.pEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [pushGhostNext, Function.update_self] at hlt
                have hne : l' * 27 + 14 + lr.val ≠ g.pEmit d := by
                  intro heq; apply hnew; have := lr.isLt; have := srcLr.isLt
                  exact ⟨rfl, by omega, Fin.ext (by omega)⟩
                omega
              · simpa [pushGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPushFwdWait l' d lr hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hd]; exact h2)
        (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case c14MetaWait src k' =>
    simp only [mkStep, waitMode, ↓reduceIte] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      let idx12 : Fin 12 := ⟨src.val * 2 + k'.val, by have := src.isLt; have := k'.isLt; omega⟩
      have hsc : sigCellOf r idx12 = metaSigCell r src k' := sigCellOf_meta r src k'
      have hm44 : (g.pEmit r / 27) * 59 + 42 < g.mEmit r :=
        (inv.ordGr2P (g.pEmit r / 27) r (by have := src.isLt; have := k'.isLt; omega)).1
      have hmLe58 : g.mEmit r ≤ (g.pEmit r / 27) * 59 + 56 := by
        by_contra hgt
        have hp25 := (inv.ordGr3M (g.pEmit r / 27) r (by omega)).1
        have := src.isLt; have := k'.isLt; omega
      have hzEq : sigZeroCnt59 (g.mEmit r) idx12 = g.pEmit r / 27 + 1 := by
        unfold sigZeroCnt59; dsimp only [idx12]; split_ifs <;> omega
      have hwr : sigWriteCnt59 g r idx12 = g.pEmit r / 27 + 1 := by
        have hcell := inv.memSig r idx12; rw [hsc, hzEq] at hcell
        simp only [show g.pEmit r / 27 + 1 ≠ 0 by omega, ↓reduceIte] at hcell
        have hr0 : (s.mem.cell (metaSigCell r src k')).readAs .nat = some _ := hcnt'
        rw [hcell] at hr0; split_ifs at hr0 with heq
        · exact heq
        · cases hr0; simp [Cmp.holds] at hsat
      have hdel : g.deliv (metaTag (g.pEmit r / 27) src r k') = true := by
        unfold sigWriteCnt59 at hwr; dsimp only [idx12] at hwr
        rw [dif_pos (by have := src.isLt; have := k'.isLt; omega)] at hwr
        have h1 : (⟨(src.val * 2 + k'.val) / 2, by have := src.isLt; have := k'.isLt; omega⟩ : Fin 4) = src :=
          Fin.ext (by dsimp only; have := src.isLt; have := k'.isLt; omega)
        have h2 : (⟨(src.val * 2 + k'.val) % 2, by omega⟩ : Fin 2) = k' :=
          Fin.ext (by dsimp only; have := k'.isLt; omega)
        rw [h1, h2] at hwr
        exact ((inv.metaDelivEq r src k').2 (g.pEmit r / 27) (by omega)).mpr (by omega)
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (hord.2.2.2.2.2.1 (by have := src.isLt; have := k'.isLt; omega))
        (fun l' d s0 k0 hlt => by
          by_cases hnew : d = r ∧ l' = g.pEmit r / 27 ∧ s0 = src ∧ k0 = k'
          · rcases hnew with ⟨rfl, rfl, rfl, rfl⟩
            refine ⟨hdel, ?_⟩
            rw [show (g.pEmit d / 27) * 27 + 16 + 2 * s0.val + k0.val = g.pEmit d by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.delivAt _ hdel).2.2.1
          · have hlt0 : l' * 27 + 16 + 2 * s0.val + k0.val < g.pEmit d := by
              by_cases hd : d = r
              · subst hd; simp only [pushGhostNext, Function.update_self] at hlt
                have hne : l' * 27 + 16 + 2 * s0.val + k0.val ≠ g.pEmit d := by
                  intro heq; apply hnew
                  have := s0.isLt; have := k0.isLt; have := src.isLt; have := k'.isLt
                  have hm1 : (l' * 27 + 16 + 2 * s0.val + k0.val) % 27 = 16 + 2 * s0.val + k0.val := by omega
                  exact ⟨rfl, by omega, Fin.ext (by omega), Fin.ext (by omega)⟩
                omega
              · simpa [pushGhostNext, hd] using hlt
            obtain ⟨h1, h2⟩ := inv.ordPushMetaWait l' d s0 k0 hlt0
            refine ⟨h1, ?_⟩
            by_cases hd : d = r
            · subst hd; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hd]; exact h2)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by have := src.isLt; have := k'.isLt; omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by have := src.isLt; have := k'.isLt; omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  case gr3Wait =>
    simp only [mkStep] at hfire
    cases hfire with
    | wait _ _ _ _ _ _ hcnt' hsat =>
      have hge : (3 * (g.pEmit r / 27) + 3) * 2 ≤ (gridBarCount59 g) r := by
        simp only [Machine.count?, gridBar, Option.some.injEq] at hcnt'
        change Counter.value _ s.trace (gridBar r) = _ at hcnt'
        rw [inv.cntGridBar r] at hcnt'; subst hcnt'; exact hsat
      have hm47 : (g.pEmit r / 27) * 59 + 55 < g.mEmit r := by
        unfold gridBarCount59 metaGridArr59 pushGridArr at hge
        rw [show g.pEmit r % 27 = 26 by omega] at hge; split_ifs at hge <;> omega
      exact fwdInv_push_step_lift inv hltK hsegEq hpnd.1 hpnd.2 inv.pendingNodup
        (hord.1 (by omega)) (hord.2.1 (by omega))
        (fun l' r' hlt => by
          by_cases hnew : r' = r ∧ l' = g.pEmit r / 27
          · rcases hnew with ⟨rfl, rfl⟩
            refine ⟨hm47, ?_⟩
            rw [show (g.pEmit r' / 27) * 27 + 26 = g.pEmit r' by omega]
            simp only [pushGhostNext, Function.update_self]; exact (inv.mEmitAt r' _ hm47).1
          · have hlt0 : l' * 27 + 26 < g.pEmit r' := by
              by_cases hr' : r' = r
              · subst hr'; simp only [pushGhostNext, Function.update_self] at hlt
                have hneL : l' ≠ g.pEmit r' / 27 := fun hl' => hnew ⟨rfl, hl'⟩; omega
              · simpa [pushGhostNext, hr'] using hlt
            obtain ⟨h1, h2⟩ := inv.ordGr3P l' r' hlt0
            refine ⟨h1, ?_⟩
            by_cases hr' : r' = r
            · subst hr'; simp only [pushGhostNext, Function.update_self]; rw [Function.update_of_ne (by omega)]; exact h2
            · simp [pushGhostNext, hr']; exact h2)
        (hord.2.2.2.1 (by omega)) (hord.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.1 (by omega)) (hord.2.2.2.2.2.2 (by omega))
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.sigLockstep r' idx)
        (fun r' idx => by rw [push_sigWrite_same g r _ (by omega)]; exact inv.memSig r' idx)
        (fun _ _ => rfl)
  all_goals ((try split_ifs at hval) <;> (try have := ‹Fin 4›.isLt) <;> (try have := ‹Fin 2›.isLt) <;> omega)

private theorem fwdInv_step_fire {K reach p w init g s u a h tl k final values}
    (inv : FwdNoIntraInv K reach p w init g s)
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (multiForwardingNoIntraBarLaunch K reach p w) a s.toMachine (h :: tl) final values)
    (hu : u = { final with pc := Function.update s.pc a (some (.ready (k values))) }) :
    ∃ g', FwdNoIntraInv K reach p w init g' u := by
  subst hu
  cases events with
  | @cons _ _ mem pending v _ _ _ _ _ _ fire_ rest =>
    cases hr : agentRole a with
    | none => rw [inv.pcNone a hr] at atPC; cases atPC
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hltK, hsegEq, hpc⟩ | ⟨_, _, hpc⟩
        · rw [hpc] at atPC; cases atPC
        · rw [hpc] at atPC; cases atPC; cases rest
          refine ⟨metaGhostNext g r s.history.length, ?_⟩
          by_cases h16 : g.mEmit r % 59 < 16
          · exact meta_fire_p0 inv r hltK hsegEq h16 fire_
          · by_cases h34 : g.mEmit r % 59 < 34
            · exact meta_fire_p12 inv r hltK hsegEq ⟨by omega, h34⟩ fire_
            · by_cases h42 : g.mEmit r % 59 < 42
              · exact meta_fire_p3 inv r hltK hsegEq ⟨by omega, h42⟩ fire_
              · exact meta_fire_p4 inv r hltK hsegEq (by omega) fire_
        · rw [hpc] at atPC; cases atPC
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hltK, hsegEq, hpc⟩ | ⟨_, _, hpc⟩
        · rw [hpc] at atPC; cases atPC
        · rw [hpc] at atPC; cases atPC; cases rest
          refine ⟨pushGhostNext g r s.history.length, ?_⟩
          by_cases h12 : g.pEmit r % 27 < 12
          · exact push_fire_p1 inv r hltK hsegEq h12 fire_
          · exact push_fire_p2 inv r hltK hsegEq (by omega) fire_
        · rw [hpc] at atPC; cases atPC

private theorem fwdInv_step_deliver {K reach p w init g s u pre post o b old}
    (hfits : p.FitsRelay)
    (inv : FwdNoIntraInv K reach p w init g s)
    (hout : s.pending = pre ++ o :: post)
    (hbound : o.transfer.completion = some b)
    (hcnt : b.op = .add → s.toMachine.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount b.counter = some old)
    (hu : u = { s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }) :
    ∃ g', FwdNoIntraInv K reach p w init g' u := by
  subst hu
  obtain ⟨tag, htagK, htagInit, htagNotDeliv, hown, htr, hstart, hvals⟩ :=
    inv.pendingAll o (by rw [hout]; simp)
  have htrApp : ({ s with
      mem := deliverMemory w s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hstartLt : o.start < s.history.length := by
    rw [hstart]; unfold tagInitIdx59
    cases hm : tag.isMeta
    · simp only [tagInit59, hm, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at htagInit
      exact (inv.pEmitAt tag.rank (txInitStep59 tag) htagInit).1
    · simp only [tagInit59, hm, ↓reduceIte, decide_eq_true_eq] at htagInit
      exact (inv.mEmitAt tag.rank (txInitStep59 tag) htagInit).1
  -- Update ghost depending on `tag`
  let g' : Ghost :=
    match tag with
    | .split _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        metaDelivCnt := fun d' s' k' => if d' = d ∧ s' = s0 ∧ k' = 0 then g.metaDelivCnt d' s' k' + 1 else g.metaDelivCnt d' s' k' }
    | .offset _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        metaDelivCnt := fun d' s' k' => if d' = d ∧ s' = s0 ∧ k' = 1 then g.metaDelivCnt d' s' k' + 1 else g.metaDelivCnt d' s' k' }
    | .data _ s0 _ =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        pushDelivCnt := Function.update g.pushDelivCnt s0 (g.pushDelivCnt s0 + 1) }
    | .fwd _ s0 d =>
      { g with
        deliv := Function.update g.deliv tag true
        delivIdx := Function.update g.delivIdx tag s.history.length
        fwdDelivCnt := Function.update g.fwdDelivCnt (relayOf s0 (nodeOf d)) (g.fwdDelivCnt (relayOf s0 (nodeOf d)) + 1) }
  have hdelivEq : g'.deliv = Function.update g.deliv tag true := by cases tag <;> rfl
  have hdelivIdxEq : g'.delivIdx = Function.update g.delivIdx tag s.history.length := by cases tag <;> rfl
  have hmSegEq : g'.mSeg = g.mSeg := by cases tag <;> rfl
  have hmEmitEq : g'.mEmit = g.mEmit := by cases tag <;> rfl
  have hpSegEq : g'.pSeg = g.pSeg := by cases tag <;> rfl
  have hpEmitEq : g'.pEmit = g.pEmit := by cases tag <;> rfl
  have hmSegIdxEq : g'.mSegIdx = g.mSegIdx := by cases tag <;> rfl
  have hmEmitIdxEq : g'.mEmitIdx = g.mEmitIdx := by cases tag <;> rfl
  have hpSegIdxEq : g'.pSegIdx = g.pSegIdx := by cases tag <;> rfl
  have hpEmitIdxEq : g'.pEmitIdx = g.pEmitIdx := by cases tag <;> rfl
  have htagInitEq : ∀ t, (tagInit59 g') t = (tagInit59 g) t := fun t => by simp [tagInit59, hmEmitEq, hpEmitEq]
  have htagInitIdxEq : ∀ t, (tagInitIdx59 g') t = (tagInitIdx59 g) t := fun t => by simp [tagInitIdx59, hmEmitIdxEq, hpEmitIdxEq]
  have hpeEq : (peBarCount59 g') = (peBarCount59 g) := by simp [peBarCount59, hmEmitEq]
  have hgrEq : ∀ r', (gridBarCount59 g') r' = (gridBarCount59 g) r' := fun r' => by simp [gridBarCount59, hmEmitEq, hpEmitEq]
  -- Pending preservation (exact nodup elimination)
  have hpAll' : ∀ o' ∈ pre ++ post, ∃ t : TxTag, t.launch < K ∧ (tagInit59 g') t = true ∧ g'.deliv t = false ∧
      o'.owner = t.owner ∧ o'.transfer = t.transfer p ∧ o'.start = (tagInitIdx59 g') t ∧ o'.values = none := by
    intro o' ho'
    have hmem : o' ∈ s.pending := by
      rw [hout]
      rcases List.mem_append.mp ho' with hpre | hpost
      · exact List.mem_append_left _ hpre
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ hpost)
    obtain ⟨t, h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingAll o' hmem
    have hneStart : o'.start ≠ o.start := by
      rcases List.mem_append.mp ho' with hpre | hpost
      · obtain ⟨a1, a2, rfl⟩ := List.append_of_mem hpre
        exact inv.pendingNodup a1 o' a2 o post (by simpa [List.append_assoc] using hout)
      · obtain ⟨a1, a2, rfl⟩ := List.append_of_mem hpost
        exact (inv.pendingNodup pre o a1 o' a2 (by simpa [List.append_assoc] using hout)).symm
    have hneT : t ≠ tag := fun heq => hneStart (by rw [h6, hstart, heq])
    refine ⟨t, h1, by rw [htagInitEq]; exact h2, by rw [hdelivEq, Function.update_of_ne hneT]; exact h3,
      h4, h5, by rw [htagInitIdxEq]; exact h6, h7⟩
  have hpTag' : ∀ t : TxTag, t.launch < K → (tagInit59 g') t = true → g'.deliv t = false →
      ∃ o' ∈ pre ++ post, o'.owner = t.owner ∧ o'.transfer = t.transfer p ∧ o'.start = (tagInitIdx59 g') t := by
    intro t h1 h2 h3
    rw [htagInitEq] at h2
    have hneT : t ≠ tag := fun heq => by rw [hdelivEq, heq, Function.update_self] at h3; cases h3
    rw [hdelivEq, Function.update_of_ne hneT] at h3
    obtain ⟨o', ho', h4, h5, h6⟩ := inv.pendingOfTag t h1 h2 h3
    rw [hout] at ho'
    rcases List.mem_append.mp ho' with hpre | hpost
    · exact ⟨o', List.mem_append_left _ hpre, h4, h5, by rw [htagInitIdxEq]; exact h6⟩
    · rcases List.mem_cons.mp hpost with rfl | htl
      · exfalso; apply hneT
        have hstartEq : (tagInitIdx59 g) t = (tagInitIdx59 g) tag := h6.symm.trans hstart
        -- Distinct tags have distinct history initiation indices!
        cases hm1 : t.isMeta <;> cases hm2 : tag.isMeta
        · simp only [tagInit59, tagInitIdx59, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.pEmitAt t.rank (txInitStep59 t) h2).2
          have h2' := (inv.pEmitAt tag.rank (txInitStep59 tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          have hrk : t.rank = tag.rank :=
            pushCta_inj (Occurrence.issued.inj (Option.some.inj h1')).1.symm
          have hst : txInitStep59 t = (txInitStep59 tag) := by
            by_contra hne
            have hlt : txInitStep59 t < (txInitStep59 tag) ∨ (txInitStep59 tag) < txInitStep59 t := by omega
            rcases hlt with hlt | hlt
            · have hm := pEmitIdx_mono inv hlt (hrk ▸ htagInit); rw [hrk] at hstartEq hm; omega
            · have hm := pEmitIdx_mono inv hlt (hrk ▸ h2); rw [hrk] at hstartEq; omega
          exact txTag_inj_of_owner_step59 (hm1.trans hm2.symm) hrk hst
        · simp only [tagInit59, tagInitIdx59, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.pEmitAt t.rank (txInitStep59 t) h2).2
          have h2' := (inv.mEmitAt tag.rank (txInitStep59 tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          exact absurd (Occurrence.issued.inj (Option.some.inj h1')).1 (metaCta_ne_pushCta tag.rank t.rank)
        · simp only [tagInit59, tagInitIdx59, hm1, hm2, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.mEmitAt t.rank (txInitStep59 t) h2).2
          have h2' := (inv.pEmitAt tag.rank (txInitStep59 tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          exact absurd (Occurrence.issued.inj (Option.some.inj h1')).1.symm (metaCta_ne_pushCta t.rank tag.rank)
        · simp only [tagInit59, tagInitIdx59, hm1, hm2, ↓reduceIte, decide_eq_true_eq] at h2 htagInit hstartEq
          have h1' := (inv.mEmitAt t.rank (txInitStep59 t) h2).2
          have h2' := (inv.mEmitAt tag.rank (txInitStep59 tag) htagInit).2
          rw [hstartEq, h2'] at h1'
          have hrk : t.rank = tag.rank :=
            metaCta_inj (Occurrence.issued.inj (Option.some.inj h1')).1.symm
          have hst : txInitStep59 t = (txInitStep59 tag) := by
            by_contra hne
            have hlt : txInitStep59 t < (txInitStep59 tag) ∨ (txInitStep59 tag) < txInitStep59 t := by omega
            rcases hlt with hlt | hlt
            · have hm := mEmitIdx_mono inv hlt (hrk ▸ htagInit); rw [hrk] at hstartEq hm; omega
            · have hm := mEmitIdx_mono inv hlt (hrk ▸ h2); rw [hrk] at hstartEq; omega
          exact txTag_inj_of_owner_step59 (hm1.trans hm2.symm) hrk hst
      · exact ⟨o', List.mem_append_right _ htl, h4, h5, by rw [htagInitIdxEq]; exact h6⟩
  have hpNd' : ∀ pre' o₁ mid o₂ post', pre ++ post = pre' ++ o₁ :: mid ++ o₂ :: post' → o₁.start ≠ o₂.start := by
    intro pre' o₁ mid o₂ post' heq
    have heqR : pre ++ post = pre' ++ (o₁ :: mid ++ o₂ :: post') := by simpa [List.append_assoc] using heq
    have hsplit : ∃ a b c, pre ++ o :: post = a ++ o₁ :: b ++ o₂ :: c := by
      have hlen : pre.length ≤ pre'.length ∨ pre'.length < pre.length ∧ pre.length ≤ pre'.length + 1 + mid.length ∨ pre'.length + 1 + mid.length < pre.length := by omega
      rcases hlen with h1 | ⟨h1, h2⟩ | h3
      · have hpostEq : post = pre'.drop pre.length ++ o₁ :: mid ++ o₂ :: post' := by
          have := congrArg (List.drop pre.length) heqR
          rw [List.drop_left, List.drop_append_of_le_length h1] at this
          simpa [List.append_assoc] using this
        refine ⟨pre ++ o :: pre'.drop pre.length, mid, post', ?_⟩
        rw [hpostEq]; simp [List.append_assoc]
      · have h1' : pre' = pre.take pre'.length := by
          have := congrArg (List.take pre'.length) heqR
          rw [List.take_append_of_le_length (Nat.le_of_lt h1), List.take_left] at this; exact this.symm
        have hd1 : pre.drop pre'.length ++ post = o₁ :: mid ++ o₂ :: post' := by
          have := congrArg (List.drop pre'.length) heqR
          rw [List.drop_append_of_le_length (Nat.le_of_lt h1), List.drop_left] at this; exact this
        have hne : pre.drop pre'.length ≠ [] := by simp; omega
        obtain ⟨x, xs, hxs⟩ := List.exists_cons_of_ne_nil hne
        rw [hxs] at hd1; simp only [List.cons_append, List.cons.injEq] at hd1
        obtain ⟨rfl, hmidEq⟩ := hd1
        have hxsl : xs.length ≤ mid.length := by
          have := congrArg List.length hxs; simp at this; omega
        have hpostEq : post = mid.drop xs.length ++ o₂ :: post' := by
          have := congrArg (List.drop xs.length) hmidEq
          rw [List.drop_left, List.drop_append_of_le_length hxsl] at this; exact this
        refine ⟨pre', xs ++ o :: mid.drop xs.length, post', ?_⟩
        conv_lhs => rw [← List.take_append_drop pre'.length pre, ← h1', hxs, hpostEq]
        simp [List.append_assoc]
      · have hpreEq : pre' ++ o₁ :: mid ++ [o₂] = pre.take (pre'.length + 1 + mid.length + 1) := by
          have hle : pre'.length + 1 + mid.length + 1 ≤ pre.length := by omega
          have := congrArg (List.take (pre'.length + 1 + mid.length + 1)) heq
          rw [List.take_append_of_le_length hle] at this
          have htakeR : (pre' ++ o₁ :: mid ++ o₂ :: post').take (pre'.length + 1 + mid.length + 1) = pre' ++ o₁ :: mid ++ [o₂] := by
            have heqA : pre' ++ o₁ :: mid ++ o₂ :: post' = (pre' ++ o₁ :: mid ++ [o₂]) ++ post' := by simp [List.append_assoc]
            rw [heqA, List.take_left' (by simp; omega)]
          rw [htakeR] at this; exact this.symm
        refine ⟨pre', mid, pre.drop (pre'.length + 1 + mid.length + 1) ++ o :: post, ?_⟩
        conv_lhs => rw [← List.take_append_drop (pre'.length + 1 + mid.length + 1) pre, ← hpreEq]
        simp [List.append_assoc]
    obtain ⟨a, b', c, hfull⟩ := hsplit
    exact inv.pendingNodup a o₁ b' o₂ c (hout.trans hfull)
  -- Helper: lift deliv-based ordering lemmas
  have hdelivAt' : ∀ t : TxTag, g'.deliv t = true →
      t.launch < K ∧ (tagInit59 g') t = true ∧
      g'.delivIdx t < (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).length ∧
      (tagInitIdx59 g') t < g'.delivIdx t ∧
      (s.history ++ [Occurrence.delivered o.owner o.transfer o.start])[g'.delivIdx t]? =
        some (Occurrence.delivered t.owner (t.transfer p) ((tagInitIdx59 g') t)) := by
    intro t ht
    rw [hdelivEq] at ht; rw [hdelivIdxEq, htagInitEq, htagInitIdxEq]
    by_cases heq : t = tag
    · subst heq; simp only [Function.update_self, List.length_append, List.length_singleton]
      exact ⟨htagK, htagInit, by omega, hstart ▸ hstartLt, by rw [hist_getElem?_append_self, hown, htr, hstart]⟩
    · rw [Function.update_of_ne heq] at ht ⊢
      obtain ⟨h1, h2, h3, h4, h5⟩ := inv.delivAt t ht
      exact ⟨h1, h2, by simp; omega, h4, by rw [hist_getElem?_append_left h3, h5]⟩
  have hhistEx' : ∀ idx x, (s.history ++ [.delivered o.owner o.transfer o.start])[idx]? = some x →
      (∃ r' k', k' < g'.mSeg r' ∧ idx = g'.mSegIdx r' k') ∨
      (∃ r' k', k' < g'.mEmit r' ∧ idx = g'.mEmitIdx r' k') ∨
      (∃ r' k', k' < g'.pSeg r' ∧ idx = g'.pSegIdx r' k') ∨
      (∃ r' k', k' < g'.pEmit r' ∧ idx = g'.pEmitIdx r' k') ∨
      (∃ t, g'.deliv t = true ∧ idx = g'.delivIdx t) := by
    intro idx x hx
    by_cases hlen : idx < s.history.length
    · rw [hist_getElem?_append_left hlen] at hx
      rcases inv.histExhaust idx x hx with h | h | h | h | ⟨t, hd, rfl⟩
      · exact Or.inl (by simpa [hmSegEq, hmSegIdxEq] using h)
      · exact Or.inr (Or.inl (by simpa [hmEmitEq, hmEmitIdxEq] using h))
      · exact Or.inr (Or.inr (Or.inl (by simpa [hpSegEq, hpSegIdxEq] using h)))
      · exact Or.inr (Or.inr (Or.inr (Or.inl (by simpa [hpEmitEq, hpEmitIdxEq] using h))))
      · have hne : t ≠ tag := fun heq => by rw [heq, htagNotDeliv] at hd; cases hd
        have h5 : ∃ t', g'.deliv t' = true ∧ g.delivIdx t = g'.delivIdx t' :=
          ⟨t, by rw [hdelivEq, Function.update_of_ne hne]; exact hd,
           by rw [hdelivIdxEq, Function.update_of_ne hne]⟩
        simp [h5]
    · have heq : idx = s.history.length := by
        have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
      subst heq
      have h5 : ∃ t', g'.deliv t' = true ∧ s.history.length = g'.delivIdx t' :=
        ⟨tag, by rw [hdelivEq, Function.update_self], by rw [hdelivIdxEq, Function.update_self]⟩
      simp [h5]
  -- Helper: existing deliv order invariants only consult tags with `g.deliv t = true`, so `t ≠ tag`!
  have hdelivOld : ∀ t, g.deliv t = true → g'.deliv t = true ∧ g'.delivIdx t = g.delivIdx t := by
    intro t hd
    have hne : t ≠ tag := fun heq => by rw [heq, htagNotDeliv] at hd; cases hd
    rw [hdelivEq, hdelivIdxEq, Function.update_of_ne hne, Function.update_of_ne hne]; exact ⟨hd, rfl⟩
  -- Now handle each of the 4 `tag` constructors for counts, signals, and memory!
  cases tag with
  | split l s0 d =>
    simp only [TxTag.transfer, splitPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    -- Prove `g.metaDelivCnt d s0 0 = l` and `sigZeroCnt59 (g.mEmit d) idx = l + 1`!
    have hcntEq : g.metaDelivCnt d s0 0 = l := by
      have hnotLt : ¬ (l < g.metaDelivCnt d s0 0) := fun hlt => by
        have hd := ((inv.metaDelivEq d s0 0).2 l htagK).mpr hlt
        simp [metaTag] at hd; rw [hd] at htagNotDeliv; cases htagNotDeliv
      have hle : l ≤ g.metaDelivCnt d s0 0 := by
        cases l with
        | zero => exact Nat.zero_le _
        | succ l0 =>
          have hinit' : (l0 + 1) * 59 + 16 + 2 * d.val < g.mEmit s0 := by
            simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using htagInit
          have hdClose : l0 * 59 + 57 < g.mEmit d := (inv.ordPeClose l0 s0 d (by omega)).1
          have hd0 := (inv.ordMetaWait l0 d s0 0 (by omega)).1
          have hlK : l0 + 1 < K := htagK
          have hlt0 := ((inv.metaDelivEq d s0 0).2 l0 (by omega)).mp hd0
          omega
      omega
    let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by omega⟩
    have hpe : l * 59 + 12 < g.mEmit d := by
      have hinit' : l * 59 + 16 + 2 * d.val < g.mEmit s0 := by
        simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using htagInit
      exact (inv.ordPeOpen l s0 d (by omega)).1
    have hwr0 : sigWriteCnt59 g d idx12 = l := by
      unfold sigWriteCnt59; dsimp only [idx12]; rw [dif_pos (by omega)]
      have h1 : (s0.val * 2 + 0) / 2 = s0.val := by omega
      have h2 : (s0.val * 2 + 0) % 2 = 0 := by omega
      simp [h1, h2, hcntEq]
    have hzEq : sigZeroCnt59 (g.mEmit d) idx12 = l + 1 := by
      have hls := inv.sigLockstep d idx12
      have hzGe : l + 1 ≤ sigZeroCnt59 (g.mEmit d) idx12 := by
        unfold sigZeroCnt59; dsimp only [idx12]; have := s0.isLt; split_ifs <;> omega
      omega
    have hcell := inv.memSig d idx12
    have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
    rw [hsc, hzEq, hwr0] at hcell
    simp only [show l + 1 ≠ 0 by omega, show l ≠ l + 1 by omega, ↓reduceIte] at hcell
    have hold0 : old = 0 := by
      have hr0 := hcnt rfl
      change (s.mem.cell (metaSigCell d s0 0)).readAs .nat = some old at hr0
      rw [hcell] at hr0; cases hr0; rfl
    subst hold0
    have hdm : deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 0), .add, 1, .shmem .release⟩ 0 =
        w.put (w.put s.mem (recvSplitsCell l d s0) (.of .nat (p.count s0 d))) (metaSigCell d s0 0) (.of .nat 1) := by
      unfold deliverMemory; rw [hvals, htr]
      simp [splitPut, bumpMem, SignalOp.apply, inv.memInSplits s0 d]
    have hdmCell : ∀ q, (deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 0), .add, 1, .shmem .release⟩ 0).cell q =
        if q = metaSigCell d s0 0 then .of .nat 1
        else if q = recvSplitsCell l d s0 then .of .nat (p.count s0 d)
        else s.mem.cell q := by
      intro q; rw [hdm]
      by_cases h1 : q = metaSigCell d s0 0
      · subst h1; rw [w.read_same, if_pos rfl]
      · rw [if_neg h1, w.read_other _ _ _ _ h1]
        by_cases h2 : q = recvSplitsCell l d s0
        · subst h2; rw [w.read_same, if_pos rfl]
        · rw [if_neg h2, w.read_other _ _ _ _ h2]
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, splitPut, peBar, hpeEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, splitPut, gridBar, hgrEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]; simp [Event.bump?, splitPut, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]; simp [Event.bump?, splitPut, g'],
      ?_, ?_, ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      ?_, ?_,
      fun s' d' => by rw [hdmCell, if_neg (by simp [inSplitsCell, metaSigCell]), if_neg (by simp [inSplitsCell, recvSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmCell, if_neg (by simp [inputCell, metaSigCell]), if_neg (by simp [inputCell, recvSplitsCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [perNodeOffCell, metaSigCell]), if_neg (by simp [perNodeOffCell, recvSplitsCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [inOffCell, metaSigCell]), if_neg (by simp [inOffCell, recvSplitsCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmCell]
        by_cases heq : l' = l ∧ d' = d ∧ s' = s0
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [recvSplitsCell, metaSigCell]
        · have hneT : TxTag.split l' s' d' ≠ .split l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          have hneR : recvSplitsCell l' d' s' ≠ recvSplitsCell l d s0 := fun h => heq (by obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h; exact ⟨rfl, rfl, rfl⟩)
          rw [if_neg (by simp [recvSplitsCell, metaSigCell]), if_neg hneR]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmCell]; simp only [recvOffsetsCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("recv_offsets" : RegionName) ≠ "meta_signal" by decide,
          show ("recv_offsets" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outSplitsCell, metaSigCell]), if_neg (by simp [outSplitsCell, recvSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outOffCell, metaSigCell]), if_neg (by simp [outOffCell, recvSplitsCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.relayDataCell, relayCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("transfer_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("transfer_buffer" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.recvDataCell, recvCell, metaSigCell, recvSplitsCell, Addr.mk.injEq,
          show ("fwd_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("fwd_buffer" : RegionName) ≠ "recv_splits" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .split l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmCell, if_neg (by simp [Params.outputDataCell, outputCell, metaSigCell]), if_neg (by simp [Params.outputDataCell, outputCell, recvSplitsCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmCell, if_neg (fun heq => hq (Or.inr (Or.inr (Or.inl ⟨d, idx12, by rw [hsc]; exact heq⟩)))),
          if_neg (fun heq => hq (Or.inr (Or.inl ⟨l, htagK, d, s0, Or.inl heq⟩)))]
        exact inv.memFrame q hq⟩
    · intro d' s' k'
      by_cases heq : d' = d ∧ s' = s0 ∧ k' = 0
      · rcases heq with ⟨rfl, rfl, rfl⟩
        have hlK : l < K := htagK
        simp only [g', metaTag, and_self, ↓reduceIte]
        refine ⟨by omega, fun l' hl' => ?_⟩
        by_cases hll : l' = l
        · subst hll; simp [hcntEq]
        · rw [Function.update_of_ne (by intro h; cases h; exact hll rfl)]
          have h0 := (inv.metaDelivEq d' s' 0).2 l' hl'
          simp only [metaTag, ↓reduceIte] at h0 ⊢
          rw [h0, hcntEq]; omega
      · simp only [g', heq, ↓reduceIte]
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .split l s0 d := by
          unfold metaTag; split_ifs with hk0
          · intro h; cases h; exact heq ⟨rfl, rfl, hk0⟩
          · intro h; cases h
        rw [Function.update_of_ne hne]; exact (inv.metaDelivEq d' s' k').2 l' hl'
    · intro r'; simpa [g', pushDelivSum] using inv.pushDelivEq r'
    · intro r'; simpa [g', fwdDelivSum] using inv.fwdDelivEq r'
    · intro r' idx
      have hwrUpd : sigWriteCnt59 g' r' idx = sigWriteCnt59 g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt59
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 0 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hwrUpd]; by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
      · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx
    · intro r' idx
      have hwrUpd : sigWriteCnt59 g' r' idx = sigWriteCnt59 g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt59
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 0 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hdmCell, hwrUpd]
      by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩
        rw [hsc]; simp [g', hzEq, hwr0]
      · have hne : sigCellOf r' idx ≠ metaSigCell d s0 0 := by
          rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
        have hne2 : sigCellOf r' idx ≠ recvSplitsCell l d s0 := by
          intro h; have := congrArg Addr.region h; unfold sigCellOf at this
          split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell, recvSplitsCell] at this
        rw [if_neg hne, if_neg hne2, if_neg heq, Nat.add_zero]; exact inv.memSig r' idx
  | offset l s0 d =>
    simp only [TxTag.transfer, offsetPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    have hcntEq : g.metaDelivCnt d s0 1 = l := by
      have hnotLt : ¬ (l < g.metaDelivCnt d s0 1) := fun hlt => by
        have hd := ((inv.metaDelivEq d s0 1).2 l htagK).mpr hlt
        simp [metaTag] at hd; rw [hd] at htagNotDeliv; cases htagNotDeliv
      have hle : l ≤ g.metaDelivCnt d s0 1 := by
        cases l with
        | zero => exact Nat.zero_le _
        | succ l0 =>
          have hinit' : (l0 + 1) * 59 + 17 + 2 * d.val < g.mEmit s0 := by
            simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using htagInit
          have hdClose : l0 * 59 + 57 < g.mEmit d := (inv.ordPeClose l0 s0 d (by omega)).1
          have hd0 := (inv.ordMetaWait l0 d s0 1 (by omega)).1
          have hlK : l0 + 1 < K := htagK
          have hlt0 := ((inv.metaDelivEq d s0 1).2 l0 (by omega)).mp hd0
          omega
      omega
    let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by omega⟩
    have hinit' : l * 59 + 17 + 2 * d.val < g.mEmit s0 := by
      simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using htagInit
    have hpe : l * 59 + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    have hwr0 : sigWriteCnt59 g d idx12 = l := by
      unfold sigWriteCnt59; dsimp only [idx12]; rw [dif_pos (by omega)]
      have h1 : (s0.val * 2 + 1) / 2 = s0.val := by omega
      have h2 : (s0.val * 2 + 1) % 2 = 1 := by omega
      simp [h1, h2, hcntEq]
    have hzEq : sigZeroCnt59 (g.mEmit d) idx12 = l + 1 := by
      have hls := inv.sigLockstep d idx12
      have hzGe : l + 1 ≤ sigZeroCnt59 (g.mEmit d) idx12 := by
        unfold sigZeroCnt59; dsimp only [idx12]; have := s0.isLt; split_ifs <;> omega
      omega
    have hcell := inv.memSig d idx12
    have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
    rw [hsc, hzEq, hwr0] at hcell
    simp only [show l + 1 ≠ 0 by omega, show l ≠ l + 1 by omega, ↓reduceIte] at hcell
    have hold0 : old = 0 := by
      have hr0 := hcnt rfl
      change (s.mem.cell (metaSigCell d s0 1)).readAs .nat = some old at hr0
      rw [hcell] at hr0; cases hr0; rfl
    subst hold0
    have hperNode := inv.memPerNodeOff s0 d (by have := (inv.mBounds s0).1; omega)
    have hdm : deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 1), .add, 1, .shmem .release⟩ 0 =
        w.put (w.put s.mem (recvOffsetsCell l d s0) (.of .nat (p.perNodeOffset s0 d))) (metaSigCell d s0 1) (.of .nat 1) := by
      unfold deliverMemory; rw [hvals, htr]
      simp [offsetPut, bumpMem, SignalOp.apply, hperNode]
    have hdmCell : ∀ q, (deliverMemory w s.toMachine o ⟨.word (metaSigCell d s0 1), .add, 1, .shmem .release⟩ 0).cell q =
        if q = metaSigCell d s0 1 then .of .nat 1
        else if q = recvOffsetsCell l d s0 then .of .nat (p.perNodeOffset s0 d)
        else s.mem.cell q := by
      intro q; rw [hdm]
      by_cases h1 : q = metaSigCell d s0 1
      · subst h1; rw [w.read_same, if_pos rfl]
      · rw [if_neg h1, w.read_other _ _ _ _ h1]
        by_cases h2 : q = recvOffsetsCell l d s0
        · subst h2; rw [w.read_same, if_pos rfl]
        · rw [if_neg h2, w.read_other _ _ _ _ h2]
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, offsetPut, peBar, hpeEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, offsetPut, gridBar, hgrEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]; simp [Event.bump?, offsetPut, g'],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]; simp [Event.bump?, offsetPut, g'],
      ?_, ?_, ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      ?_, ?_,
      fun s' d' => by rw [hdmCell, if_neg (by simp [inSplitsCell, metaSigCell]), if_neg (by simp [inSplitsCell, recvOffsetsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmCell, if_neg (by simp [inputCell, metaSigCell]), if_neg (by simp [inputCell, recvOffsetsCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [perNodeOffCell, metaSigCell]), if_neg (by simp [perNodeOffCell, recvOffsetsCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmCell, if_neg (by simp [inOffCell, metaSigCell]), if_neg (by simp [inOffCell, recvOffsetsCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmCell]; simp only [recvSplitsCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("recv_splits" : RegionName) ≠ "meta_signal" by decide,
          show ("recv_splits" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmCell]
        by_cases heq : l' = l ∧ d' = d ∧ s' = s0
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [recvOffsetsCell, metaSigCell]
        · have hneT : TxTag.offset l' s' d' ≠ .offset l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          have hneR : recvOffsetsCell l' d' s' ≠ recvOffsetsCell l d s0 := fun h => heq (by obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h; exact ⟨rfl, rfl, rfl⟩)
          rw [if_neg (by simp [recvOffsetsCell, metaSigCell]), if_neg hneR]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outSplitsCell, metaSigCell]), if_neg (by simp [outSplitsCell, recvOffsetsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmCell, if_neg (by simp [outOffCell, metaSigCell]), if_neg (by simp [outOffCell, recvOffsetsCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.relayDataCell, relayCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("transfer_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("transfer_buffer" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmCell]; simp only [Params.recvDataCell, recvCell, metaSigCell, recvOffsetsCell, Addr.mk.injEq,
          show ("fwd_buffer" : RegionName) ≠ "meta_signal" by decide,
          show ("fwd_buffer" : RegionName) ≠ "recv_offsets" by decide, and_false, false_and, ↓reduceIte]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .offset l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmCell, if_neg (by simp [Params.outputDataCell, outputCell, metaSigCell]), if_neg (by simp [Params.outputDataCell, outputCell, recvOffsetsCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmCell, if_neg (fun heq => hq (Or.inr (Or.inr (Or.inl ⟨d, idx12, by rw [hsc]; exact heq⟩)))),
          if_neg (fun heq => hq (Or.inr (Or.inl ⟨l, htagK, d, s0, Or.inr heq⟩)))]
        exact inv.memFrame q hq⟩
    · intro d' s' k'
      by_cases heq : d' = d ∧ s' = s0 ∧ k' = 1
      · rcases heq with ⟨rfl, rfl, rfl⟩
        have hlK : l < K := htagK
        simp only [g', metaTag, and_self, ↓reduceIte]
        refine ⟨by omega, fun l' hl' => ?_⟩
        by_cases hll : l' = l
        · subst hll; simp [hcntEq]
        · rw [Function.update_of_ne (by intro h; cases h; exact hll rfl)]
          have h0 := (inv.metaDelivEq d' s' 1).2 l' hl'
          simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at h0 ⊢
          rw [h0, hcntEq]; omega
      · simp only [g', heq, ↓reduceIte]
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .offset l s0 d := by
          unfold metaTag; split_ifs with hk0
          · intro h; cases h
          · intro h; cases h; apply heq; refine ⟨rfl, rfl, ?_⟩; fin_cases k' <;> simp at hk0 ⊢
        rw [Function.update_of_ne hne]; exact (inv.metaDelivEq d' s' k').2 l' hl'
    · intro r'; simpa [g', pushDelivSum] using inv.pushDelivEq r'
    · intro r'; simpa [g', fwdDelivSum] using inv.fwdDelivEq r'
    · intro r' idx
      have hwrUpd : sigWriteCnt59 g' r' idx = sigWriteCnt59 g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt59
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 1 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hwrUpd]; by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩; simp only [g', and_self, ↓reduceIte]; rw [hzEq, hwr0]; omega
      · rw [if_neg heq, Nat.add_zero]; exact inv.sigLockstep r' idx
    · intro r' idx
      have hwrUpd : sigWriteCnt59 g' r' idx = sigWriteCnt59 g r' idx + (if r' = d ∧ idx = idx12 then 1 else 0) := by
        unfold sigWriteCnt59
        by_cases c8 : idx.val < 8
        · rw [dif_pos c8, dif_pos c8]; dsimp only [g']
          by_cases heq : r' = d ∧ idx = idx12
          · rcases heq with ⟨rfl, rfl⟩
            have h1 : idx12.val / 2 = s0.val := by dsimp only [idx12]; omega
            have h2 : idx12.val % 2 = 1 := by dsimp only [idx12]; omega
            simp [h1, h2]
          · rw [if_neg heq, Nat.add_zero, if_neg (by
              rintro ⟨rfl, hs', hk'⟩; apply heq; refine ⟨rfl, Fin.ext ?_⟩
              have h1 := congrArg Fin.val hs'; have h2 := congrArg Fin.val hk'; simp [idx12] at h1 h2 ⊢; omega)]
            rfl
        · rw [dif_neg c8, dif_neg c8]
          have hne : ¬ (r' = d ∧ idx = idx12) := by rintro ⟨_, rfl⟩; have := s0.isLt; dsimp only [idx12] at c8; omega
          rw [if_neg hne, Nat.add_zero]
      rw [hdmCell, hwrUpd]
      by_cases heq : r' = d ∧ idx = idx12
      · rcases heq with ⟨rfl, rfl⟩
        rw [hsc]; simp [g', hzEq, hwr0]
      · have hne : sigCellOf r' idx ≠ metaSigCell d s0 1 := by
          rw [← hsc]; exact fun h => heq (sigCellOf_inj h)
        have hne2 : sigCellOf r' idx ≠ recvOffsetsCell l d s0 := by
          intro h; have := congrArg Addr.region h; unfold sigCellOf at this
          split_ifs at this <;> simp [metaSigCell, relaySigCell, fwdSigCell, recvOffsetsCell] at this
        rw [if_neg hne, if_neg hne2, if_neg heq, Nat.add_zero]; exact inv.memSig r' idx
  | data l s0 d =>
    simp only [TxTag.transfer, dataPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    have hndDst : ((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).Nodup := by
      rw [List.nodup_map_iff_inj_on List.nodup_range]
      intro k₁ hk₁ k₂ hk₂ heq
      rw [List.mem_range] at hk₁ hk₂
      have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk₁ | succ _ => omega
      exact (p.relayDataCell_inj hfits hH hk₁ hk₂ heq).2.2.2
    have hdm : deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old =
        (((List.range (p.count s0 d * p.H)).map (p.relayDataCell l s0 d)).zip
          ((List.range (p.count s0 d * p.H)).map (fun k => init.cell (p.sendDataCell s0 d k)))).foldl
          (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) s.mem := by
      unfold deliverMemory; rw [hvals, htr]
      simp only [dataPut, Option.getD_none, bumpMem, List.map_map]
      congr 2; exact List.map_congr_left fun k _ => inv.memInput s0 _
    have hdmOther : ∀ q, (∀ k < p.count s0 d * p.H, q ≠ p.relayDataCell l s0 d k) →
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hne; rw [hdm]
      apply foldl_put_other w _ s.mem
      intro pair hp
      obtain ⟨k, hk, rfl⟩ := zip_map_mem_elim _ _ _ hp
      exact (hne k (List.mem_range.mp hk)).symm
    have hdmAt : ∀ k < p.count s0 d * p.H,
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell (p.relayDataCell l s0 d k) =
          init.cell (p.sendDataCell s0 d k) := by
      intro k hk; rw [hdm]
      exact foldl_put_mem_nodup w _ s.mem (by rw [zip_map_fst]; exact hndDst)
        (zip_map_mem _ _ _ (List.mem_range.mpr hk))
    have hdmNonRel : ∀ q, q.region ≠ ("transfer_buffer" : RegionName) →
        (deliverMemory w s.toMachine o ⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q :=
      fun q hreg => hdmOther q (fun k _ heq => hreg (by rw [heq]; rfl))
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, dataPut, peBar, hpeEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, dataPut, gridBar, hgrEq],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]
        by_cases hr' : r' = s0
        · subst hr'; simp [g', Event.bump?, dataPut, SignalOp.apply]
        · have hne : pushCta s0 ≠ pushCta r' := fun h => hr' (pushCta_inj h).symm
          simp [g', Function.update_of_ne hr', Event.bump?, dataPut, hne],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]
        simp [g', Event.bump?, dataPut, Ne.symm (metaCta_ne_pushCta r' s0)],
      fun d' s' k' => by
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .data l s0 d := by unfold metaTag; split_ifs <;> simp
        simpa [g', Function.update_of_ne hne] using (inv.metaDelivEq d' s' k').2 l' hl',
      ?_,
      fun r' => by simpa [g', fwdDelivSum] using inv.fwdDelivEq r',
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.sigLockstep,
      fun r' idx => by
        rw [hdmNonRel _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]
        exact inv.memSig r' idx,
      fun s' d' => by rw [hdmNonRel _ (by simp [inSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmNonRel _ (by simp [inputCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmNonRel _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmNonRel _ (by simp [inOffCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmNonRel _ (by simp [recvSplitsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmNonRel _ (by simp [recvOffsetsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmNonRel _ (by simp [outSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmNonRel _ (by simp [outOffCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        by_cases heq : l' = l ∧ s' = s0 ∧ d' = d
        · rcases heq with ⟨rfl, rfl, rfl⟩; exact hdmAt k' hk'
        · have hneT : TxTag.data l' s' d' ≠ .data l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          rw [hdmOther _ (fun k'' hk'' hcell => by
            have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk' | succ _ => omega
            obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hk' hk'' hcell
            exact heq ⟨rfl, rfl, rfl⟩)]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        rw [hdmNonRel _ (by simp [Params.recvDataCell, recvCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.fwd l' s' d' ≠ .data l s0 d)] at hd
        exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmNonRel _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmOther q (fun k hk heq => hq (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, htagK, s0, d, k, hk, Or.inl heq⟩)))))]
        exact inv.memFrame q hq⟩
    · intro r'; by_cases hr' : r' = s0
      · subst hr'; simp only [g', Function.update_self, inv.pushDelivEq r', pushDelivSum]
        symm; apply list_sum_map_update (l := l) htagK
        · intro j _ hne
          simp [Function.update_of_ne (show TxTag.data j r' 0 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 1 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 2 ≠ .data l r' d by intro h; cases h; exact hne rfl),
            Function.update_of_ne (show TxTag.data j r' 3 ≠ .data l r' d by intro h; cases h; exact hne rfl)]
        · obtain rfl | rfl | rfl | rfl : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 := by fin_cases d <;> simp
          all_goals (simp [Function.update, htagNotDeliv, b2n]; try omega)
      · simp only [g', Function.update_of_ne hr', inv.pushDelivEq r', pushDelivSum]
        congr 1; exact List.map_congr_left fun j _ => by
          simp [Function.update_of_ne (show TxTag.data j r' 0 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 1 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 2 ≠ .data l s0 d by intro h; cases h; exact hr' rfl),
            Function.update_of_ne (show TxTag.data j r' 3 ≠ .data l s0 d by intro h; cases h; exact hr' rfl)]
  | fwd l s0 d =>
    simp only [TxTag.transfer, fwdPut, Option.some.injEq] at htr hbound
    rw [htr] at hbound; cases hbound
    set rl := relayOf s0 (nodeOf d)
    -- Prove Hop-1 `dataPut l s0 d` ALREADY delivered before `metaCta rl` initiated `fwdPut l s0 d`!
    have hdataDeliv : g.deliv (.data l s0 d) = true := by
      have hinit' : l * 59 + (if localRankOf d = 0 then 34 else 38) + (nodeOf s0).val < g.mEmit rl := by
        simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using htagInit
      have hrw : l * 59 + 32 + (nodeOf s0).val < g.mEmit rl := by
        rcases fin2_cases (localRankOf d) with hlr | hlr <;> simp [hlr] at hinit' <;> omega
      have hrlW := (inv.ordRelayWait l rl (nodeOf s0) hrw).1
      have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
      have hndEq : nodeOf rl = nodeOf d := by simp [rl, relayOf]
      rw [hsEq, hndEq] at hrlW
      rcases fin2_cases (nodeOf d) with hnd | hnd
      · simp only [hnd, ↓reduceIte] at hrlW
        exact (inv.ordPushQuiet0 l s0 d hnd (by omega)).1
      · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hrlW
        exact (inv.ordPushQuiet1 l s0 d hnd (by omega)).1
    have hndDst : ((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).Nodup := by
      rw [List.nodup_map_iff_inj_on List.nodup_range]
      intro k₁ hk₁ k₂ hk₂ heq
      rw [List.mem_range] at hk₁ hk₂
      have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk₁ | succ _ => omega
      exact (p.recvDataCell_inj hfits hH hk₁ hk₂ heq).2.2.2
    have hdm : deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old =
        (((List.range (p.count s0 d * p.H)).map (p.recvDataCell l s0 d)).zip
          ((List.range (p.count s0 d * p.H)).map (fun k => init.cell (p.sendDataCell s0 d k)))).foldl
          (fun acc (pair : Addr × MemCell) => w.put acc pair.1 pair.2) s.mem := by
      unfold deliverMemory; rw [hvals, htr]
      simp only [fwdPut, Option.getD_none, bumpMem, List.map_map]
      congr 2; exact List.map_congr_left fun k hk => inv.memRelayData l s0 d k (List.mem_range.mp hk) hdataDeliv
    have hdmOther : ∀ q, (∀ k < p.count s0 d * p.H, q ≠ p.recvDataCell l s0 d k) →
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q := by
      intro q hne; rw [hdm]
      apply foldl_put_other w _ s.mem
      intro pair hp
      obtain ⟨k, hk, rfl⟩ := zip_map_mem_elim _ _ _ hp
      exact (hne k (List.mem_range.mp hk)).symm
    have hdmAt : ∀ k < p.count s0 d * p.H,
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell (p.recvDataCell l s0 d k) =
          init.cell (p.sendDataCell s0 d k) := by
      intro k hk; rw [hdm]
      exact foldl_put_mem_nodup w _ s.mem (by rw [zip_map_fst]; exact hndDst)
        (zip_map_mem _ _ _ (List.mem_range.mpr hk))
    have hdmNonRecv : ∀ q, q.region ≠ ("fwd_buffer" : RegionName) →
        (deliverMemory w s.toMachine o ⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩ old).cell q = s.mem.cell q :=
      fun q hreg => hdmOther q (fun k _ heq => hreg (by rw [heq]; rfl))
    refine ⟨g', inv.mBounds, inv.pBounds, inv.pcMeta, inv.pcPush, inv.pcNone,
      fun r' k' hk' => by
        rw [hmSegEq] at hk'; rw [hmSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (metaRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hmEmitEq] at hk'; rw [hmEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.mEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      fun r' k' hk' => by
        rw [hpSegEq] at hk'; rw [hpSegIdxEq]
        obtain ⟨hidx, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'
        refine ⟨by simp; omega, R, W, by rw [hist_getElem?_append_left hidx, hat], ?_⟩
        rcases hRW with ⟨hkLt, rfl, rfl⟩ | hEnd
        · exact Or.inl ⟨hkLt, (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).1,
            (pushRepStep_seg_reads_writes_const p r' _ _ s.mem _).2⟩
        · exact Or.inr hEnd,
      fun r' k' hk' => by rw [hpEmitEq] at hk'; rw [hpEmitIdxEq]; obtain ⟨hidx, hat⟩ := inv.pEmitAt r' k' hk'; exact ⟨by simp; omega, by rw [hist_getElem?_append_left hidx, hat]⟩,
      hdelivAt', inv.mMono, inv.pMono, hhistEx', hpAll', hpTag', hpNd',
      by rw [htrApp, counter_value_append_one, inv.cntPeBar, htr]; simp [Event.bump?, fwdPut, peBar, hpeEq],
      fun r' => by rw [htrApp, counter_value_append_one, inv.cntGridBar r', htr]; simp [Event.bump?, fwdPut, gridBar, hgrEq],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntPushDeliv r', htr]
        simp [g', Event.bump?, fwdPut, metaCta_ne_pushCta rl r'],
      fun r' => by
        rw [htrApp, counter_value_append_one, inv.cntFwdDeliv r', htr]
        by_cases hr' : r' = rl
        · subst hr'; simp [g', Event.bump?, fwdPut, SignalOp.apply, rl]
        · have hne : metaCta rl ≠ metaCta r' := fun h => hr' (metaCta_inj h).symm
          simp [g', Function.update_of_ne hr', Event.bump?, fwdPut, hne, rl],
      fun d' s' k' => by
        refine ⟨(inv.metaDelivEq d' s' k').1, fun l' hl' => ?_⟩
        have hne : metaTag l' s' d' k' ≠ .fwd l s0 d := by unfold metaTag; split_ifs <;> simp
        simpa [g', Function.update_of_ne hne] using (inv.metaDelivEq d' s' k').2 l' hl',
      fun r' => by simpa [g', pushDelivSum] using inv.pushDelivEq r',
      ?_,
      inv.ordPeOpen, inv.ordPeClose,
      inv.ordGr1M, inv.ordGr1P, inv.ordGr2M, inv.ordGr2P, inv.ordGr3M, inv.ordGr3P,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet0 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' s' d' hnd hlt => by obtain ⟨hd, hi⟩ := inv.ordPushQuiet1 l' s' d' hnd hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordRelayWait,
      fun l' rl' sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet0 l' rl' sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      fun l' rl' sn hlt => by obtain ⟨hd, hi⟩ := inv.ordFwdQuiet1 l' rl' sn hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.ordFwdWait, inv.ordPushFwdWait,
      fun l' d' s' k' hlt => by obtain ⟨hd, hi⟩ := inv.ordPushMetaWait l' d' s' k' hlt; obtain ⟨hd', hi'⟩ := hdelivOld _ hd; exact ⟨hd', hi'.symm ▸ hi⟩,
      inv.sigLockstep,
      fun r' idx => by
        rw [hdmNonRecv _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]
        exact inv.memSig r' idx,
      fun s' d' => by rw [hdmNonRecv _ (by simp [inSplitsCell])]; exact inv.memInSplits s' d',
      fun s' idx => by rw [hdmNonRecv _ (by simp [inputCell])]; exact inv.memInput s' idx,
      fun r' d' h => by rw [hdmNonRecv _ (by simp [perNodeOffCell])]; exact inv.memPerNodeOff r' d' h,
      fun r' d' h => by rw [hdmNonRecv _ (by simp [inOffCell])]; exact inv.memInOff r' d' h,
      fun l' d' s' hd => by
        rw [hdmNonRecv _ (by simp [recvSplitsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.split l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRecvSplits l' d' s' hd,
      fun l' d' s' hd => by
        rw [hdmNonRecv _ (by simp [recvOffsetsCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.offset l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRecvOffsets l' d' s' hd,
      fun d' s' h => by rw [hdmNonRecv _ (by simp [outSplitsCell])]; exact inv.memOutSplits d' s' h,
      fun d' s' h => by rw [hdmNonRecv _ (by simp [outOffCell])]; exact inv.memOutOff d' s' h,
      fun l' s' d' k' hk' hd => by
        rw [hdmNonRecv _ (by simp [Params.relayDataCell, relayCell])]
        simp only [g', Function.update_of_ne (by simp : TxTag.data l' s' d' ≠ .fwd l s0 d)] at hd
        exact inv.memRelayData l' s' d' k' hk' hd,
      fun l' s' d' k' hk' hd => by
        by_cases heq : l' = l ∧ s' = s0 ∧ d' = d
        · rcases heq with ⟨rfl, rfl, rfl⟩; exact hdmAt k' hk'
        · have hneT : TxTag.fwd l' s' d' ≠ .fwd l s0 d := fun h => heq (by cases h; exact ⟨rfl, rfl, rfl⟩)
          rw [hdmOther _ (fun k'' hk'' hcell => by
            have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hk' | succ _ => omega
            obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hk' hk'' hcell
            exact heq ⟨rfl, rfl, rfl⟩)]
          simp only [g', Function.update_of_ne hneT] at hd
          exact inv.memRecvData l' s' d' k' hk' hd,
      fun s' d' k' hk' h => by rw [hdmNonRecv _ (by simp [Params.outputDataCell, outputCell])]; exact inv.memOutputData s' d' k' hk' h,
      fun q hq => by
        rw [hdmOther q (fun k hk heq => hq (Or.inr (Or.inr (Or.inr (Or.inl ⟨l, htagK, s0, d, k, hk, Or.inr heq⟩)))))]
        exact inv.memFrame q hq⟩
    · intro r'; by_cases hr' : r' = rl
      · subst hr'; simp only [g', fwdDelivSum]
        rw [show relayOf s0 (nodeOf d) = rl from rfl, Function.update_self, inv.fwdDelivEq rl]
        symm; apply list_sum_map_update (l := l) htagK
        · intro j _ hne
          have hne00 : TxTag.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 0) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne10 : TxTag.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 0) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne01 : TxTag.fwd j (rankOf 0 (localRankOf rl)) (rankOf (nodeOf rl) 1) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          have hne11 : TxTag.fwd j (rankOf 1 (localRankOf rl)) (rankOf (nodeOf rl) 1) ≠ .fwd l s0 d := fun h => hne (TxTag.fwd.inj h).1
          rw [Function.update_of_ne hne00, Function.update_of_ne hne10, Function.update_of_ne hne01, Function.update_of_ne hne11]
        · have hpair : (s0 = rankOf 0 (localRankOf rl) ∨ s0 = rankOf 1 (localRankOf rl)) ∧
              (d = rankOf (nodeOf rl) 0 ∨ d = rankOf (nodeOf rl) 1) := by
            constructor
            · rcases fin2_cases (nodeOf s0) with h | h
              · left; rw [← h]; simp [rl, relayOf]
              · right; rw [← h]; simp [rl, relayOf]
            · rcases fin2_cases (localRankOf d) with h | h
              · left; rw [← h]; simp [rl, relayOf]
              · right; rw [← h]; simp [rl, relayOf]
          have hneS : rankOf 0 (localRankOf rl) ≠ rankOf 1 (localRankOf rl) := fun h => by have := (rankOf_inj h).1; cases this
          have hneD : rankOf (nodeOf rl) 0 ≠ rankOf (nodeOf rl) 1 := fun h => by have := (rankOf_inj h).2; cases this
          rcases hpair with ⟨hs | hs, hd | hd⟩
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
          · have hnd := htagNotDeliv; rw [hs, hd] at hnd ⊢
            simp [Function.update, hnd, b2n, hneS, hneD, hneS.symm, hneD.symm]; try omega
      · simp only [g']
        rw [Function.update_of_ne (show r' ≠ relayOf s0 (nodeOf d) from hr'), inv.fwdDelivEq r']
        unfold fwdDelivSum; dsimp only
        congr 1; apply List.map_congr_left; intro j _; dsimp only
        have hne : ∀ sn dLr : Fin 2, TxTag.fwd j (rankOf sn (localRankOf r')) (rankOf (nodeOf r') dLr) ≠ .fwd l s0 d := by
          intro sn dLr h; cases h; apply hr'
          simp [rl, relayOf]
        rw [Function.update_of_ne (hne 0 0), Function.update_of_ne (hne 1 0),
          Function.update_of_ne (hne 0 1), Function.update_of_ne (hne 1 1)]

private theorem fwdInv_run (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w) ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched f) :
    ∃ g, FwdNoIntraInv K reach p w init g f := by
  suffices h : ∀ {s t : Config Nat} {cs},
      Run (multiForwardingNoIntraBarLaunch K reach p w) s cs t →
      (∃ g, FwdNoIntraInv K reach p w init g s) →
      ∃ g', FwdNoIntraInv K reach p w init g' t from
    h run ⟨Ghost.init, fwdInv_init K reach p w hinit⟩
  intro s t cs r
  induction r with
  | nil => exact id
  | @cons s m u c cs stp _ ih =>
    rintro ⟨g, inv⟩
    apply ih
    cases stp with
    | segment atPC hcode _ _ hrun => exact fwdInv_step_segment inv atPC hcode hrun rfl
    | fire atPC _ events => exact fwdInv_step_fire inv atPC events rfl
    | deliver hout hbound hcnt _ _ _ _ => exact fwdInv_step_deliver hfits inv hout hbound hcnt rfl

/-! ## 8. C8 Signal Reuse, P8 Agreement, HB Builders & Zero-`CountingEdge` DRF (`.ownRank` & arbitrary `reach`) -/

private theorem occ_access_segment {a R W p k m}
    (h : (Occurrence.segment a R W).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ R) ∨ (k = .store ∧ m = .plain ∧ p ∈ W) := by
  cases k <;> cases m <;> simp [Occurrence.access] at h <;> simp [h]

private theorem hb_po {K reach p w} {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) h q i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

private theorem hb_init_deliv {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {tag : TxTag} (hd : g.deliv tag = true) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q ((tagInitIdx59 g) tag) (g.delivIdx tag) := by
  obtain ⟨_, hti, _, hlt, hdel⟩ := inv.delivAt tag hd
  have hinitAt : s.history[(tagInitIdx59 g) tag]? =
      some (.issued tag.owner ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩) := by
    cases hm : tag.isMeta with
    | true =>
      have hltM : (txInitStep59 tag) < g.mEmit tag.rank := by
        simpa [tagInit59, hm] using hti
      obtain ⟨_, hat⟩ := inv.mEmitAt tag.rank (txInitStep59 tag) hltM
      have hdiv := (txInitStep59_div_mod tag).1 hm
      have hst : (metaNoIntraRepStep p tag.rank ((txInitStep59 tag) / 59) ⟨(txInitStep59 tag) % 59, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩ := by
        rw [hdiv]; exact (txInitStep59_step_emit p tag).1 hm
      simpa [tagInitIdx59, hm, TxTag.owner, hst] using hat
    | false =>
      have hltP : (txInitStep59 tag) < g.pEmit tag.rank := by
        simpa [tagInit59, hm] using hti
      obtain ⟨_, hat⟩ := inv.pEmitAt tag.rank (txInitStep59 tag) hltP
      have hdiv := (txInitStep59_div_mod tag).2 hm
      have hst : (pushRepStep p tag.rank ((txInitStep59 tag) / 27) ⟨(txInitStep59 tag) % 27, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨tag.owner, .initiate (tag.transfer p), .noValue⟩ := by
        rw [hdiv]; exact (txInitStep59_step_emit p tag).2 hm
      simpa [tagInitIdx59, hm, TxTag.owner, hst] using hat
  exact .single ⟨_, _, hinitAt, hdel, hlt,
    Or.inr (Or.inr (Or.inl ⟨tag.owner, tag.transfer p, rfl, rfl⟩))⟩

private theorem mEmitIdx_lt_of_lt {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    g.mEmitIdx r k₁ < g.mEmitIdx r k₂ :=
  mEmitIdx_mono inv hlt hb

private theorem pEmitIdx_lt_of_lt {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    g.pEmitIdx r k₁ < g.pEmitIdx r k₂ :=
  pEmitIdx_mono inv hlt hb

private theorem hb_po_meta_emits {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mEmit r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.mEmitIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact hb_po hat1 hat2 (mEmitIdx_lt_of_lt inv hlt hb) rfl rfl

private theorem hb_po_push_emits {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pEmit r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.pEmitIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (Nat.lt_trans hlt hb)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact hb_po hat1 hat2 (pEmitIdx_lt_of_lt inv hlt hb) rfl rfl

private theorem hb_po_meta_seg_emit {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.mEmit r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.mSegIdx r k₁) (g.mEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.mSegAt r k₁ (by have := (inv.mBounds r).1; omega)
  obtain ⟨_, hat2⟩ := inv.mEmitAt r k₂ hb
  exact hb_po hat1 hat2 (mSegIdx_lt_mEmitIdx inv hle hb) rfl rfl

private theorem hb_po_meta_emit_seg {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.mSeg r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.mEmitIdx r k₁) (g.mSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.mEmitAt r k₁ (by have := (inv.mBounds r).2.1; omega)
  obtain ⟨_, _, _, hat2, _⟩ := inv.mSegAt r k₂ hb
  exact hb_po hat1 hat2 (mEmitIdx_lt_mSegIdx inv hlt hb) rfl rfl

private theorem hb_po_push_seg_emit {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) (hb : k₂ < g.pEmit r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.pSegIdx r k₁) (g.pEmitIdx r k₂) := by
  obtain ⟨_, _, _, hat1, _⟩ := inv.pSegAt r k₁ (by have := (inv.pBounds r).1; omega)
  obtain ⟨_, hat2⟩ := inv.pEmitAt r k₂ hb
  exact hb_po hat1 hat2 (pSegIdx_lt_pEmitIdx inv hle hb) rfl rfl

private theorem hb_po_push_emit_seg {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) {r : Fin 4} {k₁ k₂ : Nat} (hlt : k₁ < k₂) (hb : k₂ < g.pSeg r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.pEmitIdx r k₁) (g.pSegIdx r k₂) := by
  obtain ⟨_, hat1⟩ := inv.pEmitAt r k₁ (by have := (inv.pBounds r).2.1; omega)
  obtain ⟨_, _, _, hat2, _⟩ := inv.pSegAt r k₂ hb
  exact hb_po hat1 hat2 (pEmitIdx_lt_pSegIdx inv hlt hb) rfl rfl

/-! ### Generic `countP` helpers for multi-launch `RoundEdge`s -/

private theorem countP_filterMap_take_eq (h : History) (n : Nat) (P : Agent × Event → Bool)
    (hn : n ≤ h.length) :
    ((h.take n).filterMap Occurrence.event?).countP P =
      (List.range n).countP (fun idx =>
        match h[idx]? >>= Occurrence.event? with
        | some ae => P ae
        | none => false) := by
  induction n with
  | zero => simp
  | succ k ih =>
    have hlt : k < h.length := by omega
    have htake : h.take (k + 1) = h.take k ++ [h[k]] := by
      rw [List.take_add_one, List.getElem?_eq_getElem hlt]; simp
    rw [htake, List.filterMap_append, List.countP_append, ih (by omega),
      List.range_succ, List.countP_append]
    congr 1
    simp only [List.countP_cons, List.countP_nil, List.getElem?_eq_getElem hlt, Option.bind_some]
    cases he : (h[k]).event? with
    | none => simp [List.filterMap_cons, he]
    | some ae => simp [List.filterMap_cons, he]

private theorem pairwise_lt_sublist_of_mem : ∀ {L₁ L₂ : List Nat},
    L₁.Pairwise (· < ·) → L₂.Pairwise (· < ·) → (∀ x ∈ L₁, x ∈ L₂) → L₁.Sublist L₂
  | [], _, _, _, _ => List.nil_sublist _
  | a :: as, [], _, _, hsub => absurd (hsub a (by simp)) (by simp)
  | a :: as, b :: bs, hp1, hp2, hsub => by
    rw [List.pairwise_cons] at hp1 hp2
    have haMem : a ∈ b :: bs := hsub a (by simp)
    rcases List.mem_cons.mp haMem with rfl | haBs
    · exact .cons₂ _ (pairwise_lt_sublist_of_mem hp1.2 hp2.2 fun x hx => by
        rcases List.mem_cons.mp (hsub x (by simp [hx])) with hxa | hxBs
        · subst hxa; exact absurd (hp1.1 x hx) (Nat.lt_irrefl _)
        · exact hxBs)
    · have hba : b < a := hp2.1 a haBs
      exact .cons _ (pairwise_lt_sublist_of_mem (List.pairwise_cons.mpr hp1) hp2.2 fun x hx => by
        rcases List.mem_cons.mp (hsub x hx) with hxb | hxBs
        · rcases List.mem_cons.mp hx with hxa | hxin
          · subst hxb; subst hxa; exact absurd hba (Nat.lt_irrefl _)
          · subst hxb; exact absurd (Nat.lt_trans hba (hp1.1 x hxin)) (Nat.lt_irrefl _)
        · exact hxBs)

private theorem pairwise_lt_eq_of_iff {L₁ L₂ : List Nat}
    (hp1 : L₁.Pairwise (· < ·)) (hp2 : L₂.Pairwise (· < ·))
    (hiff : ∀ x, x ∈ L₁ ↔ x ∈ L₂) : L₁ = L₂ := by
  have h12 := pairwise_lt_sublist_of_mem hp1 hp2 fun x hx => (hiff x).mp hx
  have h21 := pairwise_lt_sublist_of_mem hp2 hp1 fun x hx => (hiff x).mpr hx
  exact h12.eq_of_length (Nat.le_antisymm h12.length_le h21.length_le)

private theorem pairwise_range (n : Nat) : (List.range n).Pairwise (· < ·) := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.pairwise_append]
    exact ⟨ih, List.pairwise_singleton _ _, fun a ha b hb => by simp at ha hb; omega⟩

private theorem countP_range_ge_of_inc {n : Nat} {P : Nat → Bool} (L : List Nat)
    (hp : L.Pairwise (· < ·)) (hmem : ∀ x ∈ L, x < n ∧ P x = true) :
    L.length ≤ (List.range n).countP P := by
  rw [List.countP_eq_length_filter]
  have hsub : L.Sublist ((List.range n).filter P) :=
    pairwise_lt_sublist_of_mem hp ((pairwise_range n).filter P) fun x hx => by
      obtain ⟨hlt, hp'⟩ := hmem x hx
      simp [List.mem_filter, List.mem_range, hlt, hp']
  exact hsub.length_le

private theorem countP_range_eq_of_inc {n : Nat} {P : Nat → Bool} (L : List Nat)
    (hp : L.Pairwise (· < ·))
    (hiff : ∀ x, x ∈ L ↔ x < n ∧ P x = true) :
    (List.range n).countP P = L.length := by
  rw [List.countP_eq_length_filter]
  have heq : L = (List.range n).filter P :=
    pairwise_lt_eq_of_iff hp ((pairwise_range n).filter P) fun x => by
      simp [List.mem_filter, List.mem_range, hiff x]
  rw [← heq]

private theorem pairwise_map_lt {n : Nat} {f : Nat → Nat}
    (hmono : ∀ i j, i < j → j < n → f i < f j) :
    ((List.range n).map f).Pairwise (· < ·) := by
  rw [List.pairwise_map]
  exact (pairwise_range n).imp_of_mem fun {i j} _ hj hlt =>
    hmono i j hlt (List.mem_range.mp hj)

private theorem mem_iff_exists_getElem? {α : Type _} {xs : List α} {x : α} (hx : x ∈ xs) :
    ∃ idx < xs.length, xs[idx]? = some x := by
  obtain ⟨idx, hlt, rfl⟩ := List.mem_iff_getElem.mp hx
  exact ⟨idx, hlt, List.getElem?_eq_getElem hlt⟩

/-! ### `gridBar r` `RoundEdge` across all `K` launches and all 3 rounds (`.atomic .gpu`, same rank) -/

private def gridMetaStep (j : Nat) : Nat :=
  (j / 3) * 59 + match j % 3 with | 0 => 14 | 1 => 42 | _ => 55

private def gridPushStep (j : Nat) : Nat :=
  (j / 3) * 27 + match j % 3 with | 0 => 0 | 1 => 12 | _ => 25

private theorem gridMetaStep_strictMono {i j : Nat} (h : i < j) :
    gridMetaStep i < gridMetaStep j := by
  unfold gridMetaStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem gridPushStep_strictMono {i j : Nat} (h : i < j) :
    gridPushStep i < gridPushStep j := by
  unfold gridPushStep
  have h1 : i % 3 = 0 ∨ i % 3 = 1 ∨ i % 3 = 2 := by omega
  have h2 : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases h1 with hi | hi | hi <;> rcases h2 with hj | hj | hj <;> simp [hi, hj] <;> omega

private theorem gridMetaStep_le_of_le {i j : Nat} (h : i ≤ j) : gridMetaStep i ≤ gridMetaStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (gridMetaStep_strictMono hlt)

private theorem gridPushStep_le_of_le {i j : Nat} (h : i ≤ j) : gridPushStep i ≤ gridPushStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (gridPushStep_strictMono hlt)

private theorem gridMetaStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (metaNoIntraRepStep p r (gridMetaStep j / 59) ⟨gridMetaStep j % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold gridMetaStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 59 + 14) % 59 = 14 := by omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 59 + 42) % 59 = 42 := by omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 59 + 55) % 59 = 55 := by omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, hmod]

private theorem gridPushStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (pushRepStep p r (gridPushStep j / 27) ⟨gridPushStep j % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ := by
  unfold gridPushStep
  have hm : j % 3 = 0 ∨ j % 3 = 1 ∨ j % 3 = 2 := by omega
  rcases hm with h | h | h <;> simp only [h]
  · have hmod : ((j / 3) * 27 + 0) % 27 = 0 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 27 + 12) % 27 = 12 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]
  · have hmod : ((j / 3) * 27 + 25) % 27 = 25 := by omega
    simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, hmod]

private theorem gridBar_bumps_classify {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s) (r : Fin 4)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = gridBar r) :
    (ae = (metaCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, gridMetaStep j < g.mEmit r ∧ i = g.mEmitIdx r (gridMetaStep j)) ∨
    (ae = (pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) ∧
      ∃ j, gridPushStep j < g.pEmit r ∧ i = g.pEmitIdx r (gridPushStep j)) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := metaCoreStep_bar_bump false .repaired p r' (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hne, _⟩ | ⟨hrEq, rfl, h14 | h44 | h57⟩
    · exact absurd hne (peBar_ne_gridBar r).symm
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm14 : k % 59 = 14 := h14
      have hj : gridMetaStep (3 * (k / 59) + 0) = k := by unfold gridMetaStep; simp; omega
      have hev := gridMetaStep_emit p r' (3 * (k / 59) + 0); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 59) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm44 : k % 59 = 42 := h44
      have hj : gridMetaStep (3 * (k / 59) + 1) = k := by
        unfold gridMetaStep
        have h1 : (3 * (k / 59) + 1) / 3 = k / 59 := by omega
        have h2 : (3 * (k / 59) + 1) % 3 = 1 := by omega
        simp [h1, h2]; omega
      have hev := gridMetaStep_emit p r' (3 * (k / 59) + 1); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 59) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm57 : k % 59 = 55 := h57
      have hj : gridMetaStep (3 * (k / 59) + 2) = k := by
        unfold gridMetaStep
        have h1 : (3 * (k / 59) + 2) / 3 = k / 59 := by omega
        have h2 : (3 * (k / 59) + 2) % 3 = 2 := by omega
        simp [h1, h2]; omega
      have hev := gridMetaStep_emit p r' (3 * (k / 59) + 2); rw [hj] at hev
      exact Or.inl ⟨by rw [hev], 3 * (k / 59) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := pushFlagStep_bar_bump .repaired p r' (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
      (c := gridBar r) (by simp [gridBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨hrEq, rfl, h0 | h12 | h25⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm0 : k % 27 = 0 := h0
      have hj : gridPushStep (3 * (k / 27) + 0) = k := by unfold gridPushStep; simp; omega
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 0); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 0, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm12 : k % 27 = 12 := h12
      have hj : gridPushStep (3 * (k / 27) + 1) = k := by
        unfold gridPushStep
        have h1 : (3 * (k / 27) + 1) / 3 = k / 27 := by omega
        have h2 : (3 * (k / 27) + 1) % 3 = 1 := by omega
        simp [h1, h2]; omega
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 1); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · have hr' : r' = r := (gridBar_inj hrEq).symm; subst hr'
      have hm25 : k % 27 = 25 := h25
      have hj : gridPushStep (3 * (k / 27) + 2) = k := by
        unfold gridPushStep
        have h1 : (3 * (k / 27) + 2) / 3 = k / 27 := by omega
        have h2 : (3 * (k / 27) + 2) % 3 = 2 := by omega
        simp [h1, h2]; omega
      have hev := gridPushStep_emit p r' (3 * (k / 27) + 2); rw [hj] at hev
      exact Or.inr ⟨by rw [hev], 3 * (k / 27) + 2, by rw [hj]; exact hk, by rw [hj]⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [gridBar] at hbc)

private theorem hb_gridBar_m2p {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 27 + (match rd.val with | 0 => 1 | 1 => 13 | _ => 26) < g.pEmit r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q
      (g.mEmitIdx r (gridMetaStep (3 * l + rd.val)))
      (g.pEmitIdx r (l * 27 + match rd.val with | 0 => 1 | 1 => 13 | _ => 26)) := by
  let k := 3 * l + rd.val + 1
  let mStep := gridMetaStep (3 * l + rd.val)
  let pStep := gridPushStep (3 * l + rd.val)
  let wStep := l * 27 + match rd.val with | 0 => 1 | 1 => 13 | _ => 26
  have hord : mStep < g.mEmit r ∧ g.mEmitIdx r mStep < g.pEmitIdx r wStep := by
    fin_cases rd
    · simpa [mStep, gridMetaStep, wStep] using inv.ordGr1P l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by omega
      have h2 : (3 * l + 1) % 3 = 1 := by omega
      simpa [mStep, gridMetaStep, h1, h2, wStep] using inv.ordGr2P l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by omega
      have h2 : (3 * l + 2) % 3 = 2 := by omega
      simpa [mStep, gridMetaStep, h1, h2, wStep] using inv.ordGr3P l r hwLt
  have hpStepLt : pStep < wStep := by
    fin_cases rd <;> (unfold pStep gridPushStep wStep; simp [show (3 * l + 1) / 3 = l by omega,
      show (3 * l + 1) % 3 = 1 by omega, show (3 * l + 2) / 3 = l by omega, show (3 * l + 2) % 3 = 2 by omega])
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r mStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.pEmitAt r wStep hwLt
  have hevI := gridMetaStep_emit p r (3 * l + rd.val)
  have hevJ : (pushRepStep p r (wStep / 27) ⟨wStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 27 + 1) / 27 = l := by omega
      have h2 : (l * 27 + 1) % 27 = 1 := by omega
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
    · have h1 : (l * 27 + 13) / 27 = l := by omega
      have h2 : (l * 27 + 13) % 27 = 13 := by omega
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
    · have h1 : (l * 27 + 26) / 27 = l := by omega
      have h2 : (l * 27 + 26) % 27 = 26 := by omega
      simp [wStep, k, h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridMetaStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      pEmitIdx_lt_of_lt inv (gridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hpStepLt hwLt))
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, metaCta r, pushCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    rfl, by omega, hord.2, by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.pEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwM
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep j ≤ mStep := gridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (gridMetaStep j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', gridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨_, j, hjLt, rfl⟩ | ⟨heq, _⟩
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono (show 3 * l + rd.val < j by omega)) hjLt
                change g.mEmitIdx r mStep < g.mEmitIdx r (gridMetaStep j) at this
                omega
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (Ne.symm (metaCta_ne_pushCta r r))
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep j ≤ mStep := gridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (gridMetaStep j) ≤ g.mEmitIdx r mStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', gridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : gridPushStep j < wStep := Nat.lt_of_le_of_lt hstepLe hpStepLt
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨pEmitIdx_lt_of_lt inv hstepLt hwLt, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

private theorem hb_gridBar_p2m {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (l : Nat) (rd : Fin 3)
    (hwLt : l * 59 + (match rd.val with | 0 => 15 | 1 => 43 | _ => 56) < g.mEmit r) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q
      (g.pEmitIdx r (gridPushStep (3 * l + rd.val)))
      (g.mEmitIdx r (l * 59 + match rd.val with | 0 => 15 | 1 => 43 | _ => 56)) := by
  let k := 3 * l + rd.val + 1
  let mStep := gridMetaStep (3 * l + rd.val)
  let pStep := gridPushStep (3 * l + rd.val)
  let wStep := l * 59 + match rd.val with | 0 => 15 | 1 => 43 | _ => 56
  have hord : pStep < g.pEmit r ∧ g.pEmitIdx r pStep < g.mEmitIdx r wStep := by
    fin_cases rd
    · simpa [pStep, gridPushStep, wStep] using inv.ordGr1M l r hwLt
    · have h1 : (3 * l + 1) / 3 = l := by omega
      have h2 : (3 * l + 1) % 3 = 1 := by omega
      simpa [pStep, gridPushStep, h1, h2, wStep] using inv.ordGr2M l r hwLt
    · have h1 : (3 * l + 2) / 3 = l := by omega
      have h2 : (3 * l + 2) % 3 = 2 := by omega
      simpa [pStep, gridPushStep, h1, h2, wStep] using inv.ordGr3M l r hwLt
  have hmStepLt : mStep < wStep := by
    fin_cases rd <;> (unfold mStep gridMetaStep wStep; simp [show (3 * l + 1) / 3 = l by omega,
      show (3 * l + 1) % 3 = 1 by omega, show (3 * l + 2) / 3 = l by omega, show (3 * l + 2) % 3 = 2 by omega])
  obtain ⟨hlti, hati⟩ := inv.pEmitAt r pStep hord.1
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r wStep hwLt
  have hevI := gridPushStep_emit p r (3 * l + rd.val)
  have hevJ : (metaNoIntraRepStep p r (wStep / 59) ⟨wStep % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .wait (gridBar r) .ge (k * 2) (.atomic .gpu .acquire), .noValue⟩ := by
    fin_cases rd
    · have h1 : (l * 59 + 15) / 59 = l := by omega
      have h2 : (l * 59 + 15) % 59 = 15 := by omega
      simp [wStep, k, h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep]
    · have h1 : (l * 59 + 43) / 59 = l := by omega
      have h2 : (l * 59 + 43) % 59 = 43 := by omega
      simp [wStep, k, h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep]
    · have h1 : (l * 59 + 56) / 59 = l := by omega
      have h2 : (l * 59 + 56) % 59 = 56 := by omega
      simp [wStep, k, h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep]
  have hpwM : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (gridMetaStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridMetaStep_le_of_le (Nat.lt_succ_iff.mp hj)) (Nat.lt_trans hmStepLt hwLt))
  have hpwP : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).Pairwise (· < ·) :=
    pairwise_map_lt fun i j hij hj =>
      pEmitIdx_lt_of_lt inv (gridPushStep_strictMono hij)
        (Nat.lt_of_le_of_lt (gridPushStep_le_of_le (Nat.lt_succ_iff.mp hj)) hord.1)
  refine .single ⟨_, _, hati, hatj, hord.2, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, pushCta r, metaCta r, .atomic .gpu .release, .atomic .gpu .acquire,
    gridRoster r, k, trivial, fwdNoIntraBarRoster_gridBar r, gridRoster_nodup r, by simp [gridRoster], by simp [gridRoster],
    rfl, by omega, hord.2, by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, rfl, rfl⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r wStep := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    rcases gridBar_bumps_classify inv r hgetH hae hb hbc with ⟨heq, _⟩ | ⟨heq, _⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
    · rw [heq]; exact ⟨by simp [gridRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ hpwP
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (gridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (pEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            rcases gridBar_bumps_classify inv r hget hev hP.2 rfl with ⟨heq, _⟩ | ⟨_, j, hjLt, rfl⟩
            · rw [heq] at hP; exact absurd hP.1 (metaCta_ne_pushCta r r)
            · have hjLe : j ≤ 3 * l + rd.val := by
                by_contra hgt
                have := pEmitIdx_lt_of_lt inv (gridPushStep_strictMono (show 3 * l + rd.val < j by omega)) hjLt
                change g.pEmitIdx r pStep < g.pEmitIdx r (gridPushStep j) at this
                omega
              exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      simp only [gridRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hwho with rfl | rfl
      · have hlen : ((List.range k).map (fun j => g.mEmitIdx r (gridMetaStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwM
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridMetaStep j ≤ mStep := gridMetaStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hstepLt : gridMetaStep j < wStep := Nat.lt_of_le_of_lt hstepLe hmStepLt
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (gridMetaStep j) (Nat.lt_trans hstepLt hwLt)
        refine ⟨mEmitIdx_lt_of_lt inv hstepLt hwLt, ?_⟩
        rw [hatj', gridMetaStep_emit]; simp [Occurrence.event?, Event.bump?]
      · have hlen : ((List.range k).map (fun j => g.pEmitIdx r (gridPushStep j))).length = k := by simp
        rw [← hlen]
        apply countP_range_ge_of_inc _ hpwP
        intro x hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : gridPushStep j ≤ pStep := gridPushStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.pEmitIdx r (gridPushStep j) ≤ g.pEmitIdx r pStep := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (pEmitIdx_lt_of_lt inv hlt' hord.1)
        obtain ⟨_, hatj'⟩ := inv.pEmitAt r (gridPushStep j) (Nat.lt_of_le_of_lt hstepLe hord.1)
        refine ⟨Nat.lt_of_le_of_lt hidxLe hord.2, ?_⟩
        rw [hatj', gridPushStep_emit]; simp [Occurrence.event?, Event.bump?]

/-! ### `peBar` `RoundEdge` & M6 `BarrierCompletionEdge` (strictly `.ownRank` for `inOffCell`) -/

private def peStep (j : Nat) : Nat :=
  (j / 2) * 59 + if j % 2 = 0 then 12 else 57

private theorem peStep_strictMono {i j : Nat} (h : i < j) : peStep i < peStep j := by
  unfold peStep; split_ifs <;> omega

private theorem peStep_le_of_le {i j : Nat} (h : i ≤ j) : peStep i ≤ peStep j := by
  rcases Nat.eq_or_lt_of_le h with rfl | hlt
  · exact Nat.le_refl _
  · exact Nat.le_of_lt (peStep_strictMono hlt)

private theorem peStep_emit (p : Params) (r : Fin 4) (j : Nat) :
    (metaNoIntraRepStep p r (peStep j / 59) ⟨peStep j % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
  unfold peStep
  by_cases hm : j % 2 = 0
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * 59 + 12) % 59 = 12 := by omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, hmod, FwdFlags.repaired]
  · simp only [hm, ↓reduceIte]
    have hmod : ((j / 2) * 59 + 57) % 59 = 57 := by omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, hmod, FwdFlags.repaired]

private theorem peBar_bumps_classify {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    {ae : Agent × Event} (hae : x.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hbc : b.counter = peBar) :
    ∃ r : Fin 4, ae = (metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩) ∧
      ∃ j, peStep j < g.mEmit r ∧ i = g.mEmitIdx r (peStep j) := by
  rcases inv.histExhaust i x hi with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := metaCoreStep_bar_bump false .repaired p r' (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    rcases hbar with ⟨_, rfl, ⟨_, h12⟩ | h59⟩ | ⟨hne, _⟩
    · have hm12 : k % 59 = 12 := h12
      have hj : peStep (2 * (k / 59)) = k := by unfold peStep; simp; omega
      have hev := peStep_emit p r' (2 * (k / 59)); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / 59), by rw [hj]; exact hk, by rw [hj]⟩
    · have hm59 : k % 59 = 57 := h59
      have hj : peStep (2 * (k / 59) + 1) = k := by
        unfold peStep
        have h1 : (2 * (k / 59) + 1) / 2 = k / 59 := by omega
        have h2 : (2 * (k / 59) + 1) % 2 = 1 := by omega
        simp [h1, h2]; omega
      have hev := peStep_emit p r' (2 * (k / 59) + 1); rw [hj] at hev
      exact ⟨r', by rw [hev], 2 * (k / 59) + 1, by rw [hj]; exact hk, by rw [hj]⟩
    · exact absurd hne (peBar_ne_gridBar _)
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hi; cases hi; simp [Occurrence.event?] at hae
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    have hbar := pushFlagStep_bar_bump .repaired p r' (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
      (c := peBar) (by simp [peBar, Counter.IsBarrier]) hb hbc
    exact absurd hbar.1 (peBar_ne_gridBar r')
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut, Event.bump?] at hb <;>
      (subst hb; simp [peBar] at hbc)

private theorem roundEdge_peBar_close_self {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (q : Addr) (r : Fin 4) (hq : q.space = .global r.val) (l : Nat)
    (hwLt : l * 59 + 58 < g.mEmit r) :
    RoundEdge (multiForwardingNoIntraBarLaunch K reach p w) s.history q
      (g.mEmitIdx r (l * 59 + 57)) (g.mEmitIdx r (l * 59 + 58)) := by
  have hlt : g.mEmitIdx r (l * 59 + 57) < g.mEmitIdx r (l * 59 + 58) :=
    mEmitIdx_lt_of_lt inv (by omega) hwLt
  have h59Eq : peStep (2 * l + 1) = l * 59 + 57 := by
    unfold peStep; simp [show (2 * l + 1) / 2 = l by omega, show (2 * l + 1) % 2 = 1 by omega]
  obtain ⟨hlti, hati⟩ := inv.mEmitAt r (l * 59 + 57) (by omega)
  obtain ⟨hltj, hatj⟩ := inv.mEmitAt r (l * 59 + 58) hwLt
  have hevI : (metaNoIntraRepStep p r ((l * 59 + 57) / 59) ⟨(l * 59 + 57) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have := peStep_emit p r (2 * l + 1); rwa [h59Eq] at this
  have hevJ : (metaNoIntraRepStep p r ((l * 59 + 58) / 59) ⟨(l * 59 + 58) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta r, .wait peBar .ge ((2 * l + 2) * 4) (.shmem .acquire), .noValue⟩ := by
    have h1 : (l * 59 + 58) / 59 = l := by omega
    have h2 : (l * 59 + 58) % 59 = 58 := by omega
    simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, peCloseThresh, FwdFlags.repaired]
  have hpwPe : ∀ r' : Fin 4, l * 59 + 57 < g.mEmit r' →
      ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (peStep j))).Pairwise (· < ·) :=
    fun r' hr59 => pairwise_map_lt fun i j hij hj =>
      mEmitIdx_lt_of_lt inv (peStep_strictMono hij)
        (Nat.lt_of_le_of_lt (h59Eq ▸ peStep_le_of_le (Nat.lt_succ_iff.mp hj)) hr59)
  refine ⟨peBar, metaCta r, metaCta r, .shmem .release, .shmem .acquire, peRoster, 2 * l + 2,
    trivial, fwdNoIntraBarRoster_peBar, peRoster_nodup, by fin_cases r <;> simp [peRoster],
    by fin_cases r <;> simp [peRoster], rfl, by omega, hlt,
    by rw [hati, hevI]; rfl, by rw [hatj, hevJ]; rfl, ?_, ?_, ⟨rfl, rfl, Or.inr hq⟩⟩
  · intro x hx ae hae bump hb hbc
    obtain ⟨idx, hidxLt, hget⟩ := mem_iff_exists_getElem? hx
    have hidxBnd : idx < g.mEmitIdx r (l * 59 + 58) := Nat.lt_of_lt_of_le hidxLt (List.length_take_le _ _)
    have hgetH : s.history[idx]? = some x := by rwa [List.getElem?_take_of_lt hidxBnd] at hget
    obtain ⟨r', heq, _⟩ := peBar_bumps_classify inv hgetH hae hb hbc
    rw [heq]; exact ⟨by fin_cases r' <;> simp [peRoster], rfl⟩
  · constructor
    · dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.succ_le_of_lt hlti)]
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r (peStep j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_eq_of_inc _ (hpwPe r (by omega))
      intro x; constructor
      · intro hx
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
        have hstepLe : peStep j ≤ l * 59 + 57 := h59Eq ▸ peStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
        have hidxLe : g.mEmitIdx r (peStep j) ≤ g.mEmitIdx r (l * 59 + 57) := by
          rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
          · rw [heq]
          · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' (by omega))
        obtain ⟨_, hatj'⟩ := inv.mEmitAt r (peStep j) (by omega)
        refine ⟨Nat.lt_succ_of_le hidxLe, ?_⟩
        rw [hatj', peStep_emit]; simp [Occurrence.event?, Event.bump?]
      · rintro ⟨hxLt, hP⟩
        cases hget : s.history[x]? with
        | none => simp [hget] at hP
        | some occ =>
          rw [hget] at hP
          simp only [Option.bind_eq_bind, Option.bind_some] at hP
          cases hev : occ.event? with
          | none => simp [hev] at hP
          | some ae =>
            rw [hev] at hP; simp only [decide_eq_true_eq] at hP
            obtain ⟨r', heq, j, hjLt, rfl⟩ := peBar_bumps_classify inv hget hev hP.2 rfl
            rw [heq] at hP
            have hr' : r' = r := metaCta_inj hP.1
            subst hr'
            have hjLe : j ≤ 2 * l + 1 := by
              by_contra hgt
              have := mEmitIdx_lt_of_lt inv (h59Eq ▸ peStep_strictMono (show 2 * l + 1 < j by omega)) hjLt
              omega
            exact List.mem_map.mpr ⟨j, List.mem_range.mpr (Nat.lt_succ_of_le hjLe), rfl⟩
    · intro who hwho
      dsimp only
      rw [countP_filterMap_take_eq _ _ _ (Nat.le_of_lt hltj)]
      have hex : ∃ r' : Fin 4, who = metaCta r' := by
        simp only [peRoster, List.mem_cons, List.not_mem_nil, or_false] at hwho
        rcases hwho with rfl | rfl | rfl | rfl
        · exact ⟨0, rfl⟩
        · exact ⟨1, rfl⟩
        · exact ⟨2, rfl⟩
        · exact ⟨3, rfl⟩
      obtain ⟨r', rfl⟩ := hex
      obtain ⟨hr59, hordR'⟩ := inv.ordPeClose l r r' hwLt
      have hlen : ((List.range (2 * l + 2)).map (fun j => g.mEmitIdx r' (peStep j))).length = 2 * l + 2 := by simp
      rw [← hlen]
      apply countP_range_ge_of_inc _ (hpwPe r' hr59)
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
      have hstepLe : peStep j ≤ l * 59 + 57 := h59Eq ▸ peStep_le_of_le (Nat.lt_succ_iff.mp (List.mem_range.mp hj))
      have hidxLe : g.mEmitIdx r' (peStep j) ≤ g.mEmitIdx r' (l * 59 + 57) := by
        rcases Nat.eq_or_lt_of_le hstepLe with heq | hlt'
        · rw [heq]
        · exact Nat.le_of_lt (mEmitIdx_lt_of_lt inv hlt' hr59)
      obtain ⟨_, hatj'⟩ := inv.mEmitAt r' (peStep j) (by omega)
      refine ⟨Nat.lt_of_le_of_lt hidxLe hordR', ?_⟩
      rw [hatj', peStep_emit]; simp [Occurrence.event?, Event.bump?]

/-- Signed M6 `BarrierCompletionEdge` (strictly `.ownRank`!): delivery of `offsetPut l s0 d`
(owned by `metaCta s0`) happens-before `metaCta s0`'s closing PE barrier return `l * 59 + 58`
at `inOffCell s0 d` (`space = .global (metaCta s0).rankOf`). -/
private theorem hb_peBar_completion_offset {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) (hwLt : l * 59 + 58 < g.mEmit s0) :
    g.deliv (.offset l s0 d) = true ∧
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history (perNodeOffCell s0 d)
      (g.delivIdx (.offset l s0 d)) (g.mEmitIdx s0 (l * 59 + 58)) := by
  have hdClose : l * 59 + 57 < g.mEmit d := (inv.ordPeClose l s0 d hwLt).1
  have hmw : l * 59 + 24 + 2 * s0.val + (1 : Fin 2).val < g.mEmit d := by have := s0.isLt; omega
  have hdel : g.deliv (.offset l s0 d) = true := by
    have h0 := (inv.ordMetaWait l d s0 1 hmw).1
    simpa [metaTag, show (1 : Fin 2) ≠ 0 by decide] using h0
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.offset l s0 d) hdel
  obtain ⟨_, hat59⟩ := inv.mEmitAt s0 (l * 59 + 57) (by omega)
  obtain ⟨_, hat60⟩ := inv.mEmitAt s0 (l * 59 + 58) hwLt
  have hinitLt : (tagInitIdx59 g) (.offset l s0 d) < g.mEmitIdx s0 (l * 59 + 57) := by
    simp only [tagInitIdx59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte]
    exact mEmitIdx_lt_of_lt inv (by have := d.isLt; omega) (by omega)
  have hdelLt60 : g.delivIdx (.offset l s0 d) < g.mEmitIdx s0 (l * 59 + 58) := by
    have hmwIdx := (inv.ordMetaWait l d s0 1 hmw).2
    simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, Fin.val_one] at hmwIdx
    have hmw59 : g.mEmitIdx d (l * 59 + 24 + 2 * s0.val + 1) < g.mEmitIdx d (l * 59 + 57) :=
      mEmitIdx_lt_of_lt inv (by have := s0.isLt; omega) hdClose
    have h5960 := (inv.ordPeClose l s0 d hwLt).2
    omega
  have hev59 : (metaNoIntraRepStep p s0 ((l * 59 + 57) / 59) ⟨(l * 59 + 57) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta s0, .bump ⟨peBar, .add, 1, .shmem .release⟩, .noValue⟩ := by
    have h59Eq : peStep (2 * l + 1) = l * 59 + 57 := by
      unfold peStep; simp [show (2 * l + 1) / 2 = l by omega, show (2 * l + 1) % 2 = 1 by omega]
    have := peStep_emit p s0 (2 * l + 1); rwa [h59Eq] at this
  refine ⟨hdel, .single ⟨_, _, hdelAt, hat60, hdelLt60, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ?_)))))⟩⟩
  exact ⟨metaCta s0, offsetPut l s0 d, (tagInitIdx59 g) (.offset l s0 d), g.mEmitIdx s0 (l * 59 + 57), 1, .release,
    hdelAt, hinitLt, by rw [hat59, hev59]; simp [peBar, Occurrence.event?],
    roundEdge_peBar_close_self inv (perNodeOffCell s0 d) s0 rfl l hwLt⟩

/-! ### Signal-word write classification, `ReadsFrom`, and `QuietCompletionEdge` (strictly `.ownRank`) -/

private theorem addr_ne_sig {q : Addr} {r : Fin 4} {idx : Fin 12}
    (h : q = sigCellOf r idx)
    (hns : q.region ≠ ("meta_signal" : RegionName) ∧
           q.region ≠ ("relay_signal" : RegionName) ∧
           q.region ≠ ("fwd_signal" : RegionName)) : False := by
  have hreg : (sigCellOf r idx).region = ("meta_signal" : RegionName) ∨
      (sigCellOf r idx).region = ("relay_signal" : RegionName) ∨
      (sigCellOf r idx).region = ("fwd_signal" : RegionName) := by
    unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]
  have hqr := congrArg Addr.region h
  rcases hreg with hr | hr | hr
  · exact hns.1 (hqr.trans hr)
  · exact hns.2.1 (hqr.trans hr)
  · exact hns.2.2 (hqr.trans hr)

private theorem no_plain_access_sig {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 12) {k : AccessKind} {m : Mode}
    (hacc : x.access (sigCellOf r idx) k m) :
    ∃ o, m = .shmem o := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
      · simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h⟩⟩ | ⟨_, _, ⟨_, h | h⟩⟩
        · exact addr_ne_sig h.symm (by simp [recvSplitsCell])
        · exact addr_ne_sig h.symm (by simp [recvOffsetsCell])
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
        · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_sig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hacc
    generalize metaStepKind (embedNoIntra ⟨k' % 59, Nat.mod_lt _ (by decide)⟩) = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · exfalso
    obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        rcases hseg with ⟨_, _, h | h | h⟩
        · exact addr_ne_sig h.symm (by simp [inSplitsCell])
        · exact addr_ne_sig h.symm (by simp [inOffCell])
        · exact addr_ne_sig h.symm (by simp [perNodeOffCell])
      · simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨_, h | h | ⟨_, _, h⟩⟩⟩ | ⟨_, _, ⟨_, _, _, h⟩⟩
        · exact addr_ne_sig h.symm (by simp [outSplitsCell])
        · exact addr_ne_sig h.symm (by simp [outOffCell])
        · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
        · exact addr_ne_sig h.symm (by simp [Params.outputDataCell, outputCell])
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc
    generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, _, rfl⟩; exact ⟨_, rfl⟩
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
      · exact ⟨_, rfl⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, rfl⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
      · exact ⟨_, rfl⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- Classify every history write to `sigCellOf r idx`: it is either
- `metaCta r`'s L139 C8 `SET 0` at `l * 59 + idx`,
- (`idx < 8`) `metaTag l (idx/2) r (idx%2)` delivery,
- (`8 ≤ idx < 10`) `pushCta (rankOf (idx-8) (localRankOf r))`'s `relaySig` at `l * 27 + (6 or 11)`, or
- (`10 ≤ idx < 12`) `metaCta (rankOf (nodeOf r) (idx-10))`'s `fwdSig` at `l * 59 + (37 or 41)`. -/
private theorem classify_sig_write {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {i : Nat} {x : Occurrence} (hi : s.history[i]? = some x)
    (r : Fin 4) (idx : Fin 12) {k : AccessKind} {m : Mode}
    (hacc : x.access (sigCellOf r idx) k m) (hwr : k.writes = true) :
    (∃ l, l * 59 + idx.val < g.mEmit r ∧ i = g.mEmitIdx r (l * 59 + idx.val)) ∨
    (∃ (h8 : idx.val < 8) (l : Nat),
      let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
      let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      g.deliv (metaTag l s0 r kk) = true ∧ i = g.delivIdx (metaTag l s0 r kk)) ∨
    (∃ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10) (l : Nat),
      let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l * 27 + stOff < g.pEmit s0 ∧ i = g.pEmitIdx s0 (l * 27 + stOff)) ∨
    (∃ (h10 : 10 ≤ idx.val) (l : Nat),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l * 59 + stOff < g.mEmit rl ∧ i = g.mEmitIdx rl (l * 59 + stOff)) := by
  rcases inv.histExhaust i x hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := metaNoIntraStepKind_stepValNoIntra ⟨k' % 59, Nat.mod_lt _ (by decide)⟩
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hacc
    cases hkind : metaStepKind (embedNoIntra ⟨k' % 59, Nat.mod_lt _ (by decide)⟩) <;>
      rw [hkind] at hval hacc <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc
    case metaPut => split_ifs at hacc <;> simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc
    all_goals simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    case c8Zero idx' =>
      rcases hacc with ⟨_, hcell, _⟩
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      have hkEq : (k' / 59) * 59 + idx.val = k' := by simp [stepValNoIntra] at hval; omega
      exact Or.inl ⟨k' / 59, by rw [hkEq]; exact hk', by rw [hkEq]⟩
    case fwdSig dLr =>
      rcases hacc with ⟨_, hcell, _⟩
      let d := rankOf (nodeOf r') dLr
      let idx12 : Fin 12 := ⟨10 + (localRankOf r').val, by omega⟩
      have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r') := sigCellOf_fwd d (localRankOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      right; right; right
      have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; omega
      have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ : Fin 2) = localRankOf r' := Fin.ext (by dsimp only [idx12]; omega)
      have hrlEq : rankOf (nodeOf d) ⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ = r' := by rw [hlr]; simp [d]
      have hdlr : localRankOf d = dLr := by simp [d]
      have hkEq : (k' / 59) * 59 + (if localRankOf d = 0 then 37 else 41) = k' := by
        rw [hdlr]; simp only [stepValNoIntra] at hval
        rcases fin2_cases dLr with rfl | rfl <;> simp at hval ⊢ <;> omega
      exact ⟨h10, k' / 59, by rw [hrlEq, hkEq]; exact hk', by rw [hrlEq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx hacc
    obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
    rcases occ_access_segment hacc with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    have hval := pushStepKind_stepVal ⟨k' % 27, Nat.mod_lt _ (by decide)⟩
    unfold pushRepStep pushFlagStep at hacc
    cases hkind : pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ <;>
      rw [hkind] at hval hacc <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    case relaySig tn =>
      rcases hacc with ⟨_, hcell, _⟩
      let rl := relayOf r' tn
      let idx12 : Fin 12 := ⟨8 + (nodeOf r').val, by omega⟩
      have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r') := sigCellOf_relay rl (nodeOf r')
      rw [← hsc] at hcell
      obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
      right; right; left
      have h8 : 8 ≤ idx12.val := by dsimp only [idx12]; omega
      have h10 : idx12.val < 10 := by dsimp only [idx12]; omega
      have hsn : (⟨idx12.val - 8, by dsimp only [idx12]; omega⟩ : Fin 2) = nodeOf r' := Fin.ext (by dsimp only [idx12]; omega)
      have hs0Eq : rankOf ⟨idx12.val - 8, by dsimp only [idx12]; omega⟩ (localRankOf rl) = r' := by
        rw [hsn]; simp [rl, relayOf]
      have htn : nodeOf rl = tn := by simp [rl, relayOf]
      have hkEq : (k' / 27) * 27 + (if nodeOf rl = 0 then 6 else 11) = k' := by
        rw [htn]; simp only [PushStepKind.stepVal] at hval
        rcases fin2_cases tn with rfl | rfl <;> simp at hval ⊢ <;> omega
      exact ⟨h8, h10, k' / 27, by rw [hs0Eq, hkEq]; exact hk', by rw [hs0Eq, hkEq]⟩
    all_goals (rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr)
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
      · let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by have := s0.isLt; omega⟩
        have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
        right; left
        have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; omega
        have hs0 : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; omega)
        have hkk : (⟨idx12.val % 2, by omega⟩ : Fin 2) = 0 := Fin.ext (by dsimp only [idx12]; omega)
        exact ⟨h8, l, by rw [hs0, hkk]; exact hd, by rw [hs0, hkk]; rfl⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, hcell, _⟩
      · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
      · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
      · let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by have := s0.isLt; omega⟩
        have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
        rw [← hsc] at hcell; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hcell
        right; left
        have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; omega
        have hs0 : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; omega)
        have hkk : (⟨idx12.val % 2, by omega⟩ : Fin 2) = 1 := Fin.ext (by dsimp only [idx12]; omega)
        exact ⟨h8, l, by rw [hs0, hkk]; exact hd, by rw [hs0, hkk]; rfl⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
      · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
      · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- History-order separation (an earlier history index, not `HB`) of launch `l`'s L139 C8 `SET 0`
and launch `l`'s peer signal write, obtained through the L142 opening PE barrier field `ordPeOpen`. -/
private theorem sig_zero_lt_write {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) (l : Nat) :
    (∀ (h8 : idx.val < 8),
      let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
      let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      g.deliv (metaTag l s0 r kk) = true →
      l * 59 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + idx.val) < g.mEmitIdx r (l * 59 + 12) ∧
      g.mEmitIdx r (l * 59 + 12) < g.delivIdx (metaTag l s0 r kk)) ∧
    (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10),
      let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l * 27 + stOff < g.pEmit s0 →
      l * 59 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + idx.val) < g.mEmitIdx r (l * 59 + 12) ∧
      g.mEmitIdx r (l * 59 + 12) < g.pEmitIdx s0 (l * 27 + stOff)) ∧
    (∀ (h10 : 10 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l * 59 + stOff < g.mEmit rl →
      l * 59 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + idx.val) < g.mEmitIdx r (l * 59 + 12) ∧
      g.mEmitIdx r (l * 59 + 12) < g.mEmitIdx rl (l * 59 + stOff)) := by
  refine ⟨fun h8 hd => ?_, fun h8 h10 hp => ?_, fun h10 hm => ?_⟩
  · let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
    let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
    obtain ⟨_, hti, _, hltD, _⟩ := inv.delivAt (metaTag l s0 r kk) hd
    have hinitLt : l * 59 + 16 + 2 * r.val + kk.val < g.mEmit s0 := by
      unfold metaTag at hti; split_ifs at hti with hk0
      · have h0 : kk.val = 0 := by rw [hk0]; rfl
        have : l * 59 + 16 + 2 * r.val < g.mEmit s0 := by simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using hti
        omega
      · have h1 : kk.val = 1 := by rcases fin2_cases kk with h | h <;> [exact absurd h hk0; (rw [h]; rfl)]
        have : l * 59 + 17 + 2 * r.val < g.mEmit s0 := by simpa [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59] using hti
        omega
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l s0 r (by omega)
    have h13Init : g.mEmitIdx s0 (l * 59 + 13) < (tagInitIdx59 g) (metaTag l s0 r kk) := by
      unfold metaTag; split_ifs <;> simp only [tagInitIdx59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte] <;>
        exact mEmitIdx_lt_of_lt inv (by omega) (by omega)
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by omega) hr12, Nat.lt_trans h1213 (Nat.lt_trans h13Init hltD)⟩
  · let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
    let s0 := rankOf sn (localRankOf r)
    have hp' : l * 27 + (if nodeOf r = 0 then 6 else 11) < g.pEmit s0 := hp
    have hp1 : l * 27 + 1 < g.pEmit s0 := by split_ifs at hp' <;> omega
    obtain ⟨hm14, h141⟩ := inv.ordGr1P l s0 hp1
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l s0 r (by omega)
    have h1314 := mEmitIdx_lt_of_lt inv (by omega : l * 59 + 13 < l * 59 + 14) hm14
    have h1st := pEmitIdx_lt_of_lt inv (show l * 27 + 1 < l * 27 + (if nodeOf r = 0 then 6 else 11) by split_ifs <;> omega) hp'
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by omega) hr12, Nat.lt_trans h1213 (Nat.lt_trans h1314 (Nat.lt_trans h141 h1st))⟩
  · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
    let rl := rankOf (nodeOf r) srcLr
    have hm' : l * 59 + (if localRankOf r = 0 then 37 else 41) < g.mEmit rl := hm
    have hm13 : l * 59 + 13 < g.mEmit rl := by split_ifs at hm' <;> omega
    obtain ⟨hr12, h1213⟩ := inv.ordPeOpen l rl r hm13
    have h13st := mEmitIdx_lt_of_lt inv (show l * 59 + 13 < l * 59 + (if localRankOf r = 0 then 37 else 41) by split_ifs <;> omega) hm'
    exact ⟨hr12, mEmitIdx_lt_of_lt inv (by have := idx.isLt; omega) hr12, Nat.lt_trans h1213 h13st⟩

/-- Helper: launch `l' < l`'s signal write strictly precedes `metaCta r`'s `l * 59 + 12`. -/
private theorem prev_sig_write_lt_open {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) {l' l : Nat} (hlt : l' < l) (h12 : l * 59 + 12 < g.mEmit r) :
    (∀ (h8 : idx.val < 8),
      let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩; let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      g.deliv (metaTag l' s0 r kk) = true → g.delivIdx (metaTag l' s0 r kk) < g.mEmitIdx r (l * 59 + 12)) ∧
    (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10),
      let sn : Fin 2 := ⟨idx.val - 8, by omega⟩; let s0 := rankOf sn (localRankOf r)
      let stOff := if nodeOf r = 0 then 6 else 11
      l' * 27 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l' * 27 + stOff) < g.mEmitIdx r (l * 59 + 12)) ∧
    (∀ (h10 : 10 ≤ idx.val),
      let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩; let rl := rankOf (nodeOf r) srcLr
      let stOff := if localRankOf r = 0 then 37 else 41
      l' * 59 + stOff < g.mEmit rl → g.mEmitIdx rl (l' * 59 + stOff) < g.mEmitIdx r (l * 59 + 12)) := by
  refine ⟨fun h8 _ => ?_, fun h8 h10 _ => ?_, fun h10 _ => ?_⟩
  · let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩; let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
    have hmw : l' * 59 + 24 + 2 * s0.val + kk.val < g.mEmit r := by have := s0.isLt; have := kk.isLt; omega
    have h1 := (inv.ordMetaWait l' r s0 kk hmw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * 59 + 24 + 2 * s0.val + kk.val < l * 59 + 12 by have := s0.isLt; have := kk.isLt; omega) h12
    exact Nat.lt_trans h1 h2
  · let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
    have hrw : l' * 59 + 32 + sn.val < g.mEmit r := by have := sn.isLt; omega
    have h1 := (inv.ordRelayWait l' r sn hrw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * 59 + 32 + sn.val < l * 59 + 12 by have := sn.isLt; omega) h12
    exact Nat.lt_trans h1 h2
  · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
    have hfw : l' * 59 + 44 + srcLr.val < g.mEmit r := by have := srcLr.isLt; omega
    have h1 := (inv.ordFwdWait l' r srcLr hfw).2
    have h2 := mEmitIdx_lt_of_lt inv (show l' * 59 + 44 + srcLr.val < l * 59 + 12 by have := srcLr.isLt; omega) h12
    exact Nat.lt_trans h1 h2

/-- No occurrence strictly between launch `l`'s signal write and any launch-`l` wait on
`sigCellOf r idx` (by `metaCta r` or `pushCta r`) writes `sigCellOf r idx`, establishing
`ReadsFrom` for C3, C4, C12 (`metaCta` and `pushCta`), and C14 (`pushCta`) across all `K` launches! -/
private theorem no_sig_write_between {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) (l : Nat) {i j : Nat}
    (hwrAfterOpen : l * 59 + 12 < g.mEmit r ∧ g.mEmitIdx r (l * 59 + 12) < i)
    (hwtBeforeClose : l * 59 + 57 < g.mEmit r → j < g.mEmitIdx r (l * 59 + 57))
    (hsameLaunch :
      (∀ (h8 : idx.val < 8), let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩; let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
        g.deliv (metaTag l s0 r kk) = true → g.delivIdx (metaTag l s0 r kk) = i) ∧
      (∀ (h8 : 8 ≤ idx.val) (h10 : idx.val < 10), let sn : Fin 2 := ⟨idx.val - 8, by omega⟩; let s0 := rankOf sn (localRankOf r)
        let stOff := if nodeOf r = 0 then 6 else 11
        l * 27 + stOff < g.pEmit s0 → g.pEmitIdx s0 (l * 27 + stOff) = i) ∧
      (∀ (h10 : 10 ≤ idx.val), let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩; let rl := rankOf (nodeOf r) srcLr
        let stOff := if localRankOf r = 0 then 37 else 41
        l * 59 + stOff < g.mEmit rl → g.mEmitIdx rl (l * 59 + stOff) = i))
    {mid : Nat} {x : Occurrence} (h1 : i < mid) (h2 : mid < j) (hmid : s.history[mid]? = some x) :
    x.extendsRelease (.word (sigCellOf r idx)) := by
  intro k m hacc hwr
  exfalso
  rcases classify_sig_write inv hmid r idx hacc hwr with
    ⟨l', hlt', rfl⟩ | ⟨h8, l', hd', rfl⟩ | ⟨h8, h10, l', hp', rfl⟩ | ⟨h10, l', hm', rfl⟩
  · by_cases hle : l' ≤ l
    · have := mEmitIdx_lt_of_lt inv (show l' * 59 + idx.val < l * 59 + 12 by have := idx.isLt; omega) hwrAfterOpen.1
      omega
    · have h59 : l * 59 + 57 < g.mEmit r := by omega
      have h59lt := mEmitIdx_lt_of_lt inv (show l * 59 + 57 < l' * 59 + idx.val by omega) hlt'
      have := hwtBeforeClose h59; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).1 h8 hd'; omega
    · have := hsameLaunch.1 h8 hd'; omega
    · have hopen := (sig_zero_lt_write inv r idx l').1 h8 hd'
      have h59 : l * 59 + 57 < g.mEmit r := by omega
      have h5912 := mEmitIdx_lt_of_lt inv (show l * 59 + 57 < l' * 59 + 12 by omega) hopen.1
      have := hwtBeforeClose h59; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.1 h8 h10 hp'; omega
    · have := hsameLaunch.2.1 h8 h10 hp'; omega
    · have hopen := (sig_zero_lt_write inv r idx l').2.1 h8 h10 hp'
      have h59 : l * 59 + 57 < g.mEmit r := by omega
      have h5912 := mEmitIdx_lt_of_lt inv (show l * 59 + 57 < l' * 59 + 12 by omega) hopen.1
      have := hwtBeforeClose h59; omega
  · rcases Nat.lt_trichotomy l' l with hlt | rfl | hgt
    · have := (prev_sig_write_lt_open inv r idx hlt hwrAfterOpen.1).2.2 h10 hm'; omega
    · have := hsameLaunch.2.2 h10 hm'; omega
    · have hopen := (sig_zero_lt_write inv r idx l').2.2 h10 hm'
      have h59 : l * 59 + 57 < g.mEmit r := by omega
      have h5912 := mEmitIdx_lt_of_lt inv (show l * 59 + 57 < l' * 59 + 12 by omega) hopen.1
      have := hwtBeforeClose h59; omega

/-- Helper: `pushCta r`'s launch `l` step `< 25` strictly precedes `metaCta r`'s `l * 59 + 57` whenever `l * 59 + 57 < g.mEmit r`. -/
private theorem push_lt25_lt_meta59 {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (l st : Nat) (hst : st < 25) (h59 : l * 59 + 57 < g.mEmit r) :
    g.pEmitIdx r (l * 27 + st) < g.mEmitIdx r (l * 59 + 57) := by
  obtain ⟨hp25, h2558⟩ := inv.ordGr3M l r (by omega)
  have h1 := pEmitIdx_lt_of_lt inv (show l * 27 + st < l * 27 + 25 by omega) hp25
  have h2 := mEmitIdx_lt_of_lt inv (show l * 59 + 56 < l * 59 + 57 by omega) h59
  omega

/-- C3 own-rank metadata signal HB (`metaCta d` waits on own `metaSigCell d s0 k`). -/
private theorem hb_metaSig_meta {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (d s0 : Fin 4) (k : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * 59 + 24 + 2 * s0.val + k.val < g.mEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q
      (g.delivIdx (metaTag l s0 d k)) (g.mEmitIdx d (l * 59 + 24 + 2 * s0.val + k.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordMetaWait l d s0 k hwLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d k) hd
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * 59 + 24 + 2 * s0.val + k.val) hwLt
  let idx12 : Fin 12 := ⟨s0.val * 2 + k.val, by have := s0.isLt; have := k.isLt; omega⟩
  have hsc : sigCellOf d idx12 = metaSigCell d s0 k := sigCellOf_meta d s0 k
  have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; have := k.isLt; omega
  have hs0Eq : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hkEq : (⟨idx12.val % 2, by omega⟩ : Fin 2) = k := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).1 h8
  have hopen' : l * 59 + 12 < g.mEmit d ∧ g.mEmitIdx d (l * 59 + 12) < g.delivIdx (metaTag l s0 d k) := by
    dsimp only at hopen; rw [hs0Eq, hkEq] at hopen; exact ⟨(hopen hd).1, (hopen hd).2.2⟩
  have hrf : ReadsFrom s.history (g.delivIdx (metaTag l s0 d k))
      (g.mEmitIdx d (l * 59 + 24 + 2 * s0.val + k.val)) (.word (metaSigCell d s0 k)) := by
    rw [← hsc]
    refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
      (fun h59 => mEmitIdx_lt_of_lt inv (by have := s0.isLt; have := k.isLt; omega) h59)
      ⟨fun _ _ => by simp [hs0Eq, hkEq], fun hge _ _ => by omega, fun hge _ => by omega⟩ h1 h2 hmid, fun h => h⟩
  have hevW : (metaNoIntraRepStep p d ((l * 59 + 24 + 2 * s0.val + k.val) / 59)
      ⟨(l * 59 + 24 + 2 * s0.val + k.val) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta d, .wait (.word (metaSigCell d s0 k)) .ge 1 (.shmem .acquire), .noValue⟩ := by
    have hmod : (l * 59 + 24 + 2 * s0.val + k.val) % 59 = 24 + 2 * s0.val + k.val := by have := s0.isLt; have := k.isLt; omega
    simp only [hmod]
    fin_cases s0 <;> fin_cases k <;> simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
  have hrel : (Event.complete ((metaTag l s0 d k).transfer p)).releaseOf? =
      some (.word (metaSigCell d s0 k), .shmem .release) := by
    rcases fin2_cases k with rfl | rfl <;> simp [metaTag, TxTag.transfer, splitPut, offsetPut, Event.releaseOf?]
  refine ⟨hd, ?_⟩
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 k)) (m := .shmem .release) _
    (by rw [hdelAt]; rfl) (by rw [hatW, hevW]; rfl) hrel hrf
  exact ⟨.word (metaSigCell d s0 k), .shmem .release, .shmem .acquire, hrel, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩

/-- **C14 (`#1451` `db071a9c8`, pinned L278 / repaired L322)**: direct own-rank `.shmem` HB from
`metaTag l s0 d k` delivery directly to `pushCta d`'s OWN C14 wait (`l * 27 + 16 + 2 * s0 + k`) —
strictly `.ownRank`, zero CUDA barrier used for `recv_offsets`! -/
private theorem hb_metaSig_push {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (d s0 : Fin 4) (k : Fin 2) (q : Addr) (hq : q.space = .global d.val)
    (hwLt : l * 27 + 16 + 2 * s0.val + k.val < g.pEmit d) :
    g.deliv (metaTag l s0 d k) = true ∧
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q
      (g.delivIdx (metaTag l s0 d k)) (g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)) := by
  obtain ⟨hd, hlt⟩ := inv.ordPushMetaWait l d s0 k hwLt
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (metaTag l s0 d k) hd
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 27 + 16 + 2 * s0.val + k.val) hwLt
  let idx12 : Fin 12 := ⟨s0.val * 2 + k.val, by have := s0.isLt; have := k.isLt; omega⟩
  have hsc : sigCellOf d idx12 = metaSigCell d s0 k := sigCellOf_meta d s0 k
  have h8 : idx12.val < 8 := by dsimp only [idx12]; have := s0.isLt; have := k.isLt; omega
  have hs0Eq : (⟨idx12.val / 2, by omega⟩ : Fin 4) = s0 := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hkEq : (⟨idx12.val % 2, by omega⟩ : Fin 2) = k := Fin.ext (by dsimp only [idx12]; have := k.isLt; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).1 h8
  have hopen' : l * 59 + 12 < g.mEmit d ∧ g.mEmitIdx d (l * 59 + 12) < g.delivIdx (metaTag l s0 d k) := by
    dsimp only at hopen; rw [hs0Eq, hkEq] at hopen; exact ⟨(hopen hd).1, (hopen hd).2.2⟩
  have hrf : ReadsFrom s.history (g.delivIdx (metaTag l s0 d k))
      (g.pEmitIdx d (l * 27 + 16 + 2 * s0.val + k.val)) (.word (metaSigCell d s0 k)) := by
    rw [← hsc]
    refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
      (fun h59 => by
        have := push_lt25_lt_meta59 inv d l (16 + 2 * s0.val + k.val) (by have := s0.isLt; have := k.isLt; omega) h59
        simpa [Nat.add_assoc] using this)
      ⟨fun _ _ => by simp [hs0Eq, hkEq], fun hge _ _ => by omega, fun hge _ => by omega⟩ h1 h2 hmid, fun h => h⟩
  have hevW : (pushRepStep p d ((l * 27 + 16 + 2 * s0.val + k.val) / 27)
      ⟨(l * 27 + 16 + 2 * s0.val + k.val) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (metaSigCell d s0 k)) .ge 1 (.shmem .acquire), .noValue⟩ := by
    have hmod : (l * 27 + 16 + 2 * s0.val + k.val) % 27 = 16 + 2 * s0.val + k.val := by have := s0.isLt; have := k.isLt; omega
    simp only [hmod]
    fin_cases s0 <;> fin_cases k <;> simp [pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
  have hrel : (Event.complete ((metaTag l s0 d k).transfer p)).releaseOf? =
      some (.word (metaSigCell d s0 k), .shmem .release) := by
    rcases fin2_cases k with rfl | rfl <;> simp [metaTag, TxTag.transfer, splitPut, offsetPut, Event.releaseOf?]
  refine ⟨hd, ?_⟩
  apply SyncEdge.hb_of_readsFrom (c := .word (metaSigCell d s0 k)) (m := .shmem .release) _
    (by rw [hdelAt]; rfl) (by rw [hatW, hevW]; rfl) hrel hrf
  exact ⟨.word (metaSigCell d s0 k), .shmem .release, .shmem .acquire, hrel, rfl, ⟨rfl, rfl, Or.inr hq⟩⟩

/-- Own-rank `relaySig` → `relayWait` `ReadsFrom` (used both for C8 reuse and `hb_quiet_hop1`). -/
private theorem readsFrom_relaySig {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (rl : Fin 4) (sn : Fin 2) (hwLt : l * 59 + 32 + sn.val < g.mEmit rl) :
    let s0 := rankOf sn (localRankOf rl)
    let st := l * 27 + (if nodeOf rl = 0 then 6 else 11)
    st < g.pEmit s0 ∧
    ReadsFrom s.history (g.pEmitIdx s0 st) (g.mEmitIdx rl (l * 59 + 32 + sn.val))
      (.word (relaySigCell rl sn)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordRelayWait l rl sn hwLt
  let idx12 : Fin 12 := ⟨8 + sn.val, by have := sn.isLt; omega⟩
  have hsc : sigCellOf rl idx12 = relaySigCell rl sn := sigCellOf_relay rl sn
  have h8 : 8 ≤ idx12.val := by dsimp only [idx12]; omega
  have h10 : idx12.val < 10 := by dsimp only [idx12]; have := sn.isLt; omega
  have hsnEq : (⟨idx12.val - 8, by omega⟩ : Fin 2) = sn := Fin.ext (by dsimp only [idx12]; omega)
  have hopen := (sig_zero_lt_write inv rl idx12 l).2.1 h8 h10
  dsimp only at hopen; rw [hsnEq] at hopen
  have hopen' : l * 59 + 12 < g.mEmit rl ∧
      g.mEmitIdx rl (l * 59 + 12) < g.pEmitIdx (rankOf sn (localRankOf rl)) (l * 27 + if nodeOf rl = 0 then 6 else 11) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv rl idx12 l hopen'
    (fun h59 => mEmitIdx_lt_of_lt inv (by have := sn.isLt; omega) h59)
    ⟨fun hlt8 _ => by omega, fun _ _ _ => by simp [hsnEq], fun hge10 _ => by omega⟩ h1 h2 hmid, fun h => h⟩

/-- Own-rank `fwdSig` → `metaCta d` `fwdWait` `ReadsFrom`. -/
private theorem readsFrom_fwdSig_meta {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 59 + 44 + srcLr.val < g.mEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 59 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.mEmitIdx d (l * 59 + 44 + srcLr.val))
      (.word (fwdSigCell d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordFwdWait l d srcLr hwLt
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
  have hsc : sigCellOf d idx12 = fwdSigCell d srcLr := sigCellOf_fwd d srcLr
  have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; omega
  have hlrEq : (⟨idx12.val - 10, by dsimp only [idx12]; have := srcLr.isLt; omega⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx12]; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).2.2 h10
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * 59 + 12 < g.mEmit d ∧
      g.mEmitIdx d (l * 59 + 12) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * 59 + if localRankOf d = 0 then 37 else 41) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
    (fun h59 => mEmitIdx_lt_of_lt inv (by have := srcLr.isLt; omega) h59)
    ⟨fun hlt8 _ => by omega, fun _ hlt10 _ => by omega, fun _ _ => by simp [hlrEq]⟩ h1 h2 hmid, fun h => h⟩

/-- Own-rank `fwdSig` → `pushCta d` C12 `fwdWait` `ReadsFrom`. -/
private theorem readsFrom_fwdSig_push {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (d : Fin 4) (srcLr : Fin 2) (hwLt : l * 27 + 14 + srcLr.val < g.pEmit d) :
    let rl := rankOf (nodeOf d) srcLr
    let st := l * 59 + (if localRankOf d = 0 then 37 else 41)
    st < g.mEmit rl ∧
    ReadsFrom s.history (g.mEmitIdx rl st) (g.pEmitIdx d (l * 27 + 14 + srcLr.val))
      (.word (fwdSigCell d srcLr)) := by
  obtain ⟨hstLt, hlt⟩ := inv.ordPushFwdWait l d srcLr hwLt
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
  have hsc : sigCellOf d idx12 = fwdSigCell d srcLr := sigCellOf_fwd d srcLr
  have h10 : 10 ≤ idx12.val := by dsimp only [idx12]; omega
  have hlrEq : (⟨idx12.val - 10, by dsimp only [idx12]; have := srcLr.isLt; omega⟩ : Fin 2) = srcLr :=
    Fin.ext (by dsimp only [idx12]; omega)
  have hopen := (sig_zero_lt_write inv d idx12 l).2.2 h10
  dsimp only at hopen; rw [hlrEq] at hopen
  have hopen' : l * 59 + 12 < g.mEmit d ∧
      g.mEmitIdx d (l * 59 + 12) < g.mEmitIdx (rankOf (nodeOf d) srcLr) (l * 59 + if localRankOf d = 0 then 37 else 41) :=
    ⟨(hopen hstLt).1, (hopen hstLt).2.2⟩
  refine ⟨hstLt, ?_⟩
  rw [← hsc]
  refine ⟨hlt, fun mid x h1 h2 hmid => no_sig_write_between inv d idx12 l hopen'
    (fun h59 => by
      have := push_lt25_lt_meta59 inv d l (14 + srcLr.val) (by have := srcLr.isLt; omega) h59
      simpa [Nat.add_assoc] using this)
    ⟨fun hlt8 _ => by omega, fun _ hlt10 _ => by omega, fun _ _ => by simp [hlrEq]⟩ h1 h2 hmid, fun h => h⟩

private theorem all_onlyAddsTo_delivered {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (a : Agent) {idx : Nat} {x : Occurrence} (hidx : s.history[idx]? = some x) :
    x.onlyAddsTo (.delivered a) := by
  rcases inv.histExhaust idx x hidx with ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨r', k, hk, rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.mEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep; generalize metaStepKind (embedNoIntra ⟨k % 59, Nat.mod_lt _ (by decide)⟩) = kind
    cases kind <;> dsimp only [FwdFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, intraBar, gridBar]
  · obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k hk; rw [hat] at hidx; cases hidx
    intro q h; cases h
  · obtain ⟨_, hat⟩ := inv.pEmitAt r' k hk; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo]
    unfold pushRepStep pushFlagStep; generalize pushStepKind ⟨k % 27, Nat.mod_lt _ (by decide)⟩ = kind
    cases kind <;> dsimp only [FwdFlags.repaired] <;> (try split_ifs) <;>
      simp [mkStep, Event.onlyAddsTo, peBar, intraBar, gridBar]
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hidx; cases hidx
    simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    refine ⟨?_, fun q _ h => by cases h⟩
    cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut]

/-- Signed Hop-1 `QuietCompletionEdge` (`Or.inr rfl`, strictly `.ownRank`!):
delivery of `dataPut l p s0 d` into `rl := relayOf s0 (nodeOf d)` happens-before `metaCta rl`'s
C4 own-rank wait `l * 59 + 32 + (nodeOf s0).val` at `p.relayDataCell l s0 d k`. -/
private theorem hb_quiet_hop1 {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 59 + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d))) :
    g.deliv (.data l s0 d) = true ∧
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history (p.relayDataCell l s0 d k)
      (g.delivIdx (.data l s0 d)) (g.mEmitIdx (relayOf s0 (nodeOf d)) (l * 59 + 32 + (nodeOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hndRl : nodeOf rl = nodeOf d := by simp [rl, relayOf]
  have hsEq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
  obtain ⟨hsigLt, hrf⟩ := readsFrom_relaySig inv l rl (nodeOf s0) hwLt
  rw [hsEq, hndRl] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt rl (l * 59 + 32 + (nodeOf s0).val) hwLt
  have hevW : (metaNoIntraRepStep p rl ((l * 59 + 32 + (nodeOf s0).val) / 59)
      ⟨(l * 59 + 32 + (nodeOf s0).val) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf s0) with hns | hns
    · simp only [hns, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 59 + 32) / 59 = l := by omega
      have h2 : (l * 59 + 32) % 59 = 32 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hns, Fin.val_one]
      have h1 : (l * 59 + 32 + 1) / 59 = l := by omega
      have h2 : (l * 59 + 32 + 1) % 59 = 33 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * 27 + (if nodeOf d = 0 then 5 else 10)
  let qN := 4 * l + (if nodeOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.pEmit s0 ∧ g.deliv (.data l s0 d) = true ∧
      g.delivIdx (.data l s0 d) < g.pEmitIdx s0 qStep ∧
      g.pEmitIdx s0 qStep < g.pEmitIdx s0 (l * 27 + if nodeOf d = 0 then 6 else 11) := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, hnd, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet0 l s0 d hnd (by omega)
      exact ⟨by omega, hd, hlt, pEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
    · simp only [qStep, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      obtain ⟨hd, hlt⟩ := inv.ordPushQuiet1 l s0 d hnd (by omega)
      exact ⟨by omega, hd, hlt, pEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.data l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.pEmitAt s0 qStep hqLt
  obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (l * 27 + if nodeOf d = 0 then 6 else 11) hsigLt
  have hevQ : (pushRepStep p s0 (qStep / 27) ⟨qStep % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .wait (.delivered (pushCta s0)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [qStep, qN, hnd, ↓reduceIte]
      have h1 : (l * 27 + 5) / 27 = l := by omega
      have h2 : (l * 27 + 5) % 27 = 5 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 27 + 10) / 27 = l := by omega
      have h2 : (l * 27 + 10) % 27 = 10 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired]
  have hevR : (pushRepStep p s0 ((l * 27 + if nodeOf d = 0 then 6 else 11) / 27)
      ⟨(l * 27 + if nodeOf d = 0 then 6 else 11) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (nodeOf d) with hnd | hnd
    · simp only [hnd, ↓reduceIte]
      have h1 : (l * 27 + 6) / 27 = l := by omega
      have h2 : (l * 27 + 6) % 27 = 6 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, rl, hnd]
    · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 27 + 11) / 27 = l := by omega
      have h2 : (l * 27 + 11) % 27 = 11 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, rl, hnd]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨pushCta s0, dataPut l p s0 d, (tagInitIdx59 g) (.data l s0 d), g.pEmitIdx s0 qStep,
    g.pEmitIdx s0 (l * 27 + if nodeOf d = 0 then 6 else 11), pushCta s0, metaCta rl,
    .wait (.word (relaySigCell rl (nodeOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (pushCta s0), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [dataPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨pushCta s0, .complete (dataPut l p s0 d), pushCta s0, .delivered (pushCta s0), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (pushCta s0) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(pushCta s0, .bump ⟨.word (relaySigCell rl (nodeOf s0)), .add, 1, .shmem .release⟩),
      .word (relaySigCell rl (nodeOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (relaySigCell rl (nodeOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Signed Hop-2 `QuietCompletionEdge` for `metaCta d` (C11 + C12, `Or.inr rfl`, strictly `.ownRank`!). -/
private theorem hb_quiet_hop2_meta {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 59 + 44 + (localRankOf s0).val < g.mEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.mEmitIdx d (l * 59 + 44 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := readsFrom_fwdSig_meta inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.mEmitAt d (l * 59 + 44 + (localRankOf s0).val) hwLt
  have hevW : (metaNoIntraRepStep p d ((l * 59 + 44 + (localRankOf s0).val) / 59)
      ⟨(l * 59 + 44 + (localRankOf s0).val) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta d, .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 59 + 44) / 59 = l := by omega
      have h2 : (l * 59 + 44) % 59 = 44 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 59 + 44 + 1) / 59 = l := by omega
      have h2 : (l * 59 + 44 + 1) % 59 = 45 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * 59 + (if localRankOf d = 0 then 36 else 40)
  let qN := 4 * l + (if localRankOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.mEmit rl ∧ g.deliv (.fwd l s0 d) = true ∧
      g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl qStep ∧
      g.mEmitIdx rl qStep < g.mEmitIdx rl (l * 59 + if localRankOf d = 0 then 37 else 41) := by
    have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, hld, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 0 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet0 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
    · simp only [qStep, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 1 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet1 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl qStep hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * 59 + if localRankOf d = 0 then 37 else 41) hsigLt
  have hevQ : (metaNoIntraRepStep p rl (qStep / 59) ⟨qStep % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, qN, hld, ↓reduceIte]
      have h1 : (l * 59 + 36) / 59 = l := by omega
      have h2 : (l * 59 + 36) % 59 = 36 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 59 + 40) / 59 = l := by omega
      have h2 : (l * 59 + 40) % 59 = 40 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired]
  have hevR : (metaNoIntraRepStep p rl ((l * 59 + if localRankOf d = 0 then 37 else 41) / 59)
      ⟨(l * 59 + if localRankOf d = 0 then 37 else 41) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, ↓reduceIte]
      have h1 : (l * 59 + 37) / 59 = l := by omega
      have h2 : (l * 59 + 37) % 59 = 37 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
    · simp only [hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 59 + 41) / 59 = l := by omega
      have h2 : (l * 59 + 41) % 59 = 41 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, (tagInitIdx59 g) (.fwd l s0 d), g.mEmitIdx rl qStep,
    g.mEmitIdx rl (l * 59 + if localRankOf d = 0 then 37 else 41), metaCta rl, metaCta d,
    .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩),
      .word (fwdSigCell d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigCell d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-- Signed Hop-2 `QuietCompletionEdge` for `pushCta d` (C11 + C12, `Or.inr rfl`, strictly `.ownRank`!). -/
private theorem hb_quiet_hop2_push {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (l : Nat) (s0 d : Fin 4) {k : Nat} (hk : k < p.count s0 d * p.H)
    (hwLt : l * 27 + 14 + (localRankOf s0).val < g.pEmit d) :
    g.deliv (.fwd l s0 d) = true ∧
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history (p.recvDataCell l s0 d k)
      (g.delivIdx (.fwd l s0 d)) (g.pEmitIdx d (l * 27 + 14 + (localRankOf s0).val)) := by
  let rl := relayOf s0 (nodeOf d)
  have hrlEq : rankOf (nodeOf d) (localRankOf s0) = rl := rfl
  obtain ⟨hsigLt, hrf⟩ := readsFrom_fwdSig_push inv l d (localRankOf s0) hwLt
  rw [hrlEq] at hsigLt hrf
  obtain ⟨_, hatW⟩ := inv.pEmitAt d (l * 27 + 14 + (localRankOf s0).val) hwLt
  have hevW : (pushRepStep p d ((l * 27 + 14 + (localRankOf s0).val) / 27)
      ⟨(l * 27 + 14 + (localRankOf s0).val) % 27, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨pushCta d, .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf s0) with hlr | hlr
    · simp only [hlr, Fin.val_zero, Nat.add_zero]
      have h1 : (l * 27 + 14) / 27 = l := by omega
      have h2 : (l * 27 + 14) % 27 = 14 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
    · simp only [hlr, Fin.val_one]
      have h1 : (l * 27 + 14 + 1) / 27 = l := by omega
      have h2 : (l * 27 + 14 + 1) % 27 = 15 := by omega
      simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, waitMode, FwdFlags.repaired]
  let qStep := l * 59 + (if localRankOf d = 0 then 36 else 40)
  let qN := 4 * l + (if localRankOf d = 0 then 2 else 4)
  have hqInfo : qStep < g.mEmit rl ∧ g.deliv (.fwd l s0 d) = true ∧
      g.delivIdx (.fwd l s0 d) < g.mEmitIdx rl qStep ∧
      g.mEmitIdx rl qStep < g.mEmitIdx rl (l * 59 + if localRankOf d = 0 then 37 else 41) := by
    have hs0Eq : rankOf (nodeOf s0) (localRankOf rl) = s0 := by simp [rl, relayOf]
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, hld, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 0 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet0 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
    · simp only [qStep, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsigLt ⊢
      have hdEq : rankOf (nodeOf rl) 1 = d := by simp [rl, relayOf, ← hld]
      obtain ⟨hd, hlt⟩ := inv.ordFwdQuiet1 l rl (nodeOf s0) (by omega)
      rw [hs0Eq, hdEq] at hd hlt
      exact ⟨by omega, hd, hlt, mEmitIdx_lt_of_lt inv (by omega) hsigLt⟩
  obtain ⟨hqLt, hd, hdq, hqr⟩ := hqInfo
  obtain ⟨_, _, _, _, hdelAt⟩ := inv.delivAt (.fwd l s0 d) hd
  obtain ⟨_, hatQ⟩ := inv.mEmitAt rl qStep hqLt
  obtain ⟨_, hatR⟩ := inv.mEmitAt rl (l * 59 + if localRankOf d = 0 then 37 else 41) hsigLt
  have hevQ : (metaNoIntraRepStep p rl (qStep / 59) ⟨qStep % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .wait (.delivered (metaCta rl)) .ge qN (.shmem .acquire), .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [qStep, qN, hld, ↓reduceIte]
      have h1 : (l * 59 + 36) / 59 = l := by omega
      have h2 : (l * 59 + 36) % 59 = 36 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired]
    · simp only [qStep, qN, hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 59 + 40) / 59 = l := by omega
      have h2 : (l * 59 + 40) % 59 = 40 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired]
  have hevR : (metaNoIntraRepStep p rl ((l * 59 + if localRankOf d = 0 then 37 else 41) / 59)
      ⟨(l * 59 + if localRankOf d = 0 then 37 else 41) % 59, Nat.mod_lt _ (by decide)⟩).emit =
      ⟨metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩, .noValue⟩ := by
    rcases fin2_cases (localRankOf d) with hld | hld
    · simp only [hld, ↓reduceIte]
      have h1 : (l * 59 + 37) / 59 = l := by omega
      have h2 : (l * 59 + 37) % 59 = 37 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
    · simp only [hld, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
      have h1 : (l * 59 + 41) / 59 = l := by omega
      have h2 : (l * 59 + 41) % 59 = 41 := by omega
      simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, rl, relayOf, ← hld]
  refine ⟨hd, .single ⟨_, _, hdelAt, hatW, Nat.lt_trans (Nat.lt_trans hdq hqr) hrf.1,
    Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ?_)))))⟩⟩
  refine ⟨metaCta rl, fwdPut l p s0 d, (tagInitIdx59 g) (.fwd l s0 d), g.mEmitIdx rl qStep,
    g.mEmitIdx rl (l * 59 + if localRankOf d = 0 then 37 else 41), metaCta rl, pushCta d,
    .wait (.word (fwdSigCell d (localRankOf s0))) .ge 1 (.shmem .acquire),
    hdelAt, ?_, ⟨⟨.delivered (metaCta rl), .add, 1, .shmem .release⟩, rfl, rfl⟩,
    ?_, hqr, by rw [hatQ]; rfl, by rw [hatR]; rfl, rfl,
    by rw [hatW, hevW]; rfl, Or.inr rfl, Or.inr ?_⟩
  · simp only [fwdPut, List.mem_map, List.mem_range]; exact ⟨k, hk, rfl⟩
  · exact ⟨metaCta rl, .complete (fwdPut l p s0 d), metaCta rl, .delivered (metaCta rl), 1,
      .shmem .release, .ge, qN, .shmem .acquire, hdq,
      by rw [hdelAt]; rfl, rfl, by rw [hatQ, hevQ]; rfl, Or.inl rfl, fun h => h,
      fun mid x _ _ hmid => all_onlyAddsTo_delivered inv (metaCta rl) hmid, ⟨rfl, rfl, Or.inl rfl⟩⟩
  · exact ⟨(metaCta rl, .bump ⟨.word (fwdSigCell d (localRankOf s0)), .add, 1, .shmem .release⟩),
      .word (fwdSigCell d (localRankOf s0)), .shmem .release,
      by rw [hatR, hevR]; rfl, rfl, hrf,
      ⟨.word (fwdSigCell d (localRankOf s0)), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr rfl⟩⟩⟩

/-! ### Public C8 Signal Reuse Theorems (Owner 9.7 Q4 (b) & 9.8 Q2 (c), strictly `.ownRank`) -/

/-- **C8 Zeroing Mode Discipline (Owner 9.7 Q4 (b)):**
1. Every L139 zeroing step emits `.bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩`, and
2. In every reachable run of `multiForwardingNoIntraBarLaunch K reach p w`, every occurrence accessing any
   signal word `sigCellOf r idx` uses a `.shmem` mode (zero plain stores or loads on signal words). -/
theorem fwdNoIntraBar_c8_zeroing_shmem_only (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaNoIntraRepStep p r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final, Run (multiForwardingNoIntraBarLaunch K reach p w)
        ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final →
      ∀ (i : Nat) (x : Occurrence), final.history[i]? = some x → ∀ r idx k m,
        x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) := by
  refine ⟨fun r l idx => ?_, fun sched final run i x hi r idx k m hacc => ?_⟩
  · have h42 : idx.val < 42 := by have := idx.isLt; omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, idx.isLt, h42, mkStep, FwdFlags.repaired]
  · obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
    exact no_plain_access_sig inv hi r idx hacc

/-- **C8 Cross-Launch Signal Reuse Ordering (`HB` at `reach = .ownRank` and arbitrary `reach`,
Owner 9.7 Q4 (b) + 9.8 Q2 (c)):**
In every reachable run of `multiForwardingNoIntraBarLaunch K reach p w`, for ANY two history occurrences
`i < j` touching `sigCellOf r idx` where `j` is `metaCta r`'s L139 C8 `SET 0` on `sigCellOf r idx`,
EVERY prior occurrence `i` touching `sigCellOf r idx` — whether a prior launch's L139 `SET 0`,
a prior launch's peer signal write (`splitPut`/`offsetPut` delivery, `relaySig`, or `fwdSig`),
or a prior launch's signal wait (by `metaCta r` C3/C4/C12/C14 OR `pushCta r` C12/C14!) —
strictly happens-before `j` at `reach` (including `.ownRank`), using ZERO `CountingEdge`s and
ZERO `intraBar` edges! -/
theorem fwdNoIntraBar_c8_prior_access_hb_next_zero (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {i j : Nat} {xi xj : Occurrence} {k : AccessKind} {m : Mode}
    (hlt : i < j)
    (hi : final.history[i]? = some xi)
    (hj : final.history[j]? = some xj)
    (haccI : xi.access (sigCellOf r idx) k m)
    (hzeroJ : xj = .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) final.history (sigCellOf r idx) i j := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hjId : ∃ lJ, lJ * 59 + idx.val < g.mEmit r ∧ j = g.mEmitIdx r (lJ * 59 + idx.val) := by
    have haccJ : xj.access (sigCellOf r idx) .store (.shmem .release) := by
      rw [hzeroJ]; simp [Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind]
    rcases classify_sig_write inv hj r idx haccJ rfl with
      ⟨lJ, hltJ, rfl⟩ | ⟨_, l', hd', rfl⟩ | ⟨_, _, l', hp', rfl⟩ | ⟨_, l', hm', rfl⟩
    · exact ⟨lJ, hltJ, rfl⟩
    · exfalso; obtain ⟨_, _, _, _, hdel⟩ := inv.delivAt _ hd'; rw [hdel] at hj; cases hj; cases hzeroJ
    · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt _ _ hp'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq] at hzeroJ
      exact absurd hzeroJ.1 (Ne.symm (metaCta_ne_pushCta _ _))
    · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt _ _ hm'; rw [hat] at hj; cases hj
      simp only [Occurrence.issued.injEq, Emission.mk.injEq] at hzeroJ
      rcases fin2_cases (localRankOf r) with hlr | hlr <;> simp [hlr] at hzeroJ <;>
        (have hmod : (l' * 59 + 37) % 59 = 37 := by omega
         have hmod2 : (l' * 59 + 41) % 59 = 41 := by omega
         simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, hmod, hmod2] at hzeroJ)
  obtain ⟨lJ, hltJ, rfl⟩ := hjId
  have hsp : (sigCellOf r idx).space = .global r.val := sigCellOf_space r idx
  by_cases hwr : k.writes = true
  · rcases classify_sig_write inv hi r idx haccI hwr with
      ⟨lI, hltI, rfl⟩ | ⟨h8, lI, hdI, rfl⟩ | ⟨h8, h10, lI, hpI, rfl⟩ | ⟨h10, lI, hmI, rfl⟩
    · have hstLt : lI * 59 + idx.val < lJ * 59 + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; omega
        · have := mEmitIdx_lt_of_lt inv hgt hltI; omega
      exact hb_po_meta_emits inv _ hstLt hltJ
    · let s0 : Fin 4 := ⟨idx.val / 2, by omega⟩
      let kk : Fin 2 := ⟨idx.val % 2, by omega⟩
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).1 h8 hdI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * 59 + idx.val < lI * 59 + 12 by have := idx.isLt; omega) hopen.1
        omega
      have hmwLt : lI * 59 + 24 + 2 * s0.val + kk.val < lJ * 59 + idx.val := by
        have := s0.isLt; have := kk.isLt; omega
      have h1 := (hb_metaSig_meta inv lI r s0 kk (sigCellOf r idx) hsp (Nat.lt_trans hmwLt hltJ)).2
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hmwLt hltJ)
    · let sn : Fin 2 := ⟨idx.val - 8, by omega⟩
      let s0 := rankOf sn (localRankOf r)
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).2.1 h8 h10 hpI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * 59 + idx.val < lI * 59 + 12 by have := idx.isLt; omega) hopen.1
        omega
      have hrwLt : lI * 59 + 32 + sn.val < lJ * 59 + idx.val := by have := sn.isLt; omega
      obtain ⟨_, hrf⟩ := readsFrom_relaySig inv lI r sn (Nat.lt_trans hrwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.pEmitAt s0 (lI * 27 + if nodeOf r = 0 then 6 else 11) hpI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * 59 + 32 + sn.val) (Nat.lt_trans hrwLt hltJ)
      have hevR : (pushRepStep p s0 ((lI * 27 + if nodeOf r = 0 then 6 else 11) / 27)
          ⟨(lI * 27 + if nodeOf r = 0 then 6 else 11) % 27, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨pushCta s0, .bump ⟨.word (relaySigCell r sn), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (nodeOf r) with hnr | hnr
        · simp only [hnr, ↓reduceIte]
          have h1 : (lI * 27 + 6) / 27 = lI := by omega
          have h2 : (lI * 27 + 6) % 27 = 6 := by omega
          simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, s0, relayOf, ← hnr]
        · simp only [hnr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1 : (lI * 27 + 11) / 27 = lI := by omega
          have h2 : (lI * 27 + 11) % 27 = 11 := by omega
          simp [h1, h2, pushRepStep, pushFlagStep, pushStepKind, mkStep, FwdFlags.repaired, s0, relayOf, ← hnr]
      have hevW : (metaNoIntraRepStep p r ((lI * 59 + 32 + sn.val) / 59)
          ⟨(lI * 59 + 32 + sn.val) % 59, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta r, .wait (.word (relaySigCell r sn)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases sn with hsn | hsn
        · simp only [hsn, Fin.val_zero, Nat.add_zero]
          have h1 : (lI * 59 + 32) / 59 = lI := by omega
          have h2 : (lI * 59 + 32) % 59 = 32 := by omega
          simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
        · simp only [hsn, Fin.val_one]
          have h1 : (lI * 59 + 32 + 1) / 59 = lI := by omega
          have h2 : (lI * 59 + 32 + 1) % 59 = 33 := by omega
          simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
      have h1 : HB (multiForwardingNoIntraBarLaunch K reach p w) final.history (sigCellOf r idx)
          (g.pEmitIdx s0 (lI * 27 + if nodeOf r = 0 then 6 else 11)) (g.mEmitIdx r (lI * 59 + 32 + sn.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (relaySigCell r sn)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (relaySigCell r sn), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hrwLt hltJ)
    · let srcLr : Fin 2 := ⟨idx.val - 10, by have := idx.isLt; omega⟩
      let rl := rankOf (nodeOf r) srcLr
      have hlLt : lI < lJ := by
        by_contra hge
        have hopen := (sig_zero_lt_write inv r idx lI).2.2 h10 hmI
        have hle := mEmitIdx_lt_of_lt inv (show lJ * 59 + idx.val < lI * 59 + 12 by have := idx.isLt; omega) hopen.1
        omega
      have hfwLt : lI * 59 + 44 + srcLr.val < lJ * 59 + idx.val := by have := srcLr.isLt; omega
      obtain ⟨_, hrf⟩ := readsFrom_fwdSig_meta inv lI r srcLr (Nat.lt_trans hfwLt hltJ)
      obtain ⟨_, hatR⟩ := inv.mEmitAt rl (lI * 59 + if localRankOf r = 0 then 37 else 41) hmI
      obtain ⟨_, hatW⟩ := inv.mEmitAt r (lI * 59 + 44 + srcLr.val) (Nat.lt_trans hfwLt hltJ)
      have hevR : (metaNoIntraRepStep p rl ((lI * 59 + if localRankOf r = 0 then 37 else 41) / 59)
          ⟨(lI * 59 + if localRankOf r = 0 then 37 else 41) % 59, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta rl, .bump ⟨.word (fwdSigCell r srcLr), .add, 1, .shmem .release⟩, .noValue⟩ := by
        rcases fin2_cases (localRankOf r) with hlr | hlr
        · simp only [hlr, ↓reduceIte]
          have h1 : (lI * 59 + 37) / 59 = lI := by omega
          have h2 : (lI * 59 + 37) % 59 = 37 := by omega
          simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, rl, ← hlr]
        · simp only [hlr, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]
          have h1 : (lI * 59 + 41) / 59 = lI := by omega
          have h2 : (lI * 59 + 41) % 59 = 41 := by omega
          simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, rl, ← hlr]
      have hevW : (metaNoIntraRepStep p r ((lI * 59 + 44 + srcLr.val) / 59)
          ⟨(lI * 59 + 44 + srcLr.val) % 59, Nat.mod_lt _ (by decide)⟩).emit =
          ⟨metaCta r, .wait (.word (fwdSigCell r srcLr)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        rcases fin2_cases srcLr with hlr | hlr
        · simp only [hlr, Fin.val_zero, Nat.add_zero]
          have h1 : (lI * 59 + 44) / 59 = lI := by omega
          have h2 : (lI * 59 + 44) % 59 = 44 := by omega
          simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
        · simp only [hlr, Fin.val_one]
          have h1 : (lI * 59 + 44 + 1) / 59 = lI := by omega
          have h2 : (lI * 59 + 44 + 1) % 59 = 45 := by omega
          simp [h1, h2, metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, waitMode, FwdFlags.repaired]
      have h1 : HB (multiForwardingNoIntraBarLaunch K reach p w) final.history (sigCellOf r idx)
          (g.mEmitIdx rl (lI * 59 + if localRankOf r = 0 then 37 else 41)) (g.mEmitIdx r (lI * 59 + 44 + srcLr.val)) := by
        apply SyncEdge.hb_of_readsFrom (c := .word (fwdSigCell r srcLr)) (m := .shmem .release) _
          (by rw [hatR, hevR]; rfl) (by rw [hatW, hevW]; rfl) rfl hrf
        exact ⟨.word (fwdSigCell r srcLr), .shmem .release, .shmem .acquire, rfl, rfl, ⟨rfl, rfl, Or.inr hsp⟩⟩
      exact Relation.TransGen.trans h1 (hb_po_meta_emits inv _ hfwLt hltJ)
  · rcases inv.histExhaust i xi hi with ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨r', k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.mSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.mEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hrEq : r' = r := by
        simp only [Occurrence.access] at haccI
        unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at haccI
        generalize metaStepKind (embedNoIntra ⟨k' % 59, Nat.mod_lt _ (by decide)⟩) = kind at haccI
        cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at haccI <;> (try split_ifs at haccI) <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at haccI
        all_goals
          first
          | (rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr)
          | (rcases haccI with ⟨_, hcell, _⟩
             have hsp' := congrArg Addr.space hcell
             simp [sigCellOf_space, metaSigCell, relaySigCell, fwdSigCell] at hsp'
             exact Fin.ext hsp'.symm)
      subst hrEq
      have hstLt : k' < lJ * 59 + idx.val := by
        by_contra hge
        rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hge) with heq | hgt
        · rw [heq] at hlt; omega
        · have := mEmitIdx_lt_of_lt inv hgt hk'; omega
      exact hb_po_meta_emits inv _ hstLt hltJ
    · exfalso; obtain ⟨o, ho⟩ := no_plain_access_sig inv hi r idx haccI
      obtain ⟨_, _, _, hat, _⟩ := inv.pSegAt r' k' hk'; rw [hat] at hi; cases hi
      rcases occ_access_segment haccI with ⟨_, hm, _⟩ | ⟨_, hm, _⟩ <;> rw [hm] at ho <;> cases ho
    · obtain ⟨_, hat⟩ := inv.pEmitAt r' k' hk'; rw [hat] at hi; cases hi
      have hval := pushStepKind_stepVal ⟨k' % 27, Nat.mod_lt _ (by decide)⟩
      simp only [Occurrence.access] at haccI
      unfold pushRepStep pushFlagStep at haccI
      have hPushInfo : r' = r ∧ 14 ≤ k' % 27 ∧ k' % 27 < 24 := by
        cases hkind : pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ <;>
          rw [hkind] at hval haccI <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at haccI <;>
          simp [mkStep, Event.accesses, Bump.accesses, SignalOp.kind, gridBar, dataPut] at haccI
        · rcases haccI with ⟨rfl, _, _⟩; exact absurd rfl hwr
        · rename_i srcLr
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [sigCellOf_space, fwdSigCell] at hsp'
          simp [PushStepKind.stepVal] at hval; have := srcLr.isLt
          exact ⟨Fin.ext hsp'.symm, by omega, by omega⟩
        · rename_i src kk
          rcases haccI with ⟨_, hcell, _⟩
          have hsp' := congrArg Addr.space hcell
          simp [sigCellOf_space, metaSigCell] at hsp'
          simp [PushStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt
          exact ⟨Fin.ext hsp'.symm, by omega, by omega⟩
      obtain ⟨rfl, h14, h24⟩ := hPushInfo
      have hlLt : k' / 27 < lJ := by
        by_contra hge
        have hm44 := (inv.ordGr2P (k' / 27) r' (by omega)).1
        have h4413 := (inv.ordGr2P (k' / 27) r' (by omega)).2
        have h13k' := pEmitIdx_lt_of_lt inv (show (k' / 27) * 27 + 13 < k' by omega) hk'
        have hj44 := mEmitIdx_lt_of_lt inv (show lJ * 59 + idx.val < (k' / 27) * 59 + 42 by have := idx.isLt; omega) hm44
        omega
      have h58Lt : (k' / 27) * 59 + 56 < lJ * 59 + idx.val := by omega
      have hgr3 := hb_gridBar_p2m inv (sigCellOf r' idx) r' (k' / 27) 2 (Nat.lt_trans h58Lt hltJ)
      have h25Eq : gridPushStep (3 * (k' / 27) + (2 : Fin 3).val) = (k' / 27) * 27 + 25 := by
        unfold gridPushStep; simp [show (3 * (k' / 27) + 2) / 3 = k' / 27 by omega, show (3 * (k' / 27) + 2) % 3 = 2 by omega]
      rw [h25Eq] at hgr3
      have hp25 : (k' / 27) * 27 + 25 < g.pEmit r' := (inv.ordGr3M (k' / 27) r' (Nat.lt_trans h58Lt hltJ)).1
      have hpo1 := hb_po_push_emits inv (sigCellOf r' idx) (show k' < (k' / 27) * 27 + 25 by omega) hp25
      have hpo2 := hb_po_meta_emits inv (sigCellOf r' idx) h58Lt hltJ
      exact Relation.TransGen.trans (Relation.TransGen.trans hpo1 hgr3) hpo2
    · exfalso; obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
      simp only [Occurrence.access] at haccI
      cases tag with
      | split _ _ _ =>
        simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_sig h.symm (by simp [recvSplitsCell]))
        · exact False.elim (addr_ne_sig h.symm (by simp [inSplitsCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | offset _ _ _ =>
        simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
          List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
          List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨rfl, _, _⟩
        · exact False.elim (addr_ne_sig h.symm (by simp [recvOffsetsCell]))
        · exact False.elim (addr_ne_sig h.symm (by simp [perNodeOffCell]))
        · simp [AccessKind.writes, SignalOp.kind] at hwr
      | data _ _ _ =>
        simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))
        · exact False.elim (addr_ne_sig h (by simp [Params.sendDataCell, inputCell]))
      | fwd _ _ _ =>
        simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
          Option.getD_some, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at haccI
        rcases haccI with ⟨_, ⟨_, _, rfl⟩, _, h, _⟩ | ⟨_, ⟨_, _, rfl⟩, _, h, _⟩
        · exact False.elim (addr_ne_sig h (by simp [Params.recvDataCell, recvCell]))
        · exact False.elim (addr_ne_sig h (by simp [Params.relayDataCell, relayCell]))

/-- **C8 Same-Launch Opening-Barrier Ordering (Owner 9.7 Q4 (b)):**
In every reachable run of `multiForwardingNoIntraBarLaunch K reach p w`, for every launch `l` and every
peer signal write `j` on `sigCellOf r idx`, `metaCta r`'s L139 C8 `SET 0` on `sigCellOf r idx`
occurs at an earlier history index `i < j`. This is history order, not happens-before; the proof
gets it through the L142 opening PE barrier. Signal words therefore start at `0` in every launch
even from arbitrary dirty initial values. -/
theorem fwdNoIntraBar_c8_zero_before_peer_write (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final)
    {r : Fin 4} {idx : Fin 12} {j : Nat} {xj : Occurrence} {k : AccessKind} {m : Mode}
    (hj : final.history[j]? = some xj)
    (haccJ : xj.access (sigCellOf r idx) k m) (hwr : k.writes = true)
    (hnotZero : xj ≠ .issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :
    ∃ i < j, final.history[i]? = some (.issued (metaCta r)
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hzeroAt : ∀ l, l * 59 + 12 < g.mEmit r →
      final.history[g.mEmitIdx r (l * 59 + idx.val)]? = some (.issued (metaCta r)
        ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) := by
    intro l h12
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * 59 + idx.val) (by have := idx.isLt; omega)
    have hmod : (l * 59 + idx.val) % 59 = idx.val := by have := idx.isLt; omega
    rw [hat]; have h42 : idx.val < 42 := by have := idx.isLt; omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, hmod, idx.isLt, h42]
  rcases classify_sig_write inv hj r idx haccJ hwr with
    ⟨l, hlt, rfl⟩ | ⟨h8, l, hd, rfl⟩ | ⟨h8, h10, l, hp, rfl⟩ | ⟨h10, l, hm, rfl⟩
  · exfalso; apply hnotZero
    obtain ⟨_, hat⟩ := inv.mEmitAt r (l * 59 + idx.val) hlt
    rw [hat] at hj; cases hj
    have hmod : (l * 59 + idx.val) % 59 = idx.val := by have := idx.isLt; omega
    have h42 : idx.val < 42 := by have := idx.isLt; omega
    simp [metaNoIntraRepStep, metaNoIntraStep, metaFlagStep, embedNoIntra, metaStepKind, mkStep, FwdFlags.repaired, hmod, idx.isLt, h42]
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).1 h8 hd
    exact ⟨g.mEmitIdx r (l * 59 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).2.1 h8 h10 hp
    exact ⟨g.mEmitIdx r (l * 59 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩
  · obtain ⟨h12, hlt1, hlt2⟩ := (sig_zero_lt_write inv r idx l).2.2 h10 hm
    exact ⟨g.mEmitIdx r (l * 59 + idx.val), Nat.lt_trans hlt1 hlt2, hzeroAt l h12⟩

/-! ### Public Event-Level P8 Metadata Agreement Theorems -/

/-- P8 metadata agreement at completion of `multiForwardingNoIntraBarLaunch K reach` (`0 < K`):
both `CountsAgree (K - 1) p final.mem` and `OffsetsAgree (K - 1) p final.mem` hold. -/
theorem fwdNoIntraBar_p8_complete (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree (K - 1) p final.mem ∧ OffsetsAgree (K - 1) p final.mem := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hmDone : ∀ d : Fin 4, g.mSeg d = K * 59 + 1 ∧ g.mEmit d = K * 59 := fun d => by
    rcases inv.pcMeta d with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hseg, _⟩
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta d)] at hpc; cases hpc
    · exact ⟨hseg, he⟩
  refine ⟨fun d s0 => ?_, fun d s0 => ?_⟩
  · have hd : g.deliv (.split (K - 1) s0 d) = true :=
      (inv.ordMetaWait (K - 1) d s0 0 (by have := (hmDone d).2; have := s0.isLt; omega)).1
    have h32 : 32 < g.mSeg d := by have := (hmDone d).1; omega
    exact ⟨inv.memRecvSplits (K - 1) d s0 hd, inv.memOutSplits d s0 h32⟩
  · have hd : g.deliv (.offset (K - 1) s0 d) = true :=
      (inv.ordMetaWait (K - 1) d s0 1 (by have := (hmDone d).2; have := s0.isLt; omega)).1
    have h32 : 32 < g.mSeg d := by have := (hmDone d).1; omega
    exact ⟨inv.memRecvOffsets (K - 1) d s0 hd, inv.memOutOff d s0 h32⟩

theorem forwardingNoIntraBar_p8_complete (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingNoIntraBarLaunch reach p w) ((forwardingNoIntraBarLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree 0 p final.mem ∧ OffsetsAgree 0 p final.mem :=
  fwdNoIntraBar_p8_complete 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

/-! ### Zero-`CountingEdge`, Zero-`intraBar` DRF (`fwdNoIntraBar_drf` & `forwardingNoIntraBar_drf`) -/

private inductive PlainWriteKind (p : Params) (g : Ghost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r d : Fin 4) (hm : l * 59 + 14 < g.mSeg r) (hi : i = g.mSegIdx r (l * 59 + 14))
      (hq : q = perNodeOffCell r d ∨ q = inOffCell r d)
  | computeOut (l : Nat) (d s0 : Fin 4) (hm : l * 59 + 32 < g.mSeg d) (hi : i = g.mSegIdx d (l * 59 + 32))
      (hq : q = outSplitsCell d s0 ∨ q = outOffCell d s0)
  | localCopy0 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 0) (hkk : kk < p.count s0 d * p.H)
      (hm : l * 59 + 54 < g.mSeg d) (hi : i = g.mSegIdx d (l * 59 + 54)) (hq : q = p.outputDataCell s0 d kk)
  | localCopy1 (l : Nat) (d s0 : Fin 4) (kk : Nat) (hlr : localRankOf s0 = 1) (hkk : kk < p.count s0 d * p.H)
      (hp : l * 27 + 24 < g.pSeg d) (hi : i = g.pSegIdx d (l * 27 + 24)) (hq : q = p.outputDataCell s0 d kk)
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = recvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = recvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d)) (hq : q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d)) (hq : q = p.recvDataCell l s0 d kk)

private inductive PlainAccessKind (p : Params) (g : Ghost) (i : Nat) (q : Addr) : Prop
  | buildMeta (l : Nat) (r : Fin 4) (hm : l * 59 + 14 < g.mSeg r) (hi : i = g.mSegIdx r (l * 59 + 14))
      (hq : (∃ d, q = inSplitsCell r d) ∨ (∃ d, q = perNodeOffCell r d) ∨ (∃ d, q = inOffCell r d))
  | computeOut (l : Nat) (d : Fin 4) (hm : l * 59 + 32 < g.mSeg d) (hi : i = g.mSegIdx d (l * 59 + 32))
      (hq : (∃ s0, q = recvSplitsCell l d s0) ∨ (∃ s0, q = recvOffsetsCell l d s0) ∨
            (∃ s0, q = outSplitsCell d s0) ∨ (∃ s0, q = outOffCell d s0))
  | localCopy0 (l : Nat) (d : Fin 4) (hm : l * 59 + 54 < g.mSeg d) (hi : i = g.mSegIdx d (l * 59 + 54))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 0)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 0)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.recvDataCell l (rankOf sn 0) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 0) d * p.H ∧ q = p.outputDataCell (rankOf sn 0) d kk))
  | readMetaPush (l : Nat) (r d : Fin 4) (stOff : Nat) (hst : 2 ≤ stOff ∧ stOff ≤ 8)
      (hp : l * 27 + stOff < g.pSeg r) (hi : i = g.pSegIdx r (l * 27 + stOff))
      (hq : q = inSplitsCell r d ∨ q = inOffCell r d ∨ q = perNodeOffCell r d)
  | localCopy1 (l : Nat) (d : Fin 4) (hp : l * 27 + 24 < g.pSeg d) (hi : i = g.pSegIdx d (l * 27 + 24))
      (hq : (∃ sn : Fin 2, q = outSplitsCell d (rankOf sn 1)) ∨
            (∃ sn : Fin 2, q = outOffCell d (rankOf sn 1)) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.recvDataCell l (rankOf sn 1) d kk) ∨
            (∃ (sn : Fin 2) (kk : Nat), kk < p.count (rankOf sn 1) d * p.H ∧ q = p.outputDataCell (rankOf sn 1) d kk))
  | splitDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.split l s0 d) = true)
      (hi : i = g.delivIdx (.split l s0 d)) (hq : q = inSplitsCell s0 d ∨ q = recvSplitsCell l d s0)
  | offsetDeliv (l : Nat) (s0 d : Fin 4) (hd : g.deliv (.offset l s0 d) = true)
      (hi : i = g.delivIdx (.offset l s0 d)) (hq : q = perNodeOffCell s0 d ∨ q = recvOffsetsCell l d s0)
  | dataDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.data l s0 d) = true) (hi : i = g.delivIdx (.data l s0 d))
      (hq : q = p.sendDataCell s0 d kk ∨ q = p.relayDataCell l s0 d kk)
  | fwdDeliv (l : Nat) (s0 d : Fin 4) (kk : Nat) (hkk : kk < p.count s0 d * p.H)
      (hd : g.deliv (.fwd l s0 d) = true) (hi : i = g.delivIdx (.fwd l s0 d))
      (hq : q = p.relayDataCell l s0 d kk ∨ q = p.recvDataCell l s0 d kk)

private theorem classify_plain_write {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m) (hwr : k.writes = true) :
    PlainWriteKind p g i q ∨ (∃ r idx, q = sigCellOf r idx) := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStep_seg_eq] at hseg
      split_ifs at hseg with h14 h32 h56
      · dsimp only at h14
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 59; have hkEq : l * 59 + 14 = k' := by omega
          simp only [buildMetaSeg, buildMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨d, rfl | rfl⟩
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.buildMeta l r d (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h32
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 59; have hkEq : l * 59 + 32 = k' := by omega
          simp only [computeOutMetaSeg, computeOutMetaWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨s0, rfl | rfl⟩
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inl rfl))
          · exact Or.inl (.computeOut l r s0 (by rw [hkEq]; exact hk') (by rw [hkEq]) (Or.inr rfl))
      · dsimp only at h56
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 59; have hkEq : l * 59 + 54 = k' := by omega
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy0 l r (rankOf sn 0) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hacc
    generalize metaStepKind (embedNoIntra ⟨k' % 59, Nat.mod_lt _ (by decide)⟩) = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩; exact Or.inr ⟨r, _, rfl⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨10 + (localRankOf r).val, by omega⟩, (sigCellOf_fwd _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg with h2 h3 h7 h8 h24
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · simp [readMetaForPushSeg, readOnlySeg] at hmem
      · dsimp only at h24
        rcases hseg with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
        · simp [AccessKind.writes] at hwr
        · let l := k' / 27; have hkEq : l * 27 + 24 = k' := by omega
          simp only [localCopySeg, localCopyWrites, Set.mem_setOf_eq] at hmem
          rcases hmem with ⟨sn, kk, hkk, rfl⟩
          exact Or.inl (.localCopy1 l r (rankOf sn 1) kk (by simp) hkk (by rw [hkEq]; exact hk') (by rw [hkEq]) rfl)
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc
    generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    · rcases hacc with ⟨_, rfl, _⟩
      exact Or.inr ⟨_, ⟨8 + (nodeOf r).val, by omega⟩, (sigCellOf_relay _ _).symm⟩
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
    · rcases hacc with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hwr
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.splitDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, ⟨s0.val * 2 + 0, by have := s0.isLt; omega⟩, (sigCellOf_meta d s0 0).symm⟩
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨_, rfl, _⟩
      · exact Or.inl (.offsetDeliv l s0 d hd rfl rfl)
      · simp [AccessKind.writes] at hwr
      · exact Or.inr ⟨d, ⟨s0.val * 2 + 1, by have := s0.isLt; omega⟩, (sigCellOf_meta d s0 1).symm⟩
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.dataDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, _, rfl, _, _⟩
      · exact Or.inl (.fwdDeliv l s0 d kk hkk hd rfl rfl)
      · simp [AccessKind.writes] at hwr

private theorem classify_access_nonSig {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : s.history[i]? = some x) (hacc : x.access q k m)
    (hns : q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
           q.region ≠ ("fwd_signal" : RegionName)) :
    PlainAccessKind p g i q := by
  rcases inv.histExhaust i x hi with ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨r, k', hk', rfl⟩ | ⟨tag, hd, rfl⟩
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.mSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [metaRepStep_seg_eq] at hseg
      split_ifs at hseg with h14 h32 h56
      · dsimp only at h14
        let l := k' / 59; have hkEq : l * 59 + 14 = k' := by omega
        refine .buildMeta l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨d, rfl⟩⟩ | ⟨_, _, ⟨d, rfl | rfl⟩⟩
        · exact Or.inl ⟨d, rfl⟩
        · exact Or.inr (Or.inl ⟨d, rfl⟩)
        · exact Or.inr (Or.inr ⟨d, rfl⟩)
      · dsimp only at h32
        let l := k' / 59; have hkEq : l * 59 + 32 = k' := by omega
        refine .computeOut l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨s0, rfl | rfl⟩⟩ | ⟨_, _, ⟨s0, rfl | rfl⟩⟩
        · exact Or.inl ⟨s0, rfl⟩
        · exact Or.inr (Or.inl ⟨s0, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨s0, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨s0, rfl⟩))
      · dsimp only at h56
        let l := k' / 59; have hkEq : l * 59 + 54 = k' := by omega
        refine .localCopy0 l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩⟩ | ⟨_, _, ⟨sn, kk, hkk, rfl⟩⟩
        · exact Or.inl ⟨sn, rfl⟩
        · exact Or.inr (Or.inl ⟨sn, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨sn, kk, hkk, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨sn, kk, hkk, rfl⟩))
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · exfalso; obtain ⟨_, hat⟩ := inv.mEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hacc; generalize metaStepKind (embedNoIntra ⟨k' % 59, Nat.mod_lt _ (by decide)⟩) = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, peBar, intraBar, gridBar, splitPut, offsetPut, fwdPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩
    all_goals (try unfold sigCellOf at hns; split_ifs at hns) <;>
      simp [metaSigCell, relaySigCell, fwdSigCell] at hns
  · obtain ⟨_, R, W, hat, hRW⟩ := inv.pSegAt r k' hk'; rw [hat] at hi; cases hi
    have hseg := occ_access_segment hacc
    rcases hRW with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
    · rw [pushRepStep_seg_eq] at hseg
      split_ifs at hseg with h2 h3 h7 h8 h24
      · dsimp only at h2; let l := k' / 27; have hkEq : l * 27 + 2 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 0) 2 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h3; let l := k' / 27; have hkEq : l * 27 + 3 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 0 1) 3 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h7; let l := k' / 27; have hkEq : l * 27 + 7 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 0) 7 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h8; let l := k' / 27; have hkEq : l * 27 + 8 = k' := by omega
        simp only [readMetaForPushSeg, readOnlySeg, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false, and_false, or_false] at hseg
        exact .readMetaPush l r (rankOf 1 1) 8 (by omega) (by rw [hkEq]; exact hk') (by rw [hkEq]) hseg.2.2
      · dsimp only at h24; let l := k' / 27; have hkEq : l * 27 + 24 = k' := by omega
        refine .localCopy1 l r (by rw [hkEq]; exact hk') (by rw [hkEq]) ?_
        simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_setOf_eq] at hseg
        rcases hseg with ⟨_, _, ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩⟩ | ⟨_, _, ⟨sn, kk, hkk, rfl⟩⟩
        · exact Or.inl ⟨sn, rfl⟩
        · exact Or.inr (Or.inl ⟨sn, rfl⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨sn, kk, hkk, rfl⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨sn, kk, hkk, rfl⟩))
      · simp only [idleSeg, Set.mem_empty_iff_false, and_false, or_self] at hseg
    · simp only [Set.mem_empty_iff_false, and_false, or_self] at hseg
  · exfalso; obtain ⟨_, hat⟩ := inv.pEmitAt r k' hk'; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    unfold pushRepStep pushFlagStep at hacc; generalize pushStepKind ⟨k' % 27, Nat.mod_lt _ (by decide)⟩ = kind at hacc
    cases kind <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hacc <;> (try split_ifs at hacc) <;>
      simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
    all_goals rcases hacc with ⟨_, rfl, _⟩; simp [metaSigCell, relaySigCell, fwdSigCell] at hns
  · obtain ⟨_, _, _, _, hat⟩ := inv.delivAt tag hd; rw [hat] at hi; cases hi
    simp only [Occurrence.access] at hacc
    cases tag with
    | split l s0 d =>
      simp only [TxTag.transfer, splitPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .splitDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .splitDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigCell] at hns
    | offset l s0 d =>
      simp only [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses, List.map_cons, List.map_nil,
        List.append_assoc, List.cons_append, List.nil_append, Option.map_some, Option.getD_some,
        List.mem_cons, List.not_mem_nil, or_false, ↓reduceIte, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact .offsetDeliv l s0 d hd rfl (Or.inr rfl)
      · exact .offsetDeliv l s0 d hd rfl (Or.inl rfl)
      · exfalso; simp [metaSigCell] at hns
    | data l s0 d =>
      simp only [TxTag.transfer, dataPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .dataDeliv l s0 d kk hkk hd rfl (Or.inl rfl)
    | fwd l s0 d =>
      simp only [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses, ↓reduceIte, Option.map_some,
        Option.getD_some, List.append_nil, List.mem_append, List.mem_map, List.mem_range, Prod.mk.injEq] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩ | ⟨_, ⟨kk, hkk, rfl⟩, _, rfl, _⟩
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inr rfl)
      · exact .fwdDeliv l s0 d kk hkk hd rfl (Or.inl rfl)

private theorem addr_region_ne {q₁ q₂ : Addr} (h : q₁ = q₂) (hne : q₁.region ≠ q₂.region) : False :=
  hne (congrArg Addr.region h)

private theorem ordered_plain_write_access {K reach p w init g s} (hfits : p.FitsRelay)
    (inv : FwdNoIntraInv K reach p w init g s)
    {i j : Nat} {x y : Occurrence} {q : Addr} {k₁ k₂ : AccessKind} {m₁ m₂ : Mode}
    (hne : i ≠ j) (hi : s.history[i]? = some x) (hj : s.history[j]? = some y)
    (hacc1 : x.access q k₁ m₁) (hacc2 : y.access q k₂ m₂)
    (hwr1 : PlainWriteKind p g i q) :
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q i j ∨
    HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q j i := by
  have hb_mseg : ∀ {r a b}, a < b → b < g.mSeg r →
      HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.mSegIdx r a) (g.mSegIdx r b) := by
    intro r a b hab hb
    have hlt := mEmitIdx_lt_mSegIdx inv hab hb
    have h1 := mSegIdx_lt_mEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.mBounds r).2.1; omega)
    obtain ⟨_, _, _, ha, _⟩ := inv.mSegAt r a (by omega)
    obtain ⟨_, _, _, hb', _⟩ := inv.mSegAt r b hb
    exact hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hb_pseg : ∀ {r a b}, a < b → b < g.pSeg r →
      HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.pSegIdx r a) (g.pSegIdx r b) := by
    intro r a b hab hb
    have hlt := pEmitIdx_lt_pSegIdx inv hab hb
    have h1 := pSegIdx_lt_pEmitIdx (r := r) inv (Nat.le_refl a) (by have := (inv.pBounds r).2.1; omega)
    obtain ⟨_, _, _, ha, _⟩ := inv.pSegAt r a (by omega)
    obtain ⟨_, _, _, hb', _⟩ := inv.pSegAt r b hb
    exact hb_po ha hb' (Nat.lt_trans h1 hlt) rfl rfl
  have hgm0 : ∀ l', gridMetaStep (3 * l' + (0 : Fin 3).val) = l' * 59 + 14 := fun l' => by
    unfold gridMetaStep; simp
  have hgm1 : ∀ l', gridMetaStep (3 * l' + (1 : Fin 3).val) = l' * 59 + 42 := fun l' => by
    unfold gridMetaStep; simp [show (3 * l' + 1) / 3 = l' by omega, show (3 * l' + 1) % 3 = 1 by omega]
  have hgp2 : ∀ l', gridPushStep (3 * l' + (2 : Fin 3).val) = l' * 27 + 25 := fun l' => by
    unfold gridPushStep; simp [show (3 * l' + 2) / 3 = l' by omega, show (3 * l' + 2) % 3 = 2 by omega]
  have hb_buildMeta_readPush : ∀ (l l' : Nat) (r : Fin 4) (stOff : Nat),
      2 ≤ stOff → stOff ≤ 8 → l * 59 + 14 < g.mSeg r → l' * 27 + stOff < g.pSeg r →
      HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.mSegIdx r (l * 59 + 14)) (g.pSegIdx r (l' * 27 + stOff)) ∨
      HB (multiForwardingNoIntraBarLaunch K reach p w) s.history q (g.pSegIdx r (l' * 27 + stOff)) (g.mSegIdx r (l * 59 + 14)) := by
    intro l l' r stOff hst1 hst2 hm14 hp'
    by_cases hle : l ≤ l'
    · have hw1 : l' * 27 + 1 < g.pEmit r := by have := (inv.pBounds r).2.1; omega
      have hgr1 := hb_gridBar_m2p inv q r l' 0 hw1
      rw [hgm0 l'] at hgr1
      have hpo1 := hb_po_meta_seg_emit inv q (show l * 59 + 14 ≤ l' * 59 + 14 by omega) (inv.ordGr1P l' r hw1).1
      have hpo2 := hb_po_push_emit_seg inv q (show l' * 27 + 1 < l' * 27 + stOff by omega) hp'
      exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr1 hpo2))
    · have hw58 : l' * 59 + 56 < g.mEmit r := by have := (inv.mBounds r).2.1; omega
      have hgr3 := hb_gridBar_p2m inv q r l' 2 hw58
      rw [hgp2 l'] at hgr3
      have hpo1 := hb_po_push_seg_emit inv q (show l' * 27 + stOff ≤ l' * 27 + 25 by omega) (inv.ordGr3M l' r hw58).1
      have hpo2 := hb_po_meta_emit_seg inv q (show l' * 59 + 56 < l * 59 + 14 by omega) hm14
      exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
  cases hwr1 with
  | buildMeta l r d hm14 hiEq hq =>
    subst hiEq
    rcases hq with rfl | rfl
    · cases classify_access_nonSig inv hj hacc2 (by simp [perNodeOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by omega) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by omega) hm14)
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inSplitsCell]))
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, inOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm14 hp'
      | offsetDeliv l' s0 d' hd' heq hq' =>
        subst heq
        rcases hq' with h | h
        · have hs : s0 = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hs
          have hdd : d' = d := Fin.ext (by have := congrArg Addr.offset h; simp [perNodeOffCell] at this; exact this.symm); subst hdd
          by_cases hle : l ≤ l'
          · obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.offset l' s0 d') hd'
            simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq] at hti
            have hpo := hb_po_meta_seg_emit inv (perNodeOffCell s0 d') (show l * 59 + 14 ≤ l' * 59 + 17 + 2 * d'.val by omega) hti
            have hdel := hb_init_deliv inv (perNodeOffCell s0 d') hd'
            simp only [tagInitIdx59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte] at hdel
            exact Or.inl (Relation.TransGen.trans hpo hdel)
          · have h60 : l' * 59 + 58 < g.mEmit s0 := by have := (inv.mBounds s0).2.1; omega
            have hbar := (hb_peBar_completion_offset inv l' s0 d' h60).2
            have hpo := hb_po_meta_emit_seg inv (perNodeOffCell s0 d') (show l' * 59 + 58 < l * 59 + 14 by omega) hm14
            exact Or.inr (Relation.TransGen.trans hbar hpo)
        · exact False.elim (addr_region_ne h (by simp [perNodeOffCell, recvOffsetsCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [perNodeOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, inSplitsCell, recvSplitsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [perNodeOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
    · cases classify_access_nonSig inv hj hacc2 (by simp [inOffCell]) with
      | buildMeta l' r' hm' heq hq' =>
        subst heq
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
        · exact False.elim (addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · exact False.elim (addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
          · exact Or.inl (hb_mseg (by omega) hm')
          · exact absurd rfl hne
          · exact Or.inr (hb_mseg (by omega) hm14)
      | readMetaPush l' r' d' stOff hst hp' heq hq' =>
        subst heq
        rcases hq' with h | h | h
        · exact False.elim (addr_region_ne h (by simp [inOffCell, inSplitsCell]))
        · have hr : r' = r := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hr
          exact hb_buildMeta_readPush l l' r' stOff hst.1 hst.2 hm14 hp'
        · exact False.elim (addr_region_ne h (by simp [inOffCell, perNodeOffCell]))
      | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
      | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [inOffCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
      | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, inSplitsCell, recvSplitsCell])
      | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, perNodeOffCell, recvOffsetsCell])
      | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
      | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [inOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | computeOut l d s0 hm32 hiEq hq =>
    subst hiEq
    have hns : q.region ≠ ("meta_signal" : RegionName) ∧ q.region ≠ ("relay_signal" : RegionName) ∧
        q.region ≠ ("fwd_signal" : RegionName) := by
      rcases hq with rfl | rfl <;> simp [outSplitsCell, outOffCell]
    cases classify_access_nonSig inv hj hacc2 hns with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, recvSplitsCell, recvOffsetsCell]))
      subst hd
      rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
      · exact Or.inl (hb_mseg (by omega) hm')
      · exact absurd rfl hne
      · exact Or.inr (hb_mseg (by omega) hm32)
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
      subst hd
      by_cases hle : l ≤ l'
      · exact Or.inl (hb_mseg (by omega) hm')
      · exact Or.inr (hb_mseg (by omega) hm32)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      have hd : d' = d := by
        rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> rcases hq with rfl | rfl
        all_goals first
          | exact Fin.ext (Space.global.inj (congrArg Addr.space h)).symm
          | exact False.elim (addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
      subst hd
      by_cases hle : l ≤ l'
      · have hw13 : l' * 27 + 13 < g.pEmit d' := by have := (inv.pBounds d').2.1; omega
        have hgr2 := hb_gridBar_m2p inv q d' l' 1 hw13
        rw [hgm1 l'] at hgr2
        have hpo1 := hb_po_meta_seg_emit inv q (show l * 59 + 32 ≤ l' * 59 + 42 by omega) (inv.ordGr2P l' d' hw13).1
        have hpo2 := hb_po_push_emit_seg inv q (show l' * 27 + 13 < l' * 27 + 24 by omega) hp'
        exact Or.inl (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr2 hpo2))
      · have hw58 : l' * 59 + 56 < g.mEmit d' := by have := (inv.mBounds d').2.1; omega
        have hgr3 := hb_gridBar_p2m inv q d' l' 2 hw58
        rw [hgp2 l'] at hgr3
        have hpo1 := hb_po_push_seg_emit inv q (show l' * 27 + 24 ≤ l' * 27 + 25 by omega) (inv.ordGr3M l' d' hw58).1
        have hpo2 := hb_po_meta_emit_seg inv q (show l' * 59 + 56 < l * 59 + 32 by omega) hm32
        exact Or.inr (Relation.TransGen.trans hpo1 (Relation.TransGen.trans hgr3 hpo2))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, perNodeOffCell, inOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> rcases hq with rfl | rfl <;> exact addr_region_ne h (by simp [outSplitsCell, outOffCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy0 l d s0 kk hlr hkk hm56 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_mseg (by omega) hm')
        · exact absurd rfl hne
        · exact Or.inr (hb_mseg (by omega) hm56)
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | localCopy1 l d s0 kk hlr hkk hp24 hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.outputDataCell, outputCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      exfalso
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨sn, kk', hkk', h⟩
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell])
      · exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell])
      · obtain ⟨hsEq, _, _⟩ := p.outputDataCell_inj hH hkk' hkk h.symm
        have := congrArg localRankOf hsEq; simp [hlr] at this
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, outOffCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.recvDataCell, recvCell]))
      · have hd : d' = d := Fin.ext (Space.global.inj (congrArg Addr.space h)).symm; subst hd
        rcases Nat.lt_trichotomy l l' with hlt | rfl | hgt
        · exact Or.inl (hb_pseg (by omega) hp')
        · exact absurd rfl hne
        · exact Or.inr (hb_pseg (by omega) hp24)
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.outputDataCell, outputCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | splitDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_access_nonSig inv hj hacc2 (by simp [recvSplitsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h
        have hwLt : l * 59 + 24 + 2 * s0.val + 0 < g.mEmit d := by have := (inv.mBounds d).2.1; have := s0.isLt; omega
        have h1 := (hb_metaSig_meta inv l d s0 0 (recvSplitsCell l d s0) rfl hwLt).2
        have hpo := hb_po_meta_emit_seg inv (recvSplitsCell l d s0) (show l * 59 + 24 + 2 * s0.val + 0 < l * 59 + 32 by have := s0.isLt; omega) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, recvOffsetsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, outOffCell]))
    | splitDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [recvSplitsCell, inSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvSplitsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvSplitsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | offsetDeliv l s0 d hd hiEq hq =>
    subst hiEq; subst hq
    cases classify_access_nonSig inv hj hacc2 (by simp [recvOffsetsCell]) with
    | computeOut l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨s', h⟩ | ⟨_, h⟩ | ⟨_, h⟩
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, recvSplitsCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h
        have hwLt : l * 59 + 24 + 2 * s0.val + 1 < g.mEmit d := by have := (inv.mBounds d).2.1; have := s0.isLt; omega
        have h1 := (hb_metaSig_meta inv l d s0 1 (recvOffsetsCell l d s0) rfl hwLt).2
        have hpo := hb_po_meta_emit_seg inv (recvOffsetsCell l d s0) (show l * 59 + 24 + 2 * s0.val + 1 < l * 59 + 32 by have := s0.isLt; omega) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, outOffCell]))
    | offsetDeliv l' s' d' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [recvOffsetsCell, perNodeOffCell]))
      · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, perNodeOffCell, inOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [recvOffsetsCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, inSplitsCell, recvSplitsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])
    | fwdDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [recvOffsetsCell, Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
  | dataDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.relayDataCell, relayCell]) with
    | dataDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hkk' h
        obtain ⟨_, hti, _, _, _⟩ := inv.delivAt (.fwd l s0 d) hd'
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * 59 + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d)) := by
          have := (nodeOf s0).isLt
          rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] at hti <;> omega
        have h1 := (hb_quiet_hop1 inv l s0 d hkk hwLt).2
        have hpo := hb_po_meta_emits inv (p.relayDataCell l s0 d kk)
          (show l * 59 + 32 + (nodeOf s0).val < l * 59 + (if localRankOf d = 0 then 34 else 38) + (nodeOf s0).val by
            rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] <;> omega) hti
        have h2 := hb_init_deliv inv (p.relayDataCell l s0 d kk) hd'
        simp only [tagInitIdx59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte] at h2
        exact Or.inl (Relation.TransGen.trans h1 (Relation.TransGen.trans hpo h2))
      · exact False.elim (addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell]))
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | localCopy0 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, inOffCell, perNodeOffCell])
    | localCopy1 _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, outSplitsCell, outOffCell, Params.recvDataCell, recvCell, Params.outputDataCell, outputCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, perNodeOffCell, recvOffsetsCell])
  | fwdDeliv l s0 d kk hkk hd hiEq hq =>
    subst hiEq; subst hq
    have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
    cases classify_access_nonSig inv hj hacc2 (by simp [Params.recvDataCell, recvCell]) with
    | localCopy0 l' d' hm' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, hsEq, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; subst hsEq
        have hwLt : l * 59 + 44 + (localRankOf (rankOf sn 0)).val < g.mEmit d := by have := (inv.mBounds d).2.1; simp; omega
        have h1 := (hb_quiet_hop2_meta inv l (rankOf sn 0) d hkk hwLt).2
        have hpo := hb_po_meta_emit_seg inv (p.recvDataCell l (rankOf sn 0) d kk) (show l * 59 + 44 + (localRankOf (rankOf sn 0)).val < l * 59 + 54 by simp) hm'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | localCopy1 l' d' hp' heq hq' =>
      subst heq
      rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨sn, kk', hkk', h⟩ | ⟨_, _, _, h⟩
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outSplitsCell]))
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, outOffCell]))
      · obtain ⟨rfl, hsEq, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; subst hsEq
        have hwLt : l * 27 + 14 + (localRankOf (rankOf sn 1)).val < g.pEmit d := by have := (inv.pBounds d).2.1; simp; omega
        have h1 := (hb_quiet_hop2_push inv l (rankOf sn 1) d hkk hwLt).2
        have hpo := hb_po_push_emit_seg inv (p.recvDataCell l (rankOf sn 1) d kk) (show l * 27 + 14 + (localRankOf (rankOf sn 1)).val < l * 27 + 24 by simp) hp'
        exact Or.inl (Relation.TransGen.trans h1 hpo)
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.outputDataCell, outputCell]))
    | fwdDeliv l' s' d' kk' hkk' hd' heq hq' =>
      subst heq
      rcases hq' with h | h
      · exact False.elim (addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]))
      · obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h; exact absurd rfl hne
    | buildMeta _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, perNodeOffCell, inOffCell])
    | computeOut _ _ _ _ hq' => exfalso; rcases hq' with ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell, recvOffsetsCell, outSplitsCell, outOffCell])
    | readMetaPush _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, inOffCell, perNodeOffCell])
    | splitDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, inSplitsCell, recvSplitsCell])
    | offsetDeliv _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, perNodeOffCell, recvOffsetsCell])
    | dataDeliv _ _ _ _ _ _ _ hq' => exfalso; rcases hq' with h | h <;> exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell, Params.relayDataCell, relayCell])

/-- **Zero-`CountingEdge`, Zero-`intraBar` Data-Race Freedom** for `multiForwardingNoIntraBarLaunch K reach`
at EVERY `reach : ShmemReach` (including headline `reach = .ownRank`). -/
theorem fwdNoIntraBar_drf (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (multiForwardingNoIntraBarLaunch K reach p w) init := by
  intro sched final run hrace
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  obtain ⟨i, j, x, y, q, k₁, k₂, m₁, m₂, hij, hi, hj, hacc1, hacc2, hwr, hna, hnhb⟩ := hrace
  have hne : i ≠ j := Nat.ne_of_lt hij
  have hord : HB (multiForwardingNoIntraBarLaunch K reach p w) final.history q i j ∨
      HB (multiForwardingNoIntraBarLaunch K reach p w) final.history q j i := by
    rcases hwr with hwr1 | hwr2
    · rcases classify_plain_write inv hi hacc1 hwr1 with hpw | ⟨r, idx, rfl⟩
      · exact ordered_plain_write_access hfits inv hne hi hj hacc1 hacc2 hpw
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_sig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_sig inv hj r idx hacc2
        exact hna trivial
    · rcases classify_plain_write inv hj hacc2 hwr2 with hpw | ⟨r, idx, rfl⟩
      · exact (ordered_plain_write_access hfits inv hne.symm hj hi hacc2 hacc1 hpw).symm
      · exfalso
        obtain ⟨o₁, rfl⟩ := no_plain_access_sig inv hi r idx hacc1
        obtain ⟨o₂, rfl⟩ := no_plain_access_sig inv hj r idx hacc2
        exact hna trivial
  rcases hord with h1 | h2
  · exact hnhb h1
  · exact Nat.lt_asymm hij h2.lt

theorem forwardingNoIntraBar_drf (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_drf 1 reach p w hfits hinit

/-! ## 9. Fault freedom (`¬ Fault`, `Safe`), drainability, and liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private theorem fireGroup_pending_balance {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs vs} (fg : FireGroup l a m xs final vs) (t : Transfer) :
    (m.trace.countP (fun x => decide (x.2 = .initiate t)) =
      m.trace.countP (fun x => decide (x.2 = .complete t)) +
      m.pending.countP (fun o => decide (o.transfer = t))) →
    (final.trace.countP (fun x => decide (x.2 = .initiate t)) =
      final.trace.countP (fun x => decide (x.2 = .complete t)) +
      final.pending.countP (fun o => decide (o.transfer = t))) := by
  induction fg with
  | nil => exact id
  | @cons s0 x mem pending v xs final vs _ _ _ fire _ ih =>
    intro hbal
    apply ih
    have htr : ({ mem := mem, history := s0.history ++ [Occurrence.issued a x], pending := pending } : Machine).trace =
        s0.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, List.countP_append, List.countP_append]
    cases fire with
    | initiate act t' _ =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      by_cases hEq : t' = t
      · subst hEq; simp only [Event.initiate.injEq, decide_true, ↓reduceIte]; omega
      · simp only [Event.initiate.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
    | load | store | update | fence | wait | bump | discardAdd =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      exact hbal

private theorem trace_pending_balance {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) (t : Transfer) :
    s.trace.countP (fun x => decide (x.2 = .initiate t)) =
      s.trace.countP (fun x => decide (x.2 = .complete t)) +
      s.pending.countP (fun o => decide (o.transfer = t)) := by
  have hgen : ∀ {s0 s1 : Config P} {cs : Schedule}, Run l s0 cs s1 →
      (s0.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s0.trace.countP (fun x => decide (x.2 = .complete t)) +
        s0.pending.countP (fun o => decide (o.transfer = t))) →
      (s1.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s1.trace.countP (fun x => decide (x.2 = .complete t)) +
        s1.pending.countP (fun o => decide (o.transfer = t))) := by
    intro s0 s1 cs r
    induction r with
    | nil => exact id
    | @cons s0 s1 s2 c cs st _ ih =>
      intro hbal
      apply ih
      cases st with
      | @segment a pc seg mem _ _ _ _ _ =>
        have htr : ({ s0 with
            mem := mem
            history := s0.history ++ [Occurrence.segment a (seg.reads s0.mem) (seg.writes s0.mem)]
            pc := Function.update s0.pc a (((l.program a).next pc s0.mem).cursor) } : Config P).trace = s0.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        simpa [htr] using hbal
      | fire _ _ fg =>
        exact fireGroup_pending_balance fg t hbal
      | @deliver pre post o b old hout _ _ _ _ _ _ =>
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil,
          reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hbal ⊢
        rw [hout, List.countP_append, List.countP_cons] at hbal
        by_cases hEq : o.transfer = t
        · subst hEq; simp only [decide_true, ↓reduceIte] at hbal ⊢; omega
        · simp only [Event.complete.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hbal ⊢; omega
  exact hgen run (by simp [Launch.initial, Machine.trace])

private theorem inFlight_implies_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {q : Addr} (hif : InFlight s.trace q) :
    ∃ o ∈ s.pending, q ∈ o.transfer.dst := by
  obtain ⟨t, hpos, hq⟩ := hif
  have hbal := trace_pending_balance run t
  have hcnt : 0 < s.pending.countP (fun o => decide (o.transfer = t)) := by
    unfold Transfer.pending at hpos
    have h1 : s.trace.countP (fun x => x.2 = .initiate t) =
        s.trace.countP (fun x => decide (x.2 = .initiate t)) := rfl
    have h2 : s.trace.countP (fun x => x.2 = .complete t) =
        s.trace.countP (fun x => decide (x.2 = .complete t)) := rfl
    omega
  obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hcnt
  rw [decide_eq_true_eq] at heq
  exact ⟨o, ho, heq ▸ hq⟩

private theorem pending_dst_classify {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {o : Outstanding} (ho : o ∈ s.pending) {q : Addr} (hq : q ∈ o.transfer.dst) :
    (∃ l s0 d, g.deliv (.split l s0 d) = false ∧ q = recvSplitsCell l d s0) ∨
    (∃ l s0 d, g.deliv (.offset l s0 d) = false ∧ q = recvOffsetsCell l d s0) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.data l s0 d) = false ∧ q = p.relayDataCell l s0 d kk) ∨
    (∃ l s0 d kk, kk < p.count s0 d * p.H ∧ g.deliv (.fwd l s0 d) = false ∧ q = p.recvDataCell l s0 d kk) := by
  obtain ⟨tag, _, _, hd, _, htr, _, _⟩ := inv.pendingAll o ho
  rw [htr] at hq
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut] at hq; subst hq; exact Or.inl ⟨l, s0, d, hd, rfl⟩
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut] at hq; subst hq; exact Or.inr (Or.inl ⟨l, s0, d, hd, rfl⟩)
  | data l s0 d =>
    simp [TxTag.transfer, dataPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inl ⟨l, s0, d, kk, hkk, hd, rfl⟩))
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut] at hq; obtain ⟨kk, hkk, rfl⟩ := hq
    exact Or.inr (Or.inr (Or.inr ⟨l, s0, d, kk, hkk, hd, rfl⟩))

private theorem tag_complete_accessible (p : Params) (tag : TxTag) :
    (Event.complete (tag.transfer p)).AccessibleBy isSymm tag.owner := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvSplitsCell, inSplitsCell, metaSigCell, isSymm]
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, recvOffsetsCell, perNodeOffCell, metaSigCell, isSymm]
  | data l s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell, isSymm]
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [AccessibleAt, Accessible, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell, isSymm]

private theorem tag_complete_live {P : Type} (p : Params) (s : Config P) (tag : TxTag) :
    ∀ k q m, (k, q, m) ∈ (Event.complete (tag.transfer p)).accesses → q.space.live s.Running := by
  intro k q m hacc
  cases tag with
  | split l s0 d =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvSplitsCell, inSplitsCell, metaSigCell]
  | offset l s0 d =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      simp [Space.live, recvOffsetsCell, perNodeOffCell, metaSigCell]
  | data l s0 d =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.relayDataCell, relayCell, Params.sendDataCell, inputCell]
  | fwd l s0 d =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ <;>
      simp [Space.live, Params.recvDataCell, recvCell, Params.relayDataCell, relayCell]

private theorem sigZeroCnt_pos_of_ge12 {em : Nat} (h12 : 12 ≤ em) (idx : Fin 12) :
    0 < sigZeroCnt59 em idx := by
  unfold sigZeroCnt59
  have hlt := idx.isLt
  split_ifs <;> omega

private theorem sigCell_count_some {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (r : Fin 4) (idx : Fin 12) (hpos : 0 < sigZeroCnt59 (g.mEmit r) idx) :
    ∃ old, s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount (.word (sigCellOf r idx)) = some old := by
  have hne0 : sigZeroCnt59 (g.mEmit r) idx ≠ 0 := by omega
  refine ⟨if sigWriteCnt59 g r idx = sigZeroCnt59 (g.mEmit r) idx then 1 else 0, ?_⟩
  simp [Machine.count?, inv.memSig r idx, hne0]

private theorem tag_completion_counter {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (tag : TxTag) (hti : (tagInit59 g) tag = true) :
    ∃ b, (tag.transfer p).completion = some b ∧
      (∃ old, s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount b.counter = some old) ∧
      (∀ q, b.counter = .word q → q ∉ (tag.transfer p).dst) := by
  cases tag with
  | split l s0 d =>
    simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq] at hti
    have hd12 : l * 59 + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    let idx12 : Fin 12 := ⟨s0.val * 2 + 0, by have := s0.isLt; omega⟩
    obtain ⟨old, hold⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
    have hsc : sigCellOf d idx12 = metaSigCell d s0 0 := sigCellOf_meta d s0 0
    rw [hsc] at hold
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [TxTag.transfer, splitPut, metaSigCell, recvSplitsCell]⟩
  | offset l s0 d =>
    simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq] at hti
    have hd12 : l * 59 + 12 < g.mEmit d := (inv.ordPeOpen l s0 d (by omega)).1
    let idx12 : Fin 12 := ⟨s0.val * 2 + 1, by have := s0.isLt; omega⟩
    obtain ⟨old, hold⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
    have hsc : sigCellOf d idx12 = metaSigCell d s0 1 := sigCellOf_meta d s0 1
    rw [hsc] at hold
    exact ⟨_, rfl, ⟨old, hold⟩, fun q hq => by cases hq; simp [TxTag.transfer, offsetPut, metaSigCell, recvOffsetsCell]⟩
  | data l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩
  | fwd l s0 d =>
    exact ⟨_, rfl, ⟨_, rfl⟩, fun _ hq => by cases hq⟩

private theorem metaSeg_at (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((multiForwardingNoIntraBarLaunch K reach p w).program (metaCta r)).segment k =
      if k < K * 59 then
        if k % 59 = 14 then buildMetaSeg r
        else if k % 59 = 32 then computeOutMetaSeg (k / 59) r
        else if k % 59 = 54 then localCopySeg (k / 59) p r 0
        else idleSeg (metaCta r)
      else idleSeg (metaCta r) := by
  change (match (planNoIntraOf K FwdFlags.repaired p (metaCta r))[k]? with | some st => st.seg | none => idleSeg (metaCta r)) = _
  simp only [planNoIntraOf, agentRole_metaCta, ↓reduceIte, metaNoIntraPlan_getElem?]
  by_cases hlt : k < K * 59
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using metaRepStep_seg_eq p r (k / 59) ⟨k % 59, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem pushSeg_at (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) (r : Fin 4) (k : Nat) :
    ((multiForwardingNoIntraBarLaunch K reach p w).program (pushCta r)).segment k =
      if k < K * 27 then
        if k % 27 = 2 then readMetaForPushSeg r (rankOf 0 0)
        else if k % 27 = 3 then readMetaForPushSeg r (rankOf 0 1)
        else if k % 27 = 7 then readMetaForPushSeg r (rankOf 1 0)
        else if k % 27 = 8 then readMetaForPushSeg r (rankOf 1 1)
        else if k % 27 = 24 then localCopySeg (k / 27) p r 1
        else idleSeg (pushCta r)
      else idleSeg (pushCta r) := by
  change (match (planNoIntraOf K FwdFlags.repaired p (pushCta r))[k]? with | some st => st.seg | none => idleSeg (pushCta r)) = _
  simp only [planNoIntraOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?]
  by_cases hlt : k < K * 27
  · rw [if_pos hlt, if_pos hlt]; dsimp only
    simpa only [Fin.val_mk] using pushRepStep_seg_eq p r (k / 27) ⟨k % 27, Nat.mod_lt _ (by decide)⟩
  · rw [if_neg hlt, if_neg hlt]

private theorem ready_agent_can_step {K reach p w init g s sched}
    (hfits : p.FitsRelay)
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w) ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched s)
    (inv : FwdNoIntraInv K reach p w init g s) {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ next, step (multiForwardingNoIntraBarLaunch K reach p w) s (.agent a) next := by
  have hnotIF_reg : ∀ q : Addr,
      q.region ≠ "recv_splits" → q.region ≠ "recv_offsets" →
      q.region ≠ "transfer_buffer" → q.region ≠ "fwd_buffer" → ¬ InFlight s.trace q := by
    intro q h1 h2 h3 h4 hif
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with
      ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩
    · exact h1 (by simp [recvSplitsCell])
    · exact h2 (by simp [recvOffsetsCell])
    · exact h3 (by simp [Params.relayDataCell, relayCell])
    · exact h4 (by simp [Params.recvDataCell, recvCell])
  cases hr : agentRole a with
  | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := pushSeg_at K reach p w r (g.pEmit r)
        by_cases hlt : g.pEmit r < K * 27
        · rw [if_pos hlt] at hsegEq
          by_cases c2 : g.pEmit r % 27 = 2
          · rw [if_pos c2] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c3 : g.pEmit r % 27 = 3
          · rw [if_neg c2, if_pos c3] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c7 : g.pEmit r % 27 = 7
          · rw [if_neg c2, if_neg c3, if_pos c7] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c8 : g.pEmit r % 27 = 8
          · rw [if_neg c2, if_neg c3, if_neg c7, if_pos c8] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq; simp [readMetaForPushSeg, readOnlySeg] at hq
            rcases hq with rfl | rfl | rfl
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩
          by_cases c24 : g.pEmit r % 27 = 24
          · rw [if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_pos c24] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
                obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.pEmit r / 27
                have hfw : l * 27 + 14 + (1 : Fin 2).val < g.pEmit r := by omega
                have hsig := (inv.ordPushFwdWait l r 1 hfw).1
                have hqdel : g.deliv (.fwd l (rankOf sn 1) r) = true := by
                  rcases fin2_cases (localRankOf r) with hlr | hlr
                  · have h36 : l * 59 + 36 < g.mEmit (rankOf (nodeOf r) 1) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet0 l (rankOf (nodeOf r) 1) sn h36).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 0 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                  · have h40 : l * 59 + 40 < g.mEmit (rankOf (nodeOf r) 1) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet1 l (rankOf (nodeOf r) 1) sn h40).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 1 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c2, if_neg c3, if_neg c7, if_neg c8, if_neg c24] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
      · rw [atPC] at hpc; cases hpc
        have hsegEq := metaSeg_at K reach p w r (g.mEmit r)
        by_cases hlt : g.mEmit r < K * 59
        · rw [if_pos hlt] at hsegEq
          by_cases c14 : g.mEmit r % 59 = 14
          · rw [if_pos c14] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [buildMetaSeg, buildMetaReads, buildMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨_, rfl⟩ | ⟨_, rfl | rfl⟩
            all_goals exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell])⟩
          by_cases c32 : g.mEmit r % 59 = 32
          · rw [if_neg c14, if_pos c32] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj h
                have hdel := (inv.ordMetaWait (g.mEmit r / 59) r s0 0 (by have := s0.isLt; omega)).1
                simp only [metaTag, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact addr_region_ne h (by simp [recvSplitsCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [recvSplitsCell, Params.relayDataCell, relayCell])
              · exact addr_region_ne h (by simp [recvSplitsCell, Params.recvDataCell, recvCell])
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨l', s', d', hdF, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
              · exact addr_region_ne h (by simp [recvOffsetsCell, recvSplitsCell])
              · obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj h
                have hdel := (inv.ordMetaWait (g.mEmit r / 59) r s0 1 (by have := s0.isLt; omega)).1
                simp only [metaTag, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hdel; rw [hdel] at hdF; cases hdF
              · exact addr_region_ne h (by simp [recvOffsetsCell, Params.relayDataCell, relayCell])
              · exact addr_region_ne h (by simp [recvOffsetsCell, Params.recvDataCell, recvCell])
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
          by_cases c56 : g.mEmit r % 59 = 54
          · rw [if_neg c14, if_neg c32, if_pos c56] at hsegEq
            refine ⟨_, step.segment atPC hsegEq.symm rfl ?_ rfl⟩
            intro q hq
            simp only [localCopySeg, localCopyReads, localCopyWrites, Set.mem_union, Set.mem_setOf_eq] at hq
            rcases hq with ⟨sn, rfl | rfl | ⟨kk, hkk, rfl⟩⟩ | ⟨sn, kk, hkk, rfl⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
            · refine ⟨⟨trivial, Or.inl rfl⟩, fun hif => ?_⟩
              obtain ⟨o, ho, hqo⟩ := inFlight_implies_mem_pending run hif
              rcases pending_dst_classify inv ho hqo with
                ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨l', s', d', kk', hkk', hdF, h⟩
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
              · exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
              · have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
                obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hkk' h
                let l := g.mEmit r / 59
                have hfw : l * 59 + 44 + (0 : Fin 2).val < g.mEmit r := by omega
                have hsig := (inv.ordFwdWait l r 0 hfw).1
                have hqdel : g.deliv (.fwd l (rankOf sn 0) r) = true := by
                  rcases fin2_cases (localRankOf r) with hlr | hlr
                  · have h36 : l * 59 + 36 < g.mEmit (rankOf (nodeOf r) 0) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet0 l (rankOf (nodeOf r) 0) sn h36).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 0 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                  · have h40 : l * 59 + 40 < g.mEmit (rankOf (nodeOf r) 0) := by simp [hlr] at hsig; omega
                    have h := (inv.ordFwdQuiet1 l (rankOf (nodeOf r) 0) sn h40).1
                    simp only [localRankOf_rankOf, nodeOf_rankOf] at h
                    have hrEq : rankOf (nodeOf r) 1 = r := by rw [← hlr]; exact rankOf_node_local r
                    rw [hrEq] at h; exact h
                rw [hqdel] at hdF; cases hdF
            · exact ⟨⟨trivial, Or.inl rfl⟩, hnotIF_reg _ (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell]) (by simp [Params.outputDataCell, outputCell])⟩
          · rw [if_neg c14, if_neg c32, if_neg c56] at hsegEq
            exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        · rw [if_neg hlt] at hsegEq
          exact ⟨_, step.segment atPC hsegEq.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
      · rw [atPC] at hpc; cases hpc
      · rw [atPC] at hpc; cases hpc

private theorem waiting_agent_step_or_blocked {K reach p w init g s sched}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w) ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched s)
    (inv : FwdNoIntraInv K reach p w init g s) {a : Agent} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : s.pc a = some (.waiting h tl k)) :
    (∃ next, step (multiForwardingNoIntraBarLaunch K reach p w) s (.agent a) next) ∨
      ((∀ x ∈ h :: tl, x.actor.within a) ∧ BlockedGroup (multiForwardingNoIntraBarLaunch K reach p w) a s.toMachine (h :: tl)) := by
  have hnotIF_sig : ∀ r idx, ¬ InFlight s.trace (sigCellOf r idx) := fun r idx hif => by
    obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
    rcases pending_dst_classify inv ho hq with
      ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩
    · exact addr_ne_sig h.symm (by simp [recvSplitsCell])
    · exact addr_ne_sig h.symm (by simp [recvOffsetsCell])
    · exact addr_ne_sig h.symm (by simp [Params.relayDataCell, relayCell])
    · exact addr_ne_sig h.symm (by simp [Params.recvDataCell, recvCell])
  have hinfo : h.actor = a ∧ tl = [] ∧ h.data = .noValue ∧
      h.event.AccessibleBy isSymm a ∧
      (∀ ak q m, (ak, q, m) ∈ h.event.accesses → ¬ InFlight s.trace q) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ∃ actual, s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount c = some actual) ∧
      (∀ b, h.event = .bump b → b.op = .add → ∃ old, s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount b.counter = some old) ∧
      (∀ tr, h.event = .initiate tr → tr.src.length = tr.dst.length) ∧
      (∀ ak q m, h.event ≠ .access ak q m) ∧
      (∀ tr, h.event ≠ .complete tr) := by
    cases hr : agentRole a with
    | none => have := inv.pcNone a hr; rw [atPC] at this; cases this
    | some pair =>
      rcases pair with ⟨isMeta, r⟩
      have ha := agentRole_eq_some_iff.mp hr
      cases isMeta with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
          unfold pushRepStep pushFlagStep
          cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
            rw [hk] at hval <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte]
          all_goals
            refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], ?_, ?_, ?_, ?_, ?_, by simp [mkStep], by simp [mkStep]⟩
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he; subst he; simp [dataPut]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · rename_i tn; intro b he _; simp [mkStep] at he; subst he
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by
              simp only [PushStepKind.stepVal] at hval
              rcases fin2_cases tn with rfl | rfl <;> simp at hval <;> omega
            have hm14 : l * 59 + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            have hrl12 : l * 59 + 12 < g.mEmit (relayOf r tn) := (inv.ordPeOpen l r (relayOf r tn) (by omega)).1
            let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv (relayOf r tn) idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf (relayOf r tn) idx12 = relaySigCell (relayOf r tn) (nodeOf r) := sigCellOf_relay _ _
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · rename_i srcLr; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by simp [PushStepKind.stepVal] at hval; have := srcLr.isLt; omega
            have hm14 : l * 59 + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let l := g.pEmit r / 27
            have h1 : l * 27 + 1 < g.pEmit r := by simp [PushStepKind.stepVal] at hval; have := src.isLt; have := kk.isLt; omega
            have hm14 : l * 59 + 14 < g.mEmit r := (inv.ordGr1P l r h1).1
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar, dataPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
        · rw [atPC] at hpc; cases hpc
      | true =>
        simp only [↓reduceIte] at ha; subst ha
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hLt, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
          have hval := metaNoIntraStepKind_stepValNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
          unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep
          cases hk : metaStepKind (embedNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) <;>
            rw [hk] at hval <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte]
          case intraBarBump => exact absurd hk (metaNoIntraStepKind_ne_intraBar _).1
          case intraBarWait => exact absurd hk (metaNoIntraStepKind_ne_intraBar _).2
          case metaPut d kk =>
            split_ifs
            all_goals
              refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], fun _ _ _ hacc => by simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc,
                fun _ _ _ hacc => by simp [mkStep, Event.accesses, splitPut, offsetPut] at hacc,
                by simp [mkStep], by simp [mkStep],
                fun tr he => by simp [mkStep] at he; subst he; simp [splitPut, offsetPut],
                by simp [mkStep], by simp [mkStep]⟩
          all_goals
            refine ⟨by simp [mkStep], by simp [mkStep], by simp [mkStep], ?_, ?_, ?_, ?_, ?_, by simp [mkStep], by simp [mkStep]⟩
          -- c8Zero
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; unfold sigCellOf; split_ifs <;> simp [AccessibleAt, Accessible, metaSigCell, relaySigCell, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he hadd; simp [mkStep] at he; subst he; simp at hadd
          · intro tr he; simp [mkStep] at he
          -- peOpenBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- peOpenWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- buildMetaGr1Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr1Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- metaWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValNoIntra] at hval; have := src.isLt; have := kk.isLt; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- computeOutRelayWait0
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨8, by decide⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValNoIntra] at hval; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- relayWait1
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_relay]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨9, by decide⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValNoIntra] at hval; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdPut
          · intro _ q _ hacc; simp [mkStep, Event.accesses, fwdPut] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, fwdPut] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he; subst he; simp [fwdPut]
          -- fwdQuiet
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdSig
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · intro c cmp n m he; simp [mkStep] at he
          · rename_i dLr; intro b he _; simp [mkStep] at he; subst he
            let l := g.mEmit r / 59
            have h13 : l * 59 + 13 < g.mEmit r := by
              simp only [stepValNoIntra] at hval
              rcases fin2_cases dLr with rfl | rfl <;> simp at hval <;> omega
            let d := rankOf (nodeOf r) dLr
            have hd12 : l * 59 + 12 < g.mEmit d := (inv.ordPeOpen l r d h13).1
            let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by omega⟩
            obtain ⟨v, hv⟩ := sigCell_count_some inv d idx12 (sigZeroCnt_pos_of_ge12 (by omega) idx12)
            have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro tr he; simp [mkStep] at he
          -- gr2Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr2Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- fwdWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_fwd]; exact hnotIF_sig _ _
          · rename_i srcLr; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValNoIntra] at hval; have := srcLr.isLt; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- c14MetaWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigCell, isSymm]
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; rw [← sigCellOf_meta]; exact hnotIF_sig _ _
          · rename_i src kk; intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩
            let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
            have h12 : 12 ≤ g.mEmit r := by simp [stepValNoIntra] at hval; have := src.isLt; have := kk.isLt; omega
            obtain ⟨v, hv⟩ := sigCell_count_some inv r idx12 (sigZeroCnt_pos_of_ge12 h12 idx12)
            have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
            rw [hsc] at hv; exact ⟨v, hv⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- localCopy0C7Quiet
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- gr3Bump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- gr3Wait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, gridBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
          -- peCloseBump
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, Bump.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he
          · intro b he _; simp [mkStep] at he; subst he; exact ⟨_, rfl⟩
          · intro tr he; simp [mkStep] at he
          -- peCloseWait
          · intro _ q _ hacc; simp [mkStep, Event.accesses, peBar] at hacc
          · intro _ q _ hacc; simp [mkStep, Event.accesses, peBar] at hacc
          · intro c cmp n m he; simp [mkStep] at he; rcases he with ⟨rfl, _, _, _⟩; exact ⟨_, rfl⟩
          · intro b he _; simp [mkStep] at he
          · intro tr he; simp [mkStep] at he
        · rw [atPC] at hpc; cases hpc
  obtain ⟨hact, rfl, hdata, hacc, hfree, hwaitCnt, hbumpCnt, hinitLen, hnoAcc, hnoComp⟩ := hinfo
  have hown : ∀ x ∈ [h], x.actor.within a := by
    intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_refl a
  by_cases hpf : PendingFence s.toMachine h
  · right
    exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _, ⟨hact ▸ hacc, hfree, Or.inl hpf⟩⟩
  · cases hev : h.event with
    | access ak q m => exact absurd hev (hnoAcc ak q m)
    | complete tr => exact absurd hev (hnoComp tr)
    | fence m =>
      left
      have hfire : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine h s.mem s.pending none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .fence act m
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | wait c cmp n m =>
      obtain ⟨actual, hread⟩ := hwaitCnt c cmp n m hev
      by_cases hena : cmp.holds actual n
      · left
        obtain ⟨_, hfire⟩ : ∃ v, Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine h s.mem s.pending v := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact ⟨_, .wait act c cmp n m actual hread hena⟩
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · right
        exact ⟨hown, [], h, [], s.toMachine, [], rfl, .nil _,
          ⟨hact ▸ hacc, hfree, Or.inr ⟨c, cmp, n, m, actual, hdata, hev, hread, hena⟩⟩⟩
    | bump b =>
      left
      by_cases hadd : b.op = .add
      · obtain ⟨old, hold⟩ := hbumpCnt b hev hadd
        have hfire : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine h
            (bumpMem (multiForwardingNoIntraBarLaunch K reach p w).cells s.mem b old) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat old) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b old (fun _ => hold)
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
      · have hfire : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine h
            (bumpMem (multiForwardingNoIntraBarLaunch K reach p w).cells s.mem b 0) s.pending
            (if b.op = .add then (match b.counter with | .word _ => some (.of .nat 0) | _ => none) else none) := by
          cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .bump act b 0 (fun ha => absurd ha hadd)
        exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩
    | initiate tr =>
      left
      have hlen := hinitLen tr hev
      have hfire : Fire (multiForwardingNoIntraBarLaunch K reach p w) s.toMachine h s.mem
          (⟨a, tr, s.history.length, if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending) none := by
        cases h with | mk act ev dt => simp at hact hdata hev; subst hact; subst hdata; subst hev; exact .initiate act tr hlen
      exact ⟨_, step.fire atPC hown (.cons (hact ▸ hacc) hfree hpf hfire (.nil _))⟩

/-- Unconditional fault freedom (`¬ Fault`) on every reachable configuration of
`multiForwardingNoIntraBarLaunch K reach`. -/
theorem fwdNoIntraBar_no_fault (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final →
      ¬ Fault (multiForwardingNoIntraBarLaunch K reach p w) final := by
  intro sched final run hfault
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  rcases hfault with ⟨a, cursor, atPC, hnoStep, hnotBlk⟩ | ⟨o, ho, hpf⟩
  · cases cursor with
    | ready pc => exact hnoStep (ready_agent_can_step hfits run inv atPC)
    | waiting h t k =>
      rcases waiting_agent_step_or_blocked run inv atPC with hstep | hblk
      · exact hnoStep hstep
      · exact hnotBlk hblk
  · obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
    obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag hti
    rcases hpf with hacc | ⟨k, q, m, hacc, hdead⟩ | ⟨b', hb', _, hnone⟩ | ⟨b', q, hb', hcw, hmem⟩
    · exact hacc (hown ▸ htr ▸ tag_complete_accessible p tag)
    · exact hdead (tag_complete_live p final tag k q m (htr ▸ hacc))
    · rw [htr, hcomp] at hb'; cases hb'; rw [hcnt] at hnone; cases hnone
    · rw [htr, hcomp] at hb'; cases hb'; exact hdisj q hcw (htr ▸ hmem)

/-- Full safety (`Safe = SoundLaunch ∧ DRF ∧ ¬ Fault`) for `multiForwardingNoIntraBarLaunch K reach`. -/
theorem fwdNoIntraBar_safe (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (multiForwardingNoIntraBarLaunch K reach p w) init :=
  ⟨multiForwardingNoIntraBar_sound K reach p w,
   fwdNoIntraBar_drf K reach p w hfits hinit,
   fwdNoIntraBar_no_fault K reach p w hfits hinit⟩

theorem forwardingNoIntraBar_no_fault (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (forwardingNoIntraBarLaunch reach p w) ((forwardingNoIntraBarLaunch reach p w).initial init) sched final →
      ¬ Fault (forwardingNoIntraBarLaunch reach p w) final :=
  fwdNoIntraBar_no_fault 1 reach p w hfits hinit

theorem forwardingNoIntraBar_safe (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_safe 1 reach p w hfits hinit

/-! ### Pending drainability and 16-level DAG liveness (`CanCompleteFromEveryPrefix`, `Completes`) -/

private theorem no_fencedBefore {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    {prior o : Outstanding} (hpr : prior ∈ s.pending) :
    ¬ FencedBefore s.toMachine prior o := by
  intro ⟨hnbi, _⟩
  obtain ⟨tag, _, _, _, _, htr, _, _⟩ := inv.pendingAll prior hpr
  rw [htr] at hnbi
  cases tag <;> simp [TxTag.transfer, splitPut, offsetPut, dataPut, fwdPut] at hnbi

private theorem pending_complete_free {K reach p w init g s} (hfits : p.FitsRelay)
    (inv : FwdNoIntraInv K reach p w init g s)
    {o other : Outstanding} (ho : o ∈ s.pending) (hoth : other ∈ s.pending) (hne : o.start ≠ other.start) :
    ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → q ∉ other.transfer.dst := by
  intro k q m hacc hq
  obtain ⟨tag, _, hti, hd, _, htr, hst, _⟩ := inv.pendingAll o ho
  obtain ⟨tag', _, hti', hd', _, htr', hst', _⟩ := inv.pendingAll other hoth
  have hneTag : tag ≠ tag' := fun h => hne (by rw [hst, hst', h])
  rw [htr] at hacc; rw [htr'] at hq
  cases tag with
  | split l s0 d0 =>
    simp [TxTag.transfer, splitPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 =>
        simp [TxTag.transfer, splitPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := recvSplitsCell_inj hq; exact hneTag rfl)
              | exact addr_region_ne hq (by simp [inSplitsCell, metaSigCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [recvSplitsCell, inSplitsCell, metaSigCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvSplitsCell, inSplitsCell, metaSigCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvSplitsCell, inSplitsCell, metaSigCell])
  | offset l s0 d0 =>
    simp [TxTag.transfer, offsetPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    all_goals cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [recvOffsetsCell, perNodeOffCell, metaSigCell, recvSplitsCell])
      | offset l1 s1 d1 =>
        simp [TxTag.transfer, offsetPut] at hq
        first | (obtain ⟨rfl, rfl, rfl⟩ := recvOffsetsCell_inj hq; exact hneTag rfl)
              | exact addr_region_ne hq (by simp [perNodeOffCell, metaSigCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, recvOffsetsCell, perNodeOffCell, metaSigCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, recvOffsetsCell, perNodeOffCell, metaSigCell])
  | data l s0 d0 =>
    simp [TxTag.transfer, dataPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvOffsetsCell])
      | data l1 s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.sendDataCell, inputCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.sendDataCell, inputCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.sendDataCell, inputCell])
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.sendDataCell, inputCell])
  | fwd l s0 d0 =>
    simp [TxTag.transfer, fwdPut, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨kk, hkk, _, rfl, _⟩ | ⟨kk, hkk, _, rfl, _⟩
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.recvDataCell, recvCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.recvDataCell, recvCell, recvOffsetsCell])
      | data l1 s1 d1 => simp [TxTag.transfer, dataPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.relayDataCell, relayCell, Params.recvDataCell, recvCell])
      | fwd l1 s1 d1 =>
        simp [TxTag.transfer, fwdPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
        obtain ⟨rfl, rfl, rfl, _⟩ := p.recvDataCell_inj hfits hH hkk hk1 heq.symm; exact hneTag rfl
    · cases tag' with
      | split l1 s1 d1 => simp [TxTag.transfer, splitPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvSplitsCell])
      | offset l1 s1 d1 => simp [TxTag.transfer, offsetPut] at hq; exact addr_region_ne hq (by simp [Params.relayDataCell, relayCell, recvOffsetsCell])
      | data l1 s1 d1 =>
        simp [TxTag.transfer, dataPut] at hq; obtain ⟨k1, hk1, heq⟩ := hq
        have hH : 0 < p.H := by cases h0 : p.H with | zero => simp [h0] at hkk | succ _ => omega
        obtain ⟨rfl, rfl, rfl, _⟩ := p.relayDataCell_inj hfits hH hkk hk1 heq.symm
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq] at hti
        have hwLt : l * 59 + 32 + (nodeOf s0).val < g.mEmit (relayOf s0 (nodeOf d0)) := by
          have := (nodeOf s0).isLt
          rcases fin2_cases (localRankOf d0) with hld | hld <;> simp [hld] at hti <;> omega
        have hsig := (inv.ordRelayWait l (relayOf s0 (nodeOf d0)) (nodeOf s0) hwLt).1
        simp only [relayOf, localRankOf_rankOf, rankOf_node_local, nodeOf_rankOf] at hsig
        have hdel : g.deliv (.data l s0 d0) = true := by
          rcases fin2_cases (nodeOf d0) with hnd | hnd
          · simp only [hnd, ↓reduceIte] at hsig
            exact (inv.ordPushQuiet0 l s0 d0 hnd (by omega)).1
          · simp only [hnd, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte] at hsig
            exact (inv.ordPushQuiet1 l s0 d0 hnd (by omega)).1
        rw [hdel] at hd'; cases hd'
      | fwd l1 s1 d1 => simp [TxTag.transfer, fwdPut] at hq; obtain ⟨_, _, h⟩ := hq; exact addr_region_ne h (by simp [Params.recvDataCell, recvCell, Params.relayDataCell, relayCell])

private def remRank (K : Nat) (g : Ghost) (r : Fin 4) : Nat :=
  (K * 59 + 1 - g.mSeg r) + (K * 59 - g.mEmit r) + (K * 27 + 1 - g.pSeg r) + (K * 27 - g.pEmit r)

private def remSteps (K : Nat) (g : Ghost) : Nat :=
  remRank K g 0 + remRank K g 1 + remRank K g 2 + remRank K g 3

private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by
  match r with
  | ⟨0, _⟩ => exact Or.inl rfl
  | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
  | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
  | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr rfl))

private theorem remSteps_zero_meta {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (h0 : remSteps K g = 0) (r : Fin 4) :
    g.mSeg r = K * 59 + 1 ∧ g.mEmit r = K * 59 := by
  have hb := inv.mBounds r
  have hr : remRank K g r = 0 := by
    unfold remSteps at h0
    rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
  unfold remRank at hr; omega

private theorem remSteps_zero_push {K reach p w init g s} (inv : FwdNoIntraInv K reach p w init g s)
    (h0 : remSteps K g = 0) (r : Fin 4) :
    g.pSeg r = K * 27 + 1 ∧ g.pEmit r = K * 27 := by
  have hb := inv.pBounds r
  have hr : remRank K g r = 0 := by
    unfold remSteps at h0
    rcases fin4_cases r with rfl | rfl | rfl | rfl <;> omega
  unfold remRank at hr; omega

private theorem ghost_meta_eq_of_pc_eq {K reach p w init g1 g2 s1 s2}
    (inv1 : FwdNoIntraInv K reach p w init g1 s1) (inv2 : FwdNoIntraInv K reach p w init g2 s2)
    (r : Fin 4) (hpc : s1.pc (metaCta r) = s2.pc (metaCta r)) :
    g1.mSeg r = g2.mSeg r ∧ g1.mEmit r = g2.mEmit r := by
  rcases inv1.pcMeta r with ⟨hse1, h1⟩ | ⟨_, hse1, h1⟩ | ⟨he1, hs1, h1⟩ <;>
    rcases inv2.pcMeta r with ⟨hse2, h2⟩ | ⟨_, hse2, h2⟩ | ⟨he2, hs2, h2⟩
  all_goals rw [h1, h2] at hpc
  · injection hpc with h1'; injection h1' with h2'; exact ⟨by omega, h2'⟩
  · cases hpc
  · cases hpc
  · cases hpc
  · injection hpc with h1'; injection h1' with _ _ hk; have h0 := congrFun hk []; omega
  · cases hpc
  · cases hpc
  · cases hpc
  · exact ⟨by omega, by omega⟩

private theorem ghost_push_eq_of_pc_eq {K reach p w init g1 g2 s1 s2}
    (inv1 : FwdNoIntraInv K reach p w init g1 s1) (inv2 : FwdNoIntraInv K reach p w init g2 s2)
    (r : Fin 4) (hpc : s1.pc (pushCta r) = s2.pc (pushCta r)) :
    g1.pSeg r = g2.pSeg r ∧ g1.pEmit r = g2.pEmit r := by
  rcases inv1.pcPush r with ⟨hse1, h1⟩ | ⟨_, hse1, h1⟩ | ⟨he1, hs1, h1⟩ <;>
    rcases inv2.pcPush r with ⟨hse2, h2⟩ | ⟨_, hse2, h2⟩ | ⟨he2, hs2, h2⟩
  all_goals rw [h1, h2] at hpc
  · injection hpc with h1'; injection h1' with h2'; exact ⟨by omega, h2'⟩
  · cases hpc
  · cases hpc
  · cases hpc
  · injection hpc with h1'; injection h1' with _ _ hk; have h0 := congrFun hk []; omega
  · cases hpc
  · cases hpc
  · cases hpc
  · exact ⟨by omega, by omega⟩

private theorem drainPending {K reach p w init} (hfits : p.FitsRelay) :
    ∀ (n : Nat) {g s}, FwdNoIntraInv K reach p w init g s → s.pending.length = n →
      ∃ rest s' g', Run (multiForwardingNoIntraBarLaunch K reach p w) s rest s' ∧ FwdNoIntraInv K reach p w init g' s' ∧
        s'.pending = [] ∧ remSteps K g' = remSteps K g := by
  intro n
  induction n with
  | zero =>
    intro g s inv hlen
    exact ⟨[], s, g, .nil _, inv, List.eq_nil_of_length_eq_zero hlen, rfl⟩
  | succ m ih =>
    intro g s inv hlen
    cases hp : s.pending with
    | nil => simp [hp] at hlen
    | cons o rest =>
      have ho : o ∈ s.pending := by rw [hp]; simp
      obtain ⟨tag, _, hti, _, hown, htr, _, _⟩ := inv.pendingAll o ho
      obtain ⟨b, hcomp, ⟨old, hcnt⟩, hdisj⟩ := tag_completion_counter inv tag hti
      have hstep : step (multiForwardingNoIntraBarLaunch K reach p w) s (.delivery o.start) _ :=
        step.deliver (l := multiForwardingNoIntraBarLaunch K reach p w) (pre := []) (post := rest) (o := o) (b := b) (old := old)
          (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt)
          (fun prior hpr => no_fencedBefore inv (by rw [hp]; exact List.mem_cons_of_mem _ hpr))
          (htr ▸ hdisj) (hown ▸ htr ▸ tag_complete_accessible p tag)
          (fun k q m hacc other hoth => by
            have hne : o.start ≠ other.start := by
              obtain ⟨pre', post', heq⟩ := List.append_of_mem hoth
              exact inv.pendingNodup [] o pre' other post' (by rw [hp]; simpa using congrArg (o :: ·) heq)
            exact pending_complete_free hfits inv ho (by rw [hp]; exact List.mem_cons_of_mem _ hoth) hne k q m hacc)
      obtain ⟨g1, inv1⟩ := fwdInv_step_deliver hfits inv (by rw [List.nil_append]; exact hp) (htr ▸ hcomp) (fun _ => hcnt) rfl
      have hlen1 : rest.length = m := by simp [hp] at hlen; exact hlen
      have hpcM : ∀ r : Fin 4, g1.mSeg r = g.mSeg r ∧ g1.mEmit r = g.mEmit r :=
        fun r => ghost_meta_eq_of_pc_eq inv1 inv r rfl
      have hpcP : ∀ r : Fin 4, g1.pSeg r = g.pSeg r ∧ g1.pEmit r = g.pEmit r :=
        fun r => ghost_push_eq_of_pc_eq inv1 inv r rfl
      have hrem1 : remSteps K g1 = remSteps K g := by
        simp only [remSteps, remRank, (hpcM 0).1, (hpcM 0).2, (hpcM 1).1, (hpcM 1).2,
          (hpcM 2).1, (hpcM 2).2, (hpcM 3).1, (hpcM 3).2,
          (hpcP 0).1, (hpcP 0).2, (hpcP 1).1, (hpcP 1).2,
          (hpcP 2).1, (hpcP 2).2, (hpcP 3).1, (hpcP 3).2]
      obtain ⟨tail, s', g', rtail, inv', hnil', hrem'⟩ := ih inv1 (by simpa using hlen1)
      exact ⟨.delivery o.start :: tail, s', g', .cons hstep rtail, inv', hnil', hrem'.trans hrem1⟩

private def metaInLaunchPhase (s : Nat) : Nat :=
  if s < 12 then 0
  else if s = 12 then 1
  else if s = 13 then 2
  else if s = 14 then 3
  else if s = 15 then 4
  else if s < 24 then 5
  else if s < 42 then 6
  else if s = 42 then 9
  else if s = 43 then 10
  else if s < 55 then 11
  else if s = 55 then 12
  else if s = 56 then 13
  else if s = 57 then 14
  else 15

private def pushInLaunchPhase (s : Nat) : Nat :=
  if s = 0 then 3
  else if s = 1 then 4
  else if s < 12 then 5
  else if s = 12 then 9
  else if s = 13 then 10
  else if s < 25 then 11
  else if s = 25 then 12
  else 13

private theorem metaInLaunchPhase_lt16 (s : Nat) : metaInLaunchPhase s < 16 := by
  unfold metaInLaunchPhase
  by_cases h0 : s < 12; · rw [if_pos h0]; omega
  rw [if_neg h0]; by_cases h1 : s = 12; · rw [if_pos h1]; omega
  rw [if_neg h1]; by_cases h2 : s = 13; · rw [if_pos h2]; omega
  rw [if_neg h2]; by_cases h3 : s = 14; · rw [if_pos h3]; omega
  rw [if_neg h3]; by_cases h4 : s = 15; · rw [if_pos h4]; omega
  rw [if_neg h4]; by_cases h5 : s < 24; · rw [if_pos h5]; omega
  rw [if_neg h5]; by_cases h6 : s < 42; · rw [if_pos h6]; omega
  rw [if_neg h6]; by_cases h9 : s = 42; · rw [if_pos h9]; omega
  rw [if_neg h9]; by_cases h10 : s = 43; · rw [if_pos h10]; omega
  rw [if_neg h10]; by_cases h11 : s < 55; · rw [if_pos h11]; omega
  rw [if_neg h11]; by_cases h12 : s = 55; · rw [if_pos h12]; omega
  rw [if_neg h12]; by_cases h13 : s = 56; · rw [if_pos h13]; omega
  rw [if_neg h13]; by_cases h14 : s = 57; · rw [if_pos h14]; omega
  rw [if_neg h14]; omega

private theorem pushInLaunchPhase_lt16 (s : Nat) : pushInLaunchPhase s < 16 := by
  unfold pushInLaunchPhase
  by_cases h0 : s = 0; · rw [if_pos h0]; omega
  rw [if_neg h0]; by_cases h1 : s = 1; · rw [if_pos h1]; omega
  rw [if_neg h1]; by_cases h2 : s < 12; · rw [if_pos h2]; omega
  rw [if_neg h2]; by_cases h3 : s = 12; · rw [if_pos h3]; omega
  rw [if_neg h3]; by_cases h4 : s = 13; · rw [if_pos h4]; omega
  rw [if_neg h4]; by_cases h5 : s < 25; · rw [if_pos h5]; omega
  rw [if_neg h5]; by_cases h6 : s = 25; · rw [if_pos h6]; omega
  rw [if_neg h6]; omega

private theorem metaInLaunchPhase_eq6 {s : Nat} (h1 : 24 ≤ s) (h2 : s < 42) :
    metaInLaunchPhase s = 6 := by
  unfold metaInLaunchPhase
  simp only [show ¬(s < 12) by omega, show s ≠ 12 by omega, show s ≠ 13 by omega,
    show s ≠ 14 by omega, show s ≠ 15 by omega, show ¬(s < 24) by omega, h2, ↓reduceIte]

private theorem metaInLaunchPhase_eq11 {s : Nat} (h1 : 44 ≤ s) (h2 : s < 55) :
    metaInLaunchPhase s = 11 := by
  unfold metaInLaunchPhase
  simp only [show ¬(s < 12) by omega, show s ≠ 12 by omega, show s ≠ 13 by omega,
    show s ≠ 14 by omega, show s ≠ 15 by omega, show ¬(s < 24) by omega,
    show ¬(s < 42) by omega, show s ≠ 42 by omega, show s ≠ 43 by omega, h2, ↓reduceIte]

private theorem pushInLaunchPhase_eq11 {s : Nat} (h1 : 14 ≤ s) (h2 : s < 25) :
    pushInLaunchPhase s = 11 := by
  unfold pushInLaunchPhase
  simp only [show s ≠ 0 by omega, show s ≠ 1 by omega, show ¬(s < 12) by omega,
    show s ≠ 12 by omega, show s ≠ 13 by omega, h2, ↓reduceIte]

private theorem metaInLaunchPhase_ge_elim {s ph th : Nat}
    (hs : ph ≤ metaInLaunchPhase s)
    (h : (ph ≤ 0 → th ≤ s) ∧ (s = 12 → ph ≤ 1 → th ≤ 12) ∧ (s = 13 → ph ≤ 2 → th ≤ 13) ∧
      (s = 14 → ph ≤ 3 → th ≤ 14) ∧ (s = 15 → ph ≤ 4 → th ≤ 15) ∧
      (16 ≤ s → s < 24 → ph ≤ 5 → th ≤ s) ∧ (24 ≤ s → s < 42 → ph ≤ 6 → th ≤ s) ∧
      (s = 42 → ph ≤ 9 → th ≤ 42) ∧ (s = 43 → ph ≤ 10 → th ≤ 43) ∧
      (44 ≤ s → s < 55 → ph ≤ 11 → th ≤ s) ∧ (s = 55 → ph ≤ 12 → th ≤ 55) ∧
      (s = 56 → ph ≤ 13 → th ≤ 56) ∧ (s = 57 → ph ≤ 14 → th ≤ 57) ∧ (58 ≤ s → th ≤ s)) :
    th ≤ s := by
  unfold metaInLaunchPhase at hs
  by_cases h0 : s < 12; · rw [if_pos h0] at hs; exact h.1 hs
  rw [if_neg h0] at hs
  by_cases h1 : s = 12; · rw [if_pos h1] at hs; subst h1; exact h.2.1 rfl hs
  rw [if_neg h1] at hs
  by_cases h2 : s = 13; · rw [if_pos h2] at hs; subst h2; exact h.2.2.1 rfl hs
  rw [if_neg h2] at hs
  by_cases h3 : s = 14; · rw [if_pos h3] at hs; subst h3; exact h.2.2.2.1 rfl hs
  rw [if_neg h3] at hs
  by_cases h4 : s = 15; · rw [if_pos h4] at hs; subst h4; exact h.2.2.2.2.1 rfl hs
  rw [if_neg h4] at hs
  by_cases h5 : s < 24; · rw [if_pos h5] at hs; exact h.2.2.2.2.2.1 (by omega) h5 hs
  rw [if_neg h5] at hs
  by_cases h6 : s < 42; · rw [if_pos h6] at hs; exact h.2.2.2.2.2.2.1 (by omega) h6 hs
  rw [if_neg h6] at hs
  by_cases h9 : s = 42; · rw [if_pos h9] at hs; subst h9; exact h.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h9] at hs
  by_cases h10 : s = 43; · rw [if_pos h10] at hs; subst h10; exact h.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h10] at hs
  by_cases h11 : s < 55; · rw [if_pos h11] at hs; exact h.2.2.2.2.2.2.2.2.2.1 (by omega) h11 hs
  rw [if_neg h11] at hs
  by_cases h12 : s = 55; · rw [if_pos h12] at hs; subst h12; exact h.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h12] at hs
  by_cases h13 : s = 56; · rw [if_pos h13] at hs; subst h13; exact h.2.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h13] at hs
  by_cases h14 : s = 57; · rw [if_pos h14] at hs; subst h14; exact h.2.2.2.2.2.2.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h14] at hs
  exact h.2.2.2.2.2.2.2.2.2.2.2.2.2 (by omega)

private theorem pushInLaunchPhase_ge_elim {s ph th : Nat}
    (hs : ph ≤ pushInLaunchPhase s)
    (h : (s = 0 → ph ≤ 3 → th ≤ 0) ∧ (s = 1 → ph ≤ 4 → th ≤ 1) ∧
      (2 ≤ s → s < 12 → ph ≤ 5 → th ≤ s) ∧ (s = 12 → ph ≤ 9 → th ≤ 12) ∧
      (s = 13 → ph ≤ 10 → th ≤ 13) ∧ (14 ≤ s → s < 25 → ph ≤ 11 → th ≤ s) ∧
      (s = 25 → ph ≤ 12 → th ≤ 25) ∧ (26 ≤ s → th ≤ s)) :
    th ≤ s := by
  unfold pushInLaunchPhase at hs
  by_cases h0 : s = 0; · rw [if_pos h0] at hs; subst h0; exact h.1 rfl hs
  rw [if_neg h0] at hs
  by_cases h1 : s = 1; · rw [if_pos h1] at hs; subst h1; exact h.2.1 rfl hs
  rw [if_neg h1] at hs
  by_cases h2 : s < 12; · rw [if_pos h2] at hs; exact h.2.2.1 (by omega) h2 hs
  rw [if_neg h2] at hs
  by_cases h3 : s = 12; · rw [if_pos h3] at hs; subst h3; exact h.2.2.2.1 rfl hs
  rw [if_neg h3] at hs
  by_cases h4 : s = 13; · rw [if_pos h4] at hs; subst h4; exact h.2.2.2.2.1 rfl hs
  rw [if_neg h4] at hs
  by_cases h5 : s < 25; · rw [if_pos h5] at hs; exact h.2.2.2.2.2.1 (by omega) h5 hs
  rw [if_neg h5] at hs
  by_cases h6 : s = 25; · rw [if_pos h6] at hs; subst h6; exact h.2.2.2.2.2.2.1 rfl hs
  rw [if_neg h6] at hs
  exact h.2.2.2.2.2.2.2 (by omega)

private def metaPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 59 then K * 16 else (k / 59) * 16 + metaInLaunchPhase (k % 59)

private def pushPhaseRank (K k : Nat) : Nat :=
  if k ≥ K * 27 then K * 16 else (k / 27) * 16 + pushInLaunchPhase (k % 27)

private theorem metaPhaseRank_lt (K k : Nat) (hk : k < K * 59) : metaPhaseRank K k < K * 16 := by
  unfold metaPhaseRank; rw [if_neg (by omega)]
  have h1 := metaInLaunchPhase_lt16 (k % 59); omega

private theorem pushPhaseRank_lt (K k : Nat) (hk : k < K * 27) : pushPhaseRank K k < K * 16 := by
  unfold pushPhaseRank; rw [if_neg (by omega)]
  have h1 := pushInLaunchPhase_lt16 (k % 27); omega

private theorem metaPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 16 + ph ≤ metaPhaseRank K k) (hph : ph < 16) (hth : th < 59)
    (hstep : ∀ s < 59, ph ≤ metaInLaunchPhase s → th ≤ s) :
    l * 59 + th ≤ k := by
  unfold metaPhaseRank at hle
  by_cases hge : k ≥ K * 59
  · rw [if_pos hge] at hle; omega
  · rw [if_neg hge] at hle
    have hlt16 := metaInLaunchPhase_lt16 (k % 59)
    have hdm := Nat.div_add_mod k 59
    by_cases hdiv : k / 59 = l
    · have hphle : ph ≤ metaInLaunchPhase (k % 59) := by omega
      have := hstep (k % 59) (Nat.mod_lt _ (by decide)) hphle; omega
    · omega

private theorem pushPhaseRank_ge_bound {K k l ph th : Nat} (hlK : l < K)
    (hle : l * 16 + ph ≤ pushPhaseRank K k) (hph : ph < 16) (hth : th < 27)
    (hstep : ∀ s < 27, ph ≤ pushInLaunchPhase s → th ≤ s) :
    l * 27 + th ≤ k := by
  unfold pushPhaseRank at hle
  by_cases hge : k ≥ K * 27
  · rw [if_pos hge] at hle; omega
  · rw [if_neg hge] at hle
    have hlt16 := pushInLaunchPhase_lt16 (k % 27)
    have hdm := Nat.div_add_mod k 27
    by_cases hdiv : k / 27 = l
    · have hphle : ph ≤ pushInLaunchPhase (k % 27) := by omega
      have := hstep (k % 27) (Nat.mod_lt _ (by decide)) hphle; omega
    · omega

private theorem remSteps_after_step_lt {K reach p w init g s g' s' a}
    (inv : FwdNoIntraInv K reach p w init g s) (inv' : FwdNoIntraInv K reach p w init g' s')
    (hstep : step (multiForwardingNoIntraBarLaunch K reach p w) s (.agent a) s') :
    remSteps K g' < remSteps K g := by
  have hpcOther : ∀ a', a' ≠ a → s'.pc a' = s.pc a' := fun a' hne => by
    cases hstep with
    | segment _ _ _ _ _ => simp [Function.update_of_ne hne]
    | fire _ _ _ => simp [Function.update_of_ne hne]
  have hstepAdv : ∀ r : Fin 4,
      (a = metaCta r → remRank K g' r < remRank K g r) ∧
      (a = pushCta r → remRank K g' r < remRank K g r) ∧
      (a ≠ metaCta r ∧ a ≠ pushCta r → remRank K g' r = remRank K g r) := by
    intro r
    refine ⟨fun ha => ?_, fun ha => ?_, fun ⟨h1, h2⟩ => ?_⟩
    · subst ha
      have hpEq := ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm (metaCta_ne_pushCta r r)))
      have hb := inv.mBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcMeta r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          have hupd : Function.update s.pc (metaCta r)
              (((multiForwardingNoIntraBarLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor (metaCta r) =
              (((multiForwardingNoIntraBarLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor :=
            Function.update_self _ _ _
          by_cases hlt : g.mEmit r < K * 59
          · have hnext : (((multiForwardingNoIntraBarLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor =
                some (.waiting (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.mEmit r + 1)) := by
              change (match (planNoIntraOf K FwdFlags.repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = _
              simp only [planNoIntraOf, agentRole_metaCta, ↓reduceIte, metaNoIntraPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []
              unfold remRank; rw [hpEq.1, hpEq.2]; omega
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : (((multiForwardingNoIntraBarLaunch K reach p w).program (metaCta r)).next (g.mEmit r) s.mem).cursor = none := by
              change (match (planNoIntraOf K FwdFlags.repaired p (metaCta r))[g.mEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.mEmit r + 1) | none => Next.finish).cursor = none
              simp only [planNoIntraOf, agentRole_metaCta, ↓reduceIte, metaNoIntraPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcMeta r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold remRank; rw [hpEq.1, hpEq.2]; omega
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with _ _ hk; subst hk
          have hupd : Function.update s.pc (metaCta r) (some (.ready (g.mEmit r + 1))) (metaCta r) =
              some (.ready (g.mEmit r + 1)) := Function.update_self _ _ _
          rcases inv'.pcMeta r with ⟨hse', hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨_, _, hpc'⟩
          · dsimp only at hpc'; rw [hupd] at hpc'; injection hpc' with h2'; injection h2' with h3'
            unfold remRank; rw [hpEq.1, hpEq.2]; omega
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · subst ha
      have hmEq := ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (metaCta_ne_pushCta r r))
      have hb := inv.pBounds r
      cases hstep with
      | @segment _ pc _ _ atPC _ _ _ _ =>
        rcases inv.pcPush r with ⟨hse, hpc⟩ | ⟨_, _, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with hpcEq; subst hpcEq
          have hupd : Function.update s.pc (pushCta r)
              (((multiForwardingNoIntraBarLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor (pushCta r) =
              (((multiForwardingNoIntraBarLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor :=
            Function.update_self _ _ _
          by_cases hlt : g.pEmit r < K * 27
          · have hnext : (((multiForwardingNoIntraBarLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor =
                some (.waiting (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1)) := by
              change (match (planNoIntraOf K FwdFlags.repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = _
              simp only [planNoIntraOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_pos hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, hse', hpc'⟩ | ⟨_, _, hpc'⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; injection hpc' with h2'; injection h2' with _ _ hk
              have h0 := congrFun hk []
              unfold remRank; rw [hmEq.1, hmEq.2]; omega
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
          · have hnext : (((multiForwardingNoIntraBarLaunch K reach p w).program (pushCta r)).next (g.pEmit r) s.mem).cursor = none := by
              change (match (planNoIntraOf K FwdFlags.repaired p (pushCta r))[g.pEmit r]? with
                | some st => Next.emitGroup st.emit [] (fun _ => g.pEmit r + 1) | none => Next.finish).cursor = none
              simp only [planNoIntraOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_neg hlt]; rfl
            rcases inv'.pcPush r with ⟨_, hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨he', hs', _⟩
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · dsimp only at hpc'; rw [hnext, Function.update_self] at hpc'; cases hpc'
            · unfold remRank; rw [hmEq.1, hmEq.2]; omega
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; cases hpc
      | @fire _ _ _ _ _ _ atPC _ _ =>
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · rw [atPC] at hpc; cases hpc
        · rw [atPC] at hpc; injection hpc with h1'; injection h1' with _ _ hk; subst hk
          have hupd : Function.update s.pc (pushCta r) (some (.ready (g.pEmit r + 1))) (pushCta r) =
              some (.ready (g.pEmit r + 1)) := Function.update_self _ _ _
          rcases inv'.pcPush r with ⟨hse', hpc'⟩ | ⟨_, _, hpc'⟩ | ⟨_, _, hpc'⟩
          · dsimp only at hpc'; rw [hupd] at hpc'; injection hpc' with h2'; injection h2' with h3'
            unfold remRank; rw [hmEq.1, hmEq.2]; omega
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
          · dsimp only at hpc'; rw [hupd] at hpc'; cases hpc'
        · rw [atPC] at hpc; cases hpc
    · have hmEq := ghost_meta_eq_of_pc_eq inv' inv r (hpcOther (metaCta r) (Ne.symm h1))
      have hpEq := ghost_push_eq_of_pc_eq inv' inv r (hpcOther (pushCta r) (Ne.symm h2))
      unfold remRank; rw [hmEq.1, hmEq.2, hpEq.1, hpEq.2]
  cases hr : agentRole a with
  | none =>
    have hnone := inv.pcNone a hr
    cases hstep with
    | segment atPC _ _ _ _ => rw [hnone] at atPC; cases atPC
    | fire atPC _ _ => rw [hnone] at atPC; cases atPC
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).2.1 rfl
      have hne : ∀ r', r' ≠ r → remRank K g' r' = remRank K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨Ne.symm (metaCta_ne_pushCta r' r), fun h => hne (pushCta_inj h).symm⟩
      rcases fin4_cases r with rfl | rfl | rfl | rfl <;> unfold remSteps <;>
        (try rw [hne 0 (by decide)]) <;> (try rw [hne 1 (by decide)]) <;>
        (try rw [hne 2 (by decide)]) <;> (try rw [hne 3 (by decide)]) <;> omega
    | true =>
      simp only [↓reduceIte] at ha; subst ha
      have hlt := (hstepAdv r).1 rfl
      have hne : ∀ r', r' ≠ r → remRank K g' r' = remRank K g r' := fun r' hne =>
        (hstepAdv r').2.2 ⟨fun h => hne (metaCta_inj h).symm, metaCta_ne_pushCta r r'⟩
      rcases fin4_cases r with rfl | rfl | rfl | rfl <;> unfold remSteps <;>
        (try rw [hne 0 (by decide)]) <;> (try rw [hne 1 (by decide)]) <;>
        (try rw [hne 2 (by decide)]) <;> (try rw [hne 3 (by decide)]) <;> omega

private theorem pushDelivSum_ge {K : Nat} {g : Ghost} (r : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' < l, ∀ d : Fin 4, g.deliv (.data l' r d) = true)
    (hcur0 : ∀ d : Fin 4, nodeOf d = 0 → g.deliv (.data l r d) = true) :
    4 * l + 2 ≤ pushDelivSum K g r := by
  have hprev_sum : ∀ k ≤ l,
      ((List.range k).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [hprev j (by omega) 0, hprev j (by omega) 1, hprev j (by omega) 2, hprev j (by omega) 3, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * l + 2 ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases heq : m = l
      · subst heq
        rw [hprev_sum m (Nat.le_refl _)]
        simp only [hcur0 0 (by decide), hcur0 1 (by decide), b2n, ↓reduceIte]; omega
      · have := ih (by omega); omega
  exact hmono K (by omega)

private theorem pushDelivSum_ge4 {K : Nat} {g : Ghost} (r : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' ≤ l, ∀ d : Fin 4, g.deliv (.data l' r d) = true) :
    4 * l + 4 ≤ pushDelivSum K g r := by
  have hprev_sum : ∀ k ≤ l + 1,
      ((List.range k).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [hprev j (by omega) 0, hprev j (by omega) 1, hprev j (by omega) 2, hprev j (by omega) 3, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * (l + 1) ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.data j r 0)) + b2n (g.deliv (.data j r 1)) +
        b2n (g.deliv (.data j r 2)) + b2n (g.deliv (.data j r 3))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases heq : m = l
      · subst heq; rw [hprev_sum (m + 1) (Nat.le_refl _)]
      · rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
        have := ih (by omega); omega
  unfold pushDelivSum
  have := hmono K (by omega); omega

private theorem fwdDelivSum_ge2 {K : Nat} {g : Ghost} (rl : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' < l, ∀ sn dLr : Fin 2, g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true)
    (hcur0 : ∀ sn : Fin 2, g.deliv (.fwd l (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) 0)) = true) :
    4 * l + 2 ≤ fwdDelivSum K g rl := by
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  have hprev_sum : ∀ k ≤ l,
      ((List.range k).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [s0, s1, d0, d1, hprev j (by omega) 0 0, hprev j (by omega) 1 0,
            hprev j (by omega) 0 1, hprev j (by omega) 1 1, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * l + 2 ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
      by_cases heq : m = l
      · subst heq
        rw [hprev_sum m (Nat.le_refl _)]
        simp only [s0, s1, d0, hcur0 0, hcur0 1, b2n, ↓reduceIte]; omega
      · have := ih (by omega); omega
  exact hmono K (by omega)

private theorem fwdDelivSum_ge4 {K : Nat} {g : Ghost} (rl : Fin 4) (l : Nat) (hl : l < K)
    (hprev : ∀ l' ≤ l, ∀ sn dLr : Fin 2, g.deliv (.fwd l' (rankOf sn (localRankOf rl)) (rankOf (nodeOf rl) dLr)) = true) :
    4 * l + 4 ≤ fwdDelivSum K g rl := by
  let s0 := rankOf 0 (localRankOf rl)
  let s1 := rankOf 1 (localRankOf rl)
  let d0 := rankOf (nodeOf rl) 0
  let d1 := rankOf (nodeOf rl) 1
  have hprev_sum : ∀ k ≤ l + 1,
      ((List.range k).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum = 4 * k := by
    intro k hk
    induction k with
    | zero => simp
    | succ j ihj =>
      rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton, ihj (by omega)]
      simp [s0, s1, d0, d1, hprev j (by omega) 0 0, hprev j (by omega) 1 0,
            hprev j (by omega) 0 1, hprev j (by omega) 1 1, b2n]
      omega
  have hmono : ∀ n, l + 1 ≤ n →
      4 * (l + 1) ≤ ((List.range n).map fun j =>
        b2n (g.deliv (.fwd j s0 d0)) + b2n (g.deliv (.fwd j s1 d0)) +
        b2n (g.deliv (.fwd j s0 d1)) + b2n (g.deliv (.fwd j s1 d1))).sum := by
    intro n hn
    induction n with
    | zero => omega
    | succ m ih =>
      by_cases heq : m = l
      · subst heq; rw [hprev_sum (m + 1) (Nat.le_refl _)]
      · rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
        have := ih (by omega); omega
  unfold fwdDelivSum; dsimp only
  have := hmono K (by omega); omega

private theorem meta_wait_enabled_at_min {K reach p w init g s}
    (inv : FwdNoIntraInv K reach p w init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = metaPhaseRank K (g.mEmit r)) (hMlt : M < K * 16)
    (hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDelivOfInit : ∀ tag : TxTag, tag.launch < K → (tagInit59 g) tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.mEmit r < K * 59 := by
    by_contra hge; unfold metaPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
  let l := g.mEmit r / 59
  have hlK : l < K := by omega
  have hMr' : M = l * 16 + metaInLaunchPhase (g.mEmit r % 59) := by
    unfold metaPhaseRank at hMr; rw [if_neg (by omega)] at hMr; exact hMr
  have hval := metaNoIntraStepKind_stepValNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩
  unfold metaNoIntraRepStep metaNoIntraStep metaFlagStep at hev
  cases hk : metaStepKind (embedNoIntra ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩) <;>
    rw [hk] at hval hev <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hev
  case intraBarBump => exact absurd hk (metaNoIntraStepKind_ne_intraBar _).1
  case intraBarWait => exact absurd hk (metaNoIntraStepKind_ne_intraBar _).2
  case metaPut => split_ifs at hev <;> simp [mkStep] at hev
  all_goals simp [mkStep] at hev
  case peOpenWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (peBarCount59 g) := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 59 = 13 := by simpa [stepValNoIntra] using hval.symm
    have hM2 : M = l * 16 + 2 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 1 ≤ metaPeArr59 true (g.mEmit r') := fun r' => by
      have h13 : l * 59 + 13 ≤ g.mEmit r' := metaPhaseRank_ge_bound hlK (hM2 ▸ hMetaGe r') (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
      unfold metaPeArr59; simp only [↓reduceIte]; have := Nat.div_add_mod (g.mEmit r') 59; split_ifs <;> omega
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, peBarCount59]; omega
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (gridBarCount59 g) r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 59 = 15 := by simpa [stepValNoIntra] using hval.symm
    have hM4 : M = l * 16 + 4 := by rw [hMr', hph]; rfl
    have hm15 : l * 59 + 15 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp1 : l * 27 + 1 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, gridBarCount59, metaGridArr59, pushGridArr]; split_ifs <;> omega
  case metaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 59 = 24 + 2 * src.val + kk.val := by simpa [stepValNoIntra] using hval.symm
    have hM6 : M = l * 16 + 6 := by
      rw [hMr', hph, metaInLaunchPhase_eq6 (by omega) (by have := src.isLt; have := kk.isLt; omega)]
    have hsrc24 : l * 59 + 24 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM6 ▸ hMetaGe src) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hti : (tagInit59 g) (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt59; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> omega
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; omega
        unfold sigWriteCnt59; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by omega⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        have hk' : (⟨idx12.val % 2, by omega⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        rw [hs, hk']; exact hmdc
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case computeOutRelayWait0 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 59 = 32 := by simpa [stepValNoIntra] using hval.symm
    have hM6 : M = l * 16 + 6 := by rw [hMr', hph]; rfl
    have hp12 : l * 27 + 12 ≤ g.pEmit (rankOf 0 (localRankOf r)) := pushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe (rankOf 0 (localRankOf r))) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    let idx12 : Fin 12 := ⟨8, by decide⟩
    have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by unfold sigZeroCnt59; dsimp only [idx12]; split_ifs <;> omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        unfold sigWriteCnt59; rw [dif_neg (by decide), dif_pos (by decide)]
        dsimp only [idx12]; change l + 1 ≤ relayBumpCnt (g.pEmit (rankOf 0 (localRankOf r))) (nodeOf r); unfold relayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 0 (localRankOf r))) 27; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case relayWait1 =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 59 = 33 := by simpa [stepValNoIntra] using hval.symm
    have hM6 : M = l * 16 + 6 := by rw [hMr', hph]; rfl
    have hp12 : l * 27 + 12 ≤ g.pEmit (rankOf 1 (localRankOf r)) := pushPhaseRank_ge_bound hlK (hM6 ▸ hPushGe (rankOf 1 (localRankOf r))) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    let idx12 : Fin 12 := ⟨9, by decide⟩
    have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by unfold sigZeroCnt59; dsimp only [idx12]; split_ifs <;> omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        unfold sigWriteCnt59; rw [dif_neg (by decide), dif_pos (by decide)]
        dsimp only [idx12]; change l + 1 ≤ relayBumpCnt (g.pEmit (rankOf 1 (localRankOf r))) (nodeOf r); unfold relayBumpCnt; have := Nat.div_add_mod (g.pEmit (rankOf 1 (localRankOf r))) 27; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case fwdQuiet dLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.fwdDelivEq r]
    rcases fin2_cases dLr with rfl | rfl
    · have hph : g.mEmit r % 59 = 36 := by simpa [stepValNoIntra] using hval.symm
      have hge := fwdDelivSum_ge2 r l hlK
        (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> omega))
        (fun sn => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          have := sn.isLt; omega))
      simp only [Cmp.holds, ↓reduceIte]; omega
    · have hph : g.mEmit r % 59 = 40 := by simpa [stepValNoIntra] using hval.symm
      have hge := fwdDelivSum_ge4 r l hlK
        (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq,
            relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
          rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> omega))
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; omega
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (gridBarCount59 g) r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 59 = 43 := by simpa [stepValNoIntra] using hval.symm
    have hM10 : M = l * 16 + 10 := by rw [hMr', hph]; rfl
    have hm45 : l * 59 + 43 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM10 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp13 : l * 27 + 13 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM10 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, gridBarCount59, metaGridArr59, pushGridArr]; split_ifs <;> omega
  case fwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 59 = 44 + srcLr.val := by simpa [stepValNoIntra] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, metaInLaunchPhase_eq11 (by omega) (by have := srcLr.isLt; omega)]
    let rl := rankOf (nodeOf r) srcLr
    have hrl46 : l * 59 + 44 ≤ g.mEmit rl := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe rl) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
    have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt59; dsimp only [idx12]; have := srcLr.isLt; split_ifs <;> omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        unfold sigWriteCnt59; rw [dif_neg (by dsimp only [idx12]; omega), dif_neg (by dsimp only [idx12]; omega)]
        have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only [idx12]; omega)
        rw [hlr]; unfold fwdBumpCnt59; dsimp only [rl] at hrl46; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case c14MetaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.mEmit r % 59 = 46 + 2 * src.val + kk.val := by simpa [stepValNoIntra] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, metaInLaunchPhase_eq11 (by omega) (by have := src.isLt; have := kk.isLt; omega)]
    have hsrc46 : l * 59 + 44 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe src) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hti : (tagInit59 g) (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt59; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> omega
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; omega
        unfold sigWriteCnt59; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by omega⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        have hk' : (⟨idx12.val % 2, by omega⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        rw [hs, hk']; exact hmdc
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case localCopy0C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.fwdDelivCnt r := by simp [Machine.count?, inv.cntFwdDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.fwdDelivEq r]
    have hph : g.mEmit r % 59 = 54 := by simpa [stepValNoIntra] using hval.symm
    have hge := fwdDelivSum_ge4 r l hlK
      (fun l' hl' sn dLr' => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq,
          relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
        rcases fin2_cases dLr' with rfl | rfl <;> simp <;> have := sn.isLt <;> omega))
    simp only [Cmp.holds]; omega
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (gridBarCount59 g) r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 59 = 56 := by simpa [stepValNoIntra] using hval.symm
    have hM13 : M = l * 16 + 13 := by rw [hMr', hph]; rfl
    have hm58 : l * 59 + 56 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp26 : l * 27 + 26 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM13 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, gridBarCount59, metaGridArr59, pushGridArr]; split_ifs <;> omega
  case peCloseWait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (peBarCount59 g) := by rw [← inv.cntPeBar]; simpa [Machine.count?, peBar] using hread.symm
    subst hact
    have hph : g.mEmit r % 59 = 58 := by simpa [stepValNoIntra] using hval.symm
    have hM15 : M = l * 16 + 15 := by rw [hMr', hph]; rfl
    have hge : ∀ r' : Fin 4, 2 * l + 2 ≤ metaPeArr59 true (g.mEmit r') := fun r' => by
      have h60 : l * 59 + 58 ≤ g.mEmit r' := metaPhaseRank_ge_bound hlK (hM15 ▸ hMetaGe r') (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
      unfold metaPeArr59; simp only [↓reduceIte]; have := Nat.div_add_mod (g.mEmit r') 59; split_ifs <;> omega
    have h0 := hge 0; have h1 := hge 1; have h2 := hge 2; have h3 := hge 3
    simp only [Cmp.holds, peBarCount59, peCloseThresh, ↓reduceIte]; omega

private theorem push_wait_enabled_at_min {K reach p w init g s}
    (inv : FwdNoIntraInv K reach p w init g s) (hnil : s.pending = [])
    (M : Nat) (r : Fin 4) (hMr : M = pushPhaseRank K (g.pEmit r)) (hMlt : M < K * 16)
    (hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank K (g.mEmit r'))
    (hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r'))
    {c cmp n m actual}
    (hev : (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit.event = .wait c cmp n m)
    (hread : s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount c = some actual) :
    cmp.holds actual n := by
  have hAllDelivOfInit : ∀ tag : TxTag, tag.launch < K → (tagInit59 g) tag = true → g.deliv tag = true := by
    intro tag hlK hti
    cases hd : g.deliv tag with
    | true => rfl
    | false => obtain ⟨o, ho, _, _, _⟩ := inv.pendingOfTag tag hlK hti hd; rw [hnil] at ho; cases ho
  have hltK : g.pEmit r < K * 27 := by
    by_contra hge; unfold pushPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
  let l := g.pEmit r / 27
  have hlK : l < K := by omega
  have hMr' : M = l * 16 + pushInLaunchPhase (g.pEmit r % 27) := by
    unfold pushPhaseRank at hMr; rw [if_neg (by omega)] at hMr; exact hMr
  have hval := pushStepKind_stepVal ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩
  unfold pushRepStep pushFlagStep at hev
  cases hk : pushStepKind ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩ <;>
    rw [hk] at hval hev <;> simp only [FwdFlags.repaired, waitMode, ↓reduceIte] at hev <;>
    simp [mkStep] at hev
  case gr1Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (gridBarCount59 g) r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 1 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM4 : M = l * 16 + 4 := by rw [hMr', hph]; rfl
    have hm15 : l * 59 + 15 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM4 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp1 : l * 27 + 1 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM4 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, gridBarCount59, metaGridArr59, pushGridArr]; split_ifs <;> omega
  case hop1Quiet tn =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.pushDelivEq r]
    rcases fin2_cases tn with rfl | rfl
    · have hph : g.pEmit r % 27 = 5 := by simpa [PushStepKind.stepVal] using hval.symm
      have hge := pushDelivSum_ge r l hlK
        (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
        (fun d hnd => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, hnd, ↓reduceIte]
          have := (localRankOf d).isLt; omega))
      simp only [Cmp.holds, ↓reduceIte]; omega
    · have hph : g.pEmit r % 27 = 10 := by simpa [PushStepKind.stepVal] using hval.symm
      have hge := pushDelivSum_ge4 r l hlK
        (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
          simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
          rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
      simp only [Cmp.holds, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte]; omega
  case gr2Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (gridBarCount59 g) r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 13 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM10 : M = l * 16 + 10 := by rw [hMr', hph]; rfl
    have hm45 : l * 59 + 43 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM10 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp13 : l * 27 + 13 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM10 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, gridBarCount59, metaGridArr59, pushGridArr]; split_ifs <;> omega
  case fwdWait srcLr =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 27 = 14 + srcLr.val := by simpa [PushStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, pushInLaunchPhase_eq11 (by omega) (by have := srcLr.isLt; omega)]
    let rl := rankOf (nodeOf r) srcLr
    have hrl46 : l * 59 + 44 ≤ g.mEmit rl := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe rl) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hm44 : l * 59 + 42 < g.mEmit r := (inv.ordGr2P l r (by have := srcLr.isLt; omega)).1
    have hm58 : g.mEmit r ≤ l * 59 + 56 := by
      by_contra hgt
      have hp25 := (inv.ordGr3M l r (by omega)).1
      have := srcLr.isLt; omega
    let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
    have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt59; dsimp only [idx12]; have := srcLr.isLt; split_ifs <;> omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        unfold sigWriteCnt59; rw [dif_neg (by dsimp only [idx12]; omega), dif_neg (by dsimp only [idx12]; omega)]
        have hlr : (⟨idx12.val - 10, by dsimp only [idx12]; omega⟩ : Fin 2) = srcLr := Fin.ext (by dsimp only [idx12]; omega)
        rw [hlr]; unfold fwdBumpCnt59; dsimp only [rl] at hrl46; split_ifs <;> omega
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case c14MetaWait src kk =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hph : g.pEmit r % 27 = 16 + 2 * src.val + kk.val := by simpa [PushStepKind.stepVal] using hval.symm
    have hM11 : M = l * 16 + 11 := by
      rw [hMr', hph, pushInLaunchPhase_eq11 (by omega) (by have := src.isLt; have := kk.isLt; omega)]
    have hsrc46 : l * 59 + 44 ≤ g.mEmit src := metaPhaseRank_ge_bound hlK (hM11 ▸ hMetaGe src) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hti : (tagInit59 g) (metaTag l src r kk) = true := by
      unfold metaTag; split_ifs <;> (simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq]; have := r.isLt; omega)
    have hdel : g.deliv (metaTag l src r kk) = true := hAllDelivOfInit _ (by unfold metaTag; split_ifs <;> exact hlK) hti
    have hm44 : l * 59 + 42 < g.mEmit r := (inv.ordGr2P l r (by have := src.isLt; have := kk.isLt; omega)).1
    have hm58 : g.mEmit r ≤ l * 59 + 56 := by
      by_contra hgt
      have hp25 := (inv.ordGr3M l r (by omega)).1
      have := src.isLt; have := kk.isLt; omega
    let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
    have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
    have hz : sigZeroCnt59 (g.mEmit r) idx12 = l + 1 := by
      unfold sigZeroCnt59; dsimp only [idx12]; have := src.isLt; have := kk.isLt; split_ifs <;> omega
    have hmdc : l + 1 ≤ g.metaDelivCnt r src kk := by
      have := ((inv.metaDelivEq r src kk).2 l hlK).mp hdel; omega
    have hw : sigWriteCnt59 g r idx12 = l + 1 := by
      have hlock := inv.sigLockstep r idx12
      have hge : l + 1 ≤ sigWriteCnt59 g r idx12 := by
        have hidx8 : idx12.val < 8 := by dsimp only [idx12]; have := src.isLt; have := kk.isLt; omega
        unfold sigWriteCnt59; rw [dif_pos hidx8]
        have hs : (⟨idx12.val / 2, by omega⟩ : Fin 4) = src := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        have hk' : (⟨idx12.val % 2, by omega⟩ : Fin 2) = kk := Fin.ext (by dsimp only [idx12]; have := kk.isLt; omega)
        rw [hs, hk']; exact hmdc
      omega
    rw [← hsc] at hread
    have hcell : s.mem.cell (sigCellOf r idx12) = .of .nat 1 := by
      rw [inv.memSig r idx12, hz, hw]; simp
    change (s.mem.cell (sigCellOf r idx12)).readAs .nat = some actual at hread
    rw [hcell] at hread
    have hact : actual = 1 := Option.some.inj hread.symm
    rw [hact]; exact Nat.le_refl 1
  case localCopy1C7Quiet =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = g.pushDelivCnt r := by simp [Machine.count?, inv.cntPushDeliv r] at hread; exact hread.symm
    subst hact
    rw [inv.pushDelivEq r]
    have hph : g.pEmit r % 27 = 24 := by simpa [PushStepKind.stepVal] using hval.symm
    have hge := pushDelivSum_ge4 r l hlK
      (fun l' hl' d => hAllDelivOfInit _ (by dsimp only [TxTag.launch]; omega) (by
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq]
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega))
    simp only [Cmp.holds]; omega
  case gr3Wait =>
    rcases hev with ⟨rfl, rfl, rfl, rfl⟩
    have hact : actual = (gridBarCount59 g) r := by rw [← inv.cntGridBar r]; simpa [Machine.count?, gridBar] using hread.symm
    subst hact
    have hph : g.pEmit r % 27 = 26 := by simpa [PushStepKind.stepVal] using hval.symm
    have hM13 : M = l * 16 + 13 := by rw [hMr', hph]; rfl
    have hm58 : l * 59 + 56 ≤ g.mEmit r := metaPhaseRank_ge_bound hlK (hM13 ▸ hMetaGe r) (by omega) (by omega) (fun _ _ hs => metaInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    have hp26 : l * 27 + 26 ≤ g.pEmit r := pushPhaseRank_ge_bound hlK (hM13 ▸ hPushGe r) (by omega) (by omega) (fun _ _ hs => pushInLaunchPhase_ge_elim hs (by refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩))
    simp only [Cmp.holds, gridBarCount59, metaGridArr59, pushGridArr]; split_ifs <;> omega

private theorem step_when_no_pending {K reach p w init g s sched} (hfits : p.FitsRelay)
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w) ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched s)
    (inv : FwdNoIntraInv K reach p w init g s) (hnil : s.pending = []) (hrem : 0 < remSteps K g) :
    ∃ a next, step (multiForwardingNoIntraBarLaunch K reach p w) s (.agent a) next := by
  have hreadyOr : (∃ a pc, s.pc a = some (.ready pc)) ∨
      (∀ r : Fin 4, s.pc (metaCta r) ≠ none → g.mEmit r < K * 59 ∧ g.mSeg r = g.mEmit r + 1 ∧
        s.pc (metaCta r) = some (.waiting (metaNoIntraRepStep p r (g.mEmit r / 59) ⟨g.mEmit r % 59, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.mEmit r + 1))) ∧
      (∀ r : Fin 4, s.pc (pushCta r) ≠ none → g.pEmit r < K * 27 ∧ g.pSeg r = g.pEmit r + 1 ∧
        s.pc (pushCta r) = some (.waiting (pushRepStep p r (g.pEmit r / 27) ⟨g.pEmit r % 27, Nat.mod_lt _ (by decide)⟩).emit [] (fun _ => g.pEmit r + 1))) := by
    by_cases hex : ∃ a pc, s.pc a = some (.ready pc)
    · exact Or.inl hex
    · right
      refine ⟨fun r hne => ?_, fun r hne => ?_⟩
      · rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · exact absurd ⟨metaCta r, g.mEmit r, hpc⟩ hex
        · exact ⟨hlt, hse, hpc⟩
        · exact absurd hpc hne
      · rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, hse, hpc⟩ | ⟨_, _, hpc⟩
        · exact absurd ⟨pushCta r, g.pEmit r, hpc⟩ hex
        · exact ⟨hlt, hse, hpc⟩
        · exact absurd hpc hne
  rcases hreadyOr with ⟨a, pc, atPC⟩ | ⟨hMwait, hPwait⟩
  · obtain ⟨next, hst⟩ := ready_agent_can_step hfits run inv atPC
    exact ⟨a, next, hst⟩
  have hNotAllDone : (∃ r : Fin 4, g.mEmit r < K * 59) ∨ (∃ r : Fin 4, g.pEmit r < K * 27) := by
    by_contra hall
    have hallM : ∀ r : Fin 4, K * 59 ≤ g.mEmit r := fun r => by by_contra h; exact hall (Or.inl ⟨r, by omega⟩)
    have hallP : ∀ r : Fin 4, K * 27 ≤ g.pEmit r := fun r => by by_contra h; exact hall (Or.inr ⟨r, by omega⟩)
    have hr0 : ∀ r : Fin 4, remRank K g r = 0 := fun r => by
      have hm := hallM r; have hp := hallP r
      have hmb := inv.mBounds r; have hpb := inv.pBounds r
      have hms : g.mSeg r = K * 59 + 1 := by
        rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (metaCta r) ≠ none := by rw [hpc]; simp
          have := (hMwait r hne).1; omega
        · omega
        · exact hse
      have hps : g.pSeg r = K * 27 + 1 := by
        rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨hlt, _, _⟩ | ⟨_, hse, _⟩
        · exfalso; have hne : s.pc (pushCta r) ≠ none := by rw [hpc]; simp
          have := (hPwait r hne).1; omega
        · omega
        · exact hse
      unfold remRank; omega
    have hrem0 : remSteps K g = 0 := by unfold remSteps; rw [hr0 0, hr0 1, hr0 2, hr0 3]
    omega
  let ranks : List Nat :=
    [metaPhaseRank K (g.mEmit 0), metaPhaseRank K (g.mEmit 1), metaPhaseRank K (g.mEmit 2), metaPhaseRank K (g.mEmit 3),
     pushPhaseRank K (g.pEmit 0), pushPhaseRank K (g.pEmit 1), pushPhaseRank K (g.pEmit 2), pushPhaseRank K (g.pEmit 3)]
  let M : Nat := ranks.foldl Nat.min (K * 16)
  have hMle : ∀ x ∈ ranks, M ≤ x := by
    have hfold : ∀ (l : List Nat) (acc : Nat), (l.foldl Nat.min acc ≤ acc) ∧ ∀ x ∈ l, l.foldl Nat.min acc ≤ x := by
      intro l
      induction l with
      | nil => intro acc; exact ⟨Nat.le_refl _, fun _ hx => by cases hx⟩
      | cons a as ih =>
        intro acc
        obtain ⟨h1, h2⟩ := ih (Nat.min acc a)
        refine ⟨Nat.le_trans h1 (Nat.min_le_left _ _), fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact Nat.le_trans h1 (Nat.min_le_right _ _)
        · exact h2 x hx'
    exact (hfold ranks (K * 16)).2
  have hMlt : M < K * 16 := by
    rcases hNotAllDone with ⟨r, hr⟩ | ⟨r, hr⟩
    · have hmem : metaPhaseRank K (g.mEmit r) ∈ ranks := by fin_cases r <;> simp [ranks]
      exact Nat.lt_of_le_of_lt (hMle _ hmem) (metaPhaseRank_lt K _ hr)
    · have hmem : pushPhaseRank K (g.pEmit r) ∈ ranks := by fin_cases r <;> simp [ranks]
      exact Nat.lt_of_le_of_lt (hMle _ hmem) (pushPhaseRank_lt K _ hr)
  have hMmem : M ∈ ranks := by
    have hfold : ∀ (l : List Nat) (acc : Nat), l.foldl Nat.min acc = acc ∨ l.foldl Nat.min acc ∈ l := by
      intro l
      induction l with
      | nil => intro acc; exact Or.inl rfl
      | cons a as ih =>
        intro acc
        simp only [List.foldl_cons]
        rcases ih (Nat.min acc a) with h | h
        · rw [h]
          rcases Nat.le_total acc a with hle | hle
          · left; exact Nat.min_eq_left hle
          · right; have hm : acc.min a = a := Nat.min_eq_right hle; rw [hm]; simp
        · exact Or.inr (List.mem_cons_of_mem _ h)
    rcases hfold ranks (K * 16) with h | h
    · omega
    · exact h
  have hMetaGe : ∀ r' : Fin 4, M ≤ metaPhaseRank K (g.mEmit r') := fun r' =>
    hMle _ (by fin_cases r' <;> simp [ranks])
  have hPushGe : ∀ r' : Fin 4, M ≤ pushPhaseRank K (g.pEmit r') := fun r' =>
    hMle _ (by fin_cases r' <;> simp [ranks])
  have hStepIfEnabled : ∀ (a : Agent) (ev : Emission) (kfn : List (Option MemCell) → Nat),
      s.pc a = some (.waiting ev [] kfn) →
      (∀ c cmp n m actual, ev.event = .wait c cmp n m →
        s.count? (multiForwardingNoIntraBarLaunch K reach p w).initialCount c = some actual → cmp.holds actual n) →
      ∃ next, step (multiForwardingNoIntraBarLaunch K reach p w) s (.agent a) next := by
    intro a ev kfn atPC hena
    rcases waiting_agent_step_or_blocked run inv atPC with hst | hblk
    · exact hst
    · exfalso
      obtain ⟨_, pre, head, post, m', vs, hcons, fg, _, _, hreason⟩ := hblk
      have hpre : pre = [] := by cases pre with | nil => rfl | cons _ _ => simp at hcons
      subst hpre; simp at hcons; rcases hcons with ⟨rfl, rfl⟩
      cases fg
      rcases hreason with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hnot⟩
      · rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> (rw [hnil] at ho; cases ho)
      · exact hnot (hena c cmp n m actual hev hread)
  have hAttain : (∃ r : Fin 4, M = metaPhaseRank K (g.mEmit r)) ∨ (∃ r : Fin 4, M = pushPhaseRank K (g.pEmit r)) := by
    simp only [ranks, List.mem_cons, List.not_mem_nil, or_false] at hMmem
    rcases hMmem with h | h | h | h | h | h | h | h
    · exact Or.inl ⟨0, h⟩
    · exact Or.inl ⟨1, h⟩
    · exact Or.inl ⟨2, h⟩
    · exact Or.inl ⟨3, h⟩
    · exact Or.inr ⟨0, h⟩
    · exact Or.inr ⟨1, h⟩
    · exact Or.inr ⟨2, h⟩
    · exact Or.inr ⟨3, h⟩
  rcases hAttain with ⟨r, hMr⟩ | ⟨r, hMr⟩
  · have hltK : g.mEmit r < K * 59 := by
      by_contra hge; unfold metaPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
    have hneNone : s.pc (metaCta r) ≠ none := by
      rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · omega
    obtain ⟨_, _, atPC⟩ := hMwait r hneNone
    exact ⟨metaCta r, hStepIfEnabled (metaCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => meta_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩
  · have hltK : g.pEmit r < K * 27 := by
      by_contra hge; unfold pushPhaseRank at hMr; rw [if_pos (by omega)] at hMr; omega
    have hneNone : s.pc (pushCta r) ≠ none := by
      rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, _, _⟩
      · rw [hpc]; simp
      · rw [hpc]; simp
      · omega
    obtain ⟨_, _, atPC⟩ := hPwait r hneNone
    exact ⟨pushCta r, hStepIfEnabled (pushCta r) _ _ atPC
      (fun _ _ _ _ _ hev hread => push_wait_enabled_at_min inv hnil M r hMr hMlt hMetaGe hPushGe hev hread)⟩

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Every reachable prefix of `multiForwardingNoIntraBarLaunch K reach` can be extended to a complete run
(`CanCompleteFromEveryPrefix`, proving deadlock freedom from EVERY interleaving!). -/
theorem fwdNoIntraBar_can_complete (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (multiForwardingNoIntraBarLaunch K reach p w) init := by
  have hstrong : ∀ (n : Nat) {sched : Schedule} {s : Config Nat} {g : Ghost},
      Run (multiForwardingNoIntraBarLaunch K reach p w) ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched s →
      FwdNoIntraInv K reach p w init g s → remSteps K g ≤ n →
      ∃ rest final, Run (multiForwardingNoIntraBarLaunch K reach p w) s rest final ∧ Complete final := by
    intro n
    induction n with
    | zero =>
      intro sched s g _ inv hle
      have h0 : remSteps K g = 0 := by omega
      obtain ⟨rest, s', g', rdrain, inv', hnil', hrem'⟩ := drainPending hfits s.pending.length inv rfl
      have h0' : remSteps K g' = 0 := by omega
      refine ⟨rest, s', rdrain, fun a => ?_, fun o ho => by rw [hnil'] at ho; cases ho⟩
      cases hr : agentRole a with
      | none => exact inv'.pcNone a hr
      | some pair =>
        rcases pair with ⟨isMeta, r⟩
        have ha := agentRole_eq_some_iff.mp hr
        cases isMeta with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
          have hdone := remSteps_zero_push inv' h0' r
          rcases inv'.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · omega
          · omega
          · exact hpc
        | true =>
          simp only [↓reduceIte] at ha; subst ha
          have hdone := remSteps_zero_meta inv' h0' r
          rcases inv'.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
          · omega
          · omega
          · exact hpc
    | succ m ih =>
      intro sched s g run inv hle
      obtain ⟨rest1, s1, g1, rdrain, inv1, hnil1, hrem1⟩ := drainPending hfits s.pending.length inv rfl
      have run1 : Run (multiForwardingNoIntraBarLaunch K reach p w)
          ((multiForwardingNoIntraBarLaunch K reach p w).initial init) (sched ++ rest1) s1 := run_append run rdrain
      by_cases h0 : remSteps K g1 = 0
      · refine ⟨rest1, s1, rdrain, fun a => ?_, fun o ho => by rw [hnil1] at ho; cases ho⟩
        cases hr : agentRole a with
        | none => exact inv1.pcNone a hr
        | some pair =>
          rcases pair with ⟨isMeta, r⟩
          have ha := agentRole_eq_some_iff.mp hr
          cases isMeta with
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte] at ha; subst ha
            have hdone := remSteps_zero_push inv1 h0 r
            rcases inv1.pcPush r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
            · omega
            · omega
            · exact hpc
          | true =>
            simp only [↓reduceIte] at ha; subst ha
            have hdone := remSteps_zero_meta inv1 h0 r
            rcases inv1.pcMeta r with ⟨hse, _⟩ | ⟨hlt, _, _⟩ | ⟨_, _, hpc⟩
            · omega
            · omega
            · exact hpc
      · obtain ⟨a, s2, hstep⟩ := step_when_no_pending hfits run1 inv1 hnil1 (by omega)
        have run2 : Run (multiForwardingNoIntraBarLaunch K reach p w)
            ((multiForwardingNoIntraBarLaunch K reach p w).initial init) ((sched ++ rest1) ++ [.agent a]) s2 :=
          run_append run1 (.cons hstep (.nil _))
        obtain ⟨g2, inv2⟩ := fwdInv_run K reach p w hfits hinit run2
        have hlt := remSteps_after_step_lt inv1 inv2 hstep
        obtain ⟨rest2, final, rtail, hfinal⟩ := ih run2 inv2 (by omega)
        exact ⟨rest1 ++ .agent a :: rest2, final, run_append rdrain (.cons hstep rtail), hfinal⟩
  intro sched f run
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  exact hstrong (remSteps K g) run inv (Nat.le_refl _)

/-- Existential completion (`Completes`) for `multiForwardingNoIntraBarLaunch K reach`. -/
theorem fwdNoIntraBar_completes (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (multiForwardingNoIntraBarLaunch K reach p w) init := by
  obtain ⟨sched, final, run, hcomp⟩ :=
    fwdNoIntraBar_can_complete K reach p w hfits hinit [] _ (.nil _)
  exact ⟨sched, final, run, hcomp, fwdNoIntraBar_drf K reach p w hfits hinit sched final run⟩

theorem forwardingNoIntraBar_can_complete (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_can_complete 1 reach p w hfits hinit

theorem forwardingNoIntraBar_completes (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_completes 1 reach p w hfits hinit

/-! ## 10. Full postcondition (`Postcondition`, signed S7 `AllToAllV`), `ImplementsAll`, and sequential 2-launch physical reuse -/

/-- Every completed run of `multiForwardingNoIntraBarLaunch K reach` (`0 < K`) satisfies
`Postcondition K p init final`:
- P8 `CountsAgree l` and `OffsetsAgree l` for every launch `l < K`,
- Exact physical cell delivery in Hop-1 `transfer_buffer` and Hop-2 `fwd_buffer` for every `l < K`,
- Exact physical cell delivery in `output` (`final.mem.cell (outputDataCell s d k) = init.cell (sendDataCell s d k)`),
- Signed S7 `AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem)`,
- Every signal word finishes at `1` (dirty post-launch state ready for the next launch's C8 zeroing!),
- Exterior memory framing (`¬ WrittenCell K p q → final.mem.cell q = init.cell q`). -/
theorem fwdNoIntraBar_post (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition K p init final := by
  obtain ⟨g, inv⟩ := fwdInv_run K reach p w hfits hinit run
  have hMDone : ∀ r : Fin 4, g.mSeg r = K * 59 + 1 ∧ g.mEmit r = K * 59 := fun r => by
    rcases inv.pcMeta r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · rw [hcomp.1 (metaCta r)] at hpc; cases hpc
    · exact ⟨hs, he⟩
  have hPDone : ∀ r : Fin 4, g.pSeg r = K * 27 + 1 ∧ g.pEmit r = K * 27 := fun r => by
    rcases inv.pcPush r with ⟨_, hpc⟩ | ⟨_, _, hpc⟩ | ⟨he, hs, _⟩
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · rw [hcomp.1 (pushCta r)] at hpc; cases hpc
    · exact ⟨hs, he⟩
  have hAllDeliv : ∀ tag : TxTag, tag.launch < K → g.deliv tag = true := fun tag hlK => by
    have hti : (tagInit59 g) tag = true := by
      cases tag with
      | split l s d =>
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq, (hMDone s).2]
        dsimp only [TxTag.launch] at hlK; have := d.isLt; omega
      | offset l s d =>
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq, (hMDone s).2]
        dsimp only [TxTag.launch] at hlK; have := d.isLt; omega
      | data l s d =>
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, (hPDone s).2]
        dsimp only [TxTag.launch] at hlK
        rcases fin2_cases (nodeOf d) with hnd | hnd <;> simp [hnd] <;> have := (localRankOf d).isLt <;> omega
      | fwd l s d =>
        simp only [tagInit59, TxTag.isMeta, TxTag.rank, txInitStep59, ↓reduceIte, decide_eq_true_eq, (hMDone _).2]
        dsimp only [TxTag.launch] at hlK
        rcases fin2_cases (localRankOf d) with hld | hld <;> simp [hld] <;> have := (nodeOf s).isLt <;> omega
    have hne : g.deliv tag ≠ false := fun hd => by
      obtain ⟨o, ho, _, htr, _⟩ := inv.pendingOfTag tag hlK hti hd
      have hnone := hcomp.2 o ho
      obtain ⟨b, hb, _, _⟩ := tag_completion_counter inv tag hti
      rw [htr, hb] at hnone; simp at hnone
    exact Bool.eq_true_of_not_eq_false hne
  have hp8 : ∀ l < K, CountsAgree l p final.mem ∧ OffsetsAgree l p final.mem := fun l hl =>
    ⟨fun d s0 => ⟨inv.memRecvSplits l d s0 (hAllDeliv (.split l s0 d) hl),
                  inv.memOutSplits d s0 (by have := (hMDone d).1; omega)⟩,
     fun d s0 => ⟨inv.memRecvOffsets l d s0 (hAllDeliv (.offset l s0 d) hl),
                  inv.memOutOff d s0 (by have := (hMDone d).1; omega)⟩⟩
  have hstage : ∀ l < K, ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.relayDataCell l s d k) = init.cell (p.sendDataCell s d k) ∧
      final.mem.cell (p.recvDataCell l s d k) = init.cell (p.sendDataCell s d k) :=
    fun l hl s d k hk =>
      ⟨inv.memRelayData l s d k hk (hAllDeliv (.data l s d) hl),
       inv.memRecvData l s d k hk (hAllDeliv (.fwd l s d) hl)⟩
  have hphys : ∀ s d : Fin 4, ∀ k < p.count s d * p.H,
      final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k) := by
    intro s d k hk
    apply inv.memOutputData s d k hk
    rcases fin2_cases (localRankOf s) with hlr | hlr
    · exact Or.inl ⟨hlr, by have := (hMDone d).1; omega⟩
    · exact Or.inr ⟨hlr, by have := (hPDone d).1; omega⟩
  have ha2a : AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) := by
    intro s d i hi j
    unfold outputTensor inputTensor Params.compactLayout
    dsimp only
    have hk : i * p.H + j.val < p.count s d * p.H := by
      have h1 : (i + 1) * p.H ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H (Nat.succ_le_of_lt hi)
      have hj := j.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    have hcell := hphys s d (i * p.H + j.val) hk
    have h1 : outputCell d ((p.recvOffset d s + i) * p.H + j.val) = p.outputDataCell s d (i * p.H + j.val) := by
      simp only [Params.outputDataCell, Nat.add_mul, Nat.add_assoc]
    have h2 : inputCell s ((p.sendOffset s d + i) * p.H + j.val) = p.sendDataCell s d (i * p.H + j.val) := by
      simp only [Params.sendDataCell, Nat.add_mul, Nat.add_assoc]
    rw [h1, h2, hcell]
  have hsigEnd : ∀ r : Fin 4, ∀ idx : Fin 12, final.mem.cell (sigCellOf r idx) = .of .nat 1 := by
    intro r idx
    have hz : sigZeroCnt59 (g.mEmit r) idx = K := by
      unfold sigZeroCnt59; rw [(hMDone r).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 59)]
    have hw : sigWriteCnt59 g r idx = K := by
      have hlock := inv.sigLockstep r idx
      have hge : K ≤ sigWriteCnt59 g r idx := by
        unfold sigWriteCnt59
        split_ifs with h8 h10
        · have hdel := hAllDeliv (metaTag (K - 1) ⟨idx.val / 2, by omega⟩ r ⟨idx.val % 2, by omega⟩)
            (by unfold metaTag; split_ifs <;> dsimp only [TxTag.launch] <;> omega)
          have hmdc := ((inv.metaDelivEq r ⟨idx.val / 2, by omega⟩ ⟨idx.val % 2, by omega⟩).2 (K - 1) (by omega)).mp hdel
          omega
        · unfold relayBumpCnt; rw [(hPDone _).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 27)]
        · unfold fwdBumpCnt59; rw [(hMDone _).2]; simp [Nat.mul_div_cancel _ (by decide : 0 < 59)]
      omega
    have hne0 : K ≠ 0 := by omega
    simp [inv.memSig r idx, hz, hw, hne0]
  exact ⟨hp8, hstage, hphys, ha2a, hsigEnd, inv.memFrame⟩

/-- Signed `ImplementsAll` against `Postcondition K p init` (`0 < K`), at EVERY `reach : ShmemReach`
(including headline `reach = .ownRank`), even from arbitrary dirty initial signal values! -/
theorem fwdNoIntraBar_implements_all (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (multiForwardingNoIntraBarLaunch K reach p w) init (Postcondition K p init) :=
  ⟨fwdNoIntraBar_safe K reach p w hfits hinit,
   fun _ _ run hcomp => fwdNoIntraBar_post K hK reach p w hfits hinit run hcomp⟩

theorem forwardingNoIntraBar_post (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingNoIntraBarLaunch reach p w) ((forwardingNoIntraBarLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition 1 p init final :=
  fwdNoIntraBar_post 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

theorem forwardingNoIntraBar_implements_all (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (forwardingNoIntraBarLaunch reach p w) init (Postcondition 1 p init) :=
  fwdNoIntraBar_implements_all 1 Nat.zero_lt_one reach p w hfits hinit

/-- **Sequential Two-Launch Physical In-Place Reuse (at `reach = .ownRank` and arbitrary `reach`):**
Starting from ANY `init₀` with `ValidInit p init₀` (even arbitrary dirty initial signal words!) and
completing launch 0 (`forwardingNoIntraBarLaunch reach p w` → `f₀`, where ALL 48 signal words are dirty `= 1`
and ALL physical `stage = 0` buffers `recv_splits`, `recv_offsets`, `transfer_buffer`, `fwd_buffer`,
`output` hold launch-0 data), a SECOND launch of the EXACT SAME `forwardingNoIntraBarLaunch reach p w` starting
from `f₀.mem` (reusing the EXACT SAME physical `stage = 0` buffers AND dirty signals in-place!):
1. satisfies `ValidInit p f₀.mem`,
2. has all 48 signal words dirty (`= 1`) entering launch 1,
3. satisfies `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against
   `Postcondition 1 p init₀` (same `inputTensor p init₀`, P8 `CountsAgree`/`OffsetsAgree`, signed S7
   `AllToAllV`, and exterior framing against `init₀`)! -/
theorem fwdNoIntraBar_sequential_two_launch_reuse (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init₀ : DistState} (hinit₀ : ValidInit p init₀)
    {sched₀ : Schedule} {f₀ : Config Nat}
    (run₀ : Run (forwardingNoIntraBarLaunch reach p w) ((forwardingNoIntraBarLaunch reach p w).initial init₀) sched₀ f₀)
    (hcomp₀ : Complete f₀) :
    ValidInit p f₀.mem ∧
    (∀ r : Fin 4, ∀ idx : Fin 12, f₀.mem.cell (sigCellOf r idx) = .of .nat 1) ∧
    Safe (forwardingNoIntraBarLaunch reach p w) f₀.mem ∧
    CanCompleteFromEveryPrefix (forwardingNoIntraBarLaunch reach p w) f₀.mem ∧
    Completes (forwardingNoIntraBarLaunch reach p w) f₀.mem ∧
    ImplementsAll (forwardingNoIntraBarLaunch reach p w) f₀.mem (Postcondition 1 p init₀) := by
  obtain ⟨g₀, inv₀⟩ := fwdInv_run 1 reach p w hfits hinit₀ run₀
  have hpost₀ := forwardingNoIntraBar_post reach p w hfits hinit₀ run₀ hcomp₀
  have hvalid₁ : ValidInit p f₀.mem := fun s d => inv₀.memInSplits s d
  have hsafe₁ := forwardingNoIntraBar_safe reach p w hfits hvalid₁
  have hlive₁ := forwardingNoIntraBar_can_complete reach p w hfits hvalid₁
  have hcomp₁ := forwardingNoIntraBar_completes reach p w hfits hvalid₁
  refine ⟨hvalid₁, hpost₀.2.2.2.2.1, hsafe₁, hlive₁, hcomp₁, hsafe₁, ?_⟩
  intro sched₁ f₁ run₁ hc₁
  have hpost₁ := forwardingNoIntraBar_post reach p w hfits hvalid₁ run₁ hc₁
  have hinEq : inputTensor p f₀.mem = inputTensor p init₀ := by
    funext s ij; unfold inputTensor; rw [inv₀.memInput s _]
  refine ⟨hpost₁.1, fun l hl s d k hk => ?_, fun s d k hk => ?_, ?_, hpost₁.2.2.2.2.1, fun q hnw => ?_⟩
  · have h := hpost₁.2.1 l hl s d k hk
    simp only [Params.sendDataCell, inv₀.memInput] at h; exact h
  · have h := hpost₁.2.2.1 s d k hk
    simp only [Params.sendDataCell, inv₀.memInput] at h; exact h
  · rw [← hinEq]; exact hpost₁.2.2.2.1
  · rw [hpost₁.2.2.2.2.2 q hnw, hpost₀.2.2.2.2.2 q hnw]



/-! ## 11. Must-Fail Control on `fwdNoIntraBarLaunch`: Dropping C4 Relay Signal Wait (`fwdNoIntraBarDropRelayWaitLaunch`) -/

private theorem metaNoIntraDropRelayStep_eq_metaFlagStep (flags : FwdFlags) (p : Params) (r : Fin 4)
    {pc : Nat} (hlt : pc < 42) (h32 : pc ≠ 32) (h33 : pc ≠ 33) :
    metaNoIntraDropRelayStep flags p r 0 ⟨pc, by omega⟩ = metaFlagStep flags p r 0 ⟨pc, by omega⟩ := by
  have hemb : embedNoIntra ⟨pc, by omega⟩ = ⟨pc, by omega⟩ := by simp [embedNoIntra, hlt]
  have hne32 : metaNoIntraStepKind ⟨pc, by omega⟩ ≠ .computeOutRelayWait0 := by
    intro h; have := metaNoIntraStepKind_stepValNoIntra ⟨pc, by omega⟩
    unfold metaNoIntraStepKind at h; rw [h] at this; simp [stepValNoIntra] at this; omega
  have hne33 : metaNoIntraStepKind ⟨pc, by omega⟩ ≠ .relayWait1 := by
    intro h; have := metaNoIntraStepKind_stepValNoIntra ⟨pc, by omega⟩
    unfold metaNoIntraStepKind at h; rw [h] at this; simp [stepValNoIntra] at this; omega
  unfold metaNoIntraDropRelayStep
  split
  · rename_i h; exact absurd h hne32
  · rename_i h; exact absurd h hne33
  · simp [metaNoIntraStep, hemb]

/-- Minimal single-route D3 parameters: `H = 1`, `maxNumToken = 2`, rank `0` (node 0, local 0)
sends 1 token row to rank `3` (node 1, local 1) via relay rank `2` (node 1, local 0). -/
def noIntraNegParams : Params where
  H := 1
  maxNumToken := 2
  count := fun s d => if s = 0 ∧ d = 3 then 1 else 0

theorem noIntraNegParams_fits : noIntraNegParams.FitsRelay := by
  intro s tn
  fin_cases s <;> fin_cases tn <;> decide

/-- Encode a real scalar as a BF16 `MemCell`. -/
noncomputable def noIntraBf16Cell (v : ℝ) : MemCell := .of .bf16 (FloatDType.bf16.ofReal v)

theorem noIntraBf16Cell_seven_ne_nine : noIntraBf16Cell 7 ≠ noIntraBf16Cell 9 := by
  intro h
  have h1 := congrArg (fun c => (c.readAs .bf16).bind id) h
  simp [noIntraBf16Cell, FloatDType.ofReal] at h1

/-- Concrete valid initial state for `noIntraNegParams` with configurable initial signal word value
`initSig` (`0` for clean init, `1` for dirty post-launch signal reuse). -/
noncomputable def noIntraNegInitWithSig (initSig : Nat) : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      if q.region = "in_splits" then
        if q.space = .global 0 ∧ q.offset = 3 then .of .nat 1 else .of .nat 0
      else if q.region = "meta_signal" ∨ q.region = "relay_signal" ∨ q.region = "fwd_signal" then
        .of .nat initSig
      else if q.region = "input" then
        noIntraBf16Cell 9
      else if q.region = "transfer_buffer" ∨ q.region = "fwd_buffer" ∨ q.region = "output" then
        noIntraBf16Cell 7
      else
        .of .nat 0 }

noncomputable abbrev noIntraNegInit : DistState := noIntraNegInitWithSig 0
noncomputable abbrev noIntraDirtyNegInit : DistState := noIntraNegInitWithSig 1

theorem noIntraNegInitWithSig_valid (initSig : Nat) : ValidInit noIntraNegParams (noIntraNegInitWithSig initSig) := by
  intro s d
  fin_cases s <;> fin_cases d <;> simp [noIntraNegInitWithSig, noIntraNegParams, inSplitsCell]

theorem noIntraNegInit_valid : ValidInit noIntraNegParams noIntraNegInit := noIntraNegInitWithSig_valid 0
theorem noIntraDirtyNegInit_valid : ValidInit noIntraNegParams noIntraDirtyNegInit := noIntraNegInitWithSig_valid 1

theorem noIntraNegParams_sendDataCell_0_3 : noIntraNegParams.sendDataCell 0 3 0 = inputCell 0 0 := by
  simp [Params.sendDataCell, Params.sendOffset, prefixSum, noIntraNegParams]

theorem noIntraNegParams_relayDataCell_0_3 : noIntraNegParams.relayDataCell 0 0 3 0 = relayCell 2 0 := by
  simp [Params.relayDataCell, Params.perNodeOffset, noIntraNegParams, relayOf, nodeOf, localRankOf, rankOf]

theorem noIntraNegParams_recvDataCell_0_3 : noIntraNegParams.recvDataCell 0 0 3 0 = recvCell 3 0 := by
  simp [Params.recvDataCell, noIntraNegParams]

theorem noIntraNegParams_outputDataCell_0_3 : noIntraNegParams.outputDataCell 0 3 0 = outputCell 3 0 := by
  simp [Params.outputDataCell, Params.recvOffset, prefixSum, noIntraNegParams]

private theorem noIntraNegParams_dataPut_0_3 :
    dataPut 0 noIntraNegParams 0 3 =
      ⟨[inputCell 0 0], [relayCell 2 0], true,
        some ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩⟩ := by
  unfold dataPut
  have h1 : noIntraNegParams.count 0 3 * noIntraNegParams.H = 1 := rfl
  rw [h1]
  simp [noIntraNegParams_sendDataCell_0_3, noIntraNegParams_relayDataCell_0_3]

private theorem noIntraNegParams_dataPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    dataPut 0 noIntraNegParams s d =
      ⟨[], [], true, some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩ := by
  simp [dataPut, noIntraNegParams, hne]

private theorem noIntraNegParams_fwdPut_0_3 :
    fwdPut 0 noIntraNegParams 0 3 =
      ⟨[relayCell 2 0], [recvCell 3 0], true,
        some ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩⟩ := by
  unfold fwdPut
  have h1 : noIntraNegParams.count 0 3 * noIntraNegParams.H = 1 := rfl
  rw [h1]
  simp [noIntraNegParams_relayDataCell_0_3, noIntraNegParams_recvDataCell_0_3, relayOf, nodeOf, localRankOf, rankOf]

private theorem noIntraNegParams_fwdPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    fwdPut 0 noIntraNegParams s d =
      ⟨[], [], true, some ⟨.delivered (metaCta (relayOf s (nodeOf d))), .add, 1, .shmem .release⟩⟩ := by
  simp [fwdPut, noIntraNegParams, hne]

/-! ## 2. Pending-balance & adjacent-index `¬ HB` lemmas -/

private theorem inFlight_of_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {o : Outstanding} (ho : o ∈ s.pending)
    {q : Addr} (hq : q ∈ o.transfer.dst) : InFlight s.trace q := by
  have hbal := trace_pending_balance run o.transfer
  have hpos : 0 < s.pending.countP (fun o' => decide (o'.transfer = o.transfer)) :=
    List.countP_pos_iff.mpr ⟨o, ho, by simp⟩
  refine ⟨o.transfer, ?_, hq⟩
  unfold Transfer.pending
  have h1 : s.trace.countP (fun x => x.2 = .initiate o.transfer) =
      s.trace.countP (fun x => decide (x.2 = .initiate o.transfer)) := rfl
  have h2 : s.trace.countP (fun x => x.2 = .complete o.transfer) =
      s.trace.countP (fun x => decide (x.2 = .complete o.transfer)) := rfl
  omega

private theorem directHB_of_hb_succ {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    (hhb : HB l h q i (i + 1)) : DirectHB l h q i (i + 1) := by
  cases hhb with
  | single d => exact d
  | tail h1 h2 =>
    have := HB.lt h1
    have := h2.choose_spec.choose_spec.2.2.1
    omega

private theorem not_hb_delivered_to_delivered {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    {a b : Agent} {t t' : Transfer} {st st' : Nat}
    (hi : h[i]? = some (.delivered a t st))
    (hj : h[i + 1]? = some (.delivered b t' st')) :
    ¬ HB l h q i (i + 1) := by
  intro hhb
  obtain ⟨x, y, hx, hy, _, hdir⟩ := directHB_of_hb_succ hhb
  rw [hi] at hx; cases hx; rw [hj] at hy; cases hy
  rcases hdir with hpo | hround | hinit | hsync | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpo
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hround
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, hx', _⟩ := hinit; cases hx'
  · obtain ⟨_, _, _, _, _, hy', _, _, ⟨_, _, _, _, haq, _⟩⟩ := hsync
    simp [Occurrence.event?] at hy'; rcases hy' with rfl; simp [Event.acquireOf?] at haq
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hcnt
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, hyw, _⟩ := hbar.target
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hlt1, hlt2, _⟩ := hquiet.counted; omega


private structure NegState where
  mPC : Fin 4 → Nat
  pPC : Fin 4 → Nat
  sig : Fin 4 → Fin 12 → Nat
  metaDeliv : Fin 4 → Fin 4 → Fin 2 → Bool
  dataInit : Bool
  dataDeliv : Bool
  fwdInit : Bool
  fwdDeliv : Bool
  pushDeliv : Fin 4 → Nat
  fwdDelivCnt : Fin 4 → Nat

private def NegState.init (initSig : Nat) : NegState where
  mPC := fun _ => 0
  pPC := fun _ => 0
  sig := fun _ _ => initSig
  metaDeliv := fun _ _ _ => false
  dataInit := false
  dataDeliv := false
  fwdInit := false
  fwdDeliv := false
  pushDeliv := fun _ => 0
  fwdDelivCnt := fun _ => 0

private def NegState.peBarCnt (openPe : Bool) (ns : NegState) : Nat :=
  if openPe then
    (if 12 < ns.mPC 0 then 1 else 0) + (if 12 < ns.mPC 1 then 1 else 0) +
    (if 12 < ns.mPC 2 then 1 else 0) + (if 12 < ns.mPC 3 then 1 else 0)
  else 0

private def NegState.gridBarCnt (ns : NegState) (r : Fin 4) : Nat :=
  (if 14 < ns.mPC r then 1 else 0) + (if 42 < ns.mPC r then 1 else 0) +
  (if 0 < ns.pPC r then 1 else 0) + (if 12 < ns.pPC r then 1 else 0)

private def Reachable (l : Launch Nat) (init : DistState) (s : Config Nat) : Prop :=
  ∃ sched, Run l (l.initial init) sched s

private theorem reachable_step {l : Launch Nat} {init : DistState} {s s' : Config Nat} {c : Choice}
    (hr : Reachable l init s) (hst : step l s c s') : Reachable l init s' := by
  obtain ⟨cs, r⟩ := hr
  exact ⟨cs ++ [c], run_append r (.cons hst (.nil _))⟩

private theorem counter_val_append {ic : Counter → Nat} {tr : Trace} {a : Agent} {e : Event} {c : Counter} :
    Counter.value ic (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value ic tr c) b.amount else Counter.value ic tr c
      | none => Counter.value ic tr c := by
  simp [Counter.value, List.foldl_append]; rfl

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem sigCell_region_ne {r : Fin 4} {idx : Fin 12} {q : Addr}
    (h1 : q.region ≠ "meta_signal") (h2 : q.region ≠ "relay_signal") (h3 : q.region ≠ "fwd_signal") :
    sigCellOf r idx ≠ q := by
  unfold sigCellOf; split_ifs <;> intro heq <;>
    (have hr := congrArg Addr.region heq; simp [metaSigCell, relaySigCell, fwdSigCell] at hr)
  · exact h1 hr.symm
  · exact h2 hr.symm
  · exact h3 hr.symm

private theorem exec_turn {l : Launch Nat} {init : DistState} {s : Config Nat} {a : Agent}
    {pc : Nat} {st : PlanStep} {mem1 mem2 : DistState} {pend2 : List Outstanding} {ret : Option MemCell}
    (hr : Reachable l init s) (atPC : s.pc a = some (.ready pc))
    (hseg : (l.program a).segment pc = st.seg)
    (hnext : (l.program a).next pc s.mem = .emitGroup st.emit [] (fun _ => pc + 1))
    (hownSeg : st.seg.agent = a) (hownEmit : st.emit.actor.within a)
    (haccSeg : ∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt l.symm a q ∧ ¬ InFlight s.trace q)
    (hrunSeg : st.seg.run s.mem = some mem1)
    (haccEmit : st.emit.event.AccessibleBy l.symm st.emit.actor)
    (hfreeEmit : ∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q)
    (hordEmit : ¬ PendingFence { mem := mem1, history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit)
    (hfire : Fire l { mem := mem1, history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem2 pend2 ret) :
    Reachable l init
      { mem := mem2
        history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued a st.emit]
        pending := pend2
        pc := Function.update s.pc a (some (.ready (pc + 1))) } := by
  let s1 : Config Nat :=
    { mem := mem1
      history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)]
      pending := s.pending
      pc := Function.update s.pc a (some (.waiting st.emit [] (fun _ => pc + 1))) }
  have hstep1 : step l s (.agent a) s1 := by
    have hs := step.segment atPC hseg.symm hownSeg haccSeg hrunSeg
    simpa [s1, hnext, Next.cursor] using hs
  have htr1 : s1.trace = s.trace := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hstep2 : step l s1 (.agent a)
      { mem := mem2
        history := s1.history ++ [.issued a st.emit]
        pending := pend2
        pc := Function.update s1.pc a (some (.ready (pc + 1))) } :=
    step.fire (a := a) (h := st.emit) (t := []) (k := fun _ => pc + 1)
      (by simp [s1]) (by simpa using hownEmit)
      (.cons haccEmit (by simpa [htr1] using hfreeEmit) hordEmit hfire (.nil _))
  have hpcEq : Function.update s1.pc a (some (.ready (pc + 1))) = Function.update s.pc a (some (.ready (pc + 1))) := by
    simp [s1]
  rw [hpcEq] at hstep2
  exact reachable_step (reachable_step hr hstep1) hstep2

/-- Unified lightweight invariant driving ALL FIVE negative controls on `fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w`
from `noIntraNegInitWithSig initSig` (empty transfers are delivered immediately upon initiation so `s.pending`
holds only the nonempty `dataPut 0 3`, `fwdPut 0 3`, `splitPut 0 s d`, and `offsetPut 0 s d`). -/
private structure NegInv (flags : FwdFlags) (initSig : Nat) (reach : ShmemReach)
    (w : CellWrites) (ns : NegState) (s : Config Nat) : Prop where
  reachCfg : Reachable (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w) (noIntraNegInitWithSig initSig) s
  mBnd : ∀ r, ns.mPC r ≤ 42
  pBnd : ∀ r, ns.pPC r ≤ 14
  pcM : ∀ r, s.pc (metaCta r) = some (.ready (ns.mPC r))
  pcP : ∀ r, s.pc (pushCta r) = some (.ready (ns.pPC r))
  memInSplits : ∀ r d, s.mem.cell (inSplitsCell r d) = .of .nat (noIntraNegParams.count r d)
  memInput0 : s.mem.cell (inputCell 0 0) = noIntraBf16Cell 9
  memRecvSplits03 : ns.metaDeliv 0 3 0 = false → s.mem.cell (recvSplitsCell 0 3 0) = .of .nat 0
  memRelay2 : ns.dataDeliv = false → s.mem.cell (relayCell 2 0) = noIntraBf16Cell 7
  memRecv3 : ns.fwdDeliv = false → s.mem.cell (recvCell 3 0) = noIntraBf16Cell 7
  memSig : ∀ r idx, s.mem.cell (sigCellOf r idx) = .of .nat (ns.sig r idx)
  cntPe : Counter.value (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w).initialCount s.trace peBar =
      ns.peBarCnt flags.withOpenPeBar
  cntGrid : ∀ r, Counter.value (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w).initialCount s.trace (gridBar r) =
      ns.gridBarCnt r
  cntPushDeliv : ∀ r, Counter.value (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w).initialCount s.trace (.delivered (pushCta r)) =
      ns.pushDeliv r
  cntFwdDeliv : ∀ r, Counter.value (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w).initialCount s.trace (.delivered (metaCta r)) =
      ns.fwdDelivCnt r
  pendAll : ∀ o ∈ s.pending,
    (o.owner = pushCta 0 ∧ o.transfer = dataPut 0 noIntraNegParams 0 3 ∧ o.values = none ∧
      ns.dataInit = true ∧ ns.dataDeliv = false) ∨
    (o.owner = metaCta 2 ∧ o.transfer = fwdPut 0 noIntraNegParams 0 3 ∧ o.values = none ∧
      ns.fwdInit = true ∧ ns.fwdDeliv = false) ∨
    (∃ s0 d0, o.owner = metaCta s0 ∧ o.transfer = splitPut 0 s0 d0 ∧ o.values = none ∧ ns.metaDeliv s0 d0 0 = false) ∨
    (∃ s0 d0, o.owner = metaCta s0 ∧ o.transfer = offsetPut 0 s0 d0 ∧ o.values = none ∧ ns.metaDeliv s0 d0 1 = false)
  hasData03 : ns.dataInit = true → ns.dataDeliv = false →
    ∃ o ∈ s.pending, o.owner = pushCta 0 ∧ o.transfer = dataPut 0 noIntraNegParams 0 3 ∧ o.values = none
  uniqData03 : ∀ pre o post, s.pending = pre ++ o :: post → o.transfer = dataPut 0 noIntraNegParams 0 3 →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ dataPut 0 noIntraNegParams 0 3
  hasFwd03 : ns.fwdInit = true → ns.fwdDeliv = false →
    ∃ o ∈ s.pending, o.owner = metaCta 2 ∧ o.transfer = fwdPut 0 noIntraNegParams 0 3 ∧ o.values = none
  uniqFwd03 : ∀ pre o post, s.pending = pre ++ o :: post → o.transfer = fwdPut 0 noIntraNegParams 0 3 →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ fwdPut 0 noIntraNegParams 0 3
  hasMeta : ∀ s0 d0 k0, (16 + 2 * d0.val + k0.val) < ns.mPC s0 → ns.metaDeliv s0 d0 k0 = false →
    ∃ o ∈ s.pending, o.owner = metaCta s0 ∧
      o.transfer = (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) ∧ o.values = none
  uniqMeta : ∀ pre o post (s0 d0 : Fin 4) (k0 : Fin 2), s.pending = pre ++ o :: post →
    o.transfer = (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0)
  noMetaDelivBefore : ∀ s0 d0 k0, ns.mPC s0 ≤ 16 + 2 * d0.val + k0.val → ns.metaDeliv s0 d0 k0 = false
  noMetaPendBefore : ∀ o ∈ s.pending, ∀ (s0 d0 : Fin 4) (k0 : Fin 2),
    o.transfer = (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) →
    16 + 2 * d0.val + k0.val < ns.mPC s0
  noMetaPendAt12 : ∀ r, ns.mPC r ≤ 12 → ∀ o ∈ s.pending, o.owner ≠ metaCta r

private theorem negInv_init (flags : FwdFlags) (initSig : Nat) (reach : ShmemReach) (w : CellWrites) :
    NegInv flags initSig reach w (NegState.init initSig)
      ((fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w).initial (noIntraNegInitWithSig initSig)) where
  reachCfg := ⟨[], .nil _⟩
  mBnd _ := by simp [NegState.init]
  pBnd _ := by simp [NegState.init]
  pcM r := by simp [Launch.initial, fwdNoIntraBarDropRelayWaitLaunch, NegState.init]
  pcP r := by simp [Launch.initial, fwdNoIntraBarDropRelayWaitLaunch, NegState.init]
  memInSplits r d := noIntraNegInitWithSig_valid initSig r d
  memInput0 := by simp [Launch.initial, noIntraNegInitWithSig, inputCell]
  memRecvSplits03 _ := by simp [Launch.initial, noIntraNegInitWithSig, recvSplitsCell]
  memRelay2 _ := by simp [Launch.initial, noIntraNegInitWithSig, relayCell]
  memRecv3 _ := by simp [Launch.initial, noIntraNegInitWithSig, recvCell]
  memSig r idx := by
    unfold sigCellOf; split_ifs <;> simp [Launch.initial, noIntraNegInitWithSig, NegState.init, metaSigCell, relaySigCell, fwdSigCell]
  cntPe := by cases flags.withOpenPeBar <;> simp [Launch.initial, Machine.trace, Counter.value, NegState.peBarCnt, NegState.init, fwdNoIntraBarDropRelayWaitLaunch, Launch.initialCount, peBar]
  cntGrid r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.gridBarCnt, NegState.init, fwdNoIntraBarDropRelayWaitLaunch, Launch.initialCount, gridBar]
  cntPushDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.init, fwdNoIntraBarDropRelayWaitLaunch, Launch.initialCount]
  cntFwdDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.init, fwdNoIntraBarDropRelayWaitLaunch, Launch.initialCount]
  pendAll _ ho := by simp [Launch.initial] at ho
  hasData03 h := by simp [NegState.init] at h
  uniqData03 _ _ _ hp := by simp [Launch.initial] at hp
  hasFwd03 h := by simp [NegState.init] at h
  uniqFwd03 _ _ _ hp := by simp [Launch.initial] at hp
  hasMeta _ _ _ h := by simp [NegState.init] at h
  uniqMeta _ _ _ _ _ _ hp := by simp [Launch.initial] at hp
  noMetaDelivBefore _ _ _ _ := rfl
  noMetaPendBefore _ ho := by simp [Launch.initial] at ho
  noMetaPendAt12 _ _ _ ho := by simp [Launch.initial] at ho

private theorem negInv_no_blocking {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) :
    ∀ o ∈ s.pending, o.transfer.nbi = true := by
  intro o ho
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩ | ⟨_, _, _, htr, _⟩ | ⟨_, _, _, htr, _⟩ <;> (rw [htr]; rfl)

private theorem negInv_not_inFlight_of_region {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) {q : Addr}
    (h1 : q.region ≠ "recv_splits") (h2 : q.region ≠ "recv_offsets")
    (h3 : q.region ≠ "transfer_buffer") (h4 : q.region ≠ "fwd_buffer") :
    ¬ InFlight s.trace q := by
  intro hif
  obtain ⟨_, run⟩ := inv.reachCfg
  obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩ | ⟨_, _, _, htr, _⟩ | ⟨_, _, _, htr, _⟩
  · rw [htr, noIntraNegParams_dataPut_0_3] at hq; simp at hq; exact h3 (by rw [hq]; rfl)
  · rw [htr, noIntraNegParams_fwdPut_0_3] at hq; simp at hq; exact h4 (by rw [hq]; rfl)
  · rw [htr] at hq; simp [splitPut] at hq; exact h1 (by rw [hq]; rfl)
  · rw [htr] at hq; simp [offsetPut] at hq; exact h2 (by rw [hq]; rfl)

private theorem negInv_not_inFlight_sig {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) (r : Fin 4) (idx : Fin 12) :
    ¬ InFlight s.trace (sigCellOf r idx) := by
  apply negInv_not_inFlight_of_region inv <;>
    (unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])

private theorem negInv_not_inFlight_recv {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) (d0 s0 : Fin 4) (k0 : Fin 2)
    (hd : ns.metaDeliv s0 d0 k0 = true) :
    ¬ InFlight s.trace (if k0 = 0 then recvSplitsCell 0 d0 s0 else recvOffsetsCell 0 d0 s0) := by
  intro hif
  obtain ⟨_, run⟩ := inv.reachCfg
  obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩ | ⟨s1, d1, _, htr, _, hdF⟩ | ⟨s1, d1, _, htr, _, hdF⟩
  · rw [htr, noIntraNegParams_dataPut_0_3] at hq; split_ifs at hq <;> simp [recvSplitsCell, recvOffsetsCell, relayCell] at hq
  · rw [htr, noIntraNegParams_fwdPut_0_3] at hq; split_ifs at hq <;> simp [recvSplitsCell, recvOffsetsCell, recvCell] at hq
  · rw [htr] at hq; fin_cases k0
    · simp [splitPut, recvSplitsCell] at hq hd
      obtain ⟨rfl, rfl⟩ : d0 = d1 ∧ s0 = s1 := ⟨Fin.ext hq.1, Fin.ext hq.2⟩
      rw [hd] at hdF; cases hdF
    · simp [splitPut, recvSplitsCell, recvOffsetsCell] at hq
  · rw [htr] at hq; fin_cases k0
    · simp [offsetPut, recvSplitsCell, recvOffsetsCell] at hq
    · simp [offsetPut, recvOffsetsCell] at hq hd
      obtain ⟨rfl, rfl⟩ : d0 = d1 ∧ s0 = s1 := ⟨Fin.ext hq.1, Fin.ext hq.2⟩
      rw [hd] at hdF; cases hdF

private theorem negInv_no_pending_fence_non_pe {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) {mem1 : DistState} {occ : Occurrence} {x : Emission}
    (hnotArr : ∀ n o, x.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) :
    ¬ PendingFence { mem := mem1, history := s.history ++ [occ], pending := s.pending } x := by
  rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨n, o, hev⟩, _⟩)
  · have := negInv_no_blocking inv old ho; rw [this] at hnbi; cases hnbi
  · exact hnotArr n o hev

private theorem negInv_no_pending_fence_pe {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) {r : Fin 4} (h12 : ns.mPC r ≤ 12)
    {mem1 : DistState} {occ : Occurrence} {x : Emission} (hact : x.actor = metaCta r) :
    ¬ PendingFence { mem := mem1, history := s.history ++ [occ], pending := s.pending } x := by
  rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨_, old, ho, hcov⟩)
  · have := negInv_no_blocking inv old ho; rw [this] at hnbi; cases hnbi
  · have hne := inv.noMetaPendAt12 r h12 old ho
    rw [hact] at hcov
    rcases inv.pendAll old ho with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨s0, _, h1, _⟩ | ⟨s0, _, h1, _⟩
    · rw [h1] at hcov; simp [FenceCovers, metaCta, pushCta] at hcov
    · rw [h1] at hcov hne; simp [FenceCovers, metaCta] at hcov; exact hne (by congr 1; exact Fin.ext hcov.1)
    · rw [h1] at hcov hne; simp [FenceCovers, metaCta] at hcov; exact hne (by congr 1; exact Fin.ext hcov.1)
    · rw [h1] at hcov hne; simp [FenceCovers, metaCta] at hcov; exact hne (by congr 1; exact Fin.ext hcov.1)

private theorem count?_after_seg_eq {P : Type} {l : Launch P} {s : Config P} {m : DistState}
    {a : Agent} {R W : Set Addr} {c : Counter} {n : Nat}
    (hc : ∀ q, c ≠ .word q) (hval : Counter.value l.initialCount s.trace c = n) :
    ({ mem := m, history := s.history ++ [.segment a R W], pending := s.pending } : Machine).count? l.initialCount c = some n := by
  cases c with
  | word q => exact absurd rfl (hc q)
  | delivered _ | rendezvous _ | phase _ =>
    simp only [Machine.count?]
    have htr : ({ mem := m, history := s.history ++ [.segment a R W], pending := s.pending } : Machine).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, hval]

private theorem splitPut_inj {s0 d0 s1 d1 : Fin 4} (h : splitPut 0 s0 d0 = splitPut 0 s1 d1) :
    s0 = s1 ∧ d0 = d1 := by
  have := congrArg Transfer.dst h
  simp only [splitPut, List.cons.injEq, and_true, recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at this
  exact ⟨Fin.ext (by omega), Fin.ext this.1⟩

private theorem offsetPut_inj {s0 d0 s1 d1 : Fin 4} (h : offsetPut 0 s0 d0 = offsetPut 0 s1 d1) :
    s0 = s1 ∧ d0 = d1 := by
  have := congrArg Transfer.dst h
  simp only [offsetPut, List.cons.injEq, and_true, recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at this
  exact ⟨Fin.ext (by omega), Fin.ext this.1⟩

private theorem splitPut_ne_offsetPut (s0 d0 s1 d1 : Fin 4) : splitPut 0 s0 d0 ≠ offsetPut 0 s1 d1 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, offsetPut, recvSplitsCell, recvOffsetsCell] at this

private theorem dataPut03_ne_fwdPut03 : dataPut 0 noIntraNegParams 0 3 ≠ fwdPut 0 noIntraNegParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [noIntraNegParams_dataPut_0_3, noIntraNegParams_fwdPut_0_3, relayCell, recvCell] at this

private theorem splitPut_ne_data03 (s0 d0 : Fin 4) : splitPut 0 s0 d0 ≠ dataPut 0 noIntraNegParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, noIntraNegParams_dataPut_0_3, recvSplitsCell, relayCell] at this

private theorem offsetPut_ne_data03 (s0 d0 : Fin 4) : offsetPut 0 s0 d0 ≠ dataPut 0 noIntraNegParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [offsetPut, noIntraNegParams_dataPut_0_3, recvOffsetsCell, relayCell] at this

private theorem splitPut_ne_fwd03 (s0 d0 : Fin 4) : splitPut 0 s0 d0 ≠ fwdPut 0 noIntraNegParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, noIntraNegParams_fwdPut_0_3, recvSplitsCell, recvCell] at this

private theorem offsetPut_ne_fwd03 (s0 d0 : Fin 4) : offsetPut 0 s0 d0 ≠ fwdPut 0 noIntraNegParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [offsetPut, noIntraNegParams_fwdPut_0_3, recvOffsetsCell, recvCell] at this

private theorem dropRelayMetaPlan_step_at (flags : FwdFlags) (r : Fin 4) {pc : Nat} (hlt : pc < 42) :
    (planNoIntraDropRelayOf 1 flags noIntraNegParams (metaCta r))[pc]? = some (metaNoIntraDropRelayStep flags noIntraNegParams r 0 ⟨pc, by omega⟩) := by
  simp only [planNoIntraDropRelayOf, agentRole_metaCta, ↓reduceIte, metaNoIntraDropRelayPlan_getElem?, if_pos (show pc < 1 * 59 by omega)]
  have hdiv : pc / 59 = 0 := Nat.div_eq_of_lt (by omega)
  have hmod : pc % 59 = pc := Nat.mod_eq_of_lt (by omega)
  simp only [hdiv, hmod]

private theorem dropRelayPushPlan_step_at (flags : FwdFlags) (r : Fin 4) {pc : Nat} (hlt : pc < 14) :
    (planNoIntraDropRelayOf 1 flags noIntraNegParams (pushCta r))[pc]? = some (pushFlagStep flags noIntraNegParams r 0 ⟨pc, by omega⟩) := by
  simp only [planNoIntraDropRelayOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_pos (show pc < 1 * 27 by omega)]
  have hdiv : pc / 27 = 0 := Nat.div_eq_of_lt (by omega)
  have hmod : pc % 27 = pc := Nat.mod_eq_of_lt (by omega)
  simp only [hdiv, hmod]

/-- Generic builder for any `metaCta r` step (`pc < 56`) that does NOT change `pending` and does NOT
change tracked memory cells (`inSplits`, `input0`, `recvSplits03`, `relay2`, `recv3`, `sig` except via `sig'`). -/
private theorem negInv_meta_noPend {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hlt : ns.mPC r < 42) (hnotPut : ns.mPC r < 16 ∨ 24 ≤ ns.mPC r)
    (st : PlanStep) (hst : metaNoIntraDropRelayStep flags noIntraNegParams r 0 ⟨ns.mPC r, by omega⟩ = st)
    (mem1 mem2 : DistState) (ret : Option MemCell) (sig' : Fin 4 → Fin 12 → Nat)
    (hownSeg : st.seg.agent = metaCta r) (hact : st.emit.actor = metaCta r)
    (haccSeg : ∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt isSymm (metaCta r) q ∧ ¬ InFlight s.trace q)
    (hrunSeg : st.seg.run s.mem = some mem1)
    (haccEmit : st.emit.event.AccessibleBy isSymm (metaCta r))
    (hfreeEmit : ∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q)
    (hordEmit : ¬ PendingFence { mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit)
    (hfire : Fire (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w) { mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem2 s.pending ret)
    (hIn : ∀ r' d, mem2.cell (inSplitsCell r' d) = .of .nat (noIntraNegParams.count r' d))
    (hI0 : mem2.cell (inputCell 0 0) = noIntraBf16Cell 9)
    (hRS03 : ns.metaDeliv 0 3 0 = false → mem2.cell (recvSplitsCell 0 3 0) = .of .nat 0)
    (hR2 : ns.dataDeliv = false → mem2.cell (relayCell 2 0) = noIntraBf16Cell 7)
    (hR3 : ns.fwdDeliv = false → mem2.cell (recvCell 3 0) = noIntraBf16Cell 7)
    (hSig : ∀ r' idx', mem2.cell (sigCellOf r' idx') = .of .nat (sig' r' idx'))
    (hbmp : ∀ b, st.emit.event.bump? = some b →
      (b.counter = peBar → flags.withOpenPeBar = true ∧ ns.mPC r = 12 ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ r', b.counter = gridBar r' → r' = r ∧ (ns.mPC r = 14 ∨ ns.mPC r = 42) ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ n, b.counter = intraBar n → n = nodeOf r ∧ ns.mPC r = 42 ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ r', b.counter ≠ .delivered (pushCta r')) ∧
      (∀ r', b.counter ≠ .delivered (metaCta r')))
    (hpeReq : flags.withOpenPeBar = true → ns.mPC r = 12 → st.emit.event.bump? = some ⟨peBar, .add, 1, .shmem .release⟩)
    (hgrReq : ns.mPC r = 14 ∨ ns.mPC r = 42 → st.emit.event.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
    (hinReq : ns.mPC r = 42 → st.emit.event.bump? = some ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩) :
    NegInv flags initSig reach w
      { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1), sig := sig' }
      { mem := mem2
        history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit]
        pending := s.pending
        pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1), sig := sig' }
  have hplan := dropRelayMetaPlan_step_at flags r hlt
  have hreach := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := metaCta r)
    (pc := ns.mPC r) (st := st) (mem1 := mem1) (mem2 := mem2) (pend2 := s.pending) (ret := ret)
    inv.reachCfg (inv.pcM r) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    hownSeg (by rw [hact]; exact agent_within_self _) haccSeg hrunSeg (by rw [hact]; exact haccEmit)
    hfreeEmit hordEmit hfire
  have htr : ({ mem := mem2, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit], pending := s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
      s.trace ++ [(st.emit.actor, st.emit.event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar =
      ns.peBarCnt flags.withOpenPeBar + if flags.withOpenPeBar = true ∧ ns.mPC r = 12 then 1 else 0 := by
    unfold NegState.peBarCnt; dsimp [ns']
    cases flags.withOpenPeBar
    · simp
    · simp only [true_and, ↓reduceIte]; fin_cases r <;> (simp [Function.update_apply]; split_ifs <;> omega)
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' + if r' = r ∧ (ns.mPC r = 14 ∨ ns.mPC r = 42) then 1 else 0 := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']
    by_cases hr' : r' = r
    · subst hr'; simp [Function.update_self]; split_ifs <;> omega
    · simp [Function.update_of_ne hr', hr']
  exact
    { reachCfg := hreach
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [ns']
        · simp [ns', Function.update_of_ne (show metaCta r' ≠ metaCta r from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r')), inv.pcP r']
      memInSplits := hIn
      memInput0 := hI0
      memRecvSplits03 := hRS03
      memRelay2 := hR2
      memRecv3 := hR3
      memSig := hSig
      cntPe := by
        rw [htr, counter_val_append, inv.cntPe, hpe_upd]
        by_cases h12 : flags.withOpenPeBar = true ∧ ns.mPC r = 12
        · rw [if_pos h12, hpeReq h12.1 h12.2]; simp [SignalOp.apply]
        · rw [if_neg h12, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = peBar
            · exfalso; have := (hbmp b hb).1 hc; exact h12 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntGrid := fun r' => by
        rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']
        by_cases h14 : r' = r ∧ (ns.mPC r = 14 ∨ ns.mPC r = 42)
        · rw [if_pos h14, hgrReq h14.2]; simp [h14.1, SignalOp.apply]
        · rw [if_neg h14, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = gridBar r'
            · exfalso; have := (hbmp b hb).2.1 r' hc; exact h14 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntPushDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntPushDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.1 r')]
      cntFwdDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntFwdDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.2 r')]
      pendAll := inv.pendAll
      hasData03 := inv.hasData03
      uniqData03 := inv.uniqData03
      hasFwd03 := inv.hasFwd03
      uniqFwd03 := inv.uniqFwd03
      hasMeta := fun s0 d0 k0 hlt' hd => inv.hasMeta s0 d0 k0 (by
        dsimp [ns'] at hlt'; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self] at hlt'; have := d0.isLt; have := k0.isLt; omega
        · simpa [Function.update_of_ne hs] using hlt') hd
      uniqMeta := inv.uniqMeta
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by
        dsimp [ns'] at hle; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self] at hle; omega
        · simpa [Function.update_of_ne hs] using hle)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
        dsimp [ns']; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self]; omega
        · simpa [Function.update_of_ne hs] using this
      noMetaPendAt12 := fun r' hle => inv.noMetaPendAt12 r' (by
        dsimp [ns'] at hle; by_cases hr' : r' = r
        · subst hr'; simp only [Function.update_self] at hle; omega
        · simpa [Function.update_of_ne hr'] using hle) }

/-- Generic builder for any `pushCta r` step (`pc < 14`) that does NOT change `pending` and does NOT
change tracked memory cells (except `sig'`). -/
private theorem negInv_push_noPend {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hlt : ns.pPC r < 14)
    (st : PlanStep) (hst : pushFlagStep flags noIntraNegParams r 0 ⟨ns.pPC r, by omega⟩ = st)
    (mem2 : DistState) (ret : Option MemCell) (sig' : Fin 4 → Fin 12 → Nat)
    (hownSeg : st.seg.agent = pushCta r) (hact : st.emit.actor = pushCta r)
    (haccSeg : ∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt isSymm (pushCta r) q ∧ ¬ InFlight s.trace q)
    (hrunSeg : st.seg.run s.mem = some s.mem)
    (haccEmit : st.emit.event.AccessibleBy isSymm (pushCta r))
    (hfreeEmit : ∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q)
    (hordEmit : ¬ PendingFence { mem := s.mem, history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit)
    (hfire : Fire (fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w) { mem := s.mem, history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem2 s.pending ret)
    (hIn : ∀ r' d, mem2.cell (inSplitsCell r' d) = .of .nat (noIntraNegParams.count r' d))
    (hI0 : mem2.cell (inputCell 0 0) = noIntraBf16Cell 9)
    (hRS03 : ns.metaDeliv 0 3 0 = false → mem2.cell (recvSplitsCell 0 3 0) = .of .nat 0)
    (hR2 : ns.dataDeliv = false → mem2.cell (relayCell 2 0) = noIntraBf16Cell 7)
    (hR3 : ns.fwdDeliv = false → mem2.cell (recvCell 3 0) = noIntraBf16Cell 7)
    (hSig : ∀ r' idx', mem2.cell (sigCellOf r' idx') = .of .nat (sig' r' idx'))
    (hbmp : ∀ b, st.emit.event.bump? = some b →
      b.counter ≠ peBar ∧
      (∀ r', b.counter = gridBar r' → r' = r ∧ (ns.pPC r = 0 ∨ ns.pPC r = 12) ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ n, b.counter ≠ intraBar n) ∧
      (∀ r', b.counter ≠ .delivered (pushCta r')) ∧
      (∀ r', b.counter ≠ .delivered (metaCta r')))
    (hgrReq : ns.pPC r = 0 ∨ ns.pPC r = 12 → st.emit.event.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) :
    NegInv flags initSig reach w
      { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1), sig := sig' }
      { mem := mem2
        history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit]
        pending := s.pending
        pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  let ns' : NegState := { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1), sig := sig' }
  have hplan := dropRelayPushPlan_step_at flags r hlt
  have hreach := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := pushCta r)
    (pc := ns.pPC r) (st := st) (mem1 := s.mem) (mem2 := mem2) (pend2 := s.pending) (ret := ret)
    inv.reachCfg (inv.pcP r) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    hownSeg (by rw [hact]; exact agent_within_self _) haccSeg hrunSeg (by rw [hact]; exact haccEmit)
    hfreeEmit hordEmit hfire
  have htr : ({ mem := mem2, history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit], pending := s.pending, pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } : Config Nat).trace =
      s.trace ++ [(st.emit.actor, st.emit.event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' + if r' = r ∧ (ns.pPC r = 0 ∨ ns.pPC r = 12) then 1 else 0 := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']
    by_cases hr' : r' = r
    · subst hr'; simp [Function.update_self]; split_ifs <;> omega
    · simp [Function.update_of_ne hr', hr']
  exact
    { reachCfg := hreach
      mBnd := inv.mBnd
      pBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.pBnd r']
      pcM := fun r' => by simp [ns', Function.update_of_ne (metaCta_ne_pushCta r' r), inv.pcM r']
      pcP := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [ns']
        · simp [ns', Function.update_of_ne (show pushCta r' ≠ pushCta r from fun h => hr' (pushCta_inj h)), Function.update_of_ne hr', inv.pcP r']
      memInSplits := hIn
      memInput0 := hI0
      memRecvSplits03 := hRS03
      memRelay2 := hR2
      memRecv3 := hR3
      memSig := hSig
      cntPe := by
        rw [htr, counter_val_append, inv.cntPe]
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg (hbmp b hb).1, ns', NegState.peBarCnt]
      cntGrid := fun r' => by
        rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']
        by_cases h0 : r' = r ∧ (ns.pPC r = 0 ∨ ns.pPC r = 12)
        · rw [if_pos h0, hgrReq h0.2]; simp [h0.1, SignalOp.apply]
        · rw [if_neg h0, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = gridBar r'
            · exfalso; have := (hbmp b hb).2.1 r' hc; exact h0 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntPushDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntPushDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.1 r')]
      cntFwdDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntFwdDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.2 r')]
      pendAll := inv.pendAll
      hasData03 := inv.hasData03
      uniqData03 := inv.uniqData03
      hasFwd03 := inv.hasFwd03
      uniqFwd03 := inv.uniqFwd03
      hasMeta := inv.hasMeta
      uniqMeta := inv.uniqMeta
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := inv.noMetaPendBefore
      noMetaPendAt12 := inv.noMetaPendAt12 }

/-! ### Targeted step helpers (one concise lemma per protocol operation) -/

/-- Step `metaCta r` through C8 zeroing `0..11` (all 12 words in one lemma!). -/
private theorem stepMeta_c8Zero1 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (idx : Fin 12) (hpc : ns.mPC r = idx.val) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        sig := if flags.withC8Zero then Function.update ns.sig r (Function.update (ns.sig r) idx 0) else ns.sig } s' := by
  have hlt : ns.mPC r < 42 := by have := idx.isLt; omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .c8Zero idx := by
    unfold metaStepKind; rw [dif_pos (by dsimp only; have := idx.isLt; omega)]; congr 1; exact Fin.ext (by simp [hpc])
  by_cases hc8 : flags.withC8Zero
  · let b : Bump := ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩
    let m2 := bumpMem w s.mem b 0
    have hm2 : ∀ q, m2.cell q = if q = sigCellOf r idx then .of .nat 0 else s.mem.cell q := fun q => by
      by_cases hq : q = sigCellOf r idx
      · subst hq; dsimp only [m2, bumpMem, b]; simp [SignalOp.apply, w.read_same]
      · rw [if_neg hq]; exact w.read_other _ _ _ _ hq
    refine ⟨_, negInv_meta_noPend inv r hlt (Or.inl (by omega)) (mkStep (metaCta r) (.bump b))
      (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_pos hc8]) s.mem m2 none _ rfl rfl
      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
      (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [AccessibleAt, sigCellOf_space]; exact ⟨trivial, Or.inr (sigCellOf_symm r idx)⟩)
      (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact negInv_not_inFlight_sig inv r idx)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
      (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) b 0 (fun h => by simp [b] at h)))
      (fun r' d => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])))]; exact inv.memInSplits r' d)
      (by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [inputCell]) (by simp [inputCell]) (by simp [inputCell])))]; exact inv.memInput0)
      (fun h => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [recvSplitsCell]) (by simp [recvSplitsCell]) (by simp [recvSplitsCell])))]; exact inv.memRecvSplits03 h)
      (fun h => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [relayCell]) (by simp [relayCell]) (by simp [relayCell])))]; exact inv.memRelay2 h)
      (fun h => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [recvCell]) (by simp [recvCell]) (by simp [recvCell])))]; exact inv.memRecv3 h)
      (fun r' idx' => by
        rw [hm2, if_pos hc8]
        by_cases hEq : sigCellOf r' idx' = sigCellOf r idx
        · obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; simp
        · rw [if_neg hEq]; by_cases hr' : r' = r
          · subst hr'; simp [Function.update_self, Function.update_of_ne (show idx' ≠ idx from fun h => hEq (by rw [h])), inv.memSig r' idx']
          · simp [Function.update_of_ne hr', inv.memSig r' idx'])
      (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by simp [peBar], fun _ h => by simp [gridBar] at h, fun _ h => by simp [intraBar] at h, fun _ => by simp, fun _ => by simp⟩)
      (fun _ h12 => by omega) (fun h14 => by omega) (fun h42 => by omega)⟩
  · refine ⟨_, negInv_meta_noPend inv r hlt (Or.inl (by omega)) (mkStep (metaCta r) (.fence .plain))
      (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg hc8]) s.mem s.mem none _ rfl rfl
      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3
      (fun r' idx' => by rw [if_neg hc8]; exact inv.memSig r' idx')
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun _ h12 => by omega) (fun h14 => by omega) (fun h42 => by omega)⟩

/-- Step `metaCta r` through all 12 C8 zeroing steps `0 → 12`. -/
private theorem stepMeta_c8ZeroAll {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 0) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r 12
        sig := if flags.withC8Zero then Function.update ns.sig r (fun _ => 0) else ns.sig } s' := by
  have go : ∀ (k : Nat) (hk : k ≤ 12),
      ∃ s', NegInv flags initSig reach w
        { ns with
          mPC := Function.update ns.mPC r k
          sig := if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig } s' := by
    intro k
    induction k with
    | zero =>
      intro _; refine ⟨s, ?_⟩
      have h1 : Function.update ns.mPC r 0 = ns.mPC := by ext r'; by_cases h : r' = r <;> simp [Function.update_apply, h, hpc]
      have h2 : (if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < 0 then 0 else ns.sig r i) else ns.sig) = ns.sig := by
        split_ifs
        · ext r' i; by_cases h : r' = r <;> simp [Function.update_apply, h]
        · rfl
      rw [h1, h2]; exact inv
    | succ k ih =>
      intro hk
      obtain ⟨sk, invk⟩ := ih (by omega)
      obtain ⟨sk', invk'⟩ := stepMeta_c8Zero1 invk r ⟨k, by omega⟩ (by simp)
      refine ⟨sk', ?_⟩
      have hm : Function.update (Function.update ns.mPC r k) r (Function.update ns.mPC r k r + 1) = Function.update ns.mPC r (k + 1) := by
        ext r'; by_cases h : r' = r <;> simp [Function.update_apply, h]
      have hsig : (if flags.withC8Zero then
          Function.update (if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig) r
            (Function.update ((if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig) r) ⟨k, by omega⟩ 0)
        else if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig) =
        if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k + 1 then 0 else ns.sig r i) else ns.sig := by
        cases flags.withC8Zero
        · rfl
        · simp only [↓reduceIte]; ext r' i; by_cases hr' : r' = r
          · subst hr'; simp only [Function.update_self]; by_cases hi : i = ⟨k, by omega⟩
            · subst hi; simp
            · have hne : i.val ≠ k := fun h => hi (Fin.ext h)
              simp only [Function.update_of_ne hi]
              by_cases hlt : i.val < k
              · simp [hlt, show i.val < k + 1 by omega]
              · simp [hlt, show ¬ (i.val < k + 1) by omega]
          · simp [Function.update_of_ne hr']
      simpa [hm, hsig] using invk'
  obtain ⟨s', inv'⟩ := go 12 (le_refl 12)
  have hsig : (if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < 12 then 0 else ns.sig r i) else ns.sig) =
      if flags.withC8Zero then Function.update ns.sig r (fun _ => 0) else ns.sig := by
    cases flags.withC8Zero
    · rfl
    · simp only [↓reduceIte]; ext r' i; by_cases h : r' = r <;> simp [Function.update_apply, h, i.isLt]
  exact ⟨s', hsig ▸ inv'⟩

/-- Step `metaCta r` at `pc = 12` (`peOpenBump`) or `13` (`peOpenWait`). -/
private theorem stepMeta_peOpenBump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 12) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 13 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .peOpenBump := by simp [metaStepKind, hpc]
  by_cases ho : flags.withOpenPeBar
  · let b : Bump := ⟨peBar, .add, 1, .shmem .release⟩
    refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.bump b)) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_pos ho]) s.mem s.mem none ns.sig rfl rfl
                      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, b, peBar, Event.accesses, Bump.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, b, peBar, Event.accesses, Bump.accesses] at hacc)
                      (negInv_no_pending_fence_pe inv (by omega) rfl)
                      (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                      (metaCta r) b (ns.peBarCnt flags.withOpenPeBar)
                      (fun _ => count?_after_seg_eq (fun _ h => by simp [b, peBar] at h) inv.cntPe)))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; exact ⟨fun _ => ⟨ho, hpc, rfl, rfl⟩, fun _ h => by simp [peBar, gridBar] at h; omega, fun _ h => by simp [peBar, intraBar] at h; omega, fun _ => by simp [peBar], fun _ => by simp [peBar]⟩)
                      (fun _ _ => by simp [mkStep, Event.bump?, b]) (fun h => by omega) (fun h => by omega)⟩
  · refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.fence .plain)) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg ho]) s.mem s.mem none ns.sig rfl rfl
                      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                      (fun h _ => absurd h ho) (fun h => by omega) (fun h => by omega)⟩

private theorem stepMeta_peOpenWait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 13) (hcnt : flags.withOpenPeBar = true → 4 ≤ ns.peBarCnt true) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 14 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .peOpenWait := by simp [metaStepKind, hpc]
  by_cases ho : flags.withOpenPeBar
  · refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.wait peBar .ge 4 (.shmem .acquire))) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_pos ho])
                      s.mem s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, peBar, Event.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, peBar, Event.accesses] at hacc)
                      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                      (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                      (metaCta r) peBar .ge 4 (.shmem .acquire) (ns.peBarCnt flags.withOpenPeBar)
                      (count?_after_seg_eq (fun _ h => by simp [peBar] at h) inv.cntPe) (by simp [Cmp.holds, ho, hcnt ho])))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                      (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩
  · refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.fence .plain)) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg ho])
                      s.mem s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                      (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

/-- Step `metaCta r` at `pc = 14` (`buildMetaGr1Bump`). -/
private theorem stepMeta_buildGr1Bump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 14) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 15 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .buildMetaGr1Bump := by simp [metaStepKind, hpc]
  let m1 := buildMetaState r s.mem
  have hm1_frame : ∀ q : Addr, q.region ≠ ("per_node_offsets" : RegionName) → q.region ≠ ("in_offsets" : RegionName) → m1.cell q = s.mem.cell q := fun q h1 h2 =>
    buildMetaState_frame r s.mem (by
      rintro ⟨d, rfl | rfl⟩
      · exact h1 rfl
      · exact h2 rfl)
  let b : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  refine ⟨_, by
    simpa [hpc] using (negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
      ⟨buildMetaSeg r, ⟨metaCta r, .bump b, .noValue⟩⟩ (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]) m1 m1 none ns.sig rfl rfl
      (fun q hq => by
        simp only [buildMetaSeg, Set.mem_union, buildMetaReads, buildMetaWrites] at hq
        rcases hq with ⟨d, rfl⟩ | ⟨d, rfl | rfl⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell])⟩)
      rfl
      (by intro _ _ _ hacc; simp [b, gridBar, Event.accesses, Bump.accesses] at hacc)
      (by intro _ _ _ hacc; simp [b, gridBar, Event.accesses, Bump.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [b] at h))
      (Fire.bump (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
        (s := { mem := m1, history := s.history ++ [.segment (metaCta r) (buildMetaReads r) (buildMetaWrites r)], pending := s.pending })
        (metaCta r) b (ns.gridBarCnt r)
        (fun _ => count?_after_seg_eq (fun _ h => by simp [b, gridBar] at h) (inv.cntGrid r)))
      (fun r' d => by rw [hm1_frame _ (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits r' d)
      (by rw [hm1_frame _ (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput0)
      (fun h => by rw [hm1_frame _ (by simp [recvSplitsCell]) (by simp [recvSplitsCell])]; exact inv.memRecvSplits03 h)
      (fun h => by rw [hm1_frame _ (by simp [relayCell]) (by simp [relayCell])]; exact inv.memRelay2 h)
      (fun h => by rw [hm1_frame _ (by simp [recvCell]) (by simp [recvCell])]; exact inv.memRecv3 h)
      (fun r' idx' => by rw [hm1_frame _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]) (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]; exact inv.memSig r' idx')
      (fun b' hb => by simp [Event.bump?, b] at hb; subst hb; refine ⟨by simp [gridBar, peBar], fun r' h => by simp [gridBar] at h; exact ⟨Fin.ext (by omega), Or.inl hpc, rfl, rfl⟩, fun n h => by simp [gridBar, intraBar] at h; omega, fun _ => by simp [gridBar], fun _ => by simp [gridBar]⟩)
      (fun _ h => by omega) (fun _ => by simp [Event.bump?, b]) (fun h => by omega))⟩

/-- Step `metaCta r` at `pc = 15` (`gr1Wait`), `44` (`gr2Bump`), `45` (`gr2Wait`), `42` (`intraBarBump`), `43` (`intraBarWait`). -/
private theorem stepMeta_gr1Wait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 15) (hcnt : 2 ≤ ns.gridBarCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 16 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .gr1Wait := by simp [metaStepKind, hpc]
  refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                    (mkStep (metaCta r) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire))) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk])
                    s.mem s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) (gridBar r) .ge 2 (.atomic .gpu .acquire) (ns.gridBarCnt r)
                    (count?_after_seg_eq (fun _ h => by simp [gridBar] at h) (inv.cntGrid r)) hcnt))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

/-- Step `pushCta r` at `pc = 0` (`gr1Bump`) or `1` (`gr1Wait`) or `12` (`gr2Bump`) or `13` (`gr2Wait`). -/
private theorem stepPush_gr1Bump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.pPC r = 0) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r 1 } s' := by
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .gr1Bump := by simp [pushStepKind, hpc]
  let b : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  refine ⟨_, by simpa [hpc] using negInv_push_noPend inv r (by omega)
                    (mkStep (pushCta r) (.bump b)) (by unfold pushFlagStep; rw [hmk]) s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
                    (pushCta r) b (ns.gridBarCnt r)
                    (fun _ => count?_after_seg_eq (fun _ h => by simp [b, gridBar] at h) (inv.cntGrid r))))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by simp [gridBar, peBar], fun r' h => by simp [gridBar] at h; exact ⟨Fin.ext (by omega), Or.inl hpc, rfl, rfl⟩, fun n h => by simp [gridBar, intraBar] at h; omega, fun _ => by simp [gridBar], fun _ => by simp [gridBar]⟩)
                    (fun _ => by simp [mkStep, Event.bump?, b])⟩

private theorem stepPush_gr1Wait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.pPC r = 1) (hcnt : 2 ≤ ns.gridBarCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r 2 } s' := by
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .gr1Wait := by simp [pushStepKind, hpc]
  refine ⟨_, by simpa [hpc] using negInv_push_noPend inv r (by omega)
                    (mkStep (pushCta r) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire))) (by unfold pushFlagStep; rw [hmk])
                    s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
                    (pushCta r) (gridBar r) .ge 2 (.atomic .gpu .acquire) (ns.gridBarCnt r)
                    (count?_after_seg_eq (fun _ h => by simp [gridBar] at h) (inv.cntGrid r)) hcnt))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun h => by omega)⟩

/-- Initiate `metaPut d kk` at `pc = 16 + 2*d + kk` (keeping it pending). -/
private theorem stepMeta_metaPut {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r d : Fin 4) (kk : Fin 2) (hpc : ns.mPC r = 16 + 2 * d.val + kk.val) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  have hlt : ns.mPC r < 42 := by have := d.isLt; have := kk.isLt; omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .metaPut d kk := by
    unfold metaStepKind
    rw [dif_neg (by dsimp only; omega), dif_pos (by dsimp only; have := d.isLt; have := kk.isLt; omega)]
    congr 1 <;> exact Fin.ext (by dsimp; have := kk.isLt; omega)
  let tr := if kk = 0 then splitPut 0 r d else offsetPut 0 r d
  have hst : metaNoIntraDropRelayStep flags noIntraNegParams r 0 ⟨ns.mPC r, by omega⟩ = mkStep (metaCta r) (.initiate tr) := by
    have hne32 : ns.mPC r ≠ 32 := by have := d.isLt; have := kk.isLt; omega
    have hne33 : ns.mPC r ≠ 33 := by have := d.isLt; have := kk.isLt; omega
    rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) hne32 hne33]; unfold metaFlagStep; rw [hmk]; dsimp [tr]; split_ifs <;> rfl
  have hplan := dropRelayMetaPlan_step_at flags r hlt
  let oNew : Outstanding := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩
  have hnbi : tr.nbi = true := by dsimp [tr]; split_ifs <;> rfl
  have hlen : tr.src.length = tr.dst.length := by dsimp [tr]; split_ifs <;> rfl
  have hreach := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := metaCta r)
    (pc := ns.mPC r) (st := mkStep (metaCta r) (.initiate tr)) (mem1 := s.mem) (mem2 := s.mem)
    (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcM r) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    rfl (agent_within_self _) (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, hnbi] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, hnbi] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg, oNew, hnbi] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) tr hlen))
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (metaCta r) ((mkStep (metaCta r) (.initiate tr)).seg.reads s.mem) ((mkStep (metaCta r) (.initiate tr)).seg.writes s.mem)] ++ [.issued (metaCta r) (mkStep (metaCta r) (.initiate tr)).emit], pending := oNew :: s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
      s.trace ++ [(metaCta r, .initiate tr)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?, mkStep]
  have hnotIn : ∀ o' ∈ s.pending, o'.transfer ≠ tr := fun o' ho' heq => by
    have := inv.noMetaPendBefore o' ho' r d kk heq; omega
  have hmdF : ns.metaDeliv r d kk = false := inv.noMetaDelivBefore r d kk (by omega)
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) }
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar = ns.peBarCnt flags.withOpenPeBar := by
    have hd := d.isLt; have hk := kk.isLt
    unfold NegState.peBarCnt; dsimp [ns']; cases flags.withOpenPeBar
    · rfl
    · have hEq : ∀ r' : Fin 4, (12 < Function.update ns.mPC r (ns.mPC r + 1) r') ↔ 12 < ns.mPC r' := fun r' => by
        by_cases hr : r' = r <;> [subst hr; skip] <;> simp [Function.update_apply, *] <;> omega
      simp only [hEq]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    have hd := d.isLt; have hk := kk.isLt
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *] <;> split_ifs <;> omega
  refine ⟨_,
    { reachCfg := hreach
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [ns']
        · simp [ns', Function.update_of_ne (show metaCta r' ≠ metaCta r from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r')), inv.pcP r']
      memInSplits := inv.memInSplits
      memInput0 := inv.memInput0
      memRecvSplits03 := inv.memRecvSplits03
      memRelay2 := inv.memRelay2
      memRecv3 := inv.memRecv3
      memSig := inv.memSig
      cntPe := by rw [htr, counter_val_append, inv.cntPe, hpe_upd]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; rfl
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; rfl
      pendAll := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · fin_cases kk
          · right; right; left; exact ⟨r, d, rfl, by simp [oNew, tr], rfl, hmdF⟩
          · right; right; right; exact ⟨r, d, rfl, by simp [oNew, tr], rfl, hmdF⟩
        · exact inv.pendAll o ho
      hasData03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasData03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqData03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; dsimp [oNew, tr] at htr'; split_ifs at htr'
          · exact splitPut_ne_data03 r d htr'
          · exact offsetPut_ne_data03 r d htr'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · dsimp [oNew, tr]; split_ifs
            · exact splitPut_ne_data03 r d
            · exact offsetPut_ne_data03 r d
          · exact inv.uniqData03 xs o post htail htr' o' ho'
      hasFwd03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasFwd03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqFwd03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; dsimp [oNew, tr] at htr'; split_ifs at htr'
          · exact splitPut_ne_fwd03 r d htr'
          · exact offsetPut_ne_fwd03 r d htr'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · dsimp [oNew, tr]; split_ifs
            · exact splitPut_ne_fwd03 r d
            · exact offsetPut_ne_fwd03 r d
          · exact inv.uniqFwd03 xs o post htail htr' o' ho'
      hasMeta := fun s0 d0 k0 hlt' hd => by
        dsimp [ns'] at hlt'; by_cases hEq : s0 = r ∧ d0 = d ∧ k0 = kk
        · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨oNew, List.mem_cons_self, rfl, rfl, rfl⟩
        · have hlt0 : 16 + 2 * d0.val + k0.val < ns.mPC s0 := by
            by_cases hs : s0 = r
            · subst hs; simp only [Function.update_self] at hlt'
              by_contra hge; have heqN : 16 + 2 * d0.val + k0.val = 16 + 2 * d.val + kk.val := by omega
              have hdEq : d0 = d := Fin.ext (by have := k0.isLt; have := kk.isLt; omega)
              have hkEq : k0 = kk := Fin.ext (by omega)
              exact hEq ⟨rfl, hdEq, hkEq⟩
            · simpa [Function.update_of_ne hs] using hlt'
          obtain ⟨o, ho, rest⟩ := inv.hasMeta s0 d0 k0 hlt0 hd
          exact ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqMeta := fun pre o post s0 d0 k0 hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, rfl⟩ := hp
          rw [← htr']; exact hnotIn o' ho'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · intro hEq; exact hnotIn o (by rw [htail]; simp) (htr'.trans hEq.symm)
          · exact inv.uniqMeta xs o post s0 d0 k0 htail htr' o' ho'
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by
        dsimp [ns'] at hle; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] at hle <;> omega)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · dsimp [oNew, tr] at htr'; dsimp [ns']
          fin_cases kk <;> fin_cases k0
          · obtain ⟨rfl, rfl⟩ := splitPut_inj htr'; simp [hpc]
          · exact absurd htr' (splitPut_ne_offsetPut r d s0 d0)
          · exact absurd htr'.symm (splitPut_ne_offsetPut s0 d0 r d)
          · obtain ⟨rfl, rfl⟩ := offsetPut_inj htr'; simp [hpc]
        · have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
          dsimp [ns']; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] <;> omega
      noMetaPendAt12 := fun r' hle o ho => by
        have hle0 : ns.mPC r' ≤ 12 := by
          dsimp [ns'] at hle; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] at hle <;> omega
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · intro heq; have := metaCta_inj heq; subst this; omega
        · exact inv.noMetaPendAt12 r' hle0 o ho }⟩

/-- Deliver a pending `metaPut` (`splitPut 0 s0 d0` or `offsetPut 0 s0 d0`), setting `metaDeliv s0 d0 kk := true`
and incrementing `sig d0 ⟨2*s0 + kk⟩`. -/
private theorem deliverMeta {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (s0 d0 : Fin 4) (kk : Fin 2)
    (hinit : 16 + 2 * d0.val + kk.val < ns.mPC s0) (hnot : ns.metaDeliv s0 d0 kk = false) :
    let idx12 : Fin 12 := ⟨s0.val * 2 + kk.val, by have := s0.isLt; have := kk.isLt; omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = kk then true else ns.metaDeliv s' d' k'
        sig := Function.update ns.sig d0 (Function.update (ns.sig d0) idx12 (ns.sig d0 idx12 + 1)) } s' ∧
      s'.history = s.history ++ [.delivered (metaCta s0) (if kk = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) s'.history.length] ∨
      ∃ st0, NegInv flags initSig reach w
        { ns with
          metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = kk then true else ns.metaDeliv s' d' k'
          sig := Function.update ns.sig d0 (Function.update (ns.sig d0) idx12 (ns.sig d0 idx12 + 1)) } s' ∧
        s'.history = s.history ++ [.delivered (metaCta s0) (if kk = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) st0] := by
  intro idx12
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  obtain ⟨o, ho, hown, htrO, hvals⟩ := inv.hasMeta s0 d0 kk hinit hnot
  obtain ⟨pre, post, hpend⟩ := List.append_of_mem ho
  let b : Bump := ⟨.word (metaSigCell d0 s0 kk), .add, 1, .shmem .release⟩
  have hcomp : o.transfer.completion = some b := by rw [htrO]; fin_cases kk <;> rfl
  have hsc : sigCellOf d0 idx12 = metaSigCell d0 s0 kk := sigCellOf_meta d0 s0 kk
  have hcnt : s.count? l.initialCount b.counter = some (ns.sig d0 idx12) := by
    simp only [Machine.count?, b, ← hsc, inv.memSig d0 idx12]; rfl
  have hord : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o := fun prior hpr hfb => by
    have hnbi := negInv_no_blocking inv prior (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
    exact Bool.noConfusion (hnbi.symm.trans hfb.1)
  have hdisj : ∀ q, b.counter = .word q → q ∉ o.transfer.dst := fun q hq hmem => by
    simp only [b, Counter.word.injEq] at hq; subst hq; rw [htrO] at hmem
    fin_cases kk <;> simp [splitPut, offsetPut, metaSigCell, recvSplitsCell, recvOffsetsCell] at hmem
  have hacc : (Event.complete o.transfer).AccessibleBy isSymm o.owner := by
    intro _ q _ hacc; rw [hown]; rw [htrO] at hacc
    fin_cases kk <;> simp [Event.accesses, Bump.accesses, splitPut, offsetPut] at hacc <;>
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      first | exact ⟨trivial, Or.inl rfl⟩ | exact ⟨trivial, Or.inr (by simp [recvSplitsCell, recvOffsetsCell, metaSigCell, isSymm])⟩
  have hfree : ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → ∀ other ∈ pre ++ post, q ∉ other.transfer.dst := by
    intro _ q _ hacc other hoth hmem
    have hothIn : other ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
    have huniq := inv.uniqMeta pre o post s0 d0 kk hpend htrO other hoth
    rw [htrO] at hacc
    rcases inv.pendAll other hothIn with ⟨_, htr', _⟩ | ⟨_, htr', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · rw [htr', noIntraNegParams_dataPut_0_3] at hmem; simp at hmem; subst hmem
      fin_cases kk <;> simp [Event.accesses, Bump.accesses, splitPut, offsetPut, relayCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell] at hacc
    · rw [htr', noIntraNegParams_fwdPut_0_3] at hmem; simp at hmem; subst hmem
      fin_cases kk <;> simp [Event.accesses, Bump.accesses, splitPut, offsetPut, recvCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell] at hacc
    · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
      fin_cases kk
      · simp [Event.accesses, Bump.accesses, splitPut, recvSplitsCell, inSplitsCell, metaSigCell] at hacc
        obtain ⟨rfl, rfl⟩ : d1 = d0 ∧ s1 = s0 := ⟨Fin.ext hacc.2.1.1, Fin.ext hacc.2.1.2⟩
        exact huniq (by simpa using htr')
      · simp [Event.accesses, Bump.accesses, offsetPut, recvSplitsCell, recvOffsetsCell, perNodeOffCell, metaSigCell] at hacc
    · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
      fin_cases kk
      · simp [Event.accesses, Bump.accesses, splitPut, recvOffsetsCell, recvSplitsCell, inSplitsCell, metaSigCell] at hacc
      · simp [Event.accesses, Bump.accesses, offsetPut, recvOffsetsCell, perNodeOffCell, metaSigCell] at hacc
        obtain ⟨rfl, rfl⟩ : d1 = d0 ∧ s1 = s0 := ⟨Fin.ext hacc.2.1.1, Fin.ext hacc.2.1.2⟩
        exact huniq (by simpa using htr')
  have hstep := step.deliver (l := l) (s := s) hpend hcomp (fun _ => hcnt) hord hdisj hacc hfree
  let m2 := deliverMemory w s.toMachine o b (ns.sig d0 idx12)
  let dstQ := if kk = 0 then recvSplitsCell 0 d0 s0 else recvOffsetsCell 0 d0 s0
  have hm2_other : ∀ q, q ≠ dstQ → q ≠ metaSigCell d0 s0 kk → m2.cell q = s.mem.cell q := fun q h1 h2 => by
    unfold m2 deliverMemory bumpMem
    have hdst : o.transfer.dst = [dstQ] := by rw [htrO]; fin_cases kk <;> rfl
    have hsrc : o.transfer.src.length = 1 := by rw [htrO]; fin_cases kk <;> rfl
    rw [hvals, hdst]
    cases hmap : o.transfer.src.map s.mem.cell with
    | nil => have := congrArg List.length hmap; simp [hsrc] at this
    | cons v vs =>
      simp only [Option.getD_none, List.zip_cons_cons, List.zip_nil_left, List.foldl_cons, List.foldl_nil, b]
      rw [w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h1]
  have hm2_sig : m2.cell (metaSigCell d0 s0 kk) = .of .nat (ns.sig d0 idx12 + 1) := by
    unfold m2 deliverMemory bumpMem; simp [b, SignalOp.apply, w.read_same]
  let ns' : NegState :=
    { ns with
      metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = kk then true else ns.metaDeliv s' d' k'
      sig := Function.update ns.sig d0 (Function.update (ns.sig d0) idx12 (ns.sig d0 idx12 + 1)) }
  have htr : ({ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hneDst : ∀ q : Addr, q.region ≠ ("recv_splits" : RegionName) → q.region ≠ ("recv_offsets" : RegionName) → q ≠ dstQ := fun q h1 h2 heq => by
    subst heq; dsimp [dstQ] at h1 h2; split_ifs at h1 h2 <;> [exact h1 rfl; exact h2 rfl]
  refine ⟨{ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] },
    Or.inr ⟨o.start, ?_, by dsimp only; rw [hown, htrO]⟩⟩
  exact
    { reachCfg := reachable_step inv.reachCfg hstep
      mBnd := inv.mBnd
      pBnd := inv.pBnd
      pcM := inv.pcM
      pcP := inv.pcP
      memInSplits := fun r' d => by rw [hm2_other _ (hneDst _ (by simp [inSplitsCell]) (by simp [inSplitsCell])) (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, metaSigCell] at this)]; exact inv.memInSplits r' d
      memInput0 := by rw [hm2_other _ (hneDst _ (by simp [inputCell]) (by simp [inputCell])) (by intro h; have := congrArg Addr.region h; simp [inputCell, metaSigCell] at this)]; exact inv.memInput0
      memRecvSplits03 := fun h => by
        dsimp [ns'] at h
        have hne : ¬ (0 = s0 ∧ 3 = d0 ∧ 0 = kk) := fun heq => by simp [heq] at h
        rw [if_neg hne] at h
        rw [hm2_other _ (by
          intro heq; dsimp [dstQ] at heq
          fin_cases kk
          · simp [recvSplitsCell] at heq; exact hne ⟨Fin.ext heq.2, Fin.ext heq.1, rfl⟩
          · simp [recvSplitsCell, recvOffsetsCell] at heq)
          (by intro heq; have := congrArg Addr.region heq; simp [recvSplitsCell, metaSigCell] at this)]
        exact inv.memRecvSplits03 h
      memRelay2 := fun h => by rw [hm2_other _ (hneDst _ (by simp [relayCell]) (by simp [relayCell])) (by intro heq; have := congrArg Addr.region heq; simp [relayCell, metaSigCell] at this)]; exact inv.memRelay2 h
      memRecv3 := fun h => by rw [hm2_other _ (hneDst _ (by simp [recvCell]) (by simp [recvCell])) (by intro heq; have := congrArg Addr.region heq; simp [recvCell, metaSigCell] at this)]; exact inv.memRecv3 h
      memSig := fun r' idx' => by
        dsimp [ns']
        by_cases hEq : sigCellOf r' idx' = metaSigCell d0 s0 kk
        · rw [← hsc] at hEq; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; rw [hsc, hm2_sig]; simp
        · rw [hm2_other _ (hneDst _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]) (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])) hEq]
          by_cases hr' : r' = d0
          · subst hr'; simp only [Function.update_self]
            have hi : idx' ≠ idx12 := fun h => hEq (by rw [h, hsc])
            simp [Function.update_of_ne hi, inv.memSig r' idx']
          · simp [Function.update_of_ne hr', inv.memSig r' idx']
      cntPe := by rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?, hcomp, b, peBar]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r']; simp [Event.bump?, hcomp, b, gridBar]; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; simp [Event.bump?, hcomp, b]
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; simp [Event.bump?, hcomp, b]
      pendAll := fun o' ho' => by
        have hoIn : o' ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
        have hne := inv.uniqMeta pre o post s0 d0 kk hpend htrO o' ho'
        rcases inv.pendAll o' hoIn with h1 | h2 | ⟨s1, d1, hown1, htr1, hval1, hmd1⟩ | ⟨s1, d1, hown1, htr1, hval1, hmd1⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · right; right; left; refine ⟨s1, d1, hown1, htr1, hval1, ?_⟩
          dsimp [ns']; rw [if_neg (fun ⟨hs, hd, hk⟩ => by subst hs; subst hd; subst hk; exact hne (by simpa using htr1))]; exact hmd1
        · right; right; right; refine ⟨s1, d1, hown1, htr1, hval1, ?_⟩
          dsimp [ns']; rw [if_neg (fun ⟨hs, hd, hk⟩ => by subst hs; subst hd; subst hk; exact hne (by simpa using htr1))]; exact hmd1
      hasData03 := fun h1 h2 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasData03 h1 h2
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'; fin_cases kk
          · exact splitPut_ne_data03 s0 d0 htr'
          · exact offsetPut_ne_data03 s0 d0 htr'
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqData03 := fun pre' o' post' hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = dataPut 0 noIntraNegParams 0 3)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = dataPut 0 noIntraNegParams 0 3)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = dataPut 0 noIntraNegParams 0 3
            · obtain ⟨x, hx, hxt⟩ := hex
              obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = dataPut 0 noIntraNegParams 0 3)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqData03 p1 x p2 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1
          rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = dataPut 0 noIntraNegParams 0 3)) = 0 := by
          rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      hasFwd03 := fun h1 h2 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasFwd03 h1 h2
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'; fin_cases kk
          · exact splitPut_ne_fwd03 s0 d0 htr'
          · exact offsetPut_ne_fwd03 s0 d0 htr'
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqFwd03 := fun pre' o' post' hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = fwdPut 0 noIntraNegParams 0 3)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = fwdPut 0 noIntraNegParams 0 3)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = fwdPut 0 noIntraNegParams 0 3
            · obtain ⟨x, hx, hxt⟩ := hex
              obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = fwdPut 0 noIntraNegParams 0 3)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqFwd03 p1 x p2 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1
          rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = fwdPut 0 noIntraNegParams 0 3)) = 0 := by
          rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      hasMeta := fun s1 d1 k1 hlt1 hd1 => by
        dsimp [ns'] at hd1
        have hne : ¬ (s1 = s0 ∧ d1 = d0 ∧ k1 = kk) := fun h => by simp [h] at hd1
        rw [if_neg hne] at hd1
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasMeta s1 d1 k1 hlt1 hd1
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'
          fin_cases kk <;> fin_cases k1
          · obtain ⟨rfl, rfl⟩ := splitPut_inj htr'; exact hne ⟨rfl, rfl, rfl⟩
          · exact splitPut_ne_offsetPut s0 d0 s1 d1 htr'
          · exact splitPut_ne_offsetPut s1 d1 s0 d0 htr'.symm
          · obtain ⟨rfl, rfl⟩ := offsetPut_inj htr'; exact hne ⟨rfl, rfl, rfl⟩
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqMeta := fun pre' o' post' s1 d1 k1 hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1
            · obtain ⟨x, hx, hxt⟩ := hex
              obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqMeta p1 x p2 s1 d1 k1 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1
          rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 := by
          rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      noMetaDelivBefore := fun s1 d1 k1 hle => by
        dsimp [ns'] at hle ⊢
        rw [if_neg (fun ⟨hs, hd, hk⟩ => by subst hs; subst hd; subst hk; omega)]
        exact inv.noMetaDelivBefore s1 d1 k1 hle
      noMetaPendBefore := fun o' ho' => inv.noMetaPendBefore o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto)
      noMetaPendAt12 := fun r' hle o' ho' => inv.noMetaPendAt12 r' hle o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto) }

/-- Step `metaCta r` through `metaPut` `16..23`, immediately delivering every transfer (so `s.pending` stays unchanged
and `metaDeliv r d k = true` for all `d, k`). -/
private theorem stepMeta_allMetaPutsDeliver {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 16) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r 24
        metaDeliv := fun s' d' k' => if s' = r then true else ns.metaDeliv s' d' k'
        sig := fun d' idx' =>
          if idx'.val < 8 ∧ idx'.val / 2 = r.val then ns.sig d' idx' + 1 else ns.sig d' idx' } s' := by
  have go1 : ∀ {ns0 s0} (inv0 : NegInv flags initSig reach w ns0 s0) (d : Fin 4) (kk : Fin 2),
      ns0.mPC r = 16 + 2 * d.val + kk.val →
      let idx12 : Fin 12 := ⟨r.val * 2 + kk.val, by have := r.isLt; have := kk.isLt; omega⟩
      ∃ s1, NegInv flags initSig reach w
        { ns0 with
          mPC := Function.update ns0.mPC r (ns0.mPC r + 1)
          metaDeliv := fun s' d' k' => if s' = r ∧ d' = d ∧ k' = kk then true else ns0.metaDeliv s' d' k'
          sig := Function.update ns0.sig d (Function.update (ns0.sig d) idx12 (ns0.sig d idx12 + 1)) } s1 := by
    intro ns0 s0 inv0 d kk h0 idx12
    obtain ⟨sm, invm⟩ := stepMeta_metaPut inv0 r d kk h0
    obtain ⟨s1, ⟨invs, _⟩ | ⟨_, invs, _⟩⟩ := deliverMeta invm r d kk (by simp [h0]) (inv0.noMetaDelivBefore r d kk (by omega))
    · exact ⟨s1, invs⟩
    · exact ⟨s1, invs⟩
  obtain ⟨s1, inv1⟩ := go1 inv 0 0 (by simpa using hpc)
  obtain ⟨s2, inv2⟩ := go1 inv1 0 1 (by simp [hpc])
  obtain ⟨s3, inv3⟩ := go1 inv2 1 0 (by simp [hpc])
  obtain ⟨s4, inv4⟩ := go1 inv3 1 1 (by simp [hpc])
  obtain ⟨s5, inv5⟩ := go1 inv4 2 0 (by simp [hpc])
  obtain ⟨s6, inv6⟩ := go1 inv5 2 1 (by simp [hpc])
  obtain ⟨s7, inv7⟩ := go1 inv6 3 0 (by simp [hpc])
  obtain ⟨s8, inv8⟩ := go1 inv7 3 1 (by simp [hpc])
  refine ⟨s8, ?_⟩
  convert inv8 using 1
  congr 1
  · ext r'; by_cases hr : r' = r <;> simp [Function.update_apply, hr, hpc]
  · ext d' idx'
    have hne : ∀ (a b : Fin 2), a ≠ b → (⟨r.val * 2 + a.val, by have := r.isLt; have := a.isLt; omega⟩ : Fin 12) ≠
        ⟨r.val * 2 + b.val, by have := r.isLt; have := b.isLt; omega⟩ := fun a b hab h =>
      hab (Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega))
    fin_cases d' <;> (
      by_cases h1 : idx'.val = r.val * 2 + 1
      · have hidx : idx' = ⟨r.val * 2 + 1, by have := r.isLt; omega⟩ := Fin.ext h1
        have hlt8 : r.val * 2 + 1 < 8 := by have := r.isLt; omega
        have hdiv : (r.val * 2 + 1) / 2 = r.val := by omega
        rw [hidx]
        simp [Function.update_apply, hlt8, hdiv, Fin.ext_iff]
      · by_cases h0 : idx'.val = r.val * 2
        · have hidx : idx' = ⟨r.val * 2, by have := r.isLt; omega⟩ := Fin.ext h0
          have hlt8 : r.val * 2 < 8 := by have := r.isLt; omega
          have hdiv : (r.val * 2) / 2 = r.val := by omega
          rw [hidx]
          simp [Function.update_apply, hlt8, hdiv, Fin.ext_iff]
        · have hne0 : idx' ≠ ⟨r.val * 2, by have := r.isLt; omega⟩ := fun h => h0 (congrArg Fin.val h)
          have hne1 : idx' ≠ ⟨r.val * 2 + 1, by have := r.isLt; omega⟩ := fun h => h1 (congrArg Fin.val h)
          have hnot : ¬ (idx'.val < 8 ∧ idx'.val / 2 = r.val) := fun ⟨_, hd⟩ => by omega
          simp [Function.update_apply, hne0, hne1, hnot])
  · ext s' d' k'
    by_cases hs : s' = r
    · subst hs; fin_cases d' <;> fin_cases k' <;> simp
    · simp [hs]

/-- Step `metaCta r` through `metaWait` `24..31` (or `c14MetaWait` `48..55`) when all 8 `metaSigCell` ≥ 1. -/
private theorem stepMeta_metaWait1 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r src : Fin 4) (kk : Fin 2) (base : Nat) (hbase : base = 24)
    (hpc : ns.mPC r = base + 2 * src.val + kk.val)
    (hsig : 1 ≤ ns.sig r ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  have hlt : ns.mPC r < 42 := by have := src.isLt; have := kk.isLt; omega
  let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
  have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
  have hst : metaNoIntraDropRelayStep flags noIntraNegParams r 0 ⟨ns.mPC r, by omega⟩ =
      mkStep (metaCta r) (.wait (.word (metaSigCell r src kk)) .ge 1 (waitMode flags.shmemWaits)) := by
    subst hbase
    have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .metaWait src kk := by
      unfold metaStepKind; rw [dif_neg (by dsimp only; omega), dif_neg (by dsimp only; omega), dif_pos (by dsimp only; have := src.isLt; have := kk.isLt; omega)]
      congr 1 <;> exact Fin.ext (by dsimp; have := kk.isLt; omega)
    have hne32 : ns.mPC r ≠ 32 := by have := src.isLt; have := kk.isLt; omega
    have hne33 : ns.mPC r ≠ 33 := by have := src.isLt; have := kk.isLt; omega
    rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) hne32 hne33]; unfold metaFlagStep; rw [hmk]
  refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by omega)) _ hst s.mem s.mem (some (.of .nat (ns.sig r idx12))) ns.sig rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [metaSigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv r idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) (.word (metaSigCell r src kk)) .ge 1 (waitMode flags.shmemWaits) (ns.sig r idx12)
            (by simp [Machine.count?, ← hsc, inv.memSig r idx12]) hsig))
    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

private theorem stepMeta_allMetaWaits {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (base : Nat) (hbase : base = 24) (hpc : ns.mPC r = base)
    (hsig : ∀ (src : Fin 4) (kk : Fin 2), 1 ≤ ns.sig r ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (base + 8) } s' := by
  obtain ⟨s1, inv1⟩ := stepMeta_metaWait1 inv r 0 0 base hbase (by simpa using hpc) (hsig 0 0)
  obtain ⟨s2, inv2⟩ := stepMeta_metaWait1 inv1 r 0 1 base hbase (by simp [hpc]) (hsig 0 1)
  obtain ⟨s3, inv3⟩ := stepMeta_metaWait1 inv2 r 1 0 base hbase (by simp [hpc]) (hsig 1 0)
  obtain ⟨s4, inv4⟩ := stepMeta_metaWait1 inv3 r 1 1 base hbase (by simp [hpc]) (hsig 1 1)
  obtain ⟨s5, inv5⟩ := stepMeta_metaWait1 inv4 r 2 0 base hbase (by simp [hpc]) (hsig 2 0)
  obtain ⟨s6, inv6⟩ := stepMeta_metaWait1 inv5 r 2 1 base hbase (by simp [hpc]) (hsig 2 1)
  obtain ⟨s7, inv7⟩ := stepMeta_metaWait1 inv6 r 3 0 base hbase (by simp [hpc]) (hsig 3 0)
  obtain ⟨s8, inv8⟩ := stepMeta_metaWait1 inv7 r 3 1 base hbase (by simp [hpc]) (hsig 3 1)
  refine ⟨s8, ?_⟩
  convert inv8 using 1
  congr 1
  ext r'; by_cases hr : r' = r <;> simp [Function.update_apply, hr, hpc] <;> omega


/-- Step `metaCta r` at `pc = 32` (`computeOutRelayWait0` with relay wait DROPPED -> `.fence .plain`). -/
private theorem stepMeta_computeOutNoRelayWait0 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 32)
    (hmd : ∀ s0 : Fin 4, ns.metaDeliv s0 r 0 = true ∧ ns.metaDeliv s0 r 1 = true) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 33 } s' := by
  have hmk : metaNoIntraStepKind ⟨ns.mPC r, by omega⟩ = .computeOutRelayWait0 := by
    simp [metaNoIntraStepKind, embedNoIntra, metaStepKind, hpc]
  let m1 := computeOutMetaState 0 r s.mem
  have hm1_frame : ∀ q : Addr, q.region ≠ ("out_splits" : RegionName) → q.region ≠ ("out_offsets" : RegionName) → m1.cell q = s.mem.cell q := fun q h1 h2 =>
    computeOutMetaState_frame 0 r s.mem (by rintro ⟨s0, rfl | rfl⟩; exact h1 rfl; exact h2 rfl)
  refine ⟨_, by
    simpa [hpc] using (negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
      ⟨computeOutMetaSeg 0 r, ⟨metaCta r, .fence .plain, .noValue⟩⟩
      (by unfold metaNoIntraDropRelayStep; rw [hmk]) m1 m1 none ns.sig rfl rfl
      (fun q hq => by
        simp only [computeOutMetaSeg, Set.mem_union, computeOutMetaReads, computeOutMetaWrites] at hq
        rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_recv inv r s0 0 (hmd s0).1⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_recv inv r s0 1 (hmd s0).2⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩)
      rfl
      (by intro _ _ _ hacc; simp [Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp at h))
      (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
        (s := { mem := m1, history := s.history ++ [.segment (metaCta r) ((computeOutMetaSeg 0 r).reads s.mem) ((computeOutMetaSeg 0 r).writes s.mem)], pending := s.pending })
        (metaCta r) .plain)
      (fun r' d => by rw [hm1_frame _ (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits r' d)
      (by rw [hm1_frame _ (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput0)
      (fun h => by rw [hm1_frame _ (by simp [recvSplitsCell]) (by simp [recvSplitsCell])]; exact inv.memRecvSplits03 h)
      (fun h => by rw [hm1_frame _ (by simp [relayCell]) (by simp [relayCell])]; exact inv.memRelay2 h)
      (fun h => by rw [hm1_frame _ (by simp [recvCell]) (by simp [recvCell])]; exact inv.memRecv3 h)
      (fun r' idx' => by rw [hm1_frame _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]) (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]; exact inv.memSig r' idx')
      (fun b' hb => by simp [Event.bump?] at hb)
      (fun _ h => by omega) (fun h => by omega) (fun h => by omega))⟩

/-- Step `metaCta r` at `pc = 33` (`relayWait1` DROPPED -> `.fence .plain`). -/
private theorem stepMeta_noRelayWait1 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 33) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 34 } s' := by
  have hmk : metaNoIntraStepKind ⟨ns.mPC r, by omega⟩ = .relayWait1 := by
    simp [metaNoIntraStepKind, embedNoIntra, metaStepKind, hpc]
  refine ⟨_, by simpa [hpc] using (negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
    (mkStep (metaCta r) (.fence .plain))
    (by unfold metaNoIntraDropRelayStep; rw [hmk]) s.mem s.mem none ns.sig rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
      (metaCta r) .plain))
    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
    (fun _ h => by omega) (fun h => by omega) (fun h => by omega))⟩

/-- Step `pushCta r` at an empty `dataPut` (`pc ∈ {2, 3, 7}`, or `pc = 8` with `r ≠ 0`) AND immediately deliver
it (so `s.pending` stays unchanged and `pushDeliv r` increments by `+1`). -/
private theorem stepPush_emptyData {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn dLr : Fin 2)
    (hpc : ns.pPC r = (if tn = 0 then 2 else 7) + dLr.val)
    (hne : ¬ (r = 0 ∧ rankOf tn dLr = 3)) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        pPC := Function.update ns.pPC r (ns.pPC r + 1)
        pushDeliv := Function.update ns.pushDeliv r (ns.pushDeliv r + 1) } s' := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> fin_cases dLr <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .dataPut tn dLr := by
    fin_cases tn <;> fin_cases dLr <;> simp [pushStepKind, hpc]
  let tr := dataPut 0 noIntraNegParams r (rankOf tn dLr)
  have htrE : tr = ⟨[], [], true, some ⟨.delivered (pushCta r), .add, 1, .shmem .release⟩⟩ :=
    noIntraNegParams_dataPut_empty hne
  have hst : pushFlagStep flags noIntraNegParams r 0 ⟨ns.pPC r, by omega⟩ =
      ⟨readMetaForPushSeg r (rankOf tn dLr), ⟨pushCta r, .initiate tr, .noValue⟩⟩ := by
    unfold pushFlagStep; rw [hmk]
  have hplan := dropRelayPushPlan_step_at flags r hlt
  let rdSet : Set Addr := { inSplitsCell r (rankOf tn dLr), inOffCell r (rankOf tn dLr), perNodeOffCell r (rankOf tn dLr) }
  let oNew : Outstanding := ⟨pushCta r, tr, (s.history ++ [Occurrence.segment (pushCta r) rdSet ∅]).length, none⟩
  have hreach1 := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := pushCta r)
    (pc := ns.pPC r) (st := ⟨readMetaForPushSeg r (rankOf tn dLr), ⟨pushCta r, .initiate tr, .noValue⟩⟩)
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcP r) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    rfl (agent_within_self _)
    (fun q hq => by
      simp only [readMetaForPushSeg, readOnlySeg, Set.union_empty, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with rfl | rfl | rfl
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩)
    rfl
    (by intro _ _ _ hacc; simp [Event.accesses, htrE] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, htrE] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp at h))
    (by simpa [readMetaForPushSeg, readOnlySeg, rdSet, oNew, htrE] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) rdSet ∅], pending := s.pending })
            (pushCta r) tr (by simp [htrE])))
  let s1 : Config Nat :=
    { mem := s.mem
      history := s.history ++ [.segment (pushCta r) rdSet ∅] ++ [.issued (pushCta r) ⟨pushCta r, .initiate tr, .noValue⟩]
      pending := oNew :: s.pending
      pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) }
  have htr1 : s1.trace = s.trace ++ [(pushCta r, .initiate tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  let b : Bump := ⟨.delivered (pushCta r), .add, 1, .shmem .release⟩
  have hstep2 := step.deliver (l := l) (s := s1) (pre := []) (post := s.pending) (o := oNew) (b := b) (old := ns.pushDeliv r)
    (by simp [s1]) (by simp [oNew, htrE, b])
    (fun _ => by dsimp only [l, Machine.count?, b]; rw [htr1, counter_val_append, inv.cntPushDeliv r]; rfl)
    (fun prior hpr hfb => by simp at hpr; have := negInv_no_blocking inv prior hpr; exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [b] at hq)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
  have hm2 : deliverMemory l.cells s1.toMachine oNew b (ns.pushDeliv r) = s.mem := by
    simp [deliverMemory, bumpMem, s1, oNew, htrE, b]
  have htr2 : ({ s1 with mem := deliverMemory l.cells s1.toMachine oNew b (ns.pushDeliv r), pending := [] ++ s.pending, history := s1.history ++ [.delivered oNew.owner oNew.transfer oNew.start] } : Config Nat).trace =
      s.trace ++ [(pushCta r, .initiate tr)] ++ [(pushCta r, .complete tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?, oNew]
  let ns' : NegState := { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1), pushDeliv := Function.update ns.pushDeliv r (ns.pushDeliv r + 1) }
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] <;> split_ifs <;> omega
  refine ⟨_,
    { reachCfg := reachable_step hreach1 hstep2
      mBnd := inv.mBnd
      pBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.pBnd r']
      pcM := fun r' => by simp [s1, ns', Function.update_of_ne (metaCta_ne_pushCta r' r), inv.pcM r']
      pcP := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [s1, ns']
        · simp [s1, ns', Function.update_of_ne (show pushCta r' ≠ pushCta r from fun h => hr' (pushCta_inj h)), Function.update_of_ne hr', inv.pcP r']
      memInSplits := by simpa [hm2] using inv.memInSplits
      memInput0 := by simpa [hm2] using inv.memInput0
      memRecvSplits03 := by simpa [hm2] using inv.memRecvSplits03
      memRelay2 := by simpa [hm2] using inv.memRelay2
      memRecv3 := by simpa [hm2] using inv.memRecv3
      memSig := by simpa [hm2] using inv.memSig
      cntPe := by rw [htr2, counter_val_append, counter_val_append, inv.cntPe]; simp [Event.bump?, htrE, peBar]; rfl
      cntGrid := fun r' => by rw [htr2, counter_val_append, counter_val_append, inv.cntGrid r', hgrid_upd r']; simp [Event.bump?, htrE, gridBar]
      cntPushDeliv := fun r' => by
        rw [htr2, counter_val_append, counter_val_append, inv.cntPushDeliv r']
        simp only [Event.bump?, htrE, Option.map_some, SignalOp.apply, ns']
        by_cases hr' : r' = r
        · subst hr'; simp
        · simp [Function.update_of_ne hr', show pushCta r ≠ pushCta r' from fun h => hr' (pushCta_inj h).symm]
      cntFwdDeliv := fun r' => by
        rw [htr2, counter_val_append, counter_val_append, inv.cntFwdDeliv r']
        simp [Event.bump?, htrE, show pushCta r ≠ metaCta r' from Ne.symm (metaCta_ne_pushCta r' r)]
      pendAll := by simpa using inv.pendAll
      hasData03 := by simpa using inv.hasData03
      uniqData03 := by simpa using inv.uniqData03
      hasFwd03 := by simpa using inv.hasFwd03
      uniqFwd03 := by simpa using inv.uniqFwd03
      hasMeta := by simpa using inv.hasMeta
      uniqMeta := by simpa using inv.uniqMeta
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := by simpa using inv.noMetaPendBefore
      noMetaPendAt12 := by simpa using inv.noMetaPendAt12 }⟩

/-- Step `pushCta 0` at `pc = 8` (`dataPut 0 noIntraNegParams 0 3`), keeping `dataPut 0 noIntraNegParams 0 3` PENDING! -/
private theorem stepPush_data03 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (hpc : ns.pPC 0 = 8) (hnot : ns.dataInit = false) (hnd : ns.dataDeliv = false) :
    ∃ s', NegInv flags initSig reach w
      { ns with pPC := Function.update ns.pPC 0 9, dataInit := true } s' := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  have hmk : pushStepKind ⟨ns.pPC 0, by omega⟩ = .dataPut 1 1 := by simp [pushStepKind, hpc]
  let tr := dataPut 0 noIntraNegParams 0 3
  have hst : pushFlagStep flags noIntraNegParams 0 0 ⟨ns.pPC 0, by omega⟩ =
      ⟨readMetaForPushSeg 0 3, ⟨pushCta 0, .initiate tr, .noValue⟩⟩ := by
    unfold pushFlagStep; rw [hmk]; rfl
  have hplan := dropRelayPushPlan_step_at flags 0 (pc := ns.pPC 0) (by omega)
  let rdSet : Set Addr := { inSplitsCell 0 3, inOffCell 0 3, perNodeOffCell 0 3 }
  let oNew : Outstanding := ⟨pushCta 0, tr, (s.history ++ [Occurrence.segment (pushCta 0) rdSet ∅]).length, none⟩
  have hreach := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := pushCta 0)
    (pc := ns.pPC 0) (st := ⟨readMetaForPushSeg 0 3, ⟨pushCta 0, .initiate tr, .noValue⟩⟩)
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcP 0) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    rfl (agent_within_self _)
    (fun q hq => by
      simp only [readMetaForPushSeg, readOnlySeg, Set.union_empty, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with rfl | rfl | rfl
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩)
    rfl
    (by intro _ _ _ hacc; simp [Event.accesses, tr, noIntraNegParams_dataPut_0_3] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, tr, noIntraNegParams_dataPut_0_3] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp at h))
    (by simpa [readMetaForPushSeg, readOnlySeg, rdSet, oNew, tr, noIntraNegParams_dataPut_0_3] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta 0) rdSet ∅], pending := s.pending })
            (pushCta 0) tr (by simp [tr, noIntraNegParams_dataPut_0_3])))
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (pushCta 0) ((readMetaForPushSeg 0 3).reads s.mem) ((readMetaForPushSeg 0 3).writes s.mem)] ++ [.issued (pushCta 0) ⟨pushCta 0, .initiate tr, .noValue⟩], pending := oNew :: s.pending, pc := Function.update s.pc (pushCta 0) (some (.ready (ns.pPC 0 + 1))) } : Config Nat).trace =
      s.trace ++ [(pushCta 0, .initiate tr)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hnotIn : ∀ o' ∈ s.pending, o'.transfer ≠ tr := fun o' ho' heq => by
    rcases inv.pendAll o' ho' with ⟨_, _, _, hdi, _⟩ | ⟨_, htr', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · rw [hnot] at hdi; cases hdi
    · exact dataPut03_ne_fwdPut03 (heq.symm.trans htr')
    · exact splitPut_ne_data03 s1 d1 (htr'.symm.trans heq)
    · exact offsetPut_ne_data03 s1 d1 (htr'.symm.trans heq)
  let ns' : NegState := { ns with pPC := Function.update ns.pPC 0 9, dataInit := true }
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = 0 <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *]
  refine ⟨_,
    { reachCfg := hreach
      mBnd := inv.mBnd
      pBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = 0
        · subst hr'; simp
        · simp [hr', inv.pBnd r']
      pcM := fun r' => by simp [ns', Function.update_of_ne (metaCta_ne_pushCta r' 0), inv.pcM r']
      pcP := fun r' => by
        by_cases hr' : r' = 0
        · subst hr'; simp [ns', hpc]
        · simp [ns', Function.update_of_ne (show pushCta r' ≠ pushCta 0 from fun h => hr' (pushCta_inj h)), Function.update_of_ne hr', inv.pcP r']
      memInSplits := inv.memInSplits
      memInput0 := inv.memInput0
      memRecvSplits03 := inv.memRecvSplits03
      memRelay2 := inv.memRelay2
      memRecv3 := inv.memRecv3
      memSig := inv.memSig
      cntPe := by rw [htr, counter_val_append, inv.cntPe]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; rfl
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; rfl
      pendAll := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact Or.inl ⟨rfl, rfl, rfl, rfl, hnd⟩
        · rcases inv.pendAll o ho with ⟨h1, h2, h3, _, h5⟩ | h | h | h
          · exact Or.inl ⟨h1, h2, h3, rfl, h5⟩
          · exact Or.inr (Or.inl h)
          · exact Or.inr (Or.inr (Or.inl h))
          · exact Or.inr (Or.inr (Or.inr h))
      hasData03 := fun _ _ => ⟨oNew, List.mem_cons_self, rfl, rfl, rfl⟩
      uniqData03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, rfl⟩ := hp
          exact hnotIn o' ho'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          exfalso; exact hnotIn o (by rw [htail]; simp) htr'
      hasFwd03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasFwd03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqFwd03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exact absurd htr' dataPut03_ne_fwdPut03
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · exact dataPut03_ne_fwdPut03
          · exact inv.uniqFwd03 xs o post htail htr' o' ho'
      hasMeta := fun s0 d0 k0 hlt' hd => let ⟨o, ho, rest⟩ := inv.hasMeta s0 d0 k0 hlt' hd; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqMeta := fun pre o post s0 d0 k0 hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; fin_cases k0
          · exact splitPut_ne_data03 s0 d0 htr'.symm
          · exact offsetPut_ne_data03 s0 d0 htr'.symm
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · fin_cases k0
            · exact (splitPut_ne_data03 s0 d0).symm
            · exact (offsetPut_ne_data03 s0 d0).symm
          · exact inv.uniqMeta xs o post s0 d0 k0 htail htr' o' ho'
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · intro s0 d0 k0 htr'; exfalso; fin_cases k0
          · exact splitPut_ne_data03 s0 d0 htr'.symm
          · exact offsetPut_ne_data03 s0 d0 htr'.symm
        · exact inv.noMetaPendBefore o ho
      noMetaPendAt12 := fun r' hle o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact Ne.symm (metaCta_ne_pushCta r' 0)
        · exact inv.noMetaPendAt12 r' hle o ho }⟩

/-- Deliver pending `dataPut 0 noIntraNegParams 0 3` (setting `dataDeliv := true`, `pushDeliv 0 += 1`). -/
private theorem deliverData03 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (hi : ns.dataInit = true) (hnd : ns.dataDeliv = false) :
    ∃ s' st0, NegInv flags initSig reach w
      { ns with dataDeliv := true, pushDeliv := Function.update ns.pushDeliv 0 (ns.pushDeliv 0 + 1) } s' ∧
      s'.history = s.history ++ [.delivered (pushCta 0) (dataPut 0 noIntraNegParams 0 3) st0] := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  obtain ⟨o, ho, hown, htrO, hvals⟩ := inv.hasData03 hi hnd
  obtain ⟨pre, post, hpend⟩ := List.append_of_mem ho
  let b : Bump := ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩
  have hcomp : o.transfer.completion = some b := by rw [htrO, noIntraNegParams_dataPut_0_3]
  have hcnt : s.count? l.initialCount b.counter = some (ns.pushDeliv 0) := by
    dsimp only [l, Machine.count?, b]; rw [inv.cntPushDeliv 0]
  have hord : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o := fun prior hpr hfb => by
    have := negInv_no_blocking inv prior (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
    exact Bool.noConfusion (this.symm.trans hfb.1)
  have hdisj : ∀ q, b.counter = .word q → q ∉ o.transfer.dst := fun q hq => by simp [b] at hq
  have hacc : (Event.complete o.transfer).AccessibleBy isSymm o.owner := by
    intro _ q _ hacc; rw [hown]; rw [htrO, noIntraNegParams_dataPut_0_3] at hacc
    simp [Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · exact ⟨trivial, Or.inr (by simp [relayCell, isSymm])⟩
    · exact ⟨trivial, Or.inl rfl⟩
  have hfree : ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → ∀ other ∈ pre ++ post, q ∉ other.transfer.dst := by
    intro _ q _ hacc other hoth hmem
    have hothIn : other ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
    have huniq := inv.uniqData03 pre o post hpend htrO other hoth
    rw [htrO, noIntraNegParams_dataPut_0_3] at hacc; simp [Event.accesses, Bump.accesses] at hacc
    rcases inv.pendAll other hothIn with ⟨_, htr', _⟩ | ⟨_, htr', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · exact huniq htr'
    · rw [htr', noIntraNegParams_fwdPut_0_3] at hmem; simp at hmem; subst hmem
      rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvCell, relayCell, inputCell] at h1
    · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
      rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvSplitsCell, relayCell, inputCell] at h1
    · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
      rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvOffsetsCell, relayCell, inputCell] at h1
  have hstep := step.deliver (l := l) (s := s) hpend hcomp (fun _ => hcnt) hord hdisj hacc hfree
  let m2 := deliverMemory w s.toMachine o b (ns.pushDeliv 0)
  have hm2_other : ∀ q, q ≠ relayCell 2 0 → m2.cell q = s.mem.cell q := fun q hq => by
    unfold m2 deliverMemory bumpMem; rw [hvals, htrO, noIntraNegParams_dataPut_0_3]
    simp [b, w.read_other _ _ _ _ hq]
  have htr : ({ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨{ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] },
    o.start, ?_, by dsimp only; rw [hown, htrO]⟩
  exact
    { reachCfg := reachable_step inv.reachCfg hstep
      mBnd := inv.mBnd
      pBnd := inv.pBnd
      pcM := inv.pcM
      pcP := inv.pcP
      memInSplits := fun r' d => by rw [hm2_other _ (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, relayCell] at this)]; exact inv.memInSplits r' d
      memInput0 := by rw [hm2_other _ (by intro h; have := congrArg Addr.region h; simp [inputCell, relayCell] at this)]; exact inv.memInput0
      memRecvSplits03 := fun h => by rw [hm2_other _ (by intro h'; have := congrArg Addr.region h'; simp [recvSplitsCell, relayCell] at this)]; exact inv.memRecvSplits03 h
      memRelay2 := fun h => by simp at h
      memRecv3 := fun h => by rw [hm2_other _ (by intro h'; have := congrArg Addr.region h'; simp [recvCell, relayCell] at this)]; exact inv.memRecv3 h
      memSig := fun r' idx' => by rw [hm2_other _ (sigCell_region_ne (by simp [relayCell]) (by simp [relayCell]) (by simp [relayCell]))]; exact inv.memSig r' idx'
      cntPe := by rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?, hcomp, b, peBar]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r']; simp [Event.bump?, hcomp, b, gridBar]; rfl
      cntPushDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntPushDeliv r']; simp only [Event.bump?, hcomp, b, SignalOp.apply]
        by_cases hr' : r' = 0
        · subst hr'; simp
        · simp [Function.update_of_ne hr', show pushCta 0 ≠ pushCta r' from fun h => hr' (pushCta_inj h).symm]
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; simp [Event.bump?, hcomp, b, show pushCta 0 ≠ metaCta r' from Ne.symm (metaCta_ne_pushCta r' 0)]
      pendAll := fun o' ho' => by
        have hoIn : o' ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
        have hne := inv.uniqData03 pre o post hpend htrO o' ho'
        rcases inv.pendAll o' hoIn with ⟨_, htr', _⟩ | h2 | h3 | h4
        · exact absurd htr' hne
        · exact Or.inr (Or.inl h2)
        · exact Or.inr (Or.inr (Or.inl h3))
        · exact Or.inr (Or.inr (Or.inr h4))
      hasData03 := fun _ h => by simp at h
      uniqData03 := fun pre' o' post' hp' htr' => by
        dsimp only at hp'; exfalso
        have hoIn : o' ∈ pre ++ post := by rw [hp']; simp
        exact inv.uniqData03 pre o post hpend htrO o' hoIn htr'
      hasFwd03 := fun h1 h2 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasFwd03 h1 h2
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exact absurd (htrO.symm.trans htr') dataPut03_ne_fwdPut03
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqFwd03 := fun pre' o' post' hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = fwdPut 0 noIntraNegParams 0 3)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = fwdPut 0 noIntraNegParams 0 3)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = fwdPut 0 noIntraNegParams 0 3
            · obtain ⟨x, hx, hxt⟩ := hex; obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = fwdPut 0 noIntraNegParams 0 3)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqFwd03 p1 x p2 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1; rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = fwdPut 0 noIntraNegParams 0 3)) = 0 := by rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      hasMeta := fun s1 d1 k1 hlt1 hd1 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasMeta s1 d1 k1 hlt1 hd1
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'; fin_cases k1
          · exact splitPut_ne_data03 s1 d1 htr'.symm
          · exact offsetPut_ne_data03 s1 d1 htr'.symm
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqMeta := fun pre' o' post' s1 d1 k1 hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1
            · obtain ⟨x, hx, hxt⟩ := hex; obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqMeta p1 x p2 s1 d1 k1 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1; rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 := by rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := fun o' ho' => inv.noMetaPendBefore o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto)
      noMetaPendAt12 := fun r' hle o' ho' => inv.noMetaPendAt12 r' hle o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto) }

/-- Step `pushCta r` at `fence` (`pc = 4` or `9`), `hop1Quiet` (`pc = 5` or `10`), `relaySig` (`pc = 6` or `11`),
and `gr2Bump`/`gr2Wait` (`12`/`13`). -/
private theorem stepPush_fence {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn : Fin 2) (hpc : ns.pPC r = if tn = 0 then 4 else 9) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1) } s' := by
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .fence tn := by fin_cases tn <;> simp [pushStepKind, hpc]
  refine ⟨_, negInv_push_noPend inv r hlt (mkStep (pushCta r) (.fence (.shmem .release)))
    (by unfold pushFlagStep; rw [hmk]) s.mem none ns.sig rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending }) (pushCta r) (.shmem .release)))
    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
    (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩

private theorem stepPush_hop1Quiet {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn : Fin 2) (hpc : ns.pPC r = if tn = 0 then 5 else 10)
    (hcnt : flags.withHop1Quiet = true → (if tn = 0 then 2 else 4) ≤ ns.pushDeliv r) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1) } s' := by
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .hop1Quiet tn := by fin_cases tn <;> simp [pushStepKind, hpc]
  by_cases hq : flags.withHop1Quiet
  · refine ⟨_, negInv_push_noPend inv r hlt
      (mkStep (pushCta r) (.wait (.delivered (pushCta r)) .ge (if tn = 0 then 2 else 4) (.shmem .acquire)))
      (by unfold pushFlagStep; rw [hmk]; simp [hq]) s.mem none ns.sig rfl rfl
      (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
              (pushCta r) (.delivered (pushCta r)) .ge (if tn = 0 then 2 else 4) (.shmem .acquire) (ns.pushDeliv r)
              (count?_after_seg_eq (fun _ h => by simp at h) (inv.cntPushDeliv r)) (hcnt hq)))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩
  · refine ⟨_, negInv_push_noPend inv r hlt (mkStep (pushCta r) (.fence .plain))
      (by unfold pushFlagStep; rw [hmk]; dsimp only; rw [if_neg hq]) s.mem none ns.sig rfl rfl
      (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending }) (pushCta r) .plain))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩

private theorem stepPush_relaySig {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn : Fin 2) (hpc : ns.pPC r = if tn = 0 then 6 else 11) :
    let rl := relayOf r tn
    let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        pPC := Function.update ns.pPC r (ns.pPC r + 1)
        sig := Function.update ns.sig rl (Function.update (ns.sig rl) idx12 (ns.sig rl idx12 + 1)) } s' := by
  intro rl idx12
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .relaySig tn := by fin_cases tn <;> simp [pushStepKind, hpc]
  have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r) := sigCellOf_relay rl (nodeOf r)
  let b : Bump := ⟨.word (relaySigCell rl (nodeOf r)), .add, 1, .shmem .release⟩
  let m2 := bumpMem w s.mem b (ns.sig rl idx12)
  have hm2 : ∀ q, m2.cell q = if q = relaySigCell rl (nodeOf r) then .of .nat (ns.sig rl idx12 + 1) else s.mem.cell q := fun q => by
    by_cases hq : q = relaySigCell rl (nodeOf r)
    · subst hq; dsimp only [m2, bumpMem, b]; simp [SignalOp.apply, w.read_same]
    · rw [if_neg hq]; exact w.read_other _ _ _ _ hq
  refine ⟨_, negInv_push_noPend inv r hlt (mkStep (pushCta r) (.bump b))
    (by unfold pushFlagStep; rw [hmk]) m2 (some (.of .nat (ns.sig rl idx12))) _ rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [relaySigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv rl idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
    (by simpa [mkStep, idleSeg, b] using (Fire.bump (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
            (pushCta r) b (ns.sig rl idx12) (fun _ => by simp [Machine.count?, b, ← hsc, inv.memSig rl idx12])))
    (fun r' d => by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, relaySigCell] at this)]; exact inv.memInSplits r' d)
    (by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inputCell, relaySigCell] at this)]; exact inv.memInput0)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvSplitsCell, relaySigCell] at this)]; exact inv.memRecvSplits03 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [relayCell, relaySigCell] at this)]; exact inv.memRelay2 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvCell, relaySigCell] at this)]; exact inv.memRecv3 h)
    (fun r' idx' => by
      rw [hm2]
      by_cases hEq : sigCellOf r' idx' = relaySigCell rl (nodeOf r)
      · rw [if_pos hEq]; rw [← hsc] at hEq; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; simp
      · rw [if_neg hEq]; by_cases hr' : r' = rl
        · subst hr'; simp [Function.update_self, Function.update_of_ne (show idx' ≠ idx12 from fun h => hEq (by rw [h, hsc])), inv.memSig rl idx']
        · simp [Function.update_of_ne hr', inv.memSig r' idx'])
    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; exact ⟨by simp [peBar], fun _ h => by simp [gridBar] at h, fun _ h => by simp [intraBar] at h, fun _ => by simp, fun _ => by simp⟩)
    (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩


private theorem stepMeta_emptyFwd {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (sn dLr : Fin 2)
    (hpc : ns.mPC r = (if dLr = 0 then 34 else 38) + sn.val)
    (hne : ¬ (rankOf sn (localRankOf r) = 0 ∧ rankOf (nodeOf r) dLr = 3)) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        fwdDelivCnt := Function.update ns.fwdDelivCnt r (ns.fwdDelivCnt r + 1) } s' := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  have hlt : ns.mPC r < 42 := by fin_cases sn <;> fin_cases dLr <;> simp at hpc <;> omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdPut sn dLr := by
    fin_cases sn <;> fin_cases dLr <;> simp [metaStepKind, hpc]
  let tr := fwdPut 0 noIntraNegParams (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)
  have hrl : relayOf (rankOf sn (localRankOf r)) (nodeOf (rankOf (nodeOf r) dLr)) = r := by
    simp [relayOf, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local]
  have htrE : tr = ⟨[], [], true, some ⟨.delivered (metaCta r), .add, 1, .shmem .release⟩⟩ := by
    dsimp [tr]; rw [noIntraNegParams_fwdPut_empty hne, hrl]
  have hst : metaNoIntraDropRelayStep flags noIntraNegParams r 0 ⟨ns.mPC r, by omega⟩ = mkStep (metaCta r) (.initiate tr) := by
    have hne32 : ns.mPC r ≠ 32 := by fin_cases sn <;> fin_cases dLr <;> simp at hpc <;> omega
    have hne33 : ns.mPC r ≠ 33 := by fin_cases sn <;> fin_cases dLr <;> simp at hpc <;> omega
    rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) hne32 hne33]; unfold metaFlagStep; rw [hmk]
  have hplan := dropRelayMetaPlan_step_at flags r hlt
  let oNew : Outstanding := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩
  have hreach1 := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := metaCta r)
    (pc := ns.mPC r) (st := mkStep (metaCta r) (.initiate tr))
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcM r) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    rfl (agent_within_self _) (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, htrE] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, htrE] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg, oNew, htrE] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) tr (by simp [htrE])))
  let s1 : Config Nat :=
    { mem := s.mem
      history := s.history ++ [.segment (metaCta r) ∅ ∅] ++ [.issued (metaCta r) ⟨metaCta r, .initiate tr, .noValue⟩]
      pending := oNew :: s.pending
      pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) }
  have htr1 : s1.trace = s.trace ++ [(metaCta r, .initiate tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  let b : Bump := ⟨.delivered (metaCta r), .add, 1, .shmem .release⟩
  have hstep2 := step.deliver (l := l) (s := s1) (pre := []) (post := s.pending) (o := oNew) (b := b) (old := ns.fwdDelivCnt r)
    (by simp [s1]) (by simp [oNew, htrE, b])
    (fun _ => by dsimp only [l, Machine.count?, b]; rw [htr1, counter_val_append, inv.cntFwdDeliv r]; rfl)
    (fun prior hpr hfb => by simp at hpr; have := negInv_no_blocking inv prior hpr; exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [b] at hq)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
  have hm2 : deliverMemory l.cells s1.toMachine oNew b (ns.fwdDelivCnt r) = s.mem := by
    simp [deliverMemory, bumpMem, s1, oNew, htrE, b]
  have htr2 : ({ s1 with mem := deliverMemory l.cells s1.toMachine oNew b (ns.fwdDelivCnt r), pending := [] ++ s.pending, history := s1.history ++ [.delivered oNew.owner oNew.transfer oNew.start] } : Config Nat).trace =
      s.trace ++ [(metaCta r, .initiate tr)] ++ [(metaCta r, .complete tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?, oNew]
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1), fwdDelivCnt := Function.update ns.fwdDelivCnt r (ns.fwdDelivCnt r + 1) }
  have hpcBnd : 34 ≤ ns.mPC r ∧ ns.mPC r ≤ 39 := by fin_cases dLr <;> fin_cases sn <;> simp at hpc <;> omega
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar = ns.peBarCnt flags.withOpenPeBar := by
    unfold NegState.peBarCnt; dsimp [ns']; cases flags.withOpenPeBar
    · rfl
    · have hEq : ∀ r' : Fin 4, (12 < Function.update ns.mPC r (ns.mPC r + 1) r') ↔ 12 < ns.mPC r' := fun r' => by
        by_cases hr : r' = r <;> [subst hr; skip] <;> simp [Function.update_apply, *] <;> omega
      simp only [hEq]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] <;> split_ifs <;> omega
  refine ⟨_,
    { reachCfg := reachable_step hreach1 hstep2
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [s1, ns']
        · simp [s1, ns', Function.update_of_ne (show metaCta r' ≠ metaCta r from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [s1, ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r')), inv.pcP r']
      memInSplits := by simpa [hm2] using inv.memInSplits
      memInput0 := by simpa [hm2] using inv.memInput0
      memRecvSplits03 := by simpa [hm2] using inv.memRecvSplits03
      memRelay2 := by simpa [hm2] using inv.memRelay2
      memRecv3 := by simpa [hm2] using inv.memRecv3
      memSig := by simpa [hm2] using inv.memSig
      cntPe := by rw [htr2, counter_val_append, counter_val_append, inv.cntPe, hpe_upd]; simp [Event.bump?, htrE, peBar]
      cntGrid := fun r' => by rw [htr2, counter_val_append, counter_val_append, inv.cntGrid r', hgrid_upd r']; simp [Event.bump?, htrE, gridBar]
      cntPushDeliv := fun r' => by rw [htr2, counter_val_append, counter_val_append, inv.cntPushDeliv r']; simp [Event.bump?, htrE, show metaCta r ≠ pushCta r' from metaCta_ne_pushCta r r']
      cntFwdDeliv := fun r' => by
        rw [htr2, counter_val_append, counter_val_append, inv.cntFwdDeliv r']
        simp only [Event.bump?, htrE, Option.map_some, SignalOp.apply, ns']
        by_cases hr' : r' = r
        · subst hr'; simp
        · simp [Function.update_of_ne hr', show metaCta r ≠ metaCta r' from fun h => hr' (metaCta_inj h).symm]
      pendAll := by simpa using inv.pendAll
      hasData03 := by simpa using inv.hasData03
      uniqData03 := by simpa using inv.uniqData03
      hasFwd03 := by simpa using inv.hasFwd03
      uniqFwd03 := by simpa using inv.uniqFwd03
      hasMeta := fun s0 d0 k0 hlt' hd => by
        simpa using inv.hasMeta s0 d0 k0 (by dsimp [ns'] at hlt'; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] at hlt' <;> have := d0.isLt <;> have := k0.isLt <;> omega) hd
      uniqMeta := by simpa using inv.uniqMeta
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by dsimp [ns'] at hle; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] at hle <;> omega)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        simp only [List.nil_append] at ho
        have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
        dsimp [ns']; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] <;> omega
      noMetaPendAt12 := fun r' hle o ho => by
        simp only [List.nil_append] at ho
        exact inv.noMetaPendAt12 r' (by dsimp [ns'] at hle; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] at hle <;> omega) o ho }⟩

/-- Step `metaCta 2` at `pc = 38` (`fwdPut 0 noIntraNegParams 0 3`), keeping `fwdPut 0 noIntraNegParams 0 3` PENDING! -/
private theorem stepMeta_fwd03 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (hpc : ns.mPC 2 = 38) (hnot : ns.fwdInit = false) (hnd : ns.fwdDeliv = false) :
    ∃ s', NegInv flags initSig reach w
      { ns with mPC := Function.update ns.mPC 2 39, fwdInit := true } s' := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w
  have hmk : metaStepKind ⟨ns.mPC 2, by omega⟩ = .fwdPut 0 1 := by simp [metaStepKind, hpc]
  let tr := fwdPut 0 noIntraNegParams 0 3
  have hst : metaNoIntraDropRelayStep flags noIntraNegParams 2 0 ⟨ns.mPC 2, by omega⟩ = mkStep (metaCta 2) (.initiate tr) := by
    rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) (by omega) (by omega)]; unfold metaFlagStep; rw [hmk]; rfl
  have hplan := dropRelayMetaPlan_step_at flags 2 (pc := ns.mPC 2) (by omega)
  let oNew : Outstanding := ⟨metaCta 2, tr, (s.history ++ [Occurrence.segment (metaCta 2) ∅ ∅]).length, none⟩
  have hreach := exec_turn (l := l) (init := noIntraNegInitWithSig initSig) (s := s) (a := metaCta 2)
    (pc := ns.mPC 2) (st := mkStep (metaCta 2) (.initiate tr))
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcM 2) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst]) (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, hplan, hst])
    rfl (agent_within_self _) (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, tr, noIntraNegParams_fwdPut_0_3] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, tr, noIntraNegParams_fwdPut_0_3] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg, oNew, tr, noIntraNegParams_fwdPut_0_3] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta 2) ∅ ∅], pending := s.pending })
            (metaCta 2) tr (by simp [tr, noIntraNegParams_fwdPut_0_3])))
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (metaCta 2) ((mkStep (metaCta 2) (.initiate tr)).seg.reads s.mem) ((mkStep (metaCta 2) (.initiate tr)).seg.writes s.mem)] ++ [.issued (metaCta 2) (mkStep (metaCta 2) (.initiate tr)).emit], pending := oNew :: s.pending, pc := Function.update s.pc (metaCta 2) (some (.ready (ns.mPC 2 + 1))) } : Config Nat).trace =
      s.trace ++ [(metaCta 2, .initiate tr)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?, mkStep]
  have hnotIn : ∀ o' ∈ s.pending, o'.transfer ≠ tr := fun o' ho' heq => by
    rcases inv.pendAll o' ho' with ⟨_, htr', _⟩ | ⟨_, _, _, hfi, _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · exact dataPut03_ne_fwdPut03 (htr'.symm.trans heq)
    · rw [hnot] at hfi; cases hfi
    · exact splitPut_ne_fwd03 s1 d1 (htr'.symm.trans heq)
    · exact offsetPut_ne_fwd03 s1 d1 (htr'.symm.trans heq)
  let ns' : NegState := { ns with mPC := Function.update ns.mPC 2 39, fwdInit := true }
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar = ns.peBarCnt flags.withOpenPeBar := by
    unfold NegState.peBarCnt; dsimp [ns']; cases flags.withOpenPeBar
    · rfl
    · simp [Function.update_apply, hpc]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = 2 <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *]
  refine ⟨_,
    { reachCfg := hreach
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = 2
        · subst hr'; simp
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = 2
        · subst hr'; simp [ns', hpc]
        · simp [ns', Function.update_of_ne (show metaCta r' ≠ metaCta 2 from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta 2 r')), inv.pcP r']
      memInSplits := inv.memInSplits
      memInput0 := inv.memInput0
      memRecvSplits03 := inv.memRecvSplits03
      memRelay2 := inv.memRelay2
      memRecv3 := inv.memRecv3
      memSig := inv.memSig
      cntPe := by rw [htr, counter_val_append, inv.cntPe, hpe_upd]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; rfl
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; rfl
      pendAll := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl, hnd⟩)
        · rcases inv.pendAll o ho with h1 | ⟨h1, h2, h3, _, h5⟩ | h3 | h4
          · exact Or.inl h1
          · exact Or.inr (Or.inl ⟨h1, h2, h3, rfl, h5⟩)
          · exact Or.inr (Or.inr (Or.inl h3))
          · exact Or.inr (Or.inr (Or.inr h4))
      hasData03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasData03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqData03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exact absurd htr'.symm dataPut03_ne_fwdPut03
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · exact dataPut03_ne_fwdPut03.symm
          · exact inv.uniqData03 xs o post htail htr' o' ho'
      hasFwd03 := fun _ _ => ⟨oNew, List.mem_cons_self, rfl, rfl, rfl⟩
      uniqFwd03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, rfl⟩ := hp
          exact hnotIn o' ho'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          exfalso; exact hnotIn o (by rw [htail]; simp) htr'
      hasMeta := fun s0 d0 k0 hlt' hd => by
        obtain ⟨o, ho, rest⟩ := inv.hasMeta s0 d0 k0 (by dsimp [ns'] at hlt'; by_cases hs : s0 = 2 <;> [subst hs; skip] <;> simp [Function.update_apply, hpc, *] at hlt' <;> have := d0.isLt <;> have := k0.isLt <;> omega) hd
        exact ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqMeta := fun pre o post s0 d0 k0 hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; fin_cases k0
          · exact splitPut_ne_fwd03 s0 d0 htr'.symm
          · exact offsetPut_ne_fwd03 s0 d0 htr'.symm
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · fin_cases k0
            · exact (splitPut_ne_fwd03 s0 d0).symm
            · exact (offsetPut_ne_fwd03 s0 d0).symm
          · exact inv.uniqMeta xs o post s0 d0 k0 htail htr' o' ho'
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by dsimp [ns'] at hle; by_cases hs : s0 = 2 <;> [subst hs; skip] <;> simp [Function.update_apply, hpc, *] at hle <;> omega)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exfalso; fin_cases k0
          · exact splitPut_ne_fwd03 s0 d0 htr'.symm
          · exact offsetPut_ne_fwd03 s0 d0 htr'.symm
        · have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
          dsimp [ns']; by_cases hs : s0 = 2 <;> [subst hs; skip] <;> simp [Function.update_apply, hpc, *] <;> omega
      noMetaPendAt12 := fun r' hle o ho => by
        have hle0 : ns.mPC r' ≤ 12 := by dsimp [ns'] at hle; by_cases hr' : r' = 2 <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *] at hle <;> omega
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · intro heq; have := metaCta_inj heq; subst this; omega
        · exact inv.noMetaPendAt12 r' hle0 o ho }⟩

/-- Step `metaCta r` at `fwdQuiet` (`36`/`40`), `fwdSig` (`37`/`41`), `intraBarBump` (`42`), `intraBarWait` (`43`),
`gr2Bump` (`44`), `gr2Wait` (`45`), `fwdWait` (`46`/`47`). -/
private theorem stepMeta_fwdQuiet {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (dLr : Fin 2) (hpc : ns.mPC r = if dLr = 0 then 36 else 40)
    (hcnt : flags.withHop2Quiet = true → (if dLr = 0 then 2 else 4) ≤ ns.fwdDelivCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  have hlt : ns.mPC r < 42 := by fin_cases dLr <;> simp at hpc <;> omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdQuiet dLr := by fin_cases dLr <;> simp [metaStepKind, hpc]
  have hne32 : ns.mPC r ≠ 32 := by fin_cases dLr <;> simp at hpc <;> omega
  have hne33 : ns.mPC r ≠ 33 := by fin_cases dLr <;> simp at hpc <;> omega
  by_cases hq : flags.withHop2Quiet
  · refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by fin_cases dLr <;> simp at hpc <;> omega))
      (mkStep (metaCta r) (.wait (.delivered (metaCta r)) .ge (if dLr = 0 then 2 else 4) (.shmem .acquire)))
      (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) hne32 hne33]; unfold metaFlagStep; rw [hmk]; simp [hq]) s.mem s.mem none ns.sig rfl rfl
      (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
              (metaCta r) (.delivered (metaCta r)) .ge (if dLr = 0 then 2 else 4) (.shmem .acquire) (ns.fwdDelivCnt r)
              (count?_after_seg_eq (fun _ h => by simp at h) (inv.cntFwdDeliv r)) (hcnt hq)))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun _ h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega)⟩
  · refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by fin_cases dLr <;> simp at hpc <;> omega))
      (mkStep (metaCta r) (.fence .plain)) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) hne32 hne33]; unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg hq])
      s.mem s.mem none ns.sig rfl rfl (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun _ h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega)⟩

private theorem stepMeta_fwdSig {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (dLr : Fin 2) (hpc : ns.mPC r = if dLr = 0 then 37 else 41) :
    let d := rankOf (nodeOf r) dLr
    let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        sig := Function.update ns.sig d (Function.update (ns.sig d) idx12 (ns.sig d idx12 + 1)) } s' := by
  intro d idx12
  have hlt : ns.mPC r < 42 := by fin_cases dLr <;> simp at hpc <;> omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdSig dLr := by fin_cases dLr <;> simp [metaStepKind, hpc]
  have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
  let b : Bump := ⟨.word (fwdSigCell d (localRankOf r)), .add, 1, .shmem .release⟩
  let m2 := bumpMem w s.mem b (ns.sig d idx12)
  have hm2 : ∀ q, m2.cell q = if q = fwdSigCell d (localRankOf r) then .of .nat (ns.sig d idx12 + 1) else s.mem.cell q := fun q => by
    by_cases hq : q = fwdSigCell d (localRankOf r)
    · subst hq; dsimp only [m2, bumpMem, b]; simp [SignalOp.apply, w.read_same]
    · rw [if_neg hq]; exact w.read_other _ _ _ _ hq
  have hne32 : ns.mPC r ≠ 32 := by fin_cases dLr <;> simp at hpc <;> omega
  have hne33 : ns.mPC r ≠ 33 := by fin_cases dLr <;> simp at hpc <;> omega
  refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by fin_cases dLr <;> simp at hpc <;> omega))
    (mkStep (metaCta r) (.bump b)) (by rw [metaNoIntraDropRelayStep_eq_metaFlagStep flags noIntraNegParams _ (by omega) hne32 hne33]; unfold metaFlagStep; rw [hmk]) s.mem m2 (some (.of .nat (ns.sig d idx12))) _ rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [fwdSigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv d idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
    (by simpa [mkStep, idleSeg, b] using (Fire.bump (l := fwdNoIntraBarDropRelayWaitLaunch 1 flags reach noIntraNegParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) b (ns.sig d idx12) (fun _ => by simp [Machine.count?, b, ← hsc, inv.memSig d idx12])))
    (fun r' d' => by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, fwdSigCell] at this)]; exact inv.memInSplits r' d')
    (by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inputCell, fwdSigCell] at this)]; exact inv.memInput0)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvSplitsCell, fwdSigCell] at this)]; exact inv.memRecvSplits03 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [relayCell, fwdSigCell] at this)]; exact inv.memRelay2 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvCell, fwdSigCell] at this)]; exact inv.memRecv3 h)
    (fun r' idx' => by
      rw [hm2]
      by_cases hEq : sigCellOf r' idx' = fwdSigCell d (localRankOf r)
      · rw [if_pos hEq]; rw [← hsc] at hEq; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; simp
      · rw [if_neg hEq]; by_cases hr' : r' = d
        · subst hr'; simp [Function.update_self, Function.update_of_ne (show idx' ≠ idx12 from fun h => hEq (by rw [h, hsc])), inv.memSig d idx']
        · simp [Function.update_of_ne hr', inv.memSig r' idx'])
    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; exact ⟨by simp [peBar], fun _ h => by simp [gridBar] at h, fun _ h => by simp [intraBar] at h, fun _ => by simp, fun _ => by simp⟩)
    (fun _ h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega)⟩


private theorem negInv_after_prologue (flags : FwdFlags) (initSig : Nat) (reach : ShmemReach) (w : CellWrites) :
    ∃ s, NegInv flags initSig reach w
      { NegState.init initSig with
        mPC := fun _ => 16
        pPC := fun _ => 2
        sig := fun _ _ => if flags.withC8Zero then 0 else initSig } s := by
  have inv0 := negInv_init flags initSig reach w
  -- C8 zero all 4 ranks (0 -> 12)
  obtain ⟨s1, inv1⟩ := stepMeta_c8ZeroAll inv0 0 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_c8ZeroAll inv1 1 (by simp [NegState.init])
  obtain ⟨s3, inv3⟩ := stepMeta_c8ZeroAll inv2 2 (by simp [NegState.init])
  obtain ⟨s4, inv4⟩ := stepMeta_c8ZeroAll inv3 3 (by simp [NegState.init])
  -- peOpenBump all 4 ranks (12 -> 13)
  obtain ⟨s5, inv5⟩ := stepMeta_peOpenBump inv4 0 (by simp)
  obtain ⟨s6, inv6⟩ := stepMeta_peOpenBump inv5 1 (by simp)
  obtain ⟨s7, inv7⟩ := stepMeta_peOpenBump inv6 2 (by simp)
  obtain ⟨s8, inv8⟩ := stepMeta_peOpenBump inv7 3 (by simp)
  -- peOpenWait all 4 ranks (13 -> 14)
  obtain ⟨s9, inv9⟩ := stepMeta_peOpenWait inv8 0 (by simp) (by intro _; simp [NegState.peBarCnt])
  obtain ⟨s10, inv10⟩ := stepMeta_peOpenWait inv9 1 (by simp) (by intro _; simp [NegState.peBarCnt])
  obtain ⟨s11, inv11⟩ := stepMeta_peOpenWait inv10 2 (by simp) (by intro _; simp [NegState.peBarCnt])
  obtain ⟨s12, inv12⟩ := stepMeta_peOpenWait inv11 3 (by simp) (by intro _; simp [NegState.peBarCnt])
  -- buildMetaGr1Bump + push gr1Bump + gr1Wait all 4 ranks (meta 14->16, push 0->2)
  obtain ⟨s13, inv13⟩ := stepMeta_buildGr1Bump inv12 0 (by simp)
  obtain ⟨s14, inv14⟩ := stepMeta_buildGr1Bump inv13 1 (by simp)
  obtain ⟨s15, inv15⟩ := stepMeta_buildGr1Bump inv14 2 (by simp)
  obtain ⟨s16, inv16⟩ := stepMeta_buildGr1Bump inv15 3 (by simp)
  obtain ⟨s17, inv17⟩ := stepPush_gr1Bump inv16 0 (by simp [NegState.init])
  obtain ⟨s18, inv18⟩ := stepPush_gr1Bump inv17 1 (by simp [NegState.init])
  obtain ⟨s19, inv19⟩ := stepPush_gr1Bump inv18 2 (by simp [NegState.init])
  obtain ⟨s20, inv20⟩ := stepPush_gr1Bump inv19 3 (by simp [NegState.init])
  obtain ⟨s21, inv21⟩ := stepMeta_gr1Wait inv20 0 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s22, inv22⟩ := stepMeta_gr1Wait inv21 1 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s23, inv23⟩ := stepMeta_gr1Wait inv22 2 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s24, inv24⟩ := stepMeta_gr1Wait inv23 3 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s25, inv25⟩ := stepPush_gr1Wait inv24 0 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s26, inv26⟩ := stepPush_gr1Wait inv25 1 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s27, inv27⟩ := stepPush_gr1Wait inv26 2 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s28, inv28⟩ := stepPush_gr1Wait inv27 3 (by simp) (by simp [NegState.gridBarCnt])
  refine ⟨s28, ?_⟩
  convert inv28 using 1
  dsimp only [NegState.init]
  congr 1
  · ext r'; fin_cases r' <;> simp [Function.update_apply]
  · ext r'; fin_cases r' <;> simp [Function.update_apply]
  · ext r' idx'; cases hc : flags.withC8Zero <;> (fin_cases r' <;> simp [Function.update_apply, hc])


private theorem negInv_after_allMeta (flags : FwdFlags) (reach : ShmemReach) (w : CellWrites)
    (hc8 : flags.withC8Zero = true) :
    ∃ s, NegInv flags 0 reach w
      { NegState.init 0 with
        mPC := fun _ => 24
        pPC := fun _ => 2
        metaDeliv := fun _ _ _ => true
        sig := fun _ idx => if idx.val < 8 then 1 else 0 } s := by
  obtain ⟨s0, inv0⟩ := negInv_after_prologue flags 0 reach w
  obtain ⟨s1, inv1⟩ := stepMeta_allMetaPutsDeliver inv0 0 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_allMetaPutsDeliver inv1 1 (by simp)
  obtain ⟨s3, inv3⟩ := stepMeta_allMetaPutsDeliver inv2 2 (by simp)
  obtain ⟨s4, inv4⟩ := stepMeta_allMetaPutsDeliver inv3 3 (by simp)
  refine ⟨s4, ?_⟩
  convert inv4 using 1
  dsimp only [NegState.init]
  congr 1
  · ext r'; fin_cases r' <;> simp [Function.update_apply]
  · ext d' idx'; fin_cases idx' <;> simp [hc8]
  · ext s' d' k'; fin_cases s' <;> simp

/-! ## 4. Negative 1 — Hop-1 C2 reverted (`withHop1Quiet = false`, pinned L222–226 / repaired L241) -/


/-- **Must-Fail Control on `fwdNoIntraBarLaunch` (`fwdNoIntraBarDropRelayWaitLaunch`, arbitrary
`reach : ShmemReach` and arbitrary `w : CellWrites`):**
Starting from `fwdNoIntraBarLaunch` with ALL repairs enabled (`flags = .repaired`, including Hop-1
and Hop-2 `quiet`, `.shmem` waits, C8 zeroing, and opening PE barrier) and dropping ONLY `metaCta`'s
C4 relay-signal waits (`computeOutRelayWait0` and `relayWait1`):
1. reaches a prefix `mid` where `dataPut 0 noIntraNegParams 0 3` is still `InFlight` with stale
   `relayCell 2 0 = noIntraBf16Cell 7` (`≠ noIntraBf16Cell 9 = inputCell 0 0`) while relay `metaCta 2`
   has already initiated Hop-2 `fwdPut 0 noIntraNegParams 0 3`;
2. delivering `dataPut 0 3` at `i` and `fwdPut 0 3` at `i + 1` yields a concrete reachable signed
   `DataRace` on `noIntraNegParams.relayDataCell 0 0 3 0`, refuting `DRF`, `Safe`, and `ImplementsAll`
   (establishing that the own-rank C4 relay-signal wait — which replaces `intraBar` on the forwarding
   path — is load-bearing!). -/
theorem fwdNoIntraBarDropRelay_stale_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w)
        ((fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w).initial noIntraNegInit) sched mid ∧
      InFlight mid.trace (noIntraNegParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (noIntraNegParams.relayDataCell 0 0 3 0) = noIntraBf16Cell 7 ∧
      noIntraNegInit.cell (noIntraNegParams.sendDataCell 0 3 0) = noIntraBf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 noIntraNegParams 0 3) ∧
    (∃ sched final,
      Run (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w)
        ((fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w).initial noIntraNegInit) sched final ∧
      DataRace (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w) final.history) ∧
    ¬ DRF (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w) noIntraNegInit ∧
    ¬ Safe (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w) noIntraNegInit ∧
    ¬ ImplementsAll (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) := by
  let l := fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w
  obtain ⟨s0, inv0⟩ := negInv_after_allMeta .repaired reach w rfl
  -- pushCta 0: steps 2..8, initiating dataPut 0 3 and leaving it IN FLIGHT!
  obtain ⟨s1, inv1⟩ := stepPush_emptyData inv0 0 0 0 rfl (by simp [rankOf])
  obtain ⟨s2, inv2⟩ := stepPush_emptyData inv1 0 0 1 (by simp) (by simp [rankOf])
  obtain ⟨s3, inv3⟩ := stepPush_fence inv2 0 0 (by simp)
  obtain ⟨s4, inv4⟩ := stepPush_hop1Quiet inv3 0 0 (by simp) (by intro _; simp [NegState.init])
  obtain ⟨s5, inv5⟩ := stepPush_relaySig inv4 0 0 (by simp)
  obtain ⟨s6, inv6⟩ := stepPush_emptyData inv5 0 1 0 (by simp) (by simp [rankOf])
  obtain ⟨s7, inv7⟩ := stepPush_data03 inv6 (by simp) rfl rfl
  -- metaCta 2: steps 24..31 (metaWait), 32 (computeOutMetaSeg + NO relayWait0), 33 (NO relayWait1),
  -- 34..35 (empty fwdPut), 36 (fwdQuiet 0), 37 (fwdSig 0), 38 (fwdPut 0 3 while dataPut 0 3 is InFlight!)
  obtain ⟨s8, inv8⟩ := stepMeta_allMetaWaits inv7 2 24 rfl rfl (fun src kk => by
    have hlt : src.val * 2 + kk.val < 8 := by have := src.isLt; have := kk.isLt; omega
    simp [hlt, nodeOf, relayOf, localRankOf, rankOf])
  obtain ⟨s9, inv9⟩ := stepMeta_computeOutNoRelayWait0 inv8 2 (by simp) (fun _ => ⟨rfl, rfl⟩)
  obtain ⟨s10, inv10⟩ := stepMeta_noRelayWait1 inv9 2 (by simp)
  obtain ⟨s11, inv11⟩ := stepMeta_emptyFwd inv10 2 0 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s12, inv12⟩ := stepMeta_emptyFwd inv11 2 1 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s13, inv13⟩ := stepMeta_fwdQuiet inv12 2 0 (by simp) (by intro _; simp [NegState.init])
  obtain ⟨s14, inv14⟩ := stepMeta_fwdSig inv13 2 0 (by simp)
  obtain ⟨mid, invMid⟩ := stepMeta_fwd03 inv14 (by simp) rfl rfl
  -- Witness 1: stale InFlight relayCell 2 0 while fwdPut 0 3 is pending!
  obtain ⟨schedMid, runMid⟩ := invMid.reachCfg
  obtain ⟨oD, hoD, _, htrD, _⟩ := invMid.hasData03 rfl rfl
  obtain ⟨oF, hoF, _, htrF, _⟩ := invMid.hasFwd03 rfl rfl
  have hInFlight : InFlight mid.trace (noIntraNegParams.relayDataCell 0 0 3 0) :=
    inFlight_of_mem_pending runMid hoD (by rw [htrD, noIntraNegParams_dataPut_0_3, noIntraNegParams_relayDataCell_0_3]; simp)
  have hStale : mid.mem.cell (noIntraNegParams.relayDataCell 0 0 3 0) = noIntraBf16Cell 7 := by
    rw [noIntraNegParams_relayDataCell_0_3]; exact invMid.memRelay2 rfl
  have hSrc : noIntraNegInit.cell (noIntraNegParams.sendDataCell 0 3 0) = noIntraBf16Cell 9 := by
    rw [noIntraNegParams_sendDataCell_0_3]; simp [noIntraNegInit, noIntraNegInitWithSig, inputCell]
  -- Witness 2: deliver dataPut 0 3 at i, then deliver fwdPut 0 3 at i + 1 -> adjacent DataRace!
  obtain ⟨sD, stD, invD, hhistD⟩ := deliverData03 invMid rfl rfl
  obtain ⟨oF', hoF', hownF', htrF', hvalsF'⟩ := invD.hasFwd03 rfl rfl
  obtain ⟨preF, postF, hpendF⟩ := List.append_of_mem hoF'
  let bF : Bump := ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩
  have hcompF : oF'.transfer.completion = some bF := by rw [htrF', noIntraNegParams_fwdPut_0_3]
  let oldF := Counter.value l.initialCount sD.trace bF.counter
  have hstepF := step.deliver (l := l) (s := sD) (old := oldF) hpendF hcompF
    (fun _ => rfl)
    (fun prior hpr hfb => by
      have := negInv_no_blocking invD prior (by rw [hpendF]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
      exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [bF] at hq)
    (by
      intro _ q _ hacc; rw [hownF']; rw [htrF', noIntraNegParams_fwdPut_0_3] at hacc
      simp [Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact ⟨trivial, Or.inr (by simp [l, fwdNoIntraBarDropRelayWaitLaunch, recvCell, isSymm])⟩
      · exact ⟨trivial, Or.inl rfl⟩)
    (by
      intro _ q _ hacc other hoth hmem
      have hothIn : other ∈ sD.pending := by rw [hpendF]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
      have huniq := invD.uniqFwd03 preF oF' postF hpendF htrF' other hoth
      rw [htrF', noIntraNegParams_fwdPut_0_3] at hacc; simp [Event.accesses, Bump.accesses] at hacc
      rcases invD.pendAll other hothIn with ⟨_, _, _, _, hdF⟩ | ⟨_, htr', _⟩ | ⟨_, _, _, htr', _⟩ | ⟨_, _, _, htr', _⟩
      · simp at hdF
      · exact huniq htr'
      · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvSplitsCell, recvCell, relayCell] at h1
      · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvOffsetsCell, recvCell, relayCell] at h1)
  obtain ⟨schedD, runD⟩ := invD.reachCfg
  let final : Config Nat :=
    { sD with
      mem := deliverMemory w sD.toMachine oF' bF oldF
      pending := preF ++ postF
      history := sD.history ++ [.delivered oF'.owner oF'.transfer oF'.start] }
  have hrunFin : Run l (l.initial noIntraNegInit) (schedD ++ [.delivery oF'.start]) final :=
    run_append runD (.cons hstepF (.nil _))
  have hRace : DataRace l final.history := by
    let idx := mid.history.length
    have hfinHist : final.history = mid.history ++ [.delivered (pushCta 0) (dataPut 0 noIntraNegParams 0 3) stD, .delivered (metaCta 2) (fwdPut 0 noIntraNegParams 0 3) oF'.start] := by
      simp [final, hhistD, hownF', htrF']
    have hi : final.history[idx]? = some (.delivered (pushCta 0) (dataPut 0 noIntraNegParams 0 3) stD) := by
      rw [hfinHist, List.getElem?_append_right (le_refl _)]; simp [idx]
    have hj : final.history[idx + 1]? = some (.delivered (metaCta 2) (fwdPut 0 noIntraNegParams 0 3) oF'.start) := by
      rw [hfinHist, List.getElem?_append_right (by omega)]; simp [idx]
    refine ⟨idx, idx + 1, _, _, relayCell 2 0, .store, .load, .plain, .plain, Nat.lt_succ_self _, hi, hj, ?_, ?_, ?_, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, noIntraNegParams_dataPut_0_3]
    · simp [Occurrence.access, Event.accesses, noIntraNegParams_fwdPut_0_3]
    · simp [AccessKind.writes]
    · intro h; simp [Mode.AtomicFor] at h
    · exact not_hb_delivered_to_delivered hi hj
  have hNotDrf : ¬ DRF l noIntraNegInit := fun h => h _ _ hrunFin hRace
  exact ⟨⟨schedMid, mid, runMid, hInFlight, hStale, hSrc, ⟨oF, hoF, htrF⟩⟩,
    ⟨_, final, hrunFin, hRace⟩, hNotDrf, fun h => hNotDrf h.2.1, fun h => hNotDrf h.1.2.1⟩

/-- Concrete reachable `DataRace` on `fwdNoIntraBarDropRelayWaitLaunch` (arbitrary `reach`). -/
theorem fwdNoIntraBarDropRelay_race (reach : ShmemReach) (w : CellWrites) :
    ∃ sched final,
      Run (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w)
        ((fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w).initial noIntraNegInit) sched final ∧
      DataRace (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w) final.history :=
  (fwdNoIntraBarDropRelay_stale_and_race reach w).2.1

/-- `¬ DRF` on `fwdNoIntraBarDropRelayWaitLaunch` (arbitrary `reach`). -/
theorem fwdNoIntraBarDropRelay_not_drf (reach : ShmemReach) (w : CellWrites) :
    ¬ DRF (fwdNoIntraBarDropRelayWaitLaunch 1 .repaired reach noIntraNegParams w) noIntraNegInit :=
  (fwdNoIntraBarDropRelay_stale_and_race reach w).2.2.1

/-! ## 12. Axiom and trust-assumption verification on all headline theorems -/

#axiomsClean noIntraBar_kinds_eq_filter
#axiomsClean noIntraBar_plan_eq_filter
#axiomsClean noIntraBar_multiPlan_eq_filter
#axiomsClean fwdNoIntraBar_sound
#axiomsClean multiForwardingNoIntraBar_sound
#axiomsClean forwardingNoIntraBar_sound
#axiomsClean fwdNoIntraBarDropRelay_sound
#axiomsClean fwdNoIntraBar_c8_zeroing_shmem_only
#axiomsClean fwdNoIntraBar_c8_prior_access_hb_next_zero
#axiomsClean fwdNoIntraBar_c8_zero_before_peer_write
#axiomsClean fwdNoIntraBar_p8_complete
#axiomsClean forwardingNoIntraBar_p8_complete
#axiomsClean fwdNoIntraBar_drf
#axiomsClean forwardingNoIntraBar_drf
#axiomsClean fwdNoIntraBar_no_fault
#axiomsClean fwdNoIntraBar_safe
#axiomsClean forwardingNoIntraBar_no_fault
#axiomsClean forwardingNoIntraBar_safe
#axiomsClean fwdNoIntraBar_can_complete
#axiomsClean fwdNoIntraBar_completes
#axiomsClean forwardingNoIntraBar_can_complete
#axiomsClean forwardingNoIntraBar_completes
#axiomsClean fwdNoIntraBar_post
#axiomsClean fwdNoIntraBar_implements_all
#axiomsClean forwardingNoIntraBar_post
#axiomsClean forwardingNoIntraBar_implements_all
#axiomsClean fwdNoIntraBar_sequential_two_launch_reuse
#axiomsClean fwdNoIntraBarDropRelay_stale_and_race
#axiomsClean fwdNoIntraBarDropRelay_race
#axiomsClean fwdNoIntraBarDropRelay_not_drf

#print_trust_assumptions noIntraBar_kinds_eq_filter
#print_trust_assumptions noIntraBar_plan_eq_filter
#print_trust_assumptions noIntraBar_multiPlan_eq_filter
#print_trust_assumptions fwdNoIntraBar_sound
#print_trust_assumptions multiForwardingNoIntraBar_sound
#print_trust_assumptions forwardingNoIntraBar_sound
#print_trust_assumptions fwdNoIntraBarDropRelay_sound
#print_trust_assumptions fwdNoIntraBar_c8_zeroing_shmem_only
#print_trust_assumptions fwdNoIntraBar_c8_prior_access_hb_next_zero
#print_trust_assumptions fwdNoIntraBar_c8_zero_before_peer_write
#print_trust_assumptions fwdNoIntraBar_p8_complete
#print_trust_assumptions forwardingNoIntraBar_p8_complete
#print_trust_assumptions fwdNoIntraBar_drf
#print_trust_assumptions forwardingNoIntraBar_drf
#print_trust_assumptions fwdNoIntraBar_no_fault
#print_trust_assumptions fwdNoIntraBar_safe
#print_trust_assumptions forwardingNoIntraBar_no_fault
#print_trust_assumptions forwardingNoIntraBar_safe
#print_trust_assumptions fwdNoIntraBar_can_complete
#print_trust_assumptions fwdNoIntraBar_completes
#print_trust_assumptions forwardingNoIntraBar_can_complete
#print_trust_assumptions forwardingNoIntraBar_completes
#print_trust_assumptions fwdNoIntraBar_post
#print_trust_assumptions fwdNoIntraBar_implements_all
#print_trust_assumptions forwardingNoIntraBar_post
#print_trust_assumptions forwardingNoIntraBar_implements_all
#print_trust_assumptions fwdNoIntraBar_sequential_two_launch_reuse
#print_trust_assumptions fwdNoIntraBarDropRelay_stale_and_race
#print_trust_assumptions fwdNoIntraBarDropRelay_race
#print_trust_assumptions fwdNoIntraBarDropRelay_not_drf

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
