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
3. **Positive theorems instantiating the shared `wb`-parameterized core (`ForwardingBase`,
   `ForwardingInv`, `ForwardingHB`, `ForwardingSafety`) at `wb = false` with the exact same
   premises as `ForwardingModel` (`K` launches, arbitrary `reach : ShmemReach`, including headline
   `reach = .ownRank`; one machine-checked proof shared by the 59-step and 61-step launches,
   meeting `#1506`'s "not a textual argument" requirement without duplicating the proof body):**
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

/-! ## 2–10. Shared Core Instantiation (`wb = false`, 59 meta steps/round, zero `intraBar`) -/

private theorem metaNoIntraPlan_eq_core (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    metaNoIntraPlan K flags p r = Core.metaPlanAt false false K flags p r := by
  unfold metaNoIntraPlan Core.metaPlanAt metaNoIntraStep Core.metaStepAt
  simp only [Core.metaSteps_false, Bool.false_eq_true, ↓reduceIte, embedNoIntra, Core.metaEmbed]

private theorem metaNoIntraDropRelayPlan_eq_core (K : Nat) (flags : FwdFlags) (p : Params) (r : Fin 4) :
    metaNoIntraDropRelayPlan K flags p r = Core.metaPlanAt false true K flags p r := by
  unfold metaNoIntraDropRelayPlan Core.metaPlanAt
  simp only [Core.metaSteps_false]
  congr 1

private theorem planNoIntraOf_eq_core (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) :
    planNoIntraOf K flags p a = Core.planOfAt false false K flags p a := by
  unfold planNoIntraOf Core.planOfAt
  cases agentRole a with
  | none => rfl
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    cases isMeta with
    | true => exact metaNoIntraPlan_eq_core K flags p r
    | false => rfl

private theorem planNoIntraDropRelayOf_eq_core (K : Nat) (flags : FwdFlags) (p : Params) (a : Agent) :
    planNoIntraDropRelayOf K flags p a = Core.planOfAt false true K flags p a := by
  unfold planNoIntraDropRelayOf Core.planOfAt
  cases agentRole a with
  | none => rfl
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    cases isMeta with
    | true => exact metaNoIntraDropRelayPlan_eq_core K flags p r
    | false => rfl

private theorem fwdNoIntraBarRoster_eq_core : fwdNoIntraBarRoster = Core.fwdRosterAt false := rfl

private theorem fwdNoIntraBarLaunch_isFwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    Core.IsFwdLaunch false false K flags reach p w (fwdNoIntraBarLaunch K flags reach p w) where
  program_eq := by
    funext a
    simp only [fwdNoIntraBarLaunch, planNoIntraOf_eq_core]
    rfl
  start_eq := rfl
  symm_eq := rfl
  reach_eq := rfl
  gridRank_eq := rfl
  abstractInitial_eq := rfl
  roster_eq := fwdNoIntraBarRoster_eq_core
  cells_eq := rfl

private theorem fwdNoIntraBarDropRelay_isFwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    Core.IsFwdLaunch false true K flags reach p w (fwdNoIntraBarDropRelayWaitLaunch K flags reach p w) where
  program_eq := by
    funext a
    simp only [fwdNoIntraBarDropRelayWaitLaunch, planNoIntraDropRelayOf_eq_core]
    rfl
  start_eq := rfl
  symm_eq := rfl
  reach_eq := rfl
  gridRank_eq := rfl
  abstractInitial_eq := rfl
  roster_eq := fwdNoIntraBarRoster_eq_core
  cells_eq := rfl

/-! ### Backward-compatible 59-step definitions (aliased to shared `ForwardingModel.Core`) -/

abbrev PlanPosInvNoIntra (dropRelay : Bool) (K : Nat) (flags : FwdFlags) (p : Params) (s : Config Nat) : Prop :=
  Core.PlanPosInvAt false dropRelay K flags p s

abbrev metaPeArr59 (withOpen : Bool) (k : Nat) : Nat := Core.metaPeArrAt false withOpen k

abbrev metaGridArr59 (k : Nat) : Nat := Core.metaGridArrAt false k

abbrev txInitStep59 : TxTag → Nat := Core.txInitStepAt false

abbrev tagInit59 (g : Ghost) (tag : TxTag) : Bool := Core.tagInitAt false g tag

abbrev tagInitIdx59 (g : Ghost) (tag : TxTag) : Nat := Core.tagInitIdxAt false g tag

abbrev peBarCount59 (g : Ghost) : Nat := Core.peBarCountAt false g

abbrev gridBarCount59 (g : Ghost) (r : Fin 4) : Nat := Core.gridBarCountAt false g r

abbrev sigZeroCnt59 (em : Nat) (idx : Fin 12) : Nat := Core.sigZeroCntAt false em idx

abbrev fwdBumpCnt59 (em : Nat) (dLr : Fin 2) : Nat := Core.fwdBumpCntAt false em dLr

abbrev sigWriteCnt59 (g : Ghost) (r : Fin 4) (idx : Fin 12) : Nat := Core.sigWriteCntAt false g r idx

/-! ### Unconditional `SoundLaunch` -/

theorem fwdNoIntraBar_sound (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (fwdNoIntraBarLaunch K flags reach p w) :=
  Core.fwdLaunchAt_sound false false K flags reach p w (fwdNoIntraBarLaunch_isFwdLaunch K flags reach p w)

theorem multiForwardingNoIntraBar_sound (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (multiForwardingNoIntraBarLaunch K reach p w) :=
  fwdNoIntraBar_sound K .repaired reach p w

theorem forwardingNoIntraBar_sound (reach : ShmemReach) (p : Params) (w : CellWrites) :
    SoundLaunch (forwardingNoIntraBarLaunch reach p w) :=
  fwdNoIntraBar_sound 1 .repaired reach p w

theorem fwdNoIntraBarDropRelay_sound (K : Nat) (flags : FwdFlags) (reach : ShmemReach)
    (p : Params) (w : CellWrites) :
    SoundLaunch (fwdNoIntraBarDropRelayWaitLaunch K flags reach p w) :=
  Core.fwdLaunchAt_sound false true K flags reach p w (fwdNoIntraBarDropRelay_isFwdLaunch K flags reach p w)

/-! ### C8 Signal Reuse, P8 Agreement & Zero-`CountingEdge` DRF -/

theorem fwdNoIntraBar_c8_zeroing_shmem_only (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    (∀ (r : Fin 4) (l : Nat) (idx : Fin 12),
      (metaNoIntraRepStep p r l ⟨idx.val, by have := idx.isLt; omega⟩).emit.event =
        .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩) ∧
    (∀ sched final, Run (multiForwardingNoIntraBarLaunch K reach p w)
        ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final →
      ∀ (i : Nat) (x : Occurrence), final.history[i]? = some x → ∀ r idx k m,
        x.access (sigCellOf r idx) k m → ∃ o, m = .shmem o) := by
  have h := Core.fwdAt_c8_zeroing_shmem_only false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit
  refine ⟨fun r l idx => ?_, h.2⟩
  simpa [metaNoIntraRepStep, metaNoIntraStep, embedNoIntra, Core.metaRepStepAt, Core.metaStepAt, Core.metaEmbed, Core.metaSteps_false] using h.1 r l idx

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
    HB (multiForwardingNoIntraBarLaunch K reach p w) final.history (sigCellOf r idx) i j :=
  Core.fwdAt_c8_prior_access_hb_next_zero false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w)
    hfits hinit run hlt hi hj haccI hzeroJ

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
      ⟨metaCta r, .bump ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩, .noValue⟩) :=
  Core.fwdAt_c8_zero_before_peer_write false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w)
    hfits hinit run hj haccJ hwr hnotZero

theorem fwdNoIntraBar_p8_complete (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree (K - 1) p final.mem ∧ OffsetsAgree (K - 1) p final.mem :=
  Core.fwdAt_p8_complete false K hK reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w)
    hfits hinit run hcomp

theorem forwardingNoIntraBar_p8_complete (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (forwardingNoIntraBarLaunch reach p w) ((forwardingNoIntraBarLaunch reach p w).initial init) sched final)
    (hcomp : Complete final) :
    CountsAgree 0 p final.mem ∧ OffsetsAgree 0 p final.mem :=
  fwdNoIntraBar_p8_complete 1 Nat.zero_lt_one reach p w hfits hinit run hcomp

theorem fwdNoIntraBar_drf (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (multiForwardingNoIntraBarLaunch K reach p w) init :=
  Core.fwdAt_drf false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwardingNoIntraBar_drf (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    DRF (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_drf 1 reach p w hfits hinit

/-! ### Fault Freedom, Safety, and Liveness -/

theorem fwdNoIntraBar_no_fault (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final →
      ¬ Fault (multiForwardingNoIntraBarLaunch K reach p w) final :=
  Core.fwdAt_no_fault false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem fwdNoIntraBar_safe (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (multiForwardingNoIntraBarLaunch K reach p w) init :=
  Core.fwdAt_safe false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwardingNoIntraBar_no_fault (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ∀ sched final, Run (forwardingNoIntraBarLaunch reach p w) ((forwardingNoIntraBarLaunch reach p w).initial init) sched final →
      ¬ Fault (forwardingNoIntraBarLaunch reach p w) final :=
  fwdNoIntraBar_no_fault 1 reach p w hfits hinit

theorem forwardingNoIntraBar_safe (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Safe (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_safe 1 reach p w hfits hinit

theorem fwdNoIntraBar_can_complete (K : Nat) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (multiForwardingNoIntraBarLaunch K reach p w) init :=
  Core.fwdAt_can_complete_from_every_prefix false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem fwdNoIntraBar_completes (K : Nat) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (multiForwardingNoIntraBarLaunch K reach p w) init :=
  Core.fwdAt_completes false K reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

theorem forwardingNoIntraBar_can_complete (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    CanCompleteFromEveryPrefix (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_can_complete 1 reach p w hfits hinit

theorem forwardingNoIntraBar_completes (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    Completes (forwardingNoIntraBarLaunch reach p w) init :=
  fwdNoIntraBar_completes 1 reach p w hfits hinit

/-! ### Full Postcondition, `ImplementsAll`, and Sequential 2-Launch Physical Reuse -/

theorem fwdNoIntraBar_post (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init)
    {sched : Schedule} {final : Config Nat}
    (run : Run (multiForwardingNoIntraBarLaunch K reach p w)
      ((multiForwardingNoIntraBarLaunch K reach p w).initial init) sched final)
    (hcomp : Complete final) :
    Postcondition K p init final :=
  Core.fwdAt_post false K hK reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit run hcomp

theorem fwdNoIntraBar_implements_all (K : Nat) (hK : 0 < K) (reach : ShmemReach) (p : Params)
    (w : CellWrites) (hfits : p.FitsRelay) {init : DistState} (hinit : ValidInit p init) :
    ImplementsAll (multiForwardingNoIntraBarLaunch K reach p w) init (Postcondition K p init) :=
  Core.fwdAt_implements_all false K hK reach p w (fwdNoIntraBarLaunch_isFwdLaunch K .repaired reach p w) hfits hinit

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
    ImplementsAll (forwardingNoIntraBarLaunch reach p w) f₀.mem (Postcondition 1 p init₀) :=
  Core.fwdAt_sequential_two_launch_reuse false reach p w (fwdNoIntraBarLaunch_isFwdLaunch 1 .repaired reach p w)
    hfits hinit₀ run₀ hcomp₀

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
  have hbal := Core.trace_pending_balance run o.transfer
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
  exact ⟨cs ++ [c], Core.run_append r (.cons hst (.nil _))⟩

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
  obtain ⟨o, ho, hq⟩ := Core.inFlight_implies_mem_pending run hif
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
  obtain ⟨o, ho, hq⟩ := Core.inFlight_implies_mem_pending run hif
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
    Core.run_append runD (.cons hstepF (.nil _))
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
