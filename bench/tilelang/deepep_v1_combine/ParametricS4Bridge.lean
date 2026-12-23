import bench.tilelang.deepep_v1_combine.NotifyCombineContract
import bench.tilelang.deepep_v1_combine.ParametricS4

/-! # DeepEP v1 K27 → K28: `AfterNotifyCombineState` discharges `AfterNotifyS4` (`#2610`)

UNSIGNED. New statements only; no existing statement changes.

`#2640` (`NotifyCombineContract.lean`) proves that repaired K27 ends in
`AfterNotifyCombineState n T R σ`. The K28 S4 theorems of `#2670` (`ParametricS4.lean`) assume
`AfterNotifyS4 n T R σ₀`. Both predicates constrain the same memory cells:

- `channel_head_idx` / `channel_tail_idx`: K27 names the cell on rank `dst` at offset `src` as
  `headAddr src dst` / `tailAddr src dst`; K28 names the same cell `channelHead dst src` /
  `channelTail dst src`. So `channelHead s d = headAddr d s` and `channelTail s d = tailAddr d s`
  hold by `rfl` (index order swapped, same `Addr`).
- `send_head`: the two `sendHeadAddr` definitions have the same body, and the two `k27SendHead`
  values agree by `#2640`'s `k27SendHead_eq_parametric`.

The correspondence of parameters is the identity (`numRanks = n`, `numTokens = T`, the same `R`
and the same state). No extra premise is needed in this direction. `AfterNotifyCombineState`
additionally fixes `σ.numRanks = n`; that conjunct is dropped. The converse holds exactly under
`σ.numRanks = n` (`afterNotifyCombineState_of_afterNotifyS4`).

Main results:
- `afterNotifyS4_of_afterNotifyCombineState` (the bridge) and its converse;
- the seven K28 S4 theorems that take `AfterNotifyS4` (`drf`, `noFault`, `safe`,
  `canCompleteFromEveryPrefix`, `completes`, `implementsAll`, `s4_run_simulates_parametric`) and
  the `relaxedHead_not_drf` control, restated with `AfterNotifyCombineState` in its place;
- `s4_premises_satisfiable_combineState`: the new premise set is satisfiable for every
  `n, T, cap, R, back`;
- `k25_then_repairedK27_afterNotifyS4`: completed race-free K25/K26 and repaired K27 runs exist
  from any `σ₀` with `σ₀.numRanks = n` whose final memory satisfies `AfterNotifyS4`.

Not covered: `RowLayoutS4` and `StartS4` remain premises. This module does not show that the
K27 final memory also satisfies them, and it does not compose the K27 and K28 launches into one
run (`#2662`). -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Bridge

open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
open VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract
  (AfterNotifyCombineState k27SendHead_eq_parametric repairedK27Launch repairedK27Variant
    k25_then_repairedK27_completes_to_afterNotify)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract (k25SendHeadLaunch)

/-- **Bridge (`#2610`).** K27's post-state predicate implies K28's S4 premise, with the same
`n`, `T`, `R` and state. The head/tail cells match with the index order swapped. -/
theorem afterNotifyS4_of_afterNotifyCombineState {n T : Nat} {R : MoERouting n T}
    {σ : DistState} (h : AfterNotifyCombineState n T R σ) : AfterNotifyS4 n T R σ where
  head s d := (h.2.1 d s).1
  tail s d := (h.2.1 d s).2
  sendHead s t d :=
    (h.2.2 s t d).trans (congrArg (VeriTile.Triton.MemCell.of .int) (k27SendHead_eq_parametric R s t d))

/-- Converse: `AfterNotifyS4` plus `σ.numRanks = n` gives `AfterNotifyCombineState`. -/
theorem afterNotifyCombineState_of_afterNotifyS4 {n T : Nat} {R : MoERouting n T}
    {σ : DistState} (h : AfterNotifyS4 n T R σ) (hnum : σ.numRanks = n) :
    AfterNotifyCombineState n T R σ :=
  ⟨hnum, fun s d => ⟨h.head d s, h.tail d s⟩,
   fun s t d => (h.sendHead s t d).trans
     (congrArg (VeriTile.Triton.MemCell.of .int) (k27SendHead_eq_parametric R s t d).symm)⟩

/-! ## K28 S4 theorems with `AfterNotifyCombineState` in place of `AfterNotifyS4` -/

section Corollaries

variable (n T cap : Nat) (hcap : 0 < cap) (R : MoERouting n T) (off : Fin n → Fin n → Nat)
  (back : Fin n → RankTensor n (Fin T × Unit)) (σ₀ : DistState)

theorem parametricCombineS4_drf_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) :
    DRF (parametricCombineS4Launch n T cap hcap R off) σ₀ :=
  parametricCombineS4_drf n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST

theorem parametricCombineS4_noFault_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) :
    ∀ sched f, Run (parametricCombineS4Launch n T cap hcap R off)
      ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) sched f →
      ¬ Fault (parametricCombineS4Launch n T cap hcap R off) f :=
  parametricCombineS4_noFault n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST

theorem parametricCombineS4_safe_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) :
    Safe (parametricCombineS4Launch n T cap hcap R off) σ₀ :=
  parametricCombineS4_safe n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST

theorem parametricCombineS4_canCompleteFromEveryPrefix_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) :
    CanCompleteFromEveryPrefix (parametricCombineS4Launch n T cap hcap R off) σ₀ :=
  parametricCombineS4_canCompleteFromEveryPrefix n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST

theorem parametricCombineS4_completes_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) :
    Completes (parametricCombineS4Launch n T cap hcap R off) σ₀ :=
  parametricCombineS4_completes n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST

theorem parametricCombineS4_implementsAll_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) :
    ImplementsAll (parametricCombineS4Launch n T cap hcap R off) σ₀
      (fun f =>
        (∀ order : Fin n → Fin T → ReduceOrder (Fin n),
          (∀ s t, (order s t).CoversOn (R.dest s t)) →
          ∀ s t, combineOfS4State n T f.mem s (t, ()) = moeCombine order back s (t, ())) ∧
        ∀ s d : Fin n, readNatCell (f.mem.cell (channelTail s.val d.val)) = count R s d) :=
  parametricCombineS4_implementsAll n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST

theorem s4_run_simulates_parametric_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) {sched : Schedule} {f : Config S4PC}
    (hrun : Run (parametricCombineS4Launch n T cap hcap R off)
      ((parametricCombineS4Launch n T cap hcap R off).initial σ₀) sched f) :
    Parametric.Reachable R cap hcap off
      (toProtocolState cap R ((parametricCombineS4Launch n T cap hcap R off).initial σ₀))
      (toProtocolState cap R f) :=
  s4_run_simulates_parametric n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST hrun

theorem parametricCombineS4_relaxedHead_not_drf_of_combineState
    (hAN : AfterNotifyCombineState n T R σ₀) (hRL : RowLayoutS4 n T R off back σ₀)
    (hST : StartS4 n σ₀) (s₀ d₀ : Fin n) (hreuse : cap < count R s₀ d₀) :
    ¬ DRF (parametricCombineS4LaunchWith n T cap hcap R off Bool.true Bool.true) σ₀ :=
  parametricCombineS4_relaxedHead_not_drf n T cap hcap R off back σ₀
    (afterNotifyS4_of_afterNotifyCombineState hAN) hRL hST s₀ d₀ hreuse

end Corollaries

/-! ## Non-vacuity -/

/-- The premise set `AfterNotifyCombineState`, `RowLayoutS4`, `StartS4` is satisfiable for every
`n, T, cap, R, back`: the `s4_premises_satisfiable` state with `numRanks` set to `n` (the three
K28 premises read only `cell`). -/
theorem s4_premises_satisfiable_combineState (n T cap : Nat) (R : MoERouting n T)
    (back : Fin n → RankTensor n (Fin T × Unit)) :
    ∃ (off : Fin n → Fin n → Nat) (σ₀ : DistState),
      AfterNotifyCombineState n T R σ₀ ∧ RowLayoutS4 n T R off back σ₀ ∧ StartS4 n σ₀ := by
  obtain ⟨off, σ₀, hAN, hRL, hST⟩ := s4_premises_satisfiable n T cap R back
  exact ⟨off, { σ₀ with numRanks := n },
    afterNotifyCombineState_of_afterNotifyS4 (σ := { σ₀ with numRanks := n })
      ⟨hAN.head, hAN.tail, hAN.sendHead⟩ rfl,
    hRL, ⟨hST.sharedTail, hST.warpHead⟩⟩

/-- From any `σ₀` with `σ₀.numRanks = n` there are completed race-free runs of K25/K26
`send_head` and repaired K27 whose final memory satisfies K28's `AfterNotifyS4`. -/
theorem k25_then_repairedK27_afterNotifyS4 (n T : Nat) (R : MoERouting n T) (σ₀ : DistState)
    (hnum : σ₀.numRanks = n) :
    ∃ sched₁ f₁ sched₂ f₂,
      Run (k25SendHeadLaunch n T R) ((k25SendHeadLaunch n T R).initial σ₀) sched₁ f₁ ∧
      Complete f₁ ∧ ¬ DataRace (k25SendHeadLaunch n T R) f₁.history ∧
      Run (repairedK27Launch n T repairedK27Variant)
        ((repairedK27Launch n T repairedK27Variant).initial f₁.mem) sched₂ f₂ ∧
      Complete f₂ ∧ ¬ DataRace (repairedK27Launch n T repairedK27Variant) f₂.history ∧
      AfterNotifyS4 n T R f₂.mem := by
  obtain ⟨sched₁, f₁, sched₂, f₂, run₁, hcomp₁, hdrf₁, run₂, hcomp₂, hdrf₂, hstate, -⟩ :=
    k25_then_repairedK27_completes_to_afterNotify n T R σ₀ hnum
  exact ⟨sched₁, f₁, sched₂, f₂, run₁, hcomp₁, hdrf₁, run₂, hcomp₂, hdrf₂,
    afterNotifyS4_of_afterNotifyCombineState hstate⟩

/-! ## Statement & trust-assumption audits -/

#axiomsClean afterNotifyS4_of_afterNotifyCombineState
#axiomsClean afterNotifyCombineState_of_afterNotifyS4
#axiomsClean parametricCombineS4_drf_of_combineState
#axiomsClean parametricCombineS4_noFault_of_combineState
#axiomsClean parametricCombineS4_safe_of_combineState
#axiomsClean parametricCombineS4_canCompleteFromEveryPrefix_of_combineState
#axiomsClean parametricCombineS4_completes_of_combineState
#axiomsClean parametricCombineS4_implementsAll_of_combineState
#axiomsClean s4_run_simulates_parametric_of_combineState
#axiomsClean parametricCombineS4_relaxedHead_not_drf_of_combineState
#axiomsClean s4_premises_satisfiable_combineState
#axiomsClean k25_then_repairedK27_afterNotifyS4

/--
info: Trust assumptions used by afterNotifyS4_of_afterNotifyCombineState:
  none
-/
#guard_msgs in #print_trust_assumptions afterNotifyS4_of_afterNotifyCombineState

/--
info: Trust assumptions used by parametricCombineS4_implementsAll_of_combineState:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_implementsAll_of_combineState

/--
info: Trust assumptions used by parametricCombineS4_drf_of_combineState:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCombineS4_drf_of_combineState

/--
info: Trust assumptions used by k25_then_repairedK27_afterNotifyS4:
  none
-/
#guard_msgs in #print_trust_assumptions k25_then_repairedK27_afterNotifyS4

end VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Bridge
