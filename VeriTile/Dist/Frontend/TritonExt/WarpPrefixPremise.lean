import VeriTile.Dist.Frontend.TritonExt.WarpPrefix
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! Opt-in CUDA warp `shfl_up` premise for the 32-lane `WarpPrefix` helper
(#1137, milestone c0; owner decision list cm, option c1′).

Default M7 lowering in `LanguageExtra.lean` / `Segments.lean` is unchanged:
`__shfl_up_sync_i32`, `__shfl_sync_i32`, and `laneid` still lower to `.unspecified`
(no projection, no event). This module provides an explicitly opted-in standalone
specification and proof over `WarpPrefix.LoopRun` and `WarpPrefix.UnrollRun`
(`WarpPrefix.sourceLoop`) with no model change:

- Every numerical theorem is universally quantified over the shuffle value
  parameter `oracle : Nat → WarpVec α → Fin 32 → α` and per-lane participation
  mask `active : Nat → Fin 32 → Bool`.
- Two explicit named hypotheses carry the CUDA PTX `shfl.sync.up.b32` contract
  for full mask `0xFFFFFFFF` on a 32-lane warp:
  1. `WarpUniformControl bound active`: all 32 lanes participate uniformly in
     every active stride `i < bound`.
  2. `CudaShflUpPremise bound oracle`: at stride `i < bound`, lane `l` receives
     lane `l - i`'s operand when `i ≤ l.val`, and its own operand otherwise.

Scope limit: this module covers only the standalone 32-lane `WarpPrefix`
helper (`LoopRun` / `UnrollRun`). It is not connected to any kernel `Body`,
distributed events, or D2's 1024-lane two-level scan (those belong to the
follow-up D2/c1′ work). `__shfl_down_sync_i32` is out of scope. -/

namespace VeriTile.Dist.Frontend.TritonExt.WarpPrefixPremise
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open scoped BigOperators

/-- Per-lane value vector for one 32-lane CUDA warp. -/
abbrev WarpVec (α : Type) := Fin 32 → α

/-- Single iteration of `warp_prefix_sum_kernel` at stride `i`, parameterized by
an arbitrary shuffle value oracle `oracle` and per-lane participation flag `active`. -/
def warpStep {α : Type} [Add α]
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool)
    (i : Nat) (cur next : WarpVec α) : Prop :=
  ∀ l : Fin 32,
    next l =
      if active i l then
        if i ≤ l.val then cur l + oracle i cur l else cur l
      else cur l

/-- Explicit warp-uniform control-flow hypothesis: all 32 lanes of the warp
participate in every shuffle iteration whose stride satisfies `i < bound`. -/
def WarpUniformControl (bound : Int) (active : Nat → Fin 32 → Bool) : Prop :=
  ∀ (i : Nat), (i : Int) < bound → ∀ l : Fin 32, active i l = Bool.true

/-- Explicit CUDA `shfl_up` value premise (full mask `0xFFFFFFFF`, 32-lane warp):
at every active stride `i < bound`, lane `l` receives `cur (l - i)` when `i ≤ l`,
and `cur l` otherwise. -/
def CudaShflUpPremise {α : Type} (bound : Int)
    (oracle : Nat → WarpVec α → Fin 32 → α) : Prop :=
  ∀ (i : Nat), (i : Int) < bound → ∀ (cur : WarpVec α) (l : Fin 32),
    oracle i cur l =
      if h : i ≤ l.val then cur ⟨l.val - i, by omega⟩ else cur l

/-- Reference functional `shfl_up` oracle realizing `CudaShflUpPremise`. -/
def exactShflUp {α : Type} : Nat → WarpVec α → Fin 32 → α :=
  fun i cur l => if h : i ≤ l.val then cur ⟨l.val - i, by omega⟩ else cur l

/-- Uniform all-active warp participation mask realizing `WarpUniformControl`. -/
def allActive : Nat → Fin 32 → Bool := fun _ _ => Bool.true

theorem exactShflUp_satisfies_premise {α : Type} (bound : Int) :
    CudaShflUpPremise (α := α) bound exactShflUp := by
  intro _ _ _ _
  rfl

theorem allActive_satisfies_uniform (bound : Int) :
    WarpUniformControl bound allActive := by
  intro _ _ _
  rfl

/-- Inclusive prefix sum over lanes `0..l` of a 32-lane warp. -/
def inclusivePrefix {α : Type} [AddCommMonoid α] (init : WarpVec α) (l : Fin 32) : α :=
  ∑ j ∈ Finset.univ.filter (fun j : Fin 32 => j.val ≤ l.val), init j

/-- Window of lanes contributing to lane `l` after `k` Hillis-Steele doubling steps. -/
def windowSet (k : Nat) (l : Fin 32) : Finset (Fin 32) :=
  Finset.univ.filter (fun j : Fin 32 => j.val ≤ l.val ∧ l.val - j.val < 2 ^ k)

/-- Sum of `init` over `windowSet k l`. -/
def windowSum {α : Type} [AddCommMonoid α] (k : Nat) (init : WarpVec α) (l : Fin 32) : α :=
  ∑ j ∈ windowSet k l, init j

private theorem windowSet_zero (l : Fin 32) : windowSet 0 l = {l} := by
  ext j
  simp only [windowSet, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton,
    pow_zero]
  constructor
  · intro ⟨h1, h2⟩
    exact Fin.ext (by omega)
  · rintro rfl
    omega

private theorem windowSum_zero {α : Type} [AddCommMonoid α] (init : WarpVec α) (l : Fin 32) :
    windowSum 0 init l = init l := by
  simp [windowSum, windowSet_zero]

private theorem windowSet_succ_lt (k : Nat) (l : Fin 32) (hlt : l.val < 2 ^ k) :
    windowSet (k + 1) l = windowSet k l := by
  ext j
  simp only [windowSet, Finset.mem_filter, Finset.mem_univ, true_and, pow_succ]
  omega

private theorem windowSet_succ_ge (k : Nat) (l : Fin 32) (hge : 2 ^ k ≤ l.val) :
    windowSet (k + 1) l = windowSet k l ∪ windowSet k ⟨l.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le _ _) l.isLt⟩ := by
  ext j
  simp only [windowSet, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, pow_succ]
  omega

private theorem windowSet_disjoint (k : Nat) (l : Fin 32) (hge : 2 ^ k ≤ l.val) :
    Disjoint (windowSet k l) (windowSet k ⟨l.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le _ _) l.isLt⟩) := by
  rw [Finset.disjoint_left]
  intro j hj1 hj2
  simp only [windowSet, Finset.mem_filter, Finset.mem_univ, true_and] at hj1 hj2
  omega

private theorem windowSum_succ {α : Type} [AddCommMonoid α] (k : Nat) (init : WarpVec α)
    (l : Fin 32) :
    windowSum (k + 1) init l =
      if 2 ^ k ≤ l.val then
        windowSum k init l + windowSum k init ⟨l.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le _ _) l.isLt⟩
      else
        windowSum k init l := by
  split_ifs with h
  · unfold windowSum
    rw [windowSet_succ_ge k l h, Finset.sum_union (windowSet_disjoint k l h)]
  · unfold windowSum
    rw [windowSet_succ_lt k l (by omega)]

private theorem windowSum_eq_inclusivePrefix {α : Type} [AddCommMonoid α]
    (m : Nat) (init : WarpVec α) (l : Fin 32) (hl : l.val < 2 ^ m) :
    windowSum m init l = inclusivePrefix init l := by
  unfold windowSum inclusivePrefix windowSet
  congr 1
  ext j
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  omega

/-- One `warpStep` at stride `2 ^ k` advances the Hillis-Steele window invariant
from `windowSum k init` to `windowSum (k + 1) init` under `WarpUniformControl`
and `CudaShflUpPremise`. -/
theorem warpStep_windowSum {α : Type} [AddCommMonoid α]
    (bound : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init cur next : WarpVec α) (k : Nat)
    (hBound : ((2 ^ k : Nat) : Int) < bound)
    (hUniform : WarpUniformControl bound active)
    (hPremise : CudaShflUpPremise bound oracle)
    (hCur : ∀ l : Fin 32, cur l = windowSum k init l)
    (hStep : warpStep oracle active (2 ^ k) cur next) :
    ∀ l : Fin 32, next l = windowSum (k + 1) init l := by
  intro l
  have hAct : active (2 ^ k) l = Bool.true := hUniform (2 ^ k) hBound l
  have hShfl := hPremise (2 ^ k) hBound cur l
  rw [hStep l, hAct, if_pos rfl, hShfl, windowSum_succ]
  by_cases hle : 2 ^ k ≤ l.val
  · simp only [hle, ↓reduceDIte, ↓reduceIte, hCur]
  · simp only [hle, ↓reduceIte, hCur]

private theorem loopRun_from_pow {α : Type} [AddCommMonoid α]
    (bound : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init : WarpVec α)
    (hUniform : WarpUniformControl bound active)
    (hPremise : CudaShflUpPremise bound oracle)
    {i : Nat} {cur out : WarpVec α}
    (hRun : LoopRun bound (warpStep oracle active) i cur out) :
    ∀ k : Nat, i = 2 ^ k → (∀ l : Fin 32, cur l = windowSum k init l) →
      ∃ m : Nat, ¬ ((2 ^ m : Nat) : Int) < bound ∧ ∀ l : Fin 32, out l = windowSum m init l := by
  induction hRun with
  | @stop i v hStop =>
    intro k hk hCur
    subst hk
    exact ⟨k, hStop, hCur⟩
  | @next i v w out hGuard hStep _ ih =>
    intro k hk hCur
    subst hk
    have hNext : ∀ l : Fin 32, w l = windowSum (k + 1) init l :=
      warpStep_windowSum bound oracle active init v w k hGuard hUniform hPremise hCur hStep
    exact ih (k + 1) (by rw [pow_succ]) hNext

/-- Standalone `WarpPrefix` inclusive-prefix theorem over `LoopRun` for any
bound `min (len * 2) 32`, universally quantified over the value oracle `oracle`,
participation mask `active`, initial warp vector `init`, and output `out`. -/
theorem warpPrefix_loopRun_inclusivePrefix {α : Type} [AddCommMonoid α]
    (len : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init out : WarpVec α)
    (hUniform : WarpUniformControl (min (len * 2) 32) active)
    (hPremise : CudaShflUpPremise (min (len * 2) 32) oracle)
    (hRun : LoopRun (min (len * 2) 32) (warpStep oracle active) 1 init out) :
    ∀ l : Fin 32, (l.val : Int) < min (len * 2) 32 → out l = inclusivePrefix init l := by
  obtain ⟨m, hStop, hOut⟩ :=
    loopRun_from_pow (min (len * 2) 32) oracle active init hUniform hPremise hRun 0 rfl
      (fun l => (windowSum_zero init l).symm)
  intro l hl
  have hlt : l.val < 2 ^ m := by omega
  rw [hOut l, windowSum_eq_inclusivePrefix m init l hlt]

/-- Standalone `WarpPrefix` inclusive-prefix theorem over the 5-step bounded
unrolling `UnrollRun ... unrollFuel`, linked to `LoopRun` via `WarpPrefix.sourceLoop`. -/
theorem warpPrefix_unrollRun_inclusivePrefix {α : Type} [AddCommMonoid α]
    (len : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init out : WarpVec α)
    (hUniform : WarpUniformControl (min (len * 2) 32) active)
    (hPremise : CudaShflUpPremise (min (len * 2) 32) oracle)
    (hRun : UnrollRun (min (len * 2) 32) (warpStep oracle active) unrollFuel 1 init out) :
    ∀ l : Fin 32, (l.val : Int) < min (len * 2) 32 → out l = inclusivePrefix init l :=
  warpPrefix_loopRun_inclusivePrefix len oracle active init out hUniform hPremise
    ((sourceLoop (len * 2) (warpStep oracle active) init out).mpr hRun)

/-- Full 32-lane warp inclusive-prefix theorem over `LoopRun` (for `16 ≤ len`,
including `len = 32`, where `min (len * 2) 32 = 32`). -/
theorem warpPrefix_fullWarp_loopRun {α : Type} [AddCommMonoid α]
    (len : Int) (hlen : 16 ≤ len)
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init out : WarpVec α)
    (hUniform : WarpUniformControl (min (len * 2) 32) active)
    (hPremise : CudaShflUpPremise (min (len * 2) 32) oracle)
    (hRun : LoopRun (min (len * 2) 32) (warpStep oracle active) 1 init out) :
    ∀ l : Fin 32, out l = inclusivePrefix init l := by
  intro l
  apply warpPrefix_loopRun_inclusivePrefix len oracle active init out hUniform hPremise hRun l
  have hl : (l.val : Int) < 32 := by exact_mod_cast l.isLt
  exact lt_min (by omega) hl

/-- Full 32-lane warp inclusive-prefix theorem over `UnrollRun ... unrollFuel`
(for `16 ≤ len`, including `len = 32`). -/
theorem warpPrefix_fullWarp_unrollRun {α : Type} [AddCommMonoid α]
    (len : Int) (hlen : 16 ≤ len)
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init out : WarpVec α)
    (hUniform : WarpUniformControl (min (len * 2) 32) active)
    (hPremise : CudaShflUpPremise (min (len * 2) 32) oracle)
    (hRun : UnrollRun (min (len * 2) 32) (warpStep oracle active) unrollFuel 1 init out) :
    ∀ l : Fin 32, out l = inclusivePrefix init l :=
  warpPrefix_fullWarp_loopRun len hlen oracle active init out hUniform hPremise
    ((sourceLoop (len * 2) (warpStep oracle active) init out).mpr hRun)

/-- Executable step function realizing `warpStep` for any oracle and mask. -/
def evalWarpStep {α : Type} [Add α]
    (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool)
    (i : Nat) (cur : WarpVec α) : WarpVec α :=
  fun l =>
    if active i l then
      if i ≤ l.val then cur l + oracle i cur l else cur l
    else cur l

private theorem evalUnroll_exists {α : Type} [Add α]
    (bound : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (fuel : Nat) :
    ∀ (i : Nat) (v : WarpVec α), ∃ out, UnrollRun bound (warpStep oracle active) fuel i v out := by
  induction fuel with
  | zero =>
    intro i v
    exact ⟨v, .exhausted⟩
  | succ fuel ih =>
    intro i v
    by_cases h : (i : Int) < bound
    · let w := evalWarpStep oracle active i v
      obtain ⟨out, hout⟩ := ih (i * 2) w
      exact ⟨out, .next h (fun _ => rfl) hout⟩
    · exact ⟨v, .stop h⟩

/-- Existence of an `UnrollRun` (and hence a `LoopRun` via `sourceLoop`) for any
`len`, `oracle`, `active`, and `init`, establishing non-vacuity of the run hypotheses. -/
theorem warpPrefix_unrollRun_exists {α : Type} [Add α]
    (len : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init : WarpVec α) :
    ∃ out, UnrollRun (min (len * 2) 32) (warpStep oracle active) unrollFuel 1 init out :=
  evalUnroll_exists (min (len * 2) 32) oracle active unrollFuel 1 init

theorem warpPrefix_loopRun_exists {α : Type} [Add α]
    (len : Int) (oracle : Nat → WarpVec α → Fin 32 → α)
    (active : Nat → Fin 32 → Bool) (init : WarpVec α) :
    ∃ out, LoopRun (min (len * 2) 32) (warpStep oracle active) 1 init out := by
  obtain ⟨out, hout⟩ := warpPrefix_unrollRun_exists len oracle active init
  exact ⟨out, (sourceLoop (len * 2) (warpStep oracle active) init out).mpr hout⟩

end VeriTile.Dist.Frontend.TritonExt.WarpPrefixPremise
