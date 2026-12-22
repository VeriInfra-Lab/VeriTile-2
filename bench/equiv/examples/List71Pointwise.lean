import bench.tilelang.examples.flat_vector_add.Correct
import bench.tilelang.examples.float_dtype_add.Correct
import bench.tilelang.examples.adam_update.Correct
import bench.examples.FlatVectorAdd.RealCorrect
import bench.examples.FloatDTypeAdd.RealCorrect
import bench.examples.AdamUpdateGridLaunch.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Issue #2585 (Part A): Cross-Frontend Equivalence — Pointwise Single-GPU Pairs (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for all three pointwise single-GPU pairs of Issue #2585 (list 71, 10.3a)
between the unmodified Triton kernels under `bench/examples/` (projected via public
`tritonProjection`) and the quoted TileLang `Program`s under `bench/tilelang/examples/`
(evaluated directly from their quoted AST via `Program.bind`, `Program.kernelContext`, and
`Program.evalFloatThread` — no pin bypass):

1. **FlatVectorAdd** (`bench/examples/FlatVectorAdd/` ≡ `bench/tilelang/examples/flat_vector_add/`):
   - `(FlatVectorAdd.addMaskedIO B n).kernel` ≡ `flatVectorAddKernel` (`flatVectorAdd_crossFrontend_equiv`)
   - `(FlatVectorAdd.addMaskedIO B n).kernel` ≡ `flatVectorAddCommutedKernel` (`flatVectorAddCommuted_crossFrontend_equiv`)
   - `(FlatVectorAdd.optimizedIO B n).kernel` ≡ `flatVectorAddCommutedKernel` (`flatVectorAddOptimized_crossFrontend_equiv`)
   - **Tail-handling contract difference:** Triton executes hardware-masked vector loads
     (`tl.load(ptr + offsets, mask=mask)`, producing undefined values on inactive tail lanes
     `i ≥ n`) and a masked store (`tl.store(..., mask=mask)`) that skips inactive tail lanes
     without reading or writing `out[i]`. TileLang's admitted scalar/expression DSL handles
     tail lanes `n ≤ i < B` with short-circuiting `T.if_then_else(i < N, ...)` guards on both
     loads (fallback `0.0`) and store (`Out[i] = T.if_then_else(i < N, ..., Out[i])`, reading
     back and rewriting `Out[i]`). Accordingly, `CrossFrontendEquiv` holds under the explicit
     tail-readability premise `htail : ∀ o, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"out"⟩ o = MemCell.real v`
     (matching `FusedSwiglu` in `bench/equiv/examples/Elementwise.lean`).

2. **FloatDTypeAdd** (`bench/examples/FloatDTypeAdd/` ≡ `bench/tilelang/examples/float_dtype_add/`):
   - `(FloatDTypeAddCorrect.floatAddIO B).kernel` ≡ `floatAddKernel` (`floatDTypeAdd_crossFrontend_equiv`)
   - `(FloatDTypeAddCorrect.floatAddIO B).kernel` ≡ `floatAddCommutedKernel` (`floatDTypeAddCommuted_crossFrontend_equiv`)
   - `(FloatDTypeAddCorrect.optimizedIO B).kernel` ≡ `floatAddCommutedKernel` (`floatDTypeAddOptimized_crossFrontend_equiv`)

3. **AdamUpdateGridLaunch** (`bench/examples/AdamUpdateGridLaunch/` ≡ `bench/tilelang/examples/adam_update/`):
   - `(AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel` ≡ `adamUpdateKernel` (`adamUpdate_crossFrontend_equiv`)
   - `(AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel` ≡ `adamUpdateCommutedKernel` (`adamUpdateCommuted_crossFrontend_equiv`)
   - `(AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel` ≡ `adamUpdateCommutedKernel` (`adamUpdateOptimized_crossFrontend_equiv`)
   - Uses the same explicit tail-readability premises on inactive tail lanes `n ≤ o < B` of
     `"p"` and `"exp_avg"`; TileLang's auxiliary return mirror `POut` is omitted from
     `projectAdamDist` so the shared port ABI matches Triton's `[⟨"p"⟩, ⟨"exp_avg"⟩]`.

Exact real arithmetic (`RoundingModel.triv`) only; no IEEE-754 rounding bound or GPU execution
claim is made here. -/

namespace VeriTile.Bench.Equiv.Examples.List71Pointwise

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 1: Shared Helpers -/

/-- Extract the 1-D grid launch extent directly from a bound TileLang `Program`'s
`T.Kernel(gridN, ...)` header. -/
def parseGrid1D (p : Program) : Option Nat :=
  match p.kernelContext.toOption with
  | some ⟨[.integer n], [_], _⟩ => some n
  | _ => none

private theorem regName_ne (a b : Lean.Name) (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ :=
  fun heq => h (congrArg (fun r : RegionName => r.1) heq)

private theorem addr_ne_of_offset {r : Lean.Name} {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    (⟨.global 0, ⟨r.toString⟩, o₁⟩ : Addr) ≠ ⟨.global 0, ⟨r.toString⟩, o₂⟩ :=
  fun heq => h (congrArg Addr.offset heq)

private theorem addr_ne_of_region (r₁ r₂ : Lean.Name) {o₁ o₂ : Nat}
    (h : r₁.toString ≠ r₂.toString) :
    (⟨.global 0, ⟨r₁.toString⟩, o₁⟩ : Addr) ≠ ⟨.global 0, ⟨r₂.toString⟩, o₂⟩ :=
  fun heq => h (congrArg (fun a => a.region.name) heq)

private theorem foldl_writeMem_hit {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (hinj : Function.Injective off)
    (l : List α) (s : BlockState) (x : α) (hx : x ∈ l) :
    (l.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) s).mem outReg (off x) =
      MemCell.real (val x) := by
  induction l generalizing s with
  | nil => cases hx
  | cons hd tl ih =>
    rw [List.foldl_cons]
    by_cases hmem : x ∈ tl
    · exact ih _ hmem
    · have heq : x = hd := (List.mem_cons.mp hx).resolve_right hmem
      subst heq
      have hnot : ∀ k ∈ tl, off k ≠ off x := fun k hk hEq => hmem (hinj hEq ▸ hk)
      suffices ∀ (m : List α) (a : BlockState), (∀ k ∈ m, off k ≠ off x) →
          (m.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) a).mem outReg (off x) =
            a.mem outReg (off x) by
        rw [this tl _ hnot, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
      intro m
      induction m with
      | nil => intro a _; rfl
      | cons y ys ihy =>
        intro a hny
        rw [List.foldl_cons, ihy _ (fun k hk => hny k (List.mem_cons_of_mem y hk)),
            BlockState.writeMem_mem, if_neg (fun h => hny y List.mem_cons_self h.2.symm)]

private theorem foldl_writeMem_miss {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (l : List α) (s : BlockState)
    (r : RegionName) (o : Nat) (hmiss : ∀ k ∈ l, ¬ (r = outReg ∧ o = off k)) :
    (l.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
    rw [List.foldl_cons, ih _ (fun k hk => hmiss k (List.mem_cons_of_mem hd hk)),
        BlockState.writeMem_mem, if_neg (hmiss hd List.mem_cons_self)]

private theorem foldl_writeMem_eq (s : BlockState) (outReg : RegionName)
    (B : Nat) (base : Nat) (f : Fin B → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem outReg (base + i.1.val) (f i.1)) s).mem =
      fun r o =>
        if h : r = outReg ∧ base ≤ o ∧ o < base + B then
          MemCell.real (f ⟨o - base, by omega⟩)
        else s.mem r o := by
  have hinj : Function.Injective (fun idx : TileIndex [B] => base + idx.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    exact Prod.ext (Fin.ext (Nat.add_left_cancel hab)) rfl
  funext r o
  by_cases h : r = outReg ∧ base ≤ o ∧ o < base + B
  · rcases h with ⟨rfl, hge, hlt⟩
    rw [dif_pos ⟨rfl, hge, hlt⟩]
    let j : Fin B := ⟨o - base, by omega⟩
    have ho : base + j.val = o := by dsimp [j]; omega
    have hhit := foldl_writeMem_hit r (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) hinj _ s (j, PUnit.unit)
      (TileShape.mem_allIndices [B] (j, PUnit.unit))
    simpa [ho, j] using hhit
  · rw [dif_neg h]
    exact foldl_writeMem_miss outReg (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) _ s r o
      (fun idx _ ⟨hr, ho⟩ => by
        dsimp only at ho
        exact h ⟨hr, by omega, by omega⟩)

private theorem foldl_writeMem_masked_hit {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (P : α → Prop) [DecidablePred P] (hinj : Function.Injective off)
    (l : List α) (s : BlockState) (x : α) (hx : x ∈ l) (hP : P x) :
    (l.foldl (fun acc k => if P k then acc.writeMem outReg (off k) (val k) else acc) s).mem outReg (off x) =
      MemCell.real (val x) := by
  induction l generalizing s with
  | nil => cases hx
  | cons hd tl ih =>
    rw [List.foldl_cons]
    by_cases hmem : x ∈ tl
    · exact ih _ hmem
    · have heq : x = hd := (List.mem_cons.mp hx).resolve_right hmem
      subst heq
      rw [if_pos hP]
      have hnot : ∀ k ∈ tl, off k ≠ off x := fun k hk hEq => hmem (hinj hEq ▸ hk)
      suffices ∀ (m : List α) (a : BlockState), (∀ k ∈ m, off k ≠ off x) →
          (m.foldl (fun acc k => if P k then acc.writeMem outReg (off k) (val k) else acc) a).mem outReg (off x) =
            a.mem outReg (off x) by
        rw [this tl _ hnot, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
      intro m
      induction m with
      | nil => intro a _; rfl
      | cons y ys ihy =>
        intro a hny
        rw [List.foldl_cons, ihy _ (fun k hk => hny k (List.mem_cons_of_mem y hk))]
        by_cases hPy : P y
        · rw [if_pos hPy, BlockState.writeMem_mem, if_neg (fun h => hny y List.mem_cons_self h.2.symm)]
        · rw [if_neg hPy]

private theorem foldl_writeMem_masked_eq (s : BlockState) (outReg : RegionName)
    (n B : Nat) (base : Nat) (f : Fin B → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) =>
        if base + i.1.val < n then
          acc.writeMem outReg (base + i.1.val) (f i.1)
        else acc) s).mem =
      fun r o =>
        if h : r = outReg ∧ base ≤ o ∧ o < base + B ∧ o < n then
          MemCell.real (f ⟨o - base, by omega⟩)
        else s.mem r o := by
  have hinj : Function.Injective (fun idx : TileIndex [B] => base + idx.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    exact Prod.ext (Fin.ext (Nat.add_left_cancel hab)) rfl
  funext r o
  by_cases h : r = outReg ∧ base ≤ o ∧ o < base + B ∧ o < n
  · rcases h with ⟨rfl, hge, hlt, hn⟩
    rw [dif_pos ⟨rfl, hge, hlt, hn⟩]
    let j : Fin B := ⟨o - base, by omega⟩
    have ho : base + j.val = o := by dsimp [j]; omega
    have hhit := foldl_writeMem_masked_hit r (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) (fun idx : TileIndex [B] => base + idx.1.val < n)
      hinj _ s (j, PUnit.unit) (TileShape.mem_allIndices [B] (j, PUnit.unit)) (by simp [ho, hn])
    simpa [ho, j] using hhit
  · rw [dif_neg h]
    suffices ∀ (l : List (TileIndex [B])) (acc : BlockState),
        (∀ idx ∈ l, base + idx.1.val < n → ¬ (outReg = r ∧ base + idx.1.val = o)) →
        (l.foldl (fun a idx =>
          if base + idx.1.val < n then a.writeMem outReg (base + idx.1.val) (f idx.1)
          else a) acc).mem r o = acc.mem r o by
      apply this _ s
      intro idx _ hlt ⟨hr, ho⟩
      exact h ⟨hr.symm, by omega, by omega, ho ▸ hlt⟩
    intro l
    induction l with
    | nil => intro acc _; rfl
    | cons hd tl ih =>
      intro acc hnot
      rw [List.foldl_cons]
      by_cases hdP : base + hd.1.val < n
      · rw [if_pos hdP]
        rw [ih _ (fun idx hmem hlt => hnot idx (List.mem_cons_of_mem hd hmem) hlt)]
        rw [BlockState.writeMem_mem]
        exact if_neg (fun hc => hnot hd List.mem_cons_self hdP ⟨hc.1.symm, hc.2.symm⟩)
      · rw [if_neg hdP]
        exact ih _ (fun idx hmem hlt => hnot idx (List.mem_cons_of_mem hd hmem) hlt)

private theorem hunbot_ite (P : Prop) [Decidable P] (a b : ℝ) :
    WithBot.unbotD (0 : ℝ) (if P then (some a : WithBot ℝ) else some b) = if P then a else b := by
  split_ifs <;> rfl

/-! ## Section 2: Pair 1 — FlatVectorAdd (`flatVectorAddKernel` & `flatVectorAddCommutedKernel`) -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang `FlatVectorAdd`
(and `FloatDTypeAdd`). When `initOut = Bool.true`, `Out[0..gridN-1]` are initialized with `.fp32` values
from `s.readMem "out"` so inactive tail lanes read back and preserve them; cells with `off ≥ gridN`
carry the `.nat` sentinel so untouched exterior cells project back verbatim. -/
def liftAddDist (initOut : Bool) (gridN : Nat) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`X : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨(`Y : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"y"⟩ p.offset))
        else if p.region = ⟨(`Out : Lean.Name).toString⟩ then
          if initOut && decide (p.offset < gridN) then .of .fp32 (some (s.readMem ⟨"out"⟩ p.offset))
          else .of .nat 0
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Out` cells written by TileLang back onto `"out"` in `BlockState`. -/
def projectAddDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"out"⟩ then
        match σ'.cell (FlatVectorAdd.addr `Out o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftAddDist_numRanks (initOut : Bool) (gridN : Nat) (s : BlockState) :
    0 < (liftAddDist initOut gridN s).numRanks := by
  simp [liftAddDist, DistState.single]

private theorem liftAddDist_X (initOut : Bool) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftAddDist initOut gridN s).cell (FlatVectorAdd.addr `X o) =
      .of .fp32 (some (s.readMem ⟨"x"⟩ o)) := by
  simp [liftAddDist, FlatVectorAdd.addr]

private theorem liftAddDist_Y (initOut : Bool) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftAddDist initOut gridN s).cell (FlatVectorAdd.addr `Y o) =
      .of .fp32 (some (s.readMem ⟨"y"⟩ o)) := by
  simp [liftAddDist, FlatVectorAdd.addr, regName_ne `Y `X DSL.atomicName_toString_ne]

private theorem liftAddDist_Out_false (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftAddDist Bool.false gridN s).cell (FlatVectorAdd.addr `Out o) = .of .nat 0 := by
  simp [liftAddDist, FlatVectorAdd.addr,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Y DSL.atomicName_toString_ne]

private theorem liftAddDist_Out_true_lt (gridN : Nat) (s : BlockState) (o : Nat) (ho : o < gridN) :
    (liftAddDist Bool.true gridN s).cell (FlatVectorAdd.addr `Out o) =
      .of .fp32 (some (s.readMem ⟨"out"⟩ o)) := by
  simp [liftAddDist, FlatVectorAdd.addr, ho,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Y DSL.atomicName_toString_ne]

private theorem liftAddDist_Out_true_ge (gridN : Nat) (s : BlockState) (o : Nat) (ho : ¬ o < gridN) :
    (liftAddDist Bool.true gridN s).cell (FlatVectorAdd.addr `Out o) = .of .nat 0 := by
  simp [liftAddDist, FlatVectorAdd.addr, ho,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Y DSL.atomicName_toString_ne]

/-- Direct AST-driven execution of a bound 1-D TileLang `FlatVectorAdd` `Program`. -/
def execBoundFlatVectorAdd (bound : Program) (s : BlockState) : Option BlockState := do
  let gridN ← parseGrid1D bound
  let σ₀ := liftAddDist Bool.true gridN s
  let σ' ← (FlatVectorAdd.runSchedule .triv bound (List.finRange gridN) σ₀).toOption
  some (projectAddDist s σ')

/-- AST-driven TileLang frontend for `FlatVectorAdd` (`M := B`, `N := n`). -/
def tilelangFlatVectorAddFrontend (B n : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"y"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := do
    let bound ← (p.bind [(`M, .integer B), (`N, .integer n)]).toOption
    execBoundFlatVectorAdd bound s

/-- Lowered `.real` `AlgKernel` for TileLang `FlatVectorAdd`: on `o < n` stores
`x[o] + y[o]`, on `n ≤ o < B` rewrites `out[o]` as `.real (s.readMem "out" o)`
(matching `Out[i] = T.if_then_else(i < N, x + y, Out[i])`), and leaves `o ≥ B` untouched. -/
def tilelangFlatVectorAddAlg (B n : Nat) : AlgKernel :=
  let cond : Op .bool [B] := .lt .nat .scalarR (.arange B) (.constNat n)
  let x : Op .real [B] := .load .real (.region ⟨"x"⟩ (.arange B)) .none
  let y : Op .real [B] := .load .real (.region ⟨"y"⟩ (.arange B)) .none
  let o : Op .real [B] := .load .real (.region ⟨"out"⟩ (.arange B)) .none
  ⟨[⟨"x"⟩, ⟨"y"⟩], [⟨"out"⟩],
    [.store .real [B]
      (.region ⟨"out"⟩ (.arange B))
      (.where cond (.add .real (.consSame .nil) x y) o)
      .none]⟩

theorem tilelangFlatVectorAddAlg_execR (R : RoundingModel) (B n : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangFlatVectorAddAlg B n) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          if o < n then
            MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
          else
            MemCell.real (s.readMem ⟨"out"⟩ o)
        else s.mem r o := by
  simp [tilelangFlatVectorAddAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.bop, Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
    NumericDType.add, ComparableDType.lt,
    BlockState.writeMemTypedR, BlockState.writeMemTyped, BlockState.writeMemAs]
  have h := foldl_writeMem_eq s ⟨"out"⟩ B 0
    (fun j => if j.val < n then s.readMem ⟨"x"⟩ j.val + s.readMem ⟨"y"⟩ j.val else s.readMem ⟨"out"⟩ j.val)
  simp only [Nat.zero_add, Nat.zero_le, Nat.sub_zero, true_and] at h
  have hmem :
      ((TileShape.allIndices [B]).foldl
        (fun acc (i : TileIndex [B]) =>
          acc.writeMem ⟨"out"⟩ i.1.val
            (if i.1.val < n then s.readMem ⟨"x"⟩ i.1.val + s.readMem ⟨"y"⟩ i.1.val
             else s.readMem ⟨"out"⟩ i.1.val)) s).mem =
      fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          if o < n then MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
          else MemCell.real (s.readMem ⟨"out"⟩ o)
        else s.mem r o := by
    rw [h]
    funext r o
    by_cases hc : r = ⟨"out"⟩ ∧ o < B
    · rcases hc with ⟨rfl, hlt⟩
      by_cases hn : o < n <;> simp [hlt, hn]
    · simp [hc]
  simpa [BlockState.writeMem, MemCell.real, hunbot_ite] using hmem

private theorem execBoundFlatVectorAdd_run (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31)
    (commuted : Bool) (s : BlockState) :
    let bound := if commuted then FlatVectorAdd.flatVectorAddCommutedBound B n
                 else FlatVectorAdd.flatVectorAddBound B n
    ∃ f, execBoundFlatVectorAdd bound s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          if o < n then MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
          else MemCell.real (s.readMem ⟨"out"⟩ o)
        else s.mem r o := by
  let xs : Fin n → ℝ := fun j => s.readMem ⟨"x"⟩ j.val
  let ys : Fin n → ℝ := fun j => s.readMem ⟨"y"⟩ j.val
  let outInit : Fin B → ℝ := fun j => s.readMem ⟨"out"⟩ j.val
  let σ₀ := liftAddDist Bool.true B s
  cases commuted
  · have hgrid : parseGrid1D (FlatVectorAdd.flatVectorAddBound B n) = some B := rfl
    obtain ⟨σ', hrun, hout, hframe⟩ :=
      FlatVectorAdd.flat_vector_add_grid .triv B n hn hB xs ys outInit
        (List.finRange B) (List.nodup_finRange B) (fun i => List.mem_finRange i)
        σ₀ (liftAddDist_numRanks Bool.true B s)
        (fun i => liftAddDist_X Bool.true B s i.val)
        (fun i => liftAddDist_Y Bool.true B s i.val)
        (fun i _ => liftAddDist_Out_true_lt B s i.val i.isLt)
    refine ⟨projectAddDist s σ', ?_, ?_⟩
    · unfold execBoundFlatVectorAdd
      simp only [Bool.false_eq_true, ↓reduceIte, hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
    · funext r o
      unfold projectAddDist; dsimp only
      by_cases hr : r = ⟨"out"⟩
      · subst hr; simp only [↓reduceIte, true_and]
        by_cases ho : o < B
        · simp only [ho, ↓reduceIte]
          have hc := hout ⟨o, ho⟩
          by_cases hlt : o < n
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢
            rw [hc]; rfl
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢
            rw [hc]; rfl
        · simp only [ho, ↓reduceIte]
          have hfr := hframe (FlatVectorAdd.addr `Out o)
            (fun i => addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
          rw [hfr, liftAddDist_Out_true_ge B s o ho]; rfl
      · simp [hr]
  · have hgrid : parseGrid1D (FlatVectorAdd.flatVectorAddCommutedBound B n) = some B := rfl
    obtain ⟨σ', hrun, hout, hframe⟩ :=
      FlatVectorAdd.flat_vector_add_commuted_grid .triv B n hn hB xs ys outInit
        (List.finRange B) (List.nodup_finRange B) (fun i => List.mem_finRange i)
        σ₀ (liftAddDist_numRanks Bool.true B s)
        (fun i => liftAddDist_X Bool.true B s i.val)
        (fun i => liftAddDist_Y Bool.true B s i.val)
        (fun i _ => liftAddDist_Out_true_lt B s i.val i.isLt)
    refine ⟨projectAddDist s σ', ?_, ?_⟩
    · unfold execBoundFlatVectorAdd
      simp only [↓reduceIte, hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
    · funext r o
      unfold projectAddDist; dsimp only
      by_cases hr : r = ⟨"out"⟩
      · subst hr; simp only [↓reduceIte, true_and]
        by_cases ho : o < B
        · simp only [ho, ↓reduceIte]
          have hc := hout ⟨o, ho⟩
          by_cases hlt : o < n
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢
            rw [hc]; rfl
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢
            rw [hc]; rfl
        · simp only [ho, ↓reduceIte]
          have hfr := hframe (FlatVectorAdd.addr `Out o)
            (fun i => addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
          rw [hfr, liftAddDist_Out_true_ge B s o ho]; rfl
      · simp [hr]

/-- Non-vacuous AST-driven `Projection` for `flatVectorAddKernel` and `flatVectorAddCommutedKernel`. -/
def tilelangFlatVectorAddProjection (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31) :
    Projection (tilelangFlatVectorAddFrontend B n) where
  lower p :=
    open Classical in
    if p = FlatVectorAdd.flatVectorAddKernel ∨ p = FlatVectorAdd.flatVectorAddCommutedKernel then
      some (tilelangFlatVectorAddAlg B n)
    else none
  ports p k h := by
    by_cases hp : p = FlatVectorAdd.flatVectorAddKernel ∨ p = FlatVectorAdd.flatVectorAddCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = FlatVectorAdd.flatVectorAddKernel ∨ p = FlatVectorAdd.flatVectorAddCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangFlatVectorAddAlg_execR R B n s
      rcases hp with rfl | rfl
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundFlatVectorAdd_run B n hn hB Bool.false s
        have hsrc : (tilelangFlatVectorAddFrontend B n).run FlatVectorAdd.flatVectorAddKernel R s = some fS := by
          change ((FlatVectorAdd.flatVectorAddKernel.bind [(`M, .integer B), (`N, .integer n)]).toOption.bind
            (fun bound => execBoundFlatVectorAdd bound s)) = some fS
          rw [FlatVectorAdd.flatVectorAddKernel_bind]; exact hfS
        rw [hfA, hsrc]; simp only [Option.map_some, hfA_mem, hfS_mem]
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundFlatVectorAdd_run B n hn hB Bool.true s
        have hsrc : (tilelangFlatVectorAddFrontend B n).run FlatVectorAdd.flatVectorAddCommutedKernel R s = some fS := by
          change ((FlatVectorAdd.flatVectorAddCommutedKernel.bind [(`M, .integer B), (`N, .integer n)]).toOption.bind
            (fun bound => execBoundFlatVectorAdd bound s)) = some fS
          rw [FlatVectorAdd.flatVectorAddCommutedKernel_bind]; exact hfS
        rw [hfA, hsrc]; simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

@[simp] private theorem list71_except_ok_bind {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

private theorem triton_flatVectorAdd_lower (B n : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel =
      some (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO,
      VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_addKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
  rw [hp]; rfl

private theorem triton_flatVectorAdd_opt_lower (B n : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel =
      some (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO,
      VeriTile.Bench.Examples.FlatVectorAdd.Kernels.optimizedKernel,
      VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_add_commutedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
  rw [hp]; rfl

private theorem triton_flatVectorAdd_ports (B n : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel = [⟨"x"⟩, ⟨"y"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel = [⟨"out"⟩] := by
  have hp := triton_flatVectorAdd_lower B n
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO,
      VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_addKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

private theorem triton_flatVectorAdd_opt_ports (B n : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel = [⟨"x"⟩, ⟨"y"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel = [⟨"out"⟩] := by
  have hp := triton_flatVectorAdd_opt_lower B n
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO,
      VeriTile.Bench.Examples.FlatVectorAdd.Kernels.optimizedKernel,
      VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_add_commutedKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

theorem triton_flatVectorAdd_execR (B n : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO,
    VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_addKernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt]
  have hcongr : ∀ (a : BlockState) (f g : BlockState → TileIndex [B] → BlockState),
      (∀ acc i, f acc i = g acc i) →
      (List.foldl f a (TileShape.allIndices [B])).mem =
      (List.foldl g a (TileShape.allIndices [B])).mem := by
    intro a f g hfg
    have : f = g := funext fun acc => funext fun i => hfg acc i
    rw [this]
  rw [hcongr _ _ (fun acc i =>
      if s.pids 0 * B + i.1.val < n then
        acc.writeMem ⟨"out"⟩ (s.pids 0 * B + i.1.val)
          (s.readMem ⟨"x"⟩ (s.pids 0 * B + i.1.val) + s.readMem ⟨"y"⟩ (s.pids 0 * B + i.1.val))
      else acc) (by
    intro acc i
    by_cases hlt : s.pids 0 * B + i.1.val < n <;> simp [hlt, Option.map₂])]
  rw [foldl_writeMem_masked_eq (f := fun j : Fin B =>
    s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val) + s.readMem ⟨"y"⟩ (s.pids 0 * B + j.val))]
  funext r o
  by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n
  · rcases hc with ⟨rfl, hge, hlt, hn⟩
    have hsub : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simp [hge, hlt, hn, hsub]
  · simp [hc]

private theorem flatVectorAdd_mem_eq (B n : Nat) (s : BlockState) (hpid : s.pids 0 = 0)
    (htail : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"out"⟩ o = MemCell.real v)
    (fT fL : BlockState)
    (hfT_mem : fT.mem = fun r o =>
      if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
        MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
      else s.mem r o)
    (hfL_mem : fL.mem = fun r o =>
      if r = ⟨"out"⟩ ∧ o < B then
        if o < n then MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else MemCell.real (s.readMem ⟨"out"⟩ o)
      else s.mem r o) :
    fT.mem = fL.mem := by
  rw [hfT_mem, hfL_mem, hpid]
  funext r o
  by_cases hr : r = ⟨"out"⟩
  · subst hr
    by_cases ho : o < B
    · by_cases hlt : o < n
      · simp [ho, hlt]
      · obtain ⟨v, hv⟩ := htail o (Nat.le_of_not_lt hlt) ho
        have hread : s.readMem ⟨"out"⟩ o = v := by simp [BlockState.readMem, hv]
        simp [ho, hlt, hread, hv]
    · simp [ho]
  · simp [hr]

/-- **Pair 1A (`FlatVectorAdd`, Triton ≡ TileLang `flat_vector_add`):**
For every `n ≤ B < 2^31` and `BlockState s` with `s.pids 0 = 0` whose inactive tail cells
`n ≤ o < B` hold `.real` values (`htail`, capturing the tail-handling contract difference
between Triton's masked store and TileLang's `T.if_then_else` read-back store), Triton
`(FlatVectorAdd.addMaskedIO B n).kernel` and quoted TileLang `flatVectorAddKernel` satisfy
frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem flatVectorAdd_crossFrontend_equiv (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0)
    (htail : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"out"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangFlatVectorAddProjection B n hn hB)
      (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel
      FlatVectorAdd.flatVectorAddKernel .triv s := by
  have hT_low := triton_flatVectorAdd_lower B n
  have hL_low : (tilelangFlatVectorAddProjection B n hn hB).lower FlatVectorAdd.flatVectorAddKernel =
      some (tilelangFlatVectorAddAlg B n) := by simp [tilelangFlatVectorAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_flatVectorAdd_execR B n s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFlatVectorAddAlg_execR .triv B n s
  have hmemEq := flatVectorAdd_mem_eq B n s hpid htail fT fL hfT_mem hfL_mem
  have hT_ports := triton_flatVectorAdd_ports B n
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · have hadT := tritonProjection.adequate _ _ hT_low .triv s
    rw [hfT] at hadT
    cases hsrc : tritonFrontend.run (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel .triv s with
    | none => simp [hsrc] at hadT
    | some v => exact ⟨v, rfl⟩
  · have had := (tilelangFlatVectorAddProjection B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFlatVectorAddFrontend B n).run FlatVectorAdd.flatVectorAddKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-- **Pair 1B (`FlatVectorAdd`, Triton ≡ TileLang `flat_vector_add_commuted`):**
Commuting operands (`y + x`) in TileLang preserves `CrossFrontendEquiv`. -/
theorem flatVectorAddCommuted_crossFrontend_equiv (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0)
    (htail : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"out"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangFlatVectorAddProjection B n hn hB)
      (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel
      FlatVectorAdd.flatVectorAddCommutedKernel .triv s := by
  have hT_low := triton_flatVectorAdd_lower B n
  have hL_low : (tilelangFlatVectorAddProjection B n hn hB).lower FlatVectorAdd.flatVectorAddCommutedKernel =
      some (tilelangFlatVectorAddAlg B n) := by simp [tilelangFlatVectorAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_flatVectorAdd_execR B n s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFlatVectorAddAlg_execR .triv B n s
  have hmemEq := flatVectorAdd_mem_eq B n s hpid htail fT fL hfT_mem hfL_mem
  have hT_ports := triton_flatVectorAdd_ports B n
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · have hadT := tritonProjection.adequate _ _ hT_low .triv s
    rw [hfT] at hadT
    cases hsrc : tritonFrontend.run (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO B n).kernel .triv s with
    | none => simp [hsrc] at hadT
    | some v => exact ⟨v, rfl⟩
  · have had := (tilelangFlatVectorAddProjection B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFlatVectorAddFrontend B n).run FlatVectorAdd.flatVectorAddCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-- **Pair 1C (`FlatVectorAdd`, Triton `optimizedIO` ≡ TileLang `flat_vector_add_commuted`):**
Commuted Triton kernel also satisfies `CrossFrontendEquiv` against commuted TileLang. -/
theorem flatVectorAddOptimized_crossFrontend_equiv (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0)
    (htail : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"out"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangFlatVectorAddProjection B n hn hB)
      (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel
      FlatVectorAdd.flatVectorAddCommutedKernel .triv s := by
  have hT_low := triton_flatVectorAdd_opt_lower B n
  have hL_low : (tilelangFlatVectorAddProjection B n hn hB).lower FlatVectorAdd.flatVectorAddCommutedKernel =
      some (tilelangFlatVectorAddAlg B n) := by simp [tilelangFlatVectorAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_flatVectorAdd_execR B n s
  have hfT_opt : execR .triv (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel.toAlgKernel s = some fT := by
    rw [execR_triv] at hfT ⊢
    change exec (VeriTile.Bench.Examples.FlatVectorAdd.Kernels.optimizedKernel n B).toAlgKernel s = some fT
    rw [VeriTile.Bench.Examples.FlatVectorAdd.optimized_exec]
    exact hfT
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFlatVectorAddAlg_execR .triv B n s
  have hmemEq := flatVectorAdd_mem_eq B n s hpid htail fT fL hfT_mem hfL_mem
  have hT_ports := triton_flatVectorAdd_opt_ports B n
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · have hadT := tritonProjection.adequate _ _ hT_low .triv s
    rw [hfT_opt] at hadT
    cases hsrc : tritonFrontend.run (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO B n).kernel .triv s with
    | none => simp [hsrc] at hadT
    | some v => exact ⟨v, rfl⟩
  · have had := (tilelangFlatVectorAddProjection B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFlatVectorAddFrontend B n).run FlatVectorAdd.flatVectorAddCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT_opt, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-! ## Section 3: Pair 2 — FloatDTypeAdd (`floatAddKernel` & `floatAddCommutedKernel`) -/

/-- Direct AST-driven execution of a bound 1-D TileLang `FloatDTypeAdd` `Program`. -/
def execBoundFloatDTypeAdd (bound : Program) (s : BlockState) : Option BlockState := do
  let gridN ← parseGrid1D bound
  let σ₀ := liftAddDist Bool.false gridN s
  let σ' ← (FloatDTypeAdd.runSchedule .triv bound (List.finRange gridN) σ₀).toOption
  some (projectAddDist s σ')

/-- AST-driven TileLang frontend for `FloatDTypeAdd` (`N := B`). -/
def tilelangFloatDTypeAddFrontend (B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"y"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := do
    let bound ← (p.bind [(`N, .integer B)]).toOption
    execBoundFloatDTypeAdd bound s

/-- Lowered `.real` `AlgKernel` for TileLang `FloatDTypeAdd`. -/
def tilelangFloatDTypeAddAlg (B : Nat) : AlgKernel :=
  ⟨[⟨"x"⟩, ⟨"y"⟩], [⟨"out"⟩],
    [.store .real [B]
      (.region ⟨"out"⟩ (.arange B))
      (.add .real (.consSame .nil)
        (.load .real (.region ⟨"x"⟩ (.arange B)) .none)
        (.load .real (.region ⟨"y"⟩ (.arange B)) .none))
      .none]⟩

theorem tilelangFloatDTypeAddAlg_execR (R : RoundingModel) (B : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangFloatDTypeAddAlg B) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  refine ⟨(TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem ⟨"out"⟩ i.1.val
        (s.readMem ⟨"x"⟩ i.1.val + s.readMem ⟨"y"⟩ i.1.val)) s, ?_, ?_⟩
  · simp [tilelangFloatDTypeAddAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem, MemCell.real]
  · have h := foldl_writeMem_eq s ⟨"out"⟩ B 0
      (fun j => s.readMem ⟨"x"⟩ j.val + s.readMem ⟨"y"⟩ j.val)
    simpa [Nat.zero_add, Nat.zero_le, Nat.sub_zero] using h

private theorem execBoundFloatDTypeAdd_run (B : Nat) (hB : B ≤ 2 ^ 31)
    (commuted : Bool) (s : BlockState) :
    let bound := if commuted then FloatDTypeAdd.floatAddCommutedBound B
                 else FloatDTypeAdd.floatAddBound B
    ∃ f, execBoundFloatDTypeAdd bound s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ j.val
  let ys : Fin B → ℝ := fun j => s.readMem ⟨"y"⟩ j.val
  let σ₀ := liftAddDist Bool.false B s
  cases commuted
  · have hgrid : parseGrid1D (FloatDTypeAdd.floatAddBound B) = some B := rfl
    obtain ⟨σ', hrun, hout, hframe⟩ :=
      FloatDTypeAdd.float_add_grid .triv B hB xs ys
        (List.finRange B) (List.nodup_finRange B) (fun i => List.mem_finRange i)
        σ₀ (liftAddDist_numRanks Bool.false B s)
        (fun i => liftAddDist_X Bool.false B s i.val)
        (fun i => liftAddDist_Y Bool.false B s i.val)
    refine ⟨projectAddDist s σ', ?_, ?_⟩
    · unfold execBoundFloatDTypeAdd
      simp only [Bool.false_eq_true, ↓reduceIte, hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
    · funext r o
      unfold projectAddDist; dsimp only
      by_cases hr : r = ⟨"out"⟩
      · subst hr; simp only [↓reduceIte, true_and]
        by_cases ho : o < B
        · simp only [ho, ↓reduceIte]
          have hc := hout ⟨o, ho⟩
          change (match σ'.cell (FloatDTypeAdd.addr `Out o) with | ⟨.nat, _⟩ => s.mem ⟨"out"⟩ o | c => c.eraseDType) = _
          rw [hc]; rfl
        · simp only [ho, ↓reduceIte]
          have hfr := hframe `Out o (fun i => addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
          change (match σ'.cell (FloatDTypeAdd.addr `Out o) with | ⟨.nat, _⟩ => s.mem ⟨"out"⟩ o | c => c.eraseDType) = _
          rw [hfr]; exact congrArg (fun c => match c with | ⟨.nat, _⟩ => s.mem ⟨"out"⟩ o | c => c.eraseDType)
            (liftAddDist_Out_false B s o)
      · simp [hr]
  · have hgrid : parseGrid1D (FloatDTypeAdd.floatAddCommutedBound B) = some B := rfl
    obtain ⟨σ', hrun, hout, hframe⟩ :=
      FloatDTypeAdd.float_add_commuted_grid .triv B hB xs ys
        (List.finRange B) (List.nodup_finRange B) (fun i => List.mem_finRange i)
        σ₀ (liftAddDist_numRanks Bool.false B s)
        (fun i => liftAddDist_X Bool.false B s i.val)
        (fun i => liftAddDist_Y Bool.false B s i.val)
    refine ⟨projectAddDist s σ', ?_, ?_⟩
    · unfold execBoundFloatDTypeAdd
      simp only [↓reduceIte, hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
    · funext r o
      unfold projectAddDist; dsimp only
      by_cases hr : r = ⟨"out"⟩
      · subst hr; simp only [↓reduceIte, true_and]
        by_cases ho : o < B
        · simp only [ho, ↓reduceIte]
          have hc := hout ⟨o, ho⟩
          change (match σ'.cell (FloatDTypeAdd.addr `Out o) with | ⟨.nat, _⟩ => s.mem ⟨"out"⟩ o | c => c.eraseDType) = _
          rw [hc]; rfl
        · simp only [ho, ↓reduceIte]
          have hfr := hframe `Out o (fun i => addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
          change (match σ'.cell (FloatDTypeAdd.addr `Out o) with | ⟨.nat, _⟩ => s.mem ⟨"out"⟩ o | c => c.eraseDType) = _
          rw [hfr]; exact congrArg (fun c => match c with | ⟨.nat, _⟩ => s.mem ⟨"out"⟩ o | c => c.eraseDType)
            (liftAddDist_Out_false B s o)
      · simp [hr]

/-- Non-vacuous AST-driven `Projection` for `floatAddKernel` and `floatAddCommutedKernel`. -/
def tilelangFloatDTypeAddProjection (B : Nat) (hB : B ≤ 2 ^ 31) :
    Projection (tilelangFloatDTypeAddFrontend B) where
  lower p :=
    open Classical in
    if p = FloatDTypeAdd.floatAddKernel ∨ p = FloatDTypeAdd.floatAddCommutedKernel then
      some (tilelangFloatDTypeAddAlg B)
    else none
  ports p k h := by
    by_cases hp : p = FloatDTypeAdd.floatAddKernel ∨ p = FloatDTypeAdd.floatAddCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = FloatDTypeAdd.floatAddKernel ∨ p = FloatDTypeAdd.floatAddCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangFloatDTypeAddAlg_execR R B s
      rcases hp with rfl | rfl
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundFloatDTypeAdd_run B hB Bool.false s
        have hsrc : (tilelangFloatDTypeAddFrontend B).run FloatDTypeAdd.floatAddKernel R s = some fS := by
          change ((FloatDTypeAdd.floatAddKernel.bind [(`N, .integer B)]).toOption.bind
            (fun bound => execBoundFloatDTypeAdd bound s)) = some fS
          rw [FloatDTypeAdd.floatAddKernel_bind]; exact hfS
        rw [hfA, hsrc]; simp only [Option.map_some, hfA_mem, hfS_mem]
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundFloatDTypeAdd_run B hB Bool.true s
        have hsrc : (tilelangFloatDTypeAddFrontend B).run FloatDTypeAdd.floatAddCommutedKernel R s = some fS := by
          change ((FloatDTypeAdd.floatAddCommutedKernel.bind [(`N, .integer B)]).toOption.bind
            (fun bound => execBoundFloatDTypeAdd bound s)) = some fS
          rw [FloatDTypeAdd.floatAddCommutedKernel_bind]; exact hfS
        rw [hfA, hsrc]; simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

private theorem triton_floatDTypeAdd_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO B).kernel =
      some (VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel "x" "y" "out" B).toAlgKernel := by
  change (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO B).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO,
      VeriTile.Bench.Examples.FloatDTypeAddCorrect.real_projection]
  rfl

private theorem triton_floatDTypeAdd_opt_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO B).kernel =
      some (VeriTile.Bench.Examples.VectorAdd.Kernels.optimizedKernel B).toAlgKernel := by
  change (VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO B).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO,
      VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimized_projection]
  rfl

private theorem triton_floatDTypeAdd_ports (B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO B).kernel = [⟨"x"⟩, ⟨"y"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO B).kernel = [⟨"out"⟩] := by
  have hp := triton_floatDTypeAdd_lower B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

private theorem triton_floatDTypeAdd_opt_ports (B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO B).kernel = [⟨"x"⟩, ⟨"y"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO B).kernel = [⟨"out"⟩] := by
  have hp := triton_floatDTypeAdd_opt_lower B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.VectorAdd.Kernels.optimizedKernel,
      VeriTile.Bench.Examples.VectorAdd.Kernels.add_commuted_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

private theorem triton_vadd_alg_execR (B : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel "x" "y" "out" B).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt,
    Tile.bop, NumericDType.add, NumericDType.mul]
  rw [foldl_writeMem_eq (f := fun j : Fin B =>
    s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val) + s.readMem ⟨"y"⟩ (s.pids 0 * B + j.val))]
  funext r o
  by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
  · rcases hc with ⟨rfl, hge, hlt⟩
    have hsub : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simp [hge, hlt, hsub]
  · simp [hc]

private theorem triton_vadd_opt_alg_execR (B : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.VectorAdd.Kernels.optimizedKernel B).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.VectorAdd.Kernels.optimizedKernel,
    VeriTile.Bench.Examples.VectorAdd.Kernels.add_commuted_kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt,
    Tile.bop, NumericDType.add, NumericDType.mul]
  rw [foldl_writeMem_eq (f := fun j : Fin B =>
    s.readMem ⟨"y"⟩ (s.pids 0 * B + j.val) + s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))]
  funext r o
  by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
  · rcases hc with ⟨rfl, hge, hlt⟩
    have hsub : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simp [hge, hlt, hsub, add_comm]
  · simp [hc]

/-- **Pair 2A (`FloatDTypeAdd`, Triton ≡ TileLang `float_add`):**
For every `B ≤ 2^31` and `BlockState s` with `s.pids 0 = 0`, Triton
`(FloatDTypeAddCorrect.floatAddIO B).kernel` and quoted TileLang `floatAddKernel` satisfy
frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem floatDTypeAdd_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangFloatDTypeAddProjection B hB)
      (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO B).kernel
      FloatDTypeAdd.floatAddKernel .triv s := by
  have hT_low := triton_floatDTypeAdd_lower B
  have hL_low : (tilelangFloatDTypeAddProjection B hB).lower FloatDTypeAdd.floatAddKernel =
      some (tilelangFloatDTypeAddAlg B) := by simp [tilelangFloatDTypeAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_vadd_alg_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFloatDTypeAddAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by rw [hfT_mem, hfL_mem, hpid]; funext r o; simp
  have hT_ports := triton_floatDTypeAdd_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by change (tritonProjection.lower _).bind (fun k => execR .triv k s) = some fT; rw [hT_low]; exact hfT⟩
  · have had := (tilelangFloatDTypeAddProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFloatDTypeAddFrontend B).run FloatDTypeAdd.floatAddKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-- **Pair 2B (`FloatDTypeAdd`, Triton ≡ TileLang `float_add_commuted`):**
Commuting operands (`y + x`) in TileLang preserves `CrossFrontendEquiv`. -/
theorem floatDTypeAddCommuted_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangFloatDTypeAddProjection B hB)
      (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO B).kernel
      FloatDTypeAdd.floatAddCommutedKernel .triv s := by
  have hT_low := triton_floatDTypeAdd_lower B
  have hL_low : (tilelangFloatDTypeAddProjection B hB).lower FloatDTypeAdd.floatAddCommutedKernel =
      some (tilelangFloatDTypeAddAlg B) := by simp [tilelangFloatDTypeAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_vadd_alg_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFloatDTypeAddAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by rw [hfT_mem, hfL_mem, hpid]; funext r o; simp
  have hT_ports := triton_floatDTypeAdd_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by change (tritonProjection.lower _).bind (fun k => execR .triv k s) = some fT; rw [hT_low]; exact hfT⟩
  · have had := (tilelangFloatDTypeAddProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFloatDTypeAddFrontend B).run FloatDTypeAdd.floatAddCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-- **Pair 2C (`FloatDTypeAdd`, Triton `optimizedIO` ≡ TileLang `float_add_commuted`):**
Commuted Triton kernel also satisfies `CrossFrontendEquiv` against commuted TileLang. -/
theorem floatDTypeAddOptimized_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangFloatDTypeAddProjection B hB)
      (VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO B).kernel
      FloatDTypeAdd.floatAddCommutedKernel .triv s := by
  have hT_low := triton_floatDTypeAdd_opt_lower B
  have hL_low : (tilelangFloatDTypeAddProjection B hB).lower FloatDTypeAdd.floatAddCommutedKernel =
      some (tilelangFloatDTypeAddAlg B) := by simp [tilelangFloatDTypeAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_vadd_opt_alg_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFloatDTypeAddAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by rw [hfT_mem, hfL_mem, hpid]; funext r o; simp
  have hT_ports := triton_floatDTypeAdd_opt_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by change (tritonProjection.lower _).bind (fun k => execR .triv k s) = some fT; rw [hT_low]; exact hfT⟩
  · have had := (tilelangFloatDTypeAddProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFloatDTypeAddFrontend B).run FloatDTypeAdd.floatAddCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-! ## Section 4: Pair 3 — AdamUpdateGridLaunch (`adamUpdateKernel` & `adamUpdateCommutedKernel`) -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang `AdamUpdate`.
`P[0..gridN-1]` and `ExpAvg[0..gridN-1]` carry `.fp32` values from `"p"` and `"exp_avg"`;
`Grad` carries `"grad"`; `Params[0..3]` carry `[lr, wd, beta1, beta2]`; exterior cells
(`off ≥ gridN`) and `POut` carry the `.nat` sentinel so exterior cells project back verbatim. -/
def liftAdamDist (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`P : Lean.Name).toString⟩ then
          if p.offset < gridN then .of .fp32 (some (s.readMem ⟨"p"⟩ p.offset))
          else .of .nat 0
        else if p.region = ⟨(`Grad : Lean.Name).toString⟩ then
          .of .fp32 (some (s.readMem ⟨"grad"⟩ p.offset))
        else if p.region = ⟨(`ExpAvg : Lean.Name).toString⟩ then
          if p.offset < gridN then .of .fp32 (some (s.readMem ⟨"exp_avg"⟩ p.offset))
          else .of .nat 0
        else if p.region = ⟨(`Params : Lean.Name).toString⟩ then
          if p.offset = 0 then .of .fp32 (some lr)
          else if p.offset = 1 then .of .fp32 (some wd)
          else if p.offset = 2 then .of .fp32 (some beta1)
          else if p.offset = 3 then .of .fp32 (some beta2)
          else .of .nat 0
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `P` and `ExpAvg` cells written by TileLang back onto `"p"` and `"exp_avg"`
in `BlockState`, omitting the auxiliary return mirror `POut` to match Triton's 2-output ABI. -/
def projectAdamDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"p"⟩ then
        match σ'.cell (AdamUpdate.addr `P o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else if r = ⟨"exp_avg"⟩ then
        match σ'.cell (AdamUpdate.addr `ExpAvg o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftAdamDist_numRanks (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState) :
    0 < (liftAdamDist lr wd beta1 beta2 gridN s).numRanks := by
  simp [liftAdamDist, DistState.single]

private theorem liftAdamDist_P_lt (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState)
    (o : Nat) (ho : o < gridN) :
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `P o) =
      .of .fp32 (some (s.readMem ⟨"p"⟩ o)) := by
  simp [liftAdamDist, AdamUpdate.addr, ho]

private theorem liftAdamDist_P_ge (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState)
    (o : Nat) (ho : ¬ o < gridN) :
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `P o) = .of .nat 0 := by
  simp [liftAdamDist, AdamUpdate.addr, ho]

private theorem liftAdamDist_Grad (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `Grad o) =
      .of .fp32 (some (s.readMem ⟨"grad"⟩ o)) := by
  simp [liftAdamDist, AdamUpdate.addr, regName_ne `Grad `P DSL.atomicName_toString_ne]

private theorem liftAdamDist_ExpAvg_lt (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState)
    (o : Nat) (ho : o < gridN) :
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `ExpAvg o) =
      .of .fp32 (some (s.readMem ⟨"exp_avg"⟩ o)) := by
  simp [liftAdamDist, AdamUpdate.addr, ho,
    regName_ne `ExpAvg `P DSL.atomicName_toString_ne,
    regName_ne `ExpAvg `Grad DSL.atomicName_toString_ne]

private theorem liftAdamDist_ExpAvg_ge (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState)
    (o : Nat) (ho : ¬ o < gridN) :
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `ExpAvg o) = .of .nat 0 := by
  simp [liftAdamDist, AdamUpdate.addr, ho,
    regName_ne `ExpAvg `P DSL.atomicName_toString_ne,
    regName_ne `ExpAvg `Grad DSL.atomicName_toString_ne]

private theorem liftAdamDist_Params (lr wd beta1 beta2 : ℝ) (gridN : Nat) (s : BlockState) :
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `Params 0) = .of .fp32 (some lr) ∧
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `Params 1) = .of .fp32 (some wd) ∧
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `Params 2) = .of .fp32 (some beta1) ∧
    (liftAdamDist lr wd beta1 beta2 gridN s).cell (AdamUpdate.addr `Params 3) = .of .fp32 (some beta2) := by
  have h1 := regName_ne `Params `P DSL.atomicName_toString_ne
  have h2 := regName_ne `Params `Grad DSL.atomicName_toString_ne
  have h3 := regName_ne `Params `ExpAvg DSL.atomicName_toString_ne
  refine ⟨by simp [liftAdamDist, AdamUpdate.addr, h1, h2, h3],
          by simp [liftAdamDist, AdamUpdate.addr, h1, h2, h3],
          by simp [liftAdamDist, AdamUpdate.addr, h1, h2, h3],
          by simp [liftAdamDist, AdamUpdate.addr, h1, h2, h3]⟩

/-- Direct AST-driven execution of a bound 1-D TileLang `AdamUpdate` `Program`. -/
def execBoundAdamUpdate (lr wd beta1 beta2 : ℝ) (bound : Program) (s : BlockState) : Option BlockState := do
  let gridN ← parseGrid1D bound
  let σ₀ := liftAdamDist lr wd beta1 beta2 gridN s
  let σ' ← (AdamUpdate.runSchedule .triv bound (List.finRange gridN) σ₀).toOption
  some (projectAdamDist s σ')

/-- AST-driven TileLang frontend for `AdamUpdateGridLaunch` (`M := B`, `N := n`). -/
def tilelangAdamUpdateFrontend (lr wd beta1 beta2 : ℝ) (B n : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"p"⟩, ⟨"grad"⟩, ⟨"exp_avg"⟩]
  outputs _ := [⟨"p"⟩, ⟨"exp_avg"⟩]
  run p _ s := do
    let bound ← (p.bind [(`M, .integer B), (`N, .integer n)]).toOption
    execBoundAdamUpdate lr wd beta1 beta2 bound s

/-- Lowered `.real` `AlgKernel` for TileLang `AdamUpdate`: on `o < n` updates `"p"` with
`lionParam` and `"exp_avg"` with `lionMomentum`, on `n ≤ o < B` rewrites `"p"` / `"exp_avg"`
with their initial `.real` values, and leaves `o ≥ B` untouched. -/
def tilelangAdamUpdateAlg (lr wd beta1 beta2 : ℝ) (B n : Nat) : AlgKernel :=
  let cond : Op .bool [B] := .lt .nat .scalarR (.arange B) (.constNat n)
  let p : Op .real [B] := .load .real (.region ⟨"p"⟩ (.arange B)) .none
  let g : Op .real [B] := .load .real (.region ⟨"grad"⟩ (.arange B)) .none
  let ea : Op .real [B] := .load .real (.region ⟨"exp_avg"⟩ (.arange B)) .none
  let diff : Op .real [B] := .sub .real (.consSame .nil) ea g
  let upd : Op .real [B] := .add .real (.consSame .nil) (.mul .real .scalarR diff (.const beta1)) g
  let step : Op .real [B] :=
    .where (.ne .real .scalarR upd (.const 0))
      (.where (.gt .real .scalarR upd (.const 0)) (.full [B] (.const (-lr))) (.full [B] (.const lr)))
      (.full [B] (.const 0))
  let pNew : Op .real [B] :=
    .add .real (.consSame .nil) (.mul .real .scalarR p (.const (1 - lr * wd))) step
  let eaNew : Op .real [B] :=
    .add .real (.consSame .nil) (.mul .real .scalarR diff (.const beta2)) g
  ⟨[⟨"p"⟩, ⟨"grad"⟩, ⟨"exp_avg"⟩], [⟨"p"⟩, ⟨"exp_avg"⟩],
    [.assign .real [B] "p_out" (.where cond pNew p),
     .assign .real [B] "ea_out" (.where cond eaNew ea),
     .store .real [B] (.region ⟨"p"⟩ (.arange B)) (.ref .real [B] "p_out") .none,
     .store .real [B] (.region ⟨"exp_avg"⟩ (.arange B)) (.ref .real [B] "ea_out") .none]⟩

private theorem lion_branch_eq_lionParam (p m g lr wd beta1 : ℝ) :
    let d := (m - g) * beta1 + g
    p * (1 - lr * wd) + (if d ≠ 0 then if 0 < d then -lr else lr else 0) =
      TiledOptimizer.lionParam p m g lr wd beta1 := by
  intro d
  have hd : d = TiledOptimizer.lionUpdateDir m g beta1 := by
    simp only [d, TiledOptimizer.lionUpdateDir]; ring
  rw [TiledOptimizer.lionParam, ← hd]
  rcases lt_trichotomy d 0 with h | h | h
  · rw [if_pos h.ne, if_neg (not_lt.mpr h.le), Real.sign_of_neg h]; ring
  · rw [h, if_neg (not_not.mpr rfl), Real.sign_zero]; ring
  · rw [if_pos h.ne', if_pos h, Real.sign_of_pos h]; ring

private theorem lion_mom_eq (m g beta2 : ℝ) :
    (m - g) * beta2 + g = TiledOptimizer.lionMomentum m g beta2 := by
  simp only [TiledOptimizer.lionMomentum]; ring

private theorem writeMemTypedR_real (R : RoundingModel) (s : BlockState) (r : RegionName)
    (o : Nat) (v : WithBot ℝ) :
    BlockState.writeMemTypedR R s .real r o v = s.writeMem r o (WithBot.unbotD 0 v) := rfl

private theorem foldl_writeMem_regs (s : BlockState) (r : RegionName) (B : Nat)
    (f : TileIndex [B] → ℝ) :
    ((TileShape.allIndices [B]).foldl (fun acc i => acc.writeMem r i.1.val (f i)) s).regs = s.regs := by
  suffices ∀ (l : List (TileIndex [B])) (st : BlockState),
      (l.foldl (fun acc i => acc.writeMem r i.1.val (f i)) st).regs = st.regs from this _ _
  intro l; induction l with
  | nil => intro _; rfl
  | cons _ _ ih => intro st; exact ih _

private theorem foldl_writeMem_eq_idx (s : BlockState) (r : RegionName) (B : Nat)
    (f : TileIndex [B] → ℝ) :
    ((TileShape.allIndices [B]).foldl (fun acc i => acc.writeMem r i.1.val (f i)) s).mem =
    fun reg o =>
      if h : reg = r ∧ o < B then MemCell.real (f ⟨⟨o, h.2⟩, ()⟩) else s.mem reg o := by
  have h := foldl_writeMem_eq s r B 0 (fun j => f ⟨j, ()⟩)
  simpa [Nat.zero_add] using h

private theorem foldl_writeMem_masked_eq_idx (s : BlockState) (outReg : RegionName)
    (n B base : Nat) (f : TileIndex [B] → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) =>
        if base + i.1.val < n then acc.writeMem outReg (base + i.1.val) (f i) else acc) s).mem =
    fun r o =>
      if h : r = outReg ∧ base ≤ o ∧ o < base + B ∧ o < n then
        MemCell.real (f ⟨⟨o - base, by omega⟩, ()⟩)
      else s.mem r o :=
  foldl_writeMem_masked_eq s outReg n B base (fun j => f ⟨j, ()⟩)

open Classical in
private theorem lion_option_eq_lionParam (p m g lr wd beta1 : ℝ) :
    let d := (m - g) * beta1 + g
    WithBot.unbotD (0 : ℝ)
      (Option.map (fun b => p * (1 - lr * wd) + b)
        (if (d : WithBot ℝ) = (0 : WithBot ℝ) then some 0
         else if (0 : WithBot ℝ) < (d : WithBot ℝ) then some (-lr)
         else some lr)) =
    TiledOptimizer.lionParam p m g lr wd beta1 := by
  intro d
  have hbr := lion_branch_eq_lionParam p m g lr wd beta1
  by_cases h0 : d = 0
  · have h1 : (d : WithBot ℝ) = (0 : WithBot ℝ) := by rw [h0]; rfl
    simp only [h1, ↓reduceIte, Option.map_some]
    simpa [d, h0] using hbr
  · have h1 : ¬ ((d : WithBot ℝ) = (0 : WithBot ℝ)) := fun h => h0 (WithBot.coe_eq_coe.mp h)
    simp only [h1, ↓reduceIte]
    by_cases hpos : 0 < d
    · have h2 : (0 : WithBot ℝ) < (d : WithBot ℝ) := WithBot.coe_lt_coe.mpr hpos
      simp only [h2, ↓reduceIte, Option.map_some]
      simpa [d, h0, hpos] using hbr
    · have h2 : ¬ ((0 : WithBot ℝ) < (d : WithBot ℝ)) := fun h => hpos (WithBot.coe_lt_coe.mp h)
      simp only [h2, ↓reduceIte, Option.map_some]
      simpa [d, h0, hpos] using hbr

theorem tilelangAdamUpdateAlg_execR (R : RoundingModel) (lr wd beta1 beta2 : ℝ)
    (B n : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangAdamUpdateAlg lr wd beta1 beta2 B n) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"p"⟩ ∧ o < B then
          if o < n then
            MemCell.real (TiledOptimizer.lionParam (s.readMem ⟨"p"⟩ o) (s.readMem ⟨"exp_avg"⟩ o)
              (s.readMem ⟨"grad"⟩ o) lr wd beta1)
          else MemCell.real (s.readMem ⟨"p"⟩ o)
        else if r = ⟨"exp_avg"⟩ ∧ o < B then
          if o < n then
            MemCell.real (TiledOptimizer.lionMomentum (s.readMem ⟨"exp_avg"⟩ o)
              (s.readMem ⟨"grad"⟩ o) beta2)
          else MemCell.real (s.readMem ⟨"exp_avg"⟩ o)
        else s.mem r o := by
  have hp_ne_ea : (⟨"p"⟩ : RegionName) ≠ ⟨"exp_avg"⟩ := by decide
  simp [tilelangAdamUpdateAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.bop, Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
    NumericDType.add, NumericDType.sub, NumericDType.mul,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.ne,
    writeMemTypedR_real]
  rw [foldl_writeMem_eq_idx, foldl_writeMem_eq_idx]
  funext r o
  by_cases hEA : r = ⟨"exp_avg"⟩ ∧ o < B
  · rcases hEA with ⟨rfl, ho⟩
    simp only [hp_ne_ea.symm, false_and, ↓reduceIte, ho, and_self, ↓reduceDIte]
    by_cases hlt : o < n
    · simp only [hlt, ↓reduceIte, lion_mom_eq]; rfl
    · simp only [hlt, ↓reduceIte]; rfl
  · simp only [hEA, ↓reduceDIte, ↓reduceIte]
    by_cases hP : r = ⟨"p"⟩ ∧ o < B
    · rcases hP with ⟨rfl, ho⟩
      simp only [ho, and_self, ↓reduceDIte, ↓reduceIte]
      by_cases hlt : o < n
      · simp only [hlt, ↓reduceIte]
        congr 1
        exact lion_option_eq_lionParam (s.readMem ⟨"p"⟩ o) (s.readMem ⟨"exp_avg"⟩ o)
          (s.readMem ⟨"grad"⟩ o) lr wd beta1
      · simp only [hlt, ↓reduceIte]; rfl
    · simp only [hP, ↓reduceDIte, ↓reduceIte, BlockState.setReg_mem]

private theorem execBoundAdamUpdate_run (lr wd beta1 beta2 : ℝ) (B n : Nat)
    (hn : n ≤ B) (hB : B < 2 ^ 31) (commuted : Bool) (s : BlockState) :
    let bound := if commuted then AdamUpdate.adamUpdateCommutedBound B n
                 else AdamUpdate.adamUpdateBound B n
    ∃ f, execBoundAdamUpdate lr wd beta1 beta2 bound s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"p"⟩ ∧ o < B then
          if o < n then
            MemCell.real (TiledOptimizer.lionParam (s.readMem ⟨"p"⟩ o) (s.readMem ⟨"exp_avg"⟩ o)
              (s.readMem ⟨"grad"⟩ o) lr wd beta1)
          else MemCell.real (s.readMem ⟨"p"⟩ o)
        else if r = ⟨"exp_avg"⟩ ∧ o < B then
          if o < n then
            MemCell.real (TiledOptimizer.lionMomentum (s.readMem ⟨"exp_avg"⟩ o)
              (s.readMem ⟨"grad"⟩ o) beta2)
          else MemCell.real (s.readMem ⟨"exp_avg"⟩ o)
        else s.mem r o := by
  let pInit : Fin B → ℝ := fun j => s.readMem ⟨"p"⟩ j.val
  let gs : Fin n → ℝ := fun j => s.readMem ⟨"grad"⟩ j.val
  let eaInit : Fin B → ℝ := fun j => s.readMem ⟨"exp_avg"⟩ j.val
  let σ₀ := liftAdamDist lr wd beta1 beta2 B s
  rcases liftAdamDist_Params lr wd beta1 beta2 B s with ⟨hlr, hwd, hb1, hb2⟩
  have hP_EA : ∀ k l, AdamUpdate.addr `P k ≠ AdamUpdate.addr `ExpAvg l :=
    fun k l => addr_ne_of_region `P `ExpAvg DSL.atomicName_toString_ne
  have hP_PO : ∀ k l, AdamUpdate.addr `P k ≠ AdamUpdate.addr `POut l :=
    fun k l => addr_ne_of_region `P `POut DSL.atomicName_toString_ne
  have hEA_PO : ∀ k l, AdamUpdate.addr `ExpAvg k ≠ AdamUpdate.addr `POut l :=
    fun k l => addr_ne_of_region `ExpAvg `POut DSL.atomicName_toString_ne
  cases commuted
  · have hgrid : parseGrid1D (AdamUpdate.adamUpdateBound B n) = some B := rfl
    obtain ⟨σ', hrun, hpOut, heaOut, _, hframe⟩ :=
      AdamUpdate.adam_update_grid .triv B n hn hB lr wd beta1 beta2 pInit gs eaInit
        (List.finRange B) (List.nodup_finRange B) (fun i => List.mem_finRange i)
        σ₀ (liftAdamDist_numRanks lr wd beta1 beta2 B s)
        hlr hwd hb1 hb2
        (fun i => liftAdamDist_P_lt lr wd beta1 beta2 B s i.val i.isLt)
        (fun i => liftAdamDist_Grad lr wd beta1 beta2 B s i.val)
        (fun i => liftAdamDist_ExpAvg_lt lr wd beta1 beta2 B s i.val i.isLt)
    refine ⟨projectAdamDist s σ', ?_, ?_⟩
    · unfold execBoundAdamUpdate
      simp only [Bool.false_eq_true, ↓reduceIte, hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
    · funext r o
      unfold projectAdamDist; dsimp only
      by_cases hrP : r = ⟨"p"⟩
      · subst hrP; simp only [↓reduceIte, true_and]
        by_cases ho : o < B
        · simp only [ho, ↓reduceIte]
          have hc := hpOut ⟨o, ho⟩
          by_cases hlt : o < n
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
        · simp only [ho, ↓reduceIte]
          have hfr := hframe (AdamUpdate.addr `P o) (fun i =>
            ⟨addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)), hP_EA _ _, hP_PO _ _⟩)
          rw [hfr, liftAdamDist_P_ge lr wd beta1 beta2 B s o ho]
          have hpne : (⟨"p"⟩ : RegionName) ≠ ⟨"exp_avg"⟩ := by decide
          simp only [hpne, false_and, ↓reduceIte]; rfl
      · simp only [hrP, ↓reduceIte, false_and]
        by_cases hrEA : r = ⟨"exp_avg"⟩
        · subst hrEA; simp only [↓reduceIte, true_and]
          by_cases ho : o < B
          · simp only [ho, ↓reduceIte]
            have hc := heaOut ⟨o, ho⟩
            by_cases hlt : o < n
            · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
            · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
          · simp only [ho, ↓reduceIte]
            have hfr := hframe (AdamUpdate.addr `ExpAvg o) (fun i =>
              ⟨(hP_EA _ _).symm, addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)), hEA_PO _ _⟩)
            rw [hfr, liftAdamDist_ExpAvg_ge lr wd beta1 beta2 B s o ho]; rfl
        · simp [hrEA]
  · have hgrid : parseGrid1D (AdamUpdate.adamUpdateCommutedBound B n) = some B := rfl
    obtain ⟨σ', hrun, hpOut, heaOut, _, hframe⟩ :=
      AdamUpdate.adam_update_commuted_grid .triv B n hn hB lr wd beta1 beta2 pInit gs eaInit
        (List.finRange B) (List.nodup_finRange B) (fun i => List.mem_finRange i)
        σ₀ (liftAdamDist_numRanks lr wd beta1 beta2 B s)
        hlr hwd hb1 hb2
        (fun i => liftAdamDist_P_lt lr wd beta1 beta2 B s i.val i.isLt)
        (fun i => liftAdamDist_Grad lr wd beta1 beta2 B s i.val)
        (fun i => liftAdamDist_ExpAvg_lt lr wd beta1 beta2 B s i.val i.isLt)
    refine ⟨projectAdamDist s σ', ?_, ?_⟩
    · unfold execBoundAdamUpdate
      simp only [↓reduceIte, hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
    · funext r o
      unfold projectAdamDist; dsimp only
      by_cases hrP : r = ⟨"p"⟩
      · subst hrP; simp only [↓reduceIte, true_and]
        by_cases ho : o < B
        · simp only [ho, ↓reduceIte]
          have hc := hpOut ⟨o, ho⟩
          by_cases hlt : o < n
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
          · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
        · simp only [ho, ↓reduceIte]
          have hfr := hframe (AdamUpdate.addr `P o) (fun i =>
            ⟨addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)), hP_EA _ _, hP_PO _ _⟩)
          rw [hfr, liftAdamDist_P_ge lr wd beta1 beta2 B s o ho]
          have hpne : (⟨"p"⟩ : RegionName) ≠ ⟨"exp_avg"⟩ := by decide
          simp only [hpne, false_and, ↓reduceIte]; rfl
      · simp only [hrP, ↓reduceIte, false_and]
        by_cases hrEA : r = ⟨"exp_avg"⟩
        · subst hrEA; simp only [↓reduceIte, true_and]
          by_cases ho : o < B
          · simp only [ho, ↓reduceIte]
            have hc := heaOut ⟨o, ho⟩
            by_cases hlt : o < n
            · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
            · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢; rw [hc]; rfl
          · simp only [ho, ↓reduceIte]
            have hfr := hframe (AdamUpdate.addr `ExpAvg o) (fun i =>
              ⟨(hP_EA _ _).symm, addr_ne_of_offset (fun heq => ho (heq ▸ i.isLt)), hEA_PO _ _⟩)
            rw [hfr, liftAdamDist_ExpAvg_ge lr wd beta1 beta2 B s o ho]; rfl
        · simp [hrEA]

/-- Non-vacuous AST-driven `Projection` for `adamUpdateKernel` and `adamUpdateCommutedKernel`. -/
def tilelangAdamUpdateProjection (lr wd beta1 beta2 : ℝ) (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31) :
    Projection (tilelangAdamUpdateFrontend lr wd beta1 beta2 B n) where
  lower p :=
    open Classical in
    if p = AdamUpdate.adamUpdateKernel ∨ p = AdamUpdate.adamUpdateCommutedKernel then
      some (tilelangAdamUpdateAlg lr wd beta1 beta2 B n)
    else none
  ports p k h := by
    by_cases hp : p = AdamUpdate.adamUpdateKernel ∨ p = AdamUpdate.adamUpdateCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = AdamUpdate.adamUpdateKernel ∨ p = AdamUpdate.adamUpdateCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangAdamUpdateAlg_execR R lr wd beta1 beta2 B n s
      rcases hp with rfl | rfl
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundAdamUpdate_run lr wd beta1 beta2 B n hn hB Bool.false s
        have hsrc : (tilelangAdamUpdateFrontend lr wd beta1 beta2 B n).run AdamUpdate.adamUpdateKernel R s = some fS := by
          change ((AdamUpdate.adamUpdateKernel.bind [(`M, .integer B), (`N, .integer n)]).toOption.bind
            (fun bound => execBoundAdamUpdate lr wd beta1 beta2 bound s)) = some fS
          rw [AdamUpdate.adamUpdateKernel_bind]; exact hfS
        rw [hfA, hsrc]; simp only [Option.map_some, hfA_mem, hfS_mem]
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundAdamUpdate_run lr wd beta1 beta2 B n hn hB Bool.true s
        have hsrc : (tilelangAdamUpdateFrontend lr wd beta1 beta2 B n).run AdamUpdate.adamUpdateCommutedKernel R s = some fS := by
          change ((AdamUpdate.adamUpdateCommutedKernel.bind [(`M, .integer B), (`N, .integer n)]).toOption.bind
            (fun bound => execBoundAdamUpdate lr wd beta1 beta2 bound s)) = some fS
          rw [AdamUpdate.adamUpdateCommutedKernel_bind]; exact hfS
        rw [hfA, hsrc]; simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

private theorem triton_adamIO_lower (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel =
      some (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO,
      VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.update_fn_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
  rw [hp]; rfl

private theorem triton_adamIO_opt_lower (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel =
      some (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO,
      VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.optimizedKernel,
      VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.commuted_updateKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
  rw [hp]; rfl

private theorem triton_adamIO_ports (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel =
      [⟨"p"⟩, ⟨"grad"⟩, ⟨"exp_avg"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel =
      [⟨"p"⟩, ⟨"exp_avg"⟩] := by
  have hp := triton_adamIO_lower lr wd beta1 beta2 n B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO,
      VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.update_fn_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

private theorem triton_adamIO_opt_ports (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel =
      [⟨"p"⟩, ⟨"grad"⟩, ⟨"exp_avg"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel =
      [⟨"p"⟩, ⟨"exp_avg"⟩] := by
  have hp := triton_adamIO_opt_lower lr wd beta1 beta2 n B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO,
      VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.optimizedKernel,
      VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.commuted_updateKernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

theorem triton_adamIO_execR (lr wd beta1 beta2 : ℝ) (n B : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"p"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
          MemCell.real (TiledOptimizer.lionParam (s.readMem ⟨"p"⟩ o) (s.readMem ⟨"exp_avg"⟩ o)
            (s.readMem ⟨"grad"⟩ o) lr wd beta1)
        else if r = ⟨"exp_avg"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
          MemCell.real (TiledOptimizer.lionMomentum (s.readMem ⟨"exp_avg"⟩ o)
            (s.readMem ⟨"grad"⟩ o) beta2)
        else s.mem r o := by
  have hp_ne_ea : (⟨"p"⟩ : RegionName) ≠ ⟨"exp_avg"⟩ := by decide
  rw [execR_triv]
  obtain ⟨f, hf, hP, hEA, hFrame⟩ :=
    VeriTile.Bench.Examples.AdamUpdateGridLaunch.update_fn_kernel_region_run
      lr wd beta1 beta2 n B s
      (fun j => s.readMem ⟨"p"⟩ (s.pid * B + j.val))
      (fun j => s.readMem ⟨"grad"⟩ (s.pid * B + j.val))
      (fun j => s.readMem ⟨"exp_avg"⟩ (s.pid * B + j.val))
      (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
  -- Active cells written by `update_fn_kernel` are `.real` cells (`BlockState.writeMem`).
  have hcell_is_real : ∀ (r : RegionName) (o : Nat),
      ((r = ⟨"p"⟩ ∨ r = ⟨"exp_avg"⟩) ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n) →
      ∃ v : ℝ, f.mem r o = MemCell.real v := by
    intro r o ⟨hreg, hge, hlt, hn⟩
    have hf' := hf
    simp [exec, VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.update_fn_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, Tile.cop, Tile.ptrAdd, Tile.select,
      NumericDType.add, NumericDType.mul, NumericDType.sub,
      ComparableDType.lt, ComparableDType.gt, ComparableDType.ne] at hf'
    subst hf'
    rcases hreg with rfl | rfl
    · rw [foldl_writeMem_masked_eq_idx]
      simp only [hp_ne_ea, false_and, ↓reduceDIte]
      rw [foldl_writeMem_masked_eq_idx]
      simp only [hge, hlt, hn, and_self, ↓reduceDIte]
      exact ⟨_, rfl⟩
    · rw [foldl_writeMem_masked_eq_idx]
      simp only [hge, hlt, hn, and_self, ↓reduceDIte]
      exact ⟨_, rfl⟩
  refine ⟨f, hf, ?_⟩
  funext r o
  by_cases hP_act : r = ⟨"p"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n
  · rcases hP_act with ⟨rfl, hge, hlt, hn⟩
    simp only [hge, hlt, hn, and_self, ↓reduceIte]
    let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
    have ho : s.pid * B + j.val = o := by change s.pids 0 * B + (o - s.pids 0 * B) = o; omega
    have hv := hP j (by rw [ho]; exact hn)
    rw [ho] at hv
    obtain ⟨v, hfv⟩ := hcell_is_real ⟨"p"⟩ o ⟨Or.inl rfl, hge, hlt, hn⟩
    have hread : f.readMem ⟨"p"⟩ o = v := by simp [BlockState.readMem, hfv]
    rw [hfv, ← hread, hv]
  · simp only [hP_act, ↓reduceIte]
    by_cases hEA_act : r = ⟨"exp_avg"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n
    · rcases hEA_act with ⟨rfl, hge, hlt, hn⟩
      simp only [hge, hlt, hn, and_self, ↓reduceIte]
      let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
      have ho : s.pid * B + j.val = o := by change s.pids 0 * B + (o - s.pids 0 * B) = o; omega
      have hv := hEA j (by rw [ho]; exact hn)
      rw [ho] at hv
      obtain ⟨v, hfv⟩ := hcell_is_real ⟨"exp_avg"⟩ o ⟨Or.inr rfl, hge, hlt, hn⟩
      have hread : f.readMem ⟨"exp_avg"⟩ o = v := by simp [BlockState.readMem, hfv]
      rw [hfv, ← hread, hv]
    · simp only [hEA_act, ↓reduceIte]
      apply hFrame r o
      · by_cases hr : r = ⟨"p"⟩
        · right; intro j hj heq
          apply hP_act
          exact ⟨hr, by rw [heq]; exact Nat.le_add_right _ _,
                 by rw [heq]; exact Nat.add_lt_add_left j.isLt _,
                 heq ▸ hj⟩
        · exact Or.inl hr
      · by_cases hr : r = ⟨"exp_avg"⟩
        · right; intro j hj heq
          apply hEA_act
          exact ⟨hr, by rw [heq]; exact Nat.le_add_right _ _,
                 by rw [heq]; exact Nat.add_lt_add_left j.isLt _,
                 heq ▸ hj⟩
        · exact Or.inl hr

private theorem adamUpdate_mem_eq (lr wd beta1 beta2 : ℝ) (B n : Nat) (s : BlockState)
    (hpid : s.pids 0 = 0)
    (htailP : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"p"⟩ o = MemCell.real v)
    (htailEA : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"exp_avg"⟩ o = MemCell.real v)
    (fT fL : BlockState)
    (hfT_mem : fT.mem = fun r o =>
      if r = ⟨"p"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
        MemCell.real (TiledOptimizer.lionParam (s.readMem ⟨"p"⟩ o) (s.readMem ⟨"exp_avg"⟩ o)
          (s.readMem ⟨"grad"⟩ o) lr wd beta1)
      else if r = ⟨"exp_avg"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
        MemCell.real (TiledOptimizer.lionMomentum (s.readMem ⟨"exp_avg"⟩ o)
          (s.readMem ⟨"grad"⟩ o) beta2)
      else s.mem r o)
    (hfL_mem : fL.mem = fun r o =>
      if r = ⟨"p"⟩ ∧ o < B then
        if o < n then
          MemCell.real (TiledOptimizer.lionParam (s.readMem ⟨"p"⟩ o) (s.readMem ⟨"exp_avg"⟩ o)
            (s.readMem ⟨"grad"⟩ o) lr wd beta1)
        else MemCell.real (s.readMem ⟨"p"⟩ o)
      else if r = ⟨"exp_avg"⟩ ∧ o < B then
        if o < n then
          MemCell.real (TiledOptimizer.lionMomentum (s.readMem ⟨"exp_avg"⟩ o)
            (s.readMem ⟨"grad"⟩ o) beta2)
        else MemCell.real (s.readMem ⟨"exp_avg"⟩ o)
      else s.mem r o) :
    fT.mem = fL.mem := by
  have hp_ne_ea : (⟨"p"⟩ : RegionName) ≠ ⟨"exp_avg"⟩ := by decide
  rw [hfT_mem, hfL_mem, hpid]
  funext r o
  by_cases hrP : r = ⟨"p"⟩
  · subst hrP
    by_cases ho : o < B
    · by_cases hlt : o < n
      · simp [ho, hlt]
      · obtain ⟨v, hv⟩ := htailP o (Nat.le_of_not_lt hlt) ho
        have hread : s.readMem ⟨"p"⟩ o = v := by simp [BlockState.readMem, hv]
        simp [ho, hlt, hp_ne_ea, hread, hv]
    · simp [ho, hp_ne_ea]
  · by_cases hrEA : r = ⟨"exp_avg"⟩
    · subst hrEA
      by_cases ho : o < B
      · by_cases hlt : o < n
        · simp [ho, hlt, hrP]
        · obtain ⟨v, hv⟩ := htailEA o (Nat.le_of_not_lt hlt) ho
          have hread : s.readMem ⟨"exp_avg"⟩ o = v := by simp [BlockState.readMem, hv]
          simp [ho, hlt, hrP, hread, hv]
      · simp [ho, hrP]
    · simp [hrP, hrEA]

/-- **Pair 3A (`AdamUpdateGridLaunch`, Triton ≡ TileLang `adam_update`):**
For every `n ≤ B < 2^31`, hyperparameters `lr wd beta1 beta2`, and `BlockState s` with
`s.pids 0 = 0` whose inactive tail cells `n ≤ o < B` in `"p"` and `"exp_avg"` hold `.real`
values, Triton `(AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel` and quoted
TileLang `adamUpdateKernel` satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem adamUpdate_crossFrontend_equiv (lr wd beta1 beta2 : ℝ) (B n : Nat)
    (hn : n ≤ B) (hB : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 = 0)
    (htailP : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"p"⟩ o = MemCell.real v)
    (htailEA : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"exp_avg"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB)
      (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel
      AdamUpdate.adamUpdateKernel .triv s := by
  have hT_low := triton_adamIO_lower lr wd beta1 beta2 n B
  have hL_low : (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB).lower AdamUpdate.adamUpdateKernel =
      some (tilelangAdamUpdateAlg lr wd beta1 beta2 B n) := by simp [tilelangAdamUpdateProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_adamIO_execR lr wd beta1 beta2 n B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangAdamUpdateAlg_execR .triv lr wd beta1 beta2 B n s
  have hmemEq := adamUpdate_mem_eq lr wd beta1 beta2 B n s hpid htailP htailEA fT fL hfT_mem hfL_mem
  have hT_ports := triton_adamIO_ports lr wd beta1 beta2 n B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · have hadT := tritonProjection.adequate _ _ hT_low .triv s
    rw [hfT] at hadT
    cases hsrc : tritonFrontend.run (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel .triv s with
    | none => simp [hsrc] at hadT
    | some v => exact ⟨v, rfl⟩
  · have had := (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangAdamUpdateFrontend lr wd beta1 beta2 B n).run AdamUpdate.adamUpdateKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-- **Pair 3B (`AdamUpdateGridLaunch`, Triton ≡ TileLang `adam_update_commuted`):**
Commuting the final momentum addition in TileLang preserves `CrossFrontendEquiv`. -/
theorem adamUpdateCommuted_crossFrontend_equiv (lr wd beta1 beta2 : ℝ) (B n : Nat)
    (hn : n ≤ B) (hB : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 = 0)
    (htailP : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"p"⟩ o = MemCell.real v)
    (htailEA : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"exp_avg"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB)
      (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel
      AdamUpdate.adamUpdateCommutedKernel .triv s := by
  have hT_low := triton_adamIO_lower lr wd beta1 beta2 n B
  have hL_low : (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB).lower AdamUpdate.adamUpdateCommutedKernel =
      some (tilelangAdamUpdateAlg lr wd beta1 beta2 B n) := by simp [tilelangAdamUpdateProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_adamIO_execR lr wd beta1 beta2 n B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangAdamUpdateAlg_execR .triv lr wd beta1 beta2 B n s
  have hmemEq := adamUpdate_mem_eq lr wd beta1 beta2 B n s hpid htailP htailEA fT fL hfT_mem hfL_mem
  have hT_ports := triton_adamIO_ports lr wd beta1 beta2 n B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · have hadT := tritonProjection.adequate _ _ hT_low .triv s
    rw [hfT] at hadT
    cases hsrc : tritonFrontend.run (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel .triv s with
    | none => simp [hsrc] at hadT
    | some v => exact ⟨v, rfl⟩
  · have had := (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangAdamUpdateFrontend lr wd beta1 beta2 B n).run AdamUpdate.adamUpdateCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-- **Pair 3C (`AdamUpdateGridLaunch`, Triton `optimizedIO` ≡ TileLang `adam_update_commuted`):**
Commuted Triton kernel also satisfies `CrossFrontendEquiv` against commuted TileLang. -/
theorem adamUpdateOptimized_crossFrontend_equiv (lr wd beta1 beta2 : ℝ) (B n : Nat)
    (hn : n ≤ B) (hB : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 = 0)
    (htailP : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"p"⟩ o = MemCell.real v)
    (htailEA : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"exp_avg"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB)
      (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel
      AdamUpdate.adamUpdateCommutedKernel .triv s := by
  have hT_low := triton_adamIO_opt_lower lr wd beta1 beta2 n B
  have hL_low : (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB).lower AdamUpdate.adamUpdateCommutedKernel =
      some (tilelangAdamUpdateAlg lr wd beta1 beta2 B n) := by simp [tilelangAdamUpdateProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_adamIO_execR lr wd beta1 beta2 n B s
  have hfT_opt : execR .triv
      (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel.toAlgKernel s = some fT := by
    rw [execR_triv] at hfT ⊢
    change exec (VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.optimizedKernel lr wd beta1 beta2 n B).toAlgKernel s = some fT
    rw [VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimized_exec]
    exact hfT
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangAdamUpdateAlg_execR .triv lr wd beta1 beta2 B n s
  have hmemEq := adamUpdate_mem_eq lr wd beta1 beta2 B n s hpid htailP htailEA fT fL hfT_mem hfL_mem
  have hT_ports := triton_adamIO_opt_ports lr wd beta1 beta2 n B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · have hadT := tritonProjection.adequate _ _ hT_low .triv s
    rw [hfT_opt] at hadT
    cases hsrc : tritonFrontend.run (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO lr wd beta1 beta2 n B).kernel .triv s with
    | none => simp [hsrc] at hadT
    | some v => exact ⟨v, rfl⟩
  · have had := (tilelangAdamUpdateProjection lr wd beta1 beta2 B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangAdamUpdateFrontend lr wd beta1 beta2 B n).run AdamUpdate.adamUpdateCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT_opt, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i m; rw [hmemEq])

/-! ## Section 5: Axiom and Trust-Assumption Audits -/

#axiomsClean tilelangFlatVectorAddProjection
#axiomsClean tilelangFloatDTypeAddProjection
#axiomsClean tilelangAdamUpdateProjection
#axiomsClean flatVectorAdd_crossFrontend_equiv
#axiomsClean flatVectorAddCommuted_crossFrontend_equiv
#axiomsClean flatVectorAddOptimized_crossFrontend_equiv
#axiomsClean floatDTypeAdd_crossFrontend_equiv
#axiomsClean floatDTypeAddCommuted_crossFrontend_equiv
#axiomsClean floatDTypeAddOptimized_crossFrontend_equiv
#axiomsClean adamUpdate_crossFrontend_equiv
#axiomsClean adamUpdateCommuted_crossFrontend_equiv
#axiomsClean adamUpdateOptimized_crossFrontend_equiv

#print_trust_assumptions flatVectorAdd_crossFrontend_equiv
#print_trust_assumptions flatVectorAddCommuted_crossFrontend_equiv
#print_trust_assumptions flatVectorAddOptimized_crossFrontend_equiv
#print_trust_assumptions floatDTypeAdd_crossFrontend_equiv
#print_trust_assumptions floatDTypeAddCommuted_crossFrontend_equiv
#print_trust_assumptions floatDTypeAddOptimized_crossFrontend_equiv
#print_trust_assumptions adamUpdate_crossFrontend_equiv
#print_trust_assumptions adamUpdateCommuted_crossFrontend_equiv
#print_trust_assumptions adamUpdateOptimized_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.List71Pointwise
