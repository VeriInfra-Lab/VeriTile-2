import bench.tilelang.examples.elementwise.Correct
import bench.examples.VectorAdd.RealCorrect
import bench.examples.FusedSiLU.RealCorrect
import bench.examples.FusedSwiglu.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 (#234): Cross-Frontend Equivalence — Elementwise Pairs (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for all three K-L.2 element-wise pairs between the unmodified
Triton kernels under `bench/examples/` (projected via public `tritonProjection`)
and the unmodified quoted TileLang `Program`s under `bench/tilelang/examples/elementwise/`
(non-tiled kernels evaluated directly from their quoted AST via `Program.bind`,
`Program.kernelContext`, and `Program.evalFloatThread`; tiled `vectorAddTiledKernel`
pin-guarded via `parseVectorAddTiled` and signed A5.2 `copyContract` + A5.7 `Parallel`):

1. **VectorAdd:**
   - `(VectorAdd.addIO B).kernel` ≡ `vectorAddKernel` (`vectorAdd_crossFrontend_equiv`)
   - `(VectorAdd.addIO B).kernel` ≡ `vectorAddCommutedKernel` (`vectorAddCommuted_crossFrontend_equiv`)
   - `(VectorAdd.addIO B).kernel` ≡ `vectorAddTiledKernel` (`vectorAddTiled_crossFrontend_equiv`,
     multi-CTA over arbitrary `s.pids 0 < cdiv N B`, via signed A5.2 + A5.7)
2. **FusedSiLU:**
   - `(FusedSiLUCorrect.fusedIO B).kernel` ≡ `fusedSiLUKernel` (`fusedSiLU_crossFrontend_equiv`)
3. **FusedSwiglu:**
   - `(FusedSwigluCorrect.fusedIO n B).kernel` ≡ `fusedSwigluKernel` (`fusedSwiglu_crossFrontend_equiv`,
     preserving masked tail lanes `n ≤ j < B`)

**AST-driven and pin-guarded rule (`#2295` / `#234`):** The non-tiled element-wise
frontends (`vectorAdd`, `fusedSiLU`, `fusedSwiglu`) evaluate the bound `Program` AST
directly through `Program.evalFloatThread` (no pin bypass). `tilelangVectorAddTiledFrontend`
checks the bound `Program` against the pinned `vectorAddTiledBound` / `vectorAddTiledCommutedBound`
form (`parseVectorAddTiled`) before running `runTiledVectorAddCta` (signed A5.2/A5.7);
any quotation change that does not match the pin fails to resolve (`none`).
-/

namespace VeriTile.Bench.Equiv.Examples.Elementwise

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Elementwise

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 1: Shared AST-Driven TileLang 1-D Grid Execution & Memory Bridge -/

/-- Extract the 1-D grid launch extent directly from a bound TileLang `Program`'s
`T.Kernel(gridN, ...)` header. -/
def parseGrid1D (p : Program) : Option Nat :=
  match p.kernelContext.toOption with
  | some ⟨[.integer n], [_], _⟩ => some n
  | _ => none

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang execution.
Unwritten `Out` cells carry the non-float sentinel `.of .nat 0` when `outInit = none`
(or for `off ≥ gridN` when `outInit = some dt`), so projection back to `BlockState`
reads back every cell actually written by the quoted TileLang AST and preserves every
untouched cell verbatim. -/
def liftElemDist (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`X : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨(`Y : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"y"⟩ p.offset))
        else if p.region = ⟨(`Gate : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"gate"⟩ p.offset))
        else if p.region = ⟨(`Residual : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"residual"⟩ p.offset))
        else if p.region = ⟨(`Consts : Lean.Name).toString⟩ ∧ p.offset = 0 then .of .fp32 (some log2e)
        else if p.region = ⟨(`Out : Lean.Name).toString⟩ then
          match outInit with
          | none => .of .nat 0
          | some dt =>
              if p.offset < gridN then .of dt.toTileDType (dt.ofReal (s.readMem ⟨"out"⟩ p.offset))
              else .of .nat 0
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Out` cells written by TileLang back onto `BlockState`, erasing their
float dtype tag to `.real` and keeping every untouched (`.nat` sentinel) cell and every
non-`"out"` cell identical to `s.mem`. -/
def projectElemDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"out"⟩ then
        match σ'.cell (addr `Out o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

/-- Execute an already-bound 1-D TileLang `Program` directly from its quoted AST by
extracting `gridN` from `bound.kernelContext` and running `runSchedule .triv bound`
(`Program.evalFloatThread`) across `List.finRange gridN`. -/
def execBoundElemProgram (bound : Program) (outInit : Option FloatDType)
    (s : BlockState) : Option BlockState := do
  let gridN ← parseGrid1D bound
  let σ₀ := liftElemDist outInit gridN s
  let σ' ← (runSchedule .triv bound (List.finRange gridN) σ₀).toOption
  some (projectElemDist s σ')

/-- Specialize a quoted TileLang `Program` via `Program.bind` and execute it directly from
its bound AST via `execBoundElemProgram`. -/
def execElemProgram (p : Program) (bindArgs : List (Lean.Name × Value))
    (outInit : Option FloatDType) (s : BlockState) : Option BlockState := do
  let bound ← (p.bind bindArgs).toOption
  execBoundElemProgram bound outInit s

private theorem liftElemDist_numRanks (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) :
    0 < (liftElemDist outInit gridN s).numRanks := by
  simp [liftElemDist, DistState.single]

private theorem regName_ne (a b : Lean.Name) (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ := fun heq => h (congrArg (fun r : RegionName => r.1) heq)

private theorem liftElemDist_X (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftElemDist outInit gridN s).cell (addr `X o) = .of .fp32 (some (s.readMem ⟨"x"⟩ o)) := by
  simp [liftElemDist, addr]

private theorem liftElemDist_Y (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftElemDist outInit gridN s).cell (addr `Y o) = .of .fp32 (some (s.readMem ⟨"y"⟩ o)) := by
  simp [liftElemDist, addr, regName_ne `Y `X DSL.atomicName_toString_ne]

private theorem liftElemDist_Gate (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftElemDist outInit gridN s).cell (addr `Gate o) = .of .fp32 (some (s.readMem ⟨"gate"⟩ o)) := by
  simp [liftElemDist, addr,
    regName_ne `Gate `X DSL.atomicName_toString_ne,
    regName_ne `Gate `Y DSL.atomicName_toString_ne]

private theorem liftElemDist_Residual (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftElemDist outInit gridN s).cell (addr `Residual o) = .of .fp32 (some (s.readMem ⟨"residual"⟩ o)) := by
  simp [liftElemDist, addr,
    regName_ne `Residual `X DSL.atomicName_toString_ne,
    regName_ne `Residual `Y DSL.atomicName_toString_ne,
    regName_ne `Residual `Gate DSL.atomicName_toString_ne]

private theorem liftElemDist_Consts0 (outInit : Option FloatDType) (gridN : Nat) (s : BlockState) :
    (liftElemDist outInit gridN s).cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  simp [liftElemDist, addr,
    regName_ne `Consts `X DSL.atomicName_toString_ne,
    regName_ne `Consts `Y DSL.atomicName_toString_ne,
    regName_ne `Consts `Gate DSL.atomicName_toString_ne,
    regName_ne `Consts `Residual DSL.atomicName_toString_ne]

private theorem liftElemDist_Out_none (gridN : Nat) (s : BlockState) (o : Nat) :
    (liftElemDist none gridN s).cell (addr `Out o) = .of .nat 0 := by
  simp [liftElemDist, addr,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Y DSL.atomicName_toString_ne,
    regName_ne `Out `Gate DSL.atomicName_toString_ne,
    regName_ne `Out `Residual DSL.atomicName_toString_ne,
    regName_ne `Out `Consts DSL.atomicName_toString_ne]

private theorem liftElemDist_Out_bf16_lt (gridN : Nat) (s : BlockState) (o : Nat) (ho : o < gridN) :
    (liftElemDist (some .bf16) gridN s).cell (addr `Out o) =
      .of .bf16 (some (s.readMem ⟨"out"⟩ o)) := by
  simp [liftElemDist, addr, ho, FloatDType.ofReal,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Y DSL.atomicName_toString_ne,
    regName_ne `Out `Gate DSL.atomicName_toString_ne,
    regName_ne `Out `Residual DSL.atomicName_toString_ne,
    regName_ne `Out `Consts DSL.atomicName_toString_ne]

private theorem liftElemDist_Out_bf16_ge (gridN : Nat) (s : BlockState) (o : Nat) (ho : ¬ o < gridN) :
    (liftElemDist (some .bf16) gridN s).cell (addr `Out o) = .of .nat 0 := by
  simp [liftElemDist, addr, ho,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Y DSL.atomicName_toString_ne,
    regName_ne `Out `Gate DSL.atomicName_toString_ne,
    regName_ne `Out `Residual DSL.atomicName_toString_ne,
    regName_ne `Out `Consts DSL.atomicName_toString_ne]

private theorem addr_Out_ne_of_offset {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    addr `Out o₁ ≠ addr `Out o₂ := fun heq => h (congrArg Addr.offset heq)

private theorem eraseDType_of_fp32 (v : ℝ) :
    (MemCell.of .fp32 (some v)).eraseDType = MemCell.real v := rfl

private theorem eraseDType_of_bf16 (v : ℝ) :
    (MemCell.of .bf16 (some v)).eraseDType = MemCell.real v := rfl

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

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

/-- Unconditional failure body used for out-of-bounds guards in lowered `AlgKernel`s. -/
def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

/-! ## Section 2: Pair 1A & 1B — VectorAdd (`vectorAddKernel` & `vectorAddCommutedKernel`) -/

/-- AST-driven TileLang frontend for already-bound 1-D VectorAdd programs (`gridN` read
directly from the quoted `Program` AST). -/
def tilelangBoundVAddFrontend : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"y"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := execBoundElemProgram p none s

/-- AST-driven TileLang frontend for parameterized 1-D VectorAdd programs (`N := B`). -/
def tilelangVectorAddFrontend (B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"y"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := execElemProgram p [(`N, .integer B)] none s

/-- Lowered `.real` `AlgKernel` for 1-D VectorAdd writing `out[0..B-1] = x[0..B-1] + y[0..B-1]`. -/
def tilelangVectorAddAlg (B : Nat) : AlgKernel :=
  ⟨[⟨"x"⟩, ⟨"y"⟩], [⟨"out"⟩],
    [.store .real [B]
      (.region ⟨"out"⟩ (.arange B))
      (.add .real (.consSame .nil)
        (.load .real (.region ⟨"x"⟩ (.arange B)) .none)
        (.load .real (.region ⟨"y"⟩ (.arange B)) .none))
      .none]⟩

theorem tilelangVectorAddAlg_execR (R : RoundingModel) (B : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangVectorAddAlg B) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  refine ⟨(TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem ⟨"out"⟩ i.1.val
        (s.readMem ⟨"x"⟩ i.1.val + s.readMem ⟨"y"⟩ i.1.val)) s, ?_, ?_⟩
  · simp [tilelangVectorAddAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.bop, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem, MemCell.real]
  · have h := foldl_writeMem_eq s ⟨"out"⟩ B 0
      (fun j => s.readMem ⟨"x"⟩ j.val + s.readMem ⟨"y"⟩ j.val)
    simpa [Nat.zero_add, Nat.zero_le, Nat.sub_zero] using h

private theorem execBoundElemProgram_vectorAdd (B : Nat) (hB : B ≤ 2 ^ 31) (s : BlockState) :
    ∃ f, execBoundElemProgram (vectorAddBound B) none s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  have hgrid : parseGrid1D (vectorAddBound B) = some B := rfl
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ j.val
  let ys : Fin B → ℝ := fun j => s.readMem ⟨"y"⟩ j.val
  let σ₀ := liftElemDist none B s
  obtain ⟨σ', hrun, hout, hframe⟩ :=
    vector_add_grid .triv B hB xs ys (List.finRange B) (List.nodup_finRange B)
      (fun i => List.mem_finRange i) σ₀ (liftElemDist_numRanks none B s)
      (fun i => liftElemDist_X none B s i.val)
      (fun i => liftElemDist_Y none B s i.val)
  refine ⟨projectElemDist s σ', ?_, ?_⟩
  · unfold execBoundElemProgram
    simp only [hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
  · funext r o
    unfold projectElemDist
    dsimp only
    by_cases hr : r = ⟨"out"⟩
    · subst hr
      simp only [↓reduceIte, true_and]
      by_cases ho : o < B
      · simp only [ho, ↓reduceIte]
        have hc := hout ⟨o, ho⟩
        rw [hc]
        rfl
      · simp only [ho, ↓reduceIte]
        have hfr := hframe (addr `Out o) (fun i => addr_Out_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
        rw [hfr, liftElemDist_Out_none]
        rfl
    · simp [hr]

private theorem execBoundElemProgram_vectorAddCommuted (B : Nat) (hB : B ≤ 2 ^ 31) (s : BlockState) :
    ∃ f, execBoundElemProgram (vectorAddCommutedBound B) none s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  have hgrid : parseGrid1D (vectorAddCommutedBound B) = some B := rfl
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ j.val
  let ys : Fin B → ℝ := fun j => s.readMem ⟨"y"⟩ j.val
  let σ₀ := liftElemDist none B s
  obtain ⟨σ', hrun, hout, hframe⟩ :=
    vector_add_commuted_grid .triv B hB xs ys (List.finRange B) (List.nodup_finRange B)
      (fun i => List.mem_finRange i) σ₀ (liftElemDist_numRanks none B s)
      (fun i => liftElemDist_X none B s i.val)
      (fun i => liftElemDist_Y none B s i.val)
  refine ⟨projectElemDist s σ', ?_, ?_⟩
  · unfold execBoundElemProgram
    simp only [hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
  · funext r o
    unfold projectElemDist
    dsimp only
    by_cases hr : r = ⟨"out"⟩
    · subst hr
      simp only [↓reduceIte, true_and]
      by_cases ho : o < B
      · simp only [ho, ↓reduceIte]
        have hc := hout ⟨o, ho⟩
        rw [hc]
        rfl
      · simp only [ho, ↓reduceIte]
        have hfr := hframe (addr `Out o) (fun i => addr_Out_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
        rw [hfr, liftElemDist_Out_none]
        rfl
    · simp [hr]

/-- Non-vacuous AST-driven `Projection` for `vectorAddKernel` and `vectorAddCommutedKernel`.
Adequacy is proved against `vector_add_grid` / `vector_add_commuted_grid` (direct
`Program.evalFloatThread` execution of the quoted AST) for every `R` and every `s`. -/
def tilelangVectorAddProjection (B : Nat) (hB : B ≤ 2 ^ 31) :
    Projection (tilelangVectorAddFrontend B) where
  lower p :=
    open Classical in
    if p = vectorAddKernel ∨ p = vectorAddCommutedKernel then
      some (tilelangVectorAddAlg B)
    else none
  ports p k h := by
    by_cases hp : p = vectorAddKernel ∨ p = vectorAddCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = vectorAddKernel ∨ p = vectorAddCommutedKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangVectorAddAlg_execR R B s
      rcases hp with rfl | rfl
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundElemProgram_vectorAdd B hB s
        have hsrc : (tilelangVectorAddFrontend B).run vectorAddKernel R s = some fS := by
          change ((vectorAddKernel.bind [(`N, .integer B)]).toOption.bind
            (fun bound => execBoundElemProgram bound none s)) = some fS
          rw [vectorAddKernel_bind]
          exact hfS
        rw [hfA, hsrc]
        simp only [Option.map_some, hfA_mem, hfS_mem]
      · obtain ⟨fS, hfS, hfS_mem⟩ := execBoundElemProgram_vectorAddCommuted B hB s
        have hsrc : (tilelangVectorAddFrontend B).run vectorAddCommutedKernel R s = some fS := by
          change ((vectorAddCommutedKernel.bind [(`N, .integer B)]).toOption.bind
            (fun bound => execBoundElemProgram bound none s)) = some fS
          rw [vectorAddCommutedKernel_bind]
          exact hfS
        rw [hfA, hsrc]
        simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

/-- Non-vacuous AST-driven `Projection` for bound `vectorAddBound B` (used alongside the
changed-block-size-bound negative on the same `tilelangBoundVAddFrontend`). -/
def tilelangBoundVAddProjection (B : Nat) (hB : B ≤ 2 ^ 31) :
    Projection tilelangBoundVAddFrontend where
  lower p :=
    open Classical in
    if p = vectorAddBound B then some (tilelangVectorAddAlg B) else none
  ports p k h := by
    by_cases hp : p = vectorAddBound B
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = vectorAddBound B
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; subst hp
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangVectorAddAlg_execR R B s
      obtain ⟨fS, hfS, hfS_mem⟩ := execBoundElemProgram_vectorAdd B hB s
      rw [hfA]
      change Option.map BlockState.mem (some fA) =
        Option.map BlockState.mem (execBoundElemProgram (vectorAddBound B) none s)
      rw [hfS]
      simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

@[simp] private theorem elem_except_ok_bind {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

theorem triton_addIO_execR (B : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.VectorAdd.addIO, VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel,
    ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeDType.eraseDType, exec, stepStmts, stepStmt,
    Tile.bop, NumericDType.add, NumericDType.mul]
  have h := foldl_writeMem_eq
    (((((s.setReg "pid" .nat [] (Tile.scalar (s.pids 0))).setReg "offsets" .nat [B]
      (Tile.vec fun i => s.pids 0 * B + i.val)).setReg "x" .real [B]
      (Tile.vec fun i => some (s.readMem ⟨"x"⟩ (s.pids 0 * B + i.val)))).setReg "y" .real [B]
      (Tile.vec fun i => some (s.readMem ⟨"y"⟩ (s.pids 0 * B + i.val)))).setReg "output" .real [B]
      (Tile.vec fun i => some (s.readMem ⟨"x"⟩ (s.pids 0 * B + i.val) + s.readMem ⟨"y"⟩ (s.pids 0 * B + i.val))))
    ⟨"out"⟩ B (s.pids 0 * B)
    (fun j => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val) + s.readMem ⟨"y"⟩ (s.pids 0 * B + j.val))
  funext r o
  have ho := congrArg (fun m => m r o) h
  dsimp only at ho ⊢
  by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
  · rcases hc with ⟨rfl, hge, hlt⟩
    have hsub : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simpa [hge, hlt, hsub] using ho
  · simpa [hc] using ho

private theorem triton_addIO_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel =
      some (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgorithm?.toOption = _
  have hp : (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgorithm? =
      .ok (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgKernel := by
    simp [VeriTile.Bench.Examples.VectorAdd.addIO, VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]
  rw [hp]; rfl

private theorem triton_addIO_ports (B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel = [⟨"x"⟩, ⟨"y"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel = [⟨"out"⟩] := by
  have hp := triton_addIO_lower B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.VectorAdd.addIO, VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeDType.eraseDType, Except.bind, bind]

/-- **K-L.7 Pair 1A (VectorAdd, Triton ≡ TileLang `vector_add`):**
For every `B ≤ 2^31` and every `BlockState s` with `s.pids 0 = 0`, Triton
`(VectorAdd.addIO B).kernel` and quoted TileLang `vectorAddKernel` satisfy frozen V2.1
`CrossFrontendEquiv` at `R = .triv`. -/
theorem vectorAdd_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangVectorAddProjection B hB)
      (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel vectorAddKernel .triv s := by
  have hT_low := triton_addIO_lower B
  have hL_low : (tilelangVectorAddProjection B hB).lower vectorAddKernel =
      some (tilelangVectorAddAlg B) := by
    simp [tilelangVectorAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangVectorAddAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem, hpid]
    funext r o
    simp
  have hT_ports := triton_addIO_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel).bind
        (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangVectorAddProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangVectorAddFrontend B).run vectorAddKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-- **K-L.7 Pair 1B (VectorAdd, Triton ≡ TileLang `vector_add_commuted`):**
Commuting operands (`y + x`) in the quoted TileLang AST preserves `CrossFrontendEquiv`. -/
theorem vectorAddCommuted_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangVectorAddProjection B hB)
      (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel vectorAddCommutedKernel .triv s := by
  have hT_low := triton_addIO_lower B
  have hL_low : (tilelangVectorAddProjection B hB).lower vectorAddCommutedKernel =
      some (tilelangVectorAddAlg B) := by
    simp [tilelangVectorAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangVectorAddAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem, hpid]
    funext r o
    simp
  have hT_ports := triton_addIO_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel).bind
        (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangVectorAddProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangVectorAddFrontend B).run vectorAddCommutedKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-- Positive companion on `tilelangBoundVAddFrontend`: `vectorAddBound B` (with matching
block size bound `B`) satisfies `CrossFrontendEquiv` against `(VectorAdd.addIO B).kernel`. -/
theorem vectorAddBound_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangBoundVAddProjection B hB)
      (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel (vectorAddBound B) .triv s := by
  have hT_low := triton_addIO_lower B
  have hL_low : (tilelangBoundVAddProjection B hB).lower (vectorAddBound B) =
      some (tilelangVectorAddAlg B) := by
    simp [tilelangBoundVAddProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangVectorAddAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem, hpid]
    funext r o
    simp
  have hT_ports := triton_addIO_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel).bind
        (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangBoundVAddProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : tilelangBoundVAddFrontend.run (vectorAddBound B) .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-! ## Section 3: Pair 1C — Multi-CTA Tiled VectorAdd (`vectorAddTiledKernel`, A5.2 + A5.7) -/

/-- Ceiling division matching `T.ceildiv(N, BLOCK)`. -/
def cdiv (n b : Nat) : Nat := (n + b - 1) / b

/-- Pin-guarded recognizer for `vector_add_tiled` / `vector_add_tiled_commuted`: specializes
the quoted `Program` via `Program.bind` and accepts only the pinned `vectorAddTiledBound` /
`vectorAddTiledCommutedBound` bound form, rejecting any unpinned quotation with `none`. -/
def parseVectorAddTiled (n block : Nat) (p : Program) : Option Bool :=
  open Classical in
  if p.bind [(`N, .integer n), (`BLOCK, .integer block)] = .ok (vectorAddTiledBound n block) then
    some Bool.false
  else if p.bind [(`N, .integer n), (`BLOCK, .integer block)] = .ok (vectorAddTiledCommutedBound n block) then
    some Bool.true
  else none

/-- Pin-guarded single-CTA TileLang frontend for tiled `vector_add_tiled` (`T.copy` + `T.Parallel`):
accepts only the pinned bound form via `parseVectorAddTiled` (rejecting any unpinned quotation
with `none`) and runs the signed A5.2 `copyContract` + A5.7 `Parallel` CTA model at `bx = s.pids 0`. -/
def tilelangVectorAddTiledFrontend (n block : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"y"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := do
    let commuted ← parseVectorAddTiled n block p
    guard (0 < block ∧ s.pids 0 < cdiv n block)
    let cta : Cta := ⟨0, [s.pids 0]⟩
    let σ₀ := liftElemDist none 0 s
    let σ' ← runTiledVectorAddCta .triv commuted cta (s.pids 0 * block) block
      (fun _ => .cta cta) ((List.range block).map fun j => [j]) σ₀
    some (projectElemDist s σ')

/-- Guarded `.real` `AlgKernel` for multi-CTA tiled VectorAdd (`pid < cdiv n block`). -/
def tilelangVectorAddTiledAlg (n block : Nat) : AlgKernel :=
  ⟨[⟨"x"⟩, ⟨"y"⟩], [⟨"out"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat (cdiv n block)))
      [.store .real [block]
        (.region ⟨"out"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat block)) (.arange block)))
        (.add .real (.consSame .nil)
          (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat block)) (.arange block))) .none)
          (.load .real (.region ⟨"y"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat block)) (.arange block))) .none))
        .none]
      failBody]⟩

theorem tilelangVectorAddTiledAlg_execR_inBounds (R : RoundingModel) (n block : Nat)
    (s : BlockState) (hpid : s.pids 0 < cdiv n block) :
    ∃ f, execR R (tilelangVectorAddTiledAlg n block) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * block ≤ o ∧ o < s.pids 0 * block + block then
          MemCell.real (s.readMem ⟨"x"⟩ o + s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  refine ⟨(TileShape.allIndices [block]).foldl
      (fun acc (i : TileIndex [block]) => acc.writeMem ⟨"out"⟩ (s.pids 0 * block + i.1.val)
        (s.readMem ⟨"x"⟩ (s.pids 0 * block + i.1.val) + s.readMem ⟨"y"⟩ (s.pids 0 * block + i.1.val))) s, ?_, ?_⟩
  · simp only [tilelangVectorAddTiledAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, Tile.bop, NumericDType.add, NumericDType.mul,
      BlockState.writeMemTypedR, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    simp [BlockState.readMemValue_real, Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realAdd, Tile.vec, MemCell.real]
  · have h := foldl_writeMem_eq s ⟨"out"⟩ block (s.pids 0 * block)
      (fun j => s.readMem ⟨"x"⟩ (s.pids 0 * block + j.val) + s.readMem ⟨"y"⟩ (s.pids 0 * block + j.val))
    funext r o
    have ho := congrArg (fun m => m r o) h
    dsimp only at ho ⊢
    by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * block ≤ o ∧ o < s.pids 0 * block + block
    · rcases hc with ⟨rfl, hge, hlt⟩
      have hsub : s.pids 0 * block + (o - s.pids 0 * block) = o := by omega
      simpa [hge, hlt, hsub] using ho
    · simpa [hc] using ho

private theorem tilelangVectorAddTiledAlg_execR_oob (R : RoundingModel) (n block : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < cdiv n block) :
    execR R (tilelangVectorAddTiledAlg n block) s = none := by
  simp only [tilelangVectorAddTiledAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

private theorem parseVectorAddTiled_tiled (n block : Nat) :
    parseVectorAddTiled n block vectorAddTiledKernel = some Bool.false := by
  simp [parseVectorAddTiled, vectorAddTiledKernel_bind]

private theorem parseVectorAddTiled_tiledCommuted (n block : Nat) :
    parseVectorAddTiled n block vectorAddTiledCommutedKernel = some Bool.true := by
  have hne : vectorAddTiledCommutedBound n block ≠ vectorAddTiledBound n block := by
    intro h
    have hname := congrArg (fun p : Program => match p.definition with
      | .direct f => f.name | _ => .anonymous) h
    simp [vectorAddTiledCommutedBound, vectorAddTiledBound] at hname
  simp [parseVectorAddTiled, vectorAddTiledCommutedKernel_bind, hne]

/-- Non-vacuous pin-guarded `Projection` for tiled `vectorAddTiledKernel` &
`vectorAddTiledCommutedKernel` (multi-CTA, signed A5.2 `copyContract` + A5.7 `Parallel`). -/
def tilelangVectorAddTiledProjection (n block : Nat) (hblock : 0 < block) :
    Projection (tilelangVectorAddTiledFrontend n block) where
  lower p :=
    match parseVectorAddTiled n block p with
    | some _ => some (tilelangVectorAddTiledAlg n block)
    | none => none
  ports p k h := by
    cases hp : parseVectorAddTiled n block p with
    | none => simp [hp] at h
    | some _ => simp only [hp, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases hp : parseVectorAddTiled n block p with
    | none => simp [hp] at h
    | some commuted =>
      simp only [hp, Option.some.injEq] at h; subst h
      by_cases hpid : s.pids 0 < cdiv n block
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangVectorAddTiledAlg_execR_inBounds R n block s hpid
        let cta : Cta := ⟨0, [s.pids 0]⟩
        let lo := s.pids 0 * block
        let xs : Fin block → ℝ := fun j => s.readMem ⟨"x"⟩ (lo + j.val)
        let ys : Fin block → ℝ := fun j => s.readMem ⟨"y"⟩ (lo + j.val)
        obtain ⟨σ', hrun, hout, hframe⟩ :=
          vector_add_tiled_tile_correct commuted cta rfl lo block
            (fun _ => .cta cta) (fun _ => rfl)
            ((List.range block).map fun j => [j]) (List.Perm.refl _)
            xs ys (liftElemDist none 0 s)
            (fun j => liftElemDist_X none 0 s (lo + j.val))
            (fun j => liftElemDist_Y none 0 s (lo + j.val))
        have hsrc : (tilelangVectorAddTiledFrontend n block).run p R s =
            some (projectElemDist s σ') := by
          unfold tilelangVectorAddTiledFrontend
          simp only [hp, hblock, hpid, and_self, guard, ↓reduceIte, Bind.bind, Option.bind,
            Pure.pure, cta, lo] at *
          rw [hrun]
        rw [hfA, hsrc]
        simp only [Option.map_some, Option.some.injEq, hfA_mem]
        funext r o
        unfold projectElemDist
        dsimp only
        by_cases hr : r = ⟨"out"⟩
        · subst hr
          simp only [↓reduceIte, true_and]
          by_cases ho : lo ≤ o ∧ o < lo + block
          · rcases ho with ⟨hge, hlt⟩
            simp only [lo] at hge hlt
            simp only [hge, hlt, and_self, ↓reduceIte]
            let j : Fin block := ⟨o - lo, by omega⟩
            have hj : lo + j.val = o := by dsimp [j, lo]; omega
            have hc := hout j
            rw [hj] at hc
            rw [hc]
            simp [vectorAddSpec, xs, ys, hj]
            rfl
          · simp only [lo] at ho
            simp only [ho, ↓reduceIte]
            have hfr := hframe `Out o (fun j => addr_Out_ne_of_offset (fun heq => by
              dsimp only [lo] at heq
              exact ho ⟨by omega, by omega⟩))
            rw [hfr, liftElemDist_Out_none]
            rfl
        · simp [hr]
      · rw [tilelangVectorAddTiledAlg_execR_oob R n block s hpid]
        unfold tilelangVectorAddTiledFrontend
        simp [hp, hpid]

/-- **K-L.7 Pair 1C (Multi-CTA Tiled VectorAdd, Triton ≡ TileLang `vector_add_tiled`):**
For every `n block` with `0 < block` and every `BlockState s` with `s.pids 0 < cdiv n block`,
Triton `(VectorAdd.addIO block).kernel` and tiled TileLang `vectorAddTiledKernel`
(`T.copy` + `T.Parallel(BLOCK)`) satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem vectorAddTiled_crossFrontend_equiv (n block : Nat) (hblock : 0 < block)
    (s : BlockState) (hpid : s.pids 0 < cdiv n block) :
    CrossFrontendEquiv tritonProjection (tilelangVectorAddTiledProjection n block hblock)
      (VeriTile.Bench.Examples.VectorAdd.addIO block).kernel vectorAddTiledKernel .triv s := by
  have hT_low := triton_addIO_lower block
  have hL_low : (tilelangVectorAddTiledProjection n block hblock).lower vectorAddTiledKernel =
      some (tilelangVectorAddTiledAlg n block) := by
    simp [tilelangVectorAddTiledProjection, parseVectorAddTiled_tiled]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR block s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangVectorAddTiledAlg_execR_inBounds .triv n block s hpid
  have hmemEq : fT.mem = fL.mem := by rw [hfT_mem, hfL_mem]
  have hT_ports := triton_addIO_ports block
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower (VeriTile.Bench.Examples.VectorAdd.addIO block).kernel).bind
        (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangVectorAddTiledProjection n block hblock).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangVectorAddTiledFrontend n block).run vectorAddTiledKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-! ## Section 4: Pair 2 — FusedSiLU (`fusedSiLUKernel`) -/

/-- AST-driven TileLang frontend for 1-D FusedSiLU programs (`N := B`). -/
def tilelangFusedSiLUFrontend (B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"gate"⟩, ⟨"residual"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := execElemProgram p [(`N, .integer B)] none s

/-- Lowered `.real` `AlgKernel` for 1-D FusedSiLU writing
`out[0..B-1] = residual[j] + (x[j] * gate[j]) * sigmoid(x[j] * gate[j])`. -/
def tilelangFusedSiLUAlg (B : Nat) : AlgKernel :=
  let z : Op .real [B] :=
    .mul .real (.consSame .nil)
      (.load .real (.region ⟨"x"⟩ (.arange B)) .none)
      (.load .real (.region ⟨"gate"⟩ (.arange B)) .none)
  ⟨[⟨"x"⟩, ⟨"gate"⟩, ⟨"residual"⟩], [⟨"out"⟩],
    [.store .real [B]
      (.region ⟨"out"⟩ (.arange B))
      (.add .real (.consSame .nil)
        (.load .real (.region ⟨"residual"⟩ (.arange B)) .none)
        (.mul .real (.consSame .nil) z (.sigmoid z)))
      .none]⟩

theorem tilelangFusedSiLUAlg_execR (R : RoundingModel) (B : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangFusedSiLUAlg B) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          let z := s.readMem ⟨"x"⟩ o * s.readMem ⟨"gate"⟩ o
          MemCell.real (s.readMem ⟨"residual"⟩ o + z * Real.sigmoid z)
        else s.mem r o := by
  refine ⟨(TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem ⟨"out"⟩ i.1.val
        (s.readMem ⟨"residual"⟩ i.1.val +
          (s.readMem ⟨"x"⟩ i.1.val * s.readMem ⟨"gate"⟩ i.1.val) *
            Real.sigmoid (s.readMem ⟨"x"⟩ i.1.val * s.readMem ⟨"gate"⟩ i.1.val))) s, ?_, ?_⟩
  · simp [tilelangFusedSiLUAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex,
      BlockState.writeMemTypedR, BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMem,
      MemCell.real]
  · have h := foldl_writeMem_eq s ⟨"out"⟩ B 0
      (fun j => s.readMem ⟨"residual"⟩ j.val +
        (s.readMem ⟨"x"⟩ j.val * s.readMem ⟨"gate"⟩ j.val) *
          Real.sigmoid (s.readMem ⟨"x"⟩ j.val * s.readMem ⟨"gate"⟩ j.val))
    simpa [Nat.zero_add, Nat.zero_le, Nat.sub_zero] using h

private theorem execBoundElemProgram_fusedSiLU (B : Nat) (hB : B ≤ 2 ^ 31) (s : BlockState) :
    ∃ f, execBoundElemProgram (fusedSiLUBound B) none s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          let z := s.readMem ⟨"x"⟩ o * s.readMem ⟨"gate"⟩ o
          MemCell.real (s.readMem ⟨"residual"⟩ o + z * Real.sigmoid z)
        else s.mem r o := by
  have hgrid : parseGrid1D (fusedSiLUBound B) = some B := rfl
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ j.val
  let gs : Fin B → ℝ := fun j => s.readMem ⟨"gate"⟩ j.val
  let rs : Fin B → ℝ := fun j => s.readMem ⟨"residual"⟩ j.val
  let σ₀ := liftElemDist none B s
  obtain ⟨σ', hrun, hout, hframe⟩ :=
    fused_silu_grid .triv B hB xs gs rs (List.finRange B) (List.nodup_finRange B)
      (fun i => List.mem_finRange i) σ₀ (liftElemDist_numRanks none B s)
      (fun i => liftElemDist_X none B s i.val)
      (fun i => liftElemDist_Gate none B s i.val)
      (fun i => liftElemDist_Residual none B s i.val)
      (liftElemDist_Consts0 none B s)
  refine ⟨projectElemDist s σ', ?_, ?_⟩
  · unfold execBoundElemProgram
    simp only [hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
  · funext r o
    unfold projectElemDist
    dsimp only
    by_cases hr : r = ⟨"out"⟩
    · subst hr
      simp only [↓reduceIte, true_and]
      by_cases ho : o < B
      · simp only [ho, ↓reduceIte]
        have hc := hout ⟨o, ho⟩
        rw [hc]
        rfl
      · simp only [ho, ↓reduceIte]
        have hfr := hframe (addr `Out o) (fun i => addr_Out_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
        rw [hfr, liftElemDist_Out_none]
        rfl
    · simp [hr]

/-- Non-vacuous AST-driven `Projection` for `fusedSiLUKernel`. -/
def tilelangFusedSiLUProjection (B : Nat) (hB : B ≤ 2 ^ 31) :
    Projection (tilelangFusedSiLUFrontend B) where
  lower p :=
    open Classical in
    if p = fusedSiLUKernel then some (tilelangFusedSiLUAlg B) else none
  ports p k h := by
    by_cases hp : p = fusedSiLUKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = fusedSiLUKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; subst hp
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangFusedSiLUAlg_execR R B s
      obtain ⟨fS, hfS, hfS_mem⟩ := execBoundElemProgram_fusedSiLU B hB s
      have hsrc : (tilelangFusedSiLUFrontend B).run fusedSiLUKernel R s = some fS := by
        change ((fusedSiLUKernel.bind [(`N, .integer B)]).toOption.bind
          (fun bound => execBoundElemProgram bound none s)) = some fS
        rw [fusedSiLUKernel_bind]
        exact hfS
      rw [hfA, hsrc]
      simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

private theorem triton_fusedSiLU_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).kernel =
      some (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel := by
  change (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO,
      VeriTile.Bench.Examples.FusedSiLUCorrect.fused_projection]
  rfl

private theorem triton_fusedSiLU_ports (B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).kernel =
      [⟨"x"⟩, ⟨"gate"⟩, ⟨"residual"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).kernel =
      [⟨"out"⟩] := by
  have hp := triton_fusedSiLU_lower B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedMathKernel,
      VeriTile.Bench.Examples.FusedSiLU.Kernels.fused_siluKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
      Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
      VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType]

theorem triton_fusedSiLU_execR (B : Nat) (s : BlockState) :
    ∃ f, execR .triv
        (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel s =
        some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          let z := s.readMem ⟨"x"⟩ o * s.readMem ⟨"gate"⟩ o
          MemCell.real (s.readMem ⟨"residual"⟩ o + z * Real.sigmoid z)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedMathKernel,
    VeriTile.Bench.Examples.FusedSiLU.Kernels.fused_siluKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul]
  rw [foldl_writeMem_eq (f := fun j : Fin B =>
    s.readMem ⟨"residual"⟩ (s.pids 0 * B + j.val) +
      (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val) * s.readMem ⟨"gate"⟩ (s.pids 0 * B + j.val)) *
        Real.sigmoid (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val) * s.readMem ⟨"gate"⟩ (s.pids 0 * B + j.val)))]
  funext r o
  by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
  · rcases hc with ⟨rfl, hge, hlt⟩
    have hsub : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simp [hge, hlt, hsub]
  · simp [hc]

/-- **K-L.7 Pair 2 (FusedSiLU, Triton ≡ TileLang `fused_silu`):**
For every `B ≤ 2^31` and every `BlockState s` with `s.pids 0 = 0`, Triton
`(FusedSiLUCorrect.fusedIO B).kernel` and quoted TileLang `fusedSiLUKernel` satisfy
frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem fusedSiLU_crossFrontend_equiv (B : Nat) (hB : B ≤ 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangFusedSiLUProjection B hB)
      (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).kernel fusedSiLUKernel .triv s := by
  have hT_low := triton_fusedSiLU_lower B
  have hL_low : (tilelangFusedSiLUProjection B hB).lower fusedSiLUKernel =
      some (tilelangFusedSiLUAlg B) := by
    simp [tilelangFusedSiLUProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_fusedSiLU_execR B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFusedSiLUAlg_execR .triv B s
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem, hpid]
    funext r o
    simp
  have hT_ports := triton_fusedSiLU_ports B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower _).bind (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangFusedSiLUProjection B hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFusedSiLUFrontend B).run fusedSiLUKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-! ## Section 5: Pair 3 — FusedSwiglu (`fusedSwigluKernel`, with boundary masks) -/

/-- AST-driven TileLang frontend for 1-D FusedSwiglu programs (`M := B`, `N := n`). -/
def tilelangFusedSwigluFrontend (B n : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"y"⟩]
  outputs _ := [⟨"out"⟩]
  run p _ s := execElemProgram p [(`M, .integer B), (`N, .integer n)] (some .bf16) s

/-- Lowered `.real` `AlgKernel` for TileLang `fused_swiglu`: on `o < n` stores
`(x[o] * sigmoid(x[o])) * y[o]`, on `n ≤ o < B` rewrites `out[o]` as `.real (s.readMem "out" o)`
(matching TileLang's `Out[i] = T.if_then_else(i < N, sil_bf16[0] * y, Out[i])`), and leaves
all cells with `o ≥ B` untouched. -/
def tilelangFusedSwigluAlg (B n : Nat) : AlgKernel :=
  let cond : Op .bool [B] := .lt .nat .scalarR (.arange B) (.constNat n)
  let x : Op .real [B] := .load .real (.region ⟨"x"⟩ (.arange B)) .none
  let y : Op .real [B] := .load .real (.region ⟨"y"⟩ (.arange B)) .none
  let o : Op .real [B] := .load .real (.region ⟨"out"⟩ (.arange B)) .none
  let active : Op .real [B] :=
    .mul .real (.consSame .nil) (.mul .real (.consSame .nil) x (.sigmoid x)) y
  ⟨[⟨"x"⟩, ⟨"y"⟩], [⟨"out"⟩],
    [.store .real [B]
      (.region ⟨"out"⟩ (.arange B))
      (.where cond active o)
      .none]⟩

theorem tilelangFusedSwigluAlg_execR (R : RoundingModel) (B n : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangFusedSwigluAlg B n) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          if o < n then
            MemCell.real ((s.readMem ⟨"x"⟩ o * Real.sigmoid (s.readMem ⟨"x"⟩ o)) * s.readMem ⟨"y"⟩ o)
          else
            MemCell.real (s.readMem ⟨"out"⟩ o)
        else s.mem r o := by
  simp [tilelangFusedSwigluAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.bop, Tile.uop, Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
    NumericDType.mul, ComparableDType.lt,
    BlockState.writeMemTypedR, BlockState.writeMemTyped, BlockState.writeMemAs]
  have h := foldl_writeMem_eq s ⟨"out"⟩ B 0
    (fun j =>
      if j.val < n then
        (s.readMem ⟨"x"⟩ j.val * Real.sigmoid (s.readMem ⟨"x"⟩ j.val)) * s.readMem ⟨"y"⟩ j.val
      else
        s.readMem ⟨"out"⟩ j.val)
  simp only [Nat.zero_add, Nat.zero_le, Nat.sub_zero, true_and] at h
  have hmem :
      ((TileShape.allIndices [B]).foldl
        (fun acc (i : TileIndex [B]) =>
          acc.writeMem ⟨"out"⟩ i.1.val
            (if i.1.val < n then
              (s.readMem ⟨"x"⟩ i.1.val * Real.sigmoid (s.readMem ⟨"x"⟩ i.1.val)) * s.readMem ⟨"y"⟩ i.1.val
            else s.readMem ⟨"out"⟩ i.1.val)) s).mem =
      fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          if o < n then
            MemCell.real ((s.readMem ⟨"x"⟩ o * Real.sigmoid (s.readMem ⟨"x"⟩ o)) * s.readMem ⟨"y"⟩ o)
          else
            MemCell.real (s.readMem ⟨"out"⟩ o)
        else s.mem r o := by
    rw [h]
    funext r o
    by_cases hc : r = ⟨"out"⟩ ∧ o < B
    · rcases hc with ⟨rfl, hlt⟩
      by_cases hn : o < n <;> simp [hlt, hn]
    · simp [hc]
  have hunbot : ∀ (P : Prop) [Decidable P] (a b : ℝ),
      WithBot.unbotD (0 : ℝ) (if P then (some a : WithBot ℝ) else some b) = if P then a else b := by
    intro P _ a b; split_ifs <;> rfl
  simpa [BlockState.writeMem, MemCell.real, hunbot] using hmem

private theorem execBoundElemProgram_fusedSwiglu (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31)
    (s : BlockState) :
    ∃ f, execBoundElemProgram (fusedSwigluBound B n) (some .bf16) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ o < B then
          if o < n then
            MemCell.real ((s.readMem ⟨"x"⟩ o * Real.sigmoid (s.readMem ⟨"x"⟩ o)) * s.readMem ⟨"y"⟩ o)
          else
            MemCell.real (s.readMem ⟨"out"⟩ o)
        else s.mem r o := by
  have hgrid : parseGrid1D (fusedSwigluBound B n) = some B := rfl
  let xs : Fin n → ℝ := fun j => s.readMem ⟨"x"⟩ j.val
  let ys : Fin n → ℝ := fun j => s.readMem ⟨"y"⟩ j.val
  let outInit : Fin B → ℝ := fun j => s.readMem ⟨"out"⟩ j.val
  let σ₀ := liftElemDist (some .bf16) B s
  obtain ⟨σ', hrun, hout, hframe⟩ :=
    fused_swiglu_grid .triv B n hn hB xs ys outInit (List.finRange B) (List.nodup_finRange B)
      (fun i => List.mem_finRange i) σ₀ (liftElemDist_numRanks (some .bf16) B s)
      (fun i => liftElemDist_X (some .bf16) B s i.val)
      (fun i => liftElemDist_Y (some .bf16) B s i.val)
      (fun i _ => liftElemDist_Out_bf16_lt B s i.val i.isLt)
      (liftElemDist_Consts0 (some .bf16) B s)
  refine ⟨projectElemDist s σ', ?_, ?_⟩
  · unfold execBoundElemProgram
    simp only [hgrid, hrun, σ₀, Bind.bind, Option.bind, Except.toOption]
  · funext r o
    unfold projectElemDist
    dsimp only
    by_cases hr : r = ⟨"out"⟩
    · subst hr
      simp only [↓reduceIte, true_and]
      by_cases ho : o < B
      · simp only [ho, ↓reduceIte]
        have hc := hout ⟨o, ho⟩
        by_cases hlt : o < n
        · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢
          rw [hc]
          unfold swigluRoundedCell
          rfl
        · simp only [hlt, ↓reduceDIte, ↓reduceIte] at hc ⊢
          rw [hc]
          rfl
      · simp only [ho, ↓reduceIte]
        have hfr := hframe `Out o (fun i => addr_Out_ne_of_offset (fun heq => ho (heq ▸ i.isLt)))
        rw [hfr, liftElemDist_Out_bf16_ge B s o ho]
        rfl
    · simp [hr]

/-- Non-vacuous AST-driven `Projection` for `fusedSwigluKernel`. -/
def tilelangFusedSwigluProjection (B n : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31) :
    Projection (tilelangFusedSwigluFrontend B n) where
  lower p :=
    open Classical in
    if p = fusedSwigluKernel then some (tilelangFusedSwigluAlg B n) else none
  ports p k h := by
    by_cases hp : p = fusedSwigluKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = fusedSwigluKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; subst hp
      obtain ⟨fA, hfA, hfA_mem⟩ := tilelangFusedSwigluAlg_execR R B n s
      obtain ⟨fS, hfS, hfS_mem⟩ := execBoundElemProgram_fusedSwiglu B n hn hB s
      have hsrc : (tilelangFusedSwigluFrontend B n).run fusedSwigluKernel R s = some fS := by
        change ((fusedSwigluKernel.bind [(`M, .integer B), (`N, .integer n)]).toOption.bind
          (fun bound => execBoundElemProgram bound (some .bf16) s)) = some fS
        rw [fusedSwigluKernel_bind]
        exact hfS
      rw [hfA, hsrc]
      simp only [Option.map_some, hfA_mem, hfS_mem]
    · simp [hp] at h

private theorem triton_fusedSwiglu_lower (n B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).kernel =
      some (VeriTile.Bench.Examples.FusedSwigluCorrect.swiglu_fused_math "x" "y" "out" n B).toAlgKernel := by
  change (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO,
      VeriTile.Bench.Examples.FusedSwigluCorrect.fused_projection]
  rfl

private theorem triton_fusedSwiglu_ports (n B : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).kernel =
      [⟨"x"⟩, ⟨"y"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).kernel =
      [⟨"out"⟩] := by
  have hp := triton_fusedSwiglu_lower n B
  have hports := tritonProjection.ports _ _ hp
  refine ⟨hports.1.symm.trans ?_, hports.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.FusedSwigluCorrect.swiglu_fused_math,
      VeriTile.Bench.Examples.FusedSwiglu.Kernels.swiglu_fusedKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
      Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
      VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType,
      ComputeDType.eraseDType]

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

theorem triton_fusedSwiglu_execR (n B : Nat) (s : BlockState) :
    ∃ f, execR .triv
        (VeriTile.Bench.Examples.FusedSwigluCorrect.swiglu_fused_math "x" "y" "out" n B).toAlgKernel s =
        some f ∧
      f.mem = fun r o =>
        if r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n then
          MemCell.real ((s.readMem ⟨"x"⟩ o * Real.sigmoid (s.readMem ⟨"x"⟩ o)) * s.readMem ⟨"y"⟩ o)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.FusedSwigluCorrect.swiglu_fused_math,
    VeriTile.Bench.Examples.FusedSwiglu.Kernels.swiglu_fusedKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType,
    ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop, Tile.cop,
    NumericDType.add, NumericDType.mul, ComparableDType.lt]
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
          ((s.readMem ⟨"x"⟩ (s.pids 0 * B + i.1.val) *
            Real.sigmoid (s.readMem ⟨"x"⟩ (s.pids 0 * B + i.1.val))) *
            s.readMem ⟨"y"⟩ (s.pids 0 * B + i.1.val))
      else acc) (by
    intro acc i
    by_cases hlt : s.pids 0 * B + i.1.val < n
    · simp [hlt, WithBot.realSigmoid, Option.map₂]
    · simp [hlt])]
  rw [foldl_writeMem_masked_eq (f := fun j : Fin B =>
    (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val) *
      Real.sigmoid (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))) *
      s.readMem ⟨"y"⟩ (s.pids 0 * B + j.val))]
  funext r o
  by_cases hc : r = ⟨"out"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B ∧ o < n
  · rcases hc with ⟨rfl, hge, hlt, hn⟩
    have hsub : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simp [hge, hlt, hn, hsub]
  · simp [hc]

/-- **K-L.7 Pair 3 (FusedSwiglu, Triton ≡ TileLang `fused_swiglu`, with tail masks):**
For every `n ≤ B < 2^31` and every `BlockState s` with `s.pids 0 = 0` whose inactive tail
cells `n ≤ o < B` hold `.real` values (`htail`), Triton `(FusedSwigluCorrect.fusedIO n B).kernel`
and quoted TileLang `fusedSwigluKernel` satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem fusedSwiglu_crossFrontend_equiv (n B : Nat) (hn : n ≤ B) (hB : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 = 0)
    (htail : ∀ o : Nat, n ≤ o → o < B → ∃ v : ℝ, s.mem ⟨"out"⟩ o = MemCell.real v) :
    CrossFrontendEquiv tritonProjection (tilelangFusedSwigluProjection B n hn hB)
      (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).kernel fusedSwigluKernel .triv s := by
  have hT_low := triton_fusedSwiglu_lower n B
  have hL_low : (tilelangFusedSwigluProjection B n hn hB).lower fusedSwigluKernel =
      some (tilelangFusedSwigluAlg B n) := by
    simp [tilelangFusedSwigluProjection]
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_fusedSwiglu_execR n B s
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFusedSwigluAlg_execR .triv B n s
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem, hpid]
    funext r o
    by_cases hr : r = ⟨"out"⟩
    · subst hr
      by_cases ho : o < B
      · by_cases hlt : o < n
        · simp [ho, hlt]
        · obtain ⟨v, hv⟩ := htail o (Nat.le_of_not_lt hlt) ho
          have hread : s.readMem ⟨"out"⟩ o = v := by
            simp [BlockState.readMem, hv]
          simp [ho, hlt, hread, hv]
      · simp [ho]
    · simp [hr]
  have hT_ports := triton_fusedSwiglu_ports n B
  refine ⟨_, _, hT_low, hL_low, hT_ports.1, hT_ports.2, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower _).bind (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangFusedSwigluProjection B n hn hB).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFusedSwigluFrontend B n).run fusedSwigluKernel .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-! ## Section 6: Axiom and Trust-Assumption Audits -/

#axiomsClean tilelangVectorAddProjection
#axiomsClean tilelangBoundVAddProjection
#axiomsClean tilelangVectorAddTiledProjection
#axiomsClean tilelangFusedSiLUProjection
#axiomsClean tilelangFusedSwigluProjection
#axiomsClean vectorAdd_crossFrontend_equiv
#axiomsClean vectorAddCommuted_crossFrontend_equiv
#axiomsClean vectorAddBound_crossFrontend_equiv
#axiomsClean vectorAddTiled_crossFrontend_equiv
#axiomsClean fusedSiLU_crossFrontend_equiv
#axiomsClean fusedSwiglu_crossFrontend_equiv

#print_trust_assumptions vectorAdd_crossFrontend_equiv
#print_trust_assumptions vectorAddTiled_crossFrontend_equiv
#print_trust_assumptions fusedSiLU_crossFrontend_equiv
#print_trust_assumptions fusedSwiglu_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.Elementwise
