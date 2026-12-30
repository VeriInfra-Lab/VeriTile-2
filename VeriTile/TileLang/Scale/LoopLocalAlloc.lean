import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Exec.Footprint

/-! UNSIGNED (#2804 gap 2, option (c), owner list 85): state-dependent arbitrary-value allocation
semantics and store-before-read obligation for uncleared in-loop `T.alloc_local` buffers (K28
`DC:294`, `DC:295`, `DC:305`, `DC:306`).

In the pinned TileScale/TVM parser (`tir/parser.py:215`), each iteration of a `for`/`while` loop
allocates a fresh thread-local buffer whose initial contents are arbitrary until written (and may
reuse stale register/stack values from earlier iterations or receive fresh iteration-varying
values). The operational model reuses the thread-local region `Space.local c t` by name across
iterations. Under Option (c):
1. `Exec.allocate` and `Exec.allocFx` (used by `execStmt`, `stmtFx`, `Program.threadBody` /
   `UnifiedLaunch.launchBody` runs) overwrite every cell of a `T.alloc_local` (`AllocForm.local`)
   region with `ctx.localAllocOracle masked p` via `Exec.havocLocalRegion`
   (`exec_allocate_local_havocs`), where `masked` restricts the incoming `DistState` to the
   allocated region's cells. Quantifying over `oracle : DistState → Addr → MemCell` covers fresh
   arbitrary values (`fun _ p => g p`), iteration-varying values, and stale values of the same
   buffer (`fun σ p => σ.cell p`) while keeping `allocFx.reads` contained in `allocWrites`; values
   left by another buffer, and different values for two iterations with equal region contents, are
   not modeled.
2. `StoreBeforeRead r runIter obs` states that the observable result of an iteration is identical
   for every two state-dependent allocation oracles `oracle₁ oracle₂`: any proof of a deterministic
   postcondition must therefore show that every cell read from `r` was stored earlier in the same
   iteration.
3. On the shared Scale path `ScaleArgs.execContext` keeps the default int-0 oracle; K28 statements
   quantify over every oracle `(o : DistState → Addr → MemCell)`. Path and element coverage of
   first stores are not checked syntactically by `Scale.localFirstStoreOK`; the executor havoc
   carries soundness for statements that quantify over the oracle (on the Scale path the oracle is
   fixed to int 0).
4. This module adds helper lemmas and toy-instance controls (`toy_store_then_read_ok`,
   `toy_unstored_slot_not_storeBeforeRead`, `toy_missing_clear_not_storeBeforeRead`). Overall,
   PR #3033 moves 7 frozen definitions (`Context.mk`, `allocate`, `allocFx`, `stmtFx`, `stmtsFx`,
   `ScaleArgs.execContext`, private `lowerFuel`), affecting signed rows 477–480 (requiring owner
   re-sign) with 0 statement-hash moves. Theorems directly on the quoted K28 (`CombinePatched`)
   and K22 (`GetDispatchLayout`) kernel bodies, plus stale-reuse and iteration-varying probes,
   live in `tests/lean/TileScaleLoopLocalAlloc.lean`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace LoopLocalAlloc

/-- Decidable membership of an address `p` in a dense `Expr.Region` `r`. -/
def inRegionB (r : Expr.Region) (p : Addr) : Bool :=
  (p.space == r.base.space) && (p.region == r.base.region) &&
    decide (r.base.offset ≤ p.offset ∧ p.offset < r.base.offset + Exec.regionSize r)

/-- Propositional membership of an address `p` in `r`. -/
def InRegion (r : Expr.Region) (p : Addr) : Prop :=
  p.space = r.base.space ∧ p.region = r.base.region ∧
    r.base.offset ≤ p.offset ∧ p.offset < r.base.offset + Exec.regionSize r

theorem inRegionB_eq_true_iff (r : Expr.Region) (p : Addr) :
    inRegionB r p = Bool.true ↔ InRegion r p := by
  simp [inRegionB, InRegion, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, and_assoc]

/-- Canonical restriction of `σ` to the cells of `r`, matching the masked incoming state passed to
`oracle` by `Exec.havocLocalRegion`. -/
def maskedRegionState (r : Expr.Region) (σ : DistState) : DistState :=
  { numRanks := 0
    cell := fun q => if inRegionB r q then σ.cell q else VeriTile.Triton.MemCell.of .int (0 : Int)
    context := fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 0⟩ }

theorem maskedRegionState_cell_in (r : Expr.Region) (σ : DistState) {p : Addr} (hp : InRegion r p) :
    (maskedRegionState r σ).cell p = σ.cell p := by
  have hb : inRegionB r p = Bool.true := (inRegionB_eq_true_iff r p).mpr hp
  simp [maskedRegionState, hb]

/-- **Option (c) state-dependent arbitrary-value allocation:** overwrites every cell in `r` with
`oracle (maskedRegionState r σ) p`, leaving every cell outside `r` unchanged. Quantifying
universally over `oracle : DistState → Addr → MemCell` covers fresh arbitrary values
(`fun _ p => g p`), iteration-varying values, and stale register-reuse values (`fun s p => s.cell p`). -/
def havocRegion (σ : DistState) (r : Expr.Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell) : DistState :=
  let masked := maskedRegionState r σ
  { σ with cell := fun p => if inRegionB r p then oracle masked p else σ.cell p }

theorem havocRegion_mem_in (σ : DistState) (r : Expr.Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell) {p : Addr} (hp : InRegion r p) :
    (havocRegion σ r oracle).cell p = oracle (maskedRegionState r σ) p := by
  have hb : inRegionB r p = Bool.true := (inRegionB_eq_true_iff r p).mpr hp
  simp [havocRegion, hb]

theorem havocRegion_mem_in_const (σ : DistState) (r : Expr.Region)
    (g : Addr → VeriTile.Triton.MemCell) {p : Addr} (hp : InRegion r p) :
    (havocRegion σ r (fun _ q => g q)).cell p = g p :=
  havocRegion_mem_in σ r (fun _ q => g q) hp

theorem havocRegion_mem_in_stale (σ : DistState) (r : Expr.Region)
    {p : Addr} (hp : InRegion r p) :
    (havocRegion σ r (fun s q => s.cell q)).cell p = σ.cell p := by
  rw [havocRegion_mem_in σ r (fun s q => s.cell q) hp]
  exact maskedRegionState_cell_in r σ hp

theorem havocRegion_mem_out (σ : DistState) (r : Expr.Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell) {p : Addr} (hp : ¬ InRegion r p) :
    (havocRegion σ r oracle).cell p = σ.cell p := by
  have hb : inRegionB r p = Bool.false := by
    by_cases ht : inRegionB r p = Bool.true
    · exact absurd ((inRegionB_eq_true_iff r p).mp ht) hp
    · exact Bool.eq_false_iff.mpr ht
  simp [havocRegion, hb]

/-- **Store-before-read discharge on one cell:** storing `v` into `p` overwrites the allocated
value, so the resulting cell at `p` is independent of `oracle`. -/
theorem havocRegion_putCell_independent (σ : DistState) (r : Expr.Region)
    (oracle₁ oracle₂ : DistState → Addr → VeriTile.Triton.MemCell)
    (p : Addr) (v : VeriTile.Triton.MemCell) :
    ((havocRegion σ r oracle₁).putCell p v).cell p =
      ((havocRegion σ r oracle₂).putCell p v).cell p := by
  simp [DistState.putCell, Function.update]

/-- **Counterexample on read-before-store:** for any cell `p ∈ r` and any two distinct values
`v₁ ≠ v₂`, two allocation oracles produce distinct cell contents at `p` before a store. -/
theorem havocRegion_read_before_store_depends (σ : DistState) (r : Expr.Region) {p : Addr}
    (hp : InRegion r p) {v₁ v₂ : VeriTile.Triton.MemCell} (hne : v₁ ≠ v₂) :
    ∃ oracle₁ oracle₂ : DistState → Addr → VeriTile.Triton.MemCell,
      (havocRegion σ r oracle₁).cell p ≠ (havocRegion σ r oracle₂).cell p := by
  refine ⟨fun _ _ => v₁, fun _ _ => v₂, ?_⟩
  rw [havocRegion_mem_in_const σ r _ hp, havocRegion_mem_in_const σ r _ hp]
  exact hne

/-- **Semantic store-before-read obligation (Option (c)):** an iteration `runIter` satisfies
`StoreBeforeRead r runIter obs` iff its observable result is invariant under every choice of the
arbitrary state-dependent per-allocation oracle `oracle` on `r`. -/
def StoreBeforeRead {α : Type} (r : Expr.Region)
    (runIter : DistState → Except String DistState) (obs : DistState → α) : Prop :=
  ∀ σ (oracle₁ oracle₂ : DistState → Addr → VeriTile.Triton.MemCell),
    obs <$> runIter (havocRegion σ r oracle₁) = obs <$> runIter (havocRegion σ r oracle₂)

private theorem region1_select_at (base : Addr) (n idx : Nat) (hidx : idx < n) :
    (Expr.Region.mk base (Expr.denseAxes [n]) .int Bool.false).select [.point idx] =
      .ok ⟨{ base with offset := base.offset + idx }, [], .int, Bool.false⟩ := by
  unfold Expr.Region.select
  simp [Expr.denseAxes, hidx, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem eval_nat_lit (f : Expr.Frame) (k : Nat) (hk : k < 2 ^ 31) :
    VeriTile.TileLang.Expr.eval f (.integer k) = .ok (.integer k) := by
  rw [VeriTile.TileLang.Expr.eval]
  have hlt : k < 2147483648 := by omega
  simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- Stepping a 1D int32 store `nm[idx] = val` on a frame writes `Int32.ofInt z` to `r.base + idx`. -/
theorem step_assign_1d_int (f : Expr.Frame) (nm : Name) (base : Addr) (n idx : Nat)
    (rhs : Value) (z : Int) (hidx : idx < n) (hidx31 : idx < 2 ^ 31)
    (hreg : f.names.lookup nm = some (.region ⟨base, Expr.denseAxes [n], .int, Bool.false⟩))
    (hrhs : VeriTile.TileLang.Expr.eval f rhs = .ok (.integer z)) :
    VeriTile.TileLang.Expr.step f (.assign (.index nm [.atIndex (.integer idx)]) rhs) =
      .ok { f with memory := (f.memory.putCell { base with offset := base.offset + idx }
        (VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt)) } := by
  have hi := eval_nat_lit f idx hidx31
  have hsub : VeriTile.TileLang.Expr.subscripts f [.atIndex (.integer idx)] = .ok [.point idx] := by
    simp only [VeriTile.TileLang.Expr.subscripts, hi, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel := region1_select_at base n idx hidx
  simp only [VeriTile.TileLang.Expr.step, hrhs, Bind.bind, Except.bind, Expr.assign,
    Expr.lookupView, hreg, hsub, hsel, List.isEmpty_nil, ↓reduceIte, Bool.false_eq_true,
    Expr.narrow, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.read Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- Evaluating a 1D int32 read `nm[idx]` returns the int32 stored at `base + idx`. -/
theorem eval_index_1d_int (f : Expr.Frame) (nm : Name) (base : Addr) (n idx : Nat) (z : Int)
    (hidx : idx < n) (hidx31 : idx < 2 ^ 31)
    (hreg : f.names.lookup nm = some (.region ⟨base, Expr.denseAxes [n], .int, Bool.false⟩))
    (hcell : (f.memory.cell { base with offset := base.offset + idx }).readAs .int = some z) :
    VeriTile.TileLang.Expr.eval f (.index nm [.atIndex (.integer idx)]) =
      .ok (.integer (Int32.ofInt z).toInt) := by
  have hi := eval_nat_lit f idx hidx31
  have hsub : VeriTile.TileLang.Expr.subscripts f [.atIndex (.integer idx)] = .ok [.point idx] := by
    simp only [VeriTile.TileLang.Expr.subscripts, hi, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel := region1_select_at base n idx hidx
  rw [VeriTile.TileLang.Expr.eval]
  simp only [Expr.lookupView, hreg, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
    hcell, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- `Exec.havocLocalRegion` (used directly inside `Exec.allocate` and `Exec.allocFx`) agrees
cell-for-cell with `havocRegion` everywhere for every state-dependent oracle. -/
theorem havocLocalRegion_cell_eq_havocRegion (σ : DistState) (r : Expr.Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell) (p : Addr) :
    (Exec.havocLocalRegion r oracle σ).cell p = (havocRegion σ r oracle).cell p := by
  by_cases hp : p ∈ Exec.regionCells r
  · rw [Exec.havocLocalRegion_cell_in r oracle σ hp, havocRegion_mem_in σ r oracle hp]
    rfl
  · rw [Exec.havocLocalRegion_cell_out r oracle σ hp, havocRegion_mem_out σ r oracle hp]

/-- **Executor-level havoc theorem:** whenever `Exec.allocate` runs on a `T.alloc_local` record
`a = ⟨nm, .local sh ty⟩` with `havocLocal = true` (the default, and the branch taken by
`execStmt`/`stmtFx` on `T.alloc_local`), every cell `p` in the allocated region `r` holds
`oracle (maskedRegionState r f.memory) p` in the resulting frame, and every cell outside `r` is
unchanged. -/
theorem exec_allocate_local_havocs (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (nm : Name) (sh ty : Value) (tid : Option Nat) (consts : List (Name × Expr.Scalar))
    (oracle : DistState → Addr → VeriTile.Triton.MemCell) (r : Expr.Region)
    (hreg : Exec.region { (Allocation.mk nm (.local sh ty)).addr cta (tid.getD 0) 0 with
        region := ⟨storage nm⟩ } sh ty consts = .ok r) :
    ∃ f', Exec.allocate storage cta f ⟨nm, .local sh ty⟩ tid consts oracle Bool.true = .ok f' ∧
      f'.names = (nm, .region r) :: f.names ∧
      (∀ p, InRegion r p → f'.memory.cell p = oracle (maskedRegionState r f.memory) p) ∧
      (∀ p, ¬ InRegion r p → f'.memory.cell p = f.memory.cell p) := by
  refine ⟨{ f with
            memory := Exec.havocLocalRegion r oracle f.memory
            names := (nm, .region r) :: f.names
            fixed := nm :: f.fixed }, ?_, rfl, ?_, ?_⟩
  · simp [Exec.allocate, hreg, Bind.bind, Except.bind, Pure.pure, Except.pure]
  · intro p hp
    exact Exec.havocLocalRegion_cell_in r oracle f.memory hp
  · intro p hp
    exact Exec.havocLocalRegion_cell_out r oracle f.memory hp

/-- Corollary for a fresh-garbage oracle (`fun _ q => g q`): `Exec.allocate` writes `g p` to every
cell `p ∈ r`, independent of incoming memory `f.memory`. -/
theorem exec_allocate_local_havocs_const (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (nm : Name) (sh ty : Value) (tid : Option Nat) (consts : List (Name × Expr.Scalar))
    (g : Addr → VeriTile.Triton.MemCell) (r : Expr.Region)
    (hreg : Exec.region { (Allocation.mk nm (.local sh ty)).addr cta (tid.getD 0) 0 with
        region := ⟨storage nm⟩ } sh ty consts = .ok r) :
    ∃ f', Exec.allocate storage cta f ⟨nm, .local sh ty⟩ tid consts (fun _ q => g q) Bool.true = .ok f' ∧
      f'.names = (nm, .region r) :: f.names ∧
      (∀ p, InRegion r p → f'.memory.cell p = g p) ∧
      (∀ p, ¬ InRegion r p → f'.memory.cell p = f.memory.cell p) :=
  exec_allocate_local_havocs storage cta f nm sh ty tid consts (fun _ q => g q) r hreg

/-- Corollary for the stale-value reuse oracle (`fun s q => s.cell q`): `Exec.allocate` preserves
every cell of `r` from incoming memory `f.memory`. -/
theorem exec_allocate_local_havocs_stale (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (nm : Name) (sh ty : Value) (tid : Option Nat) (consts : List (Name × Expr.Scalar))
    (r : Expr.Region)
    (hreg : Exec.region { (Allocation.mk nm (.local sh ty)).addr cta (tid.getD 0) 0 with
        region := ⟨storage nm⟩ } sh ty consts = .ok r) :
    ∃ f', Exec.allocate storage cta f ⟨nm, .local sh ty⟩ tid consts (fun s q => s.cell q) Bool.true = .ok f' ∧
      f'.names = (nm, .region r) :: f.names ∧
      (∀ p, f'.memory.cell p = f.memory.cell p) := by
  obtain ⟨f', hA, hN, hIn, hOut⟩ :=
    exec_allocate_local_havocs storage cta f nm sh ty tid consts (fun s q => s.cell q) r hreg
  refine ⟨f', hA, hN, fun p => ?_⟩
  by_cases hp : InRegion r p
  · rw [hIn p hp]
    exact maskedRegionState_cell_in r f.memory hp
  · exact hOut p hp

/-- **Executor-level read-before-store non-determinism:** for any `T.alloc_local` record that
resolves to `r`, any cell `p ∈ r`, and any two distinct values `v₁ ≠ v₂`, running `Exec.allocate`
on the SAME incoming memory `f.memory` with two oracles yields two distinct cell values at `p`. -/
theorem exec_allocate_local_two_oracles (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (nm : Name) (sh ty : Value) (tid : Option Nat) (consts : List (Name × Expr.Scalar))
    (r : Expr.Region)
    (hreg : Exec.region { (Allocation.mk nm (.local sh ty)).addr cta (tid.getD 0) 0 with
        region := ⟨storage nm⟩ } sh ty consts = .ok r)
    {p : Addr} (hp : InRegion r p) {v₁ v₂ : VeriTile.Triton.MemCell} (hne : v₁ ≠ v₂) :
    ∃ (o₁ o₂ : DistState → Addr → VeriTile.Triton.MemCell) (f₁ f₂ : Expr.Frame),
      Exec.allocate storage cta f ⟨nm, .local sh ty⟩ tid consts o₁ Bool.true = .ok f₁ ∧
      Exec.allocate storage cta f ⟨nm, .local sh ty⟩ tid consts o₂ Bool.true = .ok f₂ ∧
      f₁.memory.cell p = v₁ ∧ f₂.memory.cell p = v₂ ∧ f₁.memory.cell p ≠ f₂.memory.cell p := by
  obtain ⟨f₁, h₁, -, hin₁, -⟩ :=
    exec_allocate_local_havocs_const storage cta f nm sh ty tid consts (fun _ => v₁) r hreg
  obtain ⟨f₂, h₂, -, hin₂, -⟩ :=
    exec_allocate_local_havocs_const storage cta f nm sh ty tid consts (fun _ => v₂) r hreg
  exact ⟨fun _ _ => v₁, fun _ _ => v₂, f₁, f₂, h₁, h₂, hin₁ p hp, hin₂ p hp,
    by rw [hin₁ p hp, hin₂ p hp]; exact hne⟩

/-- **Toy instance (positive):** on a synthetic 2-statement sequence writing `topk_ranks[0] = 3`
and then reading `out[0] = topk_ranks[0]`, `StoreBeforeRead` holds for **every** arbitrary
state-dependent allocation oracle on a `[2]` int32 region. (Toy control only — does not discharge
K28; quoted K28 and K22 theorems are in `tests/lean/TileScaleLoopLocalAlloc.lean`.) -/
theorem toy_store_then_read_ok (c : Cta) (t : Nat) :
    let rTopk : Expr.Region :=
      ⟨⟨.local c t, ⟨"topk_ranks"⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
    let rOut : Expr.Region :=
      ⟨⟨.local c t, ⟨"out"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let names : List (Name × Expr.Scalar) := [(`topk_ranks, .region rTopk), (`out, .region rOut)]
    let runIter (σ : DistState) : Except String DistState := do
      let f0 : Expr.Frame := ⟨σ, names, [], none⟩
      let f1 ← VeriTile.TileLang.Expr.step f0
        (.assign (.index `topk_ranks [.atIndex (.integer 0)]) (.integer 3))
      let f2 ← VeriTile.TileLang.Expr.step f1
        (.assign (.index `out [.atIndex (.integer 0)]) (.index `topk_ranks [.atIndex (.integer 0)]))
      return f2.memory
    StoreBeforeRead rTopk runIter (fun σ => σ.cell rOut.base) := by
  intro rTopk rOut names runIter σ oracle₁ oracle₂
  have hEval : ∀ oracle : DistState → Addr → VeriTile.Triton.MemCell,
      runIter (havocRegion σ rTopk oracle) =
        .ok (((havocRegion σ rTopk oracle).putCell rTopk.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt 3).toInt)).putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt 3).toInt).toInt)) := by
    intro oracle
    let f0 : Expr.Frame := ⟨havocRegion σ rTopk oracle, names, [], none⟩
    have h1 : VeriTile.TileLang.Expr.step f0
        (.assign (.index `topk_ranks [.atIndex (.integer 0)]) (.integer 3)) =
        .ok { f0 with memory := (f0.memory.putCell rTopk.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt 3).toInt)) } := by
      simpa [rTopk, f0] using step_assign_1d_int f0 `topk_ranks rTopk.base 2 0 (.integer 3) 3
        (by decide) (by decide) (by simp [f0, names, List.lookup, rTopk]) (eval_nat_lit f0 3 (by decide))
    let f1 : Expr.Frame := { f0 with memory := (f0.memory.putCell rTopk.base
      (VeriTile.Triton.MemCell.of .int (Int32.ofInt 3).toInt)) }
    have hrhs : VeriTile.TileLang.Expr.eval f1 (.index `topk_ranks [.atIndex (.integer 0)]) =
        .ok (.integer (Int32.ofInt (Int32.ofInt 3).toInt).toInt) := by
      simpa [rTopk, f1] using eval_index_1d_int f1 `topk_ranks rTopk.base 2 0 (Int32.ofInt 3).toInt
        (by decide) (by decide) (by simp [f1, f0, names, List.lookup, rTopk])
        (by simp [f1, DistState.putCell, Function.update])
    have h2 : VeriTile.TileLang.Expr.step f1
        (.assign (.index `out [.atIndex (.integer 0)]) (.index `topk_ranks [.atIndex (.integer 0)])) =
        .ok { f1 with memory := (f1.memory.putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt 3).toInt).toInt)) } := by
      have hne : (`out == `topk_ranks) = Bool.false := by decide
      simpa [rOut, f1] using step_assign_1d_int f1 `out rOut.base 1 0
        (.index `topk_ranks [.atIndex (.integer 0)]) (Int32.ofInt (Int32.ofInt 3).toInt).toInt
        (by decide) (by decide) (by simp [f1, f0, names, List.lookup, hne, rOut]) hrhs
    simp only [runIter, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [h1]
    dsimp only
    rw [h2]
  rw [hEval oracle₁, hEval oracle₂]
  simp [Functor.map, Except.map, DistState.putCell, Function.update]

/-- **Toy instance (negative control 1 — unstored slot):** on a synthetic 2-statement sequence
storing only `topk_ranks[0] = 3` and reading the unstored slot `topk_ranks[1]` into `out[0]`,
`StoreBeforeRead` fails (witnessed by two oracles giving `0 ≠ 7`). -/
theorem toy_unstored_slot_not_storeBeforeRead (c : Cta) (t : Nat) :
    let rTopk : Expr.Region :=
      ⟨⟨.local c t, ⟨"topk_ranks"⟩, 0⟩, Expr.denseAxes [2], .int, Bool.false⟩
    let rOut : Expr.Region :=
      ⟨⟨.local c t, ⟨"out"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let names : List (Name × Expr.Scalar) := [(`topk_ranks, .region rTopk), (`out, .region rOut)]
    let runIter (σ : DistState) : Except String DistState := do
      let f0 : Expr.Frame := ⟨σ, names, [], none⟩
      let f1 ← VeriTile.TileLang.Expr.step f0
        (.assign (.index `topk_ranks [.atIndex (.integer 0)]) (.integer 3))
      let f2 ← VeriTile.TileLang.Expr.step f1
        (.assign (.index `out [.atIndex (.integer 0)]) (.index `topk_ranks [.atIndex (.integer 1)]))
      return f2.memory
    ¬ StoreBeforeRead rTopk runIter (fun σ => σ.cell rOut.base) := by
  intro rTopk rOut names runIter hsbr
  have hEval : ∀ (v : Int),
      let oracle : DistState → Addr → VeriTile.Triton.MemCell :=
        fun _ _ => VeriTile.Triton.MemCell.of .int v
      runIter (havocRegion (DistState.single default) rTopk oracle) =
        .ok (((havocRegion (DistState.single default) rTopk oracle).putCell rTopk.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt 3).toInt)).putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt v).toInt).toInt)) := by
    intro v oracle
    let f0 : Expr.Frame := ⟨havocRegion (DistState.single default) rTopk oracle, names, [], none⟩
    have h1 : VeriTile.TileLang.Expr.step f0
        (.assign (.index `topk_ranks [.atIndex (.integer 0)]) (.integer 3)) =
        .ok { f0 with memory := (f0.memory.putCell rTopk.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt 3).toInt)) } := by
      simpa [rTopk, f0] using step_assign_1d_int f0 `topk_ranks rTopk.base 2 0 (.integer 3) 3
        (by decide) (by decide) (by simp [f0, names, List.lookup, rTopk]) (eval_nat_lit f0 3 (by decide))
    let f1 : Expr.Frame := { f0 with memory := (f0.memory.putCell rTopk.base
      (VeriTile.Triton.MemCell.of .int (Int32.ofInt 3).toInt)) }
    have hp1 : InRegion rTopk { rTopk.base with offset := rTopk.base.offset + 1 } := by
      simp [InRegion, rTopk, Exec.regionSize, Expr.denseAxes]
    have hne01 : ({ rTopk.base with offset := rTopk.base.offset + 1 } : Addr) ≠ rTopk.base := by
      intro h; cases h
    have hcell1 : (f1.memory.cell { rTopk.base with offset := rTopk.base.offset + 1 }).readAs .int = some v := by
      simp [f1, f0, DistState.putCell, Function.update, hne01,
        havocRegion_mem_in_const _ _ (fun _ => VeriTile.Triton.MemCell.of .int v) hp1, oracle]
    have hrhs : VeriTile.TileLang.Expr.eval f1 (.index `topk_ranks [.atIndex (.integer 1)]) =
        .ok (.integer (Int32.ofInt v).toInt) :=
      eval_index_1d_int f1 `topk_ranks rTopk.base 2 1 v
        (by decide) (by decide) (by simp [f1, f0, names, List.lookup, rTopk]) hcell1
    have h2 : VeriTile.TileLang.Expr.step f1
        (.assign (.index `out [.atIndex (.integer 0)]) (.index `topk_ranks [.atIndex (.integer 1)])) =
        .ok { f1 with memory := (f1.memory.putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt v).toInt).toInt)) } := by
      have hne : (`out == `topk_ranks) = Bool.false := by decide
      simpa [rOut, f1] using step_assign_1d_int f1 `out rOut.base 1 0
        (.index `topk_ranks [.atIndex (.integer 1)]) (Int32.ofInt v).toInt
        (by decide) (by decide) (by simp [f1, f0, names, List.lookup, hne, rOut]) hrhs
    simp only [runIter, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [h1]
    dsimp only
    rw [h2]
  have hEq := hsbr (DistState.single default)
    (fun _ _ => VeriTile.Triton.MemCell.of .int (0 : Int))
    (fun _ _ => VeriTile.Triton.MemCell.of .int (7 : Int))
  rw [hEval 0, hEval 7] at hEq
  simp [Functor.map, Except.map, DistState.putCell, Function.update] at hEq
  have hRead := congrArg (fun c => c.readAs .int) hEq
  simp at hRead

/-- **Toy instance (negative control 2 — missing clear):** on a synthetic 1-statement read
`out[0] = is_in_rank[0]` without a prior `T.clear` or store, `StoreBeforeRead` fails (`0 ≠ 7`). -/
theorem toy_missing_clear_not_storeBeforeRead (c : Cta) (t : Nat) :
    let rInRank : Expr.Region :=
      ⟨⟨.local c t, ⟨"is_in_rank"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let rOut : Expr.Region :=
      ⟨⟨.local c t, ⟨"out"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩
    let names : List (Name × Expr.Scalar) := [(`is_in_rank, .region rInRank), (`out, .region rOut)]
    let runIter (σ : DistState) : Except String DistState := do
      let f0 : Expr.Frame := ⟨σ, names, [], none⟩
      let f1 ← VeriTile.TileLang.Expr.step f0
        (.assign (.index `out [.atIndex (.integer 0)]) (.index `is_in_rank [.atIndex (.integer 0)]))
      return f1.memory
    ¬ StoreBeforeRead rInRank runIter (fun σ => σ.cell rOut.base) := by
  intro rInRank rOut names runIter hsbr
  have hEval : ∀ (v : Int),
      let oracle : DistState → Addr → VeriTile.Triton.MemCell :=
        fun _ _ => VeriTile.Triton.MemCell.of .int v
      runIter (havocRegion (DistState.single default) rInRank oracle) =
        .ok ((havocRegion (DistState.single default) rInRank oracle).putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt v).toInt).toInt)) := by
    intro v oracle
    let f0 : Expr.Frame := ⟨havocRegion (DistState.single default) rInRank oracle, names, [], none⟩
    have hp0 : InRegion rInRank rInRank.base := by
      simp [InRegion, rInRank, Exec.regionSize, Expr.denseAxes]
    have hcell0 : (f0.memory.cell { rInRank.base with offset := rInRank.base.offset + 0 }).readAs .int = some v := by
      simp [f0, havocRegion_mem_in_const _ _ (fun _ => VeriTile.Triton.MemCell.of .int v) hp0, oracle]
    have hrhs : VeriTile.TileLang.Expr.eval f0 (.index `is_in_rank [.atIndex (.integer 0)]) =
        .ok (.integer (Int32.ofInt v).toInt) :=
      eval_index_1d_int f0 `is_in_rank rInRank.base 1 0 v
        (by decide) (by decide) (by simp [f0, names, List.lookup, rInRank]) hcell0
    have h1 : VeriTile.TileLang.Expr.step f0
        (.assign (.index `out [.atIndex (.integer 0)]) (.index `is_in_rank [.atIndex (.integer 0)])) =
        .ok { f0 with memory := (f0.memory.putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt v).toInt).toInt)) } := by
      have hne : (`out == `is_in_rank) = Bool.false := by decide
      simpa [rOut, f0] using step_assign_1d_int f0 `out rOut.base 1 0
        (.index `is_in_rank [.atIndex (.integer 0)]) (Int32.ofInt v).toInt
        (by decide) (by decide) (by simp [f0, names, List.lookup, hne, rOut]) hrhs
    simp [runIter, f0, h1, Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hEq := hsbr (DistState.single default)
    (fun _ _ => VeriTile.Triton.MemCell.of .int (0 : Int))
    (fun _ _ => VeriTile.Triton.MemCell.of .int (7 : Int))
  rw [hEval 0, hEval 7] at hEq
  simp [Functor.map, Except.map, DistState.putCell, Function.update] at hEq
  have hRead := congrArg (fun c => c.readAs .int) hEq
  simp at hRead

end LoopLocalAlloc
end VeriTile.TileLang.Scale
