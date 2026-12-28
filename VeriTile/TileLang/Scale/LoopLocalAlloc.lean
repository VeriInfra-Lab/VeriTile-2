import VeriTile.TileLang.Scale.Scoped

/-! UNSIGNED (#2804 gap 2, option (c), owner list 85): arbitrary-value allocation semantics and
store-before-read obligation for uncleared in-loop `T.alloc_local` buffers (K28 `DC:294`,
`DC:295`, `DC:305`, `DC:306`).

In the pinned TileScale/TVM parser (`tir/parser.py:215`), each iteration of a `for`/`while` loop
allocates a fresh thread-local buffer whose initial contents are arbitrary until written. The
operational model reuses the thread-local region `Space.local c t` by name across iterations.
Under Option (c):
1. `Scale.scopedBody` (`localFirstStoreOK`) statically admits an in-loop `T.alloc_local` buffer
   only when it has a pure store before any read (keeping K22 missing-`T.clear`, read-before-store,
   unused-in-loop local buffers, and block/fragment loop allocations refused RED).
2. Semantically, each iteration's allocation is modelled by `havocRegion σ r oracle`, which
   overwrites every cell of `r` with an arbitrary `oracle : Addr → MemCell` (leaving all cells
   outside `r` unchanged).
3. `StoreBeforeRead r runIter obs` states that the observable result of an iteration is identical
   for every two allocation oracles `oracle₁ oracle₂`: any proof of a deterministic postcondition
   must therefore show that every cell read from `r` was stored earlier in the same iteration.

Zero-move: additive module; touches no frozen statements or definitions. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace LoopLocalAlloc

/-- Total number of elements in a dense `Expr.Region` (`∏ axis.extent`). -/
def regionSize (r : Expr.Region) : Nat :=
  (r.axes.map (·.extent)).foldl (· * ·) 1

/-- Decidable membership of an address `p` in a dense `Expr.Region` `r`. -/
def inRegionB (r : Expr.Region) (p : Addr) : Bool :=
  (p.space == r.base.space) && (p.region == r.base.region) &&
    decide (r.base.offset ≤ p.offset ∧ p.offset < r.base.offset + regionSize r)

/-- Propositional membership of an address `p` in `r`. -/
def InRegion (r : Expr.Region) (p : Addr) : Prop :=
  p.space = r.base.space ∧ p.region = r.base.region ∧
    r.base.offset ≤ p.offset ∧ p.offset < r.base.offset + regionSize r

theorem inRegionB_eq_true_iff (r : Expr.Region) (p : Addr) :
    inRegionB r p = Bool.true ↔ InRegion r p := by
  simp [inRegionB, InRegion, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, and_assoc]

/-- **Option (c) arbitrary-value allocation:** overwrites every cell in `r` with `oracle p`,
leaving every cell outside `r` unchanged. Quantifying universally over `oracle` models an
arbitrary uninitialized value on each loop iteration's `T.alloc_local`. -/
def havocRegion (σ : DistState) (r : Expr.Region) (oracle : Addr → VeriTile.Triton.MemCell) :
    DistState :=
  { σ with cell := fun p => if inRegionB r p then oracle p else σ.cell p }

theorem havocRegion_mem_in (σ : DistState) (r : Expr.Region)
    (oracle : Addr → VeriTile.Triton.MemCell) {p : Addr} (hp : InRegion r p) :
    (havocRegion σ r oracle).cell p = oracle p := by
  have hb : inRegionB r p = Bool.true := (inRegionB_eq_true_iff r p).mpr hp
  simp [havocRegion, hb]

theorem havocRegion_mem_out (σ : DistState) (r : Expr.Region)
    (oracle : Addr → VeriTile.Triton.MemCell) {p : Addr} (hp : ¬ InRegion r p) :
    (havocRegion σ r oracle).cell p = σ.cell p := by
  have hb : inRegionB r p = Bool.false := by
    by_cases ht : inRegionB r p = Bool.true
    · exact absurd ((inRegionB_eq_true_iff r p).mp ht) hp
    · exact Bool.eq_false_iff.mpr ht
  simp [havocRegion, hb]

/-- **Store-before-read discharge on one cell:** storing `v` into `p` overwrites `oracle p`, so
the resulting cell at `p` is independent of `oracle`. -/
theorem havocRegion_putCell_independent (σ : DistState) (r : Expr.Region)
    (oracle₁ oracle₂ : Addr → VeriTile.Triton.MemCell) (p : Addr) (v : VeriTile.Triton.MemCell) :
    ((havocRegion σ r oracle₁).putCell p v).cell p =
      ((havocRegion σ r oracle₂).putCell p v).cell p := by
  simp [DistState.putCell, Function.update]

/-- **Counterexample on read-before-store:** for any cell `p ∈ r` and any two distinct values
`v₁ ≠ v₂`, two allocation oracles produce distinct cell contents at `p` before a store. -/
theorem havocRegion_read_before_store_depends (σ : DistState) (r : Expr.Region) {p : Addr}
    (hp : InRegion r p) {v₁ v₂ : VeriTile.Triton.MemCell} (hne : v₁ ≠ v₂) :
    ∃ oracle₁ oracle₂ : Addr → VeriTile.Triton.MemCell,
      (havocRegion σ r oracle₁).cell p ≠ (havocRegion σ r oracle₂).cell p := by
  refine ⟨fun _ => v₁, fun _ => v₂, ?_⟩
  rw [havocRegion_mem_in σ r _ hp, havocRegion_mem_in σ r _ hp]
  exact hne

/-- **Semantic store-before-read obligation (Option (c)):** an iteration `runIter` satisfies
`StoreBeforeRead r runIter obs` iff its observable result is invariant under every choice of the
arbitrary per-allocation oracle `oracle` on `r`. -/
def StoreBeforeRead {α : Type} (r : Expr.Region)
    (runIter : DistState → Except String DistState) (obs : DistState → α) : Prop :=
  ∀ σ (oracle₁ oracle₂ : Addr → VeriTile.Triton.MemCell),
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
/-- Stepping a 1D int32 store `nm[idx] = val` on a frame over `havocRegion σ r oracle` writes
`Int32.ofInt z` to `r.base + idx`. -/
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

/-- **Positive K28 `DC:294` store-before-read theorem:** writing `topk_ranks[0] = 3` and then
reading `out[0] = topk_ranks[0]` satisfies `StoreBeforeRead` for **every** arbitrary allocation
oracle on `topk_ranks` (`[2]`, int32). -/
theorem k28_topk_store_before_read (c : Cta) (t : Nat) :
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
  have hEval : ∀ oracle : Addr → VeriTile.Triton.MemCell,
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

/-- **Negative control 1 (K28 unstored slot):** storing only `topk_ranks[0] = 3` and reading the
unstored slot `topk_ranks[1]` into `out[0]` violates `StoreBeforeRead` (witnessed by two oracles
giving `0 ≠ 7`). -/
theorem k28_unstored_slot_not_storeBeforeRead (c : Cta) (t : Nat) :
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
      let oracle : Addr → VeriTile.Triton.MemCell := fun _ => VeriTile.Triton.MemCell.of .int v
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
      simp [InRegion, rTopk, regionSize, Expr.denseAxes]
    have hne01 : ({ rTopk.base with offset := rTopk.base.offset + 1 } : Addr) ≠ rTopk.base := by
      intro h; cases h
    have hcell1 : (f1.memory.cell { rTopk.base with offset := rTopk.base.offset + 1 }).readAs .int = some v := by
      simp [f1, f0, DistState.putCell, Function.update, hne01,
        havocRegion_mem_in _ _ oracle hp1, oracle]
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
    (fun _ => VeriTile.Triton.MemCell.of .int (0 : Int))
    (fun _ => VeriTile.Triton.MemCell.of .int (7 : Int))
  rw [hEval 0, hEval 7] at hEq
  simp [Functor.map, Except.map, DistState.putCell, Function.update] at hEq
  have hRead := congrArg (fun c => c.readAs .int) hEq
  simp at hRead

/-- **Negative control 2 (K22 `DL:128` without `T.clear`):** reading `is_in_rank[0]` directly
into `out[0]` without a prior `T.clear` or store violates `StoreBeforeRead` (`0 ≠ 7`). -/
theorem k22_missing_clear_not_storeBeforeRead (c : Cta) (t : Nat) :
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
      let oracle : Addr → VeriTile.Triton.MemCell := fun _ => VeriTile.Triton.MemCell.of .int v
      runIter (havocRegion (DistState.single default) rInRank oracle) =
        .ok ((havocRegion (DistState.single default) rInRank oracle).putCell rOut.base
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int32.ofInt v).toInt).toInt)) := by
    intro v oracle
    let f0 : Expr.Frame := ⟨havocRegion (DistState.single default) rInRank oracle, names, [], none⟩
    have hp0 : InRegion rInRank rInRank.base := by
      simp [InRegion, rInRank, regionSize, Expr.denseAxes]
    have hcell0 : (f0.memory.cell { rInRank.base with offset := rInRank.base.offset + 0 }).readAs .int = some v := by
      simp [f0, havocRegion_mem_in _ _ oracle hp0, oracle]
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
    (fun _ => VeriTile.Triton.MemCell.of .int (0 : Int))
    (fun _ => VeriTile.Triton.MemCell.of .int (7 : Int))
  rw [hEval 0, hEval 7] at hEq
  simp [Functor.map, Except.map, DistState.putCell, Function.update] at hEq
  have hRead := congrArg (fun c => c.readAs .int) hEq
  simp at hRead

end LoopLocalAlloc
end VeriTile.TileLang.Scale
