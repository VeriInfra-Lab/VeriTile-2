import bench.tilelang.examples.welford.Kernels
import bench.examples.Welford.RealCorrect
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel

/-! AST-driven exact-real correctness proofs for K-L.5 (#232): `Welford`.

Key properties proved directly from the quoted TileLang ASTs in `Kernels.lean`
(zero tag-equality dispatch — mutating any statement in `Kernels.lean` breaks the proof):
1. **Loop-carried fragment buffers (`welford_online`):** `T.alloc_fragment([1], T.float32)`
   buffers `cnt_f`, `mean_f`, `m2_f` are initialized via signed A5.5 `T.clear` and
   threaded sequentially across iterations `0 .. N - 1` of `T.Serial(N)`. Proves the
   exact Welford loop-invariant recurrence
     `cnt_k = k`, `mean_k = (∑_{i < k} x_i) / k`, `m2_k = ∑_{i < k} (x_i - mean_k)^2`.
2. **Two-pass counterpart (`welford_twopass`):** Uses signed A5.2 `T.copy`, signed A5.5
   `T.fill(ones_f, 1)` + `T.reduce_sum`, `T.Parallel(N)` squared deviations, and
   `T.reduce_sum`.
3. **Per-CTA & whole-grid correctness + cell-for-cell agreement:** Proves both variants
   match exact `(welfordMean, welfordM2, welfordVar)` for arbitrary `Nodup` covering
   schedules and every `RoundingModel R`, with full global exterior frame preservation.
4. **Signed A5.7 `Parallel.runAll_perm`:** Order- and thread-assignment-invariance for
   `welford_twopass`'s `T.Parallel(N)` loop.
5. **Cross-frontend specification connection (`M = 1`):** Connects `welford_online` and
   `welford_twopass` at `M = 1` (address `0` per-program contract) to the exact real spec
   of `bench/examples/Welford/RealCorrect.lean`.
6. **AST-driven negative controls:** `welford_online_sq_delta` (`delta * delta`),
   `welford_online_reset_in_loop` (`T.clear(m2_f)` inside `T.Serial(N)`), and
   `TL_ENABLE_FAST_MATH: True`. -/
namespace VeriTile.Bench.TileLang.Examples.Welford
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton

/-! ## 1. Exact real mathematical specification & Welford recurrence -/

noncomputable def welfordMean {n : Nat} (xs : Fin n → ℝ) : ℝ :=
  (∑ j : Fin n, xs j) / (n : ℝ)

noncomputable def welfordM2 {n : Nat} (xs : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, (xs j - welfordMean xs) ^ 2

noncomputable def welfordVar {n : Nat} (xs : Fin n → ℝ) : ℝ :=
  welfordM2 xs / (n : ℝ)

noncomputable def prefixSum {n : Nat} (xs : Fin n → ℝ) (k : Nat) : ℝ :=
  ∑ j : Fin n, if j.val < k then xs j else 0

noncomputable def prefixMean {n : Nat} (xs : Fin n → ℝ) (k : Nat) : ℝ :=
  if k = 0 then 0 else prefixSum xs k / (k : ℝ)

noncomputable def prefixM2 {n : Nat} (xs : Fin n → ℝ) (k : Nat) : ℝ :=
  ∑ j : Fin n, if j.val < k then (xs j - prefixMean xs k) ^ 2 else 0

theorem prefixSum_zero {n : Nat} (xs : Fin n → ℝ) : prefixSum xs 0 = 0 := by
  simp [prefixSum]

theorem prefixSum_succ {n : Nat} (xs : Fin n → ℝ) {k : Nat} (hk : k < n) :
    prefixSum xs (k + 1) = prefixSum xs k + xs ⟨k, hk⟩ := by
  unfold prefixSum
  have hsplit : ∀ j : Fin n,
      (if j.val < k + 1 then xs j else 0) =
      (if j.val < k then xs j else 0) + (if j = ⟨k, hk⟩ then xs j else 0) := by
    intro j
    by_cases hlt : j.val < k
    · have hne : j ≠ ⟨k, hk⟩ := fun h => by subst h; dsimp at hlt; omega
      have hlt1 : j.val < k + 1 := Nat.lt_succ_of_lt hlt
      simp [hlt, hlt1, hne]
    · by_cases heq : j.val = k
      · have hj : j = ⟨k, hk⟩ := Fin.ext heq
        simp [hj]
      · have hne : j ≠ ⟨k, hk⟩ := fun h => heq (congrArg Fin.val h)
        have hn1 : ¬ j.val < k + 1 := by omega
        simp [hlt, hn1, hne]
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp

theorem prefixSum_full {n : Nat} (xs : Fin n → ℝ) :
    prefixSum xs n = ∑ j : Fin n, xs j := by
  unfold prefixSum
  congr 1; ext j; simp [j.isLt]

theorem prefixMean_zero {n : Nat} (xs : Fin n → ℝ) : prefixMean xs 0 = 0 := by
  simp [prefixMean]

theorem prefixMean_full {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) :
    prefixMean xs n = welfordMean xs := by
  have hne : n ≠ 0 := Nat.ne_of_gt hn
  simp [prefixMean, welfordMean, hne, prefixSum_full]

theorem prefixM2_zero {n : Nat} (xs : Fin n → ℝ) : prefixM2 xs 0 = 0 := by
  simp [prefixM2]

theorem prefixM2_full {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) :
    prefixM2 xs n = welfordM2 xs := by
  unfold prefixM2 welfordM2
  rw [prefixMean_full hn]
  congr 1; ext j; simp [j.isLt]

private theorem prefixCount_eq {n : Nat} {k : Nat} (hk : k ≤ n) :
    (∑ j : Fin n, if j.val < k then (1 : ℝ) else 0) = (k : ℝ) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hlt : k < n := Nat.lt_of_succ_le hk
    have hsplit : ∀ j : Fin n,
        (if j.val < k + 1 then (1 : ℝ) else 0) =
        (if j.val < k then (1 : ℝ) else 0) + (if j = ⟨k, hlt⟩ then (1 : ℝ) else 0) := by
      intro j
      by_cases h1 : j.val < k
      · have hne : j ≠ ⟨k, hlt⟩ := fun h => by subst h; dsimp at h1; omega
        simp [h1, Nat.lt_succ_of_lt h1, hne]
      · by_cases h2 : j.val = k
        · have hj : j = ⟨k, hlt⟩ := Fin.ext h2
          simp [hj]
        · have hne : j ≠ ⟨k, hlt⟩ := fun h => h2 (congrArg Fin.val h)
          simp [h1, show ¬ j.val < k + 1 by omega, hne]
    simp_rw [hsplit]
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp [ih (Nat.le_of_lt hlt)]

/-- Exact Welford mean update recurrence over `ℝ`. -/
theorem welford_step_mean {n : Nat} (xs : Fin n → ℝ) {k : Nat} (hk : k < n) :
    prefixMean xs (k + 1) =
      prefixMean xs k + (xs ⟨k, hk⟩ - prefixMean xs k) / ((k : ℝ) + 1) := by
  have hk1_pos : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have hk1_ne : (k : ℝ) + 1 ≠ 0 := hk1_pos.ne'
  cases k with
  | zero =>
    simp [prefixMean, prefixSum_succ xs hk, prefixSum_zero]
  | succ k' =>
    have hk_ne : ((k' + 1 : Nat) : ℝ) ≠ 0 := by positivity
    simp only [prefixMean, Nat.succ_ne_zero, ↓reduceIte, prefixSum_succ xs hk, Nat.cast_succ]
    field_simp [hk_ne, hk1_ne]
    ring

/-- Exact Welford M2 update recurrence over `ℝ`:
`M2_{k+1} = M2_k + (x_k - μ_k) * (x_k - μ_{k+1})`. -/
theorem welford_step_m2 {n : Nat} (xs : Fin n → ℝ) {k : Nat} (hk : k < n) :
    prefixM2 xs (k + 1) =
      prefixM2 xs k + (xs ⟨k, hk⟩ - prefixMean xs k) * (xs ⟨k, hk⟩ - prefixMean xs (k + 1)) := by
  rw [welford_step_mean xs hk]
  set μ := prefixMean xs k
  set x := xs ⟨k, hk⟩
  set δ := x - μ
  set μ' := μ + δ / ((k : ℝ) + 1)
  have hk1_ne : (k : ℝ) + 1 ≠ 0 := by positivity
  have hsplit : ∀ j : Fin n,
      (if j.val < k + 1 then (xs j - μ') ^ 2 else 0) =
      (if j.val < k then (xs j - μ') ^ 2 else 0) +
      (if j = ⟨k, hk⟩ then (xs j - μ') ^ 2 else 0) := by
    intro j
    by_cases h1 : j.val < k
    · have hne : j ≠ ⟨k, hk⟩ := fun h => by subst h; dsimp at h1; omega
      simp [h1, Nat.lt_succ_of_lt h1, hne]
    · by_cases h2 : j.val = k
      · have hj : j = ⟨k, hk⟩ := Fin.ext h2
        simp [hj]
      · have hne : j ≠ ⟨k, hk⟩ := fun h => h2 (congrArg Fin.val h)
        simp [h1, show ¬ j.val < k + 1 by omega, hne]
  have hsum_k : (∑ j : Fin n, if j.val < k then xs j else 0) = (k : ℝ) * μ := by
    change prefixSum xs k = (k : ℝ) * prefixMean xs k
    cases k with
    | zero => simp [prefixSum_zero, prefixMean_zero]
    | succ k' =>
      have hne : ((k' + 1 : Nat) : ℝ) ≠ 0 := by positivity
      simp only [prefixMean, Nat.succ_ne_zero, ↓reduceIte]
      field_simp [hne]
  have hexpand : ∀ j : Fin n,
      (if j.val < k then (xs j - μ') ^ 2 else 0) =
      (if j.val < k then (xs j - μ) ^ 2 else 0) +
      2 * (μ - μ') * (if j.val < k then xs j else 0) +
      ((μ - μ') ^ 2 - 2 * (μ - μ') * μ) * (if j.val < k then (1 : ℝ) else 0) := by
    intro j
    split_ifs <;> ring
  unfold prefixM2
  rw [welford_step_mean xs hk]
  change (∑ j : Fin n, if j.val < k + 1 then (xs j - μ') ^ 2 else 0) =
    (∑ j : Fin n, if j.val < k then (xs j - μ) ^ 2 else 0) + δ * (x - μ')
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp only [Finset.mem_univ, ↓reduceIte]
  simp_rw [hexpand]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hsum_k, prefixCount_eq (Nat.le_of_lt hk)]
  change (∑ j : Fin n, if j.val < k then (xs j - μ) ^ 2 else 0) +
      2 * (μ - μ') * ((k : ℝ) * μ) +
      ((μ - μ') ^ 2 - 2 * (μ - μ') * μ) * (k : ℝ) + (x - μ') ^ 2 =
    (∑ j : Fin n, if j.val < k then (xs j - μ) ^ 2 else 0) + δ * (x - μ')
  simp only [μ', δ]
  field_simp [hk1_ne]
  ring

theorem prefixM2_nonneg {n : Nat} (xs : Fin n → ℝ) (k : Nat) : 0 ≤ prefixM2 xs k := by
  apply Finset.sum_nonneg
  intro j _
  split_ifs
  · exact sq_nonneg _
  · exact le_refl 0

/-- Exact M2 accumulated by the buggy `welford_online_sq_delta` kernel (`delta * delta`). -/
noncomputable def sqDeltaM2 {n : Nat} (xs : Fin n → ℝ) : Nat → ℝ
  | 0 => 0
  | k + 1 =>
    if hk : k < n then
      sqDeltaM2 xs k + (xs ⟨k, hk⟩ - prefixMean xs k) ^ 2
    else
      sqDeltaM2 xs k

/-- Algebraic gap between `sqDeltaM2` and true `prefixM2`:
every step `k` adds a strictly non-negative excess `(delta_k)^2 / (k + 1)`. -/
theorem sqDeltaM2_sub_prefixM2 {n : Nat} (xs : Fin n → ℝ) :
    ∀ k ≤ n,
      sqDeltaM2 xs k - prefixM2 xs k =
        ∑ j : Fin n, if j.val < k then
          (xs j - prefixMean xs j.val) ^ 2 / ((j.val : ℝ) + 1)
        else 0 := by
  intro k
  induction k with
  | zero => intro _; simp [sqDeltaM2, prefixM2_zero]
  | succ k ih =>
    intro hkn
    have hk : k < n := Nat.lt_of_succ_le hkn
    have hsplit : ∀ j : Fin n,
        (if j.val < k + 1 then (xs j - prefixMean xs j.val) ^ 2 / ((j.val : ℝ) + 1) else 0) =
        (if j.val < k then (xs j - prefixMean xs j.val) ^ 2 / ((j.val : ℝ) + 1) else 0) +
        (if j = ⟨k, hk⟩ then (xs j - prefixMean xs j.val) ^ 2 / ((j.val : ℝ) + 1) else 0) := by
      intro j
      by_cases h1 : j.val < k
      · have hne : j ≠ ⟨k, hk⟩ := fun h => by subst h; dsimp at h1; omega
        simp [h1, Nat.lt_succ_of_lt h1, hne]
      · by_cases h2 : j.val = k
        · have hj : j = ⟨k, hk⟩ := Fin.ext h2
          simp [hj]
        · have hne : j ≠ ⟨k, hk⟩ := fun h => h2 (congrArg Fin.val h)
          simp [h1, show ¬ j.val < k + 1 by omega, hne]
    simp_rw [hsplit]
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp only [Finset.mem_univ, ↓reduceIte]
    rw [← ih (Nat.le_of_lt hk), sqDeltaM2, dif_pos hk, welford_step_m2 xs hk, welford_step_mean xs hk]
    have hk1_ne : (k : ℝ) + 1 ≠ 0 := by positivity
    field_simp [hk1_ne]
    ring

/-- Whenever `0 < n` and any element `j` has `xs j ≠ prefixMean xs j.val` (for instance `xs 0 ≠ 0`
or any non-constant row), `sqDeltaM2 xs n > welfordM2 xs`. -/
theorem welfordM2_lt_sqDeltaM2 {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ)
    (j0 : Fin n) (hne : xs j0 ≠ prefixMean xs j0.val) :
    welfordM2 xs < sqDeltaM2 xs n := by
  have hgap := sqDeltaM2_sub_prefixM2 xs n (le_refl n)
  rw [prefixM2_full hn] at hgap
  have hterm_pos : 0 < (xs j0 - prefixMean xs j0.val) ^ 2 / ((j0.val : ℝ) + 1) := by
    apply div_pos
    · exact sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
    · positivity
  have hsum_pos : 0 < ∑ j : Fin n,
      if j.val < n then (xs j - prefixMean xs j.val) ^ 2 / ((j.val : ℝ) + 1) else 0 := by
    apply Finset.sum_pos'
    · intro j _
      simp only [j.isLt, ↓reduceIte]
      exact div_nonneg (sq_nonneg _) (by positivity)
    · exact ⟨j0, Finset.mem_univ j0, by simpa [j0.isLt] using hterm_pos⟩
  linarith

/-! ## 2. Addresses and AST-driven TileLang CTA executor (supporting `T.Serial` & `T.Parallel`) -/

def addr (r : Name) (offset : Nat := 0) : Addr :=
  ⟨.global 0, ⟨r.toString⟩, offset⟩

def fragAddr (cta : Cta) (r : Name) (offset : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨r.toString⟩, offset⟩

private theorem fragAddr_ne_of_region {cta : Cta} {r₁ r₂ : Name} {o₁ o₂ : Nat}
    (h : r₁.toString ≠ r₂.toString) :
    fragAddr cta r₁ o₁ ≠ fragAddr cta r₂ o₂ := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem fragAddr_ne_of_offset {cta : Cta} {r : Name} {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    fragAddr cta r o₁ ≠ fragAddr cta r o₂ := fun heq =>
  h (by simpa [fragAddr] using congrArg Addr.offset heq)

private theorem global_ne_frag {r₁ r₂ : Name} {cta : Cta} {o₁ o₂ : Nat} :
    addr r₁ o₁ ≠ fragAddr cta r₂ o₂ := fun heq => by
  have := congrArg Addr.space heq; cases this

private theorem addr_ne_of_region {r₁ r₂ : Name} {o₁ o₂ : Nat} (h : r₁.toString ≠ r₂.toString) :
    addr r₁ o₁ ≠ addr r₂ o₂ := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem addr_ne_of_offset {r : Name} {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    addr r o₁ ≠ addr r o₂ := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by simp [DistState.putCell, Function.update_of_ne h]

private theorem putCell_cell_eq (σ : DistState) (p : Addr) (c : MemCell) :
    (σ.putCell p c).cell p = c := by simp [DistState.putCell]

private def mkRegion (base : Addr) (shape dtype : Value) : Except String Expr.Region := do
  let ns ← match shape with
    | .list xs | .tuple xs => xs.mapM fun
      | .integer n => .ok n
      | _ => throw "shape needs specialization"
    | _ => throw "expected a list or tuple shape"
  let (d, i64) ← match dtype with
    | .ident `T.int32 => .ok (.int, Bool.false)
    | .ident `T.int64 => .ok (.int, Bool.true)
    | .ident `T.bool => .ok (.bool, Bool.false)
    | .ident `T.float32 => .ok (.fp32, Bool.false)
    | .ident `T.float16 => .ok (.fp16, Bool.false)
    | .ident `T.bfloat16 => .ok (.bf16, Bool.false)
    | _ => throw "expected one of the six admitted tensor dtypes"
  return { base, axes := Expr.denseAxes ns, dtype := d, int64 := i64 }

private def resolveBufferOperand (f : Expr.Frame) : Value → Except String Expr.Region
  | .ident n =>
    match f.names.lookup n with
    | some (.region r) => .ok r
    | _ => .error s!"unknown buffer {n}"
  | .index n xs => do
    let r ← match f.names.lookup n with
      | some (.region r) => .ok r
      | _ => .error s!"unknown buffer {n}"
    let subs ← Expr.subscripts f xs
    r.select subs
  | _ => .error "expected buffer name or slice"

/-- Run `n` iterations `0, 1, ..., n - 1` of a loop body, binding `loopVar := .integer k`
in each iteration and threading `fAfter.memory` (carrying fragment buffer updates!) from
iteration `k` to `k + 1`. -/
noncomputable def runLoopIters (loopVar : Name)
    (step : Expr.Frame → Except String Expr.Frame) :
    Nat → Expr.Frame → Except String Expr.Frame
  | 0, f => .ok f
  | k + 1, f => do
    let fPrev ← runLoopIters loopVar step k f
    let fIter : Expr.Frame := { fPrev with names := (loopVar, .integer k) :: fPrev.names }
    let fAfter ← step fIter
    pure { fPrev with memory := fAfter.memory }

/-! AST-driven single-statement and statement-list executor for TileLang CTA bodies.
Supports fragment allocations, signed A5.2 `T.copy`, signed A5.5 `Ops.reduceLibrary`
(`T.clear`, `T.fill`, `T.reduce_sum`, ...), `T.Serial` (loop-carried fragment state!),
`T.Parallel`, and A3.4-f `Expr.step` scalar/buffer operations directly from the quoted AST. -/
mutual
noncomputable def execTileLangStmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) : Statement → Except String Expr.Frame
  | s@(.assign (.variable n) (.call `T.alloc_fragment _)) =>
    match allocs.find? (·.name == n) with
    | some a =>
      match a.form with
      | .fragment sh ty => do
        let r ← mkRegion (a.addr cta 0 0) sh ty
        pure { f with names := (n, .region r) :: f.names, fixed := n :: f.fixed }
      | _ => Expr.step f s
    | none => .error s!"missing allocation record for {n}"
  | s@(.invoke _ _) => do
    let op ← s.tileOp
    if op.contract == `T.copy then
      let some srcV := op.operand? `src | throw "T.copy missing src"
      let some dstV := op.operand? `dst | throw "T.copy missing dst"
      let src ← resolveBufferOperand f srcV
      let dst ← resolveBufferOperand f dstV
      match (Ops.copyContract R (.cta cta) src dst).run f.memory with
      | some σ' => pure { f with memory := σ' }
      | none => .error "T.copy contract precondition failed"
    else
      match TileOpCall.run Ops.reduceLibrary (.cta cta) f.names op f.memory with
      | some σ' => pure { f with memory := σ' }
      | none => .error s!"tileOp {op.contract} contract failed"
  | s@(.loop _ _ _ body) => do
    let lf ← s.loopForm
    match lf.schedule, lf.ranges with
    | .parallel, [⟨v, .integer 0, hi, .integer 1⟩]
    | .serial, [⟨v, .integer 0, hi, .integer 1⟩] => do
      let .integer hiVal ← Expr.eval f hi | throw "loop extent must be integer"
      unless 0 ≤ hiVal do throw "negative loop extent"
      runLoopIters v (execTileLangStmts R allocs cta body) hiVal.toNat f
    | _, _ => .error "unsupported loop form"
  | s => Expr.step f s

noncomputable def execTileLangStmts (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (stmts : List Statement) (f : Expr.Frame) : Except String Expr.Frame :=
  match stmts with
  | [] => .ok f
  | s :: rest => do
    let f' ← execTileLangStmt R allocs cta f s
    execTileLangStmts R allocs cta rest f'
end

/-- AST-driven whole-CTA executor: validates `p.accepted`, `p.kernelContext`, `p.allocations`,
and CTA launch bounds, initializes global tensor views from the quoted AST, and runs the
launch body with `execTileLangStmts`. -/
noncomputable def execTileLangCta (R : RoundingModel) (p : Program) (cta : Cta) (σ : DistState) :
    Except String DistState := do
  unless p.mode == .tileLang && p.accepted do throw "program not accepted in tileLang mode"
  let proc ← match p.definition with
    | .direct f => .ok f
    | .factory .. => throw "expected direct procedure"
  let pre := Params.preludeOf proc.body
  let [.kernel _ _ body, .ret (.ident result)] := proc.body.drop pre.length
    | throw "expected single launch followed by return"
  let declarations ← Params.readPrelude {} pre
  let decls := declarations.annotations
  unless (declarations.created.lookup result).isSome do throw "returned tensor not created"
  let ctx ← p.kernelContext
  let allocs ← p.allocations
  unless cta.rank < σ.numRanks do throw "CTA rank out of bounds"
  let params ← proc.params.mapM fun
    | .required n => do
      let some (sh, ty) := decls.lookup n | throw s!"missing tensor annotation for {n}"
      pure (n, Expr.Scalar.region (← mkRegion ⟨.global cta.rank, ⟨n.toString⟩, 0⟩ sh ty))
    | _ => throw "unsupported parameter form"
  let created ← declarations.created.mapM fun (n, sh, ty) => do
    pure (n, Expr.Scalar.region (← mkRegion ⟨.global cta.rank, ⟨n.toString⟩, 0⟩ sh ty))
  unless cta.pid.length == ctx.binders.length && ctx.grid.length == ctx.binders.length do
    throw "CTA pid rank mismatch"
  let mut gridBinds : List (Name × Expr.Scalar) := []
  for ((b, g), c) in (ctx.binders.zip ctx.grid).zip cta.pid do
    let .integer ext := g | throw "grid extent needs specialization"
    unless c < ext do throw "CTA coordinate out of bounds"
    gridBinds := (b, .integer c) :: gridBinds
  let fixed := params.map Prod.fst ++ created.map Prod.fst ++ ctx.binders
  unless fixed.Nodup do throw "duplicate kernel parameter/binder names"
  let initNames := gridBinds ++ params ++ created
  let f0 : Expr.Frame := ⟨σ, initNames, fixed, some (.real R)⟩
  let fEnd ← execTileLangStmts R allocs cta body f0
  pure fEnd.memory

/-- Multi-CTA covering-schedule executor over an arbitrary list of row CTAs. -/
noncomputable def runSchedule {m : Nat} (R : RoundingModel) (p : Program) :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | row :: rest, s => do
    let s1 ← execTileLangCta R p ⟨0, [row.val]⟩ s
    runSchedule R p rest s1

/-! ## 3. A3.4-f `Expr.eval` / `Expr.step` and A5.2 / A5.5 primitive lemmas -/

private theorem select_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Fin n) :
    ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).select [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := dt } := by
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hj0, hjn, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, Bool.true_and, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem select_2d_row_slice_0n (rName : Name) (m n : Nat) (r : Fin m) :
    ({ base := addr rName 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } : Expr.Region).select
        [.point (r.val : Int), .range (some 0) (some (n : Int))] =
      .ok { base := addr rName (r.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, Option.getD_some, sub_zero, le_refl, Int.toNat_natCast, Int.toNat_zero,
    Nat.zero_mul, Nat.add_zero, Nat.zero_add, beq_self_eq_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure, addr]
  simp

section ExprEvalHelpers
open private lookupView read assign binary floatBinary unary negate floats from VeriTile.TileLang.DSL.Expr

private noncomputable def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num

private theorem eval_ident (f : Expr.Frame) (n : Name) (v : Expr.Scalar)
    (h : f.names.lookup n = some v) : Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

private theorem eval_int (f : Expr.Frame) (n : Nat) (h : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, pure, Except.pure, bind, Except.bind]

private theorem eval_dec_1_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 Bool.true 1 : ℝ))) = _
  rw [ofSci_1_0]

private theorem eval_index1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (base : Addr) (n : Nat)
    (idxExpr : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩ (.index buf [.atIndex idxExpr]) =
      readFpCell R (mem.cell { base with offset := base.offset + j.val }) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select_1d base n .fp32 j]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

private theorem eval_fp32_add (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .add x y) = .ok (.float .fp32 (some (a + b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_add_real (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .real (some b))) :
    Expr.eval f (.binary .add x y) = .ok (.float .fp32 (some (a + b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_sub (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .sub x y) = .ok (.float .fp32 (some (a - b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_mul (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul x y) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_div (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ) (_hb : b ≠ 0)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (a / b))) := by
  rw [Expr.eval, hx, hy, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .div (.float .fp32 (some a)) (.float .fp32 (some b)) =
        .ok (.float .fp32 ((Expr.Floats.real R).div (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp [Expr.Floats.real, WithBot.realDiv]
  all_goals intro h; cases h

private theorem step_assign_var_fresh (f : Expr.Frame) (nm : Name) (rhs : Value) (v : ℝ)
    (hfresh : nm ∉ f.fixed) (hnone : f.names.lookup nm = none)
    (heval : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.variable nm) rhs) = .ok { f with names := (nm, .float .fp32 (some v)) :: f.names } := by
  rw [Expr.step, heval]
  simp only [bind, Except.bind, assign, hfresh, hnone, ↓reduceIte]
  rfl

private theorem step_store_frag1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (cta : Cta) (buf : Name) (n : Nat)
    (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (fragAddr cta buf j.val) (.of .fp32 (some v)) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hidx hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (fragAddr cta buf 0) n .fp32 j
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hlk, hsub, hsel]
  simp only [fragAddr, Nat.zero_add]
  with_unfolding_all rfl

private theorem step_store_global1_bf16 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (m : Nat)
    (idxExpr rhs : Value) (r : Fin m) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := addr buf 0, axes := [⟨m, 1⟩], dtype := .bf16 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer r.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr buf r.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some v))) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hidx hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := addr buf 0, axes := [⟨m, 1⟩], dtype := .bf16 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (r.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (addr buf 0) m .bf16 r
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hlk, hsub, hsel]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

private theorem step_store_global1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (m : Nat)
    (idxExpr rhs : Value) (r : Fin m) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := addr buf 0, axes := [⟨m, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer r.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr buf r.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v))) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hidx hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := addr buf 0, axes := [⟨m, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (r.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (addr buf 0) m .fp32 r
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hlk, hsub, hsel]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

end ExprEvalHelpers

/-! ### Signed A5.2 `T.copy` and A5.5 `T.clear`, `T.fill`, `T.reduce_sum` lemmas -/

private theorem indices_1d (n : Nat) :
    Expr.indices [n] = (List.range n).map fun j => [j] := by
  simp [Expr.indices]
  induction n with
  | zero => rfl
  | succ k ih => simp [List.range_succ, ih]

private theorem pointAddr_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Nat) :
    ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).pointAddr [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.pointAddr]

private theorem addrAt_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Nat) :
    ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).addrAt [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.addrAt, Expr.offsetOf]

private theorem mem_cells_1d (base : Addr) (n : Nat) (dt : TileDType) (p : Addr) :
    p ∈ ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).cells ↔
      ∃ j : Fin n, p = { base with offset := base.offset + j.val } := by
  rw [Expr.mem_cells, Expr.Region.addrs, List.mem_map]
  simp only [Expr.Region.extents, List.map, indices_1d, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨_, ⟨j, hj, rfl⟩, rfl⟩
    exact ⟨⟨j, hj⟩, addrAt_1d base n dt j⟩
  · rintro ⟨j, rfl⟩
    exact ⟨[j.val], ⟨j.val, j.isLt, rfl⟩, addrAt_1d base n dt j.val⟩

private theorem nodup_pointAddr_1d (base : Addr) (n : Nat) (dt : TileDType) :
    ((Expr.indices [n]).map ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).pointAddr).Nodup := by
  rw [indices_1d, List.map_map]
  refine List.Nodup.map (fun a b hab => ?_) List.nodup_range
  have h1 : ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).pointAddr [a] =
      ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).pointAddr [b] := hab
  simp only [pointAddr_1d] at h1
  have h2 := congrArg Addr.offset h1
  dsimp at h2; omega

private theorem copy_row_to_frag (R : RoundingModel) (cta : Cta) (hrank : cta.rank = 0)
    (srcName dstName : Name) (n baseOff : Nat) (σ : DistState)
    (hsrc : ∀ j : Fin n, (σ.cell (addr srcName (baseOff + j.val))).1 = .fp32) :
    let src : Expr.Region := { base := addr srcName baseOff, axes := [⟨n, 1⟩], dtype := .fp32 }
    let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
    ∃ σ', (Ops.copyContract R (.cta cta) src dst).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin n, σ'.cell (fragAddr cta dstName j.val) = σ.cell (addr srcName (baseOff + j.val))) ∧
      (∀ a : Addr, (∀ j : Fin n, a ≠ fragAddr cta dstName j.val) → σ'.cell a = σ.cell a) := by
  intro src dst
  have hadm : Ops.copyAdmits (.cta cta) src dst = Bool.true := by
    unfold Ops.copyAdmits
    have hsp1 : Ops.copySpace cta src.base.space = Bool.true := by simp [src, addr, Ops.copySpace, hrank]
    have hsp2 : Ops.copySpace cta dst.base.space = Bool.true := by simp [dst, fragAddr, Ops.copySpace]
    have hdt : Ops.copyDTypes src dst = Bool.true := by simp [src, dst, Ops.copyDTypes]
    have hsh : (src.extents == dst.extents) = Bool.true := by simp [src, dst, Expr.Region.extents]
    have hfr : (!(Ops.isFragment src.base.space && Ops.isFragment dst.base.space)) = Bool.true := by
      simp [src, addr, Ops.isFragment]
    have hdisj : ∀ p ∈ src.addrs, p ∉ dst.addrs := by
      intro p hp hpd
      simp only [Expr.Region.addrs, List.mem_map] at hp hpd
      obtain ⟨_, _, rfl⟩ := hp; obtain ⟨_, _, heq⟩ := hpd
      have hsp' := congrArg Addr.space heq
      simp [src, dst, Expr.Region.addrAt, addr, fragAddr] at hsp'
    have hnd : ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup := by
      by_cases hn1 : n = 1
      · subst hn1; simp [Ops.copyIndices, dst, Expr.Region.extents, Expr.squeeze, Expr.indices]
      · have hsq : Expr.squeeze dst.extents = [n] := by simp [dst, Expr.Region.extents, Expr.squeeze, hn1]
        have hci : Ops.copyIndices dst = (List.range n).map (fun j => [j]) := by
          simp [Ops.copyIndices, hsq, indices_1d]
        rw [hci, List.map_map]
        apply List.Nodup.map _ List.nodup_range
        intro a b hab
        have ha : dst.addrAt (Expr.expand dst.extents [a]) = fragAddr cta dstName a := by
          simp [dst, Expr.Region.extents, Expr.expand, hn1, addrAt_1d, fragAddr]
        have hb : dst.addrAt (Expr.expand dst.extents [b]) = fragAddr cta dstName b := by
          simp [dst, Expr.Region.extents, Expr.expand, hn1, addrAt_1d, fragAddr]
        simp only [Function.comp_apply, ha, hb] at hab
        exact congrArg Addr.offset hab
    simpa [Agent.cta?, hsp1, hsp2, hdt, hsh, hfr, hnd] using hdisj
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.copyContract_run_isSome R (.cta cta) src dst σ).trans hadm)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.copyContract_sound R (.cta cta) src dst).confined σ σ' hrun
    rfl
  refine ⟨σ', hrun, hnumRanks, ?_, ?_⟩
  · intro j
    have hs : src.select ([j.val].map fun i => .point (Int.ofNat i)) =
        .ok { base := addr srcName (baseOff + j.val), axes := [], dtype := .fp32 } := by
      simpa [src, addr] using select_1d (addr srcName baseOff) n .fp32 j
    have hd : dst.select ([j.val].map fun i => .point (Int.ofNat i)) =
        .ok { base := fragAddr cta dstName j.val, axes := [], dtype := .fp32 } := by
      simpa [dst, fragAddr] using select_1d (fragAddr cta dstName 0) n .fp32 j
    exact Ops.copyContract_read R (.cta cta) (src := src) (dst := dst) rfl (Or.inl rfl) hrun hs hd (hsrc j)
  · intro a ha
    refine (Ops.copyContract_sound R (.cta cta) src dst).frame hrun ?_
    intro hmem
    have hcell := Ops.copyContract_writes_subset R (.cta cta) src dst σ hmem
    rw [Expr.mem_cells, Expr.Region.addrs, List.mem_map] at hcell
    obtain ⟨idx, hidx, rfl⟩ := hcell
    have hidx' : idx ∈ (List.range n).map (fun j => [j]) := by
      simpa [dst, Expr.Region.extents, indices_1d] using hidx
    rw [List.mem_map] at hidx'
    obtain ⟨j, hj, rfl⟩ := hidx'
    have hlt : j < n := List.mem_range.mp hj
    have heq : dst.addrAt [j] = fragAddr cta dstName j := by simp [dst, addrAt_1d, fragAddr]
    exact ha ⟨j, hlt⟩ heq

section ReduceOpHelpers
open private regionOperand fillValue floatFillMax dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce

private theorem clear_frag1D (cta : Cta) (buf : Name)
    (names : List (Name × Expr.Scalar)) (σ : DistState)
    (hbuf : names.lookup buf = some (.region { base := fragAddr cta buf 0, axes := [⟨1, 1⟩], dtype := .fp32 })) :
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names
        ⟨`T.clear, [(`buffer, some (.ident buf))]⟩ σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta buf 0) = .of .fp32 (some 0) ∧
      (∀ a : Addr, a ≠ fragAddr cta buf 0 → σ'.cell a = σ.cell a) := by
  let reg : Expr.Region := { base := fragAddr cta buf 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hreg : regionOperand names (some (.ident buf)) = .ok reg := by
    simp [regionOperand, hbuf, reg]
  have hcb : Ops.clearBuilder (.cta cta) names ⟨`T.clear, [(`buffer, some (.ident buf))]⟩ =
      .ok (Ops.clearContract (.cta cta) reg) := by
    simp [Ops.clearBuilder, TileOpCall.operand?, List.lookup, hreg, bind, pure, Except.bind, Except.pure]
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names
      ⟨`T.clear, [(`buffer, some (.ident buf))]⟩ σ = (Ops.clearContract (.cta cta) reg).run σ :=
    TileOpCall.run_of_build rfl hcb σ
  have hok : Ops.FillOk (.cta cta) reg (MemCell.of reg.dtype (BlockState.defaultCarrier reg.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]; exact rfl
  have hrun_some : ((Ops.clearContract (.cta cta) reg).run σ).isSome := by
    simp [Ops.Contract.run, Ops.clearContract, Ops.fillContract, Ops.writeContract, hok]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.mp hrun_some
  have hrunW : (Ops.writeContract (.cta cta) (Ops.FillOk (.cta cta) reg (MemCell.of reg.dtype (BlockState.defaultCarrier reg.dtype)))
      ∅ reg.cells (fun _ _ => MemCell.of reg.dtype (BlockState.defaultCarrier reg.dtype))).run σ = some σ' := hrun
  obtain ⟨-, hσ'⟩ := Ops.writeContract_run hrunW
  refine ⟨σ', hrunEq.trans hrun, by rw [hσ']; rfl, ?_, ?_⟩
  · have hmem : fragAddr cta buf 0 ∈ reg.cells := by
      rw [mem_cells_1d]
      exact ⟨⟨0, by decide⟩, by simp [fragAddr]⟩
    simpa [reg, BlockState.defaultCarrier] using Ops.clearContract_read (.cta cta) hrun hmem
  · intro a ha
    rw [hσ']
    apply Ops.overlay_cell_of_not_mem
    intro hmem
    rw [mem_cells_1d] at hmem
    rcases hmem with ⟨j, rfl⟩
    exact ha (by simp [fragAddr])

private theorem fill_frag1D_one (cta : Cta) (buf : Name) (n : Nat)
    (names : List (Name × Expr.Scalar)) (σ : DistState)
    (hbuf : names.lookup buf = some (.region { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 })) :
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names
        ⟨`T.fill, [(`buffer, some (.ident buf)), (`value, some (.integer 1))]⟩ σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin n, σ'.cell (fragAddr cta buf j.val) = .of .fp32 (some 1)) ∧
      (∀ a : Addr, (∀ j : Fin n, a ≠ fragAddr cta buf j.val) → σ'.cell a = σ.cell a) := by
  let reg : Expr.Region := { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  have hreg : regionOperand names (some (.ident buf)) = .ok reg := by
    simp [regionOperand, hbuf, reg]
  have hfv : fillValue reg (some (.integer 1)) = .ok (.of .fp32 (some 1)) := by
    simp [fillValue, reg, Ops.floatDType?, Ops.floatCell,
      FloatDType.ofWithBot, floatFillMax, pure, Except.pure]
  have hfb : Ops.fillBuilder (.cta cta) names
      ⟨`T.fill, [(`buffer, some (.ident buf)), (`value, some (.integer 1))]⟩ =
      .ok (Ops.fillContract (.cta cta) reg (.of .fp32 (some 1))) := by
    have hop1 : (⟨`T.fill, [(`buffer, some (.ident buf)), (`value, some (.integer 1))]⟩ : TileOpCall).operand? `buffer = some (.ident buf) := rfl
    have hop2 : (⟨`T.fill, [(`buffer, some (.ident buf)), (`value, some (.integer 1))]⟩ : TileOpCall).operand? `value = some (.integer 1) := rfl
    unfold Ops.fillBuilder
    simp only [hop1, hop2, hreg, bind, pure, Except.bind, Except.pure, hfv]
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names
      ⟨`T.fill, [(`buffer, some (.ident buf)), (`value, some (.integer 1))]⟩ σ =
      (Ops.fillContract (.cta cta) reg (.of .fp32 (some 1))).run σ :=
    TileOpCall.run_of_build rfl hfb σ
  have hok : Ops.FillOk (.cta cta) reg (.of .fp32 (some 1)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]; exact rfl
  have hrun_some : ((Ops.fillContract (.cta cta) reg (.of .fp32 (some 1))).run σ).isSome := by
    simp [Ops.Contract.run, Ops.fillContract, Ops.writeContract, hok]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.mp hrun_some
  have hrunW : (Ops.writeContract (.cta cta) (Ops.FillOk (.cta cta) reg (.of .fp32 (some 1)))
      ∅ reg.cells (fun _ _ => .of .fp32 (some 1))).run σ = some σ' := hrun
  obtain ⟨-, hσ'⟩ := Ops.writeContract_run hrunW
  refine ⟨σ', hrunEq.trans hrun, by rw [hσ']; rfl, ?_, ?_⟩
  · intro j
    have hmem : fragAddr cta buf j.val ∈ reg.cells := by
      rw [mem_cells_1d]
      exact ⟨j, by simp [fragAddr]⟩
    exact Ops.fillContract_read (.cta cta) hrun hmem
  · intro a ha
    rw [hσ']
    apply Ops.overlay_cell_of_not_mem
    intro hmem
    rw [mem_cells_1d] at hmem
    rcases hmem with ⟨j, rfl⟩
    exact ha j (by simp [fragAddr])

private theorem fold_sum_range {n : Nat} (hn : 0 < n) (g : Nat → ℝ) :
    Ops.ReduceKind.sum.fold ((List.range n).map fun j => (some (g j) : WithBot ℝ)) =
      some (∑ j : Fin n, g j.val) := by
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ k =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    unfold Ops.ReduceKind.fold
    have hfold : ∀ (init : ℝ) (l : List ℝ),
        (l.map fun r => (some r : WithBot ℝ)).foldl
          (fun acc y => Ops.lift₂ (· + ·) acc (y.map id)) (some init) =
          some (init + l.sum) := by
      intro init l
      induction l generalizing init with
      | nil => simp
      | cons a rest ih =>
        simp only [List.map_cons, List.foldl_cons, List.sum_cons]
        have hstep : Ops.lift₂ (· + ·) (some init) ((some a : WithBot ℝ).map id) = some (init + a) := rfl
        rw [hstep, ih (init + a), add_assoc]
    have hmap : ((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))) =
        ((List.range k).map fun j => g (j + 1)).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    change (((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))).foldl
      (fun acc y => Ops.lift₂ (· + ·) acc (y.map id)) (some (g 0))) = _
    rw [hmap, hfold]
    congr 1
    rw [Fin.sum_univ_succ]
    congr 1
    clear hmap hfold
    induction k with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, Fin.sum_univ_castSucc]
      simp [ih]

private theorem reduceSum_frag1D_neg1 (cta : Cta) (srcName dstName : Name) (n : Nat) (hn : 0 < n)
    (names : List (Name × Expr.Scalar)) (σ : DistState) (vs : Fin n → ℝ)
    (hsrc : names.lookup srcName = some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdst : names.lookup dstName = some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hval : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vs j))) :
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names
        ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
          (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (∑ j : Fin n, vs j)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  let call : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
      (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .sum (.cta cta) names call =
      .ok (Ops.reduceContract .sum (.cta cta) src dst 0 Bool.true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.neg (.integer 1)) := rfl
    have hop4 : call.operand? `clear = some (.boolean Bool.true) := rfl
    unfold Ops.reduceBuilder
    rw [hop1, hop2, hop3, hop4]
    simp only [regionOperand, hsrc, hdst, dimOperand, boolOperand,
      src, dst, bind, pure, Except.bind, Except.pure]
    rfl
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ =
      (Ops.reduceContract .sum (.cta cta) src dst 0 Bool.true).run σ :=
    TileOpCall.run_of_build rfl hbuild σ
  have hok : Ops.ReduceOk (.cta cta) src dst 0 := by
    refine ⟨by simp [src], Or.inr (by simp [src, dst]), ?_, by simp [src, Ops.floatDType?],
      by simp [dst, Ops.floatDType?], by simp [src, dst, fragAddr, Ops.reduceSpaces],
      by simp [Agent.cta?], ?_, ?_, ?_⟩
    · simpa [src, Expr.Region.extents] using hn
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · simp [dst, Expr.Region.extents, Expr.indices]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.reduceContract_run_isSome .sum (.cta cta) src dst 0 Bool.true σ).mpr hok)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.reduceContract_sound .sum (.cta cta) src dst 0 Bool.true).confined σ σ' hrun
    rfl
  refine ⟨σ', hrunEq.trans hrun, hnumRanks, ?_, ?_⟩
  · have hmem0 : [0] ∈ Expr.indices dst.extents := by simp [dst, Expr.Region.extents, Expr.indices]
    have hread := Ops.reduceContract_read .sum (.cta cta) hrun hmem0
    have hdst0 : dst.pointAddr [0] = fragAddr cta dstName 0 := by simp [dst, pointAddr_1d, fragAddr]
    rw [hdst0] at hread; rw [hread]
    unfold Ops.reduceValue Ops.reduceInputs
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, ↓reduceIte, Ops.reduceSrcIdx,
      List.length_cons, List.length_nil, lt_self_iff_false, List.set_cons_zero]
    let g : Nat → ℝ := fun j => if h : j < n then vs ⟨j, h⟩ else 0
    have hmap : (List.range n).map (fun j =>
        Ops.readFloat .fp32 (σ.cell (Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j]))) =
        (List.range n).map (fun j => (some (g j) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hlt : j < n := List.mem_range.mp hj
      have hpa : Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
          fragAddr cta srcName j := by simp [pointAddr_1d, fragAddr]
      rw [hpa, hval ⟨j, hlt⟩]; simp only [g, hlt, ↓reduceDIte]; rfl
    change Ops.floatCell .fp32 (Ops.ReduceKind.sum.fold _) = _
    rw [hmap]
    have hfold := fold_sum_range hn g
    have hsum : (∑ j : Fin n, g j.val) = ∑ j : Fin n, vs j := by
      apply Finset.sum_congr rfl; intro j _; simp [g, j.isLt]
    rw [hsum] at hfold
    exact congrArg (Ops.floatCell .fp32) hfold
  · intro a ha
    refine (Ops.reduceContract_sound .sum (.cta cta) src dst 0 Bool.true).frame hrun ?_
    intro hmem
    obtain ⟨o, ho, rfl⟩ := hmem
    have ho0 : o = [0] := by simpa [dst, Expr.Region.extents, Expr.indices] using ho
    subst ho0
    exact ha (by simp [dst, pointAddr_1d, fragAddr])

end ReduceOpHelpers

/-! ## 4. Shared launch entry lemma for `mkWelfordProgram` -/

private def initWelfordNames (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [ (`row, .integer row.val),
    (`X, .region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }),
    (`Mean, .region { base := addr `Mean 0, axes := [⟨m, 1⟩], dtype := .bf16 }),
    (`M2, .region { base := addr `M2 0, axes := [⟨m, 1⟩], dtype := .fp32 }),
    (`Var, .region { base := addr `Var 0, axes := [⟨m, 1⟩], dtype := .bf16 }) ]

private def initWelfordFixed : List Name := [`X, `Mean, `M2, `Var, `row]

private theorem exec_mkWelfordProgram (R : RoundingModel) (name : Name) (m n : Nat)
    (row : Fin m) (body : List Statement) (allocs : List Allocation)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hacc : (mkWelfordProgram name m n body).accepted = Bool.true)
    (hallocs : (mkWelfordProgram name m n body).allocations = .ok allocs) :
    execTileLangCta R (mkWelfordProgram name m n body) ⟨0, [row.val]⟩ s =
      (execTileLangStmts R allocs ⟨0, [row.val]⟩ body
        ⟨s, initWelfordNames m n row, initWelfordFixed, some (.real R)⟩).map (·.memory) := by
  have hctx : (mkWelfordProgram name m n body).kernelContext =
      .ok ⟨[.integer m], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
  have hpre : Params.readPrelude {}
      [.annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
       .annotate `Mean (.list [.integer m]) (.ident `T.bfloat16),
       .annotate `M2 (.list [.integer m]) (.ident `T.float32),
       .assign (.variable `Var) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`X, .list [.integer m, .integer n], .ident `T.float32),
                            (`Mean, .list [.integer m], .ident `T.bfloat16),
                            (`M2, .list [.integer m], .ident `T.float32)],
            created := [(`Var, .list [.integer m], .ident `T.bfloat16)] } := rfl
  have hrowLt : row.val < m := row.isLt
  unfold execTileLangCta
  rw [hacc, hctx, hallocs]
  simp only [mkWelfordProgram, Params.preludeOf, hpre, mkRegion, initWelfordFixed,
    List.drop, List.length, List.map, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    List.cons_append, List.nil_append, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.forIn_cons, List.forIn_nil, List.zip, List.zipWith, List.lookup,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Mean == `X) = Bool.false from rfl,
    show (`M2 == `X) = Bool.false from rfl,
    show (`M2 == `Mean) = Bool.false from rfl,
    Option.isSome_some,
    hrank, hrowLt, beq_self_eq_true, Bool.and_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure,
    initWelfordNames, addr, Expr.denseAxes]
  rfl

private theorem execStmts_append (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (xs ys : List Statement) (f : Expr.Frame) :
    execTileLangStmts R allocs cta (xs ++ ys) f =
      (execTileLangStmts R allocs cta xs f).bind (execTileLangStmts R allocs cta ys) := by
  induction xs generalizing f with
  | nil => rfl
  | cons s rest ih =>
    simp only [List.cons_append, execTileLangStmts, bind, Except.bind]
    cases execTileLangStmt R allocs cta f s with
    | error e => rfl
    | ok f' => exact ih f'

private theorem exec_loop_serial_stmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (n : Nat) (hn31 : n < 2 ^ 31) (f : Expr.Frame) (body : List Statement) :
    execTileLangStmt R allocs cta f (.loop [`i] `T.Serial [.pos (.integer n)] body) =
      runLoopIters `i (execTileLangStmts R allocs cta body) n f := by
  have hlf : Statement.loopForm (.loop [`i] `T.Serial [.pos (.integer n)] body) =
      .ok ⟨.serial, [⟨`i, .integer 0, .integer n, .integer 1⟩], body⟩ := rfl
  simp only [execTileLangStmt, hlf, eval_int f n hn31,
    Int.natCast_nonneg, Int.toNat_natCast, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem exec_loop_parallel_stmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (n : Nat) (hn31 : n < 2 ^ 31) (f : Expr.Frame) (body : List Statement) :
    execTileLangStmt R allocs cta f (.loop [`j] `T.Parallel [.pos (.integer n)] body) =
      runLoopIters `j (execTileLangStmts R allocs cta body) n f := by
  have hlf : Statement.loopForm (.loop [`j] `T.Parallel [.pos (.integer n)] body) =
      .ok ⟨.parallel, [⟨`j, .integer 0, .integer n, .integer 1⟩], body⟩ := rfl
  simp only [execTileLangStmt, hlf, eval_int f n hn31,
    Int.natCast_nonneg, Int.toNat_natCast, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

/-! ## 5. Online Welford (`welford_online`): loop-carried fragment buffer proof -/

private def onlineAllocs (n : Nat) : List Allocation :=
  [ ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`mean_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private def onlineNames (cta : Cta) (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [ (`m2_f, .region { base := fragAddr cta `m2_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`mean_f, .region { base := fragAddr cta `mean_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ] ++
  initWelfordNames m n row

private def onlineFixed : List Name :=
  [`m2_f, `mean_f, `cnt_f, `x_f, `X, `Mean, `M2, `Var, `row]

/-- Prefix execution for all online Welford kernels: allocates `x_f`, `cnt_f`, `mean_f`, `m2_f`,
copies `X[row, 0:N]` into `x_f`, and clears the three loop-carried fragment buffers to `0`. -/
private theorem exec_online_prefix (R : RoundingModel) (m n : Nat) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j))) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame := ⟨s, initWelfordNames m n row, initWelfordFixed, some (.real R)⟩
    ∃ σ', execTileLangStmts R (onlineAllocs n) cta (welfordOnlinePrefix n) f0 =
        .ok ⟨σ', onlineNames cta m n row, onlineFixed, some (.real R)⟩ ∧
      σ'.numRanks = s.numRanks ∧
      (∀ j : Fin n, σ'.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j))) ∧
      σ'.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some 0) ∧
      σ'.cell (fragAddr cta `mean_f 0) = .of .fp32 (some 0) ∧
      σ'.cell (fragAddr cta `m2_f 0) = .of .fp32 (some 0) ∧
      (∀ a : Addr, a.space = .global 0 → σ'.cell a = s.cell a) := by
  intro cta f0
  let f4 : Expr.Frame := ⟨s, onlineNames cta m n row, onlineFixed, some (.real R)⟩
  obtain ⟨σ1, hcopy, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_f n (row.val * n) s
    (fun j => by rw [hx j]; rfl)
  have hxf1_val : ∀ j : Fin n, σ1.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hcl_cnt, hnr2, hcnt2, hfr2⟩ := clear_frag1D cta `cnt_f (onlineNames cta m n row) σ1 rfl
  obtain ⟨σ3, hcl_mean, hnr3, hmean3, hfr3⟩ := clear_frag1D cta `mean_f (onlineNames cta m n row) σ2 rfl
  obtain ⟨σ4, hcl_m2, hnr4, hm2_4, hfr4⟩ := clear_frag1D cta `m2_f (onlineNames cta m n row) σ3 rfl
  have hxf4 : ∀ j : Fin n, σ4.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m2_f).toString))).trans
    ((hfr3 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`mean_f).toString))).trans
    ((hfr2 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`cnt_f).toString))).trans
      (hxf1_val j)))
  have hcnt4 : σ4.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some 0) :=
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`m2_f).toString))).trans
    ((hfr3 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`mean_f).toString))).trans hcnt2)
  have hmean4 : σ4.cell (fragAddr cta `mean_f 0) = .of .fp32 (some 0) :=
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`mean_f).toString ≠ (`m2_f).toString))).trans hmean3
  have hglob4 : ∀ a : Addr, a.space = .global 0 → σ4.cell a = s.cell a := by
    intro a hsp
    have hne : ∀ (nm : Name) (off : Nat), a ≠ fragAddr cta nm off := fun nm off heq => by
      have := congrArg Addr.space heq; rw [hsp] at this; cases this
    exact (hfr4 a (hne `m2_f 0)).trans ((hfr3 a (hne `mean_f 0)).trans
      ((hfr2 a (hne `cnt_f 0)).trans (hfr1 a (fun j => hne `x_f j.val))))
  refine ⟨σ4, ?_, hnr4.trans (hnr3.trans (hnr2.trans hnr1)), hxf4, hcnt4, hmean4, hm2_4, hglob4⟩
  have hcopy_step : execTileLangStmt R (onlineAllocs n) cta f4
      (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
      .ok { f4 with memory := σ1 } := by
    have htop : Statement.tileOp (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
        .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])), (`dst, some (.ident `x_f))]⟩ := rfl
    have hsubX : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))] =
        .ok [.point (row.val : Int), .range (some 0) (some (n : Int))] := by
      simp only [Expr.subscripts, eval_ident f4 `row (.integer row.val) rfl,
        eval_int f4 0 (by decide), eval_int f4 n hn31, bind, pure, Except.bind, Except.pure]; rfl
    have hres_src : resolveBufferOperand f4 (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]) =
        .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlkX : f4.names.lookup `X = some (.region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }) := rfl
      simp only [resolveBufferOperand, hlkX, hsubX, select_2d_row_slice_0n `X m n row, bind, Except.bind]
    have hres_dst : resolveBufferOperand f4 (.ident `x_f) =
        .ok { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 } := rfl
    simp only [execTileLangStmt, htop, TileOpCall.operand?, List.lookup, Option.join, Option.bind_some, id,
      show (`dst == `src) = Bool.false from rfl, beq_self_eq_true, ↓reduceIte,
      hres_src, hres_dst, bind, pure, Except.bind, Except.pure]
    change (match (Ops.copyContract R (.cta cta)
        { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 }
        { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }).run s with
      | some σ' => Except.ok { f4 with memory := σ' }
      | none => Except.error "T.copy contract precondition failed") = _
    rw [hcopy]
  have hcl1_step : execTileLangStmt R (onlineAllocs n) cta { f4 with memory := σ1 }
      (.invoke `T.clear [.pos (.ident `cnt_f)]) = .ok { f4 with memory := σ2 } := by
    have htop : Statement.tileOp (.invoke `T.clear [.pos (.ident `cnt_f)]) =
        .ok ⟨`T.clear, [(`buffer, some (.ident `cnt_f))]⟩ := rfl
    simp only [execTileLangStmt, htop, show (`T.clear == `T.copy) = Bool.false from rfl,
      Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
    change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (onlineNames cta m n row)
        ⟨`T.clear, [(`buffer, some (.ident `cnt_f))]⟩ σ1 with
      | some σ' => Except.ok { f4 with memory := σ' }
      | none => _) = _
    rw [hcl_cnt]
  have hcl2_step : execTileLangStmt R (onlineAllocs n) cta { f4 with memory := σ2 }
      (.invoke `T.clear [.pos (.ident `mean_f)]) = .ok { f4 with memory := σ3 } := by
    have htop : Statement.tileOp (.invoke `T.clear [.pos (.ident `mean_f)]) =
        .ok ⟨`T.clear, [(`buffer, some (.ident `mean_f))]⟩ := rfl
    simp only [execTileLangStmt, htop, show (`T.clear == `T.copy) = Bool.false from rfl,
      Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
    change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (onlineNames cta m n row)
        ⟨`T.clear, [(`buffer, some (.ident `mean_f))]⟩ σ2 with
      | some σ' => Except.ok { f4 with memory := σ' }
      | none => _) = _
    rw [hcl_mean]
  have hcl3_step : execTileLangStmt R (onlineAllocs n) cta { f4 with memory := σ3 }
      (.invoke `T.clear [.pos (.ident `m2_f)]) = .ok { f4 with memory := σ4 } := by
    have htop : Statement.tileOp (.invoke `T.clear [.pos (.ident `m2_f)]) =
        .ok ⟨`T.clear, [(`buffer, some (.ident `m2_f))]⟩ := rfl
    simp only [execTileLangStmt, htop, show (`T.clear == `T.copy) = Bool.false from rfl,
      Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
    change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (onlineNames cta m n row)
        ⟨`T.clear, [(`buffer, some (.ident `m2_f))]⟩ σ3 with
      | some σ' => Except.ok { f4 with memory := σ' }
      | none => _) = _
    rw [hcl_m2]
  have ha1 : execTileLangStmt R (onlineAllocs n) cta f0
      (.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
        `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
  have ha2 : execTileLangStmt R (onlineAllocs n) cta
      ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
        `x_f :: initWelfordFixed, some (.real R)⟩
      (.assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
        `cnt_f :: `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
  have ha3 : execTileLangStmt R (onlineAllocs n) cta
      ⟨s, (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
        `cnt_f :: `x_f :: initWelfordFixed, some (.real R)⟩
      (.assign (.variable `mean_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`mean_f, .region { base := fragAddr cta `mean_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
        `mean_f :: `cnt_f :: `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
  have ha4 : execTileLangStmt R (onlineAllocs n) cta
      ⟨s, (`mean_f, .region { base := fragAddr cta `mean_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
        `mean_f :: `cnt_f :: `x_f :: initWelfordFixed, some (.real R)⟩
      (.assign (.variable `m2_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok f4 := rfl
  simp only [welfordOnlinePrefix, execTileLangStmts, bind, Except.bind,
    ha1, ha2, ha3, ha4, hcopy_step, hcl1_step, hcl2_step, hcl3_step]
  rfl

/-- Single-iteration step for the loop-carried Welford body on `cnt_f`, `mean_f`, `m2_f`. -/
private theorem exec_welfordOnlineLoopBody_step (R : RoundingModel) (m n : Nat) (row : Fin m)
    (xs : Fin n → ℝ) (k : Nat) (hk : k < n) (σ : DistState)
    (cntV meanV m2V : ℝ) (hcnt_ne : cntV + 1 ≠ 0)
    (hx : σ.cell (fragAddr ⟨0, [row.val]⟩ `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)))
    (hcnt : σ.cell (fragAddr ⟨0, [row.val]⟩ `cnt_f 0) = .of .fp32 (some cntV))
    (hmean : σ.cell (fragAddr ⟨0, [row.val]⟩ `mean_f 0) = .of .fp32 (some meanV))
    (hm2 : σ.cell (fragAddr ⟨0, [row.val]⟩ `m2_f 0) = .of .fp32 (some m2V)) :
    let cta : Cta := ⟨0, [row.val]⟩
    let cnt' := cntV + 1
    let delta := xs ⟨k, hk⟩ - meanV
    let mean' := meanV + delta / cnt'
    let delta2 := xs ⟨k, hk⟩ - mean'
    let m2' := m2V + delta * delta2
    let fIter : Expr.Frame :=
      ⟨σ, (`i, .integer k) :: onlineNames cta m n row, onlineFixed, some (.real R)⟩
    ∃ σ', execTileLangStmts R (onlineAllocs n) cta welfordOnlineLoopBody fIter =
        .ok { fIter with
          memory := σ',
          names := (`delta2, .float .fp32 (some delta2)) :: (`delta, .float .fp32 (some delta)) :: fIter.names } ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some cnt') ∧
      σ'.cell (fragAddr cta `mean_f 0) = .of .fp32 (some mean') ∧
      σ'.cell (fragAddr cta `m2_f 0) = .of .fp32 (some m2') ∧
      (∀ a : Addr, a ≠ fragAddr cta `cnt_f 0 → a ≠ fragAddr cta `mean_f 0 → a ≠ fragAddr cta `m2_f 0 →
        σ'.cell a = σ.cell a) := by
  intro cta cnt' delta mean' delta2 m2' fIter
  let σ1 := σ.putCell (fragAddr cta `cnt_f 0) (.of .fp32 (some cnt'))
  let f1 : Expr.Frame := { fIter with memory := σ1 }
  let f2 : Expr.Frame := { f1 with names := (`delta, .float .fp32 (some delta)) :: f1.names }
  let σ3 := σ1.putCell (fragAddr cta `mean_f 0) (.of .fp32 (some mean'))
  let f3 : Expr.Frame := { f2 with memory := σ3 }
  let f4 : Expr.Frame := { f3 with names := (`delta2, .float .fp32 (some delta2)) :: f3.names }
  let σ5 := σ3.putCell (fragAddr cta `m2_f 0) (.of .fp32 (some m2'))
  have hne_cm : fragAddr cta `cnt_f 0 ≠ fragAddr cta `mean_f 0 :=
    fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`mean_f).toString)
  have hne_c2 : fragAddr cta `cnt_f 0 ≠ fragAddr cta `m2_f 0 :=
    fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`m2_f).toString)
  have hne_m2 : fragAddr cta `mean_f 0 ≠ fragAddr cta `m2_f 0 :=
    fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`mean_f).toString ≠ (`m2_f).toString)
  have hne_xc : fragAddr cta `x_f k ≠ fragAddr cta `cnt_f 0 :=
    fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`cnt_f).toString)
  have hne_xm : fragAddr cta `x_f k ≠ fragAddr cta `mean_f 0 :=
    fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`mean_f).toString)
  have hs1 : execTileLangStmt R (onlineAllocs n) cta fIter
      (.assign (.index `cnt_f [.atIndex (.integer 0)])
        (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0"))) = .ok f1 := by
    have hc_ev := eval_index1_fp32 fIter R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ cntV
      rfl (eval_int fIter 0 (by decide)) (by simpa [fIter, fragAddr] using hcnt)
    have hadd := eval_fp32_add_real fIter R rfl _ _ cntV 1 hc_ev (eval_dec_1_0 fIter R rfl)
    exact step_store_frag1_fp32 fIter R rfl cta `cnt_f 1 (.integer 0) _ ⟨0, by decide⟩ cnt'
      rfl (eval_int fIter 0 (by decide)) hadd
  have hxf1 : σ1.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)) := by
    simpa [σ1, putCell_cell_ne _ _ _ _ hne_xc] using hx
  have hmean1 : σ1.cell (fragAddr cta `mean_f 0) = .of .fp32 (some meanV) := by
    simpa [σ1, putCell_cell_ne _ _ _ _ hne_cm.symm] using hmean
  have hcnt1 : σ1.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some cnt') := by
    simp [σ1]
  have hm2_1 : σ1.cell (fragAddr cta `m2_f 0) = .of .fp32 (some m2V) := by
    simpa [σ1, putCell_cell_ne _ _ _ _ hne_c2.symm] using hm2
  have hs2 : execTileLangStmt R (onlineAllocs n) cta f1
      (.assign (.variable `delta)
        (.binary .sub (.index `x_f [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)]))) = .ok f2 := by
    refine step_assign_var_fresh f1 `delta _ delta (show `delta ∉ onlineFixed by decide) rfl ?_
    have hx_ev := eval_index1_fp32 f1 R rfl `x_f (fragAddr cta `x_f 0) n (.ident `i) ⟨k, hk⟩ (xs ⟨k, hk⟩)
      rfl (eval_ident f1 `i (.integer k) rfl) (by simpa [f1, fragAddr] using hxf1)
    have hm_ev := eval_index1_fp32 f1 R rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ meanV
      rfl (eval_int f1 0 (by decide)) (by simpa [f1, fragAddr] using hmean1)
    exact eval_fp32_sub f1 R rfl _ _ _ _ hx_ev hm_ev
  have hs3 : execTileLangStmt R (onlineAllocs n) cta f2
      (.assign (.index `mean_f [.atIndex (.integer 0)])
        (.binary .add (.index `mean_f [.atIndex (.integer 0)])
          (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)])))) = .ok f3 := by
    have hm_ev := eval_index1_fp32 f2 R rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ meanV
      rfl (eval_int f2 0 (by decide)) (by simpa [f2, f1, fragAddr] using hmean1)
    have hd_ev := eval_ident f2 `delta (.float .fp32 (some delta)) rfl
    have hc_ev := eval_index1_fp32 f2 R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ cnt'
      rfl (eval_int f2 0 (by decide)) (by simpa [f2, f1, fragAddr] using hcnt1)
    have hdiv := eval_fp32_div f2 R rfl _ _ delta cnt' hcnt_ne hd_ev hc_ev
    have hadd := eval_fp32_add f2 R rfl _ _ _ _ hm_ev hdiv
    exact step_store_frag1_fp32 f2 R rfl cta `mean_f 1 (.integer 0) _ ⟨0, by decide⟩ mean'
      rfl (eval_int f2 0 (by decide)) hadd
  have hxf3 : σ3.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)) := by
    simpa [σ3, putCell_cell_ne _ _ _ _ hne_xm] using hxf1
  have hmean3 : σ3.cell (fragAddr cta `mean_f 0) = .of .fp32 (some mean') := by
    simp [σ3]
  have hm2_3 : σ3.cell (fragAddr cta `m2_f 0) = .of .fp32 (some m2V) := by
    simpa [σ3, putCell_cell_ne _ _ _ _ hne_m2.symm] using hm2_1
  have hs4 : execTileLangStmt R (onlineAllocs n) cta f3
      (.assign (.variable `delta2)
        (.binary .sub (.index `x_f [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)]))) = .ok f4 := by
    refine step_assign_var_fresh f3 `delta2 _ delta2 (show `delta2 ∉ onlineFixed by decide) rfl ?_
    have hx_ev := eval_index1_fp32 f3 R rfl `x_f (fragAddr cta `x_f 0) n (.ident `i) ⟨k, hk⟩ (xs ⟨k, hk⟩)
      rfl (eval_ident f3 `i (.integer k) rfl) (by simpa [f3, f2, f1, fragAddr] using hxf3)
    have hm_ev := eval_index1_fp32 f3 R rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ mean'
      rfl (eval_int f3 0 (by decide)) (by simpa [f3, f2, f1, fragAddr] using hmean3)
    exact eval_fp32_sub f3 R rfl _ _ _ _ hx_ev hm_ev
  have hs5 : execTileLangStmt R (onlineAllocs n) cta f4
      (.assign (.index `m2_f [.atIndex (.integer 0)])
        (.binary .add (.index `m2_f [.atIndex (.integer 0)])
          (.binary .mul (.ident `delta) (.ident `delta2)))) = .ok { f4 with memory := σ5 } := by
    have hm2_ev := eval_index1_fp32 f4 R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ m2V
      rfl (eval_int f4 0 (by decide)) (by simpa [f4, f3, f2, f1, fragAddr] using hm2_3)
    have hd_ev := eval_ident f4 `delta (.float .fp32 (some delta)) rfl
    have hd2_ev := eval_ident f4 `delta2 (.float .fp32 (some delta2)) rfl
    have hmul := eval_fp32_mul f4 R rfl _ _ _ _ hd_ev hd2_ev
    have hadd := eval_fp32_add f4 R rfl _ _ _ _ hm2_ev hmul
    exact step_store_frag1_fp32 f4 R rfl cta `m2_f 1 (.integer 0) _ ⟨0, by decide⟩ m2'
      rfl (eval_int f4 0 (by decide)) hadd
  refine ⟨σ5, ?_, rfl, ?_, ?_, ?_, ?_⟩
  · simp only [welfordOnlineLoopBody, execTileLangStmts, bind, Except.bind,
      hs1, hs2, hs3, hs4, hs5]
    rfl
  · rw [show σ5.cell (fragAddr cta `cnt_f 0) = σ3.cell (fragAddr cta `cnt_f 0) from
      putCell_cell_ne _ _ _ _ hne_c2]
    rw [show σ3.cell (fragAddr cta `cnt_f 0) = σ1.cell (fragAddr cta `cnt_f 0) from
      putCell_cell_ne _ _ _ _ hne_cm]
    exact hcnt1
  · rw [show σ5.cell (fragAddr cta `mean_f 0) = σ3.cell (fragAddr cta `mean_f 0) from
      putCell_cell_ne _ _ _ _ hne_m2]
    exact hmean3
  · simp [σ5]
  · intro a hac ham ha2
    simp only [σ5, σ3, σ1, putCell_cell_ne _ _ _ _ ha2, putCell_cell_ne _ _ _ _ ham,
      putCell_cell_ne _ _ _ _ hac]

/-- Inductive loop-carried fragment invariant across `k` iterations of `T.Serial(N)`
for `welford_online`: `cnt_f[0] = k`, `mean_f[0] = prefixMean xs k`, `m2_f[0] = prefixM2 xs k`. -/
private theorem exec_welfordOnline_serial_loop (R : RoundingModel) (m n : Nat) (row : Fin m)
    (xs : Fin n → ℝ) (σ0 : DistState)
    (hxf : ∀ j : Fin n, σ0.cell (fragAddr ⟨0, [row.val]⟩ `x_f j.val) = .of .fp32 (some (xs j)))
    (hcnt0 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `cnt_f 0) = .of .fp32 (some 0))
    (hmean0 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `mean_f 0) = .of .fp32 (some 0))
    (hm20 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `m2_f 0) = .of .fp32 (some 0)) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame := ⟨σ0, onlineNames cta m n row, onlineFixed, some (.real R)⟩
    ∀ k, k ≤ n →
      ∃ σk, runLoopIters `i (execTileLangStmts R (onlineAllocs n) cta welfordOnlineLoopBody) k f0 =
          .ok { f0 with memory := σk } ∧
        σk.numRanks = σ0.numRanks ∧
        σk.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (k : ℝ)) ∧
        σk.cell (fragAddr cta `mean_f 0) = .of .fp32 (some (prefixMean xs k)) ∧
        σk.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (prefixM2 xs k)) ∧
        (∀ a : Addr, a ≠ fragAddr cta `cnt_f 0 → a ≠ fragAddr cta `mean_f 0 → a ≠ fragAddr cta `m2_f 0 →
          σk.cell a = σ0.cell a) := by
  intro cta f0 k
  induction k with
  | zero =>
    intro _
    refine ⟨σ0, rfl, rfl, by simpa using hcnt0, by simpa [prefixMean_zero] using hmean0,
      by simpa [prefixM2_zero] using hm20, fun _ _ _ _ => rfl⟩
  | succ k ih =>
    intro hkn
    have hk : k < n := Nat.lt_of_succ_le hkn
    obtain ⟨σk, hprev, hnrk, hcntk, hmeank, hm2k, hfrk⟩ := ih (Nat.le_of_lt hk)
    have hxfk : σk.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)) := by
      rw [hfrk _
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`cnt_f).toString))
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`mean_f).toString))
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m2_f).toString))]
      exact hxf ⟨k, hk⟩
    have hne_cnt : (k : ℝ) + 1 ≠ 0 := by positivity
    obtain ⟨σk1, hstep, hnr1, hcnt1, hmean1, hm21, hfr1⟩ :=
      exec_welfordOnlineLoopBody_step R m n row xs k hk σk (k : ℝ) (prefixMean xs k) (prefixM2 xs k)
        hne_cnt hxfk hcntk hmeank hm2k
    refine ⟨σk1, ?_, hnr1.trans hnrk, ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hprev, bind, pure, Except.bind, Except.pure, f0]
      rw [hstep]
    · simpa [Nat.cast_succ] using hcnt1
    · simpa [welford_step_mean xs hk] using hmean1
    · rw [welford_step_m2 xs hk, welford_step_mean xs hk]; exact hm21
    · intro a hac ham ha2
      exact (hfr1 a hac ham ha2).trans (hfrk a hac ham ha2)

/-- Tail execution storing `Mean[row]`, `M2[row]`, and `Var[row] = m2_f[0] / cnt_f[0]`. -/
private theorem exec_online_store_tail (R : RoundingModel) (m n : Nat) (row : Fin m)
    (σ : DistState) (cntV meanV m2V : ℝ) (hcnt_ne : cntV ≠ 0)
    (hcnt : σ.cell (fragAddr ⟨0, [row.val]⟩ `cnt_f 0) = .of .fp32 (some cntV))
    (hmean : σ.cell (fragAddr ⟨0, [row.val]⟩ `mean_f 0) = .of .fp32 (some meanV))
    (hm2 : σ.cell (fragAddr ⟨0, [row.val]⟩ `m2_f 0) = .of .fp32 (some m2V)) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame := ⟨σ, onlineNames cta m n row, onlineFixed, some (.real R)⟩
    let s1 := σ.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some meanV))
    let s2 := s1.putCell (addr `M2 row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some m2V))
    let s3 := s2.putCell (addr `Var row.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some (m2V / cntV)))
    execTileLangStmts R (onlineAllocs n) cta welfordOnlineStoreTail f0 = .ok { f0 with memory := s3 } := by
  intro cta f0 s1 s2 s3
  have hs1 : execTileLangStmt R (onlineAllocs n) cta f0
      (.assign (.index `Mean [.atIndex (.ident `row)]) (.index `mean_f [.atIndex (.integer 0)])) =
      .ok { f0 with memory := s1 } := by
    have hm_ev := eval_index1_fp32 f0 R rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ meanV
      rfl (eval_int f0 0 (by decide)) (by simpa [f0, fragAddr] using hmean)
    exact step_store_global1_bf16 f0 R rfl `Mean m (.ident `row) _ row meanV rfl
      (eval_ident f0 `row (.integer row.val) rfl) hm_ev
  have hm2_1 : s1.cell (fragAddr cta `m2_f 0) = .of .fp32 (some m2V) := by
    simpa [s1, putCell_cell_ne _ _ _ _ global_ne_frag.symm] using hm2
  have hs2 : execTileLangStmt R (onlineAllocs n) cta { f0 with memory := s1 }
      (.assign (.index `M2 [.atIndex (.ident `row)]) (.index `m2_f [.atIndex (.integer 0)])) =
      .ok { f0 with memory := s2 } := by
    have hm2_ev := eval_index1_fp32 { f0 with memory := s1 } R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ m2V
      rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hm2_1)
    exact step_store_global1_fp32 { f0 with memory := s1 } R rfl `M2 m (.ident `row) _ row m2V rfl
      (eval_ident _ `row (.integer row.val) rfl) hm2_ev
  have hm2_2 : s2.cell (fragAddr cta `m2_f 0) = .of .fp32 (some m2V) := by
    simpa [s2, putCell_cell_ne _ _ _ _ global_ne_frag.symm] using hm2_1
  have hcnt_2 : s2.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some cntV) := by
    simpa [s2, s1, putCell_cell_ne _ _ _ _ global_ne_frag.symm] using hcnt
  have hs3 : execTileLangStmt R (onlineAllocs n) cta { f0 with memory := s2 }
      (.assign (.index `Var [.atIndex (.ident `row)])
        (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)]))) =
      .ok { f0 with memory := s3 } := by
    have hm2_ev := eval_index1_fp32 { f0 with memory := s2 } R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ m2V
      rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hm2_2)
    have hcnt_ev := eval_index1_fp32 { f0 with memory := s2 } R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ cntV
      rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hcnt_2)
    have hdiv := eval_fp32_div { f0 with memory := s2 } R rfl _ _ m2V cntV hcnt_ne hm2_ev hcnt_ev
    exact step_store_global1_bf16 { f0 with memory := s2 } R rfl `Var m (.ident `row) _ row (m2V / cntV) rfl
      (eval_ident _ `row (.integer row.val) rfl) hdiv
  simp only [welfordOnlineStoreTail, execTileLangStmts, bind, Except.bind, hs1, hs2, hs3]

/-- Per-CTA correctness of `welford_online`: executes the quoted AST directly with
loop-carried fragment buffers `cnt_f`, `mean_f`, `m2_f` across `T.Serial(N)`, proving
exact `(welfordMean xs, welfordM2 xs, welfordVar xs)` outputs and full global exterior
frame preservation for every `RoundingModel R`. -/
theorem welford_online_cta (R : RoundingModel) (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j))) :
    ∃ s', execTileLangCta R (welfordOnlineBound m n) ⟨0, [row.val]⟩ s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (addr `Mean row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean xs)) ∧
      s'.cell (addr `M2 row.val) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 xs)) ∧
      s'.cell (addr `Var row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar xs)) ∧
      (∀ a : Addr, a.space = .global 0 →
        a ≠ addr `Mean row.val → a ≠ addr `M2 row.val → a ≠ addr `Var row.val →
        s'.cell a = s.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  obtain ⟨σ1, hpre, hnr1, hxf1, hcnt1, hmean1, hm2_1, hglob1⟩ :=
    exec_online_prefix R m n hn31 row xs s hx
  obtain ⟨σ2, hloop, hnr2, hcnt2, hmean2, hm2_2, hfr2⟩ :=
    exec_welfordOnline_serial_loop R m n row xs σ1 hxf1 hcnt1 hmean1 hm2_1 n (le_refl n)
  rw [prefixMean_full hn] at hmean2
  rw [prefixM2_full hn] at hm2_2
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
  have htail := exec_online_store_tail R m n row σ2 (n : ℝ) (welfordMean xs) (welfordM2 xs)
    hn_ne hcnt2 hmean2 hm2_2
  let s1 := σ2.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean xs)))
  let s2 := s1.putCell (addr `M2 row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 xs)))
  let s3 := s2.putCell (addr `Var row.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar xs)))
  have hne_MV : addr `Mean row.val ≠ addr `Var row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`Var).toString)
  have hne_MM2 : addr `Mean row.val ≠ addr `M2 row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`M2).toString)
  have hne_M2V : addr `M2 row.val ≠ addr `Var row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Var).toString)
  refine ⟨s3, ?_, hnr2.trans hnr1, ?_, ?_, ?_, ?_⟩
  · rw [welfordOnlineBound, exec_mkWelfordProgram R `welford_online m n row _ (onlineAllocs n) s hrank
      (welfordOnlineBound_accepted m n) (welfordOnlineBound_allocations m n)]
    rw [welfordOnlineBody, execStmts_append, execStmts_append]
    dsimp only [cta] at hpre hloop htail
    rw [hpre]
    simp only [Except.bind, execTileLangStmts, bind,
      exec_loop_serial_stmt R (onlineAllocs n) ⟨0, [row.val]⟩ n hn31, hloop]
    simpa [s3, s2, s1, welfordVar] using congrArg (Except.map (·.memory)) htail
  · simp [s3, s2, s1, putCell_cell_ne _ _ _ _ hne_MV, putCell_cell_ne _ _ _ _ hne_MM2]
  · simp [s3, s2, putCell_cell_ne _ _ _ _ hne_M2V]
  · simp [s3]
  · intro a hsp haM haM2 haV
    have hne_frag : ∀ (nm : Name) (off : Nat), a ≠ fragAddr cta nm off := fun nm off heq => by
      have := congrArg Addr.space heq; rw [hsp] at this; cases this
    simp only [s3, s2, s1, putCell_cell_ne _ _ _ _ haV, putCell_cell_ne _ _ _ _ haM2,
      putCell_cell_ne _ _ _ _ haM]
    exact (hfr2 a (hne_frag `cnt_f 0) (hne_frag `mean_f 0) (hne_frag `m2_f 0)).trans (hglob1 a hsp)

/-! ## 6. Two-pass Welford (`welford_twopass`) & signed A5.7 `Parallel.runAll_perm` -/

private def twoPassAllocs (n : Nat) : List Allocation :=
  [ ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`ones_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`sum_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`sq_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private def twoPassNames (cta : Cta) (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [ (`m2_f, .region { base := fragAddr cta `m2_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`sq_f, .region { base := fragAddr cta `sq_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }),
    (`sum_f, .region { base := fragAddr cta `sum_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }),
    (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ] ++
  initWelfordNames m n row

private def twoPassFixed : List Name :=
  [`m2_f, `sq_f, `sum_f, `cnt_f, `ones_f, `x_f, `X, `Mean, `M2, `Var, `row]

private def twoPassSqBody : List Statement :=
  [ .assign (.variable `d) (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.ident `mu)),
    .assign (.index `sq_f [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d)) ]

private theorem exec_twoPass_parallel_sq (R : RoundingModel) (m n : Nat) (row : Fin m)
    (xs : Fin n → ℝ) (muVal : ℝ) (σ0 : DistState)
    (hxf : ∀ j : Fin n, σ0.cell (fragAddr ⟨0, [row.val]⟩ `x_f j.val) = .of .fp32 (some (xs j))) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame :=
      ⟨σ0, (`mu, .float .fp32 (some muVal)) :: twoPassNames cta m n row, twoPassFixed, some (.real R)⟩
    ∀ k, k ≤ n →
      ∃ σk, runLoopIters `j (execTileLangStmts R (twoPassAllocs n) cta twoPassSqBody) k f0 =
          .ok { f0 with memory := σk } ∧
        σk.numRanks = σ0.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (fragAddr cta `sq_f j.val) = .of .fp32 (some ((xs j - muVal) ^ 2))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ fragAddr cta `sq_f j.val) →
          σk.cell a = σ0.cell a) := by
  intro cta f0 k
  induction k with
  | zero =>
    intro _
    refine ⟨σ0, rfl, rfl, fun j hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hkn
    have hk : k < n := Nat.lt_of_succ_le hkn
    let jk : Fin n := ⟨k, hk⟩
    obtain ⟨σk, hprev, hnrk, hdone, hfrk⟩ := ih (Nat.le_of_lt hk)
    let fIter : Expr.Frame := { f0 with memory := σk, names := (`j, .integer k) :: f0.names }
    let dVal := xs jk - muVal
    let f1 : Expr.Frame := { fIter with names := (`d, .float .fp32 (some dVal)) :: fIter.names }
    have hxfk : σk.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs jk)) := by
      rw [hfrk _ (fun _ _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`sq_f).toString))]
      exact hxf jk
    have hs1 : execTileLangStmt R (twoPassAllocs n) cta fIter
        (.assign (.variable `d) (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.ident `mu))) = .ok f1 := by
      refine step_assign_var_fresh fIter `d _ dVal (show `d ∉ twoPassFixed by decide) rfl ?_
      have hx_ev := eval_index1_fp32 fIter R rfl `x_f (fragAddr cta `x_f 0) n (.ident `j) jk (xs jk)
        rfl (eval_ident fIter `j (.integer k) rfl) (by simpa [fIter, fragAddr] using hxfk)
      have hmu_ev := eval_ident fIter `mu (.float .fp32 (some muVal)) rfl
      exact eval_fp32_sub fIter R rfl _ _ _ _ hx_ev hmu_ev
    have hs2 : execTileLangStmt R (twoPassAllocs n) cta f1
        (.assign (.index `sq_f [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d))) =
        .ok { f1 with memory := σk.putCell (fragAddr cta `sq_f k) (.of .fp32 (some (dVal * dVal))) } := by
      have hd_ev := eval_ident f1 `d (.float .fp32 (some dVal)) rfl
      have hmul := eval_fp32_mul f1 R rfl _ _ _ _ hd_ev hd_ev
      exact step_store_frag1_fp32 f1 R rfl cta `sq_f n (.ident `j) _ jk (dVal * dVal)
        rfl (eval_ident f1 `j (.integer k) rfl) hmul
    let σk1 := σk.putCell (fragAddr cta `sq_f k) (.of .fp32 (some ((xs jk - muVal) ^ 2)))
    have hsq_eq : dVal * dVal = (xs jk - muVal) ^ 2 := by simp only [dVal]; ring
    refine ⟨σk1, ?_, hnrk, ?_, ?_⟩
    · simp only [runLoopIters, hprev, bind, pure, Except.bind, Except.pure, f0]
      dsimp only [fIter, f0] at hs1 hs2
      simp only [twoPassSqBody, execTileLangStmts, bind, Except.bind, hs1, hs2, hsq_eq]
      rfl
    · intro j hj
      by_cases hjk : j.val = k
      · have hjeq : j = jk := Fin.ext hjk
        subst hjeq; simp [σk1, jk]
      · have hjlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) hjk
        rw [show σk1.cell (fragAddr cta `sq_f j.val) = σk.cell (fragAddr cta `sq_f j.val) from
          putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset hjk)]
        exact hdone j hjlt
    · intro a ha
      rw [show σk1.cell a = σk.cell a from putCell_cell_ne _ _ _ _ (ha jk (Nat.lt_succ_self k))]
      exact hfrk a (fun j hj => ha j (Nat.lt_succ_of_lt hj))

/-- Per-CTA correctness of `welford_twopass`: executes the quoted AST directly
(`T.copy`, `T.fill(ones_f, 1)`, `T.reduce_sum`, `T.Parallel(N)`, `T.reduce_sum`)
and matches exact `(welfordMean xs, welfordM2 xs, welfordVar xs)` for every
`RoundingModel R`, with full global exterior frame preservation. -/
theorem welford_twopass_cta (R : RoundingModel) (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j))) :
    ∃ s', execTileLangCta R (welfordTwoPassBound m n) ⟨0, [row.val]⟩ s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (addr `Mean row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean xs)) ∧
      s'.cell (addr `M2 row.val) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 xs)) ∧
      s'.cell (addr `Var row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar xs)) ∧
      (∀ a : Addr, a.space = .global 0 →
        a ≠ addr `Mean row.val → a ≠ addr `M2 row.val → a ≠ addr `Var row.val →
        s'.cell a = s.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let f6 : Expr.Frame := ⟨s, twoPassNames cta m n row, twoPassFixed, some (.real R)⟩
  obtain ⟨σ1, hcopy, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_f n (row.val * n) s
    (fun j => by rw [hx j]; rfl)
  have hxf1_val : ∀ j : Fin n, σ1.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hfill, hnr2, hones2, hfr2⟩ := fill_frag1D_one cta `ones_f n (twoPassNames cta m n row) σ1 rfl
  have hxf2 : ∀ j : Fin n, σ2.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fun _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`ones_f).toString))).trans (hxf1_val j)
  obtain ⟨σ3, hrcnt, hnr3, hcnt3, hfr3⟩ := reduceSum_frag1D_neg1 cta `ones_f `cnt_f n hn
    (twoPassNames cta m n row) σ2 (fun _ => (1 : ℝ)) rfl rfl hones2
  have hcnt3_val : σ3.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (n : ℝ)) := by
    simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin] using hcnt3
  have hxf3 : ∀ j : Fin n, σ3.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr3 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`cnt_f).toString))).trans (hxf2 j)
  obtain ⟨σ4, hrsum, hnr4, hsum4, hfr4⟩ := reduceSum_frag1D_neg1 cta `x_f `sum_f n hn
    (twoPassNames cta m n row) σ3 xs rfl rfl hxf3
  have hcnt4 : σ4.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (n : ℝ)) :=
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`sum_f).toString))).trans hcnt3_val
  have hxf4 : ∀ j : Fin n, σ4.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`sum_f).toString))).trans (hxf3 j)
  let muVal := welfordMean xs
  let fMu : Expr.Frame := ⟨σ4, (`mu, .float .fp32 (some muVal)) :: twoPassNames cta m n row, twoPassFixed, some (.real R)⟩
  obtain ⟨σ5, hpar, hnr5, hsq5, hfr5⟩ :=
    exec_twoPass_parallel_sq R m n row xs muVal σ4 hxf4 n (le_refl n)
  have hcnt5 : σ5.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (n : ℝ)) :=
    (hfr5 _ (fun _ _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`sq_f).toString))).trans hcnt4
  obtain ⟨σ6, hrm2, hnr6, hm2_6, hfr6⟩ := reduceSum_frag1D_neg1 cta `sq_f `m2_f n hn
    ((`mu, .float .fp32 (some muVal)) :: twoPassNames cta m n row) σ5 (fun j => (xs j - muVal) ^ 2)
    rfl rfl (fun j => hsq5 j j.isLt)
  have hcnt6 : σ6.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (n : ℝ)) :=
    (hfr6 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`m2_f).toString))).trans hcnt5
  have hglob6 : ∀ a : Addr, a.space = .global 0 → σ6.cell a = s.cell a := by
    intro a hsp
    have hne : ∀ (nm : Name) (off : Nat), a ≠ fragAddr cta nm off := fun nm off heq => by
      have := congrArg Addr.space heq; rw [hsp] at this; cases this
    exact (hfr6 a (hne `m2_f 0)).trans ((hfr5 a (fun j _ => hne `sq_f j.val)).trans
      ((hfr4 a (hne `sum_f 0)).trans ((hfr3 a (hne `cnt_f 0)).trans
        ((hfr2 a (fun j => hne `ones_f j.val)).trans (hfr1 a (fun j => hne `x_f j.val))))))
  let s1 := σ6.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some muVal))
  let s2 := s1.putCell (addr `M2 row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 xs)))
  let s3 := s2.putCell (addr `Var row.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar xs)))
  have hne_MV : addr `Mean row.val ≠ addr `Var row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`Var).toString)
  have hne_MM2 : addr `Mean row.val ≠ addr `M2 row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`M2).toString)
  have hne_M2V : addr `M2 row.val ≠ addr `Var row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Var).toString)
  refine ⟨s3, ?_, hnr6.trans (hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))), ?_, ?_, ?_, ?_⟩
  · rw [welfordTwoPassBound, exec_mkWelfordProgram R `welford_twopass m n row _ (twoPassAllocs n) s hrank
      (welfordTwoPassBound_accepted m n) (welfordTwoPassBound_allocations m n)]
    have hcopy_step : execTileLangStmt R (twoPassAllocs n) cta f6
        (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
        .ok { f6 with memory := σ1 } := by
      have htop : Statement.tileOp (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
          .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])), (`dst, some (.ident `x_f))]⟩ := rfl
      have hsubX : Expr.subscripts f6 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))] =
          .ok [.point (row.val : Int), .range (some 0) (some (n : Int))] := by
        simp only [Expr.subscripts, eval_ident f6 `row (.integer row.val) rfl,
          eval_int f6 0 (by decide), eval_int f6 n hn31, bind, pure, Except.bind, Except.pure]; rfl
      have hres_src : resolveBufferOperand f6 (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]) =
          .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
        have hlkX : f6.names.lookup `X = some (.region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }) := rfl
        simp only [resolveBufferOperand, hlkX, hsubX, select_2d_row_slice_0n `X m n row, bind, Except.bind]
      have hres_dst : resolveBufferOperand f6 (.ident `x_f) =
          .ok { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 } := rfl
      simp only [execTileLangStmt, htop, TileOpCall.operand?, List.lookup, Option.join, Option.bind_some, id,
        show (`dst == `src) = Bool.false from rfl, beq_self_eq_true, ↓reduceIte,
        hres_src, hres_dst, bind, pure, Except.bind, Except.pure]
      change (match (Ops.copyContract R (.cta cta)
          { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 }
          { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }).run s with
        | some σ' => Except.ok { f6 with memory := σ' }
        | none => Except.error "T.copy contract precondition failed") = _
      rw [hcopy]
    have hfill_step : execTileLangStmt R (twoPassAllocs n) cta { f6 with memory := σ1 }
        (.invoke `T.fill [.pos (.ident `ones_f), .pos (.integer 1)]) = .ok { f6 with memory := σ2 } := by
      have htop : Statement.tileOp (.invoke `T.fill [.pos (.ident `ones_f), .pos (.integer 1)]) =
          .ok ⟨`T.fill, [(`buffer, some (.ident `ones_f)), (`value, some (.integer 1))]⟩ := rfl
      simp only [execTileLangStmt, htop, show (`T.fill == `T.copy) = Bool.false from rfl,
        Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (twoPassNames cta m n row)
          ⟨`T.fill, [(`buffer, some (.ident `ones_f)), (`value, some (.integer 1))]⟩ σ1 with
        | some σ' => Except.ok { f6 with memory := σ' }
        | none => _) = _
      rw [hfill]
    have hrcnt_step : execTileLangStmt R (twoPassAllocs n) cta { f6 with memory := σ2 }
        (.invoke `T.reduce_sum [.pos (.ident `ones_f), .pos (.ident `cnt_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok { f6 with memory := σ3 } := by
      have htop : Statement.tileOp (.invoke `T.reduce_sum [.pos (.ident `ones_f), .pos (.ident `cnt_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
          .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `ones_f)), (`out, some (.ident `cnt_f)),
            (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
      simp only [execTileLangStmt, htop, show (`T.reduce_sum == `T.copy) = Bool.false from rfl,
        Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (twoPassNames cta m n row) _ σ2 with
        | some σ' => Except.ok { f6 with memory := σ' }
        | none => _) = _
      rw [hrcnt]
    have hrsum_step : execTileLangStmt R (twoPassAllocs n) cta { f6 with memory := σ3 }
        (.invoke `T.reduce_sum [.pos (.ident `x_f), .pos (.ident `sum_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok { f6 with memory := σ4 } := by
      have htop : Statement.tileOp (.invoke `T.reduce_sum [.pos (.ident `x_f), .pos (.ident `sum_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
          .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `x_f)), (`out, some (.ident `sum_f)),
            (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
      simp only [execTileLangStmt, htop, show (`T.reduce_sum == `T.copy) = Bool.false from rfl,
        Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (twoPassNames cta m n row) _ σ3 with
        | some σ' => Except.ok { f6 with memory := σ' }
        | none => _) = _
      rw [hrsum]
    have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn)
    have hmu_step : execTileLangStmt R (twoPassAllocs n) cta { f6 with memory := σ4 }
        (.assign (.variable `mu) (.binary .div (.index `sum_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)]))) =
        .ok fMu := by
      refine step_assign_var_fresh { f6 with memory := σ4 } `mu _ muVal
        (show `mu ∉ twoPassFixed by decide) rfl ?_
      have hs_ev := eval_index1_fp32 { f6 with memory := σ4 } R rfl `sum_f (fragAddr cta `sum_f 0) 1 (.integer 0) ⟨0, by decide⟩
        (∑ j : Fin n, xs j) rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hsum4)
      have hc_ev := eval_index1_fp32 { f6 with memory := σ4 } R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩
        (n : ℝ) rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hcnt4)
      exact eval_fp32_div { f6 with memory := σ4 } R rfl _ _ _ _ hn_ne hs_ev hc_ev
    have hpar_step : execTileLangStmt R (twoPassAllocs n) cta fMu
        (.loop [`j] `T.Parallel [.pos (.integer n)] twoPassSqBody) = .ok { fMu with memory := σ5 } := by
      rw [exec_loop_parallel_stmt R (twoPassAllocs n) cta n hn31]; exact hpar
    have hrm2_step : execTileLangStmt R (twoPassAllocs n) cta { fMu with memory := σ5 }
        (.invoke `T.reduce_sum [.pos (.ident `sq_f), .pos (.ident `m2_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok { fMu with memory := σ6 } := by
      have htop : Statement.tileOp (.invoke `T.reduce_sum [.pos (.ident `sq_f), .pos (.ident `m2_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
          .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `sq_f)), (`out, some (.ident `m2_f)),
            (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
      simp only [execTileLangStmt, htop, show (`T.reduce_sum == `T.copy) = Bool.false from rfl,
        Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta)
          ((`mu, .float .fp32 (some muVal)) :: twoPassNames cta m n row) _ σ5 with
        | some σ' => Except.ok { fMu with memory := σ' }
        | none => _) = _
      rw [hrm2]
    have hst1 : execTileLangStmt R (twoPassAllocs n) cta { fMu with memory := σ6 }
        (.assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu)) = .ok { fMu with memory := s1 } :=
      step_store_global1_bf16 { fMu with memory := σ6 } R rfl `Mean m (.ident `row) _ row muVal rfl
        (eval_ident _ `row (.integer row.val) rfl) (eval_ident _ `mu (.float .fp32 (some muVal)) rfl)
    have hm2_s1 : s1.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (welfordM2 xs)) := by
      simpa [s1, putCell_cell_ne _ _ _ _ global_ne_frag.symm, welfordM2, muVal] using hm2_6
    have hst2 : execTileLangStmt R (twoPassAllocs n) cta { fMu with memory := s1 }
        (.assign (.index `M2 [.atIndex (.ident `row)]) (.index `m2_f [.atIndex (.integer 0)])) =
        .ok { fMu with memory := s2 } := by
      have hm2_ev := eval_index1_fp32 { fMu with memory := s1 } R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩
        (welfordM2 xs) rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hm2_s1)
      exact step_store_global1_fp32 { fMu with memory := s1 } R rfl `M2 m (.ident `row) _ row (welfordM2 xs) rfl
        (eval_ident _ `row (.integer row.val) rfl) hm2_ev
    have hm2_s2 : s2.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (welfordM2 xs)) := by
      simpa [s2, putCell_cell_ne _ _ _ _ global_ne_frag.symm] using hm2_s1
    have hcnt_s2 : s2.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (n : ℝ)) := by
      simpa [s2, s1, putCell_cell_ne _ _ _ _ global_ne_frag.symm] using hcnt6
    have hst3 : execTileLangStmt R (twoPassAllocs n) cta { fMu with memory := s2 }
        (.assign (.index `Var [.atIndex (.ident `row)])
          (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)]))) =
        .ok { fMu with memory := s3 } := by
      have hm2_ev := eval_index1_fp32 { fMu with memory := s2 } R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩
        (welfordM2 xs) rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hm2_s2)
      have hc_ev := eval_index1_fp32 { fMu with memory := s2 } R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩
        (n : ℝ) rfl (eval_int _ 0 (by decide)) (by simpa [fragAddr] using hcnt_s2)
      have hdiv := eval_fp32_div { fMu with memory := s2 } R rfl _ _ _ _ hn_ne hm2_ev hc_ev
      exact step_store_global1_bf16 { fMu with memory := s2 } R rfl `Var m (.ident `row) _ row (welfordVar xs) rfl
        (eval_ident _ `row (.integer row.val) rfl) hdiv
    have ha1 : execTileLangStmt R (twoPassAllocs n) cta
        ⟨s, initWelfordNames m n row, initWelfordFixed, some (.real R)⟩
        (.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
    have ha2 : execTileLangStmt R (twoPassAllocs n) cta
        ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `x_f :: initWelfordFixed, some (.real R)⟩
        (.assign (.variable `ones_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
    have ha3 : execTileLangStmt R (twoPassAllocs n) cta
        ⟨s, (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩
        (.assign (.variable `cnt_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `cnt_f :: `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
    have ha4 : execTileLangStmt R (twoPassAllocs n) cta
        ⟨s, (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `cnt_f :: `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩
        (.assign (.variable `sum_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`sum_f, .region { base := fragAddr cta `sum_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `sum_f :: `cnt_f :: `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
    have ha5 : execTileLangStmt R (twoPassAllocs n) cta
        ⟨s, (`sum_f, .region { base := fragAddr cta `sum_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `sum_f :: `cnt_f :: `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩
        (.assign (.variable `sq_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`sq_f, .region { base := fragAddr cta `sq_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`sum_f, .region { base := fragAddr cta `sum_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `sq_f :: `sum_f :: `cnt_f :: `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩ := rfl
    have ha6 : execTileLangStmt R (twoPassAllocs n) cta
        ⟨s, (`sq_f, .region { base := fragAddr cta `sq_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`sum_f, .region { base := fragAddr cta `sum_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`ones_f, .region { base := fragAddr cta `ones_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initWelfordNames m n row,
          `sq_f :: `sum_f :: `cnt_f :: `ones_f :: `x_f :: initWelfordFixed, some (.real R)⟩
        (.assign (.variable `m2_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
        .ok f6 := rfl
    dsimp only [cta, f6, fMu, twoPassSqBody] at ha1 ha2 ha3 ha4 ha5 ha6 hcopy_step hfill_step hrcnt_step hrsum_step hmu_step hpar_step hrm2_step hst1 hst2 hst3
    simp only [welfordTwoPassBody, execTileLangStmts, bind, Except.bind,
      ha1, ha2, ha3, ha4, ha5, ha6, hcopy_step, hfill_step, hrcnt_step, hrsum_step,
      hmu_step, hpar_step, hrm2_step, hst1, hst2, hst3]
    rfl
  · simp [s3, s2, s1, muVal, putCell_cell_ne _ _ _ _ hne_MV, putCell_cell_ne _ _ _ _ hne_MM2]
  · simp [s3, s2, putCell_cell_ne _ _ _ _ hne_M2V]
  · simp [s3]
  · intro a hsp haM haM2 haV
    simp only [s3, s2, s1, putCell_cell_ne _ _ _ _ haV, putCell_cell_ne _ _ _ _ haM2,
      putCell_cell_ne _ _ _ _ haM]
    exact hglob6 a hsp

/-- Signed A5.7 per-iteration contract for `welford_twopass`'s `T.Parallel(N)` squared-deviation loop. -/
noncomputable def sqDevContract (cta : Cta) (assign : Nat → Agent) (muVal : ℝ) (j : Nat) : Ops.Contract :=
  Ops.writeContract (assign j) (ViewName.Visible (assign j) (fragAddr cta `sq_f j))
    {fragAddr cta `x_f j} {fragAddr cta `sq_f j}
    fun f _ =>
      match Ops.readFloat .fp32 (f (fragAddr cta `x_f j)) with
      | some x => .of .fp32 (some ((x - muVal) ^ 2))
      | ⊥ => .of .fp32 ⊥

/-- Signed A5.7 `Segment` for iteration `j` of `welford_twopass`'s `T.Parallel(N)` loop. -/
noncomputable def sqDevSeg (cta : Cta) (assign : Nat → Agent) (muVal : ℝ) (j : Nat) : Segment :=
  (sqDevContract cta assign muVal j).segment

private theorem sqDevSeg_keepsLocal (cta : Cta) (assign : Nat → Agent) (muVal : ℝ) (j : Nat) :
    Parallel.KeepsLocal (sqDevSeg cta assign muVal j) := by
  intro σ σ' hrun
  obtain ⟨-, rfl⟩ := Ops.writeContract_run hrun
  rfl

private theorem sqDevSeg_footprintSound (cta : Cta) (assign : Nat → Agent) (muVal : ℝ)
    (hcta : ∀ j, (assign j).cta? = some cta) (j : Nat) :
    (sqDevSeg cta assign muVal j).FootprintSound := by
  refine Ops.writeContract_sound (fun hv => ⟨⟨cta, hcta j⟩, fun p hp => ?_⟩) ?_
  · have hp' : p = fragAddr cta `sq_f j := by simpa using hp
    exact hp' ▸ hv
  · intro f₁ f₂ hag _ _
    have hx : f₁ (fragAddr cta `x_f j) = f₂ (fragAddr cta `x_f j) := hag _ (by simp)
    simp [hx]

/-- Signed A5.7 `Parallel.runAll_perm`: `welford_twopass`'s `T.Parallel(N)` loop produces
the exact same state under any iteration-order permutation and any CTA-local thread assignment. -/
theorem welford_twopass_parallel_perm (cta : Cta) (n : Nat) (assign : Nat → Agent) (muVal : ℝ)
    (hcta : ∀ j, (assign j).cta? = some cta)
    (perm : List Nat) (hperm : perm.Perm (List.range n)) (σ : DistState) :
    Parallel.runAll (perm.map (sqDevSeg cta assign muVal)) σ =
      Parallel.runAll ((List.range n).map (sqDevSeg cta assign muVal)) σ := by
  have hob : Parallel.Obligation (sqDevSeg cta assign muVal) (List.range n) σ := by
    refine ⟨List.nodup_range, fun i _ => sqDevSeg_footprintSound cta assign muVal hcta i, ?_, ?_⟩
    · intro i _ j _ hij
      rw [Set.disjoint_left]
      intro a ha hmem
      have ha' : a = fragAddr cta `sq_f i := by
        simpa [sqDevSeg, sqDevContract, Ops.Contract.segment, Ops.writeContract] using ha
      subst ha'
      simp only [sqDevSeg, sqDevContract, Ops.Contract.segment, Ops.writeContract,
        Set.mem_union, Set.mem_singleton_iff] at hmem
      rcases hmem with h | h
      · exact fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`sq_f).toString ≠ (`x_f).toString) h
      · exact hij (congrArg Addr.offset h)
    · intro i _ j _ _
      exact Or.inr ⟨sqDevSeg_keepsLocal cta assign muVal i, sqDevSeg_keepsLocal cta assign muVal j⟩
  exact Parallel.runAll_perm hob hperm

/-! ## 7. Arbitrary `Nodup` covering-schedule whole-grid correctness & cross-frontend agreement -/

private theorem grid_of_cta (R : RoundingModel) (p : Program) (m n : Nat)
    (xs : Fin m → Fin n → ℝ)
    (hcta : ∀ (row : Fin m) (s : DistState),
      0 < s.numRanks →
      (∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs row j))) →
      ∃ s', execTileLangCta R p ⟨0, [row.val]⟩ s = .ok s' ∧
        s'.numRanks = s.numRanks ∧
        s'.cell (addr `Mean row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean (xs row))) ∧
        s'.cell (addr `M2 row.val) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 (xs row))) ∧
        s'.cell (addr `Var row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar (xs row))) ∧
        (∀ a : Addr, a.space = .global 0 →
          a ≠ addr `Mean row.val → a ≠ addr `M2 row.val → a ≠ addr `Var row.val →
          s'.cell a = s.cell a)) :
    ∀ (sched : List (Fin m)), sched.Nodup →
    ∀ (s : DistState), 0 < s.numRanks →
      (∀ r : Fin m, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j))) →
      ∃ s', runSchedule R p sched s = .ok s' ∧
        s'.numRanks = s.numRanks ∧
        (∀ r ∈ sched,
          s'.cell (addr `Mean r.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean (xs r))) ∧
          s'.cell (addr `M2 r.val) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 (xs r))) ∧
          s'.cell (addr `Var r.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar (xs r)))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ r ∈ sched, a ≠ addr `Mean r.val ∧ a ≠ addr `M2 r.val ∧ a ≠ addr `Var r.val) →
          s'.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro _ s _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ _ => rfl⟩
  | cons row rest ih =>
    intro hnd s hrank hx
    rw [List.nodup_cons] at hnd
    obtain ⟨hnotmem, hndRest⟩ := hnd
    obtain ⟨s1, hrun1, hnr1, hm1, hm2_1, hv1, hfr1⟩ := hcta row s hrank (hx row)
    have hx1 : ∀ r : Fin m, ∀ j : Fin n, s1.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j)) := by
      intro r j
      rw [hfr1 _ rfl
        (addr_ne_of_region (DSL.atomicName_toString_ne : (`X).toString ≠ (`Mean).toString))
        (addr_ne_of_region (DSL.atomicName_toString_ne : (`X).toString ≠ (`M2).toString))
        (addr_ne_of_region (DSL.atomicName_toString_ne : (`X).toString ≠ (`Var).toString))]
      exact hx r j
    obtain ⟨s2, hrun2, hnr2, hout2, hfr2⟩ := ih hndRest s1 (hnr1.symm ▸ hrank) hx1
    refine ⟨s2, ?_, hnr2.trans hnr1, ?_, ?_⟩
    · simp only [runSchedule, hrun1, bind, Except.bind, hrun2]
    · intro r hr
      rcases List.mem_cons.mp hr with rfl | hmem
      · have hneRest : ∀ r' ∈ rest,
            addr `Mean r.val ≠ addr `Mean r'.val ∧ addr `Mean r.val ≠ addr `M2 r'.val ∧ addr `Mean r.val ≠ addr `Var r'.val :=
          fun r' hr' =>
            ⟨addr_ne_of_offset (fun heq => hnotmem (Fin.ext heq ▸ hr')),
             addr_ne_of_region (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`M2).toString),
             addr_ne_of_region (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`Var).toString)⟩
        have hneRest2 : ∀ r' ∈ rest,
            addr `M2 r.val ≠ addr `Mean r'.val ∧ addr `M2 r.val ≠ addr `M2 r'.val ∧ addr `M2 r.val ≠ addr `Var r'.val :=
          fun r' hr' =>
            ⟨addr_ne_of_region (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Mean).toString),
             addr_ne_of_offset (fun heq => hnotmem (Fin.ext heq ▸ hr')),
             addr_ne_of_region (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Var).toString)⟩
        have hneRest3 : ∀ r' ∈ rest,
            addr `Var r.val ≠ addr `Mean r'.val ∧ addr `Var r.val ≠ addr `M2 r'.val ∧ addr `Var r.val ≠ addr `Var r'.val :=
          fun r' hr' =>
            ⟨addr_ne_of_region (DSL.atomicName_toString_ne : (`Var).toString ≠ (`Mean).toString),
             addr_ne_of_region (DSL.atomicName_toString_ne : (`Var).toString ≠ (`M2).toString),
             addr_ne_of_offset (fun heq => hnotmem (Fin.ext heq ▸ hr'))⟩
        exact ⟨(hfr2 _ rfl hneRest).trans hm1, (hfr2 _ rfl hneRest2).trans hm2_1, (hfr2 _ rfl hneRest3).trans hv1⟩
      · exact hout2 r hmem
    · intro a hsp ha
      have ha0 := ha row List.mem_cons_self
      have haR : ∀ r' ∈ rest, a ≠ addr `Mean r'.val ∧ a ≠ addr `M2 r'.val ∧ a ≠ addr `Var r'.val :=
        fun r' hr' => ha r' (List.mem_cons_of_mem _ hr')
      exact (hfr2 a hsp haR).trans (hfr1 a hsp ha0.1 ha0.2.1 ha0.2.2)

theorem welford_online_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched : List (Fin m)) (hnd : sched.Nodup)
    (hcov : ∀ r : Fin m, r ∈ sched) (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ r : Fin m, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j))) :
    ∃ s', runSchedule R (welfordOnlineBound m n) sched s = .ok s' ∧
      (∀ r : Fin m,
        s'.cell (addr `Mean r.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean (xs r))) ∧
        s'.cell (addr `M2 r.val) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 (xs r))) ∧
        s'.cell (addr `Var r.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar (xs r)))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ r : Fin m, a ≠ addr `Mean r.val ∧ a ≠ addr `M2 r.val ∧ a ≠ addr `Var r.val) →
        s'.cell a = s.cell a) := by
  obtain ⟨s', hr, _, ho, hf⟩ :=
    grid_of_cta R (welfordOnlineBound m n) m n xs (fun row s hrank hx => welford_online_cta R m n hn hn31 row (xs row) s hrank hx)
      sched hnd s hrank hx
  exact ⟨s', hr, fun r => ho r (hcov r), fun a hsp ha => hf a hsp (fun r _ => ha r)⟩

theorem welford_twopass_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched : List (Fin m)) (hnd : sched.Nodup)
    (hcov : ∀ r : Fin m, r ∈ sched) (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ r : Fin m, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j))) :
    ∃ s', runSchedule R (welfordTwoPassBound m n) sched s = .ok s' ∧
      (∀ r : Fin m,
        s'.cell (addr `Mean r.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordMean (xs r))) ∧
        s'.cell (addr `M2 r.val) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (welfordM2 (xs r))) ∧
        s'.cell (addr `Var r.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (welfordVar (xs r)))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ r : Fin m, a ≠ addr `Mean r.val ∧ a ≠ addr `M2 r.val ∧ a ≠ addr `Var r.val) →
        s'.cell a = s.cell a) := by
  obtain ⟨s', hr, _, ho, hf⟩ :=
    grid_of_cta R (welfordTwoPassBound m n) m n xs (fun row s hrank hx => welford_twopass_cta R m n hn hn31 row (xs row) s hrank hx)
      sched hnd s hrank hx
  exact ⟨s', hr, fun r => ho r (hcov r), fun a hsp ha => hf a hsp (fun r _ => ha r)⟩

/-- `welford_online` (loop-carried fragment buffers across `T.Serial(N)`) and `welford_twopass`
(`T.Parallel(N)` + `T.reduce_sum`) agree cell-for-cell on `Mean`, `M2`, and `Var` for EVERY
`RoundingModel R` and arbitrary `Nodup` covering schedules. -/
theorem welford_variants_agree_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched₁ sched₂ : List (Fin m))
    (hnd₁ : sched₁.Nodup) (hcov₁ : ∀ r : Fin m, r ∈ sched₁)
    (hnd₂ : sched₂.Nodup) (hcov₂ : ∀ r : Fin m, r ∈ sched₂)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ r : Fin m, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j))) :
    ∃ sOn sTp,
      runSchedule R (welfordOnlineBound m n) sched₁ s = .ok sOn ∧
      runSchedule R (welfordTwoPassBound m n) sched₂ s = .ok sTp ∧
      (∀ r : Fin m,
        sOn.cell (addr `Mean r.val) = sTp.cell (addr `Mean r.val) ∧
        sOn.cell (addr `M2 r.val) = sTp.cell (addr `M2 r.val) ∧
        sOn.cell (addr `Var r.val) = sTp.cell (addr `Var r.val)) := by
  obtain ⟨sOn, hrOn, hoOn, _⟩ := welford_online_grid R m n hn hn31 xs sched₁ hnd₁ hcov₁ s hrank hx
  obtain ⟨sTp, hrTp, hoTp, _⟩ := welford_twopass_grid R m n hn hn31 xs sched₂ hnd₂ hcov₂ s hrank hx
  exact ⟨sOn, sTp, hrOn, hrTp, fun r =>
    ⟨(hoOn r).1.trans (hoTp r).1.symm, (hoOn r).2.1.trans (hoTp r).2.1.symm,
     (hoOn r).2.2.trans (hoTp r).2.2.symm⟩⟩

/-- Cross-frontend agreement with `bench/examples/Welford/RealCorrect.lean` (`SELECTION.md` row 9):
at `M = 1` (single-row per-program launch writing scalar outputs at address `0`), both
`welford_online` and `welford_twopass` produce the exact real `(mean, var)` specification of
`VeriTile.Bench.Examples.WelfordCorrect.online_welford_correct` and `twopass_welford_correct`. -/
theorem welford_agrees_with_triton_spec (n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (xs : Fin n → ℝ) (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j))) :
    ∃ sOn sTp,
      execTileLangCta .triv (welfordOnlineBound 1 n) ⟨0, [0]⟩ s = .ok sOn ∧
      execTileLangCta .triv (welfordTwoPassBound 1 n) ⟨0, [0]⟩ s = .ok sTp ∧
      sOn.cell (addr `Mean 0) = .of .bf16 (some ((∑ i : Fin n, xs i) / (n : ℝ))) ∧
      sOn.cell (addr `Var 0) = .of .bf16 (some ((∑ i : Fin n, (xs i - (∑ j : Fin n, xs j) / (n : ℝ)) ^ 2) / (n : ℝ))) ∧
      sTp.cell (addr `Mean 0) = sOn.cell (addr `Mean 0) ∧
      sTp.cell (addr `Var 0) = sOn.cell (addr `Var 0) := by
  have hx' : ∀ j : Fin n, s.cell (addr `X ((⟨0, Nat.zero_lt_one⟩ : Fin 1).val * n + j.val)) = .of .fp32 (some (xs j)) := by
    simpa using hx
  obtain ⟨sOn, hrOn, _, hmOn, _, hvOn, _⟩ := welford_online_cta .triv 1 n hn hn31 ⟨0, Nat.zero_lt_one⟩ xs s hrank hx'
  obtain ⟨sTp, hrTp, _, hmTp, _, hvTp, _⟩ := welford_twopass_cta .triv 1 n hn hn31 ⟨0, Nat.zero_lt_one⟩ xs s hrank hx'
  refine ⟨sOn, sTp, hrOn, hrTp, ?_, ?_, hmTp.trans hmOn.symm, hvTp.trans hvOn.symm⟩
  · simpa [welfordMean, Expr.storeCell, RoundingModel.triv, RoundingModel.storeValue,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot] using hmOn
  · simpa [welfordVar, welfordM2, welfordMean, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot] using hvOn

/-! ## 8. AST-driven negative controls -/

private theorem exec_sqDelta_loop (m n : Nat) (row : Fin m)
    (xs : Fin n → ℝ) (σ0 : DistState)
    (hxf : ∀ j : Fin n, σ0.cell (fragAddr ⟨0, [row.val]⟩ `x_f j.val) = .of .fp32 (some (xs j)))
    (hcnt0 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `cnt_f 0) = .of .fp32 (some 0))
    (hmean0 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `mean_f 0) = .of .fp32 (some 0))
    (hm20 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `m2_f 0) = .of .fp32 (some 0)) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame := ⟨σ0, onlineNames cta m n row, onlineFixed, some (.real .triv)⟩
    ∀ k, k ≤ n →
      ∃ σk, runLoopIters `i (execTileLangStmts .triv (onlineAllocs n) cta welfordOnlineSqDeltaLoopBody) k f0 =
          .ok { f0 with memory := σk } ∧
        σk.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (k : ℝ)) ∧
        σk.cell (fragAddr cta `mean_f 0) = .of .fp32 (some (prefixMean xs k)) ∧
        σk.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (sqDeltaM2 xs k)) ∧
        (∀ a : Addr, a ≠ fragAddr cta `cnt_f 0 → a ≠ fragAddr cta `mean_f 0 → a ≠ fragAddr cta `m2_f 0 →
          σk.cell a = σ0.cell a) := by
  intro cta f0 k
  induction k with
  | zero =>
    intro _
    refine ⟨σ0, rfl, by simpa using hcnt0, by simpa [prefixMean_zero] using hmean0,
      by simpa [sqDeltaM2] using hm20, fun _ _ _ _ => rfl⟩
  | succ k ih =>
    intro hkn
    have hk : k < n := Nat.lt_of_succ_le hkn
    obtain ⟨σk, hprev, hcntk, hmeank, hm2k, hfrk⟩ := ih (Nat.le_of_lt hk)
    let cnt' : ℝ := (k : ℝ) + 1
    let delta : ℝ := xs ⟨k, hk⟩ - prefixMean xs k
    let mean' : ℝ := prefixMean xs k + delta / cnt'
    let m2' : ℝ := sqDeltaM2 xs k + delta * delta
    let fIter : Expr.Frame := ⟨σk, (`i, .integer k) :: onlineNames cta m n row, onlineFixed, some (.real .triv)⟩
    let σ1 := σk.putCell (fragAddr cta `cnt_f 0) (.of .fp32 (some cnt'))
    let f1 : Expr.Frame := { fIter with memory := σ1 }
    let f2 : Expr.Frame := { f1 with names := (`delta, .float .fp32 (some delta)) :: f1.names }
    let σ3 := σ1.putCell (fragAddr cta `mean_f 0) (.of .fp32 (some mean'))
    let f3 : Expr.Frame := { f2 with memory := σ3 }
    let σ4 := σ3.putCell (fragAddr cta `m2_f 0) (.of .fp32 (some m2'))
    have hne_cm : fragAddr cta `cnt_f 0 ≠ fragAddr cta `mean_f 0 :=
      fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`mean_f).toString)
    have hne_c2 : fragAddr cta `cnt_f 0 ≠ fragAddr cta `m2_f 0 :=
      fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`m2_f).toString)
    have hne_m2 : fragAddr cta `mean_f 0 ≠ fragAddr cta `m2_f 0 :=
      fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`mean_f).toString ≠ (`m2_f).toString)
    have hne_xc : fragAddr cta `x_f k ≠ fragAddr cta `cnt_f 0 :=
      fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`cnt_f).toString)
    have hxfk : σk.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)) := by
      rw [hfrk _ hne_xc
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`mean_f).toString))
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m2_f).toString))]
      exact hxf ⟨k, hk⟩
    have hs1 : execTileLangStmt .triv (onlineAllocs n) cta fIter
        (.assign (.index `cnt_f [.atIndex (.integer 0)])
          (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0"))) = .ok f1 := by
      have hc_ev := eval_index1_fp32 fIter .triv rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ (k : ℝ)
        rfl (eval_int fIter 0 (by decide)) (by simpa [fIter, fragAddr] using hcntk)
      exact step_store_frag1_fp32 fIter .triv rfl cta `cnt_f 1 (.integer 0) _ ⟨0, by decide⟩ cnt'
        rfl (eval_int fIter 0 (by decide)) (eval_fp32_add_real fIter .triv rfl _ _ (k : ℝ) 1 hc_ev (eval_dec_1_0 fIter .triv rfl))
    have hxf1 : σ1.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)) := by
      simpa [σ1, putCell_cell_ne _ _ _ _ hne_xc] using hxfk
    have hmean1 : σ1.cell (fragAddr cta `mean_f 0) = .of .fp32 (some (prefixMean xs k)) := by
      simpa [σ1, putCell_cell_ne _ _ _ _ hne_cm.symm] using hmeank
    have hcnt1 : σ1.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some cnt') := by simp [σ1]
    have hm2_1 : σ1.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (sqDeltaM2 xs k)) := by
      simpa [σ1, putCell_cell_ne _ _ _ _ hne_c2.symm] using hm2k
    have hs2 : execTileLangStmt .triv (onlineAllocs n) cta f1
        (.assign (.variable `delta)
          (.binary .sub (.index `x_f [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)]))) = .ok f2 := by
      refine step_assign_var_fresh f1 `delta _ delta (show `delta ∉ onlineFixed by decide) rfl ?_
      have hx_ev := eval_index1_fp32 f1 .triv rfl `x_f (fragAddr cta `x_f 0) n (.ident `i) ⟨k, hk⟩ (xs ⟨k, hk⟩)
        rfl (eval_ident f1 `i (.integer k) rfl) (by simpa [f1, fragAddr] using hxf1)
      have hm_ev := eval_index1_fp32 f1 .triv rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (prefixMean xs k)
        rfl (eval_int f1 0 (by decide)) (by simpa [f1, fragAddr] using hmean1)
      exact eval_fp32_sub f1 .triv rfl _ _ _ _ hx_ev hm_ev
    have hs3 : execTileLangStmt .triv (onlineAllocs n) cta f2
        (.assign (.index `mean_f [.atIndex (.integer 0)])
          (.binary .add (.index `mean_f [.atIndex (.integer 0)])
            (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)])))) = .ok f3 := by
      have hm_ev := eval_index1_fp32 f2 .triv rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (prefixMean xs k)
        rfl (eval_int f2 0 (by decide)) (by simpa [f2, f1, fragAddr] using hmean1)
      have hc_ev := eval_index1_fp32 f2 .triv rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ cnt'
        rfl (eval_int f2 0 (by decide)) (by simpa [f2, f1, fragAddr] using hcnt1)
      have hdiv := eval_fp32_div f2 .triv rfl _ _ delta cnt' (by positivity) (eval_ident f2 `delta _ rfl) hc_ev
      exact step_store_frag1_fp32 f2 .triv rfl cta `mean_f 1 (.integer 0) _ ⟨0, by decide⟩ mean'
        rfl (eval_int f2 0 (by decide)) (eval_fp32_add f2 .triv rfl _ _ _ _ hm_ev hdiv)
    have hm2_3 : σ3.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (sqDeltaM2 xs k)) := by
      simpa [σ3, putCell_cell_ne _ _ _ _ hne_m2.symm] using hm2_1
    have hs4 : execTileLangStmt .triv (onlineAllocs n) cta f3
        (.assign (.index `m2_f [.atIndex (.integer 0)])
          (.binary .add (.index `m2_f [.atIndex (.integer 0)])
            (.binary .mul (.ident `delta) (.ident `delta)))) = .ok { f3 with memory := σ4 } := by
      have hm2_ev := eval_index1_fp32 f3 .triv rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ (sqDeltaM2 xs k)
        rfl (eval_int f3 0 (by decide)) (by simpa [f3, f2, f1, fragAddr] using hm2_3)
      have hd_ev := eval_ident f3 `delta (.float .fp32 (some delta)) rfl
      exact step_store_frag1_fp32 f3 .triv rfl cta `m2_f 1 (.integer 0) _ ⟨0, by decide⟩ m2'
        rfl (eval_int f3 0 (by decide)) (eval_fp32_add f3 .triv rfl _ _ _ _ hm2_ev (eval_fp32_mul f3 .triv rfl _ _ _ _ hd_ev hd_ev))
    refine ⟨σ4, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hprev, bind, pure, Except.bind, Except.pure, f0]
      dsimp only [fIter] at hs1 hs2 hs3 hs4
      simp only [welfordOnlineSqDeltaLoopBody, execTileLangStmts, bind, Except.bind,
        hs1, hs2, hs3, hs4]
    · rw [show σ4.cell (fragAddr cta `cnt_f 0) = σ3.cell (fragAddr cta `cnt_f 0) from putCell_cell_ne _ _ _ _ hne_c2]
      rw [show σ3.cell (fragAddr cta `cnt_f 0) = σ1.cell (fragAddr cta `cnt_f 0) from putCell_cell_ne _ _ _ _ hne_cm]
      simpa [cnt', Nat.cast_succ] using hcnt1
    · rw [show σ4.cell (fragAddr cta `mean_f 0) = σ3.cell (fragAddr cta `mean_f 0) from putCell_cell_ne _ _ _ _ hne_m2]
      simp [σ3, mean', delta, cnt', welford_step_mean xs hk]
    · simp only [σ4, putCell_cell_eq, sqDeltaM2, dif_pos hk, m2', delta, sq]
    · intro a hac ham ha2
      simp only [σ4, σ3, σ1, putCell_cell_ne _ _ _ _ ha2, putCell_cell_ne _ _ _ _ ham,
        putCell_cell_ne _ _ _ _ hac]
      exact hfrk a hac ham ha2

/-- AST-driven negative control 1: `welford_online_sq_delta` (`delta * delta` instead of
`delta * delta2`) writes `M2 = sqDeltaM2 xs n ≠ welfordM2 xs` and `Var = sqDeltaM2 xs n / n ≠ welfordVar xs`
whenever any element has `xs j0 ≠ prefixMean xs j0.val`. -/
theorem welford_online_sq_delta_disagrees (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (j0 : Fin n) (hne : xs j0 ≠ prefixMean xs j0.val)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j))) :
    ∃ sBad, execTileLangCta .triv (welfordOnlineSqDeltaBound m n) ⟨0, [row.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `M2 row.val) = .of .fp32 (some (sqDeltaM2 xs n)) ∧
      sBad.cell (addr `M2 row.val) ≠ .of .fp32 (some (welfordM2 xs)) ∧
      sBad.cell (addr `Var row.val) = .of .bf16 (some (sqDeltaM2 xs n / (n : ℝ))) ∧
      sBad.cell (addr `Var row.val) ≠ .of .bf16 (some (welfordVar xs)) := by
  let cta : Cta := ⟨0, [row.val]⟩
  obtain ⟨σ1, hpre, _, hxf1, hcnt1, hmean1, hm2_1, _⟩ :=
    exec_online_prefix .triv m n hn31 row xs s hx
  obtain ⟨σ2, hloop, hcnt2, hmean2, hm2_2, _⟩ :=
    exec_sqDelta_loop m n row xs σ1 hxf1 hcnt1 hmean1 hm2_1 n (le_refl n)
  rw [prefixMean_full hn] at hmean2
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have htail := exec_online_store_tail .triv m n row σ2 (n : ℝ) (welfordMean xs) (sqDeltaM2 xs n)
    hn_pos.ne' hcnt2 hmean2 hm2_2
  let s1 := σ2.putCell (addr `Mean row.val) (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (welfordMean xs)))
  let s2 := s1.putCell (addr `M2 row.val) (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some (sqDeltaM2 xs n)))
  let sBad := s2.putCell (addr `Var row.val) (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (sqDeltaM2 xs n / (n : ℝ))))
  have hne_M2V : addr `M2 row.val ≠ addr `Var row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Var).toString)
  have hlt := welfordM2_lt_sqDeltaM2 hn xs j0 hne
  refine ⟨sBad, ?_, ?_, ?_, ?_, ?_⟩
  · rw [welfordOnlineSqDeltaBound, exec_mkWelfordProgram .triv `welford_online_sq_delta m n row _ (onlineAllocs n) s hrank
      (welfordOnlineSqDeltaBound_accepted m n) rfl]
    rw [welfordOnlineSqDeltaBody, execStmts_append, execStmts_append]
    dsimp only [cta] at hpre hloop htail
    rw [hpre]
    simp only [Except.bind, execTileLangStmts, bind,
      exec_loop_serial_stmt .triv (onlineAllocs n) ⟨0, [row.val]⟩ n hn31, hloop]
    simpa [sBad, s2, s1] using congrArg (Except.map (·.memory)) htail
  · simp [sBad, s2, putCell_cell_ne _ _ _ _ hne_M2V, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot]
  · intro heq
    simp [sBad, s2, putCell_cell_ne _ _ _ _ hne_M2V, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot] at heq
    have hval := Option.some.inj (congrArg (Ops.readFloat .fp32) heq)
    linarith
  · simp [sBad, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot]
  · intro heq
    simp [sBad, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot] at heq
    have hval := Option.some.inj (congrArg (Ops.readFloat .bf16) heq)
    have hltv : welfordVar xs < sqDeltaM2 xs n / (n : ℝ) := div_lt_div_of_pos_right hlt hn_pos
    linarith

/-- Last-step M2 produced by `welford_online_reset_in_loop` (which clears `m2_f` at the start
of every `T.Serial` iteration, retaining only iteration `k - 1`'s `delta * delta2`). -/
noncomputable def resetLastStepM2 {n : Nat} (xs : Fin n → ℝ) : Nat → ℝ
  | 0 => 0
  | k + 1 =>
    if hk : k < n then
      (xs ⟨k, hk⟩ - prefixMean xs k) * (xs ⟨k, hk⟩ - prefixMean xs (k + 1))
    else 0

private theorem exec_resetInLoop_loop (m n : Nat) (row : Fin m)
    (xs : Fin n → ℝ) (σ0 : DistState)
    (hxf : ∀ j : Fin n, σ0.cell (fragAddr ⟨0, [row.val]⟩ `x_f j.val) = .of .fp32 (some (xs j)))
    (hcnt0 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `cnt_f 0) = .of .fp32 (some 0))
    (hmean0 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `mean_f 0) = .of .fp32 (some 0))
    (hm20 : σ0.cell (fragAddr ⟨0, [row.val]⟩ `m2_f 0) = .of .fp32 (some 0)) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame := ⟨σ0, onlineNames cta m n row, onlineFixed, some (.real .triv)⟩
    ∀ k, k ≤ n →
      ∃ σk, runLoopIters `i (execTileLangStmts .triv (onlineAllocs n) cta welfordOnlineResetLoopBody) k f0 =
          .ok { f0 with memory := σk } ∧
        σk.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (k : ℝ)) ∧
        σk.cell (fragAddr cta `mean_f 0) = .of .fp32 (some (prefixMean xs k)) ∧
        σk.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (resetLastStepM2 xs k)) ∧
        (∀ a : Addr, a ≠ fragAddr cta `cnt_f 0 → a ≠ fragAddr cta `mean_f 0 → a ≠ fragAddr cta `m2_f 0 →
          σk.cell a = σ0.cell a) := by
  intro cta f0 k
  induction k with
  | zero =>
    intro _
    refine ⟨σ0, rfl, by simpa using hcnt0, by simpa [prefixMean_zero] using hmean0,
      by simpa [resetLastStepM2] using hm20, fun _ _ _ _ => rfl⟩
  | succ k ih =>
    intro hkn
    have hk : k < n := Nat.lt_of_succ_le hkn
    obtain ⟨σk, hprev, hcntk, hmeank, _, hfrk⟩ := ih (Nat.le_of_lt hk)
    let fIter : Expr.Frame := ⟨σk, (`i, .integer k) :: onlineNames cta m n row, onlineFixed, some (.real .triv)⟩
    obtain ⟨σcl, hcl, _, hm2cl, hfrcl⟩ := clear_frag1D cta `m2_f fIter.names σk rfl
    have hcl_step : execTileLangStmt .triv (onlineAllocs n) cta fIter
        (.invoke `T.clear [.pos (.ident `m2_f)]) = .ok { fIter with memory := σcl } := by
      have htop : Statement.tileOp (.invoke `T.clear [.pos (.ident `m2_f)]) =
          .ok ⟨`T.clear, [(`buffer, some (.ident `m2_f))]⟩ := rfl
      simp only [execTileLangStmt, htop, show (`T.clear == `T.copy) = Bool.false from rfl,
        Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta) fIter.names
          ⟨`T.clear, [(`buffer, some (.ident `m2_f))]⟩ σk with
        | some σ' => Except.ok { fIter with memory := σ' }
        | none => _) = _
      rw [hcl]
    have hxfcl : σcl.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs ⟨k, hk⟩)) := by
      rw [hfrcl _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m2_f).toString))]
      rw [hfrk _
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`cnt_f).toString))
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`mean_f).toString))
        (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m2_f).toString))]
      exact hxf ⟨k, hk⟩
    have hcntcl : σcl.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (k : ℝ)) :=
      (hfrcl _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`cnt_f).toString ≠ (`m2_f).toString))).trans hcntk
    have hmeancl : σcl.cell (fragAddr cta `mean_f 0) = .of .fp32 (some (prefixMean xs k)) :=
      (hfrcl _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`mean_f).toString ≠ (`m2_f).toString))).trans hmeank
    obtain ⟨σk1, hstep, _, hcnt1, hmean1, hm21, hfr1⟩ :=
      exec_welfordOnlineLoopBody_step .triv m n row xs k hk σcl (k : ℝ) (prefixMean xs k) 0
        (by positivity) hxfcl hcntcl hmeancl hm2cl
    refine ⟨σk1, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hprev, bind, pure, Except.bind, Except.pure, f0]
      dsimp only [fIter, cta] at hcl_step ⊢
      simp only [welfordOnlineResetLoopBody, execTileLangStmts, bind, Except.bind, hcl_step]
      dsimp only at hstep
      rw [hstep]
    · simpa [Nat.cast_succ] using hcnt1
    · simpa [welford_step_mean xs hk] using hmean1
    · simp only [resetLastStepM2, dif_pos hk, welford_step_mean xs hk]
      simpa [zero_add] using hm21
    · intro a hac ham ha2
      exact (hfr1 a hac ham ha2).trans ((hfrcl a ha2).trans (hfrk a hac ham ha2))

/-- AST-driven negative control 2: `welford_online_reset_in_loop` calls `T.clear(m2_f)` inside
`T.Serial(N)`, destroying the loop-carried `m2_f` accumulator and keeping only the final step's
contribution `resetLastStepM2 xs n`, which strictly underestimates `welfordM2 xs` whenever
`0 < prefixM2 xs (n - 1)`. -/
theorem welford_online_reset_in_loop_disagrees (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (hprev_pos : 0 < prefixM2 xs (n - 1))
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j))) :
    ∃ sBad, execTileLangCta .triv (welfordOnlineResetInLoopBound m n) ⟨0, [row.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `M2 row.val) = .of .fp32 (some (resetLastStepM2 xs n)) ∧
      sBad.cell (addr `M2 row.val) ≠ .of .fp32 (some (welfordM2 xs)) ∧
      sBad.cell (addr `Var row.val) = .of .bf16 (some (resetLastStepM2 xs n / (n : ℝ))) ∧
      sBad.cell (addr `Var row.val) ≠ .of .bf16 (some (welfordVar xs)) := by
  let cta : Cta := ⟨0, [row.val]⟩
  obtain ⟨σ1, hpre, _, hxf1, hcnt1, hmean1, hm2_1, _⟩ :=
    exec_online_prefix .triv m n hn31 row xs s hx
  obtain ⟨σ2, hloop, hcnt2, hmean2, hm2_2, _⟩ :=
    exec_resetInLoop_loop m n row xs σ1 hxf1 hcnt1 hmean1 hm2_1 n (le_refl n)
  rw [prefixMean_full hn] at hmean2
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have htail := exec_online_store_tail .triv m n row σ2 (n : ℝ) (welfordMean xs) (resetLastStepM2 xs n)
    hn_pos.ne' hcnt2 hmean2 hm2_2
  let s1 := σ2.putCell (addr `Mean row.val) (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (welfordMean xs)))
  let s2 := s1.putCell (addr `M2 row.val) (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some (resetLastStepM2 xs n)))
  let sBad := s2.putCell (addr `Var row.val) (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (resetLastStepM2 xs n / (n : ℝ))))
  have hne_M2V : addr `M2 row.val ≠ addr `Var row.val :=
    addr_ne_of_region (DSL.atomicName_toString_ne : (`M2).toString ≠ (`Var).toString)
  have hlt : resetLastStepM2 xs n < welfordM2 xs := by
    cases n with
    | zero => omega
    | succ k =>
      have hk : k < k + 1 := Nat.lt_succ_self k
      have hstep := welford_step_m2 xs hk
      rw [prefixM2_full (Nat.zero_lt_succ k)] at hstep
      simp only [resetLastStepM2, dif_pos hk]
      simp only [Nat.add_sub_cancel] at hprev_pos
      linarith
  refine ⟨sBad, ?_, ?_, ?_, ?_, ?_⟩
  · rw [welfordOnlineResetInLoopBound, exec_mkWelfordProgram .triv `welford_online_reset_in_loop m n row _ (onlineAllocs n) s hrank
      (welfordOnlineResetInLoopBound_accepted m n) rfl]
    rw [welfordOnlineResetInLoopBody, execStmts_append, execStmts_append]
    dsimp only [cta] at hpre hloop htail
    rw [hpre]
    simp only [Except.bind, execTileLangStmts, bind,
      exec_loop_serial_stmt .triv (onlineAllocs n) ⟨0, [row.val]⟩ n hn31, hloop]
    simpa [sBad, s2, s1] using congrArg (Except.map (·.memory)) htail
  · simp [sBad, s2, putCell_cell_ne _ _ _ _ hne_M2V, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot]
  · intro heq
    simp [sBad, s2, putCell_cell_ne _ _ _ _ hne_M2V, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot] at heq
    have hval := Option.some.inj (congrArg (Ops.readFloat .fp32) heq)
    linarith
  · simp [sBad, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot]
  · intro heq
    simp [sBad, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot] at heq
    have hval := Option.some.inj (congrArg (Ops.readFloat .bf16) heq)
    have hltv : resetLastStepM2 xs n / (n : ℝ) < welfordVar xs := div_lt_div_of_pos_right hlt hn_pos
    linarith

/-- Negative control 3: `TL_ENABLE_FAST_MATH: True` is rejected by the exact-math admission gate. -/
theorem welford_online_fast_math_rejected (m n : Nat) :
    (welfordOnlineFastMathBound m n).fastMath ≠ some Bool.false := by
  rw [welfordOnlineFastMathBound_fastMath]; decide

/-! ## 9. Axiom and Trust Audits -/

#axiomsClean welford_step_mean
#axiomsClean welford_step_m2
#axiomsClean welford_online_cta
#axiomsClean welford_twopass_cta
#axiomsClean welford_online_grid
#axiomsClean welford_twopass_grid
#axiomsClean welford_variants_agree_grid
#axiomsClean welford_twopass_parallel_perm
#axiomsClean welford_agrees_with_triton_spec
#axiomsClean welford_online_sq_delta_disagrees
#axiomsClean welford_online_reset_in_loop_disagrees
#axiomsClean welford_online_fast_math_rejected

#print_trust_assumptions welford_step_mean
#print_trust_assumptions welford_step_m2
#print_trust_assumptions welford_online_cta
#print_trust_assumptions welford_twopass_cta
#print_trust_assumptions welford_online_grid
#print_trust_assumptions welford_twopass_grid
#print_trust_assumptions welford_variants_agree_grid
#print_trust_assumptions welford_twopass_parallel_perm
#print_trust_assumptions welford_agrees_with_triton_spec
#print_trust_assumptions welford_online_sq_delta_disagrees
#print_trust_assumptions welford_online_reset_in_loop_disagrees
#print_trust_assumptions welford_online_fast_math_rejected

end VeriTile.Bench.TileLang.Examples.Welford
