import bench.tilelang.examples.fused_layernorm.Kernels
import bench.examples.FusedLayerNorm.RealCorrect
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel

/-! AST-driven exact-real correctness proofs for List 71 (#2585): `FusedLayerNorm`.

Mirrors `bench/examples/FusedLayerNorm/FusedLayerNorm.py` and `RealCorrect.lean`:
FP32 inputs `X` (`[M, S]`), `Gamma` (`[N]`), `Beta` (`[N]`), `Eps` (`[1]`), BF16 output `Y`
(`[M, S]`) with arbitrary row stride `S ≥ N` and arbitrary `eps : ℝ`.

Key properties proved directly from the quoted TileLang ASTs in `Kernels.lean`:
1. **`two_pass_layernorm` (`two_pass_layernorm_cta`, `two_pass_layernorm_grid`):** Uses
   signed A5.2 `Ops.copyContract`, signed A5.5 `T.reduce_sum` via `Ops.reduceLibrary`,
   direct division by `N` (`mu = sum_x[0] / N`, `var = sum_sq[0] / N`), and `T.Parallel(N)`
   loops via A3.4-f `Expr.step`. Proves exact agreement with `layerNormSpec` for every
   `RoundingModel R` with exact FP32 representation of `N`, arbitrary stride `S ≥ N`,
   arbitrary `eps : ℝ`, and arbitrary `Nodup` covering schedules.
2. **`fused_layernorm` (`fused_layernorm_cta`, `fused_layernorm_grid`):** Uses Welford's
   online `T.Serial(N)` loop over loop-carried fragment buffers `cnt_f`, `mean_f`, `m2_f`
   initialized via signed A5.5 `T.clear`, followed by `T.Parallel(N)` affine output. Proves
   the exact Welford loop invariant, exact agreement with `layerNormSpec`, and cell-for-cell
   equality with `two_pass_layernorm` (`two_pass_eq_fused_grid`).
3. **Signed A5.7 `Parallel.runAll_perm` (`affine_parallel_perm`):** Order- and
   thread-assignment-invariance for the `T.Parallel(N)` BF16 affine-output loop.
4. **AST-driven negative control (`layernorm_no_beta_cta`, `layernorm_no_beta_fails_spec`):**
   `layerNormNoBetaKernel` drops `+ Beta[j]` and strictly fails `layerNormSpec` at every
   lane `j` with `bs j ≠ 0`. -/
namespace VeriTile.Bench.TileLang.Examples.FusedLayerNorm
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## 1. Exact real mathematical specification & Welford recurrence -/

def lnMean {N : Nat} (xs : Fin N → ℝ) : ℝ :=
  (∑ j : Fin N, xs j) / (N : ℝ)

def lnM2 {N : Nat} (xs : Fin N → ℝ) : ℝ :=
  ∑ j : Fin N, (xs j - lnMean xs) ^ 2

def lnVar {N : Nat} (xs : Fin N → ℝ) : ℝ :=
  lnM2 xs / (N : ℝ)

def layerNormSpec {N : Nat} (xs gs bs : Fin N → ℝ) (eps : ℝ) (i : Fin N) : ℝ :=
  (xs i - lnMean xs) / Real.sqrt (lnVar xs + eps) * gs i + bs i

def prefixSum {N : Nat} (xs : Fin N → ℝ) (k : Nat) : ℝ :=
  ∑ j : Fin N, if j.val < k then xs j else 0

def prefixMean {N : Nat} (xs : Fin N → ℝ) (k : Nat) : ℝ :=
  if k = 0 then 0 else prefixSum xs k / (k : ℝ)

def prefixM2 {N : Nat} (xs : Fin N → ℝ) (k : Nat) : ℝ :=
  ∑ j : Fin N, if j.val < k then (xs j - prefixMean xs k) ^ 2 else 0

private theorem prefixSum_zero {N : Nat} (xs : Fin N → ℝ) : prefixSum xs 0 = 0 := by
  simp [prefixSum]

private theorem prefixSum_succ {N : Nat} (xs : Fin N → ℝ) {k : Nat} (hk : k < N) :
    prefixSum xs (k + 1) = prefixSum xs k + xs ⟨k, hk⟩ := by
  unfold prefixSum
  have hsplit : ∀ j : Fin N,
      (if j.val < k + 1 then xs j else 0) =
      (if j.val < k then xs j else 0) + (if j = ⟨k, hk⟩ then xs j else 0) := by
    intro j
    by_cases h1 : j.val < k
    · have hne : j ≠ ⟨k, hk⟩ := fun h => by subst h; dsimp at h1; omega
      simp [h1, Nat.lt_succ_of_lt h1, hne]
    · by_cases h2 : j.val = k
      · have hj : j = ⟨k, hk⟩ := Fin.ext h2; simp [hj]
      · have hne : j ≠ ⟨k, hk⟩ := fun h => h2 (congrArg Fin.val h)
        simp [h1, show ¬ j.val < k + 1 by omega, hne]
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp

private theorem prefixSum_full {N : Nat} (xs : Fin N → ℝ) :
    prefixSum xs N = ∑ j : Fin N, xs j := by
  unfold prefixSum; congr 1; ext j; simp [j.isLt]

private theorem prefixMean_zero {N : Nat} (xs : Fin N → ℝ) : prefixMean xs 0 = 0 := by
  simp [prefixMean]

private theorem prefixMean_full {N : Nat} (hN : 0 < N) (xs : Fin N → ℝ) :
    prefixMean xs N = lnMean xs := by
  simp [prefixMean, lnMean, Nat.ne_of_gt hN, prefixSum_full]

private theorem prefixM2_zero {N : Nat} (xs : Fin N → ℝ) : prefixM2 xs 0 = 0 := by
  simp [prefixM2]

private theorem prefixM2_full {N : Nat} (hN : 0 < N) (xs : Fin N → ℝ) :
    prefixM2 xs N = lnM2 xs := by
  unfold prefixM2 lnM2
  rw [prefixMean_full hN]
  congr 1; ext j; simp [j.isLt]

private theorem prefixCount_eq {N : Nat} {k : Nat} (hk : k ≤ N) :
    (∑ j : Fin N, if j.val < k then (1 : ℝ) else 0) = (k : ℝ) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hlt : k < N := Nat.lt_of_succ_le hk
    have hsplit : ∀ j : Fin N,
        (if j.val < k + 1 then (1 : ℝ) else 0) =
        (if j.val < k then (1 : ℝ) else 0) + (if j = ⟨k, hlt⟩ then (1 : ℝ) else 0) := by
      intro j
      by_cases h1 : j.val < k
      · have hne : j ≠ ⟨k, hlt⟩ := fun h => by subst h; dsimp at h1; omega
        simp [h1, Nat.lt_succ_of_lt h1, hne]
      · by_cases h2 : j.val = k
        · have hj : j = ⟨k, hlt⟩ := Fin.ext h2; simp [hj]
        · have hne : j ≠ ⟨k, hlt⟩ := fun h => h2 (congrArg Fin.val h)
          simp [h1, show ¬ j.val < k + 1 by omega, hne]
    simp_rw [hsplit]
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp [ih (Nat.le_of_lt hlt)]

private theorem welford_step_mean {N : Nat} (xs : Fin N → ℝ) {k : Nat} (hk : k < N) :
    prefixMean xs (k + 1) =
      prefixMean xs k + (xs ⟨k, hk⟩ - prefixMean xs k) / ((k : ℝ) + 1) := by
  have hk1_ne : (k : ℝ) + 1 ≠ 0 := by positivity
  cases k with
  | zero => simp [prefixMean, prefixSum_succ xs hk, prefixSum_zero]
  | succ k' =>
    have hk_ne : ((k' + 1 : Nat) : ℝ) ≠ 0 := by positivity
    simp only [prefixMean, Nat.succ_ne_zero, ↓reduceIte, prefixSum_succ xs hk, Nat.cast_succ]
    field_simp [hk_ne, hk1_ne]
    ring

private theorem welford_step_m2 {N : Nat} (xs : Fin N → ℝ) {k : Nat} (hk : k < N) :
    prefixM2 xs (k + 1) =
      prefixM2 xs k + (xs ⟨k, hk⟩ - prefixMean xs k) * (xs ⟨k, hk⟩ - prefixMean xs (k + 1)) := by
  rw [welford_step_mean xs hk]
  set μ := prefixMean xs k
  set x := xs ⟨k, hk⟩
  set δ := x - μ
  set μ' := μ + δ / ((k : ℝ) + 1)
  have hk1_ne : (k : ℝ) + 1 ≠ 0 := by positivity
  have hsplit : ∀ j : Fin N,
      (if j.val < k + 1 then (xs j - μ') ^ 2 else 0) =
      (if j.val < k then (xs j - μ') ^ 2 else 0) +
      (if j = ⟨k, hk⟩ then (xs j - μ') ^ 2 else 0) := by
    intro j
    by_cases h1 : j.val < k
    · have hne : j ≠ ⟨k, hk⟩ := fun h => by subst h; dsimp at h1; omega
      simp [h1, Nat.lt_succ_of_lt h1, hne]
    · by_cases h2 : j.val = k
      · have hj : j = ⟨k, hk⟩ := Fin.ext h2; simp [hj]
      · have hne : j ≠ ⟨k, hk⟩ := fun h => h2 (congrArg Fin.val h)
        simp [h1, show ¬ j.val < k + 1 by omega, hne]
  have hsum_k : (∑ j : Fin N, if j.val < k then xs j else 0) = (k : ℝ) * μ := by
    change prefixSum xs k = (k : ℝ) * prefixMean xs k
    cases k with
    | zero => simp [prefixSum_zero, prefixMean_zero]
    | succ k' =>
      have hne : ((k' + 1 : Nat) : ℝ) ≠ 0 := by positivity
      simp only [prefixMean, Nat.succ_ne_zero, ↓reduceIte]
      field_simp [hne]
  have hexpand : ∀ j : Fin N,
      (if j.val < k then (xs j - μ') ^ 2 else 0) =
      (if j.val < k then (xs j - μ) ^ 2 else 0) +
      2 * (μ - μ') * (if j.val < k then xs j else 0) +
      ((μ - μ') ^ 2 - 2 * (μ - μ') * μ) * (if j.val < k then (1 : ℝ) else 0) := by
    intro j; split_ifs <;> ring
  unfold prefixM2
  rw [welford_step_mean xs hk]
  change (∑ j : Fin N, if j.val < k + 1 then (xs j - μ') ^ 2 else 0) =
    (∑ j : Fin N, if j.val < k then (xs j - μ) ^ 2 else 0) + δ * (x - μ')
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp only [Finset.mem_univ, ↓reduceIte]
  simp_rw [hexpand]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hsum_k, prefixCount_eq (Nat.le_of_lt hk)]
  change (∑ j : Fin N, if j.val < k then (xs j - μ) ^ 2 else 0) +
      2 * (μ - μ') * ((k : ℝ) * μ) +
      ((μ - μ') ^ 2 - 2 * (μ - μ') * μ) * (k : ℝ) + (x - μ') ^ 2 =
    (∑ j : Fin N, if j.val < k then (xs j - μ) ^ 2 else 0) + δ * (x - μ')
  simp only [μ', δ]
  field_simp [hk1_ne]
  ring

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

private theorem rowCol_ne_stride {m n s : Nat} (hns : n ≤ s) {r₁ r₂ : Fin m} {j₁ j₂ : Fin n}
    (h : r₁ ≠ r₂) : r₁.val * s + j₁.val ≠ r₂.val * s + j₂.val := by
  have hs : 0 < s := Nat.lt_of_lt_of_le (Nat.zero_lt_of_lt j₁.isLt) hns
  have hj1 : j₁.val < s := Nat.lt_of_lt_of_le j₁.isLt hns
  have hj2 : j₂.val < s := Nat.lt_of_lt_of_le j₂.isLt hns
  intro heq
  apply h
  apply Fin.ext
  have hdiv := congrArg (· / s) heq
  simpa [Nat.mul_comm _ s, Nat.mul_add_div hs, Nat.div_eq_of_lt hj1, Nat.div_eq_of_lt hj2] using hdiv

private theorem fragAddr_add (cta : Cta) (r : Name) (j : Nat) :
    { fragAddr cta r 0 with offset := (fragAddr cta r 0).offset + j } = fragAddr cta r j := by
  simp [fragAddr]

private theorem addr_add (r : Name) (j : Nat) :
    { addr r 0 with offset := (addr r 0).offset + j } = addr r j := by
  simp [addr]

private theorem lookup_cons_ne {α : Type} {k k' : Name} {v : α} {l : List (Name × α)}
    (h : (k == k') = Bool.false) : ((k', v) :: l).lookup k = l.lookup k := by
  simp [List.lookup, h]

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

def runLoopIters (loopVar : Name)
    (step : Expr.Frame → Except String Expr.Frame) :
    Nat → Expr.Frame → Except String Expr.Frame
  | 0, f => .ok f
  | k + 1, f => do
    let fPrev ← runLoopIters loopVar step k f
    let fIter : Expr.Frame := { fPrev with names := (loopVar, .integer k) :: fPrev.names }
    let fAfter ← step fIter
    pure { fPrev with memory := fAfter.memory }

mutual
def execTileLangStmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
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

def execTileLangStmts (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (stmts : List Statement) (f : Expr.Frame) : Except String Expr.Frame :=
  match stmts with
  | [] => .ok f
  | s :: rest => do
    let f' ← execTileLangStmt R allocs cta f s
    execTileLangStmts R allocs cta rest f'
end

def execTileLangCta (R : RoundingModel) (p : Program) (cta : Cta) (σ : DistState) :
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

def runSchedule {m : Nat} (R : RoundingModel) (p : Program) :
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

private theorem select_2d_point (base : Addr) (m s : Nat) (dt : TileDType) (r : Fin m) (j : Fin s) :
    ({ base := base, axes := [⟨m, s⟩, ⟨s, 1⟩], dtype := dt } : Expr.Region).select
        [.point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + r.val * s + j.val }, axes := [], dtype := dt } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjs : decide ((j.val : Int) < (s : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, hj0, hjs, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, Bool.true_and, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem select_2d_row_slice_0n (rName : Name) (m n s : Nat) (hns : n ≤ s) (r : Fin m) :
    ({ base := addr rName 0, axes := [⟨m, s⟩, ⟨s, 1⟩], dtype := .fp32 } : Expr.Region).select
        [.point (r.val : Int), .range (some 0) (some (n : Int))] =
      .ok { base := addr rName (r.val * s), axes := [⟨n, 1⟩], dtype := .fp32 } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, decide_true, Option.getD_some, sub_zero, le_refl, Int.toNat_natCast, Int.toNat_zero,
    Nat.zero_mul, Nat.add_zero, Nat.zero_add, List.nil_append, beq_self_eq_true, Bool.true_and, ↓reduceIte,
    bind, pure, Except.bind, Except.pure, addr]
  simp [hns]

section ExprEvalHelpers
open private lookupView read assign binary floatBinary unary negate floats from VeriTile.TileLang.DSL.Expr

private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = 1 / 2 := by norm_num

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

private theorem eval_dec_0_5 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.5") = .ok (.float .real (some (1 / 2))) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 5 Bool.true 1 : ℝ))) = _
  rw [ofSci_0_5]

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
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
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

private theorem eval_fp32_div_int (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (e₁ : Value) (n : Nat) (hn : n < 2 ^ 31) (a : ℝ)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a))) :
    Expr.eval f (.binary .div e₁ (.integer n)) = .ok (.float .fp32 (some (a / n))) := by
  have h₂ := eval_int f n hn
  rw [Expr.eval, h₁, h₂, hfl]
  · change Except.ok (Expr.Scalar.float .fp32
      (Option.map₂ (· / ·) (some a) (WithBot.map (R.round .fp32) (some (n : ℝ))))) = _
    have hmap : WithBot.map (R.round .fp32) (some (n : ℝ)) = some (R.round .fp32 (n : ℝ)) := rfl
    rw [hmap, hNExact]
    rfl
  all_goals intro h; cases h

private theorem eval_real_div_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .real (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (a / b))) := by
  rw [Expr.eval, hx, hy, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .div (.float .real (some a)) (.float .fp32 (some b)) =
        .ok (.float .fp32 ((Expr.Floats.real R).div (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp [Expr.Floats.real, WithBot.realDiv]
  all_goals intro h; cases h

private theorem eval_fp32_pow_real (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .real (some b))) :
    Expr.eval f (.binary .pow x y) = .ok (.float .fp32 (some (Real.rpow a b))) := by
  rw [Expr.eval, hx, hy, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .pow (.float .fp32 (some a)) (.float .real (some b)) =
        .ok (.float .fp32 ((Expr.Floats.real R).pow (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp [Expr.Floats.real, WithBot.realPow]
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

private theorem step_store_global2_bf16 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (m s : Nat)
    (rExpr jExpr rhs : Value) (r : Fin m) (j : Fin s) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := addr buf 0, axes := [⟨m, s⟩, ⟨s, 1⟩], dtype := .bf16 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex rExpr, .atIndex jExpr]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr buf (r.val * s + j.val)) (Expr.storeCell R (.global 0) .bf16 .fp32 (some v))) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hr hj hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := addr buf 0, axes := [⟨m, s⟩, ⟨s, 1⟩], dtype := .bf16 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_2d_point (addr buf 0) m s .bf16 r j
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
  · rintro ⟨_, ⟨j, hj, rfl⟩, rfl⟩; exact ⟨⟨j, hj⟩, addrAt_1d base n dt j⟩
  · rintro ⟨j, rfl⟩; exact ⟨[j.val], ⟨j.val, j.isLt, rfl⟩, addrAt_1d base n dt j.val⟩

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

private theorem reduceSum_frag1D_zero (cta : Cta) (srcName dstName : Name) (n : Nat) (hn : 0 < n)
    (names : List (Name × Expr.Scalar)) (σ : DistState) (vs : Fin n → ℝ)
    (hsrc : names.lookup srcName = some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdst : names.lookup dstName = some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hval : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vs j))) :
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names
        ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
          (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩ σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (∑ j : Fin n, vs j)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  let call : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
      (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .sum (.cta cta) names call =
      .ok (Ops.reduceContract .sum (.cta cta) src dst 0 Bool.true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.integer 0) := rfl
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
    unfold Ops.reduceValue Ops.reduceInputs Ops.reduceSrcIdx
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, List.length_cons, List.length_nil,
      lt_self_iff_false, ↓reduceIte, List.set_cons_zero]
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
    simp only [Ops.reduceContract, Ops.writeContract, Ops.regionCells, Set.mem_setOf_eq] at hmem
    rcases hmem with ⟨o, ho, hpa⟩
    simp [dst, Expr.Region.extents, Expr.indices] at ho
    subst ho
    simp only [dst, pointAddr_1d, fragAddr, Nat.add_zero] at hpa
    exact ha hpa.symm

end ReduceOpHelpers

/-! ## 4. Loop lemmas (`diff_sq`, Welford `T.Serial(N)`, affine `T.Parallel(N)`) -/

private theorem diffSqLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (N : Nat) (f : Expr.Frame) (xs : Fin N → ℝ) (muVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hd_fresh : `d ∉ f.fixed) (hd_none : f.names.lookup `d = none)
    (hxf : f.names.lookup `x_frag = some (.region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hds : f.names.lookup `diff_sq = some (.region { base := fragAddr cta `diff_sq 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hmu : f.names.lookup `mu = some (.float .fp32 (some muVal)))
    (hxcell : ∀ j : Fin N, f.memory.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j))) :
    ∀ k (_hk : k ≤ N),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.variable `d) (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)),
            .assign (.index `diff_sq [.atIndex (.ident `j)]) (.binary .mul (.ident `d) (.ident `d))
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin N, j.val < k →
          σ'.cell (fragAddr cta `diff_sq j.val) = .of .fp32 (some ((xs j - muVal) ^ 2))) ∧
        (∀ a : Addr, (∀ j : Fin N, j.val < k → a ≠ fragAddr cta `diff_sq j.val) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero => intro _; exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < N := Nat.lt_of_succ_le hk
    let jFin : Fin N := ⟨k, hklt⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hxj : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (xs jFin))) := by
      apply eval_index1_fp32 fIter R hfl `x_frag (fragAddr cta `x_frag 0) N (.ident `j) jFin (xs jFin)
      · exact (lookup_cons_ne (by decide)).trans hxf
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `x_frag 0 with offset := (fragAddr cta `x_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun _ _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hxcell jFin
    have hmuE : Expr.eval fIter (.ident `mu) = .ok (.float .fp32 (some muVal)) :=
      eval_ident fIter `mu _ ((lookup_cons_ne (by decide)).trans hmu)
    have hdVal : Expr.eval fIter (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) =
        .ok (.float .fp32 (some (xs jFin - muVal))) :=
      eval_fp32_sub fIter R hfl _ _ _ _ hxj hmuE
    have hstep1 : Expr.step fIter (.assign (.variable `d) (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))) =
        .ok { fIter with names := (`d, .float .fp32 (some (xs jFin - muVal))) :: fIter.names } :=
      step_assign_var_fresh fIter `d _ _ hd_fresh ((lookup_cons_ne (by decide)).trans hd_none) hdVal
    let f2 : Expr.Frame := { fIter with names := (`d, .float .fp32 (some (xs jFin - muVal))) :: fIter.names }
    have hdE : Expr.eval f2 (.ident `d) = .ok (.float .fp32 (some (xs jFin - muVal))) :=
      eval_ident f2 `d _ rfl
    have hsq := eval_fp32_mul f2 R hfl _ _ _ _ hdE hdE
    have hstep2 := step_store_frag1_fp32 f2 R hfl cta `diff_sq N (.ident `j) _ jFin ((xs jFin - muVal) * (xs jFin - muVal))
      ((lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hds))
      (eval_ident f2 `j (.integer k) (lookup_cons_ne (by decide)))
      hsq
    refine ⟨σk.putCell (fragAddr cta `diff_sq k) (.of .fp32 (some ((xs jFin - muVal) * (xs jFin - muVal)))),
      ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_, _] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep1, f2, hstep2]
      rfl
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq; subst hjEq
        rw [putCell_cell_eq, pow_two]
      · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq)]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

private theorem welfordSerialLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (N : Nat) (f : Expr.Frame) (xs : Fin N → ℝ)
    (hfl : f.floats = some (.real R))
    (hdelta_fresh : `delta ∉ f.fixed) (hdelta_none : f.names.lookup `delta = none)
    (hdelta2_fresh : `delta2 ∉ f.fixed) (hdelta2_none : f.names.lookup `delta2 = none)
    (hxf : f.names.lookup `x_frag = some (.region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hcnt : f.names.lookup `cnt_f = some (.region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hmean : f.names.lookup `mean_f = some (.region { base := fragAddr cta `mean_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hm2 : f.names.lookup `m2_f = some (.region { base := fragAddr cta `m2_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hxcell : ∀ j : Fin N, f.memory.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)))
    (hcnt0 : f.memory.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some 0))
    (hmean0 : f.memory.cell (fragAddr cta `mean_f 0) = .of .fp32 (some 0))
    (hm20 : f.memory.cell (fragAddr cta `m2_f 0) = .of .fp32 (some 0)) :
    ∀ k (_hk : k ≤ N),
      ∃ σ',
        runLoopIters `i
          (execTileLangStmts R allocs cta [
            .assign (.index `cnt_f [.atIndex (.integer 0)])
              (.binary .add (.index `cnt_f [.atIndex (.integer 0)]) (.decimal "1.0")),
            .assign (.variable `delta)
              (.binary .sub (.index `x_frag [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
            .assign (.index `mean_f [.atIndex (.integer 0)])
              (.binary .add (.index `mean_f [.atIndex (.integer 0)])
                (.binary .div (.ident `delta) (.index `cnt_f [.atIndex (.integer 0)]))),
            .assign (.variable `delta2)
              (.binary .sub (.index `x_frag [.atIndex (.ident `i)]) (.index `mean_f [.atIndex (.integer 0)])),
            .assign (.index `m2_f [.atIndex (.integer 0)])
              (.binary .add (.index `m2_f [.atIndex (.integer 0)]) (.binary .mul (.ident `delta) (.ident `delta2)))
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        σ'.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some (k : ℝ)) ∧
        σ'.cell (fragAddr cta `mean_f 0) = .of .fp32 (some (prefixMean xs k)) ∧
        σ'.cell (fragAddr cta `m2_f 0) = .of .fp32 (some (prefixM2 xs k)) ∧
        (∀ a : Addr, a ≠ fragAddr cta `cnt_f 0 → a ≠ fragAddr cta `mean_f 0 → a ≠ fragAddr cta `m2_f 0 →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨f.memory, rfl, rfl, by simpa using hcnt0, by simpa [prefixMean_zero] using hmean0,
      by simpa [prefixM2_zero] using hm20, fun _ _ _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < N := Nat.lt_of_succ_le hk
    let iFin : Fin N := ⟨k, hklt⟩
    obtain ⟨σk, hrun, hnr, hck, hmk, hm2k, hfr⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`i, .integer k) :: f.names }
    -- Step 1: cnt_f[0] = cnt_f[0] + 1.0
    have hcnt_eval := eval_index1_fp32 fIter R hfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ (k : ℝ)
      ((lookup_cons_ne (by decide)).trans hcnt) (eval_int fIter 0 (by decide))
      (by change σk.cell { fragAddr cta `cnt_f 0 with offset := (fragAddr cta `cnt_f 0).offset + 0 } = _; rw [fragAddr_add]; exact hck)
    have hcnt_add := eval_fp32_add_real fIter R hfl _ _ (k : ℝ) 1 hcnt_eval (eval_dec_1_0 fIter R hfl)
    have hstep1 := step_store_frag1_fp32 fIter R hfl cta `cnt_f 1 (.integer 0) _ ⟨0, by decide⟩ ((k : ℝ) + 1)
      ((lookup_cons_ne (by decide)).trans hcnt) (eval_int fIter 0 (by decide)) hcnt_add
    let σ1 := σk.putCell (fragAddr cta `cnt_f 0) (.of .fp32 (some ((k : ℝ) + 1)))
    let f1 : Expr.Frame := { fIter with memory := σ1 }
    -- Step 2: delta = x_frag[i] - mean_f[0]
    have hxi1 : Expr.eval f1 (.index `x_frag [.atIndex (.ident `i)]) = .ok (.float .fp32 (some (xs iFin))) := by
      apply eval_index1_fp32 f1 R hfl `x_frag (fragAddr cta `x_frag 0) N (.ident `i) iFin (xs iFin)
      · exact (lookup_cons_ne (by decide)).trans hxf
      · exact eval_ident f1 `i (.integer k) rfl
      · change σ1.cell { fragAddr cta `x_frag 0 with offset := (fragAddr cta `x_frag 0).offset + iFin.val } = _
        rw [fragAddr_add, putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        rw [hfr _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)
          (fragAddr_ne_of_region DSL.atomicName_toString_ne)
          (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hxcell iFin
    have hm_eval1 : Expr.eval f1 (.index `mean_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some (prefixMean xs k))) := by
      apply eval_index1_fp32 f1 R hfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (prefixMean xs k)
      · exact (lookup_cons_ne (by decide)).trans hmean
      · exact eval_int f1 0 (by decide)
      · change σ1.cell { fragAddr cta `mean_f 0 with offset := (fragAddr cta `mean_f 0).offset + 0 } = _
        rw [fragAddr_add, putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hmk
    let δ := xs iFin - prefixMean xs k
    have hdelta_eval := eval_fp32_sub f1 R hfl _ _ _ _ hxi1 hm_eval1
    have hstep2 := step_assign_var_fresh f1 `delta _ δ hdelta_fresh
      ((lookup_cons_ne (by decide)).trans hdelta_none) hdelta_eval
    let f2 : Expr.Frame := { f1 with names := (`delta, .float .fp32 (some δ)) :: f1.names }
    -- Step 3: mean_f[0] = mean_f[0] + delta / cnt_f[0]
    have hm_eval2 : Expr.eval f2 (.index `mean_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some (prefixMean xs k))) := by
      apply eval_index1_fp32 f2 R hfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (prefixMean xs k)
      · exact (lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hmean)
      · exact eval_int f2 0 (by decide)
      · change σ1.cell { fragAddr cta `mean_f 0 with offset := (fragAddr cta `mean_f 0).offset + 0 } = _
        rw [fragAddr_add, putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hmk
    have hcnt_eval2 : Expr.eval f2 (.index `cnt_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some ((k : ℝ) + 1))) := by
      apply eval_index1_fp32 f2 R hfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ ((k : ℝ) + 1)
      · exact (lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hcnt)
      · exact eval_int f2 0 (by decide)
      · change σ1.cell { fragAddr cta `cnt_f 0 with offset := (fragAddr cta `cnt_f 0).offset + 0 } = _
        rw [fragAddr_add]
        exact putCell_cell_eq _ _ _
    have hdiv := eval_fp32_div f2 R hfl _ _ δ ((k : ℝ) + 1)
      (eval_ident f2 `delta _ rfl) hcnt_eval2
    have hmean_next := eval_fp32_add f2 R hfl _ _ (prefixMean xs k) (δ / ((k : ℝ) + 1)) hm_eval2 hdiv
    have hmean_eq : prefixMean xs k + δ / ((k : ℝ) + 1) = prefixMean xs (k + 1) :=
      (welford_step_mean xs hklt).symm
    rw [hmean_eq] at hmean_next
    have hstep3 := step_store_frag1_fp32 f2 R hfl cta `mean_f 1 (.integer 0) _ ⟨0, by decide⟩ (prefixMean xs (k + 1))
      ((lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hmean))
      (eval_int f2 0 (by decide)) hmean_next
    let σ2 := σ1.putCell (fragAddr cta `mean_f 0) (.of .fp32 (some (prefixMean xs (k + 1))))
    let f3 : Expr.Frame := { f2 with memory := σ2 }
    -- Step 4: delta2 = x_frag[i] - mean_f[0]
    have hxi3 : Expr.eval f3 (.index `x_frag [.atIndex (.ident `i)]) = .ok (.float .fp32 (some (xs iFin))) := by
      apply eval_index1_fp32 f3 R hfl `x_frag (fragAddr cta `x_frag 0) N (.ident `i) iFin (xs iFin)
      · exact (lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hxf)
      · exact eval_ident f3 `i (.integer k) (lookup_cons_ne (by decide))
      · change σ2.cell { fragAddr cta `x_frag 0 with offset := (fragAddr cta `x_frag 0).offset + iFin.val } = _
        rw [fragAddr_add,
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        rw [hfr _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)
          (fragAddr_ne_of_region DSL.atomicName_toString_ne)
          (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hxcell iFin
    have hm_eval3 : Expr.eval f3 (.index `mean_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some (prefixMean xs (k + 1)))) := by
      apply eval_index1_fp32 f3 R hfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (prefixMean xs (k + 1))
      · exact (lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hmean)
      · exact eval_int f3 0 (by decide)
      · change σ2.cell { fragAddr cta `mean_f 0 with offset := (fragAddr cta `mean_f 0).offset + 0 } = _
        rw [fragAddr_add]; exact putCell_cell_eq _ _ _
    let δ2 := xs iFin - prefixMean xs (k + 1)
    have hdelta2_eval := eval_fp32_sub f3 R hfl _ _ _ _ hxi3 hm_eval3
    have hstep4 := step_assign_var_fresh f3 `delta2 _ δ2 hdelta2_fresh
      ((lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hdelta2_none)) hdelta2_eval
    let f4 : Expr.Frame := { f3 with names := (`delta2, .float .fp32 (some δ2)) :: f3.names }
    -- Step 5: m2_f[0] = m2_f[0] + delta * delta2
    have hm2_eval4 : Expr.eval f4 (.index `m2_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some (prefixM2 xs k))) := by
      apply eval_index1_fp32 f4 R hfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ (prefixM2 xs k)
      · exact (lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hm2))
      · exact eval_int f4 0 (by decide)
      · change σ2.cell { fragAddr cta `m2_f 0 with offset := (fragAddr cta `m2_f 0).offset + 0 } = _
        rw [fragAddr_add,
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne),
            putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hm2k
    have hprod := eval_fp32_mul f4 R hfl _ _ δ δ2
      (eval_ident f4 `delta _ (lookup_cons_ne (by decide)))
      (eval_ident f4 `delta2 _ rfl)
    have hm2_next := eval_fp32_add f4 R hfl _ _ (prefixM2 xs k) (δ * δ2) hm2_eval4 hprod
    have hm2_eq : prefixM2 xs k + δ * δ2 = prefixM2 xs (k + 1) :=
      (welford_step_m2 xs hklt).symm
    rw [hm2_eq] at hm2_next
    have hstep5 := step_store_frag1_fp32 f4 R hfl cta `m2_f 1 (.integer 0) _ ⟨0, by decide⟩ (prefixM2 xs (k + 1))
      ((lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans ((lookup_cons_ne (by decide)).trans hm2)))
      (eval_int f4 0 (by decide)) hm2_next
    let σ3 := σ2.putCell (fragAddr cta `m2_f 0) (.of .fp32 (some (prefixM2 xs (k + 1))))
    refine ⟨σ3, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      have h1' : Expr.step fIter _ = .ok f1 := hstep1
      have h2' : Expr.step f1 _ = .ok f2 := hstep2
      have h3' : Expr.step f2 _ = .ok f3 := hstep3
      have h4' : Expr.step f3 _ = .ok f4 := hstep4
      have h5' : Expr.step f4 _ = .ok { f4 with memory := σ3 } := hstep5
      change (execTileLangStmts R allocs cta [_, _, _, _, _] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, h1', h2', h3', h4', h5']
    · simpa [σ3, σ2, σ1, DistState.putCell] using hnr
    · simp only [σ3, σ2, σ1, Nat.cast_succ]
      rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne),
          putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne),
          putCell_cell_eq]
    · simp only [σ3, σ2]
      rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_region DSL.atomicName_toString_ne),
          putCell_cell_eq]
    · exact putCell_cell_eq _ _ _
    · intro a ha1 ha2 ha3
      simp only [σ3, σ2, σ1]
      rw [putCell_cell_ne _ _ _ _ ha3, putCell_cell_ne _ _ _ _ ha2, putCell_cell_ne _ _ _ _ ha1]
      exact hfr a ha1 ha2 ha3

private theorem affineLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (M N S : Nat) (hNS : N ≤ S) (row : Fin M) (f : Expr.Frame)
    (xs gs bs : Fin N → ℝ) (muVal rstdVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hrow : f.names.lookup `row = some (.integer row.val))
    (hxf : f.names.lookup `x_frag = some (.region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hmu : f.names.lookup `mu = some (.float .fp32 (some muVal)))
    (hrstd : f.names.lookup `rstd = some (.float .fp32 (some rstdVal)))
    (hg : f.names.lookup `Gamma = some (.region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hb : f.names.lookup `Beta = some (.region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hy : f.names.lookup `Y = some (.region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 }))
    (hxcell : ∀ j : Fin N, f.memory.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)))
    (hgcell : ∀ j : Fin N, f.memory.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hbcell : ∀ j : Fin N, f.memory.cell (addr `Beta j.val) = .of .fp32 (some (bs j))) :
    ∀ k (_hk : k ≤ N),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
              (.binary .add
                (.binary .mul
                  (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
                  (.index `Gamma [.atIndex (.ident `j)]))
                (.index `Beta [.atIndex (.ident `j)]))
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin N, j.val < k →
          σ'.cell (addr `Y (row.val * S + j.val)) =
            Expr.storeCell R (.global 0) .bf16 .fp32 (some ((xs j - muVal) * rstdVal * gs j + bs j))) ∧
        (∀ a : Addr, (∀ j : Fin N, j.val < k → a ≠ addr `Y (row.val * S + j.val)) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero => intro _; exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < N := Nat.lt_of_succ_le hk
    let jFin : Fin N := ⟨k, hklt⟩
    let jS : Fin S := ⟨k, Nat.lt_of_lt_of_le hklt hNS⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hxj : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (xs jFin))) := by
      apply eval_index1_fp32 fIter R hfl `x_frag (fragAddr cta `x_frag 0) N (.ident `j) jFin (xs jFin)
      · exact (lookup_cons_ne (by decide)).trans hxf
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `x_frag 0 with offset := (fragAddr cta `x_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun _ _ => global_ne_frag.symm)]
        exact hxcell jFin
    have hgj : Expr.eval fIter (.index `Gamma [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (gs jFin))) := by
      apply eval_index1_fp32 fIter R hfl `Gamma (addr `Gamma 0) N (.ident `j) jFin (gs jFin)
      · exact (lookup_cons_ne (by decide)).trans hg
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { addr `Gamma 0 with offset := (addr `Gamma 0).offset + jFin.val } = _
        rw [addr_add, hframe _ (fun _ _ => addr_ne_of_region DSL.atomicName_toString_ne)]
        exact hgcell jFin
    have hbj : Expr.eval fIter (.index `Beta [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (bs jFin))) := by
      apply eval_index1_fp32 fIter R hfl `Beta (addr `Beta 0) N (.ident `j) jFin (bs jFin)
      · exact (lookup_cons_ne (by decide)).trans hb
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { addr `Beta 0 with offset := (addr `Beta 0).offset + jFin.val } = _
        rw [addr_add, hframe _ (fun _ _ => addr_ne_of_region DSL.atomicName_toString_ne)]
        exact hbcell jFin
    have hsub := eval_fp32_sub fIter R hfl _ _ _ _ hxj
      (eval_ident fIter `mu _ ((lookup_cons_ne (by decide)).trans hmu))
    have hmul1 := eval_fp32_mul fIter R hfl _ _ _ _ hsub
      (eval_ident fIter `rstd _ ((lookup_cons_ne (by decide)).trans hrstd))
    have hmul2 := eval_fp32_mul fIter R hfl _ _ _ _ hmul1 hgj
    have hadd := eval_fp32_add fIter R hfl _ _ _ _ hmul2 hbj
    have hstep := step_store_global2_bf16 fIter R hfl `Y M S (.ident `row) (.ident `j) _ row jS
      ((xs jFin - muVal) * rstdVal * gs jFin + bs jFin)
      ((lookup_cons_ne (by decide)).trans hy)
      (eval_ident fIter `row (.integer row.val) ((lookup_cons_ne (by decide)).trans hrow))
      (eval_ident fIter `j (.integer k) rfl)
      hadd
    refine ⟨σk.putCell (addr `Y (row.val * S + k))
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some ((xs jFin - muVal) * rstdVal * gs jFin + bs jFin))),
      ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep]
      rfl
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq; subst hjEq
        exact putCell_cell_eq _ _ _
      · rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega))]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

private theorem affineNoBetaLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (M N S : Nat) (hNS : N ≤ S) (row : Fin M) (f : Expr.Frame)
    (xs gs : Fin N → ℝ) (muVal rstdVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hrow : f.names.lookup `row = some (.integer row.val))
    (hxf : f.names.lookup `x_frag = some (.region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hmu : f.names.lookup `mu = some (.float .fp32 (some muVal)))
    (hrstd : f.names.lookup `rstd = some (.float .fp32 (some rstdVal)))
    (hg : f.names.lookup `Gamma = some (.region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }))
    (hy : f.names.lookup `Y = some (.region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 }))
    (hxcell : ∀ j : Fin N, f.memory.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)))
    (hgcell : ∀ j : Fin N, f.memory.cell (addr `Gamma j.val) = .of .fp32 (some (gs j))) :
    ∀ k (_hk : k ≤ N),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
              (.binary .mul
                (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
                (.index `Gamma [.atIndex (.ident `j)]))
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin N, j.val < k →
          σ'.cell (addr `Y (row.val * S + j.val)) =
            Expr.storeCell R (.global 0) .bf16 .fp32 (some ((xs j - muVal) * rstdVal * gs j))) ∧
        (∀ a : Addr, (∀ j : Fin N, j.val < k → a ≠ addr `Y (row.val * S + j.val)) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero => intro _; exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < N := Nat.lt_of_succ_le hk
    let jFin : Fin N := ⟨k, hklt⟩
    let jS : Fin S := ⟨k, Nat.lt_of_lt_of_le hklt hNS⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hxj : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (xs jFin))) := by
      apply eval_index1_fp32 fIter R hfl `x_frag (fragAddr cta `x_frag 0) N (.ident `j) jFin (xs jFin)
      · exact (lookup_cons_ne (by decide)).trans hxf
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `x_frag 0 with offset := (fragAddr cta `x_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun _ _ => global_ne_frag.symm)]
        exact hxcell jFin
    have hgj : Expr.eval fIter (.index `Gamma [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (gs jFin))) := by
      apply eval_index1_fp32 fIter R hfl `Gamma (addr `Gamma 0) N (.ident `j) jFin (gs jFin)
      · exact (lookup_cons_ne (by decide)).trans hg
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { addr `Gamma 0 with offset := (addr `Gamma 0).offset + jFin.val } = _
        rw [addr_add, hframe _ (fun _ _ => addr_ne_of_region DSL.atomicName_toString_ne)]
        exact hgcell jFin
    have hsub := eval_fp32_sub fIter R hfl _ _ _ _ hxj
      (eval_ident fIter `mu _ ((lookup_cons_ne (by decide)).trans hmu))
    have hmul1 := eval_fp32_mul fIter R hfl _ _ _ _ hsub
      (eval_ident fIter `rstd _ ((lookup_cons_ne (by decide)).trans hrstd))
    have hmul2 := eval_fp32_mul fIter R hfl _ _ _ _ hmul1 hgj
    have hstep := step_store_global2_bf16 fIter R hfl `Y M S (.ident `row) (.ident `j) _ row jS
      ((xs jFin - muVal) * rstdVal * gs jFin)
      ((lookup_cons_ne (by decide)).trans hy)
      (eval_ident fIter `row (.integer row.val) ((lookup_cons_ne (by decide)).trans hrow))
      (eval_ident fIter `j (.integer k) rfl)
      hmul2
    refine ⟨σk.putCell (addr `Y (row.val * S + k))
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some ((xs jFin - muVal) * rstdVal * gs jFin))),
      ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep]
      rfl
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq; subst hjEq
        exact putCell_cell_eq _ _ _
      · rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega))]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

/-! ## 5. Per-CTA and whole-grid correctness theorems -/

private theorem cta_prelude_setup (R : RoundingModel) (name : Name) (M N S : Nat)
    (body : List Statement) (allocs : List Allocation) (row : Fin M) (σ : DistState)
    (hacc : (mkLayerNormProgram name M N S body).accepted = Bool.true)
    (hallocs : (mkLayerNormProgram name M N S body).allocations = .ok allocs)
    (hrank : 0 < σ.numRanks) :
    execTileLangCta R (mkLayerNormProgram name M N S body) ⟨0, [row.val]⟩ σ =
      (execTileLangStmts R allocs ⟨0, [row.val]⟩ body
        ⟨σ,
          [(`row, .integer row.val),
           (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
           (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
           (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
           (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
           (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
          [`X, `Gamma, `Beta, `Eps, `Y, `row],
          some (.real R)⟩).map Expr.Frame.memory := by
  have hctx : (mkLayerNormProgram name M N S body).kernelContext =
      .ok ⟨[.integer M], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
  have hpre : Params.readPrelude {}
      [.annotate `X (.list [.integer M, .integer S]) (.ident `T.float32),
       .annotate `Gamma (.list [.integer N]) (.ident `T.float32),
       .annotate `Beta (.list [.integer N]) (.ident `T.float32),
       .annotate `Eps (.list [.integer 1]) (.ident `T.float32),
       .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer S]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`X, .list [.integer M, .integer S], .ident `T.float32),
                            (`Gamma, .list [.integer N], .ident `T.float32),
                            (`Beta, .list [.integer N], .ident `T.float32),
                            (`Eps, .list [.integer 1], .ident `T.float32)],
            created := [(`Y, .list [.integer M, .integer S], .ident `T.bfloat16)] } := rfl
  unfold execTileLangCta
  rw [hacc, hctx, hallocs]
  have hlkY : List.lookup `Y [(`Y, Value.list [Value.integer M, Value.integer S], Value.ident `T.bfloat16)] =
      some (Value.list [Value.integer M, Value.integer S], Value.ident `T.bfloat16) := rfl
  have hlkX : List.lookup `X [(`X, Value.list [Value.integer M, Value.integer S], Value.ident `T.float32),
      (`Gamma, Value.list [Value.integer N], Value.ident `T.float32),
      (`Beta, Value.list [Value.integer N], Value.ident `T.float32),
      (`Eps, Value.list [Value.integer 1], Value.ident `T.float32)] =
      some (Value.list [Value.integer M, Value.integer S], Value.ident `T.float32) := rfl
  have hlkG : List.lookup `Gamma [(`X, Value.list [Value.integer M, Value.integer S], Value.ident `T.float32),
      (`Gamma, Value.list [Value.integer N], Value.ident `T.float32),
      (`Beta, Value.list [Value.integer N], Value.ident `T.float32),
      (`Eps, Value.list [Value.integer 1], Value.ident `T.float32)] =
      some (Value.list [Value.integer N], Value.ident `T.float32) := rfl
  have hlkB : List.lookup `Beta [(`X, Value.list [Value.integer M, Value.integer S], Value.ident `T.float32),
      (`Gamma, Value.list [Value.integer N], Value.ident `T.float32),
      (`Beta, Value.list [Value.integer N], Value.ident `T.float32),
      (`Eps, Value.list [Value.integer 1], Value.ident `T.float32)] =
      some (Value.list [Value.integer N], Value.ident `T.float32) := rfl
  have hlkE : List.lookup `Eps [(`X, Value.list [Value.integer M, Value.integer S], Value.ident `T.float32),
      (`Gamma, Value.list [Value.integer N], Value.ident `T.float32),
      (`Beta, Value.list [Value.integer N], Value.ident `T.float32),
      (`Eps, Value.list [Value.integer 1], Value.ident `T.float32)] =
      some (Value.list [Value.integer 1], Value.ident `T.float32) := rfl
  simp only [mkLayerNormProgram, Params.preludeOf, hpre,
    List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    Bool.and_true, hrank, row.isLt, ↓reduceIte,
    List.mapM_cons, List.mapM_nil, hlkY, hlkX, hlkG, hlkB, hlkE, Option.isSome_some,
    mkRegion, Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.zip, List.zipWith, List.forIn_cons, List.forIn_nil, List.map,
    List.cons_append, List.nil_append,
    bind, pure, Except.bind, Except.pure, addr, beq_self_eq_true,
    if_pos (show ([`X, `Gamma, `Beta, `Eps, `Y, `row] : List Name).Nodup from by decide)]
  cases execTileLangStmts R allocs ⟨0, [row.val]⟩ body _ <;> rfl

private theorem exec_reduce_op (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (opName : Name) (args : List Argument) (call : TileOpCall) (σ' : DistState)
    (htop : (Statement.invoke opName args).tileOp = .ok call)
    (hne : (call.contract == `T.copy) = Bool.false)
    (hrun : TileOpCall.run Ops.reduceLibrary (.cta cta) f.names call f.memory = some σ') :
    execTileLangStmt R allocs cta f (.invoke opName args) = .ok { f with memory := σ' } := by
  simp only [execTileLangStmt, htop, hne, Bool.false_eq_true, ↓reduceIte,
    bind, Except.bind, pure, Except.pure, hrun]

private theorem exec_parallel_loop (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (v : Name) (n : Nat) (body : List Statement) (f f' : Expr.Frame)
    (hn : Expr.eval f (.integer n) = .ok (.integer n))
    (hrun : runLoopIters v (execTileLangStmts R allocs cta body) n f = .ok f') :
    execTileLangStmt R allocs cta f (.loop [v] `T.Parallel [.pos (.integer n)] body) = .ok f' := by
  have hlf : Statement.loopForm (.loop [v] `T.Parallel [.pos (.integer n)] body) =
      .ok { schedule := .parallel, ranges := [⟨v, .integer 0, .integer n, .integer 1⟩], body := body } := rfl
  simp only [execTileLangStmt, hlf, bind, Except.bind, hn, Int.toNat_natCast]
  exact hrun

private theorem exec_serial_loop (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (v : Name) (n : Nat) (body : List Statement) (f f' : Expr.Frame)
    (hn : Expr.eval f (.integer n) = .ok (.integer n))
    (hrun : runLoopIters v (execTileLangStmts R allocs cta body) n f = .ok f') :
    execTileLangStmt R allocs cta f (.loop [v] `T.Serial [.pos (.integer n)] body) = .ok f' := by
  have hlf : Statement.loopForm (.loop [v] `T.Serial [.pos (.integer n)] body) =
      .ok { schedule := .serial, ranges := [⟨v, .integer 0, .integer n, .integer 1⟩], body := body } := rfl
  simp only [execTileLangStmt, hlf, bind, Except.bind, hn, Int.toNat_natCast]
  exact hrun

private theorem exec_stmts_cons (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (s : Statement) (rest : List Statement) (f f' f'' : Expr.Frame)
    (h1 : execTileLangStmt R allocs cta f s = .ok f')
    (h2 : execTileLangStmts R allocs cta rest f' = .ok f'') :
    execTileLangStmts R allocs cta (s :: rest) f = .ok f'' := by
  simp [execTileLangStmts, h1, h2, bind, Except.bind]

/-- **Per-CTA correctness for `two_pass_layernorm`:** for every `RoundingModel R` with exact
FP32 representation of `N`, `0 < N < 2^31`, arbitrary row stride `S ≥ N`, arbitrary `eps : ℝ`,
and row `row : Fin M`, writes `layerNormSpec xs gs bs eps j` at BF16 `Y[row, j]` and preserves
all other global cells. -/
theorem two_pass_layernorm_cta (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (row : Fin M) (xs gs bs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', execTileLangCta R (twoPassLayerNormBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [twoPassLayerNormBound, cta_prelude_setup R `two_pass_layernorm M N S (twoPassLayerNormBody N) allocs row σ
    (twoPassLayerNormBound_accepted M N S) (twoPassLayerNormBound_allocations M N S) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`sum_sq, .region { base := fragAddr cta `sum_sq 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`diff_sq, .region { base := fragAddr cta `diff_sq 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`sum_x, .region { base := fragAddr cta `sum_x 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
     (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })]
  let fixed4 : List Name := [`sum_sq, `diff_sq, `sum_x, `x_frag, `X, `Gamma, `Beta, `Eps, `Y, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))] =
      .ok [.point (row.val : Int), .range (some 0) (some (N : Int))] := by
    have h0 := eval_int f4 0 (by decide)
    have hN' := eval_int f4 N hN31
    have hrow' := eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hN', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]) =
      .ok { base := addr `X (row.val * S), axes := [⟨N, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M N S hNS row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag N (row.val * S) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin N, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hsumx_run, hnr2, hsumx2, hfr2⟩ := reduceSum_frag1D_zero cta `x_frag `sum_x N hN names4 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f4 with memory := σ2 }
  have hmu_eval : Expr.eval f2 (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnMean xs))) := by
    simpa [lnMean] using eval_fp32_div_int f2 R rfl _ N hN31 _ hNExact
      (eval_index1_fp32 f2 R rfl `sum_x (fragAddr cta `sum_x 0) 1 (.integer 0) ⟨0, by decide⟩ _
        rfl (eval_int f2 0 (by decide)) (by simpa [f2, fragAddr] using hsumx2))
  have hmu_step : Expr.step f2 (.assign (.variable `mu)
      (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N))) =
      .ok { f2 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 } :=
    step_assign_var_fresh f2 `mu _ (lnMean xs) (by simp [f2, f4, fixed4]) rfl hmu_eval
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 }
  have hxf2 : ∀ j : Fin N, σ2.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j)
  obtain ⟨σ3, hdiff_run, hnr3, hdiff3, hfr3⟩ := diffSqLoop_run R allocs cta N f3 xs (lnMean xs) rfl
    (by simp [f3, f2, f4, fixed4]) rfl rfl rfl rfl hxf2 N (le_refl N)
  obtain ⟨σ4, hsumsq_run, hnr4, hsumsq4, hfr4⟩ := reduceSum_frag1D_zero cta `diff_sq `sum_sq N hN
    f3.names σ3 (fun j => (xs j - lnMean xs) ^ 2) rfl rfl (fun j => hdiff3 j j.isLt)
  let f5 : Expr.Frame := { f3 with memory := σ4 }
  have hvar_eval : Expr.eval f5 (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnVar xs))) := by
    simpa [lnVar, lnM2] using eval_fp32_div_int f5 R rfl _ N hN31 (lnM2 xs) hNExact
      (eval_index1_fp32 f5 R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0) ⟨0, by decide⟩ (lnM2 xs)
        rfl (eval_int f5 0 (by decide)) (by simpa [f5, fragAddr, lnM2] using hsumsq4))
  have hvar_step := step_assign_var_fresh f5 `var _ (lnVar xs) (by simp [f5, f3, f2, f4, fixed4]) rfl hvar_eval
  let f6 : Expr.Frame := { f5 with names := (`var, .float .fp32 (some (lnVar xs))) :: f5.names }
  have hglob4 : ∀ a : Addr, a.space = .global 0 → σ4.cell a = σ.cell a := by
    intro a hglob
    have hfg : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr4 a (hfg `sum_sq 0), hfr3 a (fun j _ => hfg `diff_sq j.val), hfr2 a (hfg `sum_x 0),
        hfr1 a (fun j => hfg `x_frag j.val)]
  have heps6 : Expr.eval f6 (.index `Eps [.atIndex (.integer 0)]) = .ok (.float .fp32 (some eps)) :=
    eval_index1_fp32 f6 R rfl `Eps (addr `Eps 0) 1 (.integer 0) ⟨0, by decide⟩ eps
      rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, addr] using (hglob4 (addr `Eps 0) rfl).trans heps)
  have hadd_eps := eval_fp32_add f6 R rfl _ _ (lnVar xs) eps (eval_ident f6 `var _ rfl) heps6
  have hpow := eval_fp32_pow_real f6 R rfl _ _ (lnVar xs + eps) (1 / 2) hadd_eps (eval_dec_0_5 f6 R rfl)
  change Expr.eval f6 _ = .ok (.float .fp32 (some ((lnVar xs + eps) ^ (1 / 2 : ℝ)))) at hpow
  rw [← Real.sqrt_eq_rpow] at hpow
  have hrstd_eval := eval_real_div_fp32 f6 R rfl _ _ 1 (Real.sqrt (lnVar xs + eps)) (eval_dec_1_0 f6 R rfl) hpow
  have hrstd_step := step_assign_var_fresh f6 `rstd _ (1 / Real.sqrt (lnVar xs + eps)) (by simp [f6, f5, f3, f2, f4, fixed4]) rfl hrstd_eval
  let f7 : Expr.Frame := { f6 with names := (`rstd, .float .fp32 (some (1 / Real.sqrt (lnVar xs + eps)))) :: f6.names }
  have hxf4 : ∀ j : Fin N, σ4.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fun _ _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf2 j))
  obtain ⟨σ5, haff_run, hnr5, haff5, hfr5⟩ := affineLoop_run R allocs cta M N S hNS row f7 xs gs bs
    (lnMean xs) (1 / Real.sqrt (lnVar xs + eps)) rfl rfl rfl rfl rfl rfl rfl rfl
    hxf4 (fun j => (hglob4 _ rfl).trans (hg j)) (fun j => (hglob4 _ rfl).trans (hb j)) N (le_refl N)
  have hN_eval3 : Expr.eval f3 (.integer N) = .ok (.integer N) := eval_int f3 N hN31
  have hN_eval7 : Expr.eval f7 (.integer N) = .ok (.integer N) := eval_int f7 N hN31
  have hstmt_run : execTileLangStmts R allocs cta (twoPassLayerNormBody N)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
         (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
        [`X, `Gamma, `Beta, `Eps, `Y, `row],
        some (.real R)⟩ = .ok { f7 with memory := σ5 } := by
    unfold twoPassLayerNormBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hsumx_run
    apply exec_stmts_cons _ _ _ _ _ _ f3 _
    · exact hmu_step
    apply exec_stmts_cons _ _ _ _ _ _ { f3 with memory := σ3 } _
    · exact exec_parallel_loop R allocs cta `j N _ f3 _ hN_eval3 hdiff_run
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact exec_reduce_op R allocs cta { f3 with memory := σ3 } _ _ _ _ rfl rfl hsumsq_run
    apply exec_stmts_cons _ _ _ _ _ _ f6 _
    · exact hvar_step
    apply exec_stmts_cons _ _ _ _ _ _ f7 _
    · exact hrstd_step
    apply exec_stmts_cons _ _ _ _ _ _ { f7 with memory := σ5 } _
    · exact exec_parallel_loop R allocs cta `j N _ f7 _ hN_eval7 haff_run
    rfl
  refine ⟨σ5, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))
  · intro j
    rw [haff5 j j.isLt, mul_one_div]
    rfl
  · intro a hglob hne
    rw [hfr5 a (fun j _ => hne j), hglob4 a hglob]

/-- **Per-CTA correctness for `fused_layernorm`** (Welford online `T.Serial(N)` with
loop-carried fragment buffers `cnt_f`, `mean_f`, `m2_f` + `T.Parallel(N)` affine output). -/
theorem fused_layernorm_cta (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (row : Fin M) (xs gs bs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', execTileLangCta R (fusedLayerNormBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`mean_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [fusedLayerNormBound, cta_prelude_setup R `fused_layernorm M N S (fusedLayerNormBody N) allocs row σ
    (fusedLayerNormBound_accepted M N S) (fusedLayerNormBound_allocations M N S) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`m2_f, .region { base := fragAddr cta `m2_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`mean_f, .region { base := fragAddr cta `mean_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
     (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })]
  let fixed4 : List Name := [`m2_f, `mean_f, `cnt_f, `x_frag, `X, `Gamma, `Beta, `Eps, `Y, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))] =
      .ok [.point (row.val : Int), .range (some 0) (some (N : Int))] := by
    have h0 := eval_int f4 0 (by decide)
    have hN' := eval_int f4 N hN31
    have hrow' := eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hN', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]) =
      .ok { base := addr `X (row.val * S), axes := [⟨N, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M N S hNS row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag N (row.val * S) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin N, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hcl_cnt, hnr2, hcnt2, hfr2⟩ := clear_frag1D cta `cnt_f names4 σ1 rfl
  obtain ⟨σ3, hcl_mean, hnr3, hmean3, hfr3⟩ := clear_frag1D cta `mean_f names4 σ2 rfl
  obtain ⟨σ4, hcl_m2, hnr4, hm24, hfr4⟩ := clear_frag1D cta `m2_f names4 σ3 rfl
  let fSer : Expr.Frame := { f4 with memory := σ4 }
  have hxf4 : ∀ j : Fin N, σ4.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
        ((hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j)))
  have hcnt4 : σ4.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some 0) :=
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans hcnt2)
  have hmean4 : σ4.cell (fragAddr cta `mean_f 0) = .of .fp32 (some 0) :=
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans hmean3
  obtain ⟨σ5, hser_run, hnr5, hcnt5, hmean5, hm25, hfr5⟩ := welfordSerialLoop_run R allocs cta N fSer xs rfl
    (by simp [fSer, f4, fixed4]) rfl (by simp [fSer, f4, fixed4]) rfl rfl rfl rfl rfl hxf4 hcnt4 hmean4 hm24 N (le_refl N)
  rw [prefixMean_full hN] at hmean5
  rw [prefixM2_full hN] at hm25
  let f5 : Expr.Frame := { f4 with memory := σ5 }
  have hmu_eval : Expr.eval f5 (.index `mean_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some (lnMean xs))) :=
    eval_index1_fp32 f5 R rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (lnMean xs)
      rfl (eval_int f5 0 (by decide)) (by simpa [f5, fragAddr] using hmean5)
  have hmu_step := step_assign_var_fresh f5 `mu _ (lnMean xs) (by simp [f5, f4, fixed4]) rfl hmu_eval
  let f6 : Expr.Frame := { f5 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 }
  have hvar_eval : Expr.eval f6 (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])) =
      .ok (.float .fp32 (some (lnVar xs))) := by
    apply eval_fp32_div f6 R rfl
    · exact eval_index1_fp32 f6 R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ (lnM2 xs)
        rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, fragAddr] using hm25)
    · exact eval_index1_fp32 f6 R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ (N : ℝ)
        rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, fragAddr] using hcnt5)
  have hvar_step := step_assign_var_fresh f6 `var _ (lnVar xs) (by simp [f6, f5, f4, fixed4]) rfl hvar_eval
  let f7 : Expr.Frame := { f6 with names := (`var, .float .fp32 (some (lnVar xs))) :: f6.names }
  have hglob5 : ∀ a : Addr, a.space = .global 0 → σ5.cell a = σ.cell a := by
    intro a hglob
    have hfg : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr5 a (hfg `cnt_f 0) (hfg `mean_f 0) (hfg `m2_f 0),
        hfr4 a (hfg `m2_f 0), hfr3 a (hfg `mean_f 0), hfr2 a (hfg `cnt_f 0),
        hfr1 a (fun j => hfg `x_frag j.val)]
  have heps7 : Expr.eval f7 (.index `Eps [.atIndex (.integer 0)]) = .ok (.float .fp32 (some eps)) :=
    eval_index1_fp32 f7 R rfl `Eps (addr `Eps 0) 1 (.integer 0) ⟨0, by decide⟩ eps
      rfl (eval_int f7 0 (by decide)) (by simpa [f7, f6, f5, addr] using (hglob5 (addr `Eps 0) rfl).trans heps)
  have hadd_eps := eval_fp32_add f7 R rfl _ _ (lnVar xs) eps (eval_ident f7 `var _ rfl) heps7
  have hpow := eval_fp32_pow_real f7 R rfl _ _ (lnVar xs + eps) (1 / 2) hadd_eps (eval_dec_0_5 f7 R rfl)
  change Expr.eval f7 _ = .ok (.float .fp32 (some ((lnVar xs + eps) ^ (1 / 2 : ℝ)))) at hpow
  rw [← Real.sqrt_eq_rpow] at hpow
  have hrstd_eval := eval_real_div_fp32 f7 R rfl _ _ 1 (Real.sqrt (lnVar xs + eps)) (eval_dec_1_0 f7 R rfl) hpow
  have hrstd_step := step_assign_var_fresh f7 `rstd _ (1 / Real.sqrt (lnVar xs + eps)) (by simp [f7, f6, f5, f4, fixed4]) rfl hrstd_eval
  let f8 : Expr.Frame := { f7 with names := (`rstd, .float .fp32 (some (1 / Real.sqrt (lnVar xs + eps)))) :: f7.names }
  have hxf5 : ∀ j : Fin N, σ5.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr5 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)
      (fragAddr_ne_of_region DSL.atomicName_toString_ne)
      (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf4 j)
  obtain ⟨σ6, haff_run, hnr6, haff6, hfr6⟩ := affineLoop_run R allocs cta M N S hNS row f8 xs gs bs
    (lnMean xs) (1 / Real.sqrt (lnVar xs + eps)) rfl rfl rfl rfl rfl rfl rfl rfl
    hxf5 (fun j => (hglob5 _ rfl).trans (hg j)) (fun j => (hglob5 _ rfl).trans (hb j)) N (le_refl N)
  have hN_evalSer : Expr.eval fSer (.integer N) = .ok (.integer N) := eval_int fSer N hN31
  have hN_eval8 : Expr.eval f8 (.integer N) = .ok (.integer N) := eval_int f8 N hN31
  have hstmt_run : execTileLangStmts R allocs cta (fusedLayerNormBody N)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
         (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
        [`X, `Gamma, `Beta, `Eps, `Y, `row],
        some (.real R)⟩ = .ok { f8 with memory := σ6 } := by
    unfold fusedLayerNormBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ2 } _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hcl_cnt
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ3 } _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ2 } _ _ _ _ rfl rfl hcl_mean
    apply exec_stmts_cons _ _ _ _ _ _ fSer _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ3 } _ _ _ _ rfl rfl hcl_m2
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact exec_serial_loop R allocs cta `i N _ fSer _ hN_evalSer hser_run
    apply exec_stmts_cons _ _ _ _ _ _ f6 _
    · exact hmu_step
    apply exec_stmts_cons _ _ _ _ _ _ f7 _
    · exact hvar_step
    apply exec_stmts_cons _ _ _ _ _ _ f8 _
    · exact hrstd_step
    apply exec_stmts_cons _ _ _ _ _ _ { f8 with memory := σ6 } _
    · exact exec_parallel_loop R allocs cta `j N _ f8 _ hN_eval8 haff_run
    rfl
  refine ⟨σ6, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr6.trans (hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1))))
  · intro j
    rw [haff6 j j.isLt, mul_one_div]
    rfl
  · intro a hglob hne
    rw [hfr6 a (fun j _ => hne j), hglob5 a hglob]

/-- Generic multi-CTA covering-schedule lifting theorem for LayerNorm kernels. -/
private theorem grid_of_cta {M N S : Nat} (hNS : N ≤ S) (R : RoundingModel) (p : Program)
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (spec : (Fin N → ℝ) → Fin N → ℝ)
    (hcta : ∀ (row : Fin M) (σ : DistState),
      0 < σ.numRanks →
      (∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (rows row j))) →
      (∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j))) →
      (∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j))) →
      σ.cell (addr `Eps 0) = .of .fp32 (some eps) →
      ∃ σ', execTileLangCta R p ⟨0, [row.val]⟩ σ = .ok σ' ∧
        σ'.numRanks = σ.numRanks ∧
        (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
          Expr.storeCell R (.global 0) .bf16 .fp32 (some (spec (rows row) j))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a)) :
    ∀ (sched : List (Fin M)) (_hnd : sched.Nodup) (σ : DistState),
      0 < σ.numRanks →
      (∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j))) →
      (∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j))) →
      (∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j))) →
      σ.cell (addr `Eps 0) = .of .fp32 (some eps) →
      ∃ σ', runSchedule R p sched σ = .ok σ' ∧
        σ'.numRanks = σ.numRanks ∧
        (∀ r ∈ sched, ∀ j : Fin N, σ'.cell (addr `Y (r.val * S + j.val)) =
          Expr.storeCell R (.global 0) .bf16 .fp32 (some (spec (rows r) j))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ r ∈ sched, ∀ j : Fin N, a ≠ addr `Y (r.val * S + j.val)) →
          σ'.cell a = σ.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro _ σ _ _ _ _ _
    exact ⟨σ, rfl, rfl, (fun _ hr => by cases hr), (fun _ _ _ => rfl)⟩
  | cons r rest ih =>
    intro hnd σ hrank hx hg hb heps
    rw [List.nodup_cons] at hnd
    obtain ⟨hrnot, hndRest⟩ := hnd
    obtain ⟨σ1, hrun1, hnr1, hout1, hfr1⟩ := hcta r σ hrank (hx r) hg hb heps
    have hx1 : ∀ (r' : Fin M) (j : Fin N), σ1.cell (addr `X (r'.val * S + j.val)) = .of .fp32 (some (rows r' j)) :=
      fun r' j => (hfr1 _ rfl (fun _ => addr_ne_of_region DSL.atomicName_toString_ne)).trans (hx r' j)
    have hg1 : ∀ j : Fin N, σ1.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)) :=
      fun j => (hfr1 _ rfl (fun _ => addr_ne_of_region DSL.atomicName_toString_ne)).trans (hg j)
    have hb1 : ∀ j : Fin N, σ1.cell (addr `Beta j.val) = .of .fp32 (some (bs j)) :=
      fun j => (hfr1 _ rfl (fun _ => addr_ne_of_region DSL.atomicName_toString_ne)).trans (hb j)
    have heps1 : σ1.cell (addr `Eps 0) = .of .fp32 (some eps) :=
      (hfr1 _ rfl (fun _ => addr_ne_of_region DSL.atomicName_toString_ne)).trans heps
    obtain ⟨σ2, hrun2, hnr2, hout2, hfr2⟩ := ih hndRest σ1 (hnr1.symm ▸ hrank) hx1 hg1 hb1 heps1
    refine ⟨σ2, by simp [runSchedule, hrun1, hrun2, bind, Except.bind], hnr2.trans hnr1, ?_, ?_⟩
    · intro r' hr' j
      rcases List.mem_cons.mp hr' with rfl | hmem
      · rw [hfr2 _ rfl (fun r'' hr'' j'' => addr_ne_of_offset (rowCol_ne_stride hNS (fun h => by subst h; exact hrnot hr'')))]
        exact hout1 j
      · exact hout2 r' hmem j
    · intro a hglob hne
      rw [hfr2 a hglob (fun r'' hr'' j'' => hne r'' (List.mem_cons_of_mem r hr'') j'')]
      exact hfr1 a hglob (fun j'' => hne r List.mem_cons_self j'')

/-- **Whole-grid correctness for `two_pass_layernorm`** over any `Nodup` covering schedule. -/
theorem two_pass_layernorm_grid (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (sched : List (Fin M)) (hnd : sched.Nodup) (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', runSchedule R (twoPassLayerNormBound M N S) sched σ = .ok σ' ∧
      (∀ (r : Fin M) (j : Fin N), σ'.cell (addr `Y (r.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec (rows r) gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ (r : Fin M) (j : Fin N), a ≠ addr `Y (r.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  obtain ⟨σ', hrun, _, hout, hfr⟩ := grid_of_cta hNS R (twoPassLayerNormBound M N S) rows gs bs eps
    (fun xs => layerNormSpec xs gs bs eps)
    (fun r σ0 hr0 hx0 hg0 hb0 he0 => two_pass_layernorm_cta R M N S hN hN31 hNS hNExact r (rows r) gs bs eps σ0 hr0 hx0 hg0 hb0 he0)
    sched hnd σ hrank hx hg hb heps
  exact ⟨σ', hrun, fun r j => hout r (hcov r) j, fun a hglob hne => hfr a hglob (fun r _ j => hne r j)⟩

/-- **Whole-grid correctness for `fused_layernorm`** over any `Nodup` covering schedule. -/
theorem fused_layernorm_grid (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (sched : List (Fin M)) (hnd : sched.Nodup) (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', runSchedule R (fusedLayerNormBound M N S) sched σ = .ok σ' ∧
      (∀ (r : Fin M) (j : Fin N), σ'.cell (addr `Y (r.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec (rows r) gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ (r : Fin M) (j : Fin N), a ≠ addr `Y (r.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  obtain ⟨σ', hrun, _, hout, hfr⟩ := grid_of_cta hNS R (fusedLayerNormBound M N S) rows gs bs eps
    (fun xs => layerNormSpec xs gs bs eps)
    (fun r σ0 hr0 hx0 hg0 hb0 he0 => fused_layernorm_cta R M N S hN hN31 hNS r (rows r) gs bs eps σ0 hr0 hx0 hg0 hb0 he0)
    sched hnd σ hrank hx hg hb heps
  exact ⟨σ', hrun, fun r j => hout r (hcov r) j, fun a hglob hne => hfr a hglob (fun r _ j => hne r j)⟩

/-- **Cell-for-cell agreement between `two_pass_layernorm` and `fused_layernorm`** over `ℝ`
for every `RoundingModel R` with exact FP32 representation of `N` and arbitrary covering schedule. -/
theorem two_pass_eq_fused_grid (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (sched : List (Fin M)) (hnd : sched.Nodup) (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σT σF,
      runSchedule R (twoPassLayerNormBound M N S) sched σ = .ok σT ∧
      runSchedule R (fusedLayerNormBound M N S) sched σ = .ok σF ∧
      ∀ a : Addr, a.space = .global 0 → σT.cell a = σF.cell a := by
  obtain ⟨σT, hrT, hoT, hfT⟩ := two_pass_layernorm_grid R M N S hN hN31 hNS hNExact rows gs bs eps sched hnd hcov σ hrank hx hg hb heps
  obtain ⟨σF, hrF, hoF, hfF⟩ := fused_layernorm_grid R M N S hN hN31 hNS rows gs bs eps sched hnd hcov σ hrank hx hg hb heps
  refine ⟨σT, σF, hrT, hrF, fun a hglob => ?_⟩
  by_cases h : ∃ r : Fin M, ∃ j : Fin N, a = addr `Y (r.val * S + j.val)
  · rcases h with ⟨r, j, rfl⟩
    rw [hoT r j, hoF r j]
  · push Not at h
    rw [hfT a hglob h, hfF a hglob h]

/-! ## 6. Signed A5.7 `T.Parallel` permutation / thread-assignment invariance -/

def affineContract (R : RoundingModel) (cta : Cta) (row S N : Nat)
    (muVal rstdVal : ℝ) (j : Fin N) : Ops.Contract :=
  Ops.writeContract (.cta cta) (cta.rank = 0)
    {fragAddr cta `x_frag j.val, addr `Gamma j.val, addr `Beta j.val}
    {addr `Y (row * S + j.val)}
    (fun f _ =>
      let xv := Ops.readFloat .fp32 (f (fragAddr cta `x_frag j.val))
      let gv := Ops.readFloat .fp32 (f (addr `Gamma j.val))
      let bv := Ops.readFloat .fp32 (f (addr `Beta j.val))
      let yv := WithBot.realAdd
        (WithBot.realMul (WithBot.realMul (WithBot.realSub xv (some muVal)) (some rstdVal)) gv) bv
      Expr.storeCell R (.global 0) .bf16 .fp32 yv)

def affineIterSeg (R : RoundingModel) (cta : Cta) (row S N : Nat)
    (muVal rstdVal : ℝ) (j : Fin N) : Segment :=
  (affineContract R cta row S N muVal rstdVal j).segment

private theorem affineIterSeg_keepsLocal (R : RoundingModel) (cta : Cta) (row S N : Nat)
    (muVal rstdVal : ℝ) (j : Fin N) :
    Parallel.KeepsLocal (affineIterSeg R cta row S N muVal rstdVal j) := by
  intro σ σ' h
  obtain ⟨-, hσ'⟩ := Ops.writeContract_run h
  rw [hσ']; rfl

private theorem affineIterSeg_sound (R : RoundingModel) (cta : Cta) (row S N : Nat)
    (muVal rstdVal : ℝ) (j : Fin N) :
    (affineIterSeg R cta row S N muVal rstdVal j).FootprintSound := by
  refine Ops.writeContract_sound (fun hrk => ⟨⟨cta, rfl⟩, fun p hp => ?_⟩) ?_
  · have hp' : p = addr `Y (row * S + j.val) := by simpa using hp
    subst hp'
    rw [ViewName.visible_iff_accessible]
    simp [addr, Accessible, hrk]
  · intro f₁ f₂ hag _ _
    have hx : f₁ (fragAddr cta `x_frag j.val) = f₂ (fragAddr cta `x_frag j.val) := hag _ (by simp)
    have hg : f₁ (addr `Gamma j.val) = f₂ (addr `Gamma j.val) := hag _ (by simp)
    have hb : f₁ (addr `Beta j.val) = f₂ (addr `Beta j.val) := hag _ (by simp)
    simp [hx, hg, hb]

/-- **Signed A5.7 `Parallel.runAll_perm`** for the `T.Parallel(N)` affine BF16 output loop. -/
theorem affine_parallel_perm (R : RoundingModel) (cta : Cta) (row S N : Nat)
    (muVal rstdVal : ℝ) (perm : List (Fin N)) (hperm : perm.Perm (List.finRange N)) (σ : DistState) :
    Parallel.runAll (perm.map (affineIterSeg R cta row S N muVal rstdVal)) σ =
      Parallel.runAll ((List.finRange N).map (affineIterSeg R cta row S N muVal rstdVal)) σ := by
  have hob : Parallel.Obligation (affineIterSeg R cta row S N muVal rstdVal) (List.finRange N) σ := by
    refine ⟨List.nodup_finRange N, fun i _ => affineIterSeg_sound R cta row S N muVal rstdVal i, ?_, ?_⟩
    · intro i _ j _ hij
      rw [Set.disjoint_left]
      intro a hai haj
      have hai' : a = addr `Y (row * S + i.val) := by
        simpa [affineIterSeg, affineContract, Ops.Contract.segment, Ops.writeContract] using hai
      subst hai'
      simp only [affineIterSeg, affineContract, Ops.Contract.segment, Ops.writeContract,
        Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at haj
      rcases haj with (h1 | h2 | h3) | h4
      · exact global_ne_frag h1
      · exact addr_ne_of_region (DSL.atomicName_toString_ne : (`Y).toString ≠ (`Gamma).toString) h2
      · exact addr_ne_of_region (DSL.atomicName_toString_ne : (`Y).toString ≠ (`Beta).toString) h3
      · have hoff := congrArg Addr.offset h4
        simp only [addr] at hoff
        exact hij (Fin.ext (by omega))
    · intro i _ j _ _
      exact Or.inr ⟨affineIterSeg_keepsLocal R cta row S N muVal rstdVal i,
        affineIterSeg_keepsLocal R cta row S N muVal rstdVal j⟩
  exact Parallel.runAll_perm hob hperm

/-! ## 7. AST-driven negative control (`layernorm_no_beta`) -/

/-- Exact execution of negative control `layernorm_no_beta`: omits `+ Beta[j]`. -/
theorem layernorm_no_beta_cta (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (row : Fin M) (xs gs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', execTileLangCta R (layerNormNoBetaBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32
          (some ((xs j - lnMean xs) / Real.sqrt (lnVar xs + eps) * gs j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [layerNormNoBetaBound, cta_prelude_setup R `layernorm_no_beta M N S (layerNormNoBetaBody N) allocs row σ
    (layerNormNoBetaBound_accepted M N S) (layerNormNoBetaBound_allocations M N S) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`sum_sq, .region { base := fragAddr cta `sum_sq 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`diff_sq, .region { base := fragAddr cta `diff_sq 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`sum_x, .region { base := fragAddr cta `sum_x 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
     (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })]
  let fixed4 : List Name := [`sum_sq, `diff_sq, `sum_x, `x_frag, `X, `Gamma, `Beta, `Eps, `Y, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))] =
      .ok [.point (row.val : Int), .range (some 0) (some (N : Int))] := by
    have h0 := eval_int f4 0 (by decide)
    have hN' := eval_int f4 N hN31
    have hrow' := eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hN', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]) =
      .ok { base := addr `X (row.val * S), axes := [⟨N, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M N S hNS row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag N (row.val * S) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin N, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hsumx_run, hnr2, hsumx2, hfr2⟩ := reduceSum_frag1D_zero cta `x_frag `sum_x N hN names4 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f4 with memory := σ2 }
  have hmu_eval : Expr.eval f2 (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnMean xs))) := by
    simpa [lnMean] using eval_fp32_div_int f2 R rfl _ N hN31 _ hNExact
      (eval_index1_fp32 f2 R rfl `sum_x (fragAddr cta `sum_x 0) 1 (.integer 0) ⟨0, by decide⟩ _
        rfl (eval_int f2 0 (by decide)) (by simpa [f2, fragAddr] using hsumx2))
  have hmu_step := step_assign_var_fresh f2 `mu _ (lnMean xs) (by simp [f2, f4, fixed4]) rfl hmu_eval
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 }
  have hxf2 : ∀ j : Fin N, σ2.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j)
  obtain ⟨σ3, hdiff_run, hnr3, hdiff3, hfr3⟩ := diffSqLoop_run R allocs cta N f3 xs (lnMean xs) rfl
    (by simp [f3, f2, f4, fixed4]) rfl rfl rfl rfl hxf2 N (le_refl N)
  obtain ⟨σ4, hsumsq_run, hnr4, hsumsq4, hfr4⟩ := reduceSum_frag1D_zero cta `diff_sq `sum_sq N hN
    f3.names σ3 (fun j => (xs j - lnMean xs) ^ 2) rfl rfl (fun j => hdiff3 j j.isLt)
  let f5 : Expr.Frame := { f3 with memory := σ4 }
  have hvar_eval : Expr.eval f5 (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnVar xs))) := by
    simpa [lnVar, lnM2] using eval_fp32_div_int f5 R rfl _ N hN31 (lnM2 xs) hNExact
      (eval_index1_fp32 f5 R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0) ⟨0, by decide⟩ (lnM2 xs)
        rfl (eval_int f5 0 (by decide)) (by simpa [f5, fragAddr, lnM2] using hsumsq4))
  have hvar_step := step_assign_var_fresh f5 `var _ (lnVar xs) (by simp [f5, f3, f2, f4, fixed4]) rfl hvar_eval
  let f6 : Expr.Frame := { f5 with names := (`var, .float .fp32 (some (lnVar xs))) :: f5.names }
  have hglob4 : ∀ a : Addr, a.space = .global 0 → σ4.cell a = σ.cell a := by
    intro a hglob
    have hfg : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr4 a (hfg `sum_sq 0), hfr3 a (fun j _ => hfg `diff_sq j.val), hfr2 a (hfg `sum_x 0),
        hfr1 a (fun j => hfg `x_frag j.val)]
  have heps6 : Expr.eval f6 (.index `Eps [.atIndex (.integer 0)]) = .ok (.float .fp32 (some eps)) :=
    eval_index1_fp32 f6 R rfl `Eps (addr `Eps 0) 1 (.integer 0) ⟨0, by decide⟩ eps
      rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, addr] using (hglob4 (addr `Eps 0) rfl).trans heps)
  have hadd_eps := eval_fp32_add f6 R rfl _ _ (lnVar xs) eps (eval_ident f6 `var _ rfl) heps6
  have hpow := eval_fp32_pow_real f6 R rfl _ _ (lnVar xs + eps) (1 / 2) hadd_eps (eval_dec_0_5 f6 R rfl)
  change Expr.eval f6 _ = .ok (.float .fp32 (some ((lnVar xs + eps) ^ (1 / 2 : ℝ)))) at hpow
  rw [← Real.sqrt_eq_rpow] at hpow
  have hrstd_eval := eval_real_div_fp32 f6 R rfl _ _ 1 (Real.sqrt (lnVar xs + eps)) (eval_dec_1_0 f6 R rfl) hpow
  have hrstd_step := step_assign_var_fresh f6 `rstd _ (1 / Real.sqrt (lnVar xs + eps)) (by simp [f6, f5, f3, f2, f4, fixed4]) rfl hrstd_eval
  let f7 : Expr.Frame := { f6 with names := (`rstd, .float .fp32 (some (1 / Real.sqrt (lnVar xs + eps)))) :: f6.names }
  have hxf4 : ∀ j : Fin N, σ4.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fun _ _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf2 j))
  obtain ⟨σ5, haff_run, hnr5, haff5, hfr5⟩ := affineNoBetaLoop_run R allocs cta M N S hNS row f7 xs gs
    (lnMean xs) (1 / Real.sqrt (lnVar xs + eps)) rfl rfl rfl rfl rfl rfl rfl
    hxf4 (fun j => (hglob4 _ rfl).trans (hg j)) N (le_refl N)
  have hN_eval3 : Expr.eval f3 (.integer N) = .ok (.integer N) := eval_int f3 N hN31
  have hN_eval7 : Expr.eval f7 (.integer N) = .ok (.integer N) := eval_int f7 N hN31
  have hstmt_run : execTileLangStmts R allocs cta (layerNormNoBetaBody N)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
         (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
        [`X, `Gamma, `Beta, `Eps, `Y, `row],
        some (.real R)⟩ = .ok { f7 with memory := σ5 } := by
    unfold layerNormNoBetaBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hsumx_run
    apply exec_stmts_cons _ _ _ _ _ _ f3 _
    · exact hmu_step
    apply exec_stmts_cons _ _ _ _ _ _ { f3 with memory := σ3 } _
    · exact exec_parallel_loop R allocs cta `j N _ f3 _ hN_eval3 hdiff_run
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact exec_reduce_op R allocs cta { f3 with memory := σ3 } _ _ _ _ rfl rfl hsumsq_run
    apply exec_stmts_cons _ _ _ _ _ _ f6 _
    · exact hvar_step
    apply exec_stmts_cons _ _ _ _ _ _ f7 _
    · exact hrstd_step
    apply exec_stmts_cons _ _ _ _ _ _ { f7 with memory := σ5 } _
    · exact exec_parallel_loop R allocs cta `j N _ f7 _ hN_eval7 haff_run
    rfl
  refine ⟨σ5, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))
  · intro j
    rw [haff5 j j.isLt, mul_one_div]
  · intro a hglob hne
    rw [hfr5 a (fun j _ => hne j), hglob4 a hglob]

/-- **Negative-control failure theorem:** for every lane `j` with `bs j ≠ 0`,
`layernorm_no_beta` strictly fails `layerNormSpec`. -/
theorem layernorm_no_beta_fails_spec (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (row : Fin M) (xs gs bs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps))
    (j : Fin N) (hbne : bs j ≠ 0) :
    ∃ σ', execTileLangCta .triv (layerNormNoBetaBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.cell (addr `Y (row.val * S + j.val)) ≠
        Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j)) := by
  obtain ⟨σ', hrun, _, hout, _⟩ := layernorm_no_beta_cta .triv M N S hN hN31 hNS rfl row xs gs eps σ hrank hx hg heps
  refine ⟨σ', hrun, fun heq => ?_⟩
  rw [hout j] at heq
  have hval : (xs j - lnMean xs) / Real.sqrt (lnVar xs + eps) * gs j = layerNormSpec xs gs bs eps j := by
    have h0 := congrArg (Ops.readFloat .bf16) heq
    have hread : ∀ r : ℝ, Ops.readFloat .bf16 (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some r)) = some r :=
      fun _ => rfl
    rw [hread, hread] at h0
    exact Option.some.inj h0
  simp only [layerNormSpec] at hval
  exact hbne (by linarith)

/-! ## 8. `T.rsqrt` restatement (#2782)

The kernels of `Kernels.lean` section 4 write `rstd = T.rsqrt(var + Eps[0])`, which pinned
TileLang compiles (GPU batch `tilelang-l71-fused-layernorm-002`), instead of the
`1.0 / ((var + Eps[0]) ** 0.5)` that it rejects (`-001`, #2710). Each theorem below is the
statement of the theorem it names with the kernel replaced; the `** 0.5` theorems above are
kept. `T.rsqrt` is `1 / x ** 0.5` on the real layer (`Expr.eval`), so on a finite operand it
is `1 / √x`, the value of Triton's `tl.rsqrt` (`WithBot.realRsqrt`). -/

private theorem ofSci_1 : (OfScientific.ofScientific 1 Bool.false 0 : ℝ) = 1 := by norm_num

/-- `T.rsqrt` of a finite `float32` operand is `1 / √a` (#2782). -/
private theorem eval_fp32_rsqrt (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a))) :
    Expr.eval f (.call `T.rsqrt [.pos x]) = .ok (.float .fp32 (some (1 / Real.sqrt a))) := by
  have hval : (Expr.Floats.real R).div (some ((Expr.Floats.real R).ofScientific 1 Bool.false 0))
      ((Expr.Floats.real R).pow (some a) (some ((Expr.Floats.real R).ofScientific 5 Bool.true 1))) =
      some (1 / Real.sqrt a) := by
    change WithBot.realDiv (some (OfScientific.ofScientific 1 Bool.false 0 : ℝ))
      (WithBot.realPow (some a) (some (OfScientific.ofScientific 5 Bool.true 1 : ℝ))) = _
    rw [ofSci_1, ofSci_0_5, Real.sqrt_eq_rpow]
    simp [WithBot.realDiv, WithBot.realPow]
  rw [← hval]
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hx; subst hfl
  rw [Expr.eval, hx]
  with_unfolding_all rfl

/-- `T.rsqrt` form of `two_pass_layernorm_cta` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem two_pass_layernorm_rsqrt_cta (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (row : Fin M) (xs gs bs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', execTileLangCta R (twoPassLayerNormRsqrtBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [twoPassLayerNormRsqrtBound, cta_prelude_setup R `two_pass_layernorm M N S (twoPassLayerNormRsqrtBody N) allocs row σ
    (twoPassLayerNormRsqrtBound_accepted M N S) (twoPassLayerNormRsqrtBound_allocations M N S) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`sum_sq, .region { base := fragAddr cta `sum_sq 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`diff_sq, .region { base := fragAddr cta `diff_sq 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`sum_x, .region { base := fragAddr cta `sum_x 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
     (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })]
  let fixed4 : List Name := [`sum_sq, `diff_sq, `sum_x, `x_frag, `X, `Gamma, `Beta, `Eps, `Y, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))] =
      .ok [.point (row.val : Int), .range (some 0) (some (N : Int))] := by
    have h0 := eval_int f4 0 (by decide)
    have hN' := eval_int f4 N hN31
    have hrow' := eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hN', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]) =
      .ok { base := addr `X (row.val * S), axes := [⟨N, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M N S hNS row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag N (row.val * S) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin N, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hsumx_run, hnr2, hsumx2, hfr2⟩ := reduceSum_frag1D_zero cta `x_frag `sum_x N hN names4 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f4 with memory := σ2 }
  have hmu_eval : Expr.eval f2 (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnMean xs))) := by
    simpa [lnMean] using eval_fp32_div_int f2 R rfl _ N hN31 _ hNExact
      (eval_index1_fp32 f2 R rfl `sum_x (fragAddr cta `sum_x 0) 1 (.integer 0) ⟨0, by decide⟩ _
        rfl (eval_int f2 0 (by decide)) (by simpa [f2, fragAddr] using hsumx2))
  have hmu_step : Expr.step f2 (.assign (.variable `mu)
      (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N))) =
      .ok { f2 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 } :=
    step_assign_var_fresh f2 `mu _ (lnMean xs) (by simp [f2, f4, fixed4]) rfl hmu_eval
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 }
  have hxf2 : ∀ j : Fin N, σ2.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j)
  obtain ⟨σ3, hdiff_run, hnr3, hdiff3, hfr3⟩ := diffSqLoop_run R allocs cta N f3 xs (lnMean xs) rfl
    (by simp [f3, f2, f4, fixed4]) rfl rfl rfl rfl hxf2 N (le_refl N)
  obtain ⟨σ4, hsumsq_run, hnr4, hsumsq4, hfr4⟩ := reduceSum_frag1D_zero cta `diff_sq `sum_sq N hN
    f3.names σ3 (fun j => (xs j - lnMean xs) ^ 2) rfl rfl (fun j => hdiff3 j j.isLt)
  let f5 : Expr.Frame := { f3 with memory := σ4 }
  have hvar_eval : Expr.eval f5 (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnVar xs))) := by
    simpa [lnVar, lnM2] using eval_fp32_div_int f5 R rfl _ N hN31 (lnM2 xs) hNExact
      (eval_index1_fp32 f5 R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0) ⟨0, by decide⟩ (lnM2 xs)
        rfl (eval_int f5 0 (by decide)) (by simpa [f5, fragAddr, lnM2] using hsumsq4))
  have hvar_step := step_assign_var_fresh f5 `var _ (lnVar xs) (by simp [f5, f3, f2, f4, fixed4]) rfl hvar_eval
  let f6 : Expr.Frame := { f5 with names := (`var, .float .fp32 (some (lnVar xs))) :: f5.names }
  have hglob4 : ∀ a : Addr, a.space = .global 0 → σ4.cell a = σ.cell a := by
    intro a hglob
    have hfg : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr4 a (hfg `sum_sq 0), hfr3 a (fun j _ => hfg `diff_sq j.val), hfr2 a (hfg `sum_x 0),
        hfr1 a (fun j => hfg `x_frag j.val)]
  have heps6 : Expr.eval f6 (.index `Eps [.atIndex (.integer 0)]) = .ok (.float .fp32 (some eps)) :=
    eval_index1_fp32 f6 R rfl `Eps (addr `Eps 0) 1 (.integer 0) ⟨0, by decide⟩ eps
      rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, addr] using (hglob4 (addr `Eps 0) rfl).trans heps)
  have hadd_eps := eval_fp32_add f6 R rfl _ _ (lnVar xs) eps (eval_ident f6 `var _ rfl) heps6
  have hrstd_eval := eval_fp32_rsqrt f6 R rfl _ (lnVar xs + eps) hadd_eps
  have hrstd_step := step_assign_var_fresh f6 `rstd _ (1 / Real.sqrt (lnVar xs + eps)) (by simp [f6, f5, f3, f2, f4, fixed4]) rfl hrstd_eval
  let f7 : Expr.Frame := { f6 with names := (`rstd, .float .fp32 (some (1 / Real.sqrt (lnVar xs + eps)))) :: f6.names }
  have hxf4 : ∀ j : Fin N, σ4.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fun _ _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf2 j))
  obtain ⟨σ5, haff_run, hnr5, haff5, hfr5⟩ := affineLoop_run R allocs cta M N S hNS row f7 xs gs bs
    (lnMean xs) (1 / Real.sqrt (lnVar xs + eps)) rfl rfl rfl rfl rfl rfl rfl rfl
    hxf4 (fun j => (hglob4 _ rfl).trans (hg j)) (fun j => (hglob4 _ rfl).trans (hb j)) N (le_refl N)
  have hN_eval3 : Expr.eval f3 (.integer N) = .ok (.integer N) := eval_int f3 N hN31
  have hN_eval7 : Expr.eval f7 (.integer N) = .ok (.integer N) := eval_int f7 N hN31
  have hstmt_run : execTileLangStmts R allocs cta (twoPassLayerNormRsqrtBody N)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
         (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
        [`X, `Gamma, `Beta, `Eps, `Y, `row],
        some (.real R)⟩ = .ok { f7 with memory := σ5 } := by
    unfold twoPassLayerNormRsqrtBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hsumx_run
    apply exec_stmts_cons _ _ _ _ _ _ f3 _
    · exact hmu_step
    apply exec_stmts_cons _ _ _ _ _ _ { f3 with memory := σ3 } _
    · exact exec_parallel_loop R allocs cta `j N _ f3 _ hN_eval3 hdiff_run
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact exec_reduce_op R allocs cta { f3 with memory := σ3 } _ _ _ _ rfl rfl hsumsq_run
    apply exec_stmts_cons _ _ _ _ _ _ f6 _
    · exact hvar_step
    apply exec_stmts_cons _ _ _ _ _ _ f7 _
    · exact hrstd_step
    apply exec_stmts_cons _ _ _ _ _ _ { f7 with memory := σ5 } _
    · exact exec_parallel_loop R allocs cta `j N _ f7 _ hN_eval7 haff_run
    rfl
  refine ⟨σ5, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))
  · intro j
    rw [haff5 j j.isLt, mul_one_div]
    rfl
  · intro a hglob hne
    rw [hfr5 a (fun j _ => hne j), hglob4 a hglob]

/-- `T.rsqrt` form of `fused_layernorm_cta` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem fused_layernorm_rsqrt_cta (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (row : Fin M) (xs gs bs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', execTileLangCta R (fusedLayerNormRsqrtBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`cnt_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`mean_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`m2_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [fusedLayerNormRsqrtBound, cta_prelude_setup R `fused_layernorm M N S (fusedLayerNormRsqrtBody N) allocs row σ
    (fusedLayerNormRsqrtBound_accepted M N S) (fusedLayerNormRsqrtBound_allocations M N S) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`m2_f, .region { base := fragAddr cta `m2_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`mean_f, .region { base := fragAddr cta `mean_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`cnt_f, .region { base := fragAddr cta `cnt_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
     (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })]
  let fixed4 : List Name := [`m2_f, `mean_f, `cnt_f, `x_frag, `X, `Gamma, `Beta, `Eps, `Y, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))] =
      .ok [.point (row.val : Int), .range (some 0) (some (N : Int))] := by
    have h0 := eval_int f4 0 (by decide)
    have hN' := eval_int f4 N hN31
    have hrow' := eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hN', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]) =
      .ok { base := addr `X (row.val * S), axes := [⟨N, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M N S hNS row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag N (row.val * S) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin N, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hcl_cnt, hnr2, hcnt2, hfr2⟩ := clear_frag1D cta `cnt_f names4 σ1 rfl
  obtain ⟨σ3, hcl_mean, hnr3, hmean3, hfr3⟩ := clear_frag1D cta `mean_f names4 σ2 rfl
  obtain ⟨σ4, hcl_m2, hnr4, hm24, hfr4⟩ := clear_frag1D cta `m2_f names4 σ3 rfl
  let fSer : Expr.Frame := { f4 with memory := σ4 }
  have hxf4 : ∀ j : Fin N, σ4.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
        ((hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j)))
  have hcnt4 : σ4.cell (fragAddr cta `cnt_f 0) = .of .fp32 (some 0) :=
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans hcnt2)
  have hmean4 : σ4.cell (fragAddr cta `mean_f 0) = .of .fp32 (some 0) :=
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans hmean3
  obtain ⟨σ5, hser_run, hnr5, hcnt5, hmean5, hm25, hfr5⟩ := welfordSerialLoop_run R allocs cta N fSer xs rfl
    (by simp [fSer, f4, fixed4]) rfl (by simp [fSer, f4, fixed4]) rfl rfl rfl rfl rfl hxf4 hcnt4 hmean4 hm24 N (le_refl N)
  rw [prefixMean_full hN] at hmean5
  rw [prefixM2_full hN] at hm25
  let f5 : Expr.Frame := { f4 with memory := σ5 }
  have hmu_eval : Expr.eval f5 (.index `mean_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some (lnMean xs))) :=
    eval_index1_fp32 f5 R rfl `mean_f (fragAddr cta `mean_f 0) 1 (.integer 0) ⟨0, by decide⟩ (lnMean xs)
      rfl (eval_int f5 0 (by decide)) (by simpa [f5, fragAddr] using hmean5)
  have hmu_step := step_assign_var_fresh f5 `mu _ (lnMean xs) (by simp [f5, f4, fixed4]) rfl hmu_eval
  let f6 : Expr.Frame := { f5 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 }
  have hvar_eval : Expr.eval f6 (.binary .div (.index `m2_f [.atIndex (.integer 0)]) (.index `cnt_f [.atIndex (.integer 0)])) =
      .ok (.float .fp32 (some (lnVar xs))) := by
    apply eval_fp32_div f6 R rfl
    · exact eval_index1_fp32 f6 R rfl `m2_f (fragAddr cta `m2_f 0) 1 (.integer 0) ⟨0, by decide⟩ (lnM2 xs)
        rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, fragAddr] using hm25)
    · exact eval_index1_fp32 f6 R rfl `cnt_f (fragAddr cta `cnt_f 0) 1 (.integer 0) ⟨0, by decide⟩ (N : ℝ)
        rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, fragAddr] using hcnt5)
  have hvar_step := step_assign_var_fresh f6 `var _ (lnVar xs) (by simp [f6, f5, f4, fixed4]) rfl hvar_eval
  let f7 : Expr.Frame := { f6 with names := (`var, .float .fp32 (some (lnVar xs))) :: f6.names }
  have hglob5 : ∀ a : Addr, a.space = .global 0 → σ5.cell a = σ.cell a := by
    intro a hglob
    have hfg : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr5 a (hfg `cnt_f 0) (hfg `mean_f 0) (hfg `m2_f 0),
        hfr4 a (hfg `m2_f 0), hfr3 a (hfg `mean_f 0), hfr2 a (hfg `cnt_f 0),
        hfr1 a (fun j => hfg `x_frag j.val)]
  have heps7 : Expr.eval f7 (.index `Eps [.atIndex (.integer 0)]) = .ok (.float .fp32 (some eps)) :=
    eval_index1_fp32 f7 R rfl `Eps (addr `Eps 0) 1 (.integer 0) ⟨0, by decide⟩ eps
      rfl (eval_int f7 0 (by decide)) (by simpa [f7, f6, f5, addr] using (hglob5 (addr `Eps 0) rfl).trans heps)
  have hadd_eps := eval_fp32_add f7 R rfl _ _ (lnVar xs) eps (eval_ident f7 `var _ rfl) heps7
  have hrstd_eval := eval_fp32_rsqrt f7 R rfl _ (lnVar xs + eps) hadd_eps
  have hrstd_step := step_assign_var_fresh f7 `rstd _ (1 / Real.sqrt (lnVar xs + eps)) (by simp [f7, f6, f5, f4, fixed4]) rfl hrstd_eval
  let f8 : Expr.Frame := { f7 with names := (`rstd, .float .fp32 (some (1 / Real.sqrt (lnVar xs + eps)))) :: f7.names }
  have hxf5 : ∀ j : Fin N, σ5.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr5 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)
      (fragAddr_ne_of_region DSL.atomicName_toString_ne)
      (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf4 j)
  obtain ⟨σ6, haff_run, hnr6, haff6, hfr6⟩ := affineLoop_run R allocs cta M N S hNS row f8 xs gs bs
    (lnMean xs) (1 / Real.sqrt (lnVar xs + eps)) rfl rfl rfl rfl rfl rfl rfl rfl
    hxf5 (fun j => (hglob5 _ rfl).trans (hg j)) (fun j => (hglob5 _ rfl).trans (hb j)) N (le_refl N)
  have hN_evalSer : Expr.eval fSer (.integer N) = .ok (.integer N) := eval_int fSer N hN31
  have hN_eval8 : Expr.eval f8 (.integer N) = .ok (.integer N) := eval_int f8 N hN31
  have hstmt_run : execTileLangStmts R allocs cta (fusedLayerNormRsqrtBody N)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
         (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
        [`X, `Gamma, `Beta, `Eps, `Y, `row],
        some (.real R)⟩ = .ok { f8 with memory := σ6 } := by
    unfold fusedLayerNormRsqrtBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ2 } _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hcl_cnt
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ3 } _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ2 } _ _ _ _ rfl rfl hcl_mean
    apply exec_stmts_cons _ _ _ _ _ _ fSer _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ3 } _ _ _ _ rfl rfl hcl_m2
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact exec_serial_loop R allocs cta `i N _ fSer _ hN_evalSer hser_run
    apply exec_stmts_cons _ _ _ _ _ _ f6 _
    · exact hmu_step
    apply exec_stmts_cons _ _ _ _ _ _ f7 _
    · exact hvar_step
    apply exec_stmts_cons _ _ _ _ _ _ f8 _
    · exact hrstd_step
    apply exec_stmts_cons _ _ _ _ _ _ { f8 with memory := σ6 } _
    · exact exec_parallel_loop R allocs cta `j N _ f8 _ hN_eval8 haff_run
    rfl
  refine ⟨σ6, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr6.trans (hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1))))
  · intro j
    rw [haff6 j j.isLt, mul_one_div]
    rfl
  · intro a hglob hne
    rw [hfr6 a (fun j _ => hne j), hglob5 a hglob]

/-- `T.rsqrt` form of `two_pass_layernorm_grid` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem two_pass_layernorm_rsqrt_grid (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (sched : List (Fin M)) (hnd : sched.Nodup) (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', runSchedule R (twoPassLayerNormRsqrtBound M N S) sched σ = .ok σ' ∧
      (∀ (r : Fin M) (j : Fin N), σ'.cell (addr `Y (r.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec (rows r) gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ (r : Fin M) (j : Fin N), a ≠ addr `Y (r.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  obtain ⟨σ', hrun, _, hout, hfr⟩ := grid_of_cta hNS R (twoPassLayerNormRsqrtBound M N S) rows gs bs eps
    (fun xs => layerNormSpec xs gs bs eps)
    (fun r σ0 hr0 hx0 hg0 hb0 he0 => two_pass_layernorm_rsqrt_cta R M N S hN hN31 hNS hNExact r (rows r) gs bs eps σ0 hr0 hx0 hg0 hb0 he0)
    sched hnd σ hrank hx hg hb heps
  exact ⟨σ', hrun, fun r j => hout r (hcov r) j, fun a hglob hne => hfr a hglob (fun r _ j => hne r j)⟩

/-- `T.rsqrt` form of `fused_layernorm_grid` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem fused_layernorm_rsqrt_grid (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (sched : List (Fin M)) (hnd : sched.Nodup) (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', runSchedule R (fusedLayerNormRsqrtBound M N S) sched σ = .ok σ' ∧
      (∀ (r : Fin M) (j : Fin N), σ'.cell (addr `Y (r.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (layerNormSpec (rows r) gs bs eps j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ (r : Fin M) (j : Fin N), a ≠ addr `Y (r.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  obtain ⟨σ', hrun, _, hout, hfr⟩ := grid_of_cta hNS R (fusedLayerNormRsqrtBound M N S) rows gs bs eps
    (fun xs => layerNormSpec xs gs bs eps)
    (fun r σ0 hr0 hx0 hg0 hb0 he0 => fused_layernorm_rsqrt_cta R M N S hN hN31 hNS r (rows r) gs bs eps σ0 hr0 hx0 hg0 hb0 he0)
    sched hnd σ hrank hx hg hb heps
  exact ⟨σ', hrun, fun r j => hout r (hcov r) j, fun a hglob hne => hfr a hglob (fun r _ j => hne r j)⟩

/-- `T.rsqrt` form of `two_pass_eq_fused_grid` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem two_pass_eq_fused_rsqrt_grid (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (rows : Fin M → Fin N → ℝ) (gs bs : Fin N → ℝ) (eps : ℝ)
    (sched : List (Fin M)) (hnd : sched.Nodup) (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin N), σ.cell (addr `X (r.val * S + j.val)) = .of .fp32 (some (rows r j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (hb : ∀ j : Fin N, σ.cell (addr `Beta j.val) = .of .fp32 (some (bs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σT σF,
      runSchedule R (twoPassLayerNormRsqrtBound M N S) sched σ = .ok σT ∧
      runSchedule R (fusedLayerNormRsqrtBound M N S) sched σ = .ok σF ∧
      ∀ a : Addr, a.space = .global 0 → σT.cell a = σF.cell a := by
  obtain ⟨σT, hrT, hoT, hfT⟩ := two_pass_layernorm_rsqrt_grid R M N S hN hN31 hNS hNExact rows gs bs eps sched hnd hcov σ hrank hx hg hb heps
  obtain ⟨σF, hrF, hoF, hfF⟩ := fused_layernorm_rsqrt_grid R M N S hN hN31 hNS rows gs bs eps sched hnd hcov σ hrank hx hg hb heps
  refine ⟨σT, σF, hrT, hrF, fun a hglob => ?_⟩
  by_cases h : ∃ r : Fin M, ∃ j : Fin N, a = addr `Y (r.val * S + j.val)
  · rcases h with ⟨r, j, rfl⟩
    rw [hoT r j, hoF r j]
  · push Not at h
    rw [hfT a hglob h, hfF a hglob h]

/-- `T.rsqrt` form of `layernorm_no_beta_cta` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem layernorm_no_beta_rsqrt_cta (R : RoundingModel) (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (hNExact : R.round .fp32 (N : ℝ) = (N : ℝ))
    (row : Fin M) (xs gs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps)) :
    ∃ σ', execTileLangCta R (layerNormNoBetaRsqrtBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin N, σ'.cell (addr `Y (row.val * S + j.val)) =
        Expr.storeCell R (.global 0) .bf16 .fp32
          (some ((xs j - lnMean xs) / Real.sqrt (lnVar xs + eps) * gs j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin N, a ≠ addr `Y (row.val * S + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`diff_sq, .fragment (.list [.integer N]) (.ident `T.float32)⟩,
    ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [layerNormNoBetaRsqrtBound, cta_prelude_setup R `layernorm_no_beta M N S (layerNormNoBetaRsqrtBody N) allocs row σ
    (layerNormNoBetaRsqrtBound_accepted M N S) (layerNormNoBetaRsqrtBound_allocations M N S) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`sum_sq, .region { base := fragAddr cta `sum_sq 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`diff_sq, .region { base := fragAddr cta `diff_sq 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`sum_x, .region { base := fragAddr cta `sum_x 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
     (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
     (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })]
  let fixed4 : List Name := [`sum_sq, `diff_sq, `sum_x, `x_frag, `X, `Gamma, `Beta, `Eps, `Y, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))] =
      .ok [.point (row.val : Int), .range (some 0) (some (N : Int))] := by
    have h0 := eval_int f4 0 (by decide)
    have hN' := eval_int f4 N hN31
    have hrow' := eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hN', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer N))]) =
      .ok { base := addr `X (row.val * S), axes := [⟨N, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M N S hNS row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag N (row.val * S) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin N, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hsumx_run, hnr2, hsumx2, hfr2⟩ := reduceSum_frag1D_zero cta `x_frag `sum_x N hN names4 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f4 with memory := σ2 }
  have hmu_eval : Expr.eval f2 (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnMean xs))) := by
    simpa [lnMean] using eval_fp32_div_int f2 R rfl _ N hN31 _ hNExact
      (eval_index1_fp32 f2 R rfl `sum_x (fragAddr cta `sum_x 0) 1 (.integer 0) ⟨0, by decide⟩ _
        rfl (eval_int f2 0 (by decide)) (by simpa [f2, fragAddr] using hsumx2))
  have hmu_step := step_assign_var_fresh f2 `mu _ (lnMean xs) (by simp [f2, f4, fixed4]) rfl hmu_eval
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some (lnMean xs))) :: names4 }
  have hxf2 : ∀ j : Fin N, σ2.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j)
  obtain ⟨σ3, hdiff_run, hnr3, hdiff3, hfr3⟩ := diffSqLoop_run R allocs cta N f3 xs (lnMean xs) rfl
    (by simp [f3, f2, f4, fixed4]) rfl rfl rfl rfl hxf2 N (le_refl N)
  obtain ⟨σ4, hsumsq_run, hnr4, hsumsq4, hfr4⟩ := reduceSum_frag1D_zero cta `diff_sq `sum_sq N hN
    f3.names σ3 (fun j => (xs j - lnMean xs) ^ 2) rfl rfl (fun j => hdiff3 j j.isLt)
  let f5 : Expr.Frame := { f3 with memory := σ4 }
  have hvar_eval : Expr.eval f5 (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer N)) =
      .ok (.float .fp32 (some (lnVar xs))) := by
    simpa [lnVar, lnM2] using eval_fp32_div_int f5 R rfl _ N hN31 (lnM2 xs) hNExact
      (eval_index1_fp32 f5 R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0) ⟨0, by decide⟩ (lnM2 xs)
        rfl (eval_int f5 0 (by decide)) (by simpa [f5, fragAddr, lnM2] using hsumsq4))
  have hvar_step := step_assign_var_fresh f5 `var _ (lnVar xs) (by simp [f5, f3, f2, f4, fixed4]) rfl hvar_eval
  let f6 : Expr.Frame := { f5 with names := (`var, .float .fp32 (some (lnVar xs))) :: f5.names }
  have hglob4 : ∀ a : Addr, a.space = .global 0 → σ4.cell a = σ.cell a := by
    intro a hglob
    have hfg : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr4 a (hfg `sum_sq 0), hfr3 a (fun j _ => hfg `diff_sq j.val), hfr2 a (hfg `sum_x 0),
        hfr1 a (fun j => hfg `x_frag j.val)]
  have heps6 : Expr.eval f6 (.index `Eps [.atIndex (.integer 0)]) = .ok (.float .fp32 (some eps)) :=
    eval_index1_fp32 f6 R rfl `Eps (addr `Eps 0) 1 (.integer 0) ⟨0, by decide⟩ eps
      rfl (eval_int f6 0 (by decide)) (by simpa [f6, f5, addr] using (hglob4 (addr `Eps 0) rfl).trans heps)
  have hadd_eps := eval_fp32_add f6 R rfl _ _ (lnVar xs) eps (eval_ident f6 `var _ rfl) heps6
  have hrstd_eval := eval_fp32_rsqrt f6 R rfl _ (lnVar xs + eps) hadd_eps
  have hrstd_step := step_assign_var_fresh f6 `rstd _ (1 / Real.sqrt (lnVar xs + eps)) (by simp [f6, f5, f3, f2, f4, fixed4]) rfl hrstd_eval
  let f7 : Expr.Frame := { f6 with names := (`rstd, .float .fp32 (some (1 / Real.sqrt (lnVar xs + eps)))) :: f6.names }
  have hxf4 : ∀ j : Fin N, σ4.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans
      ((hfr3 _ (fun _ _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf2 j))
  obtain ⟨σ5, haff_run, hnr5, haff5, hfr5⟩ := affineNoBetaLoop_run R allocs cta M N S hNS row f7 xs gs
    (lnMean xs) (1 / Real.sqrt (lnVar xs + eps)) rfl rfl rfl rfl rfl rfl rfl
    hxf4 (fun j => (hglob4 _ rfl).trans (hg j)) N (le_refl N)
  have hN_eval3 : Expr.eval f3 (.integer N) = .ok (.integer N) := eval_int f3 N hN31
  have hN_eval7 : Expr.eval f7 (.integer N) = .ok (.integer N) := eval_int f7 N hN31
  have hstmt_run : execTileLangStmts R allocs cta (layerNormNoBetaRsqrtBody N)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .fp32 }),
         (`Gamma, .region { base := addr `Gamma 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Beta, .region { base := addr `Beta 0, axes := [⟨N, 1⟩], dtype := .fp32 }),
         (`Eps, .region { base := addr `Eps 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Y, .region { base := addr `Y 0, axes := [⟨M, S⟩, ⟨S, 1⟩], dtype := .bf16 })],
        [`X, `Gamma, `Beta, `Eps, `Y, `row],
        some (.real R)⟩ = .ok { f7 with memory := σ5 } := by
    unfold layerNormNoBetaRsqrtBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨N, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hsumx_run
    apply exec_stmts_cons _ _ _ _ _ _ f3 _
    · exact hmu_step
    apply exec_stmts_cons _ _ _ _ _ _ { f3 with memory := σ3 } _
    · exact exec_parallel_loop R allocs cta `j N _ f3 _ hN_eval3 hdiff_run
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact exec_reduce_op R allocs cta { f3 with memory := σ3 } _ _ _ _ rfl rfl hsumsq_run
    apply exec_stmts_cons _ _ _ _ _ _ f6 _
    · exact hvar_step
    apply exec_stmts_cons _ _ _ _ _ _ f7 _
    · exact hrstd_step
    apply exec_stmts_cons _ _ _ _ _ _ { f7 with memory := σ5 } _
    · exact exec_parallel_loop R allocs cta `j N _ f7 _ hN_eval7 haff_run
    rfl
  refine ⟨σ5, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))
  · intro j
    rw [haff5 j j.isLt, mul_one_div]
  · intro a hglob hne
    rw [hfr5 a (fun j _ => hne j), hglob4 a hglob]

/-- `T.rsqrt` form of `layernorm_no_beta_fails_spec` (#2782): the same statement for the kernel that pinned TileLang compiles. -/
theorem layernorm_no_beta_rsqrt_fails_spec (M N S : Nat)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ S)
    (row : Fin M) (xs gs bs : Fin N → ℝ) (eps : ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin N, σ.cell (addr `X (row.val * S + j.val)) = .of .fp32 (some (xs j)))
    (hg : ∀ j : Fin N, σ.cell (addr `Gamma j.val) = .of .fp32 (some (gs j)))
    (heps : σ.cell (addr `Eps 0) = .of .fp32 (some eps))
    (j : Fin N) (hbne : bs j ≠ 0) :
    ∃ σ', execTileLangCta .triv (layerNormNoBetaRsqrtBound M N S) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.cell (addr `Y (row.val * S + j.val)) ≠
        Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j)) := by
  obtain ⟨σ', hrun, _, hout, _⟩ := layernorm_no_beta_rsqrt_cta .triv M N S hN hN31 hNS rfl row xs gs eps σ hrank hx hg heps
  refine ⟨σ', hrun, fun heq => ?_⟩
  rw [hout j] at heq
  have hval : (xs j - lnMean xs) / Real.sqrt (lnVar xs + eps) * gs j = layerNormSpec xs gs bs eps j := by
    have h0 := congrArg (Ops.readFloat .bf16) heq
    have hread : ∀ r : ℝ, Ops.readFloat .bf16 (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some r)) = some r :=
      fun _ => rfl
    rw [hread, hread] at h0
    exact Option.some.inj h0
  simp only [layerNormSpec] at hval
  exact hbne (by linarith)

end
end VeriTile.Bench.TileLang.Examples.FusedLayerNorm
