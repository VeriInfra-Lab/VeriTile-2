import VeriTile.TileLang.Scale.Uint32StoreCut
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Additive `swizzle_2d` / `T.swizzle_2d` coordinate-arithmetic cut for
TileScale local execution, nested-branch walks, and per-thread launches, leaving `DSL/Expr.lean`,
`DSL/Macro.lean`, `Cursor.lean`, `CursorNested.lean`, `Uint32GuardCut.lean`, `Uint32StoreCut.lean`,
and every frozen definition untouched.

At `tile-ai/tilescale@71e7145` (`examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74`,
pinned in `bench/tilelang/k19_gemm_rs/gemm_rs_producer.py:10-19,40` and transcribed in
`bench/tilelang/k19_gemm_rs/References.lean:33-43,60`), `tilelang/language/` defines no built-in
`T.swizzle_2d` (only the block-annotation `T.use_swizzle` in `tilelang/language/annotations.py:31`);
K19 defines `swizzle_2d(tile_id, num_pid_m, num_pid_n)` with `GROUP_SIZE_M = 8` as a pure local
scalar helper traced inline as signed `int32` TIR arithmetic:
```python
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = tile_id // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + (tile_id % group_size_m)
pid_n = (tile_id % num_pid_in_group) // group_size_m
return pid_m, pid_n
```
and unpacks the 2-tuple at K19 statement `[8]`: `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)`.

1. **Admitted forms & fail-closed refusals (`parseSwizzle2dStmt`, `evalSwizzle2d`, `stepSwizzle2d`)**:
   - Callee must be `swizzle_2d` or `T.swizzle_2d` (`badCalleeRefusal` on direct parse; other
     callees remain untouched and delegate to frozen `stmtFx`).
   - Target must be a 2-variable tuple unpacking `Place.unpack [dstM, dstN]` (`badLhsRefusal` for
     single variable, indexed target, wrong unpack arity, bare invocation, or compound update) with
     `dstM ≠ dstN` (`duplicateLhsRefusal`).
   - Arguments must be 3 positional expressions `(tile_id, num_pid_m, num_pid_n)` (defaulting
     `GROUP_SIZE_M = 8`), plus an optional 4th positional argument or `GROUP_SIZE_M=...` keyword
     (`badArgsRefusal` for any other arity or keyword).
   - Evaluated arguments must all be signed `int32` `.integer` values (`nonIntArgRefusal` on
     `.boolean`, `.int64`, `.region`, `.float`), with `0 < num_pid_m`, `0 < num_pid_n`,
     `0 < GROUP_SIZE_M` (`nonPosDimsRefusal`), `0 ≤ tile_id < num_pid_m * num_pid_n`
     (`bidOobRefusal`), and all inputs and `GROUP_SIZE_M * num_pid_n` strictly below `2^31`
     (`int32OverflowRefusal`, preventing signed `int32` wrap on `num_pid_in_group` and every
     intermediate).
   - Target binding enforces the exact same fixed-name shadowing and scalar-dtype-stability checks
     as `Expr.step`.
   - `swizzle_2d` nested inside a `.loop`, `.whileLoop`, `.kernel`, or `.role` is refused
     fail-closed (`nestedSwizzle2dRefusal`).
2. **Exact arithmetic, bounds, bijection, and macro-body equivalence**:
   - `evalSwizzle2d_bounds`: every accepted call produces `0 ≤ pid_m < num_pid_m < 2^31` and
     `0 ≤ pid_n < num_pid_n < 2^31`.
   - `swizzle2dNat_bijective`, `evalSwizzle2d_injective`, `evalSwizzle2d_surjective_in_range`:
     total bijection `[0, num_pid_m * num_pid_n) ≃ [0, num_pid_m) × [0, num_pid_n)` with explicit
     inverse `swizzle2dNatInv`.
   - `evalSwizzle2d_eq_macro_steps`: exact agreement with stepping K19's 6-statement `swizzle_2d`
     macro body through frozen `Expr.step`.
3. **Zero-write local `Fx` and `Nested` composition**:
   - `swizzle2dStmtFx` has `writes = ∅` on every state, `reads = ∅` on scalar arguments, and
     emits zero distributed events (`swizzle2dStmtFx_sound`).
   - `stmtFxWithSwizzle2d` / `stmtsFxWithSwizzle2d` and `Nested.walkWithSwizzle2dAndUint32GuardAndStore` /
     `Nested.programWithSwizzle2dAndUint32GuardAndStore` /
     `Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore` compose `Swizzle2dCut` with
     `Uint32GuardCut` and `Uint32StoreCut` while agreeing identically with
     `Nested.programWithUint32GuardAndStore` (and frozen `Nested.program` when guard-free and
     `T.st`-free) on every swizzle-free cursor. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec

namespace Swizzle2dCut

/-! ## 1. Constants and exact refusal strings -/

/-- UNSIGNED (#2596). Default `GROUP_SIZE_M` from K19 (`gemm_rs_producer.py:10`). -/
def defaultGroupSizeM : Nat := 8

/-- UNSIGNED (#2596). Exact refusal for a callee other than `swizzle_2d` / `T.swizzle_2d`. -/
def badCalleeRefusal : String :=
  "expected swizzle_2d or T.swizzle_2d callee"

/-- UNSIGNED (#2596). Exact refusal for a target other than a 2-variable tuple unpacking. -/
def badLhsRefusal : String :=
  "swizzle_2d requires a 2-variable tuple unpacking target"

/-- UNSIGNED (#2596). Exact refusal for duplicate unpacking targets (`a, a = swizzle_2d(...)`). -/
def duplicateLhsRefusal : String :=
  "swizzle_2d refuses duplicate unpacking target"

/-- UNSIGNED (#2596). Exact refusal for unsupported `swizzle_2d` argument arity or keywords. -/
def badArgsRefusal : String :=
  "swizzle_2d requires 3 positional args (tile_id, num_pid_m, num_pid_n) " ++
    "plus optional 4th positional or GROUP_SIZE_M keyword"

/-- UNSIGNED (#2596). Exact refusal for non-int32 argument values. -/
def nonIntArgRefusal : String :=
  "swizzle_2d requires signed int32 integer arguments"

/-- UNSIGNED (#2596). Exact refusal for non-positive `num_pid_m`, `num_pid_n`, or `GROUP_SIZE_M`. -/
def nonPosDimsRefusal : String :=
  "swizzle_2d requires positive num_pid_m, num_pid_n, and GROUP_SIZE_M"

/-- UNSIGNED (#2596). Exact refusal for `tile_id < 0` or `tile_id ≥ num_pid_m * num_pid_n`. -/
def bidOobRefusal : String :=
  "swizzle_2d tile_id outside [0, num_pid_m * num_pid_n)"

/-- UNSIGNED (#2596). Exact refusal for signed `int32` overflow in inputs or `GROUP_SIZE_M * num_pid_n`. -/
def int32OverflowRefusal : String :=
  "swizzle_2d signed int32 overflow"

/-- UNSIGNED (#2596). Exact refusal for `swizzle_2d` nested inside a loop, kernel, or role. -/
def nestedSwizzle2dRefusal : String :=
  "swizzle_2d inside a loop or role is unsupported"

/-! ## 2. Syntactic recognition and argument parsing -/

/-- UNSIGNED (#2596). Recognized `swizzle_2d` callee names (`swizzle_2d` and `T.swizzle_2d`). -/
def isSwizzle2dCallee (c : Name) : Bool :=
  c == `swizzle_2d || c == `T.swizzle_2d

/-- UNSIGNED (#2596). Whether a single statement invokes `swizzle_2d` or `T.swizzle_2d` at top
level (including malformed LHS forms so they receive exact `Swizzle2dCut` refusals). -/
def isSwizzle2dStmt : Statement → Bool
  | .assign _ (.call c _) => isSwizzle2dCallee c
  | .update _ _ (.call c _) => isSwizzle2dCallee c
  | .invoke c _ => isSwizzle2dCallee c
  | _ => Bool.false

mutual
/-- UNSIGNED (#2596). Whether `swizzle_2d` / `T.swizzle_2d` occurs as a statement anywhere inside `s`. -/
def hasSwizzle2dS : Statement → Bool
  | .branch _ yes no => hasSwizzle2dL yes || hasSwizzle2dL no
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body => hasSwizzle2dL body
  | s => isSwizzle2dStmt s

/-- UNSIGNED (#2596). Whether `swizzle_2d` / `T.swizzle_2d` occurs as a statement in a list. -/
def hasSwizzle2dL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasSwizzle2dS s || hasSwizzle2dL ss
end

/-- UNSIGNED (#2596). `hasSwizzle2dL` distributes over list append. -/
theorem hasSwizzle2dL_append (a b : List Statement) :
    hasSwizzle2dL (a ++ b) = (hasSwizzle2dL a || hasSwizzle2dL b) := by
  induction a with
  | nil => rfl
  | cons s ss ih => simp [hasSwizzle2dL, ih, Bool.or_assoc]

/-- UNSIGNED (#2596). Parsed `dstM, dstN = swizzle_2d(tileId, numPidM, numPidN, groupSizeM)`. -/
structure Swizzle2dCall where
  dstM : Name
  dstN : Name
  tileId : Value
  numPidM : Value
  numPidN : Value
  groupSizeM : Value
  deriving Repr, BEq

/-- UNSIGNED (#2596). Parse `swizzle_2d` call arguments: 3 positional arguments (defaulting
`GROUP_SIZE_M = 8`), plus an optional 4th positional argument or `GROUP_SIZE_M=...` keyword. -/
def parseSwizzle2dArgs : List Argument → Except String (Value × Value × Value × Value)
  | [.pos tileId, .pos numPidM, .pos numPidN] =>
    .ok (tileId, numPidM, numPidN, .integer defaultGroupSizeM)
  | [.pos tileId, .pos numPidM, .pos numPidN, .pos g] =>
    .ok (tileId, numPidM, numPidN, g)
  | [.pos tileId, .pos numPidM, .pos numPidN, .keyword `GROUP_SIZE_M g] =>
    .ok (tileId, numPidM, numPidN, g)
  | _ => .error badArgsRefusal

/-- UNSIGNED (#2596). Parse a `swizzle_2d` / `T.swizzle_2d` statement, refusing wrong callee,
wrong LHS shape, duplicate LHS targets, and unsupported arguments with exact strings. -/
def parseSwizzle2dStmt : Statement → Except String Swizzle2dCall
  | .assign dst (.call c args) =>
    if !isSwizzle2dCallee c then .error badCalleeRefusal
    else match dst with
      | .unpack [dstM, dstN] =>
        if dstM == dstN then .error duplicateLhsRefusal
        else do
          let (tileId, numPidM, numPidN, g) ← parseSwizzle2dArgs args
          return ⟨dstM, dstN, tileId, numPidM, numPidN, g⟩
      | _ => .error badLhsRefusal
  | .update _ _ (.call c _) =>
    if !isSwizzle2dCallee c then .error badCalleeRefusal else .error badLhsRefusal
  | .invoke c _ =>
    if !isSwizzle2dCallee c then .error badCalleeRefusal else .error badLhsRefusal
  | _ => .error badCalleeRefusal

/-- UNSIGNED (#2596). No `swizzle_2d` statement is a `Cursor.site` communication cut. -/
theorem cursor_site_false_of_isSwizzle2d (signals : List Name) {s : Statement}
    (h : isSwizzle2dStmt s = Bool.true) : Cursor.site signals s = Bool.false := by
  cases s with
  | assign dst v =>
    cases v with
    | call c args =>
      simp only [isSwizzle2dStmt, isSwizzle2dCallee, Bool.or_eq_true, beq_iff_eq] at h
      rcases h with rfl | rfl <;> rfl
    | _ => simp [isSwizzle2dStmt] at h
  | update dst op v => rfl
  | invoke c args =>
    simp only [isSwizzle2dStmt, isSwizzle2dCallee, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with rfl | rfl <;> rfl
  | _ => simp [isSwizzle2dStmt] at h

/-! ## 3. Exact 2D group-swizzle arithmetic, bounds, bijection, and macro-body equivalence -/

/-- UNSIGNED (#2596). Natural-number 2D group swizzle matching K19 `gemm_rs_producer.py:12-19`. -/
def swizzle2dNat (G numPidM numPidN tileId : Nat) : Nat × Nat :=
  let numPidInGroup := G * numPidN
  let groupId := tileId / numPidInGroup
  let firstPidM := groupId * G
  let groupSizeM := min (numPidM - firstPidM) G
  let pidM := firstPidM + (tileId % groupSizeM)
  let pidN := (tileId % numPidInGroup) / groupSizeM
  (pidM, pidN)

/-- UNSIGNED (#2596). Explicit inverse of `swizzle2dNat`. -/
def swizzle2dNatInv (G numPidM numPidN pidM pidN : Nat) : Nat :=
  let groupId := pidM / G
  let firstPidM := groupId * G
  let groupSizeM := min (numPidM - firstPidM) G
  let mOff := pidM - firstPidM
  let base := groupId * (G * numPidN)
  let r := (mOff + groupSizeM - base % groupSizeM) % groupSizeM
  base + pidN * groupSizeM + r

/-- UNSIGNED (#2596). Fail-closed signed-int32 `swizzle_2d` evaluator matching K19's
`gemm_rs_producer.py:12-19` lowering, refusing non-positive dimensions, out-of-range `tile_id`,
and signed `int32` overflow (`≥ 2^31`) on any input or intermediate (`GROUP_SIZE_M * num_pid_n`). -/
def evalSwizzle2d (tileId numPidM numPidN groupSizeM : Int) : Except String (Int × Int) :=
  if !(0 < numPidM && 0 < numPidN && 0 < groupSizeM) then
    .error nonPosDimsRefusal
  else if !(0 ≤ tileId && tileId < numPidM * numPidN) then
    .error bidOobRefusal
  else if !(tileId < 2^31 && numPidM < 2^31 && numPidN < 2^31 && groupSizeM < 2^31 &&
      groupSizeM * numPidN < 2^31) then
    .error int32OverflowRefusal
  else
    let numPidInGroup := groupSizeM * numPidN
    let groupId := tileId / numPidInGroup
    let firstPidM := groupId * groupSizeM
    let groupSizeMEff := min (numPidM - firstPidM) groupSizeM
    let pidM := firstPidM + (tileId % groupSizeMEff)
    let pidN := (tileId % numPidInGroup) / groupSizeMEff
    .ok (pidM, pidN)

private theorem mod_shift_cancel {m a r : Nat} (hr : r < m) :
    ((a % m + r) % m + m - a % m) % m = r := by
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have ha : a % m < m := Nat.mod_lt a hm
  by_cases hsum : a % m + r < m
  · rw [Nat.mod_eq_of_lt hsum]
    have h1 : a % m + r + m - a % m = r + m := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hr]
  · have hlt : a % m + r - m < m := by omega
    have h1 : (a % m + r) % m = a % m + r - m := by
      have hsplit : a % m + r = (a % m + r - m) + m := by omega
      conv_lhs => rw [hsplit]
      rw [Nat.add_mod_right, Nat.mod_eq_of_lt hlt]
    rw [h1]
    have h2 : a % m + r - m + m - a % m = r := by omega
    rw [h2, Nat.mod_eq_of_lt hr]

private theorem mod_shift_restore {m a r : Nat} (hr : r < m) :
    (a + ((r + m - a % m) % m)) % m = r := by
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have ha : a % m < m := Nat.mod_lt a hm
  rw [Nat.add_mod, Nat.mod_mod]
  by_cases hle : a % m ≤ r
  · have h1 : r + m - a % m = (r - a % m) + m := by omega
    have h2 : r - a % m < m := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt h2]
    have h3 : a % m + (r - a % m) = r := by omega
    rw [h3, Nat.mod_eq_of_lt hr]
  · have h1 : r + m - a % m < m := by omega
    rw [Nat.mod_eq_of_lt h1]
    have h2 : a % m + (r + m - a % m) = r + m := by omega
    rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt hr]

/-- UNSIGNED (#2596). Bounds for `swizzle2dNat`. -/
theorem swizzle2dNat_bounds {G numPidM numPidN tileId : Nat}
    (hG : 0 < G) (hN : 0 < numPidN) (ht : tileId < numPidM * numPidN) :
    (swizzle2dNat G numPidM numPidN tileId).1 < numPidM ∧
    (swizzle2dNat G numPidM numPidN tileId).2 < numPidN := by
  unfold swizzle2dNat
  dsimp only
  set S := G * numPidN
  have hS : 0 < S := Nat.mul_pos hG hN
  set g := tileId / S
  set firstM := g * G
  have hmul : g * S ≤ tileId := Nat.div_mul_le_self tileId S
  have hfirst : firstM < numPidM := by
    by_contra hge
    have h1 : numPidM ≤ firstM := Nat.not_lt.mp hge
    have h2 : numPidM * numPidN ≤ firstM * numPidN := Nat.mul_le_mul_right numPidN h1
    have h3 : firstM * numPidN = g * S := by simp [firstM, S, Nat.mul_assoc]
    omega
  set gs := min (numPidM - firstM) G
  have hgs_pos : 0 < gs := by simp only [gs]; omega
  have hgs_le : gs ≤ numPidM - firstM := Nat.min_le_left _ _
  have hmod_lt : tileId % gs < gs := Nat.mod_lt tileId hgs_pos
  refine ⟨by omega, ?_⟩
  have hrem : tileId % S < gs * numPidN := by
    by_cases hcase : numPidM - firstM ≤ G
    · have hgs_eq : gs = numPidM - firstM := Nat.min_eq_left hcase
      rw [hgs_eq]
      have hdiv : S * g + tileId % S = tileId := Nat.div_add_mod tileId S
      have hmul1 : firstM * numPidN + (numPidM - firstM) * numPidN = numPidM * numPidN := by
        rw [← Nat.add_mul, Nat.add_sub_cancel' (Nat.le_of_lt hfirst)]
      have hmul2 : S * g = firstM * numPidN := by
        simp only [S, firstM]; rw [Nat.mul_comm (G * numPidN) g, Nat.mul_assoc]
      omega
    · have hgs_eq : gs = G := Nat.min_eq_right (Nat.le_of_lt (Nat.not_le.mp hcase))
      rw [hgs_eq]
      exact Nat.mod_lt tileId hS
  exact (Nat.div_lt_iff_lt_mul hgs_pos).mpr (by rw [Nat.mul_comm]; exact hrem)

/-- UNSIGNED (#2596). Bounds for `swizzle2dNatInv`. -/
theorem swizzle2dNatInv_bounds {G numPidM numPidN pidM pidN : Nat}
    (hG : 0 < G) (hM : pidM < numPidM) (hN : pidN < numPidN) :
    swizzle2dNatInv G numPidM numPidN pidM pidN < numPidM * numPidN := by
  unfold swizzle2dNatInv
  dsimp only
  set g := pidM / G
  set firstM := g * G
  have hfirst_le : firstM ≤ pidM := Nat.div_mul_le_self pidM G
  have hfirst_lt : firstM < numPidM := Nat.lt_of_le_of_lt hfirst_le hM
  set gs := min (numPidM - firstM) G
  have hgs_pos : 0 < gs := by simp only [gs]; omega
  have hgs_le_rem : gs ≤ numPidM - firstM := Nat.min_le_left _ _
  set base := g * (G * numPidN)
  set r := (pidM - firstM + gs - base % gs) % gs
  have hr : r < gs := Nat.mod_lt _ hgs_pos
  have hstep : pidN * gs + r < gs * numPidN := by
    have h1 : (pidN + 1) * gs ≤ numPidN * gs := Nat.mul_le_mul_right gs (Nat.succ_le_of_lt hN)
    rw [Nat.add_mul, Nat.one_mul] at h1
    rw [Nat.mul_comm gs numPidN]
    omega
  have hbase_eq : base = firstM * numPidN := by simp [base, firstM, Nat.mul_assoc]
  have htot : firstM * numPidN + gs * numPidN ≤ numPidM * numPidN := by
    rw [← Nat.add_mul]
    exact Nat.mul_le_mul_right numPidN (by omega)
  omega

/-- UNSIGNED (#2596). Left inverse: `swizzle2dNatInv (swizzle2dNat tileId) = tileId`. -/
theorem swizzle2dNatInv_swizzle2dNat {G numPidM numPidN tileId : Nat}
    (hG : 0 < G) (hN : 0 < numPidN) (ht : tileId < numPidM * numPidN) :
    let p := swizzle2dNat G numPidM numPidN tileId
    swizzle2dNatInv G numPidM numPidN p.1 p.2 = tileId := by
  dsimp only [swizzle2dNat, swizzle2dNatInv]
  set S := G * numPidN
  have hS : 0 < S := Nat.mul_pos hG hN
  set g := tileId / S
  set firstM := g * G
  have hmul : g * S ≤ tileId := Nat.div_mul_le_self tileId S
  have hfirst : firstM < numPidM := by
    by_contra hge
    have h1 : numPidM ≤ firstM := Nat.not_lt.mp hge
    have h2 : numPidM * numPidN ≤ firstM * numPidN := Nat.mul_le_mul_right numPidN h1
    have h3 : firstM * numPidN = g * S := by simp [firstM, S, Nat.mul_assoc]
    omega
  set gs := min (numPidM - firstM) G
  have hgs_pos : 0 < gs := by simp only [gs]; omega
  have hgs_le_G : gs ≤ G := Nat.min_le_right _ _
  have hrem_lt : tileId % gs < gs := Nat.mod_lt tileId hgs_pos
  have hrem_lt_G : tileId % gs < G := Nat.lt_of_lt_of_le hrem_lt hgs_le_G
  have hgroup : (firstM + tileId % gs) / G = g := by
    have h1 : firstM + tileId % gs = tileId % gs + g * G := Nat.add_comm _ _
    rw [h1, Nat.add_mul_div_right _ _ hG, Nat.div_eq_of_lt hrem_lt_G, Nat.zero_add]
  have hsub : firstM + tileId % gs - firstM = tileId % gs := Nat.add_sub_cancel_left _ _
  have hdiv_tile : g * S + tileId % S = tileId := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod tileId S
  have htile_mod : tileId % gs = ((g * S) % gs + (tileId % S) % gs) % gs := by
    conv_lhs => rw [← hdiv_tile]
    exact Nat.add_mod (g * S) (tileId % S) gs
  have hinner : ((tileId % gs) + gs - (g * S) % gs) % gs = (tileId % S) % gs := by
    rw [htile_mod]
    exact mod_shift_cancel (Nat.mod_lt (tileId % S) hgs_pos)
  rw [hgroup]
  rw [hsub, hinner]
  have hsplit : tileId % S / gs * gs + tileId % S % gs = tileId % S := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod (tileId % S) gs
  change g * S + tileId % S / gs * gs + tileId % S % gs = tileId
  omega

/-- UNSIGNED (#2596). Right inverse: `swizzle2dNat (swizzle2dNatInv pidM pidN) = (pidM, pidN)`. -/
theorem swizzle2dNat_swizzle2dNatInv {G numPidM numPidN pidM pidN : Nat}
    (hG : 0 < G) (hM : pidM < numPidM) (hN : pidN < numPidN) :
    swizzle2dNat G numPidM numPidN (swizzle2dNatInv G numPidM numPidN pidM pidN) = (pidM, pidN) := by
  dsimp only [swizzle2dNat, swizzle2dNatInv]
  set S := G * numPidN
  have hS : 0 < S := Nat.mul_pos hG (Nat.lt_of_le_of_lt (Nat.zero_le pidN) hN)
  set g := pidM / G
  set firstM := g * G
  have hfirst_le : firstM ≤ pidM := Nat.div_mul_le_self pidM G
  have hfirst_lt : firstM < numPidM := Nat.lt_of_le_of_lt hfirst_le hM
  set gs := min (numPidM - firstM) G
  have hgs_pos : 0 < gs := by simp only [gs]; omega
  have hgs_le_G : gs ≤ G := Nat.min_le_right _ _
  have hmOff_lt : pidM - firstM < gs := by
    have hmod : pidM % G < G := Nat.mod_lt pidM hG
    have hdiv : G * g + pidM % G = pidM := Nat.div_add_mod pidM G
    have hmul : firstM = G * g := Nat.mul_comm g G
    simp only [gs]
    omega
  set base := g * S
  set r := (pidM - firstM + gs - base % gs) % gs
  have hr : r < gs := Nat.mod_lt _ hgs_pos
  set off := pidN * gs + r
  have hoff_lt_S : off < S := by
    have h1 : (pidN + 1) * gs ≤ numPidN * gs := Nat.mul_le_mul_right gs (Nat.succ_le_of_lt hN)
    have h2 : numPidN * gs ≤ numPidN * G := Nat.mul_le_mul_left numPidN hgs_le_G
    rw [Nat.add_mul, Nat.one_mul] at h1
    have h3 : numPidN * G = S := Nat.mul_comm numPidN G
    omega
  have ht_eq : base + pidN * gs + r = base + off := by omega
  have hgroup : (base + pidN * gs + r) / S = g := by
    rw [ht_eq, Nat.add_comm base off]
    have hb : base = g * S := rfl
    rw [hb, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt hoff_lt_S, Nat.zero_add]
  have hmodS : (base + pidN * gs + r) % S = off := by
    rw [ht_eq, Nat.add_comm base off]
    have hb : base = g * S := rfl
    rw [hb, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hoff_lt_S]
  have hmodGs : (base + pidN * gs + r) % gs = pidM - firstM := by
    have h1 : base + pidN * gs + r = (base + r) + pidN * gs := by omega
    rw [h1, Nat.add_mul_mod_self_right]
    exact mod_shift_restore hmOff_lt
  have hdivGs : off / gs = pidN := by
    dsimp only [off]
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hgs_pos, Nat.div_eq_of_lt hr, Nat.zero_add]
  rw [hgroup]
  rw [hmodGs, hmodS, hdivGs]
  exact Prod.ext (by omega) rfl

/-- UNSIGNED (#2596). Total bijection `[0, numPidM * numPidN) ≃ [0, numPidM) × [0, numPidN)`
for `swizzle2dNat` (without requiring `G ∣ numPidM`). -/
theorem swizzle2dNat_bijective {G numPidM numPidN : Nat}
    (hG : 0 < G) (_hM : 0 < numPidM) (hN : 0 < numPidN) :
    Function.Bijective (fun b : Fin (numPidM * numPidN) =>
      let p := swizzle2dNat G numPidM numPidN b.val
      (⟨p.1, (swizzle2dNat_bounds hG hN b.isLt).1⟩,
       ⟨p.2, (swizzle2dNat_bounds hG hN b.isLt).2⟩) :
      Fin (numPidM * numPidN) → Fin numPidM × Fin numPidN) := by
  refine ⟨?_, ?_⟩
  · intro a b hab
    have h1 : (swizzle2dNat G numPidM numPidN a.val).1 = (swizzle2dNat G numPidM numPidN b.val).1 :=
      congrArg (fun p => p.1.val) hab
    have h2 : (swizzle2dNat G numPidM numPidN a.val).2 = (swizzle2dNat G numPidM numPidN b.val).2 :=
      congrArg (fun p => p.2.val) hab
    have hp : swizzle2dNat G numPidM numPidN a.val = swizzle2dNat G numPidM numPidN b.val :=
      Prod.ext h1 h2
    have hinv := congrArg (fun p => swizzle2dNatInv G numPidM numPidN p.1 p.2) hp
    dsimp only at hinv
    rw [swizzle2dNatInv_swizzle2dNat hG hN a.isLt, swizzle2dNatInv_swizzle2dNat hG hN b.isLt] at hinv
    exact Fin.ext hinv
  · intro ⟨pm, pn⟩
    refine ⟨⟨swizzle2dNatInv G numPidM numPidN pm.val pn.val,
      swizzle2dNatInv_bounds hG pm.isLt pn.isLt⟩, ?_⟩
    have h := swizzle2dNat_swizzle2dNatInv hG pm.isLt pn.isLt
    exact Prod.ext (Fin.ext (congrArg Prod.fst h)) (Fin.ext (congrArg Prod.snd h))

/-- UNSIGNED (#2596). On valid non-overflowing natural inputs, `evalSwizzle2d` agrees identically
with `swizzle2dNat`. -/
theorem evalSwizzle2d_ok_eq_nat {G numPidM numPidN tileId : Nat}
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < G)
    (ht : tileId < numPidM * numPidN)
    (ht31 : tileId < 2^31) (hM31 : numPidM < 2^31) (hN31 : numPidN < 2^31)
    (hG31 : G < 2^31) (hS31 : G * numPidN < 2^31) :
    evalSwizzle2d (tileId : Int) (numPidM : Int) (numPidN : Int) (G : Int) =
      .ok ((swizzle2dNat G numPidM numPidN tileId).1,
           (swizzle2dNat G numPidM numPidN tileId).2) := by
  have h1 : ((0 : Int) < (numPidM : Int) && (0 : Int) < (numPidN : Int) &&
      (0 : Int) < (G : Int)) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
  have hmul : (numPidM : Int) * (numPidN : Int) = ((numPidM * numPidN : Nat) : Int) :=
    (Int.natCast_mul numPidM numPidN).symm
  have hmulS : (G : Int) * (numPidN : Int) = ((G * numPidN : Nat) : Int) :=
    (Int.natCast_mul G numPidN).symm
  have h2 : ((0 : Int) ≤ (tileId : Int) && (tileId : Int) < (numPidM : Int) * (numPidN : Int)) =
      Bool.true := by
    rw [hmul]; simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
  have h3 : ((tileId : Int) < 2^31 && (numPidM : Int) < 2^31 && (numPidN : Int) < 2^31 &&
      (G : Int) < 2^31 && (G : Int) * (numPidN : Int) < 2^31) = Bool.true := by
    rw [hmulS]; simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
  unfold evalSwizzle2d
  rw [h1, h2, h3]
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, swizzle2dNat]
  have hfirst : tileId / (G * numPidN) * G < numPidM := by
    have hmul' : tileId / (G * numPidN) * (G * numPidN) ≤ tileId :=
      Nat.div_mul_le_self tileId (G * numPidN)
    by_contra hge
    have ha : numPidM ≤ tileId / (G * numPidN) * G := Nat.not_lt.mp hge
    have hb : numPidM * numPidN ≤ tileId / (G * numPidN) * G * numPidN :=
      Nat.mul_le_mul_right numPidN ha
    have hc : tileId / (G * numPidN) * G * numPidN = tileId / (G * numPidN) * (G * numPidN) :=
      Nat.mul_assoc _ _ _
    omega
  have hsub : (numPidM : Int) - ((tileId / (G * numPidN) * G : Nat) : Int) =
      ((numPidM - tileId / (G * numPidN) * G : Nat) : Int) := by omega
  have hmin : min ((numPidM - tileId / (G * numPidN) * G : Nat) : Int) (G : Int) =
      ((min (numPidM - tileId / (G * numPidN) * G) G : Nat) : Int) := by
    by_cases hle : numPidM - tileId / (G * numPidN) * G ≤ G
    · rw [Nat.min_eq_left hle, Int.min_eq_left (Int.ofNat_le.mpr hle)]
    · have hgt : G ≤ numPidM - tileId / (G * numPidN) * G := Nat.le_of_lt (Nat.not_le.mp hle)
      rw [Nat.min_eq_right hgt, Int.min_eq_right (Int.ofNat_le.mpr hgt)]
  simp only [hmulS, ← Int.natCast_ediv, ← Int.natCast_mul, hsub, hmin,
    ← Int.natCast_emod, ← Int.natCast_add]

/-- UNSIGNED (#2596). Elimination lemma for `evalSwizzle2d = .ok`: recovers exact input bounds,
non-overflow invariants, and identity with `swizzle2dNat`. -/
theorem evalSwizzle2d_ok_elim {tileId numPidM numPidN groupSizeM pidM pidN : Int}
    (h : evalSwizzle2d tileId numPidM numPidN groupSizeM = .ok (pidM, pidN)) :
    0 < numPidM ∧ 0 < numPidN ∧ 0 < groupSizeM ∧
    0 ≤ tileId ∧ tileId < numPidM * numPidN ∧
    tileId < 2^31 ∧ numPidM < 2^31 ∧ numPidN < 2^31 ∧ groupSizeM < 2^31 ∧
    groupSizeM * numPidN < 2^31 ∧
    pidM = ((swizzle2dNat groupSizeM.toNat numPidM.toNat numPidN.toNat tileId.toNat).1 : Int) ∧
    pidN = ((swizzle2dNat groupSizeM.toNat numPidM.toNat numPidN.toNat tileId.toNat).2 : Int) := by
  have h0 := h
  unfold evalSwizzle2d at h
  split at h
  · cases h
  rename_i h1
  split at h
  · cases h
  rename_i h2
  split at h
  · cases h
  rename_i h3
  have h1' : (0 < numPidM && 0 < numPidN && 0 < groupSizeM) = Bool.true := by
    cases hb : (0 < numPidM && 0 < numPidN && 0 < groupSizeM) <;> simp_all
  have h2' : (0 ≤ tileId && tileId < numPidM * numPidN) = Bool.true := by
    cases hb : (0 ≤ tileId && tileId < numPidM * numPidN) <;> simp_all
  have h3' : (tileId < 2^31 && numPidM < 2^31 && numPidN < 2^31 && groupSizeM < 2^31 &&
      groupSizeM * numPidN < 2^31) = Bool.true := by
    cases hb : (tileId < 2^31 && numPidM < 2^31 && numPidN < 2^31 && groupSizeM < 2^31 &&
      groupSizeM * numPidN < 2^31) <;> simp_all
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h1' h2' h3'
  have hM : 0 < numPidM := h1'.1.1
  have hN : 0 < numPidN := h1'.1.2
  have hG : 0 < groupSizeM := h1'.2
  have ht0 : 0 ≤ tileId := h2'.1
  have htlt : tileId < numPidM * numPidN := h2'.2
  have ht31 : tileId < 2^31 := h3'.1.1.1.1
  have hM31 : numPidM < 2^31 := h3'.1.1.1.2
  have hN31 : numPidN < 2^31 := h3'.1.1.2
  have hG31 : groupSizeM < 2^31 := h3'.1.2
  have hS31 : groupSizeM * numPidN < 2^31 := h3'.2
  have heq_t : (tileId.toNat : Int) = tileId := Int.toNat_of_nonneg ht0
  have heq_M : (numPidM.toNat : Int) = numPidM := Int.toNat_of_nonneg (by omega)
  have heq_N : (numPidN.toNat : Int) = numPidN := Int.toNat_of_nonneg (by omega)
  have heq_G : (groupSizeM.toNat : Int) = groupSizeM := Int.toNat_of_nonneg (by omega)
  have hnat := evalSwizzle2d_ok_eq_nat (G := groupSizeM.toNat) (numPidM := numPidM.toNat)
    (numPidN := numPidN.toNat) (tileId := tileId.toNat)
    (by omega) (by omega) (by omega)
    (by have : ((numPidM.toNat * numPidN.toNat : Nat) : Int) = numPidM * numPidN := by
          rw [Int.natCast_mul, heq_M, heq_N]
        omega)
    (by omega) (by omega) (by omega) (by omega)
    (by have : ((groupSizeM.toNat * numPidN.toNat : Nat) : Int) = groupSizeM * numPidN := by
          rw [Int.natCast_mul, heq_G, heq_N]
        omega)
  rw [heq_t, heq_M, heq_N, heq_G] at hnat
  rw [hnat] at h0
  have hpair := Except.ok.inj h0
  exact ⟨hM, hN, hG, ht0, htlt, ht31, hM31, hN31, hG31, hS31,
    (congrArg Prod.fst hpair).symm, (congrArg Prod.snd hpair).symm⟩

/-- UNSIGNED (#2596). Every accepted `evalSwizzle2d` produces coordinates strictly within
`[0, num_pid_m) × [0, num_pid_n)` and within signed `int32` bounds `[0, 2^31)`. -/
theorem evalSwizzle2d_bounds {tileId numPidM numPidN groupSizeM pidM pidN : Int}
    (h : evalSwizzle2d tileId numPidM numPidN groupSizeM = .ok (pidM, pidN)) :
    0 ≤ pidM ∧ pidM < numPidM ∧ pidM < 2^31 ∧
    0 ≤ pidN ∧ pidN < numPidN ∧ pidN < 2^31 := by
  obtain ⟨hM, hN, hG, ht0, htlt, _, hM31, hN31, _, _, rfl, rfl⟩ := evalSwizzle2d_ok_elim h
  have heq_t : (tileId.toNat : Int) = tileId := Int.toNat_of_nonneg ht0
  have heq_M : (numPidM.toNat : Int) = numPidM := Int.toNat_of_nonneg (by omega)
  have heq_N : (numPidN.toNat : Int) = numPidN := Int.toNat_of_nonneg (by omega)
  have hbn := swizzle2dNat_bounds (G := groupSizeM.toNat) (numPidM := numPidM.toNat)
    (numPidN := numPidN.toNat) (tileId := tileId.toNat)
    (by omega) (by omega)
    (by have : ((numPidM.toNat * numPidN.toNat : Nat) : Int) = numPidM * numPidN := by
          rw [Int.natCast_mul, heq_M, heq_N]
        omega)
  exact ⟨Int.natCast_nonneg _, by omega, by omega, Int.natCast_nonneg _, by omega, by omega⟩

/-- UNSIGNED (#2596). Injectivity of `evalSwizzle2d`: distinct CTAs `b1 ≠ b2` never collide on the
same `(pid_m, pid_n)` tile coordinate. -/
theorem evalSwizzle2d_injective {b1 b2 numPidM numPidN groupSizeM pidM pidN : Int}
    (h1 : evalSwizzle2d b1 numPidM numPidN groupSizeM = .ok (pidM, pidN))
    (h2 : evalSwizzle2d b2 numPidM numPidN groupSizeM = .ok (pidM, pidN)) :
    b1 = b2 := by
  obtain ⟨hM, hN, hG, hb1_0, hb1_lt, _, _, _, _, _, hpM1, hpN1⟩ := evalSwizzle2d_ok_elim h1
  obtain ⟨_, _, _, hb2_0, hb2_lt, _, _, _, _, _, hpM2, hpN2⟩ := evalSwizzle2d_ok_elim h2
  have heq_M : (numPidM.toNat : Int) = numPidM := Int.toNat_of_nonneg (by omega)
  have heq_N : (numPidN.toNat : Int) = numPidN := Int.toNat_of_nonneg (by omega)
  have heq_b1 : (b1.toNat : Int) = b1 := Int.toNat_of_nonneg hb1_0
  have heq_b2 : (b2.toNat : Int) = b2 := Int.toNat_of_nonneg hb2_0
  have hp : swizzle2dNat groupSizeM.toNat numPidM.toNat numPidN.toNat b1.toNat =
      swizzle2dNat groupSizeM.toNat numPidM.toNat numPidN.toNat b2.toNat := by
    apply Prod.ext
    · exact Int.ofNat.inj (hpM1.symm.trans hpM2)
    · exact Int.ofNat.inj (hpN1.symm.trans hpN2)
  have hlt1 : b1.toNat < numPidM.toNat * numPidN.toNat := by
    have : ((numPidM.toNat * numPidN.toNat : Nat) : Int) = numPidM * numPidN := by
      rw [Int.natCast_mul, heq_M, heq_N]
    omega
  have hlt2 : b2.toNat < numPidM.toNat * numPidN.toNat := by
    have : ((numPidM.toNat * numPidN.toNat : Nat) : Int) = numPidM * numPidN := by
      rw [Int.natCast_mul, heq_M, heq_N]
    omega
  have hinv := congrArg (fun p => swizzle2dNatInv groupSizeM.toNat numPidM.toNat numPidN.toNat p.1 p.2) hp
  dsimp only at hinv
  rw [swizzle2dNatInv_swizzle2dNat (by omega) (by omega) hlt1,
      swizzle2dNatInv_swizzle2dNat (by omega) (by omega) hlt2] at hinv
  omega

/-- UNSIGNED (#2596). Surjectivity of `evalSwizzle2d` onto `[0, numPidM) × [0, numPidN)` when
`numPidM * numPidN ≤ 2^31` and `groupSizeM * numPidN < 2^31`. -/
theorem evalSwizzle2d_surjective_in_range {numPidM numPidN groupSizeM pidM pidN : Nat}
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM)
    (hM31 : numPidM < 2^31) (hN31 : numPidN < 2^31) (hG31 : groupSizeM < 2^31)
    (hS31 : groupSizeM * numPidN < 2^31) (hGrid : numPidM * numPidN ≤ 2^31)
    (hpM : pidM < numPidM) (hpN : pidN < numPidN) :
    ∃ tileId : Nat, tileId < numPidM * numPidN ∧
      evalSwizzle2d (tileId : Int) (numPidM : Int) (numPidN : Int) (groupSizeM : Int) =
        .ok ((pidM : Int), (pidN : Int)) := by
  let b := swizzle2dNatInv groupSizeM numPidM numPidN pidM pidN
  have hb : b < numPidM * numPidN := swizzle2dNatInv_bounds hG hpM hpN
  refine ⟨b, hb, ?_⟩
  rw [evalSwizzle2d_ok_eq_nat hM hN hG hb (by omega) hM31 hN31 hG31 hS31]
  have hinv := swizzle2dNat_swizzle2dNatInv hG hpM hpN
  rw [hinv]

/-! ### Exact refusal theorems for `evalSwizzle2d` and `parseSwizzle2dStmt` -/

/-- UNSIGNED (#2596). Non-positive `num_pid_m`, `num_pid_n`, or `GROUP_SIZE_M` fails closed with
`nonPosDimsRefusal`. -/
theorem evalSwizzle2d_nonpos_dims_refused {tileId numPidM numPidN groupSizeM : Int}
    (h : numPidM ≤ 0 ∨ numPidN ≤ 0 ∨ groupSizeM ≤ 0) :
    evalSwizzle2d tileId numPidM numPidN groupSizeM = .error nonPosDimsRefusal := by
  unfold evalSwizzle2d
  have hf : (0 < numPidM && 0 < numPidN && 0 < groupSizeM) = Bool.false := by
    rw [Bool.eq_false_iff]; intro hc
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hc; omega
  simp [hf]

/-- UNSIGNED (#2596). Negative or out-of-range `tile_id` fails closed with `bidOobRefusal`. -/
theorem evalSwizzle2d_bid_oob_refused {tileId numPidM numPidN groupSizeM : Int}
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM)
    (hoob : tileId < 0 ∨ numPidM * numPidN ≤ tileId) :
    evalSwizzle2d tileId numPidM numPidN groupSizeM = .error bidOobRefusal := by
  unfold evalSwizzle2d
  have h1 : (0 < numPidM && 0 < numPidN && 0 < groupSizeM) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]; exact ⟨⟨hM, hN⟩, hG⟩
  have h2 : (0 ≤ tileId && tileId < numPidM * numPidN) = Bool.false := by
    rw [Bool.eq_false_iff]; intro hc
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hc; omega
  simp [h1, h2]

/-- UNSIGNED (#2596). Signed `int32` overflow on inputs or `GROUP_SIZE_M * num_pid_n` fails closed
with `int32OverflowRefusal`. -/
theorem evalSwizzle2d_overflow_refused {tileId numPidM numPidN groupSizeM : Int}
    (hM : 0 < numPidM) (hN : 0 < numPidN) (hG : 0 < groupSizeM)
    (ht0 : 0 ≤ tileId) (htlt : tileId < numPidM * numPidN)
    (hov : 2^31 ≤ tileId ∨ 2^31 ≤ numPidM ∨ 2^31 ≤ numPidN ∨ 2^31 ≤ groupSizeM ∨
      2^31 ≤ groupSizeM * numPidN) :
    evalSwizzle2d tileId numPidM numPidN groupSizeM = .error int32OverflowRefusal := by
  unfold evalSwizzle2d
  have h1 : (0 < numPidM && 0 < numPidN && 0 < groupSizeM) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]; exact ⟨⟨hM, hN⟩, hG⟩
  have h2 : (0 ≤ tileId && tileId < numPidM * numPidN) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]; exact ⟨ht0, htlt⟩
  have h3 : (tileId < 2^31 && numPidM < 2^31 && numPidN < 2^31 && groupSizeM < 2^31 &&
      groupSizeM * numPidN < 2^31) = Bool.false := by
    rw [Bool.eq_false_iff]; intro hc
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hc; omega
  rw [h1, h2, h3]; rfl

/-- UNSIGNED (#2596). Wrong callee fails `parseSwizzle2dStmt` with `badCalleeRefusal`. -/
theorem parseSwizzle2dStmt_bad_callee_refused (dst : Place) (c : Name) (args : List Argument)
    (h : isSwizzle2dCallee c = Bool.false) :
    parseSwizzle2dStmt (.assign dst (.call c args)) = .error badCalleeRefusal := by
  simp [parseSwizzle2dStmt, h]

/-- UNSIGNED (#2596). Duplicate unpacking target fails `parseSwizzle2dStmt` with
`duplicateLhsRefusal`. -/
theorem parseSwizzle2dStmt_dup_lhs_refused (n : Name) (c : Name) (args : List Argument)
    (hc : isSwizzle2dCallee c = Bool.true) :
    parseSwizzle2dStmt (.assign (.unpack [n, n]) (.call c args)) = .error duplicateLhsRefusal := by
  simp [parseSwizzle2dStmt, hc]

/-- UNSIGNED (#2596). Non-2-variable LHS fails `parseSwizzle2dStmt` with `badLhsRefusal`. -/
theorem parseSwizzle2dStmt_bad_lhs_refused (c : Name) (args : List Argument)
    (hc : isSwizzle2dCallee c = Bool.true) :
    (∀ x, parseSwizzle2dStmt (.assign (.variable x) (.call c args)) = .error badLhsRefusal) ∧
    (∀ b cs, parseSwizzle2dStmt (.assign (.index b cs) (.call c args)) = .error badLhsRefusal) ∧
    (∀ ns, ns.length ≠ 2 →
      parseSwizzle2dStmt (.assign (.unpack ns) (.call c args)) = .error badLhsRefusal) ∧
    parseSwizzle2dStmt (.invoke c args) = .error badLhsRefusal ∧
    (∀ dst op, parseSwizzle2dStmt (.update dst op (.call c args)) = .error badLhsRefusal) := by
  refine ⟨fun _ => by simp [parseSwizzle2dStmt, hc],
    fun _ _ => by simp [parseSwizzle2dStmt, hc],
    fun ns hlen => ?_,
    by simp [parseSwizzle2dStmt, hc],
    fun _ _ => by simp [parseSwizzle2dStmt, hc]⟩
  cases ns with
  | nil => simp [parseSwizzle2dStmt, hc]
  | cons a rest =>
    cases rest with
    | nil => simp [parseSwizzle2dStmt, hc]
    | cons b rest2 =>
      cases rest2 with
      | nil => exact absurd rfl hlen
      | cons d rest3 => simp [parseSwizzle2dStmt, hc]

/-! ### Exact equivalence with K19's 6-statement `swizzle_2d` macro body -/

/-- UNSIGNED (#2596). Exact 6 arithmetic statements of K19's `swizzle_2d` macro body
(`bench/tilelang/k19_gemm_rs/References.lean:35-40`) with `GROUP_SIZE_M = G`. -/
def swizzle2dMacroStmts (G : Nat) : List Statement :=
  [.assign (.variable `num_pid_in_group) (.binary .mul (.integer G) (.ident `num_pid_n)),
   .assign (.variable `group_id) (.binary .floorDiv (.ident `tile_id) (.ident `num_pid_in_group)),
   .assign (.variable `first_pid_m) (.binary .mul (.ident `group_id) (.integer G)),
   .assign (.variable `group_size_m)
     (.call `T.min [.pos (.binary .sub (.ident `num_pid_m) (.ident `first_pid_m)), .pos (.integer G)]),
   .assign (.variable `pid_m)
     (.binary .add (.ident `first_pid_m) (.binary .mod (.ident `tile_id) (.ident `group_size_m))),
   .assign (.variable `pid_n)
     (.binary .floorDiv (.binary .mod (.ident `tile_id) (.ident `num_pid_in_group)) (.ident `group_size_m))]

private theorem eval_lit_nat (f : Expr.Frame) {k : Nat} (hk : k < 2^31) :
    Expr.eval f (.integer k) = .ok (.integer k) := by
  rw [Expr.eval]
  simp only [hk, ↓reduceIte, bind, Except.bind, pure, Except.pure]

private theorem eval_ident_of_lookup (f : Expr.Frame) {n : Name} {v : Expr.Scalar}
    (h : f.names.lookup n = some v) :
    Expr.eval f (.ident n) = .ok v := by
  rw [Expr.eval]; simp [h, pure, Except.pure]

private theorem eval_mul_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .mul x y) =
      if -(2^31 : Int) ≤ a * b && a * b < 2^31 then .ok (.integer (a * b))
      else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx, hy]; with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_add_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .add x y) =
      if -(2^31 : Int) ≤ a + b && a + b < 2^31 then .ok (.integer (a + b))
      else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx, hy]; with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_sub_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .sub x y) =
      if -(2^31 : Int) ≤ a - b && a - b < 2^31 then .ok (.integer (a - b))
      else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx, hy]; with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fdiv_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .floorDiv x y) =
      if b == 0 then .error "integer division by zero"
      else
        let q := if b > 0 then a / b else (-a) / (-b)
        if -(2^31 : Int) ≤ q && q < 2^31 then .ok (.integer q)
        else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx, hy]; with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_mod_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .mod x y) =
      if b == 0 then .error "integer division by zero"
      else
        let q := if b > 0 then a / b else (-a) / (-b)
        if -(2^31 : Int) ≤ a - b * q && a - b * q < 2^31 then .ok (.integer (a - b * q))
        else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx, hy]; with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_min_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.call `T.min [.pos x, .pos y]) =
      if -(2^31 : Int) ≤ min a b && min a b < 2^31 then .ok (.integer (min a b))
      else .error "signed int32 overflow" := by
  rw [Expr.eval.eq_def]
  simp only [hx, hy]
  with_unfolding_all rfl

private theorem eval_mul_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (h31 : a * b < 2^31) :
    Expr.eval f (.binary .mul x y) = .ok (.integer (a * b : Nat)) := by
  rw [eval_mul_int hx hy]
  have hmul : (a : Int) * (b : Int) = ((a * b : Nat) : Int) := (Int.natCast_mul a b).symm
  rw [hmul, if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]

private theorem eval_add_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (h31 : a + b < 2^31) :
    Expr.eval f (.binary .add x y) = .ok (.integer (a + b : Nat)) := by
  rw [eval_add_int hx hy]
  have hadd : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := (Int.natCast_add a b).symm
  rw [hadd, if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]

private theorem eval_sub_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hle : b ≤ a) (h31 : a - b < 2^31) :
    Expr.eval f (.binary .sub x y) = .ok (.integer (a - b : Nat)) := by
  rw [eval_sub_int hx hy]
  have hsub : (a : Int) - (b : Int) = ((a - b : Nat) : Int) := by omega
  rw [hsub, if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]

private theorem eval_fdiv_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hb : 0 < b) (h31 : a / b < 2^31) :
    Expr.eval f (.binary .floorDiv x y) = .ok (.integer (a / b : Nat)) := by
  rw [eval_fdiv_int hx hy]
  have hne : ((b : Int) == 0) = Bool.false := by rw [beq_eq_false_iff_ne]; omega
  have hpos : (b : Int) > 0 := by omega
  have hdiv : (a : Int) / (b : Int) = ((a / b : Nat) : Int) := (Int.natCast_ediv a b).symm
  simp only [hne, Bool.false_eq_true, ↓reduceIte, hpos]
  change (if -(2^31 : Int) ≤ (a : Int) / (b : Int) && (a : Int) / (b : Int) < 2^31 then
      Except.ok (Expr.Scalar.integer ((a : Int) / (b : Int)))
    else Except.error "signed int32 overflow") = _
  rw [hdiv]
  have hcond : (-(2^31 : Int) ≤ ((a / b : Nat) : Int) && ((a / b : Nat) : Int) < 2^31) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨le_trans (by decide) (Int.natCast_nonneg (a / b)), Int.ofNat_lt.mpr h31⟩
  rw [if_pos hcond]

private theorem eval_mod_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hb : 0 < b) (h31 : a % b < 2^31) :
    Expr.eval f (.binary .mod x y) = .ok (.integer (a % b : Nat)) := by
  rw [eval_mod_int hx hy]
  have hne : ((b : Int) == 0) = Bool.false := by rw [beq_eq_false_iff_ne]; omega
  have hpos : (b : Int) > 0 := by omega
  have hrem : (a : Int) - (b : Int) * ((a : Int) / (b : Int)) = ((a % b : Nat) : Int) := by
    have hdiv : (a : Int) / (b : Int) = ((a / b : Nat) : Int) := (Int.natCast_ediv a b).symm
    rw [hdiv]
    have hmul : (b : Int) * ((a / b : Nat) : Int) = ((b * (a / b) : Nat) : Int) :=
      (Int.natCast_mul b (a / b)).symm
    rw [hmul]
    have hdm := Nat.div_add_mod a b
    omega
  simp only [hne, Bool.false_eq_true, ↓reduceIte, hpos, hrem]
  rw [if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]

private theorem eval_min_nat {f : Expr.Frame} {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (h31 : min a b < 2^31) :
    Expr.eval f (.call `T.min [.pos x, .pos y]) = .ok (.integer (min a b : Nat)) := by
  rw [eval_min_int hx hy]
  have hmin : min (a : Int) (b : Int) = ((min a b : Nat) : Int) := by
    by_cases hle : a ≤ b
    · rw [Nat.min_eq_left hle, Int.min_eq_left (Int.ofNat_le.mpr hle)]
    · have hgt : b ≤ a := Nat.le_of_lt (Nat.not_le.mp hle)
      rw [Nat.min_eq_right hgt, Int.min_eq_right (Int.ofNat_le.mpr hgt)]
  rw [hmin, if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]

private theorem step_assign_fresh_var {f : Expr.Frame} {id : Name} {x : Value} {v : Int}
    (hfx : id ∉ f.fixed) (hlu : f.names.lookup id = none)
    (heval : Expr.eval f x = .ok (.integer v)) :
    Expr.step f (.assign (.variable id) x) = .ok { f with names := (id, .integer v) :: f.names } := by
  unfold Expr.step
  dsimp only
  rw [heval]
  dsimp only [bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp [hfx, hlu, bind, Except.bind, pure, Except.pure]

/-- UNSIGNED (#2596). Exact equivalence between `evalSwizzle2d` and executing K19's 6-statement
`swizzle_2d` macro body (`swizzle2dMacroStmts G`) step-by-step through frozen `Expr.step`. -/
theorem evalSwizzle2d_eq_macro_steps {tileId numPidM numPidN G : Nat} {pidM pidN : Int}
    (σ : DistState) (fl : Option Expr.Floats)
    (h : evalSwizzle2d (tileId : Int) (numPidM : Int) (numPidN : Int) (G : Int) =
      .ok (pidM, pidN)) :
    let f0 : Expr.Frame :=
      ⟨σ, [(`tile_id, .integer tileId), (`num_pid_m, .integer numPidM),
           (`num_pid_n, .integer numPidN)], [], fl⟩
    ∃ f', (swizzle2dMacroStmts G).foldlM Expr.step f0 = .ok f' ∧
      f'.memory = σ ∧
      f'.names.lookup `pid_m = some (.integer pidM) ∧
      f'.names.lookup `pid_n = some (.integer pidN) := by
  obtain ⟨hM, hN, hG, _, htlt, ht31, hM31, hN31, hG31, hS31, rfl, rfl⟩ := evalSwizzle2d_ok_elim h
  have hM' : 0 < numPidM := by omega
  have hN' : 0 < numPidN := by omega
  have hG' : 0 < G := by omega
  have htlt' : tileId < numPidM * numPidN := by
    have : ((numPidM * numPidN : Nat) : Int) = (numPidM : Int) * (numPidN : Int) :=
      Int.natCast_mul numPidM numPidN
    omega
  have hS31' : G * numPidN < 2^31 := by
    have : ((G * numPidN : Nat) : Int) = (G : Int) * (numPidN : Int) := Int.natCast_mul G numPidN
    omega
  have ht31' : tileId < 2^31 := by omega
  have hM31' : numPidM < 2^31 := by omega
  have hG31' : G < 2^31 := by omega
  set S := G * numPidN
  have hS : 0 < S := Nat.mul_pos hG' hN'
  set g := tileId / S
  have hg31 : g < 2^31 := Nat.lt_of_le_of_lt (Nat.div_le_self tileId S) ht31'
  set firstM := g * G
  have hfirst_lt : firstM < numPidM := by
    have hmul : g * S ≤ tileId := Nat.div_mul_le_self tileId S
    by_contra hge
    have h1 : numPidM ≤ firstM := Nat.not_lt.mp hge
    have h2 : numPidM * numPidN ≤ firstM * numPidN := Nat.mul_le_mul_right numPidN h1
    have h3 : firstM * numPidN = g * S := by simp [firstM, S, Nat.mul_assoc]
    omega
  have hfirst31 : firstM < 2^31 := Nat.lt_trans hfirst_lt hM31'
  set gs := min (numPidM - firstM) G
  have hgs_pos : 0 < gs := by simp only [gs]; omega
  have hgs31 : gs < 2^31 := by simp only [gs]; omega
  have hbn := swizzle2dNat_bounds hG' hN' htlt'
  have hpm_eq : firstM + tileId % gs = (swizzle2dNat G numPidM numPidN tileId).1 := rfl
  have hpn_eq : tileId % S / gs = (swizzle2dNat G numPidM numPidN tileId).2 := rfl
  have hpm31 : firstM + tileId % gs < 2^31 := by omega
  have hpn31 : tileId % S / gs < 2^31 := by omega
  intro f0
  -- Step 1: num_pid_in_group = G * num_pid_n
  have hs1 : Expr.step f0 (.assign (.variable `num_pid_in_group)
      (.binary .mul (.integer G) (.ident `num_pid_n))) =
      .ok { f0 with names := (`num_pid_in_group, .integer S) :: f0.names } :=
    step_assign_fresh_var (by simp [f0]) rfl
      (eval_mul_nat (eval_lit_nat f0 hG31') (eval_ident_of_lookup f0 rfl) hS31')
  set f1 : Expr.Frame := { f0 with names := (`num_pid_in_group, .integer S) :: f0.names }
  -- Step 2: group_id = tile_id // num_pid_in_group
  have hs2 : Expr.step f1 (.assign (.variable `group_id)
      (.binary .floorDiv (.ident `tile_id) (.ident `num_pid_in_group))) =
      .ok { f1 with names := (`group_id, .integer g) :: f1.names } :=
    step_assign_fresh_var (by simp [f1, f0]) rfl
      (eval_fdiv_nat (eval_ident_of_lookup f1 rfl) (eval_ident_of_lookup f1 rfl) hS hg31)
  set f2 : Expr.Frame := { f1 with names := (`group_id, .integer g) :: f1.names }
  -- Step 3: first_pid_m = group_id * G
  have hs3 : Expr.step f2 (.assign (.variable `first_pid_m)
      (.binary .mul (.ident `group_id) (.integer G))) =
      .ok { f2 with names := (`first_pid_m, .integer firstM) :: f2.names } :=
    step_assign_fresh_var (by simp [f2, f1, f0]) rfl
      (eval_mul_nat (eval_ident_of_lookup f2 rfl) (eval_lit_nat f2 hG31') hfirst31)
  set f3 : Expr.Frame := { f2 with names := (`first_pid_m, .integer firstM) :: f2.names }
  -- Step 4: group_size_m = T.min(num_pid_m - first_pid_m, G)
  have hs4 : Expr.step f3 (.assign (.variable `group_size_m)
      (.call `T.min [.pos (.binary .sub (.ident `num_pid_m) (.ident `first_pid_m)), .pos (.integer G)])) =
      .ok { f3 with names := (`group_size_m, .integer gs) :: f3.names } :=
    step_assign_fresh_var (by simp [f3, f2, f1, f0]) rfl
      (eval_min_nat
        (eval_sub_nat (eval_ident_of_lookup f3 rfl) (eval_ident_of_lookup f3 rfl)
          (Nat.le_of_lt hfirst_lt) (by omega))
        (eval_lit_nat f3 hG31') hgs31)
  set f4 : Expr.Frame := { f3 with names := (`group_size_m, .integer gs) :: f3.names }
  -- Step 5: pid_m = first_pid_m + (tile_id % group_size_m)
  have hs5 : Expr.step f4 (.assign (.variable `pid_m)
      (.binary .add (.ident `first_pid_m) (.binary .mod (.ident `tile_id) (.ident `group_size_m)))) =
      .ok { f4 with names := (`pid_m, .integer (firstM + tileId % gs : Nat)) :: f4.names } :=
    step_assign_fresh_var (by simp [f4, f3, f2, f1, f0]) rfl
      (eval_add_nat (eval_ident_of_lookup f4 rfl)
        (eval_mod_nat (eval_ident_of_lookup f4 rfl) (eval_ident_of_lookup f4 rfl) hgs_pos
          (Nat.lt_trans (Nat.mod_lt tileId hgs_pos) hgs31))
        hpm31)
  set f5 : Expr.Frame := { f4 with names := (`pid_m, .integer (firstM + tileId % gs : Nat)) :: f4.names }
  -- Step 6: pid_n = (tile_id % num_pid_in_group) // group_size_m
  have hs6 : Expr.step f5 (.assign (.variable `pid_n)
      (.binary .floorDiv (.binary .mod (.ident `tile_id) (.ident `num_pid_in_group)) (.ident `group_size_m))) =
      .ok { f5 with names := (`pid_n, .integer (tileId % S / gs : Nat)) :: f5.names } :=
    step_assign_fresh_var (by simp [f5, f4, f3, f2, f1, f0]) rfl
      (eval_fdiv_nat
        (eval_mod_nat (eval_ident_of_lookup f5 rfl) (eval_ident_of_lookup f5 rfl) hS
          (Nat.lt_trans (Nat.mod_lt tileId hS) hS31'))
        (eval_ident_of_lookup f5 rfl) hgs_pos hpn31)
  set f6 : Expr.Frame := { f5 with names := (`pid_n, .integer (tileId % S / gs : Nat)) :: f5.names }
  refine ⟨f6, ?_, rfl, ?_, ?_⟩
  · simp only [swizzle2dMacroStmts, List.foldlM, bind, Except.bind, pure, Except.pure,
      hs1, hs2, hs3, hs4, hs5, hs6]
  · change some (Expr.Scalar.integer (firstM + tileId % gs : Nat)) = _
    simp [hpm_eq]
  · change some (Expr.Scalar.integer (tileId % S / gs : Nat)) = _
    simp [hpn_eq]

/-! ## 4. Local frame step, zero-write `Fx`, and `Fx.Sound` -/

/-- UNSIGNED (#2596). Bind one signed `int32` variable in `f`, enforcing the exact fixed-name
shadowing and scalar-dtype-stability checks of `Expr.assign`. Preserves `f.memory`. -/
def bindIntVar (f : Expr.Frame) (id : Name) (v : Int) : Except String Expr.Frame :=
  if id ∈ f.fixed then .error s!"assignment shadows buffer or launch binder {id}"
  else match f.names.lookup id with
    | none | some (.integer _) => .ok { f with names := (id, .integer v) :: f.names }
    | some _ => .error "scalar assignment changes its dtype"

/-- UNSIGNED (#2596). `bindIntVar` agrees identically with `Expr.step` on any non-negative `int32`
literal (`0 ≤ v < 2^31`). -/
theorem bindIntVar_eq_exprStep (f : Expr.Frame) (id : Name) {v : Nat} (hv : v < 2^31) :
    bindIntVar f id (v : Int) = Expr.step f (.assign (.variable id) (.integer v)) := by
  unfold bindIntVar Expr.step
  dsimp only
  rw [eval_lit_nat f hv]
  dsimp only [bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  by_cases hfx : id ∈ f.fixed
  · simp [hfx, bind, Except.bind]
  · simp only [hfx, ↓reduceIte]
    cases hlu : f.names.lookup id with
    | none => simp [bind, Except.bind, pure, Except.pure]
    | some old =>
      cases old <;> simp [bind, Except.bind, pure, Except.pure]

private theorem bindIntVar_memory {f g : Expr.Frame} {id : Name} {v : Int}
    (h : bindIntVar f id v = .ok g) : g.memory = f.memory := by
  unfold bindIntVar at h
  by_cases hfx : id ∈ f.fixed
  · simp [hfx] at h
  · simp only [hfx, ↓reduceIte] at h
    cases hlu : f.names.lookup id with
    | none => rw [hlu] at h; cases h; rfl
    | some old =>
      rw [hlu] at h
      cases old with
      | integer _ => cases h; rfl
      | _ => cases h

private theorem bindIntVar_scoped {a : Agent} {f g : Expr.Frame} {id : Name} {v : Int}
    (hs : Expr.Scoped a f.names) (h : bindIntVar f id v = .ok g) : Expr.Scoped a g.names := by
  unfold bindIntVar at h
  by_cases hfx : id ∈ f.fixed
  · simp [hfx] at h
  · simp only [hfx, ↓reduceIte] at h
    cases hlu : f.names.lookup id with
    | none =>
      rw [hlu] at h; cases h
      intro n r hm
      rcases List.mem_cons.mp hm with h0 | hm
      · cases h0
      · exact hs n r hm
    | some old =>
      rw [hlu] at h
      cases old with
      | integer _ =>
        cases h
        intro n r hm
        rcases List.mem_cons.mp hm with h0 | hm
        · cases h0
        · exact hs n r hm
      | _ => cases h

private theorem bindIntVar_congr (f : Expr.Frame) (σ : DistState) (id : Name) (v : Int) :
    bindIntVar { f with memory := σ } id v =
      (fun g => { g with memory := σ }) <$> bindIntVar f id v := by
  unfold bindIntVar
  by_cases hfx : id ∈ f.fixed
  · simp [hfx]
  · simp only [hfx, ↓reduceIte]
    cases f.names.lookup id with
    | none => rfl
    | some old => cases old <;> rfl

/-- UNSIGNED (#2596). Require an evaluated argument to be a signed `int32` `.integer` scalar. -/
def requireInt32Arg : Expr.Scalar → Except String Int
  | .integer i => .ok i
  | _ => .error nonIntArgRefusal

/-- UNSIGNED (#2596). Execute one `swizzle_2d` / `T.swizzle_2d` statement against `f`, returning
the updated frame with `(dstN, .integer pidN) :: (dstM, .integer pidM) :: f.names` and unchanged
`f.memory`, or an exact refusal string on any unmodeled form. -/
def stepSwizzle2d (f : Expr.Frame) (s : Statement) : Except String Expr.Frame := do
  let call ← parseSwizzle2dStmt s
  let tileId ← requireInt32Arg (← Expr.eval f call.tileId)
  let numPidM ← requireInt32Arg (← Expr.eval f call.numPidM)
  let numPidN ← requireInt32Arg (← Expr.eval f call.numPidN)
  let groupSizeM ← requireInt32Arg (← Expr.eval f call.groupSizeM)
  let (pidM, pidN) ← evalSwizzle2d tileId numPidM numPidN groupSizeM
  let f1 ← bindIntVar f call.dstM pidM
  bindIntVar f1 call.dstN pidN

/-- UNSIGNED (#2596). Read footprint of a `swizzle_2d` statement (the union of `Expr.evalReads`
of its 4 argument expressions; empty on scalar arguments or unparsed statements). -/
def swizzle2dReads (f : Expr.Frame) (s : Statement) : Set Addr :=
  match parseSwizzle2dStmt s with
  | .error _ => ∅
  | .ok call =>
    Expr.evalReads f call.tileId ∪ Expr.evalReads f call.numPidM ∪
      Expr.evalReads f call.numPidN ∪ Expr.evalReads f call.groupSizeM

/-- UNSIGNED (#2596). Zero-write `Fx` for a `swizzle_2d` / `T.swizzle_2d` statement. -/
def swizzle2dStmtFx (s : Statement) : Fx where
  run f := stepSwizzle2d f s
  reads f := swizzle2dReads f s
  writes _ := ∅

/-- UNSIGNED (#2596). `swizzle2dStmtFx` has an empty write footprint on every frame. -/
theorem swizzle2dStmtFx_writes_empty (s : Statement) (f : Expr.Frame) :
    (swizzle2dStmtFx s).writes f = ∅ := rfl

/-- UNSIGNED (#2596). On scalar arguments with empty `Expr.evalReads`, `swizzle2dStmtFx` has an
empty read footprint as well as an empty write footprint. -/
theorem swizzle2dStmtFx_reads_empty_of_scalar (s : Statement) (f : Expr.Frame)
    (h : ∀ call, parseSwizzle2dStmt s = .ok call →
      Expr.evalReads f call.tileId = ∅ ∧ Expr.evalReads f call.numPidM = ∅ ∧
      Expr.evalReads f call.numPidN = ∅ ∧ Expr.evalReads f call.groupSizeM = ∅) :
    (swizzle2dStmtFx s).reads f = ∅ := by
  show swizzle2dReads f s = ∅
  unfold swizzle2dReads
  cases hp : parseSwizzle2dStmt s with
  | error _ => rfl
  | ok call =>
    obtain ⟨h1, h2, h3, h4⟩ := h call hp
    simp [h1, h2, h3, h4]

/-- UNSIGNED (#2596). Non-int32 evaluated argument fails `stepSwizzle2d` with `nonIntArgRefusal`. -/
theorem stepSwizzle2d_non_int_arg_refused {f : Expr.Frame} {s : Statement} {call : Swizzle2dCall}
    {v : Expr.Scalar}
    (hp : parseSwizzle2dStmt s = .ok call)
    (ht : Expr.eval f call.tileId = .ok v)
    (hni : ∀ i, v ≠ .integer i) :
    stepSwizzle2d f s = .error nonIntArgRefusal := by
  unfold stepSwizzle2d
  rw [hp]
  dsimp only [bind, Except.bind]
  rw [ht]
  dsimp only [bind, Except.bind]
  cases v with
  | integer i => exact absurd rfl (hni i)
  | _ => rfl

private theorem agree_mono {S T : Set Addr} {σ₁ σ₂ : DistState} (h : S ⊆ T)
    (ht : DistState.AgreesOn T σ₁ σ₂) : DistState.AgreesOn S σ₁ σ₂ :=
  fun p hp => ht p (h hp)

/-- UNSIGNED (#2596). Footprint soundness (`Fx.Sound`) of `swizzle2dStmtFx`: preserves `Scoped`,
touches zero memory cells (`writes = ∅`), is trivially `Within`, and is determined by
`swizzle2dReads`. -/
theorem swizzle2dStmtFx_sound (ctx : Worker) (s : Statement) : (swizzle2dStmtFx s).Sound ctx where
  keeps f f' hs hrun := by
    unfold swizzle2dStmtFx stepSwizzle2d at hrun
    dsimp only at hrun
    obtain ⟨call, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨⟨pidM, pidN⟩, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨f1, hf1, hf2⟩ := Expr.bind_ok hrun
    exact bindIntVar_scoped (bindIntVar_scoped hs hf1) hf2
  frame f f' hrun p _ := by
    unfold swizzle2dStmtFx stepSwizzle2d at hrun
    dsimp only at hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨⟨_, _⟩, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨f1, hf1, hf2⟩ := Expr.bind_ok hrun
    rw [bindIntVar_memory hf2, bindIntVar_memory hf1]
  within f f' _ hrun := by
    unfold swizzle2dStmtFx stepSwizzle2d at hrun
    dsimp only at hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨_, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨⟨_, _⟩, -, hrun⟩ := Expr.bind_ok hrun
    obtain ⟨f1, hf1, hf2⟩ := Expr.bind_ok hrun
    rw [bindIntVar_memory hf2, bindIntVar_memory hf1]
    exact ⟨f.memory.view ctx.agent, (f.memory.setView_view ctx.agent).symm⟩
  determine f σ hag hl := by
    show swizzle2dReads { f with memory := σ } s = swizzle2dReads f s ∧
      (∅ : Set Addr) = ∅ ∧
      ∀ f', stepSwizzle2d f s = .ok f' →
        ∃ τ, stepSwizzle2d { f with memory := σ } s = .ok { f' with memory := τ } ∧
          DistState.AgreesOn ∅ f'.memory τ ∧ DistState.SameLocal ctx.agent f'.memory τ
    cases hp : parseSwizzle2dStmt s with
    | error e =>
      refine ⟨by simp [swizzle2dReads, hp], rfl, fun f' hrun => ?_⟩
      simp [stepSwizzle2d, hp, bind, Except.bind] at hrun
    | ok call =>
      have hreads : swizzle2dReads f s =
          Expr.evalReads f call.tileId ∪ Expr.evalReads f call.numPidM ∪
            Expr.evalReads f call.numPidN ∪ Expr.evalReads f call.groupSizeM := by
        simp [swizzle2dReads, hp]
      dsimp only [swizzle2dStmtFx] at hag
      rw [hreads] at hag
      have h1 := Expr.eval_congr f σ call.tileId
        (agree_mono (fun p hp' => Or.inl (Or.inl (Or.inl hp'))) hag)
      have h2 := Expr.eval_congr f σ call.numPidM
        (agree_mono (fun p hp' => Or.inl (Or.inl (Or.inr hp'))) hag)
      have h3 := Expr.eval_congr f σ call.numPidN
        (agree_mono (fun p hp' => Or.inl (Or.inr hp')) hag)
      have h4 := Expr.eval_congr f σ call.groupSizeM
        (agree_mono (fun p hp' => Or.inr hp') hag)
      refine ⟨?_, rfl, fun f' hrun => ?_⟩
      · simp [swizzle2dReads, hp, h1.2, h2.2, h3.2, h4.2]
      · unfold stepSwizzle2d at hrun ⊢
        rw [hp] at hrun ⊢
        simp only [bind, Except.bind] at hrun ⊢
        rw [h1.1, h2.1, h3.1, h4.1]
        obtain ⟨v1, hv1, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨t1, ht1, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨v2, hv2, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨t2, ht2, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨v3, hv3, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨t3, ht3, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨v4, hv4, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨t4, ht4, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨⟨pm, pn⟩, hev, hrun⟩ := Expr.bind_ok hrun
        obtain ⟨f1, hf1, hf2⟩ := Expr.bind_ok hrun
        have hm1 : f1.memory = f.memory := bindIntVar_memory hf1
        have hm2 : f'.memory = f.memory := (bindIntVar_memory hf2).trans hm1
        refine ⟨σ, ?_, fun _ hp' => hp'.elim, by rw [hm2]; exact hl⟩
        simp only [hv1, ht1, hv2, ht2, hv3, ht3, hv4, ht4, hev]
        rw [bindIntVar_congr f σ call.dstM pm, hf1]
        dsimp only [Functor.map, Except.map]
        rw [bindIntVar_congr f1 σ call.dstN pn, hf2]
        rfl

/-! ## 5. Statement and statement-list `Fx` with `swizzle_2d` -/

mutual
/-- UNSIGNED (#2596). Additive local statement `Fx` extending frozen `stmtFx` with `swizzle_2d` /
`T.swizzle_2d` (including inside local `.branch` arms). Statements without `swizzle_2d` delegate
identically to frozen `stmtFx`. `swizzle_2d` inside a loop, kernel, or role fails closed with
`nestedSwizzle2dRefusal`. -/
noncomputable def stmtFxWithSwizzle2d (ctx : Worker) (s : Statement)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  if !hasSwizzle2dS s then stmtFx ctx s lib
  else match s with
  | .branch c yes no =>
    Fx.cond (Expr.eval · c) (Expr.evalReads · c) fun
      | .boolean Bool.true => stmtsFxWithSwizzle2d ctx yes lib
      | .boolean Bool.false => stmtsFxWithSwizzle2d ctx no lib
      | _ => Fx.fail "expected a boolean condition"
  | _ =>
    if isSwizzle2dStmt s then swizzle2dStmtFx s
    else Fx.fail nestedSwizzle2dRefusal
termination_by sizeOf s
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Additive local statement-list `Fx` extending frozen `stmtsFx` with
`swizzle_2d` / `T.swizzle_2d`. -/
noncomputable def stmtsFxWithSwizzle2d (ctx : Worker) (ss : List Statement)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match ss with
  | [] => Fx.ok
  | s :: rest => Fx.seq (stmtFxWithSwizzle2d ctx s lib) (stmtsFxWithSwizzle2d ctx rest lib)
termination_by sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). On any statement without `swizzle_2d`, `stmtFxWithSwizzle2d` equals frozen
`stmtFx` identically. -/
theorem stmtFxWithSwizzle2d_of_not_hasSwizzle2d (ctx : Worker) (s : Statement)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : hasSwizzle2dS s = Bool.false) :
    stmtFxWithSwizzle2d ctx s lib = stmtFx ctx s lib := by
  rw [stmtFxWithSwizzle2d.eq_def]
  simp [h]

/-- UNSIGNED (#2596). On any statement list without `swizzle_2d`, `stmtsFxWithSwizzle2d` equals
frozen `stmtsFx` identically. -/
theorem stmtsFxWithSwizzle2d_of_not_hasSwizzle2d (ctx : Worker) (ss : List Statement)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : hasSwizzle2dL ss = Bool.false) :
    stmtsFxWithSwizzle2d ctx ss lib = stmtsFx ctx ss lib := by
  induction ss with
  | nil => rw [stmtsFxWithSwizzle2d.eq_def]; rfl
  | cons s rest ih =>
    simp only [hasSwizzle2dL, Bool.or_eq_false_iff] at h
    rw [stmtsFxWithSwizzle2d.eq_def]
    dsimp only
    rw [stmtFxWithSwizzle2d_of_not_hasSwizzle2d ctx s lib h.1, ih h.2]
    rfl

mutual
/-- UNSIGNED (#2596). Footprint soundness (`Fx.Sound`) of `stmtFxWithSwizzle2d`. -/
theorem stmtFxWithSwizzle2d_sound_lib (ctx : Worker) {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (s : Statement) :
    (stmtFxWithSwizzle2d ctx s lib).Sound ctx := by
  rw [stmtFxWithSwizzle2d.eq_def]
  by_cases hsw : hasSwizzle2dS s = Bool.false
  · simp only [hsw, Bool.not_false, ↓reduceIte]
    exact stmtFx_sound_lib ctx hk ha s
  · simp only [Bool.not_eq_true']
    rw [if_neg hsw]
    cases s with
    | branch c yes no =>
      dsimp only
      refine Fx.cond_sound (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩)
        fun r _ => ?_
      cases r with
      | boolean b =>
        cases b
        · exact stmtsFxWithSwizzle2d_sound_lib ctx hk ha no
        · exact stmtsFxWithSwizzle2d_sound_lib ctx hk ha yes
      | _ => exact Fx.fail_sound _ _
    | _ =>
      dsimp only
      split
      · exact swizzle2dStmtFx_sound ctx _
      · exact Fx.fail_sound _ _
termination_by sizeOf s
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Footprint soundness (`Fx.Sound`) of `stmtsFxWithSwizzle2d`. -/
theorem stmtsFxWithSwizzle2d_sound_lib (ctx : Worker) {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (ss : List Statement) :
    (stmtsFxWithSwizzle2d ctx ss lib).Sound ctx := by
  cases ss with
  | nil =>
    rw [stmtsFxWithSwizzle2d.eq_def]
    exact Fx.ok_sound _
  | cons s rest =>
    rw [stmtsFxWithSwizzle2d.eq_def]
    dsimp only
    exact Fx.seq_sound (stmtFxWithSwizzle2d_sound_lib ctx hk ha s)
      (stmtsFxWithSwizzle2d_sound_lib ctx hk ha rest)
termination_by sizeOf ss
decreasing_by all_goals decreasing_tactic
end

end Swizzle2dCut

/-! ## 6. Composed `Nested` layer (`Swizzle2dCut` + `Uint32GuardCut` + `Uint32StoreCut`) -/

namespace Nested

private def blockedSwizzle2d (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- UNSIGNED (#2596). Plain non-branch walker step extending `Nested.plain` with
`Swizzle2dCut.stmtFxWithSwizzle2d`. -/
noncomputable def plainWithSwizzle2d (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Cursor.site signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (Cursor.site signals) s then .fail loopRefusal
  else .seq (Swizzle2dCut.stmtFxWithSwizzle2d ctx s lib) K

mutual
/-- UNSIGNED (#2596). Statement walker composing `Swizzle2dCut` with `Uint32GuardCut` and nested
communication sites. -/
noncomputable def walkSWithSwizzle2dAndUint32Guard : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.site signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else
      match Uint32GuardCut.uint32CastGuard? c with
      | some g =>
        .cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
          (Uint32GuardCut.guardReads · g) fun
            | Bool.true => walkLWithSwizzle2dAndUint32Guard yes after K lib
            | Bool.false => walkLWithSwizzle2dAndUint32Guard no after K lib
      | none =>
        if Macro.anyNestedList (Cursor.site signals) yes ||
            Macro.anyNestedList (Cursor.site signals) no ||
            Uint32GuardCut.hasUint32GuardList yes ||
            Uint32GuardCut.hasUint32GuardList no ||
            Swizzle2dCut.hasSwizzle2dL yes ||
            Swizzle2dCut.hasSwizzle2dL no then
          .cond (Expr.eval · c) (Expr.evalReads · c) fun
            | .boolean Bool.true => walkLWithSwizzle2dAndUint32Guard yes after K lib
            | .boolean Bool.false => walkLWithSwizzle2dAndUint32Guard no after K lib
            | _ => .fail "expected a boolean condition"
        else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithSwizzle2d ctx signals chk s after K lib

/-- UNSIGNED (#2596). Statement-list walker composing `Swizzle2dCut` with `Uint32GuardCut`. -/
noncomputable def walkLWithSwizzle2dAndUint32Guard : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithSwizzle2dAndUint32Guard s (ss ++ after)
      (walkLWithSwizzle2dAndUint32Guard ss after K lib) lib
end

/-- UNSIGNED (#2596). Induction principle for `walkLWithSwizzle2dAndUint32Guard`. -/
theorem walkLWithSwizzle2dAndUint32Guard_rec_lib (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.site signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after →
      P (.seq (Swizzle2dCut.stmtFxWithSwizzle2d ctx s lib) K) (s :: after))
    (branchStep : ∀ c yes no after K, P K after →
      P (.seq (stmtFx ctx (.branch c yes no) lib) K) (.branch c yes no :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithSwizzle2dAndUint32Guard ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithSwizzle2dAndUint32Guard ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (uint32Branch : ∀ c g yes no after K (k : Bool → Walk),
      Uint32GuardCut.uint32CastGuard? c = some g →
      (∀ b : Bool, k b =
        walkLWithSwizzle2dAndUint32Guard ctx signals chk (if b then yes else no) after K lib) →
      (∀ b : Bool, P (walkLWithSwizzle2dAndUint32Guard ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
        (Uint32GuardCut.guardReads · g) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after →
      P (walkLWithSwizzle2dAndUint32Guard ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithSwizzle2dAndUint32Guard ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithSwizzle2dAndUint32Guard ctx signals chk s (ss ++ after)
      (walkLWithSwizzle2dAndUint32Guard ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithSwizzle2dAndUint32Guard]
      split
      · exact leaf _ _ (by assumption)
      · cases hg : Uint32GuardCut.uint32CastGuard? c with
        | some g =>
          dsimp only
          refine uint32Branch c g yes no _ _ _ hg (fun b => by cases b <;> rfl) (fun b => ?_)
          have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
        | none =>
          dsimp only
          split
          · refine branch c yes no _ _ _ (fun b => by cases b <;> rfl)
              (fun v hv => ?_) (fun b => ?_)
            · cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl
            · have hy : sizeOf yes < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              have hno : sizeOf no < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              cases b
              · exact ih _ hno no rfl _ _ hss
              · exact ih _ hy yes rfl _ _ hss
          · exact branchStep _ _ _ _ _ hss
    all_goals
      simp only [walkSWithSwizzle2dAndUint32Guard, plainWithSwizzle2d]
      split
      · exact leaf _ _ (by assumption)
      split
      · exact fail _ _
      · exact step _ _ _ hss

end

/-- UNSIGNED (#2596). Cursor walk composing `Swizzle2dCut` with `Uint32GuardCut` and
`Uint32StoreCut`. Whenever `p.code` contains no `swizzle_2d` statement, delegates identically to
`Nested.walkWithUint32GuardAndStore`. -/
noncomputable def walkWithSwizzle2dAndUint32GuardAndStore (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Swizzle2dCut.hasSwizzle2dL p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithSwizzle2dAndUint32Guard ctx p.signals
        (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p) p.todo []
        (.leaf (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p []) []) lib)
  else
    walkWithUint32GuardAndStore ctx layout p lib

/-- UNSIGNED (#2596). Nested-branch `AgentProgram` composing `Swizzle2dCut`, `Uint32GuardCut`,
and `Uint32StoreCut`. -/
noncomputable def programWithSwizzle2dAndUint32GuardAndStore (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p =>
      (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).fx.segment ctx
        (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p =>
      (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
          fr.1).toOption.getD .finish

/-- UNSIGNED (#2596). Per-thread TileScale launch composing `Swizzle2dCut`, `Uint32GuardCut`, and
`Uint32StoreCut` with `Ops.threadLibraryAt`, preserving `Nested.threadLaunchAt`'s `start`. -/
noncomputable def threadLaunchAtWithSwizzle2dAndUint32GuardAndStore (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Nested.threadLaunchAt plan env σ threads body signals floats
  { base with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then
          programWithSwizzle2dAndUint32GuardAndStore a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
        else blockedSwizzle2d actor
      | none => blockedSwizzle2d actor }

/-! ### Soundness, frame preservation, and frozen agreement -/

private theorem checkWith_memory_sw (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) (σ : DistState) :
    checkWith res ctx layout p r { f with memory := σ } = checkWith res ctx layout p r f := rfl

/-- UNSIGNED (#2596). Footprint soundness (`Walk.Sound`) of
`Nested.walkWithSwizzle2dAndUint32GuardAndStore`. -/
theorem walkWithSwizzle2dAndUint32GuardAndStore_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).Sound ctx := by
  unfold walkWithSwizzle2dAndUint32GuardAndStore
  split
  · refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithSwizzle2dAndUint32Guard_rec_lib ctx p.signals
      (checkWith Cursor.resolveCutWithUint32GuardAndStore ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWith_memory_sw _ ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (Swizzle2dCut.stmtFxWithSwizzle2d_sound_lib ctx hk ha s) hK)
      (fun c yes no _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha (.branch c yes no)) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ g _ _ _ _ k _ hb hP => ?_)
      p.todo [] _
      (Walk.leaf_sound (checkWith_memory_sw _ ctx layout p []) [])
    · refine Walk.cond_sound (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩)
        fun v => ?_
      cases v with
      | boolean b => rw [hb b]; exact hP b
      | _ => rw [hv _ (fun b h => by cases h)]; exact Walk.fail_sound _ _
    · refine Walk.cond_sound
        (fun f σ h => Uint32GuardCut.evalLocalUint32CastCond_congr ctx f σ g h)
        fun b => by rw [hb b]; exact hP b
  · exact walkWithUint32GuardAndStore_sound_lib hk ha layout p

private theorem blocked_footprintSound (a : Agent) :
    (Segment.mk a (fun _ => none) (fun _ => ∅) (fun _ => ∅)).FootprintSound where
  frame _ _ h := by cases h
  confined _ _ h := by cases h
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ h => by cases h⟩

/-- UNSIGNED (#2596). Footprint soundness (`FootprintSound`) of
`Nested.programWithSwizzle2dAndUint32GuardAndStore`. -/
theorem programWithSwizzle2dAndUint32GuardAndStore_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error e => exact blocked_footprintSound ctx.agent
  | ok p =>
    exact (walkWithSwizzle2dAndUint32GuardAndStore_sound_lib hk ha layout p).fx.segment
      (p.frame (.single default)) (hs p rfl)

/-- UNSIGNED (#2596). Default-library `FootprintSound` of
`Nested.programWithSwizzle2dAndUint32GuardAndStore`. -/
theorem programWithSwizzle2dAndUint32GuardAndStore_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithSwizzle2dAndUint32GuardAndStore ctx layout).segment pc).FootprintSound :=
  programWithSwizzle2dAndUint32GuardAndStore_sound_lib (contractsSound ctx) ha layout pc hs

/-- UNSIGNED (#2596). Frame theorem for `Nested.programWithSwizzle2dAndUint32GuardAndStore`:
stepping a segment preserves every cell outside `segment.writes`, preserves read/write footprints,
depends only on `segment.reads` and `SameLocal ctx.agent`, and `next` agrees across matching
states. -/
theorem programWithSwizzle2dAndUint32GuardAndStore_frame {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).run σ =
      some σ')
    (hag : DistState.AgreesOn
      (((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ →
      σ'.cell q = σ.cell q) ∧
    ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).reads τ =
      ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).writes τ =
      ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).run τ =
      some τ' ∧
      DistState.AgreesOn
        (((programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p)).writes σ)
        σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).next (.ok p) τ =
      (programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).next (.ok p) σ := by
  have hws := walkWithSwizzle2dAndUint32GuardAndStore_sound_lib hk ha layout p
  have hsound := programWithSwizzle2dAndUint32GuardAndStore_sound_lib hk ha layout (.ok p)
    (fun _ hp => by cases hp; exact hs)
  obtain ⟨hr, hw, hdet⟩ := hsound.reads_determine σ τ hag hl
  have hwalkOk : ∃ g r, (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame σ) =
      .ok (g, r) ∧ g.memory = σ' := by
    change ((Prod.fst <$> (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run
      (p.frame σ)).toOption.map (·.memory)) = some σ' at hrun
    cases h : (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame σ) with
    | error e => rw [h] at hrun; cases hrun
    | ok gr =>
      rw [h] at hrun
      exact ⟨gr.1, gr.2, rfl, Option.some.inj hrun⟩
  obtain ⟨g, r, hgr, hgmem⟩ := hwalkOk
  obtain ⟨-, -, hfxdet⟩ := hws.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -, -⟩ := hfxdet g (by simp only [Walk.fx, hgr]; rfl)
  obtain ⟨g', hg'⟩ := hws.rest (p.frame σ) τ hag hl g r hgr
  change (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame τ) =
      .ok (g', r) at hg'
  have hg'eq : g' = { g with memory := υ } := by
    have h1 : (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).fx.run (p.frame τ) =
        .ok g' := by
      show Prod.fst <$> (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame τ) =
        .ok g'
      rw [hg']; rfl
    have h2 : (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).fx.run (p.frame τ) =
        .ok { g with memory := υ } := hυ
    exact Except.ok.inj (h1.symm.trans h2)
  subst hg'eq
  refine ⟨fun q hq => hsound.frame σ σ' hrun q hq, hr, hw, hdet σ' hrun, ?_⟩
  show ((walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
        fr.1).toOption.getD .finish =
    ((walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
        fr.1).toOption.getD .finish
  rw [hg', hgr]
  rfl

/-- UNSIGNED (#2596). Participating-thread program equation for
`Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore`. -/
theorem threadLaunchAtWithSwizzle2dAndUint32GuardAndStore_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithSwizzle2dAndUint32GuardAndStore plan env σ threads body signals floats).program
      a.threadAgent =
      programWithSwizzle2dAndUint32GuardAndStore a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp [threadLaunchAtWithSwizzle2dAndUint32GuardAndStore, h]

/-- UNSIGNED (#2596). Per-actor `FootprintSound` of
`Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore`. -/
theorem threadLaunchAtWithSwizzle2dAndUint32GuardAndStore_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithSwizzle2dAndUint32GuardAndStore plan env σ threads body signals
      floats).program actor).segment pc).FootprintSound := by
  unfold threadLaunchAtWithSwizzle2dAndUint32GuardAndStore
  dsimp only
  cases ht : threads actor with
  | none =>
    exact blocked_footprintSound actor
  | some a =>
    dsimp only
    by_cases heq : actor = a.threadAgent
    · rw [if_pos heq]
      exact programWithSwizzle2dAndUint32GuardAndStore_sound_lib
        (contractsSoundAt_threadLibraryAt a.worker plan) (thread_allocsScoped _ _ _)
        a.signalRegion pc (fun p hp => hs a p ht hp)
    · rw [if_neg heq]
      exact blocked_footprintSound actor

/-- UNSIGNED (#2596). On any cursor whose local prefix `p.code` contains no `swizzle_2d` statement,
`Nested.walkWithSwizzle2dAndUint32GuardAndStore` equals `Nested.walkWithUint32GuardAndStore`
identically. -/
theorem walkWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (h : Swizzle2dCut.hasSwizzle2dL p.code = Bool.false) :
    walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib =
      walkWithUint32GuardAndStore ctx layout p lib := by
  simp [walkWithSwizzle2dAndUint32GuardAndStore, h]

/-- UNSIGNED (#2596). On any cursor whose local prefix `p.code` contains no `swizzle_2d` statement,
`Nested.programWithSwizzle2dAndUint32GuardAndStore` agrees identically with
`Nested.programWithUint32GuardAndStore`. -/
theorem programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Swizzle2dCut.hasSwizzle2dL p.code = Bool.false) :
    (programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p) =
        (programWithUint32GuardAndStore ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).next (.ok p) σ =
        (programWithUint32GuardAndStore ctx layout lib).next (.ok p) σ := by
  have hw := walkWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d ctx layout p lib h
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).fx.segment ctx
        (p.frame (.single default)) =
      (walkWithUint32GuardAndStore ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hw]
  · show ((walkWithSwizzle2dAndUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
          fr.1).toOption.getD .finish =
      ((walkWithUint32GuardAndStore ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore ctx layout
          fr.1).toOption.getD .finish
    rw [hw]

/-- UNSIGNED (#2596). On any cursor with no `swizzle_2d`, no explicit `uint32 → int32` cast guard,
and no `T.st`, `Nested.programWithSwizzle2dAndUint32GuardAndStore` agrees identically with frozen
`Nested.program`. -/
theorem programWithSwizzle2dAndUint32GuardAndStore_of_not_swizzle_guard_st (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (hsw : Swizzle2dCut.hasSwizzle2dL p.code = Bool.false)
    (hg : Uint32GuardCut.hasUint32GuardList p.todo = Bool.false)
    (hst : Uint32StoreCut.hasStList p.todo = Bool.false) :
    (programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithSwizzle2dAndUint32GuardAndStore ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  have h1 := programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d ctx layout lib hsw
  have h2 := programWithUint32GuardAndStore_of_not_guard_and_st ctx layout lib hg hst
  exact ⟨h1.1.trans h2.1, fun σ => (h1.2 σ).trans (h2.2 σ)⟩

end Nested

/-! ## 7. Axiom audit -/

#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.swizzle2dNat_bounds
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.swizzle2dNat_bijective
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_ok_eq_nat
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_bounds
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_injective
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_surjective_in_range
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_eq_macro_steps
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_nonpos_dims_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_bid_oob_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.evalSwizzle2d_overflow_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.parseSwizzle2dStmt_bad_callee_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.parseSwizzle2dStmt_bad_lhs_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.parseSwizzle2dStmt_dup_lhs_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.stepSwizzle2d_non_int_arg_refused
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.bindIntVar_eq_exprStep
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.swizzle2dStmtFx_sound
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.stmtFxWithSwizzle2d_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.stmtsFxWithSwizzle2d_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.stmtFxWithSwizzle2d_of_not_hasSwizzle2d
#axiomsClean VeriTile.TileLang.Scale.Swizzle2dCut.stmtsFxWithSwizzle2d_of_not_hasSwizzle2d
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithSwizzle2dAndUint32GuardAndStore_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithSwizzle2dAndUint32GuardAndStore_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithSwizzle2dAndUint32GuardAndStore_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithSwizzle2dAndUint32GuardAndStore_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithSwizzle2dAndUint32GuardAndStore_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_hasSwizzle2d
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_swizzle_guard_st

end VeriTile.TileLang.Scale
