import VeriTile.Triton.Semantics.Step
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D2 V2 Proven Finite Lowering Adapter (#1139, decision cj option (b))

Fork-side reading and proven finite lowering of the two data-dependent runtime
`while` loops in `all_to_all_v_2d_kernel_v2` (`all_to_all_vdev_2d_offset.py`):

1. **Binary search (`D2:426–432`)**:
   `while left < right: mid = (left + right) // 2; mid_val = tl.load(store_offset + mid); ...`
   Proven exact iteration bound: `bsearchFuel nsplits = Nat.log2 nsplits + 1`
   for `nsplits > 0`, and `bsearchFuel nsplits ≤ 31` whenever `0 < nsplits < 2 ^ 31`.

2. **Cursor loop (`D2:436–456`)**:
   `while cur_token_pos < end_token and curr_task_idx < nsplits: ...; curr_task_idx += 1`
   Proven exact iteration bound: `cursorFuel currTaskIdx₀ nsplits = nsplits - currTaskIdx₀`,
   with strict variant decrease `nsplits - (curr_task_idx + 1) < nsplits - curr_task_idx`.

Both loops are lowered strictly into existing signed `VeriTile.Triton.Stmt`
constructs (`Stmt.forLoop`, `Stmt.forRangeDyn`, `Stmt.ifThen`) without modifying
any signed `VeriTile/` definition or frozen row.

Refusal controls prove both:
- adapter-level rejection (`Except.error`) for insufficient fuel, `nsplits = 0`,
  `nsplits ≥ 2 ^ 31` under the fixed 31-step cap, invalid initial bounds,
  fuel-register collisions, and unsupported `while` shapes (including V2's CPU
  polling loops at `D2:619/621`, a mutated binary search with `left = mid`, and
  a mutated cursor loop missing `curr_task_idx += 1`);
- universal semantic sharpness / non-exhaustion showing that ANY strictly
  smaller fuel bound leaves the loop condition `true` on an explicit state.

Scope note: this module resolves only the finite loop lowering obligation
(#1139). Full V2 proof obligations (A14 lane-to-CTA handoff, NBI completion
after `getmem_nbi_block`, and host CPU polling at `D2:619/621`) remain open.
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.V2FiniteLoopAdapter

open VeriTile.Triton

/-! ## Section 1: Fork-side `while` semantics and general finite lowering -/

/-- Fork-side representation of a Python `while cond: body` loop over existing
signed `VeriTile.Triton` expressions and statements. -/
structure WhileLoop where
  cond : Op .bool []
  body : List Stmt

/-- Unbounded big-step operational semantics of a fork-side `while` loop. -/
inductive WhileLoop.BigStep (w : WhileLoop) : BlockState → BlockState → Prop where
  | stop {s : BlockState}
      (hcond : evalOp w.cond s = some (Tile.scalar false)) :
      WhileLoop.BigStep w s s
  | step {s sMid sEnd : BlockState}
      (hcond : evalOp w.cond s = some (Tile.scalar true))
      (hbody : stepStmts w.body s = some sMid)
      (hrest : WhileLoop.BigStep w sMid sEnd) :
      WhileLoop.BigStep w s sEnd

private theorem scalar_bool_ne {a b : Bool}
    (h : Tile.scalar (dtype := .bool) a = Tile.scalar (dtype := .bool) b) : a = b :=
  congrArg (fun t => t.data PUnit.unit) h

theorem WhileLoop.BigStep.deterministic {w : WhileLoop} {s s1 s2 : BlockState}
    (h1 : w.BigStep s s1) (h2 : w.BigStep s s2) : s1 = s2 := by
  induction h1 generalizing s2 with
  | stop hcond1 =>
    cases h2 with
    | stop _ => rfl
    | step hcond2 _ _ =>
      rw [hcond1] at hcond2
      have h := scalar_bool_ne (Option.some.inj hcond2)
      cases h
  | step hcond1 hbody1 _ ih =>
    cases h2 with
    | stop hcond2 =>
      rw [hcond1] at hcond2
      have h := scalar_bool_ne (Option.some.inj hcond2)
      cases h
    | step _ hbody2 hrest2 =>
      rw [hbody1] at hbody2
      injection hbody2 with hmid
      subst hmid
      exact ih hrest2

theorem WhileLoop.BigStep.cond_false_at_end {w : WhileLoop} {s sEnd : BlockState}
    (h : w.BigStep s sEnd) : evalOp w.cond sEnd = some (Tile.scalar false) := by
  induction h with
  | stop hcond => exact hcond
  | step _ _ _ ih => exact ih

/-- Bounded unrolling into existing signed `Stmt.ifThen` statements. -/
def WhileLoop.lowerUnrolled (fuel : Nat) (w : WhileLoop) : List Stmt :=
  List.replicate fuel (.ifThen w.cond w.body)

/-- Constant-size finite lowering into existing signed `Stmt.forLoop` + `Stmt.ifThen`. -/
def WhileLoop.lowerForLoop (fuelReg : RegName) (fuel : Nat) (w : WhileLoop) : Stmt :=
  .forLoop fuelReg fuel [.ifThen w.cond w.body]

/-- Constant-size dynamic-bound finite lowering into existing signed
`Stmt.forRangeDyn` + `Stmt.ifThen`. -/
def WhileLoop.lowerForRangeDyn (fuelReg : RegName) (fuelOp : Op .nat []) (w : WhileLoop) : Stmt :=
  .forRangeDyn fuelReg (.constNat 0) fuelOp (.constNat 1) [.ifThen w.cond w.body]

/-- Two `BlockState`s agree on all memory, grid metadata, `undef`, and every
register other than `r`. Used to relate `Stmt.forLoop` / `Stmt.forRangeDyn`
(which write the fresh iteration counter `fuelReg`) to exact `WhileLoop.BigStep`. -/
def AgreeExcept (r : RegName) (s1 s2 : BlockState) : Prop :=
  s1.mem = s2.mem ∧
  s1.pids = s2.pids ∧
  s1.numPids = s2.numPids ∧
  s1.undef = s2.undef ∧
  ∀ d sh name, name ≠ r → s1.regs d sh name = s2.regs d sh name

theorem AgreeExcept.refl (r : RegName) (s : BlockState) : AgreeExcept r s s :=
  ⟨rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl⟩

theorem AgreeExcept.symm {r : RegName} {s1 s2 : BlockState}
    (h : AgreeExcept r s1 s2) : AgreeExcept r s2 s1 :=
  ⟨h.1.symm, h.2.1.symm, h.2.2.1.symm, h.2.2.2.1.symm, fun d sh name hn => (h.2.2.2.2 d sh name hn).symm⟩

theorem AgreeExcept.trans {r : RegName} {s1 s2 s3 : BlockState}
    (h12 : AgreeExcept r s1 s2) (h23 : AgreeExcept r s2 s3) : AgreeExcept r s1 s3 :=
  ⟨h12.1.trans h23.1, h12.2.1.trans h23.2.1, h12.2.2.1.trans h23.2.2.1,
    h12.2.2.2.1.trans h23.2.2.2.1,
    fun d sh name hn => (h12.2.2.2.2 d sh name hn).trans (h23.2.2.2.2 d sh name hn)⟩

theorem AgreeExcept.setReg_same_ignored (r : RegName) (s : BlockState)
    (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    AgreeExcept r (s.setReg r d sh v) s :=
  ⟨rfl, rfl, rfl, rfl, fun d' sh' name hn => by simp [BlockState.setReg, hn]⟩

theorem AgreeExcept.setReg_other {r : RegName} {s1 s2 : BlockState}
    (h : AgreeExcept r s1 s2) (name : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    AgreeExcept r (s1.setReg name d sh v) (s2.setReg name d sh v) := by
  refine ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, fun d' sh' nm hn => ?_⟩
  by_cases hnm : nm = name
  · subst hnm
    simp [BlockState.setReg]
  · simp [BlockState.setReg, hnm, h.2.2.2.2 d' sh' nm hn]

theorem AgreeExcept.readMemValue_eq {r : RegName} {s1 s2 : BlockState}
    (h : AgreeExcept r s1 s2) (d : TileDType) (reg : RegionName) (off : Nat) :
    s1.readMemValue d reg off = s2.readMemValue d reg off := by
  cases s1; cases s2
  rcases h with ⟨hmem, _, _, _, _⟩
  simp only at hmem
  subst hmem
  rfl

/-- Expression `e` does not depend on register `r`. -/
def OpIgnoresReg (r : RegName) {d : TileDType} {sh : TileShape} (e : Op d sh) : Prop :=
  ∀ s1 s2, AgreeExcept r s1 s2 → evalOp e s1 = evalOp e s2

/-- Statement list `body` preserves `AgreeExcept r` across execution. -/
def StmtsIgnoreReg (r : RegName) (body : List Stmt) : Prop :=
  ∀ s1 s2 s1', AgreeExcept r s1 s2 → stepStmts body s1 = some s1' →
    ∃ s2', stepStmts body s2 = some s2' ∧ AgreeExcept r s1' s2'

private theorem stepStmt_assign_of_eval {d : TileDType} {sh : TileShape} {nm : RegName}
    {e : Op d sh} {s : BlockState} {v : Tile d sh}
    (h : evalOp e s = some v) :
    stepStmt (.assign d sh nm e) s = some (s.setReg nm d sh v) := by
  unfold stepStmt
  simp [h]

private theorem stepStmts_unrolled_zero (w : WhileLoop) (s : BlockState) :
    stepStmts (w.lowerUnrolled 0) s = some s := by
  simp [WhileLoop.lowerUnrolled]

private theorem stepStmts_unrolled_succ (w : WhileLoop) (k : Nat) (s : BlockState) :
    stepStmts (w.lowerUnrolled (k + 1)) s =
      (stepStmt (.ifThen w.cond w.body) s).bind (stepStmts (w.lowerUnrolled k)) := by
  simp only [WhileLoop.lowerUnrolled, List.replicate_succ]
  conv_lhs => unfold stepStmts
  cases stepStmt (.ifThen w.cond w.body) s <;> rfl

private theorem stepStmt_ifThen_false (w : WhileLoop) {s : BlockState}
    (hcond : evalOp w.cond s = some (Tile.scalar false)) :
    stepStmt (.ifThen w.cond w.body) s = some s := by
  unfold stepStmt
  simp [hcond]

private theorem stepStmt_ifThen_true (w : WhileLoop) {s : BlockState}
    (hcond : evalOp w.cond s = some (Tile.scalar true)) :
    stepStmt (.ifThen w.cond w.body) s = stepStmts w.body s := by
  unfold stepStmt
  simp [hcond]

/-- Once `w.cond` is `false`, any number of remaining unrolled iterations is a no-op. -/
private theorem stepStmts_unrolled_of_false (w : WhileLoop) (k : Nat) {s : BlockState}
    (hcond : evalOp w.cond s = some (Tile.scalar false)) :
    stepStmts (w.lowerUnrolled k) s = some s := by
  induction k with
  | zero => exact stepStmts_unrolled_zero w s
  | succ k ih =>
    rw [stepStmts_unrolled_succ, stepStmt_ifThen_false w hcond]
    exact ih

/-- Helper relating `stepForLoopAux` on `[.ifThen w.cond w.body]` to `lowerUnrolled`. -/
private theorem stepForLoopAux_ifThen_agrees (w : WhileLoop) (fuelReg : RegName)
    (hcondIndep : OpIgnoresReg fuelReg w.cond)
    (hbodyIndep : StmtsIgnoreReg fuelReg w.body)
    (k start : Nat) (sFor sUnroll sEnd : BlockState)
    (hAgree : AgreeExcept fuelReg sFor sUnroll)
    (hRun : stepStmts (w.lowerUnrolled k) sUnroll = some sEnd) :
    ∃ sForEnd, stepForLoopAux fuelReg start (start + k) [.ifThen w.cond w.body] sFor = some sForEnd ∧
      AgreeExcept fuelReg sForEnd sEnd := by
  induction k generalizing start sFor sUnroll with
  | zero =>
    rw [Nat.add_zero, stepForLoopAux.step_ge (Nat.le_refl start)]
    rw [stepStmts_unrolled_zero] at hRun
    injection hRun with hs
    subst hs
    exact ⟨sFor, rfl, hAgree⟩
  | succ k ih =>
    have hlt : start < start + (k + 1) := by omega
    rw [stepForLoopAux.step_lt hlt]
    rw [stepStmts_unrolled_succ] at hRun
    have hSetAgree : AgreeExcept fuelReg (sFor.setReg fuelReg .nat [] (Tile.scalar start)) sUnroll :=
      (AgreeExcept.setReg_same_ignored fuelReg sFor .nat [] (Tile.scalar start)).trans hAgree
    cases hCondU : evalOp w.cond sUnroll with
    | none =>
      unfold stepStmt at hRun
      simp [hCondU] at hRun
    | some c =>
      have hCondF : evalOp w.cond (sFor.setReg fuelReg .nat [] (Tile.scalar start)) = some c := by
        rw [hcondIndep _ _ hSetAgree, hCondU]
      cases hc : c.data PUnit.unit with
      | false =>
        have hIfU : stepStmt (.ifThen w.cond w.body) sUnroll = some sUnroll := by
          unfold stepStmt; simp [hCondU, hc]
        have hIfF : stepStmt (.ifThen w.cond w.body) (sFor.setReg fuelReg .nat [] (Tile.scalar start)) =
            some (sFor.setReg fuelReg .nat [] (Tile.scalar start)) := by
          unfold stepStmt; simp [hCondF, hc]
        rw [hIfU] at hRun
        simp only [Option.bind_some] at hRun
        rw [stepStmts.cons_some hIfF, stepStmts.nil]
        simp only [Option.bind_some]
        have heq : start + (k + 1) = (start + 1) + k := by omega
        rw [heq]
        exact ih (start + 1) (sFor.setReg fuelReg .nat [] (Tile.scalar start)) sUnroll hSetAgree hRun
      | true =>
        have hIfU : stepStmt (.ifThen w.cond w.body) sUnroll = stepStmts w.body sUnroll := by
          unfold stepStmt; simp [hCondU, hc]
        have hIfF : stepStmt (.ifThen w.cond w.body) (sFor.setReg fuelReg .nat [] (Tile.scalar start)) =
            stepStmts w.body (sFor.setReg fuelReg .nat [] (Tile.scalar start)) := by
          unfold stepStmt; simp [hCondF, hc]
        rw [hIfU] at hRun
        cases hBodyU : stepStmts w.body sUnroll with
        | none => simp [hBodyU] at hRun
        | some sMidU =>
          rw [hBodyU] at hRun
          simp only [Option.bind_some] at hRun
          obtain ⟨sMidF, hBodyF, hMidAgree⟩ := hbodyIndep _ _ sMidU hSetAgree.symm hBodyU
          have hStepF : stepStmt (.ifThen w.cond w.body)
              (sFor.setReg fuelReg .nat [] (Tile.scalar start)) = some sMidF := by
            rw [hIfF, hBodyF]
          rw [stepStmts.cons_some hStepF, stepStmts.nil]
          simp only [Option.bind_some]
          have heq : start + (k + 1) = (start + 1) + k := by omega
          rw [heq]
          exact ih (start + 1) sMidF sMidU hMidAgree.symm hRun

/-- Helper relating `stepForRangeAux` with unit step to `stepForLoopAux`. -/
private theorem stepForRangeAux_unit_eq_stepForLoopAux (idx : RegName) (cur stop : Nat)
    (body : List Stmt) (s : BlockState) :
    stepForRangeAux idx cur stop 1 body s = stepForLoopAux idx cur stop body s := by
  induction h : stop - cur generalizing cur s with
  | zero =>
    have hge : stop ≤ cur := by omega
    rw [stepForRangeAux.step_ge (by decide) hge, stepForLoopAux.step_ge hge]
  | succ d ih =>
    have hlt : cur < stop := by omega
    rw [stepForRangeAux.step_lt (by decide) hlt, stepForLoopAux.step_lt hlt]
    cases stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
    | none => rfl
    | some s' => exact ih (cur + 1) s' (by omega)

/-- **General fuel-adequacy and exact semantic equivalence theorem.**

Given any fork-side `WhileLoop`, invariant `Inv`, and ranking function
`rank : BlockState → Nat` that strictly decreases on every active iteration,
ANY `fuel ≥ rank s` guarantees:
1. Exact unbounded `WhileLoop.BigStep` termination to a unique `sEnd` with
   `Inv sEnd` and `evalOp w.cond sEnd = some (Tile.scalar false)`.
2. Exact full-state equality with bounded unrolled signed `Stmt`s (`lowerUnrolled`).
3. Exact agreement (modulo fresh `fuelReg`) with O(1)-size signed `Stmt.forLoop`
   (`lowerForLoop`) and dynamic signed `Stmt.forRangeDyn` (`lowerForRangeDyn`). -/
theorem while_lower_equiv_of_rank
    (w : WhileLoop) (Inv : BlockState → Prop) (rank : BlockState → Nat)
    (hCondDef : ∀ s, Inv s → ∃ b : Bool, evalOp w.cond s = some (Tile.scalar b))
    (hStep : ∀ s, Inv s → evalOp w.cond s = some (Tile.scalar true) →
      0 < rank s ∧ ∃ s', stepStmts w.body s = some s' ∧ Inv s' ∧ rank s' < rank s)
    {s : BlockState} (hInv : Inv s) (fuel : Nat) (hFuel : rank s ≤ fuel) :
    ∃ sEnd,
      w.BigStep s sEnd ∧
      Inv sEnd ∧
      evalOp w.cond sEnd = some (Tile.scalar false) ∧
      stepStmts (w.lowerUnrolled fuel) s = some sEnd := by
  induction fuel generalizing s with
  | zero =>
    obtain ⟨b, hb⟩ := hCondDef s hInv
    cases b with
    | false =>
      exact ⟨s, .stop hb, hInv, hb, stepStmts_unrolled_zero w s⟩
    | true =>
      obtain ⟨hpos, _⟩ := hStep s hInv hb
      omega
  | succ k ih =>
    obtain ⟨b, hb⟩ := hCondDef s hInv
    cases b with
    | false =>
      exact ⟨s, .stop hb, hInv, hb, stepStmts_unrolled_of_false w (k + 1) hb⟩
    | true =>
      obtain ⟨_, sMid, hBody, hInvMid, hDec⟩ := hStep s hInv hb
      have hFuelMid : rank sMid ≤ k := by omega
      obtain ⟨sEnd, hBigMid, hInvEnd, hEndFalse, hUnrollMid⟩ := ih hInvMid hFuelMid
      refine ⟨sEnd, .step hb hBody hBigMid, hInvEnd, hEndFalse, ?_⟩
      rw [stepStmts_unrolled_succ, stepStmt_ifThen_true w hb, hBody]
      exact hUnrollMid

/-- Lift `lowerUnrolled` equivalence to O(1)-size signed `Stmt.forLoop`. -/
theorem while_lowerForLoop_of_unrolled
    (w : WhileLoop) (fuelReg : RegName) (fuel : Nat)
    (hcondIndep : OpIgnoresReg fuelReg w.cond)
    (hbodyIndep : StmtsIgnoreReg fuelReg w.body)
    {s sEnd : BlockState}
    (hUnroll : stepStmts (w.lowerUnrolled fuel) s = some sEnd)
    (hEndFalse : evalOp w.cond sEnd = some (Tile.scalar false)) :
    ∃ sFor,
      stepStmt (w.lowerForLoop fuelReg fuel) s = some sFor ∧
      AgreeExcept fuelReg sFor sEnd ∧
      evalOp w.cond sFor = some (Tile.scalar false) := by
  have hAux := stepForLoopAux_ifThen_agrees w fuelReg hcondIndep hbodyIndep fuel 0 s s sEnd
    (AgreeExcept.refl fuelReg s) hUnroll
  rw [Nat.zero_add] at hAux
  obtain ⟨sFor, hStep, hAgree⟩ := hAux
  refine ⟨sFor, ?_, hAgree, ?_⟩
  · simpa [WhileLoop.lowerForLoop, stepForLoopAux.forLoop_unfold] using hStep
  · rw [hcondIndep _ _ hAgree, hEndFalse]

/-- Lift `lowerUnrolled` equivalence to O(1)-size dynamic signed `Stmt.forRangeDyn`. -/
theorem while_lowerForRangeDyn_of_unrolled
    (w : WhileLoop) (fuelReg : RegName) (fuelOp : Op .nat []) (fuel : Nat)
    (hcondIndep : OpIgnoresReg fuelReg w.cond)
    (hbodyIndep : StmtsIgnoreReg fuelReg w.body)
    {s sEnd : BlockState}
    (hEvalFuel : evalOp fuelOp s = some (Tile.scalar fuel))
    (hUnroll : stepStmts (w.lowerUnrolled fuel) s = some sEnd)
    (hEndFalse : evalOp w.cond sEnd = some (Tile.scalar false)) :
    ∃ sDyn,
      stepStmt (w.lowerForRangeDyn fuelReg fuelOp) s = some sDyn ∧
      AgreeExcept fuelReg sDyn sEnd ∧
      evalOp w.cond sDyn = some (Tile.scalar false) := by
  obtain ⟨sFor, hFor, hAgree, hFalse⟩ :=
    while_lowerForLoop_of_unrolled w fuelReg fuel hcondIndep hbodyIndep hUnroll hEndFalse
  refine ⟨sFor, ?_, hAgree, hFalse⟩
  unfold WhileLoop.lowerForRangeDyn stepStmt
  simp only [evalOp, hEvalFuel, Bind.bind, Option.bind, Tile.scalar_data]
  rw [stepForRangeAux_unit_eq_stepForLoopAux]
  simpa [WhileLoop.lowerForLoop, stepForLoopAux.forLoop_unfold] using hFor

/-! ## Section 2: Exact V2 Loop 1 — Binary Search (`D2:426–432`) -/

/-- Exact iteration fuel bound for binary search over an interval of width `d = right - left`:
`0` when `d = 0`, and `⌊log2 d⌋ + 1` when `d > 0`. -/
def bsearchFuel (d : Nat) : Nat :=
  if d = 0 then 0 else Nat.log2 d + 1

/-- Fixed int32 split-count cap for `D2:426`: `⌊log2 nsplits⌋ + 1 ≤ 31` for `0 < nsplits < 2 ^ 31`.
The model uses unbounded `Nat`; Triton's int32 `left + right` can overflow for
nsplits > 2^30, which is outside this model (see the report's unbounded-integer caveat). -/
def bsearchFixedCap : Nat := 31

theorem bsearchFuel_zero : bsearchFuel 0 = 0 := rfl

theorem bsearchFuel_pos {d : Nat} (hd : 0 < d) : bsearchFuel d = Nat.log2 d + 1 := by
  simp [bsearchFuel, Nat.ne_of_gt hd]

/-- Exact concrete bound: for `0 < nsplits < 2 ^ 31`, `bsearchFuel nsplits ≤ 31`. -/
theorem bsearchFuel_le_31 {nsplits : Nat} (hpos : 0 < nsplits) (hlt : nsplits < 2 ^ 31) :
    bsearchFuel nsplits ≤ bsearchFixedCap := by
  rw [bsearchFuel_pos hpos, bsearchFixedCap]
  have hlog : nsplits.log2 < 31 := (Nat.log2_lt (Nat.ne_of_gt hpos)).mpr hlt
  omega

/-- Monotonicity of `bsearchFuel`. -/
theorem bsearchFuel_mono {a b : Nat} (h : a ≤ b) : bsearchFuel a ≤ bsearchFuel b := by
  by_cases ha : a = 0
  · subst ha; simp [bsearchFuel]
  · have hb : b ≠ 0 := by omega
    simp only [bsearchFuel, ha, hb, ↓reduceIte]
    have hpow : 2 ^ a.log2 ≤ b := Nat.le_trans (Nat.log2_self_le ha) h
    have hlog : a.log2 ≤ b.log2 := (Nat.le_log2 hb).mpr hpow
    omega

/-- Halving strictly decreases `bsearchFuel` whenever `d > 0`. -/
theorem bsearchFuel_halve_lt {d d' : Nat} (hd : 0 < d) (hd' : d' ≤ d / 2) :
    bsearchFuel d' < bsearchFuel d := by
  by_cases hz : d' = 0
  · subst hz
    rw [bsearchFuel_zero, bsearchFuel_pos hd]
    omega
  · have hd'pos : 0 < d' := Nat.pos_of_ne_zero hz
    rw [bsearchFuel_pos hd'pos, bsearchFuel_pos hd]
    have h2 : 2 ^ (d'.log2 + 1) ≤ d := by
      have h1 : 2 ^ d'.log2 ≤ d' := Nat.log2_self_le hz
      have hmul : 2 * 2 ^ d'.log2 ≤ 2 * (d / 2) := by omega
      have hpow : 2 ^ (d'.log2 + 1) = 2 * 2 ^ d'.log2 := by rw [Nat.pow_succ]; omega
      omega
    have hle : d'.log2 + 1 ≤ d.log2 := (Nat.le_log2 (Nat.ne_of_gt hd)).mpr h2
    omega

/-- Registers read or written by the binary-search loop `D2:426–432`. -/
def binarySearchUsedRegs : List RegName :=
  ["left", "right", "mid", "mid_val", "start_token"]

/-- Exact signed `VeriTile.Triton` AST of V2's binary search loop (`D2:426–432`):
```python
while left < right:
    mid = (left + right) // 2
    mid_val = tl.load(store_offset + mid)
    if mid_val <= start_token:
        left = mid + 1
    else:
        right = mid
```
`storeOffsetRegion` is `symm_splits_workspace` (or `store_offset`) and
`storeOffsetBase` is `nsplits` (or `0` when addressed directly). -/
def binarySearchWhile (storeOffsetRegion : Region .int) (storeOffsetBase : Nat) : WhileLoop where
  cond := .lt .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")
  body := [
    .assign .nat [] "mid"
      (.floorDiv .nat .nil
        (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right"))
        (.constNat 2)),
    .assign .int [] "mid_val"
      (.load .int
        (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid")))
        .none),
    .ifThenElse
      (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
      [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]
      [.assign .nat [] "right" (.ref .nat [] "mid")]
  ]

/-- Loop invariant for `D2:426–432`: well-typed `left`, `right`, `start_token`
registers with `left ≤ right ≤ nsplits` and fixed memory `mem0`. -/
def BinarySearchStateInv (mem0 : RegionName → Nat → MemCell) (startTok : Int) (nsplits : Nat)
    (s : BlockState) : Prop :=
  s.mem = mem0 ∧
  s.regs .int [] "start_token" = some (Tile.scalar startTok) ∧
  ∃ l r : Nat,
    s.regs .nat [] "left" = some (Tile.scalar l) ∧
    s.regs .nat [] "right" = some (Tile.scalar r) ∧
    l ≤ r ∧ r ≤ nsplits

/-- Ranking function for `D2:426–432`: `bsearchFuel (right - left)`. -/
noncomputable def binarySearchRank (s : BlockState) : Nat :=
  match s.regs .nat [] "left", s.regs .nat [] "right" with
  | some l, some r => bsearchFuel (r.data PUnit.unit - l.data PUnit.unit)
  | _, _ => 0

theorem binarySearchRank_of_regs {s : BlockState} {l r : Nat}
    (hl : s.regs .nat [] "left" = some (Tile.scalar l))
    (hr : s.regs .nat [] "right" = some (Tile.scalar r)) :
    binarySearchRank s = bsearchFuel (r - l) := by
  simp [binarySearchRank, hl, hr]

private theorem eval_bsearch_cond (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    {s : BlockState} {l r : Nat}
    (hl : s.regs .nat [] "left" = some (Tile.scalar l))
    (hr : s.regs .nat [] "right" = some (Tile.scalar r)) :
    evalOp (binarySearchWhile storeOffsetRegion storeOffsetBase).cond s =
      some (Tile.scalar (decide (l < r))) := by
  simp [binarySearchWhile, evalOp, hl, hr, Tile.cop, ComparableDType.lt]

/-- Exact one-step execution of `binarySearchWhile.body`, showing interval halving
and strict decrease of `bsearchFuel (right - left)`. -/
theorem binarySearch_step_exact (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    {s : BlockState} {l r : Nat} {startTok : Int}
    (hl : s.regs .nat [] "left" = some (Tile.scalar l))
    (hr : s.regs .nat [] "right" = some (Tile.scalar r))
    (hst : s.regs .int [] "start_token" = some (Tile.scalar startTok))
    (hlt : l < r) :
    let mid := (l + r) / 2
    let midVal := s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid)
    let s1 := s.setReg "mid" .nat [] (Tile.scalar mid)
    let s2 := s1.setReg "mid_val" .int [] (Tile.scalar midVal)
    let s3 := if midVal ≤ startTok
      then s2.setReg "left" .nat [] (Tile.scalar (mid + 1))
      else s2.setReg "right" .nat [] (Tile.scalar mid)
    stepStmts (binarySearchWhile storeOffsetRegion storeOffsetBase).body s = some s3 ∧
    s3.mem = s.mem ∧
    s3.regs .int [] "start_token" = some (Tile.scalar startTok) ∧
    (if midVal ≤ startTok then
      s3.regs .nat [] "left" = some (Tile.scalar (mid + 1)) ∧
      s3.regs .nat [] "right" = some (Tile.scalar r) ∧
      mid + 1 ≤ r ∧ r - (mid + 1) ≤ (r - l) / 2
     else
      s3.regs .nat [] "left" = some (Tile.scalar l) ∧
      s3.regs .nat [] "right" = some (Tile.scalar mid) ∧
      l ≤ mid ∧ mid ≤ r ∧ mid - l ≤ (r - l) / 2) := by
  intro mid midVal s1 s2 s3
  have hMidAssign :
      stepStmt (.assign .nat [] "mid"
        (.floorDiv .nat .nil (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")) (.constNat 2))) s =
      some s1 :=
    stepStmt_assign_of_eval (by
      simp [evalOp, hl, hr, Tile.bop, NumericDType.add, IntegralDType.floorDiv, mid])
  have hMidValAssign :
      stepStmt (.assign .int [] "mid_val"
        (.load .int (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid"))) .none)) s1 =
      some s2 := by
    have hmid1 : s1.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [s1]
    have hread : s1.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid) = midVal := rfl
    exact stepStmt_assign_of_eval (by
      simp [evalOp, hmid1, Tile.bop, NumericDType.add, hread])
  have hCondEval :
      evalOp (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token")) s2 =
      some (Tile.scalar (decide (midVal ≤ startTok))) := by
    have hmv : s2.regs .int [] "mid_val" = some (Tile.scalar midVal) := by simp [s2]
    have hst2 : s2.regs .int [] "start_token" = some (Tile.scalar startTok) := by
      simp [s2, s1, hst]
    simp [evalOp, hmv, hst2, Tile.cop, ComparableDType.le]
  have hBranch :
      stepStmt (.ifThenElse
        (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
        [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]
        [.assign .nat [] "right" (.ref .nat [] "mid")]) s2 = some s3 := by
    have hmid2 : s2.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [s2, s1]
    unfold stepStmt
    rw [hCondEval]
    simp only [Bind.bind, Option.bind, Tile.scalar_data]
    by_cases hle : midVal ≤ startTok
    · simp only [hle, decide_true, ↓reduceIte, s3]
      have hL : stepStmt (.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))) s2 =
          some (s2.setReg "left" .nat [] (Tile.scalar (mid + 1))) :=
        stepStmt_assign_of_eval (by simp [evalOp, hmid2, Tile.bop, NumericDType.add])
      rw [stepStmts.cons_some hL, stepStmts.nil]
    · simp only [hle, decide_false, Bool.false_eq_true, ↓reduceIte, s3]
      have hR : stepStmt (.assign .nat [] "right" (.ref .nat [] "mid")) s2 =
          some (s2.setReg "right" .nat [] (Tile.scalar mid)) :=
        stepStmt_assign_of_eval (by simp [evalOp, hmid2])
      rw [stepStmts.cons_some hR, stepStmts.nil]
  have hBody : stepStmts (binarySearchWhile storeOffsetRegion storeOffsetBase).body s = some s3 := by
    simp only [binarySearchWhile]
    rw [stepStmts.cons_some hMidAssign, stepStmts.cons_some hMidValAssign,
        stepStmts.cons_some hBranch, stepStmts.nil]
  refine ⟨hBody, ?_, ?_, ?_⟩
  · by_cases hle : midVal ≤ startTok <;> simp only [s3, hle, ↓reduceIte] <;> rfl
  · by_cases hle : midVal ≤ startTok <;> simp [s3, hle, s2, s1, hst]
  · by_cases hle : midVal ≤ startTok
    · simp only [hle, ↓reduceIte, s3]
      refine ⟨by simp, by simp [s2, s1, hr], by omega, by omega⟩
    · simp only [hle, ↓reduceIte, s3]
      refine ⟨by simp [s2, s1, hl], by simp, by omega, by omega, by omega⟩

theorem binarySearch_cond_ignores_reg (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ binarySearchUsedRegs) :
    OpIgnoresReg fuelReg (binarySearchWhile storeOffsetRegion storeOffsetBase).cond := by
  have hL : "left" ≠ fuelReg := by
    intro h; exact hFresh (by simp [binarySearchUsedRegs, h])
  have hR : "right" ≠ fuelReg := by
    intro h; exact hFresh (by simp [binarySearchUsedRegs, h])
  intro s1 s2 hAgree
  simp only [binarySearchWhile, evalOp]
  rw [hAgree.2.2.2.2 .nat [] "left" hL, hAgree.2.2.2.2 .nat [] "right" hR]

theorem binarySearch_body_ignores_reg (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ binarySearchUsedRegs) :
    StmtsIgnoreReg fuelReg (binarySearchWhile storeOffsetRegion storeOffsetBase).body := by
  have hL : "left" ≠ fuelReg := by intro h; exact hFresh (by simp [binarySearchUsedRegs, h])
  have hR : "right" ≠ fuelReg := by intro h; exact hFresh (by simp [binarySearchUsedRegs, h])
  have hSt : "start_token" ≠ fuelReg := by intro h; exact hFresh (by simp [binarySearchUsedRegs, h])
  intro s1 s2 s1' hAgree hStep1
  cases hL1 : s1.regs .nat [] "left" with
  | none =>
    simp only [binarySearchWhile] at hStep1
    unfold stepStmts stepStmt at hStep1
    simp [evalOp, hL1] at hStep1
  | some lv =>
    cases hR1 : s1.regs .nat [] "right" with
    | none =>
      simp only [binarySearchWhile] at hStep1
      unfold stepStmts stepStmt at hStep1
      simp [evalOp, hL1, hR1] at hStep1
    | some rv =>
      have hL2 : s2.regs .nat [] "left" = some lv := by rw [← hAgree.2.2.2.2 .nat [] "left" hL, hL1]
      have hR2 : s2.regs .nat [] "right" = some rv := by rw [← hAgree.2.2.2.2 .nat [] "right" hR, hR1]
      let mid := (lv.data PUnit.unit + rv.data PUnit.unit) / 2
      let midVal := s1.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid)
      have hMidValEq : s2.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid) = midVal :=
        (hAgree.readMemValue_eq .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid)).symm
      let s1a := s1.setReg "mid" .nat [] (Tile.scalar mid)
      let s2a := s2.setReg "mid" .nat [] (Tile.scalar mid)
      have hA1 : stepStmt (.assign .nat [] "mid"
          (.floorDiv .nat .nil (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")) (.constNat 2))) s1 = some s1a :=
        stepStmt_assign_of_eval (by
          simp [evalOp, hL1, hR1, Tile.bop, NumericDType.add, IntegralDType.floorDiv, mid])
      have hA2 : stepStmt (.assign .nat [] "mid"
          (.floorDiv .nat .nil (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")) (.constNat 2))) s2 = some s2a :=
        stepStmt_assign_of_eval (by
          simp [evalOp, hL2, hR2, Tile.bop, NumericDType.add, IntegralDType.floorDiv, mid])
      let s1b := s1a.setReg "mid_val" .int [] (Tile.scalar midVal)
      let s2b := s2a.setReg "mid_val" .int [] (Tile.scalar midVal)
      have hB1 : stepStmt (.assign .int [] "mid_val"
          (.load .int (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid"))) .none)) s1a = some s1b := by
        have hm : s1a.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [s1a]
        have hr : s1a.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid) = midVal := rfl
        exact stepStmt_assign_of_eval (by simp [evalOp, hm, Tile.bop, NumericDType.add, hr])
      have hB2 : stepStmt (.assign .int [] "mid_val"
          (.load .int (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid"))) .none)) s2a = some s2b := by
        have hm : s2a.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [s2a]
        have hr : s2a.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid) = midVal := hMidValEq
        exact stepStmt_assign_of_eval (by simp [evalOp, hm, Tile.bop, NumericDType.add, hr])
      have hAgreeB : AgreeExcept fuelReg s1b s2b :=
        (hAgree.setReg_other "mid" .nat [] (Tile.scalar mid)).setReg_other "mid_val" .int [] (Tile.scalar midVal)
      simp only [binarySearchWhile] at hStep1
      rw [stepStmts.cons_some hA1, stepStmts.cons_some hB1] at hStep1
      cases hSt1 : s1.regs .int [] "start_token" with
      | none =>
        have hStB : s1b.regs .int [] "start_token" = none := by simp [s1b, s1a, hSt1]
        have hCondNone : evalOp (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token")) s1b = none := by
          have hm : s1b.regs .int [] "mid_val" = some (Tile.scalar midVal) := by simp [s1b]
          simp [evalOp, hm, hStB]
        unfold stepStmts stepStmt at hStep1
        simp [hCondNone] at hStep1
      | some stv =>
        have hSt2 : s2.regs .int [] "start_token" = some stv := by
          rw [← hAgree.2.2.2.2 .int [] "start_token" hSt, hSt1]
        have hCond1 : evalOp (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token")) s1b =
            some (Tile.scalar (decide (midVal ≤ stv.data PUnit.unit))) := by
          have hm : s1b.regs .int [] "mid_val" = some (Tile.scalar midVal) := by simp [s1b]
          have hs : s1b.regs .int [] "start_token" = some stv := by simp [s1b, s1a, hSt1]
          simp [evalOp, hm, hs, Tile.cop, ComparableDType.le]
        have hCond2 : evalOp (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token")) s2b =
            some (Tile.scalar (decide (midVal ≤ stv.data PUnit.unit))) := by
          have hm : s2b.regs .int [] "mid_val" = some (Tile.scalar midVal) := by simp [s2b]
          have hs : s2b.regs .int [] "start_token" = some stv := by simp [s2b, s2a, hSt2]
          simp [evalOp, hm, hs, Tile.cop, ComparableDType.le]
        have hM1 : s1b.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [s1b, s1a]
        have hM2 : s2b.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [s2b, s2a]
        by_cases hle : midVal ≤ stv.data PUnit.unit
        · have hBr1 : stepStmt (.ifThenElse
              (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
              [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]
              [.assign .nat [] "right" (.ref .nat [] "mid")]) s1b =
              some (s1b.setReg "left" .nat [] (Tile.scalar (mid + 1))) := by
            unfold stepStmt; rw [hCond1]
            simp only [Bind.bind, Option.bind, Tile.scalar_data, hle, decide_true, ↓reduceIte]
            have hL' : stepStmt (.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))) s1b =
                some (s1b.setReg "left" .nat [] (Tile.scalar (mid + 1))) :=
              stepStmt_assign_of_eval (by simp [evalOp, hM1, Tile.bop, NumericDType.add])
            rw [stepStmts.cons_some hL', stepStmts.nil]
          have hBr2 : stepStmt (.ifThenElse
              (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
              [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]
              [.assign .nat [] "right" (.ref .nat [] "mid")]) s2b =
              some (s2b.setReg "left" .nat [] (Tile.scalar (mid + 1))) := by
            unfold stepStmt; rw [hCond2]
            simp only [Bind.bind, Option.bind, Tile.scalar_data, hle, decide_true, ↓reduceIte]
            have hL' : stepStmt (.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))) s2b =
                some (s2b.setReg "left" .nat [] (Tile.scalar (mid + 1))) :=
              stepStmt_assign_of_eval (by simp [evalOp, hM2, Tile.bop, NumericDType.add])
            rw [stepStmts.cons_some hL', stepStmts.nil]
          rw [stepStmts.cons_some hBr1, stepStmts.nil] at hStep1
          injection hStep1 with hs1'
          subst hs1'
          refine ⟨s2b.setReg "left" .nat [] (Tile.scalar (mid + 1)), ?_,
            hAgreeB.setReg_other "left" .nat [] (Tile.scalar (mid + 1))⟩
          simp only [binarySearchWhile]
          rw [stepStmts.cons_some hA2, stepStmts.cons_some hB2, stepStmts.cons_some hBr2, stepStmts.nil]
        · have hBr1 : stepStmt (.ifThenElse
              (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
              [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]
              [.assign .nat [] "right" (.ref .nat [] "mid")]) s1b =
              some (s1b.setReg "right" .nat [] (Tile.scalar mid)) := by
            unfold stepStmt; rw [hCond1]
            simp only [Bind.bind, Option.bind, Tile.scalar_data, hle, decide_false, Bool.false_eq_true, ↓reduceIte]
            have hR' : stepStmt (.assign .nat [] "right" (.ref .nat [] "mid")) s1b =
                some (s1b.setReg "right" .nat [] (Tile.scalar mid)) :=
              stepStmt_assign_of_eval (by simp [evalOp, hM1])
            rw [stepStmts.cons_some hR', stepStmts.nil]
          have hBr2 : stepStmt (.ifThenElse
              (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
              [.assign .nat [] "left" (.add .nat .nil (.ref .nat [] "mid") (.constNat 1))]
              [.assign .nat [] "right" (.ref .nat [] "mid")]) s2b =
              some (s2b.setReg "right" .nat [] (Tile.scalar mid)) := by
            unfold stepStmt; rw [hCond2]
            simp only [Bind.bind, Option.bind, Tile.scalar_data, hle, decide_false, Bool.false_eq_true, ↓reduceIte]
            have hR' : stepStmt (.assign .nat [] "right" (.ref .nat [] "mid")) s2b =
                some (s2b.setReg "right" .nat [] (Tile.scalar mid)) :=
              stepStmt_assign_of_eval (by simp [evalOp, hM2])
            rw [stepStmts.cons_some hR', stepStmts.nil]
          rw [stepStmts.cons_some hBr1, stepStmts.nil] at hStep1
          injection hStep1 with hs1'
          subst hs1'
          refine ⟨s2b.setReg "right" .nat [] (Tile.scalar mid), ?_,
            hAgreeB.setReg_other "right" .nat [] (Tile.scalar mid)⟩
          simp only [binarySearchWhile]
          rw [stepStmts.cons_some hA2, stepStmts.cons_some hB2, stepStmts.cons_some hBr2, stepStmts.nil]

/-- **Headline Theorem (Loop 1, `D2:426`):**
For ANY `fuel ≥ bsearchFuel (right₀ - left₀)`, the fork-side binary search
`while` loop terminates uniquely to `sEnd`, agrees identically with unrolled
signed `Stmt.ifThen` statements, and agrees (modulo fresh `fuelReg`) with the
constant-size signed `Stmt.forLoop` lowering. -/
theorem binarySearch_bigStep_and_lowerForLoop_equiv
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ binarySearchUsedRegs)
    {s : BlockState} {left₀ right₀ nsplits fuel : Nat} {startTok : Int}
    (hL : s.regs .nat [] "left" = some (Tile.scalar left₀))
    (hR : s.regs .nat [] "right" = some (Tile.scalar right₀))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar startTok))
    (hRange : left₀ ≤ right₀ ∧ right₀ ≤ nsplits)
    (hFuel : bsearchFuel (right₀ - left₀) ≤ fuel) :
    ∃ sEnd sFor leftEnd,
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep s sEnd ∧
      stepStmts ((binarySearchWhile storeOffsetRegion storeOffsetBase).lowerUnrolled fuel) s = some sEnd ∧
      stepStmt ((binarySearchWhile storeOffsetRegion storeOffsetBase).lowerForLoop fuelReg fuel) s = some sFor ∧
      AgreeExcept fuelReg sFor sEnd ∧
      evalOp (binarySearchWhile storeOffsetRegion storeOffsetBase).cond sEnd = some (Tile.scalar false) ∧
      evalOp (binarySearchWhile storeOffsetRegion storeOffsetBase).cond sFor = some (Tile.scalar false) ∧
      sEnd.mem = s.mem ∧
      sEnd.regs .nat [] "left" = some (Tile.scalar leftEnd) ∧
      sEnd.regs .nat [] "right" = some (Tile.scalar leftEnd) ∧
      leftEnd ≤ nsplits := by
  let w := binarySearchWhile storeOffsetRegion storeOffsetBase
  let Inv := BinarySearchStateInv s.mem startTok nsplits
  have hInv0 : Inv s := ⟨rfl, hSt, left₀, right₀, hL, hR, hRange⟩
  have hRank0 : binarySearchRank s = bsearchFuel (right₀ - left₀) := binarySearchRank_of_regs hL hR
  have hCondDef : ∀ t, Inv t → ∃ b : Bool, evalOp w.cond t = some (Tile.scalar b) := by
    intro t ⟨_, _, l, r, hl, hr, _⟩
    exact ⟨decide (l < r), eval_bsearch_cond storeOffsetRegion storeOffsetBase hl hr⟩
  have hStep : ∀ t, Inv t → evalOp w.cond t = some (Tile.scalar true) →
      0 < binarySearchRank t ∧ ∃ t', stepStmts w.body t = some t' ∧ Inv t' ∧
        binarySearchRank t' < binarySearchRank t := by
    intro t ⟨hMemT, hStT, l, r, hl, hr, hlr, hrn⟩ hcond
    rw [eval_bsearch_cond storeOffsetRegion storeOffsetBase hl hr] at hcond
    have hlt : l < r := of_decide_eq_true (scalar_bool_ne (Option.some.inj hcond))
    have hgap : 0 < r - l := by omega
    have hRankPos : 0 < binarySearchRank t := by
      rw [binarySearchRank_of_regs hl hr, bsearchFuel_pos hgap]
      omega
    obtain ⟨hBody, hMem', hSt', hBranch⟩ :=
      binarySearch_step_exact storeOffsetRegion storeOffsetBase hl hr hStT hlt
    refine ⟨hRankPos, _, hBody, ?_, ?_⟩
    · by_cases hle : t.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + (l + r) / 2) ≤ startTok
      · simp only [hle, ↓reduceIte] at hMem' hSt' hBranch ⊢
        exact ⟨hMem'.trans hMemT, hSt', (l + r) / 2 + 1, r, hBranch.1, hBranch.2.1, hBranch.2.2.1, hrn⟩
      · simp only [hle, ↓reduceIte] at hMem' hSt' hBranch ⊢
        exact ⟨hMem'.trans hMemT, hSt', l, (l + r) / 2, hBranch.1, hBranch.2.1,
          hBranch.2.2.1, Nat.le_trans hBranch.2.2.2.1 hrn⟩
    · by_cases hle : t.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + (l + r) / 2) ≤ startTok
      · simp only [hle, ↓reduceIte] at hMem' hSt' hBranch ⊢
        rw [binarySearchRank_of_regs hBranch.1 hBranch.2.1, binarySearchRank_of_regs hl hr]
        exact bsearchFuel_halve_lt hgap hBranch.2.2.2
      · simp only [hle, ↓reduceIte] at hMem' hSt' hBranch ⊢
        rw [binarySearchRank_of_regs hBranch.1 hBranch.2.1, binarySearchRank_of_regs hl hr]
        exact bsearchFuel_halve_lt hgap hBranch.2.2.2.2
  obtain ⟨sEnd, hBig, hInvEnd, hEndFalse, hUnroll⟩ :=
    while_lower_equiv_of_rank w Inv binarySearchRank hCondDef hStep hInv0 fuel (by rw [hRank0]; exact hFuel)
  obtain ⟨sFor, hFor, hAgree, hForFalse⟩ :=
    while_lowerForLoop_of_unrolled w fuelReg fuel
      (binarySearch_cond_ignores_reg storeOffsetRegion storeOffsetBase fuelReg hFresh)
      (binarySearch_body_ignores_reg storeOffsetRegion storeOffsetBase fuelReg hFresh)
      hUnroll hEndFalse
  rcases hInvEnd with ⟨hMemEnd, _, lEnd, rEnd, hLEnd, hREnd, hleLR, hleRN⟩
  have hEqLR : lEnd = rEnd := by
    have hcf := hEndFalse
    rw [eval_bsearch_cond storeOffsetRegion storeOffsetBase hLEnd hREnd] at hcf
    have hnotlt : ¬ (lEnd < rEnd) := of_decide_eq_false (scalar_bool_ne (Option.some.inj hcf))
    omega
  subst hEqLR
  exact ⟨sEnd, sFor, lEnd, hBig, hUnroll, hFor, hAgree, hEndFalse, hForFalse,
    hMemEnd, hLEnd, hREnd, hleRN⟩

/-- **Corollary (Fixed 31-step cap for `D2:426`):**
Whenever `0 < nsplits < 2 ^ 31`, the fixed constant fuel bound `31` suffices
for binary search starting from `left = 0, right = nsplits`. -/
theorem binarySearch_fixedCap31_equiv
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ binarySearchUsedRegs)
    {s : BlockState} {nsplits : Nat} {startTok : Int}
    (hPos : 0 < nsplits) (hCap : nsplits < 2 ^ 31)
    (hL : s.regs .nat [] "left" = some (Tile.scalar 0))
    (hR : s.regs .nat [] "right" = some (Tile.scalar nsplits))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar startTok)) :
    ∃ sEnd sFor leftEnd,
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep s sEnd ∧
      stepStmt ((binarySearchWhile storeOffsetRegion storeOffsetBase).lowerForLoop fuelReg bsearchFixedCap) s = some sFor ∧
      AgreeExcept fuelReg sFor sEnd ∧
      evalOp (binarySearchWhile storeOffsetRegion storeOffsetBase).cond sFor = some (Tile.scalar false) ∧
      sEnd.regs .nat [] "left" = some (Tile.scalar leftEnd) ∧
      leftEnd ≤ nsplits := by
  have hFuel : bsearchFuel (nsplits - 0) ≤ bsearchFixedCap := by
    simpa using bsearchFuel_le_31 hPos hCap
  obtain ⟨sEnd, sFor, leftEnd, hBig, _, hFor, hAgree, _, hForFalse, _, hLEnd, _, hBound⟩ :=
    binarySearch_bigStep_and_lowerForLoop_equiv storeOffsetRegion storeOffsetBase fuelReg hFresh
      hL hR hSt ⟨Nat.zero_le nsplits, Nat.le_refl nsplits⟩ hFuel
  exact ⟨sEnd, sFor, leftEnd, hBig, hFor, hAgree, hForFalse, hLEnd, hBound⟩

/-- Monotone-array postcondition of `D2:426`: when `store_offset[0 .. nsplits)` is
non-decreasing, the binary search finds the exact upper bound `leftEnd` and
`curr_task_idx = leftEnd - 1 < nsplits` (for `nsplits > 0`). -/
theorem binarySearch_monotone_postcondition
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    {s sEnd : BlockState} {nsplits : Nat} {startTok : Int}
    (hPos : 0 < nsplits)
    (hMono : ∀ i j, i ≤ j → j < nsplits →
      s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + i) ≤
      s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + j))
    (hL : s.regs .nat [] "left" = some (Tile.scalar 0))
    (hR : s.regs .nat [] "right" = some (Tile.scalar nsplits))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar startTok))
    (hBig : (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep s sEnd) :
    ∃ leftEnd : Nat,
      sEnd.regs .nat [] "left" = some (Tile.scalar leftEnd) ∧
      leftEnd ≤ nsplits ∧
      leftEnd - 1 < nsplits ∧
      (∀ i < leftEnd,
        s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + i) ≤ startTok) ∧
      (∀ i, leftEnd ≤ i → i < nsplits →
        startTok < s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + i)) := by
  let arr : Nat → Int := fun i => s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + i)
  have hGen : ∀ (t tEnd : BlockState) (l r : Nat),
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep t tEnd →
      t.mem = s.mem →
      t.regs .nat [] "left" = some (Tile.scalar l) →
      t.regs .nat [] "right" = some (Tile.scalar r) →
      t.regs .int [] "start_token" = some (Tile.scalar startTok) →
      l ≤ r → r ≤ nsplits →
      (∀ i < l, arr i ≤ startTok) →
      (∀ i, r ≤ i → i < nsplits → startTok < arr i) →
      ∃ leftEnd : Nat,
        tEnd.regs .nat [] "left" = some (Tile.scalar leftEnd) ∧
        leftEnd ≤ nsplits ∧
        (∀ i < leftEnd, arr i ≤ startTok) ∧
        (∀ i, leftEnd ≤ i → i < nsplits → startTok < arr i) := by
    intro t tEnd l r hB
    induction hB generalizing l r with
    | @stop t hcond =>
      intro _ hl hr _ hlr hrn hLo hHi
      rw [eval_bsearch_cond storeOffsetRegion storeOffsetBase hl hr] at hcond
      have hnotlt : ¬ (l < r) := of_decide_eq_false (scalar_bool_ne (Option.some.inj hcond))
      have hEq : l = r := by omega
      subst hEq
      exact ⟨l, hl, hrn, hLo, hHi⟩
    | @step t tMid tEnd hcond hbody hrest ih =>
      intro hmem hl hr hst hlr hrn hLo hHi
      rw [eval_bsearch_cond storeOffsetRegion storeOffsetBase hl hr] at hcond
      have hlt : l < r := of_decide_eq_true (scalar_bool_ne (Option.some.inj hcond))
      obtain ⟨hStep, hMem', hSt', hBr⟩ :=
        binarySearch_step_exact storeOffsetRegion storeOffsetBase hl hr hst hlt
      have hReadEq :
          t.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + (l + r) / 2) =
          arr ((l + r) / 2) := by
        cases t; cases s; simp only at hmem; subst hmem; rfl
      by_cases hle : t.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + (l + r) / 2) ≤ startTok
      · simp only [hle, ↓reduceIte] at hStep hMem' hSt' hBr
        rw [hStep] at hbody
        injection hbody with hEqMid
        subst hEqMid
        have hMidLe : arr ((l + r) / 2) ≤ startTok := by rwa [← hReadEq]
        refine ih ((l + r) / 2 + 1) r (hMem'.trans hmem) hBr.1 hBr.2.1 hSt' hBr.2.2.1 hrn ?_ hHi
        intro i hi
        have hiLe : i ≤ (l + r) / 2 := by omega
        have hMidLt : (l + r) / 2 < nsplits := by omega
        exact Int.le_trans (hMono i ((l + r) / 2) hiLe hMidLt) hMidLe
      · simp only [hle, ↓reduceIte] at hStep hMem' hSt' hBr
        rw [hStep] at hbody
        injection hbody with hEqMid
        subst hEqMid
        have hMidGt : startTok < arr ((l + r) / 2) :=
          Int.lt_of_not_ge (by rw [← hReadEq]; exact hle)
        refine ih l ((l + r) / 2) (hMem'.trans hmem) hBr.1 hBr.2.1 hSt' hBr.2.2.1
          (Nat.le_trans hBr.2.2.2.1 hrn) hLo ?_
        intro i hi hin
        exact Int.lt_of_lt_of_le hMidGt (hMono ((l + r) / 2) i hi hin)
  obtain ⟨leftEnd, hLEnd, hBound, hLo, hHi⟩ :=
    hGen s sEnd 0 nsplits hBig rfl hL hR hSt (Nat.zero_le nsplits) (Nat.le_refl nsplits)
      (fun _ hi => absurd hi (Nat.not_lt_zero _))
      (fun _ hi hin => absurd hin (Nat.not_lt.mpr hi))
  exact ⟨leftEnd, hLEnd, hBound, by omega, hLo, hHi⟩

/-! ## Section 3: Exact V2 Loop 2 — Cursor Loop (`D2:436–456`) -/

/-- Exact iteration fuel bound for the cursor loop `D2:436–456`:
`nsplits - currTaskIdx`. -/
def cursorFuel (currTaskIdx nsplits : Nat) : Nat :=
  nsplits - currTaskIdx

/-- Registers read or written by the cursor loop `D2:436–456`. -/
def cursorUsedRegs : List RegName :=
  ["cur_token_pos", "end_token", "curr_task_idx", "nsplits",
   "token_len_i64", "token_len_bytes_i64",
   "task_base_token", "task_num_tokens", "task_end_token_global",
   "chunk_start", "chunk_end", "valid_chunk_len",
   "in_split_offset", "read_base", "read_ptr", "write_ptr",
   "chunk_size_bytes", "peer"]

/-- Exact signed `VeriTile.Triton` AST of V2's cursor loop (`D2:436–456`):
```python
while cur_token_pos < end_token and curr_task_idx < nsplits:
    task_base_token = tl.load(store_offset + curr_task_idx)
    task_num_tokens = tl.load(output_splits + curr_task_idx)
    task_end_token_global = task_base_token + task_num_tokens
    chunk_start = tl.maximum(cur_token_pos, task_base_token)
    chunk_end = tl.minimum(end_token, task_end_token_global)
    valid_chunk_len = chunk_end - chunk_start

    if valid_chunk_len > 0:
        in_split_offset = chunk_start - task_base_token
        read_base = tl.load(source_offset + curr_task_idx)
        read_ptr = tl.cast(read_base + in_split_offset, tl.int64) * token_len_i64
        write_ptr = tl.cast(task_base_token + in_split_offset, tl.int64) * token_len_i64
        chunk_size_bytes = tl.cast(valid_chunk_len, tl.int64) * token_len_bytes_i64
        if rank_in_row:
            peer = curr_task_idx % M
        else:
            peer = curr_task_idx // M
        libshmem_device.getmem_nbi_block(recv_data + write_ptr, send_data + read_ptr, chunk_size_bytes, peer)
        cur_token_pos += valid_chunk_len
    curr_task_idx += 1
```
All scalar arithmetic, loads, guards, pointer-offset/byte-count computations,
peer routing, and cursor updates are expressed in signed `VeriTile.Triton.Stmt` over
unbounded integers (`tl.cast` to int64 omitted).
The lowered `Stmt` does not contain the `getmem_nbi_block` call, because signed
`Triton.Stmt` has no NBI get; its descriptors are a fork-side model
(`CursorGetMemCall`, `cursorIterCall?`), tracked without modifying any signed
`VeriTile/` definition. The omitted call writes only `output`, which is assumed
disjoint from `symm_splits_workspace` and `output_splits`, so it cannot change the
loop's control. NBI completion remains an open #184 obligation. -/
def cursorWhile
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat) : WhileLoop where
  cond :=
    .boolAnd .nil
      (.lt .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "end_token"))
      (.lt .nat .nil (.ref .nat [] "curr_task_idx") (.ref .nat [] "nsplits"))
  body := [
    .assign .int [] "task_base_token"
      (.load .int
        (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "curr_task_idx")))
        .none),
    .assign .int [] "task_num_tokens"
      (.load .int
        (.region outputSplitsRegion (.ref .nat [] "curr_task_idx"))
        .none),
    .assign .int [] "task_end_token_global"
      (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "task_num_tokens")),
    .assign .int [] "chunk_start"
      (.ite
        (.le .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "task_base_token"))
        (.ref .int [] "task_base_token")
        (.ref .int [] "cur_token_pos")),
    .assign .int [] "chunk_end"
      (.ite
        (.le .int .nil (.ref .int [] "end_token") (.ref .int [] "task_end_token_global"))
        (.ref .int [] "end_token")
        (.ref .int [] "task_end_token_global")),
    .assign .int [] "valid_chunk_len"
      (.sub .int .nil (.ref .int [] "chunk_end") (.ref .int [] "chunk_start")),
    .ifThen
      (.gt .int .nil (.ref .int [] "valid_chunk_len") (.constInt 0))
      [
        .assign .int [] "in_split_offset"
          (.sub .int .nil (.ref .int [] "chunk_start") (.ref .int [] "task_base_token")),
        .assign .int [] "read_base"
          (.load .int
            (.region sourceOffsetRegion (.add .nat .nil (.constNat sourceOffsetBase) (.ref .nat [] "curr_task_idx")))
            .none),
        .assign .int [] "read_ptr"
          (.mul .int .nil
            (.add .int .nil (.ref .int [] "read_base") (.ref .int [] "in_split_offset"))
            (.ref .int [] "token_len_i64")),
        .assign .int [] "write_ptr"
          (.mul .int .nil
            (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "in_split_offset"))
            (.ref .int [] "token_len_i64")),
        .assign .int [] "chunk_size_bytes"
          (.mul .int .nil (.ref .int [] "valid_chunk_len") (.ref .int [] "token_len_bytes_i64")),
        .assign .nat [] "peer"
          (if rankInRow
           then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)
           else .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)),
        .assign .int [] "cur_token_pos"
          (.add .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "valid_chunk_len"))
      ],
    .assign .nat [] "curr_task_idx"
      (.add .nat .nil (.ref .nat [] "curr_task_idx") (.constNat 1))
  ]

/-- Loop invariant for `D2:436–456`: well-typed registers with invariant
`nsplits`, `end_token`, `token_len_i64`, `token_len_bytes_i64`, and fixed memory. -/
def CursorStateInv (mem0 : RegionName → Nat → MemCell)
    (endTok tokenLenI64 tokenLenBytesI64 : Int) (nsplits : Nat)
    (s : BlockState) : Prop :=
  s.mem = mem0 ∧
  s.regs .int [] "end_token" = some (Tile.scalar endTok) ∧
  s.regs .nat [] "nsplits" = some (Tile.scalar nsplits) ∧
  s.regs .int [] "token_len_i64" = some (Tile.scalar tokenLenI64) ∧
  s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokenLenBytesI64) ∧
  ∃ (curTok : Int) (currTask : Nat),
    s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok) ∧
    s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask)

/-- Ranking function for `D2:436–456`: `nsplits - curr_task_idx`. -/
noncomputable def cursorRank (s : BlockState) : Nat :=
  match s.regs .nat [] "curr_task_idx", s.regs .nat [] "nsplits" with
  | some idx, some n => cursorFuel (idx.data PUnit.unit) (n.data PUnit.unit)
  | _, _ => 0

theorem cursorRank_of_regs {s : BlockState} {currTask nsplits : Nat}
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits)) :
    cursorRank s = cursorFuel currTask nsplits := by
  simp [cursorRank, hIdx, hN]

private theorem eval_cursor_cond
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    {s : BlockState} {curTok endTok : Int} {currTask nsplits : Nat}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits)) :
    evalOp (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).cond s =
      some (Tile.scalar (decide (curTok < endTok) && decide (currTask < nsplits))) := by
  simp [cursorWhile, evalOp, hCur, hEnd, hIdx, hN, Tile.bop, Tile.cop, ComparableDType.lt]

/-- Descriptors of the `libshmem_device.getmem_nbi_block` operands computed
on an active iteration of `D2:436–456` when `valid_chunk_len > 0`. -/
structure CursorGetMemCall where
  taskIdx : Nat
  writePtr : Int
  readPtr : Int
  chunkSizeBytes : Int
  peer : Nat
  deriving DecidableEq, Repr

/-- Exact one-step pure computation of the cursor loop's active transfer
descriptor (if `valid_chunk_len > 0`). -/
def cursorIterCall?
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (s : BlockState) (curTok endTok tokLenI64 tokLenBytesI64 : Int) (currTask : Nat) :
    Option CursorGetMemCall :=
  let taskBase := s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + currTask)
  let taskNum := s.readMemValue .int (Region.cast outputSplitsRegion) currTask
  let taskEnd := taskBase + taskNum
  let chunkStart := if curTok ≤ taskBase then taskBase else curTok
  let chunkEnd := if endTok ≤ taskEnd then endTok else taskEnd
  let validLen := chunkEnd - chunkStart
  if validLen > 0 then
    let inSplitOff := chunkStart - taskBase
    let readBase := s.readMemValue .int (Region.cast sourceOffsetRegion) (sourceOffsetBase + currTask)
    let readPtr := (readBase + inSplitOff) * tokLenI64
    let writePtr := (taskBase + inSplitOff) * tokLenI64
    let chunkBytes := validLen * tokLenBytesI64
    let peer := if rankInRow then currTask % M else currTask / M
    some ⟨currTask, writePtr, readPtr, chunkBytes, peer⟩
  else
    none

set_option maxHeartbeats 800000 in
/-- Exact one-step execution of `cursorWhile.body`, showing strict increment
`curr_task_idx' = curr_task_idx + 1` and exact computation of all chunk /
transfer-operand registers. -/
theorem cursor_step_exact
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    {s : BlockState} {curTok endTok tokLenI64 tokLenBytesI64 : Int} {currTask nsplits : Nat}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64)) :
    let taskBase := s.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + currTask)
    let taskNum := s.readMemValue .int (Region.cast outputSplitsRegion) currTask
    let taskEnd := taskBase + taskNum
    let chunkStart := if curTok ≤ taskBase then taskBase else curTok
    let chunkEnd := if endTok ≤ taskEnd then endTok else taskEnd
    let validLen := chunkEnd - chunkStart
    let nextTok := if validLen > 0 then curTok + validLen else curTok
    ∃ s',
      stepStmts (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
          sourceOffsetRegion sourceOffsetBase rankInRow M).body s = some s' ∧
      s'.mem = s.mem ∧
      s'.regs .int [] "end_token" = some (Tile.scalar endTok) ∧
      s'.regs .nat [] "nsplits" = some (Tile.scalar nsplits) ∧
      s'.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64) ∧
      s'.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64) ∧
      s'.regs .int [] "cur_token_pos" = some (Tile.scalar nextTok) ∧
      s'.regs .nat [] "curr_task_idx" = some (Tile.scalar (currTask + 1)) ∧
      (∀ call,
        cursorIterCall? storeOffsetRegion storeOffsetBase outputSplitsRegion
          sourceOffsetRegion sourceOffsetBase rankInRow M
          s curTok endTok tokLenI64 tokLenBytesI64 currTask = some call →
        s'.regs .int [] "write_ptr" = some (Tile.scalar call.writePtr) ∧
        s'.regs .int [] "read_ptr" = some (Tile.scalar call.readPtr) ∧
        s'.regs .int [] "chunk_size_bytes" = some (Tile.scalar call.chunkSizeBytes) ∧
        s'.regs .nat [] "peer" = some (Tile.scalar call.peer)) := by
  intro taskBase taskNum taskEnd chunkStart chunkEnd validLen nextTok
  let s1 := s.setReg "task_base_token" .int [] (Tile.scalar taskBase)
  let s2 := s1.setReg "task_num_tokens" .int [] (Tile.scalar taskNum)
  let s3 := s2.setReg "task_end_token_global" .int [] (Tile.scalar taskEnd)
  let s4 := s3.setReg "chunk_start" .int [] (Tile.scalar chunkStart)
  let s5 := s4.setReg "chunk_end" .int [] (Tile.scalar chunkEnd)
  let s6 := s5.setReg "valid_chunk_len" .int [] (Tile.scalar validLen)
  let innerBody : List Stmt := [
    .assign .int [] "in_split_offset"
      (.sub .int .nil (.ref .int [] "chunk_start") (.ref .int [] "task_base_token")),
    .assign .int [] "read_base"
      (.load .int
        (.region sourceOffsetRegion (.add .nat .nil (.constNat sourceOffsetBase) (.ref .nat [] "curr_task_idx")))
        .none),
    .assign .int [] "read_ptr"
      (.mul .int .nil
        (.add .int .nil (.ref .int [] "read_base") (.ref .int [] "in_split_offset"))
        (.ref .int [] "token_len_i64")),
    .assign .int [] "write_ptr"
      (.mul .int .nil
        (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "in_split_offset"))
        (.ref .int [] "token_len_i64")),
    .assign .int [] "chunk_size_bytes"
      (.mul .int .nil (.ref .int [] "valid_chunk_len") (.ref .int [] "token_len_bytes_i64")),
    .assign .nat [] "peer"
      (if rankInRow
       then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)
       else .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)),
    .assign .int [] "cur_token_pos"
      (.add .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "valid_chunk_len"))
  ]
  have h1 : stepStmt (.assign .int [] "task_base_token"
      (.load .int (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "curr_task_idx"))) .none)) s = some s1 :=
    stepStmt_assign_of_eval (by simp [evalOp, hIdx, Tile.bop, NumericDType.add, taskBase])
  have h2 : stepStmt (.assign .int [] "task_num_tokens"
      (.load .int (.region outputSplitsRegion (.ref .nat [] "curr_task_idx")) .none)) s1 = some s2 := by
    have hIdx1 : s1.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask) := by simp [s1, hIdx]
    have hRead : s1.readMemValue .int (Region.cast outputSplitsRegion) currTask = taskNum := rfl
    exact stepStmt_assign_of_eval (by simp [evalOp, hIdx1, hRead])
  have h3 : stepStmt (.assign .int [] "task_end_token_global"
      (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "task_num_tokens"))) s2 = some s3 := by
    have htb : s2.regs .int [] "task_base_token" = some (Tile.scalar taskBase) := by simp [s2, s1]
    have htn : s2.regs .int [] "task_num_tokens" = some (Tile.scalar taskNum) := by simp [s2]
    exact stepStmt_assign_of_eval (by simp [evalOp, htb, htn, Tile.bop, NumericDType.add, taskEnd])
  have h4 : stepStmt (.assign .int [] "chunk_start"
      (.ite (.le .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "task_base_token"))
        (.ref .int [] "task_base_token") (.ref .int [] "cur_token_pos"))) s3 = some s4 := by
    have hcp : s3.regs .int [] "cur_token_pos" = some (Tile.scalar curTok) := by simp [s3, s2, s1, hCur]
    have htb : s3.regs .int [] "task_base_token" = some (Tile.scalar taskBase) := by simp [s3, s2, s1]
    exact stepStmt_assign_of_eval (by
      by_cases hle : curTok ≤ taskBase <;>
        simp [evalOp, hcp, htb, Tile.cop, ComparableDType.le, hle, chunkStart])
  have h5 : stepStmt (.assign .int [] "chunk_end"
      (.ite (.le .int .nil (.ref .int [] "end_token") (.ref .int [] "task_end_token_global"))
        (.ref .int [] "end_token") (.ref .int [] "task_end_token_global"))) s4 = some s5 := by
    have het : s4.regs .int [] "end_token" = some (Tile.scalar endTok) := by simp [s4, s3, s2, s1, hEnd]
    have hte : s4.regs .int [] "task_end_token_global" = some (Tile.scalar taskEnd) := by simp [s4, s3]
    exact stepStmt_assign_of_eval (by
      by_cases hle : endTok ≤ taskEnd <;>
        simp [evalOp, het, hte, Tile.cop, ComparableDType.le, hle, chunkEnd])
  have h6 : stepStmt (.assign .int [] "valid_chunk_len"
      (.sub .int .nil (.ref .int [] "chunk_end") (.ref .int [] "chunk_start"))) s5 = some s6 := by
    have hce : s5.regs .int [] "chunk_end" = some (Tile.scalar chunkEnd) := by simp [s5]
    have hcs : s5.regs .int [] "chunk_start" = some (Tile.scalar chunkStart) := by simp [s5, s4]
    exact stepStmt_assign_of_eval (by simp [evalOp, hce, hcs, Tile.bop, NumericDType.sub, validLen])
  have hGtEval : evalOp (.gt .int .nil (.ref .int [] "valid_chunk_len") (.constInt 0)) s6 =
      some (Tile.scalar (decide (validLen > 0))) := by
    have hv : s6.regs .int [] "valid_chunk_len" = some (Tile.scalar validLen) := by simp [s6]
    simp [evalOp, hv, Tile.cop, ComparableDType.gt]
  by_cases hpos : validLen > 0
  · let inSplitOff := chunkStart - taskBase
    let readBase := s.readMemValue .int (Region.cast sourceOffsetRegion) (sourceOffsetBase + currTask)
    let readPtr := (readBase + inSplitOff) * tokLenI64
    let writePtr := (taskBase + inSplitOff) * tokLenI64
    let chunkBytes := validLen * tokLenBytesI64
    let peer := if rankInRow then currTask % M else currTask / M
    let s7 := s6.setReg "in_split_offset" .int [] (Tile.scalar inSplitOff)
    let s8 := s7.setReg "read_base" .int [] (Tile.scalar readBase)
    let s9 := s8.setReg "read_ptr" .int [] (Tile.scalar readPtr)
    let s10 := s9.setReg "write_ptr" .int [] (Tile.scalar writePtr)
    let s11 := s10.setReg "chunk_size_bytes" .int [] (Tile.scalar chunkBytes)
    let s12 := s11.setReg "peer" .nat [] (Tile.scalar peer)
    let s13 := s12.setReg "cur_token_pos" .int [] (Tile.scalar (curTok + validLen))
    let s14 := s13.setReg "curr_task_idx" .nat [] (Tile.scalar (currTask + 1))
    have h7 : stepStmt (.assign .int [] "in_split_offset"
        (.sub .int .nil (.ref .int [] "chunk_start") (.ref .int [] "task_base_token"))) s6 = some s7 := by
      have hcs : s6.regs .int [] "chunk_start" = some (Tile.scalar chunkStart) := by simp [s6, s5, s4]
      have htb : s6.regs .int [] "task_base_token" = some (Tile.scalar taskBase) := by simp [s6, s5, s4, s3, s2, s1]
      exact stepStmt_assign_of_eval (by simp [evalOp, hcs, htb, Tile.bop, NumericDType.sub, inSplitOff])
    have h8 : stepStmt (.assign .int [] "read_base"
        (.load .int (.region sourceOffsetRegion (.add .nat .nil (.constNat sourceOffsetBase) (.ref .nat [] "curr_task_idx"))) .none)) s7 = some s8 := by
      have hIdx7 : s7.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask) := by
        simp [s7, s6, s5, s4, s3, s2, s1, hIdx]
      have hRead : s7.readMemValue .int (Region.cast sourceOffsetRegion) (sourceOffsetBase + currTask) = readBase := rfl
      exact stepStmt_assign_of_eval (by simp [evalOp, hIdx7, Tile.bop, NumericDType.add, hRead])
    have h9 : stepStmt (.assign .int [] "read_ptr"
        (.mul .int .nil (.add .int .nil (.ref .int [] "read_base") (.ref .int [] "in_split_offset"))
          (.ref .int [] "token_len_i64"))) s8 = some s9 := by
      have hrb : s8.regs .int [] "read_base" = some (Tile.scalar readBase) := by simp [s8]
      have his : s8.regs .int [] "in_split_offset" = some (Tile.scalar inSplitOff) := by simp [s8, s7]
      have htl : s8.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64) := by
        simp [s8, s7, s6, s5, s4, s3, s2, s1, hTok]
      exact stepStmt_assign_of_eval (by
        simp [evalOp, hrb, his, htl, Tile.bop, NumericDType.add, NumericDType.mul, readPtr])
    have h10 : stepStmt (.assign .int [] "write_ptr"
        (.mul .int .nil (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "in_split_offset"))
          (.ref .int [] "token_len_i64"))) s9 = some s10 := by
      have htb : s9.regs .int [] "task_base_token" = some (Tile.scalar taskBase) := by
        simp [s9, s8, s7, s6, s5, s4, s3, s2, s1]
      have his : s9.regs .int [] "in_split_offset" = some (Tile.scalar inSplitOff) := by simp [s9, s8, s7]
      have htl : s9.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64) := by
        simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, hTok]
      exact stepStmt_assign_of_eval (by
        simp [evalOp, htb, his, htl, Tile.bop, NumericDType.add, NumericDType.mul, writePtr])
    have h11 : stepStmt (.assign .int [] "chunk_size_bytes"
        (.mul .int .nil (.ref .int [] "valid_chunk_len") (.ref .int [] "token_len_bytes_i64"))) s10 = some s11 := by
      have hv : s10.regs .int [] "valid_chunk_len" = some (Tile.scalar validLen) := by simp [s10, s9, s8, s7, s6]
      have hb : s10.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64) := by
        simp [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, hBytes]
      exact stepStmt_assign_of_eval (by simp [evalOp, hv, hb, Tile.bop, NumericDType.mul, chunkBytes])
    have h12 : stepStmt (.assign .nat [] "peer"
        (if rankInRow
         then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)
         else .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M))) s11 = some s12 := by
      have hIdx11 : s11.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask) := by
        simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, hIdx]
      exact stepStmt_assign_of_eval (by
        cases rankInRow <;>
          simp [evalOp, hIdx11, Tile.bop, IntegralDType.mod, IntegralDType.floorDiv, peer])
    have h13 : stepStmt (.assign .int [] "cur_token_pos"
        (.add .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "valid_chunk_len"))) s12 = some s13 := by
      have hcp : s12.regs .int [] "cur_token_pos" = some (Tile.scalar curTok) := by
        simp [s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, hCur]
      have hv : s12.regs .int [] "valid_chunk_len" = some (Tile.scalar validLen) := by
        simp [s12, s11, s10, s9, s8, s7, s6]
      exact stepStmt_assign_of_eval (by simp [evalOp, hcp, hv, Tile.bop, NumericDType.add])
    have hIf : stepStmt (.ifThen (.gt .int .nil (.ref .int [] "valid_chunk_len") (.constInt 0)) innerBody) s6 = some s13 := by
      unfold stepStmt
      rw [hGtEval]
      simp only [Bind.bind, Option.bind, Tile.scalar_data, hpos, decide_true, ↓reduceIte, innerBody]
      rw [stepStmts.cons_some h7, stepStmts.cons_some h8, stepStmts.cons_some h9,
          stepStmts.cons_some h10, stepStmts.cons_some h11, stepStmts.cons_some h12,
          stepStmts.cons_some h13, stepStmts.nil]
    have h14 : stepStmt (.assign .nat [] "curr_task_idx"
        (.add .nat .nil (.ref .nat [] "curr_task_idx") (.constNat 1))) s13 = some s14 := by
      have hIdx13 : s13.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask) := by
        simp [s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, hIdx]
      exact stepStmt_assign_of_eval (by simp [evalOp, hIdx13, Tile.bop, NumericDType.add])
    refine ⟨s14, ?_, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [cursorWhile]
      rw [stepStmts.cons_some h1, stepStmts.cons_some h2, stepStmts.cons_some h3,
          stepStmts.cons_some h4, stepStmts.cons_some h5, stepStmts.cons_some h6,
          stepStmts.cons_some hIf, stepStmts.cons_some h14, stepStmts.nil]
    · simp only [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
        BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hEnd]
    · simp only [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
        BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hN]
    · simp only [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
        BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hTok]
    · simp only [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1,
        BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hBytes]
    · simp only [s14, s13, BlockState.setReg_same, BlockState.setReg_ne_name,
        ne_eq, String.reduceEq, not_false_eq_true, nextTok, hpos, ↓reduceIte]
    · simp only [s14, BlockState.setReg_same]
    · intro call hcall
      simp only [cursorIterCall?, taskBase, taskNum, taskEnd, chunkStart, chunkEnd, validLen,
        hpos, ↓reduceIte, Option.some.injEq] at hcall
      subst hcall
      refine ⟨?_, ?_, ?_, ?_⟩
      · simp only [s14, s13, s12, s11, s10, BlockState.setReg_same, BlockState.setReg_ne_name,
          ne_eq, String.reduceEq, not_false_eq_true, writePtr, inSplitOff]; rfl
      · simp only [s14, s13, s12, s11, s10, s9, BlockState.setReg_same, BlockState.setReg_ne_name,
          ne_eq, String.reduceEq, not_false_eq_true, readPtr, readBase, inSplitOff]; rfl
      · simp only [s14, s13, s12, s11, BlockState.setReg_same, BlockState.setReg_ne_name,
          ne_eq, String.reduceEq, not_false_eq_true, chunkBytes]; rfl
      · simp only [s14, s13, s12, BlockState.setReg_same, BlockState.setReg_ne_name,
          ne_eq, String.reduceEq, not_false_eq_true, peer]
  · let s14 := s6.setReg "curr_task_idx" .nat [] (Tile.scalar (currTask + 1))
    have hIf : stepStmt (.ifThen (.gt .int .nil (.ref .int [] "valid_chunk_len") (.constInt 0)) innerBody) s6 = some s6 := by
      unfold stepStmt
      rw [hGtEval]
      simp [hpos]
    have h14 : stepStmt (.assign .nat [] "curr_task_idx"
        (.add .nat .nil (.ref .nat [] "curr_task_idx") (.constNat 1))) s6 = some s14 := by
      have hIdx6 : s6.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask) := by
        simp [s6, s5, s4, s3, s2, s1, hIdx]
      exact stepStmt_assign_of_eval (by simp [evalOp, hIdx6, Tile.bop, NumericDType.add])
    refine ⟨s14, ?_, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [cursorWhile]
      rw [stepStmts.cons_some h1, stepStmts.cons_some h2, stepStmts.cons_some h3,
          stepStmts.cons_some h4, stepStmts.cons_some h5, stepStmts.cons_some h6,
          stepStmts.cons_some hIf, stepStmts.cons_some h14, stepStmts.nil]
    · simp [s14, s6, s5, s4, s3, s2, s1, hEnd]
    · simp [s14, s6, s5, s4, s3, s2, s1, hN]
    · simp [s14, s6, s5, s4, s3, s2, s1, hTok]
    · simp [s14, s6, s5, s4, s3, s2, s1, hBytes]
    · simp [s14, s6, s5, s4, s3, s2, s1, hCur, nextTok, hpos]
    · simp [s14]
    · intro call hcall
      exfalso
      have hNone : cursorIterCall? storeOffsetRegion storeOffsetBase outputSplitsRegion
          sourceOffsetRegion sourceOffsetBase rankInRow M
          s curTok endTok tokLenI64 tokLenBytesI64 currTask = none := by
        unfold cursorIterCall?
        exact if_neg hpos
      rw [hNone] at hcall
      cases hcall

theorem cursor_cond_ignores_reg
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ cursorUsedRegs) :
    OpIgnoresReg fuelReg
      (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).cond := by
  have h1 : "cur_token_pos" ≠ fuelReg := by intro h; exact hFresh (by simp [cursorUsedRegs, h])
  have h2 : "end_token" ≠ fuelReg := by intro h; exact hFresh (by simp [cursorUsedRegs, h])
  have h3 : "curr_task_idx" ≠ fuelReg := by intro h; exact hFresh (by simp [cursorUsedRegs, h])
  have h4 : "nsplits" ≠ fuelReg := by intro h; exact hFresh (by simp [cursorUsedRegs, h])
  intro s1 s2 hAgree
  simp only [cursorWhile, evalOp]
  rw [hAgree.2.2.2.2 .int [] "cur_token_pos" h1,
      hAgree.2.2.2.2 .int [] "end_token" h2,
      hAgree.2.2.2.2 .nat [] "curr_task_idx" h3,
      hAgree.2.2.2.2 .nat [] "nsplits" h4]

private theorem evalOp_ref_agree {r : RegName} {s1 s2 : BlockState}
    (hAgree : AgreeExcept r s1 s2) {d : TileDType} {sh : TileShape} {nm : RegName}
    (hnm : nm ≠ r) :
    evalOp (.ref d sh nm) s1 = evalOp (.ref d sh nm) s2 := by
  unfold evalOp
  exact hAgree.2.2.2.2 d sh nm hnm

private theorem stepStmt_assign_agree {r : RegName} {d : TileDType} {sh : TileShape}
    (nm : RegName) (e : Op d sh) (he : OpIgnoresReg r e) :
    ∀ s1 s2 s1', AgreeExcept r s1 s2 →
    stepStmt (.assign d sh nm e) s1 = some s1' →
    ∃ s2', stepStmt (.assign d sh nm e) s2 = some s2' ∧ AgreeExcept r s1' s2' := by
  intro s1 s2 s1' hAgree h1
  unfold stepStmt at h1 ⊢
  rw [he s1 s2 hAgree] at h1
  cases hv : evalOp e s2 with
  | none => simp [hv] at h1
  | some v =>
    simp [hv] at h1
    subst h1
    exact ⟨s2.setReg nm d sh v, by simp, hAgree.setReg_other nm d sh v⟩

private theorem stepStmts_cons_agree {r : RegName} {st : Stmt} {rest : List Stmt}
    (hst : ∀ s1 s2 s1', AgreeExcept r s1 s2 → stepStmt st s1 = some s1' →
      ∃ s2', stepStmt st s2 = some s2' ∧ AgreeExcept r s1' s2')
    (hrest : StmtsIgnoreReg r rest) :
    StmtsIgnoreReg r (st :: rest) := by
  intro s1 s2 s1' hAgree h1
  unfold stepStmts at h1
  cases ha : stepStmt st s1 with
  | none => simp [ha] at h1
  | some m1 =>
    simp [ha] at h1
    obtain ⟨m2, ha2, hAgreeM⟩ := hst s1 s2 m1 hAgree ha
    obtain ⟨s2', h2, hAgreeEnd⟩ := hrest m1 m2 s1' hAgreeM h1
    exact ⟨s2', by rw [stepStmts.cons_some ha2]; exact h2, hAgreeEnd⟩

private theorem stepStmt_ifThen_agree {r : RegName} {cond : Op .bool []} {body : List Stmt}
    (hcond : OpIgnoresReg r cond) (hbody : StmtsIgnoreReg r body) :
    ∀ s1 s2 s1', AgreeExcept r s1 s2 → stepStmt (.ifThen cond body) s1 = some s1' →
      ∃ s2', stepStmt (.ifThen cond body) s2 = some s2' ∧ AgreeExcept r s1' s2' := by
  intro s1 s2 s1' hAgree h1
  unfold stepStmt at h1 ⊢
  rw [hcond s1 s2 hAgree] at h1
  cases hc : evalOp cond s2 with
  | none => simp [hc] at h1
  | some c =>
    simp only [hc, Bind.bind, Option.bind] at h1 ⊢
    cases hb : c.data PUnit.unit with
    | false =>
      simp only [hb, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h1 ⊢
      subst h1
      exact ⟨s2, rfl, hAgree⟩
    | true =>
      simp only [hb, ↓reduceIte] at h1 ⊢
      exact hbody s1 s2 s1' hAgree h1

theorem cursor_body_ignores_reg
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ cursorUsedRegs) :
    StmtsIgnoreReg fuelReg
      (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).body := by
  have hNe : ∀ nm, nm ∈ cursorUsedRegs → nm ≠ fuelReg := by
    intro nm hmem heq; subst heq; exact hFresh hmem
  have hRef : ∀ (d : TileDType) (nm : RegName), nm ∈ cursorUsedRegs →
      OpIgnoresReg fuelReg (.ref d [] nm) := by
    intro d nm hmem s1 s2 hA; exact evalOp_ref_agree hA (hNe nm hmem)
  have hLoadRegion : ∀ (reg : Region .int) (off : Op .nat []),
      OpIgnoresReg fuelReg off → OpIgnoresReg fuelReg (.load .int (.region reg off) .none) := by
    intro reg off hoff s1 s2 hA
    simp only [evalOp]
    rw [hoff s1 s2 hA]
    cases evalOp off s2 with
    | none => rfl
    | some v =>
      simp only [Bind.bind, Option.bind, Option.some.injEq]
      congr 1; funext i
      exact hA.readMemValue_eq .int (Region.cast reg) (v.data i)
  have hAddNat : ∀ a b, OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.add .nat .nil a b) := by
    intro a b ha hb s1 s2 hA; simp only [evalOp]; rw [ha s1 s2 hA, hb s1 s2 hA]
  have hAddInt : ∀ a b, OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.add .int .nil a b) := by
    intro a b ha hb s1 s2 hA; simp only [evalOp]; rw [ha s1 s2 hA, hb s1 s2 hA]
  have hSubInt : ∀ a b, OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.sub .int .nil a b) := by
    intro a b ha hb s1 s2 hA; simp only [evalOp]; rw [ha s1 s2 hA, hb s1 s2 hA]
  have hMulInt : ∀ a b, OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.mul .int .nil a b) := by
    intro a b ha hb s1 s2 hA; simp only [evalOp]; rw [ha s1 s2 hA, hb s1 s2 hA]
  have hLeInt : ∀ a b, OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.le .int .nil a b) := by
    intro a b ha hb s1 s2 hA; simp only [evalOp]; rw [ha s1 s2 hA, hb s1 s2 hA]
  have hGtInt : ∀ a b, OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.gt .int .nil a b) := by
    intro a b ha hb s1 s2 hA; simp only [evalOp]; rw [ha s1 s2 hA, hb s1 s2 hA]
  have hIteInt : ∀ c a b, OpIgnoresReg fuelReg c → OpIgnoresReg fuelReg a → OpIgnoresReg fuelReg b →
      OpIgnoresReg fuelReg (.ite (dtype := .int) (shape := []) c a b) := by
    intro c a b hc ha hb s1 s2 hA
    simp only [evalOp]
    rw [hc s1 s2 hA]
    cases evalOp c s2 with
    | none => rfl
    | some vc =>
      simp only [Bind.bind, Option.bind]
      cases vc.data PUnit.unit <;> simp [ha s1 s2 hA, hb s1 s2 hA]
  have hPeer : OpIgnoresReg fuelReg
      (if rankInRow
       then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)
       else .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)) := by
    have hIdxNe : "curr_task_idx" ≠ fuelReg := hNe "curr_task_idx" (by simp [cursorUsedRegs])
    cases rankInRow <;> intro s1 s2 hA <;>
      simp only [evalOp, ↓reduceIte, Bool.false_eq_true] <;> rw [hA.2.2.2.2 .nat [] "curr_task_idx" hIdxNe]
  have hConstNat : ∀ n, OpIgnoresReg fuelReg (.constNat n) := fun _ _ _ _ => by simp [evalOp]
  have hConstInt : ∀ n, OpIgnoresReg fuelReg (.constInt n) := fun _ _ _ _ => by simp [evalOp]
  have hNil : StmtsIgnoreReg fuelReg [] := fun s1 s2 s1' hA h1 => by
    simp at h1; subst h1; exact ⟨s2, stepStmts.nil, hA⟩
  have hInner : StmtsIgnoreReg fuelReg
      [
        .assign .int [] "in_split_offset"
          (.sub .int .nil (.ref .int [] "chunk_start") (.ref .int [] "task_base_token")),
        .assign .int [] "read_base"
          (.load .int
            (.region sourceOffsetRegion (.add .nat .nil (.constNat sourceOffsetBase) (.ref .nat [] "curr_task_idx")))
            .none),
        .assign .int [] "read_ptr"
          (.mul .int .nil
            (.add .int .nil (.ref .int [] "read_base") (.ref .int [] "in_split_offset"))
            (.ref .int [] "token_len_i64")),
        .assign .int [] "write_ptr"
          (.mul .int .nil
            (.add .int .nil (.ref .int [] "task_base_token") (.ref .int [] "in_split_offset"))
            (.ref .int [] "token_len_i64")),
        .assign .int [] "chunk_size_bytes"
          (.mul .int .nil (.ref .int [] "valid_chunk_len") (.ref .int [] "token_len_bytes_i64")),
        .assign .nat [] "peer"
          (if rankInRow
           then .mod .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)
           else .floorDiv .nat .nil (.ref .nat [] "curr_task_idx") (.constNat M)),
        .assign .int [] "cur_token_pos"
          (.add .int .nil (.ref .int [] "cur_token_pos") (.ref .int [] "valid_chunk_len"))
      ] :=
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hSubInt _ _
      (hRef .int "chunk_start" (by simp [cursorUsedRegs]))
      (hRef .int "task_base_token" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hLoadRegion _ _ (hAddNat _ _
      (hConstNat _) (hRef .nat "curr_task_idx" (by simp [cursorUsedRegs]))))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hMulInt _ _
      (hAddInt _ _ (hRef .int "read_base" (by simp [cursorUsedRegs]))
        (hRef .int "in_split_offset" (by simp [cursorUsedRegs])))
      (hRef .int "token_len_i64" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hMulInt _ _
      (hAddInt _ _ (hRef .int "task_base_token" (by simp [cursorUsedRegs]))
        (hRef .int "in_split_offset" (by simp [cursorUsedRegs])))
      (hRef .int "token_len_i64" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hMulInt _ _
      (hRef .int "valid_chunk_len" (by simp [cursorUsedRegs]))
      (hRef .int "token_len_bytes_i64" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ hPeer) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hAddInt _ _
      (hRef .int "cur_token_pos" (by simp [cursorUsedRegs]))
      (hRef .int "valid_chunk_len" (by simp [cursorUsedRegs])))) hNil
  simp only [cursorWhile]
  exact
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hLoadRegion _ _ (hAddNat _ _
      (hConstNat _) (hRef .nat "curr_task_idx" (by simp [cursorUsedRegs]))))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hLoadRegion _ _
      (hRef .nat "curr_task_idx" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hAddInt _ _
      (hRef .int "task_base_token" (by simp [cursorUsedRegs]))
      (hRef .int "task_num_tokens" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hIteInt _ _ _
      (hLeInt _ _ (hRef .int "cur_token_pos" (by simp [cursorUsedRegs]))
        (hRef .int "task_base_token" (by simp [cursorUsedRegs])))
      (hRef .int "task_base_token" (by simp [cursorUsedRegs]))
      (hRef .int "cur_token_pos" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hIteInt _ _ _
      (hLeInt _ _ (hRef .int "end_token" (by simp [cursorUsedRegs]))
        (hRef .int "task_end_token_global" (by simp [cursorUsedRegs])))
      (hRef .int "end_token" (by simp [cursorUsedRegs]))
      (hRef .int "task_end_token_global" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hSubInt _ _
      (hRef .int "chunk_end" (by simp [cursorUsedRegs]))
      (hRef .int "chunk_start" (by simp [cursorUsedRegs])))) <|
    stepStmts_cons_agree (stepStmt_ifThen_agree
      (hGtInt _ _ (hRef .int "valid_chunk_len" (by simp [cursorUsedRegs])) (hConstInt 0)) hInner) <|
    stepStmts_cons_agree (stepStmt_assign_agree _ _ (hAddNat _ _
      (hRef .nat "curr_task_idx" (by simp [cursorUsedRegs])) (hConstNat 1))) hNil

/-- **Headline Theorem (Loop 2, `D2:436`):**
For ANY `fuel ≥ nsplits - currTaskIdx₀`, the fork-side cursor `while` loop
terminates uniquely to `sEnd` (variant `nsplits - curr_task_idx` decreases
strictly on every iteration), agrees identically with unrolled signed
`Stmt.ifThen` statements, and agrees (modulo fresh `fuelReg`) with BOTH
the static `Stmt.forLoop` lowering AND the dynamic `Stmt.forRangeDyn` lowering
whose bound is evaluated on entry as `nsplits - curr_task_idx`. -/
theorem cursor_bigStep_and_lower_equiv
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ cursorUsedRegs)
    {s : BlockState} {curTok₀ endTok tokLenI64 tokLenBytesI64 : Int}
    {currTask₀ nsplits fuel : Nat}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok₀))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask₀))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64))
    (hFuel : cursorFuel currTask₀ nsplits ≤ fuel) :
    let w := cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M
    let dynFuelOp : Op .nat [] := .sub .nat .nil (.ref .nat [] "nsplits") (.ref .nat [] "curr_task_idx")
    ∃ sEnd sFor sDyn,
      w.BigStep s sEnd ∧
      stepStmts (w.lowerUnrolled fuel) s = some sEnd ∧
      stepStmt (w.lowerForLoop fuelReg fuel) s = some sFor ∧
      stepStmt (w.lowerForRangeDyn fuelReg dynFuelOp) s = some sDyn ∧
      AgreeExcept fuelReg sFor sEnd ∧
      AgreeExcept fuelReg sDyn sEnd ∧
      evalOp w.cond sEnd = some (Tile.scalar false) ∧
      evalOp w.cond sFor = some (Tile.scalar false) ∧
      evalOp w.cond sDyn = some (Tile.scalar false) := by
  intro w dynFuelOp
  let Inv := CursorStateInv s.mem endTok tokLenI64 tokLenBytesI64 nsplits
  have hInv0 : Inv s := ⟨rfl, hEnd, hN, hTok, hBytes, curTok₀, currTask₀, hCur, hIdx⟩
  have hRank0 : cursorRank s = cursorFuel currTask₀ nsplits := cursorRank_of_regs hIdx hN
  have hCondDef : ∀ t, Inv t → ∃ b : Bool, evalOp w.cond t = some (Tile.scalar b) := by
    intro t ⟨_, hEndT, hNT, _, _, curT, idxT, hCurT, hIdxT⟩
    exact ⟨decide (curT < endTok) && decide (idxT < nsplits),
      eval_cursor_cond storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M hCurT hEndT hIdxT hNT⟩
  have hStep : ∀ t, Inv t → evalOp w.cond t = some (Tile.scalar true) →
      0 < cursorRank t ∧ ∃ t', stepStmts w.body t = some t' ∧ Inv t' ∧
        cursorRank t' < cursorRank t := by
    intro t ⟨hMemT, hEndT, hNT, hTokT, hBytesT, curT, idxT, hCurT, hIdxT⟩ hcond
    rw [eval_cursor_cond storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M hCurT hEndT hIdxT hNT] at hcond
    have hbool : (decide (curT < endTok) && decide (idxT < nsplits)) = true :=
      scalar_bool_ne (Option.some.inj hcond)
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hbool
    have hltIdx : idxT < nsplits := hbool.2
    have hRankPos : 0 < cursorRank t := by
      rw [cursorRank_of_regs hIdxT hNT, cursorFuel]
      omega
    obtain ⟨t', hBody, hMem', hEnd', hN', hTok', hBytes', hCur', hIdx', _⟩ :=
      cursor_step_exact storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M hCurT hEndT hIdxT hNT hTokT hBytesT
    refine ⟨hRankPos, t', hBody,
      ⟨hMem'.trans hMemT, hEnd', hN', hTok', hBytes', _, idxT + 1, hCur', hIdx'⟩, ?_⟩
    rw [cursorRank_of_regs hIdx' hN', cursorRank_of_regs hIdxT hNT, cursorFuel, cursorFuel]
    omega
  obtain ⟨sEnd, hBig, _, hEndFalse, hUnroll⟩ :=
    while_lower_equiv_of_rank w Inv cursorRank hCondDef hStep hInv0 fuel (by rw [hRank0]; exact hFuel)
  obtain ⟨sEndExact, hBigExact, _, _, hUnrollExact⟩ :=
    while_lower_equiv_of_rank w Inv cursorRank hCondDef hStep hInv0 (cursorFuel currTask₀ nsplits)
      (by rw [hRank0])
  have hSame : sEndExact = sEnd := WhileLoop.BigStep.deterministic hBigExact hBig
  rw [hSame] at hUnrollExact
  have hCondIndep := cursor_cond_ignores_reg storeOffsetRegion storeOffsetBase outputSplitsRegion
    sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFresh
  have hBodyIndep := cursor_body_ignores_reg storeOffsetRegion storeOffsetBase outputSplitsRegion
    sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFresh
  obtain ⟨sFor, hFor, hAgreeFor, hForFalse⟩ :=
    while_lowerForLoop_of_unrolled w fuelReg fuel hCondIndep hBodyIndep hUnroll hEndFalse
  have hEvalDyn : evalOp dynFuelOp s = some (Tile.scalar (cursorFuel currTask₀ nsplits)) := by
    simp [dynFuelOp, evalOp, hN, hIdx, Tile.bop, NumericDType.sub, cursorFuel]
  obtain ⟨sDyn, hDyn, hAgreeDyn, hDynFalse⟩ :=
    while_lowerForRangeDyn_of_unrolled w fuelReg dynFuelOp (cursorFuel currTask₀ nsplits)
      hCondIndep hBodyIndep hEvalDyn hUnrollExact hEndFalse
  exact ⟨sEnd, sFor, sDyn, hBig, hUnroll, hFor, hDyn, hAgreeFor, hAgreeDyn,
    hEndFalse, hForFalse, hDynFalse⟩

/-! ### Transfer-trace equivalence for `libshmem_device.getmem_nbi_block` -/

/-- Fork-side unbounded `while` transfer-descriptor trace for `D2:436–456`. -/
inductive CursorWhileTrace
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (endTok tokLenI64 tokLenBytesI64 : Int) (nsplits : Nat) :
    BlockState → List CursorGetMemCall → BlockState → Prop where
  | stop {s : BlockState} {curTok : Int} {currTask : Nat}
      (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok))
      (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask))
      (hDone : ¬ (curTok < endTok ∧ currTask < nsplits)) :
      CursorWhileTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits
        s [] s
  | step {s sMid sEnd : BlockState} {curTok : Int} {currTask : Nat} {rest : List CursorGetMemCall}
      (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok))
      (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask))
      (hActive : curTok < endTok ∧ currTask < nsplits)
      (hBody : stepStmts (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).body s = some sMid)
      (hRest : CursorWhileTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits
        sMid rest sEnd) :
      CursorWhileTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits
        s ((cursorIterCall? storeOffsetRegion storeOffsetBase outputSplitsRegion
            sourceOffsetRegion sourceOffsetBase rankInRow M
            s curTok endTok tokLenI64 tokLenBytesI64 currTask).toList ++ rest) sEnd

/-- Fuel-bounded lowered transfer-descriptor trace (matching `lowerUnrolled` / `lowerForLoop`). -/
noncomputable def cursorFuelTrace
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (endTok tokLenI64 tokLenBytesI64 : Int) (nsplits : Nat) :
    Nat → BlockState → Option (List CursorGetMemCall × BlockState)
  | 0, s => some ([], s)
  | k + 1, s => do
    let curTok ← s.regs .int [] "cur_token_pos"
    let currTask ← s.regs .nat [] "curr_task_idx"
    if decide (curTok.data PUnit.unit < endTok) && decide (currTask.data PUnit.unit < nsplits) then
      let sMid ← stepStmts (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).body s
      let call := cursorIterCall? storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M
        s (curTok.data PUnit.unit) endTok tokLenI64 tokLenBytesI64 (currTask.data PUnit.unit)
      let (rest, sEnd) ← cursorFuelTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits k sMid
      some (call.toList ++ rest, sEnd)
    else
      cursorFuelTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits k s

private theorem cursorFuelTrace_of_done
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (endTok tokLenI64 tokLenBytesI64 : Int) (nsplits : Nat)
    (k : Nat) {s : BlockState} {curTok : Int} {currTask : Nat}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask))
    (hDone : ¬ (curTok < endTok ∧ currTask < nsplits)) :
    cursorFuelTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits k s =
    some ([], s) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hFalse : (decide (curTok < endTok) && decide (currTask < nsplits)) = false := by
      cases h1 : decide (curTok < endTok) <;> cases h2 : decide (currTask < nsplits)
      · rfl
      · rfl
      · rfl
      · exact absurd ⟨of_decide_eq_true h1, of_decide_eq_true h2⟩ hDone
    unfold cursorFuelTrace
    rw [hCur]
    simp only [Option.bind_eq_bind, Option.bind_some]
    rw [hIdx]
    simp only [Option.bind_some, Tile.scalar_data]
    split
    · rename_i hCond
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
      exact absurd hCond hDone
    · exact ih

/-- **Headline Theorem (Transfer-trace equivalence for `D2:436–456`):**
Under `fuel ≥ nsplits - currTask₀`, the fork-side model of `getmem_nbi_block`
descriptors (`cursorIterCall?`) gives the same descriptor sequence for the unbounded
`while` loop and for its fuel-bounded unfolding, with at most `nsplits - currTask₀`
descriptors and none after loop termination. The lowered `Stmt` itself does not
contain the call (signed `Triton.Stmt` has no NBI get); `cursor_step_exact` ties each
descriptor to the registers the lowered body writes. The omitted call writes only
`output`, which is assumed disjoint from `symm_splits_workspace` and `output_splits`,
so it cannot change the loop's control. -/
theorem cursor_trace_equiv
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    {s : BlockState} {curTok₀ endTok tokLenI64 tokLenBytesI64 : Int}
    {currTask₀ nsplits fuel : Nat}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok₀))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask₀))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64))
    (hFuel : cursorFuel currTask₀ nsplits ≤ fuel) :
    ∃ calls sEnd,
      CursorWhileTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits
        s calls sEnd ∧
      cursorFuelTrace storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits
        fuel s = some (calls, sEnd) ∧
      calls.length ≤ cursorFuel currTask₀ nsplits := by
  induction fuel generalizing s curTok₀ currTask₀ with
  | zero =>
    have hGe : nsplits ≤ currTask₀ := by unfold cursorFuel at hFuel; omega
    have hDone : ¬ (curTok₀ < endTok ∧ currTask₀ < nsplits) := fun h => by omega
    exact ⟨[], s, .stop hCur hIdx hDone, rfl, by simp⟩
  | succ k ih =>
    by_cases hActive : curTok₀ < endTok ∧ currTask₀ < nsplits
    · obtain ⟨sMid, hBody, _, hEnd', hN', hTok', hBytes', hCur', hIdx', _⟩ :=
        cursor_step_exact storeOffsetRegion storeOffsetBase outputSplitsRegion
          sourceOffsetRegion sourceOffsetBase rankInRow M
          hCur hEnd hIdx hN hTok hBytes
      have hFuel' : cursorFuel (currTask₀ + 1) nsplits ≤ k := by
        unfold cursorFuel at hFuel ⊢; omega
      obtain ⟨rest, sEnd, hTraceRest, hFuelRest, hLenRest⟩ :=
        ih hCur' hEnd' hIdx' hN' hTok' hBytes' hFuel'
      let call := cursorIterCall? storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M
        s curTok₀ endTok tokLenI64 tokLenBytesI64 currTask₀
      refine ⟨call.toList ++ rest, sEnd, .step hCur hIdx hActive hBody hTraceRest, ?_, ?_⟩
      · have hTrue : (decide (curTok₀ < endTok) && decide (currTask₀ < nsplits)) = true := by
          simp [hActive.1, hActive.2]
        unfold cursorFuelTrace
        rw [hCur]
        simp only [Option.bind_eq_bind, Option.bind_some]
        rw [hIdx]
        simp only [Option.bind_some, Tile.scalar_data]
        split
        · rw [hBody]
          simp only [Option.bind_some]
          rw [hFuelRest]
          rfl
        · rename_i hNotCond
          exfalso
          apply hNotCond
          simp only [Bool.and_eq_true, decide_eq_true_eq]
          exact hActive
      · have hCallLen : call.toList.length ≤ 1 := by cases call <;> simp
        simp only [List.length_append]
        unfold cursorFuel at hLenRest ⊢
        omega
    · refine ⟨[], s, .stop hCur hIdx hActive,
        cursorFuelTrace_of_done storeOffsetRegion storeOffsetBase outputSplitsRegion
          sourceOffsetRegion sourceOffsetBase rankInRow M endTok tokLenI64 tokLenBytesI64 nsplits
          (k + 1) hCur hIdx hActive, by simp⟩

/-! ## Section 4: Composed D2:424–457 Sequence (`binarySearch` → handoff → `cursor`) -/

/-- Exact signed `VeriTile.Triton` statements bridging `D2:433–434`:
`curr_task_idx = tl.maximum(0, left - 1)` (in `Nat`, saturating subtraction `left - 1`)
and `cur_token_pos = start_token`. -/
def v2BridgeStmts : List Stmt := [
  .assign .nat [] "curr_task_idx" (.sub .nat .nil (.ref .nat [] "left") (.constNat 1)),
  .assign .int [] "cur_token_pos" (.ref .int [] "start_token")
]

/-- Complete lowered signed `VeriTile.Triton` statement sequence for `D2:424–457`
(inside `if count > 0:`):
1. `left = 0; right = nsplits`
2. Fixed-cap (`31`) signed `Stmt.forLoop` lowering of `D2:426–432`
3. `curr_task_idx = max(0, left - 1); cur_token_pos = start_token`
4. Dynamic `Stmt.forRangeDyn` lowering (`nsplits - curr_task_idx`) of `D2:436–456`. -/
def v2LoweredLoopSequence
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (fuelReg : RegName) : List Stmt :=
  [
    .assign .nat [] "left" (.constNat 0),
    .assign .nat [] "right" (.ref .nat [] "nsplits"),
    (binarySearchWhile storeOffsetRegion storeOffsetBase).lowerForLoop fuelReg bsearchFixedCap
  ] ++ v2BridgeStmts ++ [
    (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M).lowerForRangeDyn
      fuelReg (.sub .nat .nil (.ref .nat [] "nsplits") (.ref .nat [] "curr_task_idx"))
  ]

/-- Registers used by the combined D2:424–457 pipeline. -/
def v2PipelineUsedRegs : List RegName :=
  binarySearchUsedRegs ++ cursorUsedRegs

/-- **Headline Theorem (Composed D2:424–457 Pipeline Equivalence):**
For any `0 < nsplits < 2 ^ 31` and fresh `fuelReg`, executing the lowered finite
signed `VeriTile.Triton` sequence `v2LoweredLoopSequence` produces a state
agreeing (modulo `fuelReg`) with the exact sequential composition of the two
fork-side unbounded `while` loops (`D2:426` followed by `D2:433–434` followed by
`D2:436`). -/
theorem v2LoopsPipeline_equiv
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion : Region .int)
    (sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ v2PipelineUsedRegs)
    {s : BlockState} {nsplits : Nat} {startTok endTok tokLenI64 tokLenBytesI64 : Int}
    (hPos : 0 < nsplits) (hCap : nsplits < 2 ^ 31)
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar startTok))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64)) :
    let sInit := (s.setReg "left" .nat [] (Tile.scalar 0)).setReg "right" .nat [] (Tile.scalar nsplits)
    ∃ sAfterBsearch sBeforeCursor sEnd sLowered,
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep sInit sAfterBsearch ∧
      stepStmts v2BridgeStmts sAfterBsearch = some sBeforeCursor ∧
      (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).BigStep sBeforeCursor sEnd ∧
      stepStmts (v2LoweredLoopSequence storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg) s = some sLowered ∧
      AgreeExcept fuelReg sLowered sEnd := by
  intro sInit
  have hFreshB : fuelReg ∉ binarySearchUsedRegs := fun h =>
    hFresh (by simp [v2PipelineUsedRegs, h])
  have hFreshC : fuelReg ∉ cursorUsedRegs := fun h =>
    hFresh (by simp [v2PipelineUsedRegs, h])
  have hInitL : stepStmt (.assign .nat [] "left" (.constNat 0)) s =
      some (s.setReg "left" .nat [] (Tile.scalar 0)) :=
    stepStmt_assign_of_eval (by simp [evalOp])
  have hInitR : stepStmt (.assign .nat [] "right" (.ref .nat [] "nsplits"))
      (s.setReg "left" .nat [] (Tile.scalar 0)) = some sInit := by
    have hN' : (s.setReg "left" .nat [] (Tile.scalar 0)).regs .nat [] "nsplits" =
        some (Tile.scalar nsplits) := by simp [hN]
    exact stepStmt_assign_of_eval (by unfold evalOp; exact hN')
  have hL0 : sInit.regs .nat [] "left" = some (Tile.scalar 0) := by simp [sInit]
  have hR0 : sInit.regs .nat [] "right" = some (Tile.scalar nsplits) := by simp [sInit]
  have hSt0 : sInit.regs .int [] "start_token" = some (Tile.scalar startTok) := by simp [sInit, hSt]
  obtain ⟨sAfterBsearch, sForB, leftEnd, hBigB, hForB, hAgreeB, _, hLeftEnd, _⟩ :=
    binarySearch_fixedCap31_equiv storeOffsetRegion storeOffsetBase fuelReg hFreshB
      hPos hCap hL0 hR0 hSt0
  have hPresB : ∀ {t t'},
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep t t' →
      ∀ d sh nm, nm ∉ ["left", "right", "mid", "mid_val"] → t'.regs d sh nm = t.regs d sh nm := by
    intro t t' hB
    induction hB with
    | stop _ => intro _ _ _ _; rfl
    | @step t tMid tEnd hcond hbody hrest ih =>
      intro d sh nm hnm
      rw [ih d sh nm hnm]
      cases hL1 : t.regs .nat [] "left" with
      | none =>
        simp only [binarySearchWhile] at hbody; unfold stepStmts stepStmt at hbody; simp [evalOp, hL1] at hbody
      | some lv =>
        cases hR1 : t.regs .nat [] "right" with
        | none =>
          simp only [binarySearchWhile] at hbody; unfold stepStmts stepStmt at hbody; simp [evalOp, hL1, hR1] at hbody
        | some rv =>
          cases hSt1 : t.regs .int [] "start_token" with
          | none =>
            simp only [binarySearchWhile] at hbody
            let mid := (lv.data PUnit.unit + rv.data PUnit.unit) / 2
            let t1 := t.setReg "mid" .nat [] (Tile.scalar mid)
            have hA : stepStmt (.assign .nat [] "mid"
                (.floorDiv .nat .nil (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")) (.constNat 2))) t =
                some t1 :=
              stepStmt_assign_of_eval (by
                simp [evalOp, hL1, hR1, Tile.bop, NumericDType.add, IntegralDType.floorDiv, mid])
            rw [stepStmts.cons_some hA] at hbody
            let mv := t1.readMemValue .int (Region.cast storeOffsetRegion) (storeOffsetBase + mid)
            let t2 := t1.setReg "mid_val" .int [] (Tile.scalar mv)
            have hB' : stepStmt (.assign .int [] "mid_val"
                (.load .int (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid"))) .none)) t1 =
                some t2 := by
              have hm : t1.regs .nat [] "mid" = some (Tile.scalar mid) := by simp [t1]
              exact stepStmt_assign_of_eval (by simp [evalOp, hm, Tile.bop, NumericDType.add, mv])
            rw [stepStmts.cons_some hB'] at hbody
            have hSt2 : t2.regs .int [] "start_token" = none := by simp [t2, t1, hSt1]
            have hCondNone : evalOp (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token")) t2 = none := by
              have hm : t2.regs .int [] "mid_val" = some (Tile.scalar mv) := by simp [t2]
              simp [evalOp, hm, hSt2]
            unfold stepStmts stepStmt at hbody
            simp [hCondNone] at hbody
          | some stv =>
            have hlt : lv.data PUnit.unit < rv.data PUnit.unit := by
              have hcl := eval_bsearch_cond storeOffsetRegion storeOffsetBase
                (l := lv.data PUnit.unit) (r := rv.data PUnit.unit) (by simpa using hL1) (by simpa using hR1)
              rw [hcl] at hcond
              exact of_decide_eq_true (scalar_bool_ne (Option.some.inj hcond))
            obtain ⟨hStep, _, _, _⟩ := binarySearch_step_exact storeOffsetRegion storeOffsetBase
              (l := lv.data PUnit.unit) (r := rv.data PUnit.unit) (startTok := stv.data PUnit.unit)
              (by simpa using hL1) (by simpa using hR1) (by simpa using hSt1) hlt
            rw [hStep] at hbody
            injection hbody with hEq
            subst hEq
            have h1 : nm ≠ "left" := fun h => hnm (by simp [h])
            have h2 : nm ≠ "right" := fun h => hnm (by simp [h])
            have h3 : nm ≠ "mid" := fun h => hnm (by simp [h])
            have h4 : nm ≠ "mid_val" := fun h => hnm (by simp [h])
            by_cases hle : t.readMemValue .int (Region.cast storeOffsetRegion)
                (storeOffsetBase + (lv.data PUnit.unit + rv.data PUnit.unit) / 2) ≤ stv.data PUnit.unit <;>
              simp [hle, h1, h2, h3, h4]
  have hNB : sAfterBsearch.regs .nat [] "nsplits" = some (Tile.scalar nsplits) := by
    rw [hPresB hBigB .nat [] "nsplits" (by decide)]; simp [sInit, hN]
  have hStB : sAfterBsearch.regs .int [] "start_token" = some (Tile.scalar startTok) := by
    rw [hPresB hBigB .int [] "start_token" (by decide)]; simp [sInit, hSt]
  have hEndB : sAfterBsearch.regs .int [] "end_token" = some (Tile.scalar endTok) := by
    rw [hPresB hBigB .int [] "end_token" (by decide)]; simp [sInit, hEnd]
  have hTokB : sAfterBsearch.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64) := by
    rw [hPresB hBigB .int [] "token_len_i64" (by decide)]; simp [sInit, hTok]
  have hBytesB : sAfterBsearch.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64) := by
    rw [hPresB hBigB .int [] "token_len_bytes_i64" (by decide)]; simp [sInit, hBytes]
  let sBeforeCursor := (sAfterBsearch.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))).setReg
    "cur_token_pos" .int [] (Tile.scalar startTok)
  have hBridgeU : stepStmts v2BridgeStmts sAfterBsearch = some sBeforeCursor := by
    have hA : stepStmt (.assign .nat [] "curr_task_idx" (.sub .nat .nil (.ref .nat [] "left") (.constNat 1))) sAfterBsearch =
        some (sAfterBsearch.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))) :=
      stepStmt_assign_of_eval (by simp [evalOp, hLeftEnd, Tile.bop, NumericDType.sub])
    have hB : stepStmt (.assign .int [] "cur_token_pos" (.ref .int [] "start_token"))
        (sAfterBsearch.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))) = some sBeforeCursor := by
      have hs : (sAfterBsearch.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))).regs .int [] "start_token" =
          some (Tile.scalar startTok) := by simp [hStB]
      exact stepStmt_assign_of_eval (by unfold evalOp; exact hs)
    simp only [v2BridgeStmts]
    rw [stepStmts.cons_some hA, stepStmts.cons_some hB, stepStmts.nil]
  have hLeftFor : sForB.regs .nat [] "left" = some (Tile.scalar leftEnd) := by
    have hne : "left" ≠ fuelReg := fun h => hFreshB (by simp [binarySearchUsedRegs, h])
    rw [hAgreeB.2.2.2.2 .nat [] "left" hne, hLeftEnd]
  have hStFor : sForB.regs .int [] "start_token" = some (Tile.scalar startTok) := by
    have hne : "start_token" ≠ fuelReg := fun h => hFreshB (by simp [binarySearchUsedRegs, h])
    rw [hAgreeB.2.2.2.2 .int [] "start_token" hne, hStB]
  let sBeforeCursorF := (sForB.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))).setReg
    "cur_token_pos" .int [] (Tile.scalar startTok)
  have hBridgeF : stepStmts v2BridgeStmts sForB = some sBeforeCursorF := by
    have hA : stepStmt (.assign .nat [] "curr_task_idx" (.sub .nat .nil (.ref .nat [] "left") (.constNat 1))) sForB =
        some (sForB.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))) :=
      stepStmt_assign_of_eval (by simp [evalOp, hLeftFor, Tile.bop, NumericDType.sub])
    have hB : stepStmt (.assign .int [] "cur_token_pos" (.ref .int [] "start_token"))
        (sForB.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))) = some sBeforeCursorF := by
      have hs : (sForB.setReg "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))).regs .int [] "start_token" =
          some (Tile.scalar startTok) := by simp [hStFor]
      exact stepStmt_assign_of_eval (by unfold evalOp; exact hs)
    simp only [v2BridgeStmts]
    rw [stepStmts.cons_some hA, stepStmts.cons_some hB, stepStmts.nil]
  have hAgreeMid : AgreeExcept fuelReg sBeforeCursorF sBeforeCursor :=
    (hAgreeB.setReg_other "curr_task_idx" .nat [] (Tile.scalar (leftEnd - 1))).setReg_other
      "cur_token_pos" .int [] (Tile.scalar startTok)
  have hCurC : sBeforeCursor.regs .int [] "cur_token_pos" = some (Tile.scalar startTok) := by simp [sBeforeCursor]
  have hEndC : sBeforeCursor.regs .int [] "end_token" = some (Tile.scalar endTok) := by simp [sBeforeCursor, hEndB]
  have hIdxC : sBeforeCursor.regs .nat [] "curr_task_idx" = some (Tile.scalar (leftEnd - 1)) := by simp [sBeforeCursor]
  have hNC : sBeforeCursor.regs .nat [] "nsplits" = some (Tile.scalar nsplits) := by simp [sBeforeCursor, hNB]
  have hTokC : sBeforeCursor.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64) := by simp [sBeforeCursor, hTokB]
  have hBytesC : sBeforeCursor.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64) := by
    simp [sBeforeCursor, hBytesB]
  obtain ⟨sEnd, _, _, hBigC, hUnrollC, _, _, _, _, _, _, _⟩ :=
    cursor_bigStep_and_lower_equiv storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFreshC
      hCurC hEndC hIdxC hNC hTokC hBytesC (Nat.le_refl _)
  have hDynFuelF : evalOp (.sub .nat .nil (.ref .nat [] "nsplits") (.ref .nat [] "curr_task_idx")) sBeforeCursorF =
      some (Tile.scalar (cursorFuel (leftEnd - 1) nsplits)) := by
    have hNF : sBeforeCursorF.regs .nat [] "nsplits" = some (Tile.scalar nsplits) := by
      have hne : "nsplits" ≠ fuelReg := fun h => hFreshC (by simp [cursorUsedRegs, h])
      rw [hAgreeMid.2.2.2.2 .nat [] "nsplits" hne, hNC]
    have hIF : sBeforeCursorF.regs .nat [] "curr_task_idx" = some (Tile.scalar (leftEnd - 1)) := by
      simp [sBeforeCursorF]
    simp [evalOp, hNF, hIF, Tile.bop, NumericDType.sub, cursorFuel]
  let wC := cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
    sourceOffsetRegion sourceOffsetBase rankInRow M
  have hAuxC := stepForLoopAux_ifThen_agrees wC fuelReg
    (cursor_cond_ignores_reg storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFreshC)
    (cursor_body_ignores_reg storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFreshC)
    (cursorFuel (leftEnd - 1) nsplits) 0 sBeforeCursorF sBeforeCursor sEnd hAgreeMid hUnrollC
  rw [Nat.zero_add] at hAuxC
  obtain ⟨sLowered, hForLoopC, hAgreeEnd⟩ := hAuxC
  have hDynC : stepStmt (wC.lowerForRangeDyn fuelReg (.sub .nat .nil (.ref .nat [] "nsplits") (.ref .nat [] "curr_task_idx")))
      sBeforeCursorF = some sLowered := by
    unfold WhileLoop.lowerForRangeDyn stepStmt
    simp only [evalOp, hDynFuelF, Bind.bind, Option.bind, Tile.scalar_data]
    rw [stepForRangeAux_unit_eq_stepForLoopAux]
    exact hForLoopC
  refine ⟨sAfterBsearch, sBeforeCursor, sEnd, sLowered, hBigB, hBridgeU, hBigC, ?_, hAgreeEnd⟩
  simp only [v2LoweredLoopSequence, List.cons_append, List.nil_append]
  rw [stepStmts.cons_some hInitL, stepStmts.cons_some hInitR, stepStmts.cons_some hForB,
      stepStmts.append_some hBridgeF, stepStmts.cons_some hDynC, stepStmts.nil]

/-! ## Section 5: Fork-Side Admitting / Refusing Adapter & Refusal Controls -/

/-- Explicit refusal diagnostics returned by the fork-side D2 V2 finite-loop adapter. -/
inductive AdapterError where
  | zeroSplits
  /-- `nsplits ≥ 2 ^ 31` under the fixed 31-step cap. The model uses unbounded `Nat`;
    Triton's int32 `left + right` can overflow for nsplits > 2^30, which is outside
    this model (see the report's unbounded-integer caveat). -/
  | splitsExceedInt32Cap (nsplits : Nat)
  | insufficientBinarySearchFuel (nsplits required supplied : Nat)
  | insufficientCursorFuel (currTaskIdx nsplits required supplied : Nat)
  | invalidInitialRange (lo hi : Nat)
  | fuelRegCollision (fuelReg : RegName)
  | unsupportedWhileShape (reason : String)
  deriving DecidableEq, Repr

/-- Decidable fork-side surface syntax classifying Python `while` loops presented
to the D2 V2 adapter. Only the two exact V2 computational shapes are admitted;
all other `while` shapes (including V2's CPU spin polls at `D2:619/621`, mutated
binary search with `left = mid`, mutated cursor loops without `curr_task_idx += 1`,
and arbitrary non-monotone loops) are explicitly refused. -/
inductive WhileSurface where
  /-- Exact `D2:426–432` binary search shape (`left = mid + 1` vs `right = mid`). -/
  | v2BinarySearch (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
  /-- Exact `D2:436–456` cursor loop shape (`cur_token_pos < end_token and curr_task_idx < nsplits`,
  ending unconditionally with `curr_task_idx += 1`). -/
  | v2Cursor (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
      (outputSplitsRegion sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
      (rankInRow : Bool) (M : Nat)
  /-- Host CPU polling loop (`D2:619/621`: `while *base_ptr == -1: pass`). -/
  | cpuSpinPoll (ptrName : String) (sentinel : Int)
  /-- Mutated binary search with `left = mid` instead of `left = mid + 1` (can diverge). -/
  | mutatedBinarySearchNoPlusOne (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
  /-- Mutated cursor loop missing unconditional `curr_task_idx += 1` (can diverge). -/
  | mutatedCursorMissingIncrement
  /-- Any other unrecognized or non-monotone `while` loop shape. -/
  | otherWhile (description : String)
  deriving DecidableEq, Repr

/-- Lowering mode requested from the adapter. -/
inductive LoweringRequest where
  /-- Binary search with explicit fuel bound and initial `(left₀, right₀, nsplits)`. -/
  | binarySearchWithFuel (left₀ right₀ nsplits fuel : Nat) (fuelReg : RegName)
  /-- Binary search with fixed 31-step int32 cap (`0 < nsplits < 2 ^ 31`). -/
  | binarySearchFixedCap (nsplits : Nat) (fuelReg : RegName)
  /-- Cursor loop with explicit fuel bound and initial `(currTask₀, nsplits)`. -/
  | cursorWithFuel (currTask₀ nsplits fuel : Nat) (fuelReg : RegName)
  /-- Cursor loop with dynamic runtime bound `nsplits - curr_task_idx` (`Stmt.forRangeDyn`). -/
  | cursorDynamic (currTask₀ nsplits : Nat) (fuelReg : RegName)
  deriving DecidableEq, Repr

/-- Checked adapter for `D2:426` binary search with explicit fuel bound. -/
def lowerBinarySearchAdapter
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (left₀ right₀ nsplits fuel : Nat) (fuelReg : RegName) :
    Except AdapterError Stmt :=
  if nsplits = 0 then
    .error .zeroSplits
  else if !(decide (left₀ ≤ right₀ ∧ right₀ ≤ nsplits)) then
    .error (.invalidInitialRange left₀ right₀)
  else if fuelReg ∈ binarySearchUsedRegs then
    .error (.fuelRegCollision fuelReg)
  else
    let required := bsearchFuel (right₀ - left₀)
    if fuel < required then
      .error (.insufficientBinarySearchFuel nsplits required fuel)
    else
      .ok ((binarySearchWhile storeOffsetRegion storeOffsetBase).lowerForLoop fuelReg fuel)

/-- Checked adapter for `D2:426` binary search under the fixed 31-step cap
(`0 < nsplits < 2 ^ 31`). -/
def lowerBinarySearchFixedCapAdapter
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (nsplits : Nat) (fuelReg : RegName) :
    Except AdapterError Stmt :=
  if nsplits = 0 then
    .error .zeroSplits
  else if !(decide (nsplits < 2 ^ 31)) then
    .error (.splitsExceedInt32Cap nsplits)
  else if fuelReg ∈ binarySearchUsedRegs then
    .error (.fuelRegCollision fuelReg)
  else
    .ok ((binarySearchWhile storeOffsetRegion storeOffsetBase).lowerForLoop fuelReg bsearchFixedCap)

/-- Checked adapter for `D2:436` cursor loop with explicit fuel bound. -/
def lowerCursorAdapter
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (currTask₀ nsplits fuel : Nat) (fuelReg : RegName) :
    Except AdapterError Stmt :=
  if nsplits = 0 then
    .error .zeroSplits
  else if !(decide (currTask₀ ≤ nsplits)) then
    .error (.invalidInitialRange currTask₀ nsplits)
  else if fuelReg ∈ cursorUsedRegs then
    .error (.fuelRegCollision fuelReg)
  else
    let required := cursorFuel currTask₀ nsplits
    if fuel < required then
      .error (.insufficientCursorFuel currTask₀ nsplits required fuel)
    else
      .ok ((cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).lowerForLoop fuelReg fuel)

/-- Checked adapter for `D2:436` cursor loop with dynamic `Stmt.forRangeDyn` bound
`nsplits - curr_task_idx`. -/
def lowerCursorDynamicAdapter
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (currTask₀ nsplits : Nat) (fuelReg : RegName) :
    Except AdapterError Stmt :=
  if nsplits = 0 then
    .error .zeroSplits
  else if !(decide (currTask₀ ≤ nsplits)) then
    .error (.invalidInitialRange currTask₀ nsplits)
  else if fuelReg ∈ cursorUsedRegs then
    .error (.fuelRegCollision fuelReg)
  else
    .ok ((cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M).lowerForRangeDyn
      fuelReg (.sub .nat .nil (.ref .nat [] "nsplits") (.ref .nat [] "curr_task_idx")))

/-- Unified fork-side D2 V2 finite-loop lowering adapter.
Admits ONLY the exact `D2:426` binary search and `D2:436` cursor loop shapes
with validated bounds and fresh `fuelReg`; explicitly refuses everything else. -/
def lowerV2WhileAdapter (surface : WhileSurface) (req : LoweringRequest) :
    Except AdapterError Stmt :=
  match surface, req with
  | .v2BinarySearch reg base, .binarySearchWithFuel l r n fuel fuelReg =>
      lowerBinarySearchAdapter reg base l r n fuel fuelReg
  | .v2BinarySearch reg base, .binarySearchFixedCap n fuelReg =>
      lowerBinarySearchFixedCapAdapter reg base n fuelReg
  | .v2Cursor sReg sBase oReg srcReg srcBase rir m, .cursorWithFuel idx n fuel fuelReg =>
      lowerCursorAdapter sReg sBase oReg srcReg srcBase rir m idx n fuel fuelReg
  | .v2Cursor sReg sBase oReg srcReg srcBase rir m, .cursorDynamic idx n fuelReg =>
      lowerCursorDynamicAdapter sReg sBase oReg srcReg srcBase rir m idx n fuelReg
  | .cpuSpinPoll _ _, _ =>
      .error (.unsupportedWhileShape "D2 V2 CPU spin-polling loop is not a bounded computational loop")
  | .mutatedBinarySearchNoPlusOne _ _, _ =>
      .error (.unsupportedWhileShape "binary search requires left = mid + 1 to guarantee interval halving")
  | .mutatedCursorMissingIncrement, _ =>
      .error (.unsupportedWhileShape "cursor loop requires unconditional curr_task_idx += 1")
  | .otherWhile desc, _ =>
      .error (.unsupportedWhileShape desc)
  | .v2BinarySearch _ _, _ =>
      .error (.unsupportedWhileShape "binary search loop requires a binary-search lowering request")
  | .v2Cursor .., _ =>
      .error (.unsupportedWhileShape "cursor loop requires a cursor lowering request")

/-! ### Adapter Soundness Theorems -/

/-- **Headline Theorem (Adapter Soundness — Binary Search):**
Whenever `lowerBinarySearchAdapter` succeeds with `stmt`, executing `stmt` via
signed `VeriTile.Triton.stepStmt` agrees identically (modulo `fuelReg`) with
`WhileLoop.BigStep` and exhausts the loop condition. -/
theorem lowerBinarySearchAdapter_sound
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (left₀ right₀ nsplits fuel : Nat) (fuelReg : RegName) (stmt : Stmt)
    (hOk : lowerBinarySearchAdapter storeOffsetRegion storeOffsetBase left₀ right₀ nsplits fuel fuelReg = .ok stmt)
    {s : BlockState} {startTok : Int}
    (hL : s.regs .nat [] "left" = some (Tile.scalar left₀))
    (hR : s.regs .nat [] "right" = some (Tile.scalar right₀))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar startTok)) :
    ∃ sEnd sFor,
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep s sEnd ∧
      stepStmt stmt s = some sFor ∧
      AgreeExcept fuelReg sFor sEnd ∧
      evalOp (binarySearchWhile storeOffsetRegion storeOffsetBase).cond sFor = some (Tile.scalar false) := by
  unfold lowerBinarySearchAdapter at hOk
  split at hOk
  · cases hOk
  · split at hOk
    · cases hOk
    · split at hOk
      · cases hOk
      · dsimp only at hOk
        split at hOk
        · cases hOk
        · injection hOk with hStmt
          subst hStmt
          rename_i _ hRange hFresh hFuel
          have hRange' : left₀ ≤ right₀ ∧ right₀ ≤ nsplits := by
            simp only [Bool.not_eq_true', decide_eq_false_iff_not, Classical.not_not] at hRange
            exact hRange
          have hFuel' : bsearchFuel (right₀ - left₀) ≤ fuel := by omega
          obtain ⟨sEnd, sFor, _, hBig, _, hFor, hAgree, _, hForFalse, _, _, _, _⟩ :=
            binarySearch_bigStep_and_lowerForLoop_equiv storeOffsetRegion storeOffsetBase
              fuelReg hFresh hL hR hSt hRange' hFuel'
          exact ⟨sEnd, sFor, hBig, hFor, hAgree, hForFalse⟩

/-- **Headline Theorem (Adapter Soundness — Binary Search Fixed 31-Step Cap):** -/
theorem lowerBinarySearchFixedCapAdapter_sound
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (nsplits : Nat) (fuelReg : RegName) (stmt : Stmt)
    (hOk : lowerBinarySearchFixedCapAdapter storeOffsetRegion storeOffsetBase nsplits fuelReg = .ok stmt)
    {s : BlockState} {startTok : Int}
    (hL : s.regs .nat [] "left" = some (Tile.scalar 0))
    (hR : s.regs .nat [] "right" = some (Tile.scalar nsplits))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar startTok)) :
    ∃ sEnd sFor,
      (binarySearchWhile storeOffsetRegion storeOffsetBase).BigStep s sEnd ∧
      stepStmt stmt s = some sFor ∧
      AgreeExcept fuelReg sFor sEnd ∧
      evalOp (binarySearchWhile storeOffsetRegion storeOffsetBase).cond sFor = some (Tile.scalar false) := by
  unfold lowerBinarySearchFixedCapAdapter at hOk
  split at hOk
  · cases hOk
  · split at hOk
    · cases hOk
    · split at hOk
      · cases hOk
      · injection hOk with hStmt
        subst hStmt
        rename_i hNz hCap hFresh
        have hPos : 0 < nsplits := Nat.pos_of_ne_zero hNz
        have hCap' : nsplits < 2 ^ 31 := by
          simp only [Bool.not_eq_true', decide_eq_false_iff_not, Classical.not_not] at hCap
          exact hCap
        obtain ⟨sEnd, sFor, _, hBig, hFor, hAgree, hForFalse, _, _⟩ :=
          binarySearch_fixedCap31_equiv storeOffsetRegion storeOffsetBase
            fuelReg hFresh hPos hCap' hL hR hSt
        exact ⟨sEnd, sFor, hBig, hFor, hAgree, hForFalse⟩

/-- **Headline Theorem (Adapter Soundness — Cursor Loop Static & Dynamic):** -/
theorem lowerCursorAdapter_sound
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (currTask₀ nsplits fuel : Nat) (fuelReg : RegName) (stmt : Stmt)
    (hOk : lowerCursorAdapter storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M currTask₀ nsplits fuel fuelReg = .ok stmt)
    {s : BlockState} {curTok₀ endTok tokLenI64 tokLenBytesI64 : Int}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok₀))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask₀))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64)) :
    ∃ sEnd sFor,
      (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).BigStep s sEnd ∧
      stepStmt stmt s = some sFor ∧
      AgreeExcept fuelReg sFor sEnd ∧
      evalOp (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).cond sFor = some (Tile.scalar false) := by
  unfold lowerCursorAdapter at hOk
  split at hOk
  · cases hOk
  · split at hOk
    · cases hOk
    · split at hOk
      · cases hOk
      · dsimp only at hOk
        split at hOk
        · cases hOk
        · injection hOk with hStmt
          subst hStmt
          rename_i _ _ hFresh hFuel
          have hFuel' : cursorFuel currTask₀ nsplits ≤ fuel := by omega
          obtain ⟨sEnd, sFor, _, hBig, _, hFor, _, hAgree, _, _, hForFalse, _⟩ :=
            cursor_bigStep_and_lower_equiv storeOffsetRegion storeOffsetBase outputSplitsRegion
              sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFresh
              hCur hEnd hIdx hN hTok hBytes hFuel'
          exact ⟨sEnd, sFor, hBig, hFor, hAgree, hForFalse⟩

theorem lowerCursorDynamicAdapter_sound
    (storeOffsetRegion : Region .int) (storeOffsetBase : Nat)
    (outputSplitsRegion sourceOffsetRegion : Region .int) (sourceOffsetBase : Nat)
    (rankInRow : Bool) (M : Nat)
    (currTask₀ nsplits : Nat) (fuelReg : RegName) (stmt : Stmt)
    (hOk : lowerCursorDynamicAdapter storeOffsetRegion storeOffsetBase outputSplitsRegion
      sourceOffsetRegion sourceOffsetBase rankInRow M currTask₀ nsplits fuelReg = .ok stmt)
    {s : BlockState} {curTok₀ endTok tokLenI64 tokLenBytesI64 : Int}
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar curTok₀))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar endTok))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask₀))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar tokLenI64))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar tokLenBytesI64)) :
    ∃ sEnd sDyn,
      (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).BigStep s sEnd ∧
      stepStmt stmt s = some sDyn ∧
      AgreeExcept fuelReg sDyn sEnd ∧
      evalOp (cursorWhile storeOffsetRegion storeOffsetBase outputSplitsRegion
        sourceOffsetRegion sourceOffsetBase rankInRow M).cond sDyn = some (Tile.scalar false) := by
  unfold lowerCursorDynamicAdapter at hOk
  split at hOk
  · cases hOk
  · split at hOk
    · cases hOk
    · split at hOk
      · cases hOk
      · injection hOk with hStmt
        subst hStmt
        rename_i _ _ hFresh
        obtain ⟨sEnd, _, sDyn, hBig, _, _, hDyn, _, hAgreeDyn, _, _, hDynFalse⟩ :=
          cursor_bigStep_and_lower_equiv storeOffsetRegion storeOffsetBase outputSplitsRegion
            sourceOffsetRegion sourceOffsetBase rankInRow M fuelReg hFresh
            hCur hEnd hIdx hN hTok hBytes (Nat.le_refl _)
        exact ⟨sEnd, sDyn, hBig, hDyn, hAgreeDyn, hDynFalse⟩

/-! ### Adapter-Level Refusal Controls -/

theorem refuse_binarySearch_zero_splits
    (reg : Region .int) (base l r fuel : Nat) (fuelReg : RegName) :
    lowerBinarySearchAdapter reg base l r 0 fuel fuelReg = .error .zeroSplits ∧
    lowerBinarySearchFixedCapAdapter reg base 0 fuelReg = .error .zeroSplits := by
  simp [lowerBinarySearchAdapter, lowerBinarySearchFixedCapAdapter]

theorem refuse_binarySearch_invalid_range
    (reg : Region .int) (base l r n fuel : Nat) (fuelReg : RegName)
    (hPos : 0 < n) (hBad : ¬ (l ≤ r ∧ r ≤ n)) :
    lowerBinarySearchAdapter reg base l r n fuel fuelReg = .error (.invalidInitialRange l r) := by
  have hNz : n ≠ 0 := Nat.ne_of_gt hPos
  simp [lowerBinarySearchAdapter, hNz, hBad]

theorem refuse_binarySearch_insufficient_fuel
    (reg : Region .int) (base l r n fuel : Nat) (fuelReg : RegName)
    (hPos : 0 < n) (hRange : l ≤ r ∧ r ≤ n) (hFresh : fuelReg ∉ binarySearchUsedRegs)
    (hShort : fuel < bsearchFuel (r - l)) :
    lowerBinarySearchAdapter reg base l r n fuel fuelReg =
      .error (.insufficientBinarySearchFuel n (bsearchFuel (r - l)) fuel) := by
  have hNz : n ≠ 0 := Nat.ne_of_gt hPos
  simp [lowerBinarySearchAdapter, hNz, hRange, hFresh, hShort]

theorem refuse_binarySearch_exceeds_int32_cap
    (reg : Region .int) (base n : Nat) (fuelReg : RegName) (hBig : 2 ^ 31 ≤ n) :
    lowerBinarySearchFixedCapAdapter reg base n fuelReg = .error (.splitsExceedInt32Cap n) := by
  have hNz : n ≠ 0 := by omega
  have hNotLt : ¬ (n < 2147483648) := by omega
  simp [lowerBinarySearchFixedCapAdapter, hNz, hNotLt]

theorem refuse_binarySearch_fuelReg_collision
    (reg : Region .int) (base l r n fuel : Nat) (fuelReg : RegName)
    (hPos : 0 < n) (hRange : l ≤ r ∧ r ≤ n) (hCol : fuelReg ∈ binarySearchUsedRegs) :
    lowerBinarySearchAdapter reg base l r n fuel fuelReg = .error (.fuelRegCollision fuelReg) := by
  have hNz : n ≠ 0 := Nat.ne_of_gt hPos
  simp [lowerBinarySearchAdapter, hNz, hRange, hCol]

theorem refuse_cursor_zero_splits
    (sReg : Region .int) (sBase : Nat) (oReg srcReg : Region .int) (srcBase : Nat)
    (rir : Bool) (m idx fuel : Nat) (fuelReg : RegName) :
    lowerCursorAdapter sReg sBase oReg srcReg srcBase rir m idx 0 fuel fuelReg = .error .zeroSplits ∧
    lowerCursorDynamicAdapter sReg sBase oReg srcReg srcBase rir m idx 0 fuelReg = .error .zeroSplits := by
  simp [lowerCursorAdapter, lowerCursorDynamicAdapter]

theorem refuse_cursor_invalid_range
    (sReg : Region .int) (sBase : Nat) (oReg srcReg : Region .int) (srcBase : Nat)
    (rir : Bool) (m idx n fuel : Nat) (fuelReg : RegName)
    (hPos : 0 < n) (hBad : n < idx) :
    lowerCursorAdapter sReg sBase oReg srcReg srcBase rir m idx n fuel fuelReg =
      .error (.invalidInitialRange idx n) ∧
    lowerCursorDynamicAdapter sReg sBase oReg srcReg srcBase rir m idx n fuelReg =
      .error (.invalidInitialRange idx n) := by
  have hNz : n ≠ 0 := Nat.ne_of_gt hPos
  have hNotLe : ¬ (idx ≤ n) := by omega
  simp [lowerCursorAdapter, lowerCursorDynamicAdapter, hNz, hNotLe]

theorem refuse_cursor_insufficient_fuel
    (sReg : Region .int) (sBase : Nat) (oReg srcReg : Region .int) (srcBase : Nat)
    (rir : Bool) (m idx n fuel : Nat) (fuelReg : RegName)
    (hPos : 0 < n) (hLe : idx ≤ n) (hFresh : fuelReg ∉ cursorUsedRegs)
    (hShort : fuel < cursorFuel idx n) :
    lowerCursorAdapter sReg sBase oReg srcReg srcBase rir m idx n fuel fuelReg =
      .error (.insufficientCursorFuel idx n (cursorFuel idx n) fuel) := by
  have hNz : n ≠ 0 := Nat.ne_of_gt hPos
  simp [lowerCursorAdapter, hNz, hLe, hFresh, hShort]

theorem refuse_cursor_fuelReg_collision
    (sReg : Region .int) (sBase : Nat) (oReg srcReg : Region .int) (srcBase : Nat)
    (rir : Bool) (m idx n fuel : Nat) (fuelReg : RegName)
    (hPos : 0 < n) (hLe : idx ≤ n) (hCol : fuelReg ∈ cursorUsedRegs) :
    lowerCursorAdapter sReg sBase oReg srcReg srcBase rir m idx n fuel fuelReg =
      .error (.fuelRegCollision fuelReg) ∧
    lowerCursorDynamicAdapter sReg sBase oReg srcReg srcBase rir m idx n fuelReg =
      .error (.fuelRegCollision fuelReg) := by
  have hNz : n ≠ 0 := Nat.ne_of_gt hPos
  simp [lowerCursorAdapter, lowerCursorDynamicAdapter, hNz, hLe, hCol]

theorem refuse_unsupported_while_shapes
    (reg : Region .int) (base : Nat) (req : LoweringRequest) :
    lowerV2WhileAdapter (.cpuSpinPoll "base_ptr" (-1)) req =
      .error (.unsupportedWhileShape "D2 V2 CPU spin-polling loop is not a bounded computational loop") ∧
    lowerV2WhileAdapter (.mutatedBinarySearchNoPlusOne reg base) req =
      .error (.unsupportedWhileShape "binary search requires left = mid + 1 to guarantee interval halving") ∧
    lowerV2WhileAdapter .mutatedCursorMissingIncrement req =
      .error (.unsupportedWhileShape "cursor loop requires unconditional curr_task_idx += 1") ∧
    lowerV2WhileAdapter (.otherWhile "non-monotone runtime loop") req =
      .error (.unsupportedWhileShape "non-monotone runtime loop") := by
  cases req <;> simp [lowerV2WhileAdapter]

/-! ### Semantic Sharpness / Non-Exhaustion & Non-Termination Refusal Controls -/

/-- Worst-case `BlockState` for binary search: `left = 0`, `right = nsplits`,
`start_token = 0`, and every `store_offset` cell holds `1 > start_token`, so
every iteration takes the `else` branch `right = right / 2`. -/
def worstCaseBsearchState (nsplits : Nat) : BlockState :=
  let base : BlockState :=
    { mem := fun _ _ => MemCell.of .int 1
    , regs := fun _ _ _ => none
    , pids := fun _ => 0
    , undef := fun _ _ => 0 }
  ((base.setReg "left" .nat [] (Tile.scalar 0)).setReg "right" .nat [] (Tile.scalar nsplits)).setReg
    "start_token" .int [] (Tile.scalar 0)

private theorem readMemValue_const_int (s : BlockState) (v : Int) (r : RegionName) (o : Nat)
    (hMem : s.mem = fun _ _ => MemCell.of .int v) :
    s.readMemValue .int r o = v := by
  cases s; simp only at hMem; subst hMem
  simp [BlockState.readMemValue, BlockState.readMemTyped, MemCell.readAs, MemCell.of]

private theorem bsearch_unrolled_worstCase_step (reg : Region .int) (base : Nat)
    (k : Nat) (s : BlockState) (r : Nat)
    (hMem : s.mem = fun _ _ => MemCell.of .int 1)
    (hL : s.regs .nat [] "left" = some (Tile.scalar 0))
    (hR : s.regs .nat [] "right" = some (Tile.scalar r))
    (hSt : s.regs .int [] "start_token" = some (Tile.scalar 0)) :
    ∃ s',
      stepStmts ((binarySearchWhile reg base).lowerUnrolled k) s = some s' ∧
      s'.mem = s.mem ∧
      s'.regs .nat [] "left" = some (Tile.scalar 0) ∧
      s'.regs .nat [] "right" = some (Tile.scalar (r / 2 ^ k)) ∧
      s'.regs .int [] "start_token" = some (Tile.scalar 0) := by
  induction k generalizing s r with
  | zero =>
    exact ⟨s, stepStmts_unrolled_zero _ s, rfl, hL, by simp [hR], hSt⟩
  | succ k ih =>
    by_cases hr : r = 0
    · subst hr
      have hCond : evalOp (binarySearchWhile reg base).cond s = some (Tile.scalar false) := by
        rw [eval_bsearch_cond reg base hL hR]; rfl
      refine ⟨s, stepStmts_unrolled_of_false _ (k + 1) hCond, rfl, hL, ?_, hSt⟩
      simp [hR]
    · have hPos : 0 < r := Nat.pos_of_ne_zero hr
      have hCond : evalOp (binarySearchWhile reg base).cond s = some (Tile.scalar true) := by
        rw [eval_bsearch_cond reg base hL hR]; simp [hPos]
      obtain ⟨hBody, hMem', hSt', hBr⟩ := binarySearch_step_exact reg base hL hR hSt hPos
      have hVal : s.readMemValue .int (Region.cast reg) (base + r / 2) = 1 :=
        readMemValue_const_int s 1 (Region.cast reg) (base + r / 2) hMem
      have hNotLe : ¬ (s.readMemValue .int (Region.cast reg) (base + r / 2) ≤ (0 : Int)) := by
        rw [hVal]; decide
      simp only [Nat.zero_add, hNotLe, ↓reduceIte] at hBody hMem' hSt' hBr
      obtain ⟨s', hRest, hMem2, hL2, hR2, hSt2⟩ :=
        ih _ (r / 2) (hMem'.trans hMem) hBr.1 hBr.2.1 hSt'
      refine ⟨s', ?_, hMem2.trans hMem', hL2, ?_, hSt2⟩
      · rw [stepStmts_unrolled_succ, stepStmt_ifThen_true _ hCond, hBody]
        exact hRest
      · rw [hR2, Nat.div_div_eq_div_mul, ← Nat.pow_succ']

/-- **Headline Refusal Control (Universal Sharpness of `D2:426` Bound):**
For EVERY `nsplits > 0` and EVERY strictly smaller fuel `fuel < bsearchFuel nsplits`,
executing the lowered finite signed `Stmt.forLoop` on `worstCaseBsearchState nsplits`
DOES NOT exhaust the loop: `evalOp cond sFor = some (Tile.scalar true)`! -/
theorem binarySearch_insufficient_fuel_not_exhausted
    (reg : Region .int) (base : Nat) (fuelReg : RegName) (hFresh : fuelReg ∉ binarySearchUsedRegs)
    {nsplits fuel : Nat} (hPos : 0 < nsplits) (hShort : fuel < bsearchFuel nsplits) :
    ∃ sFor,
      stepStmt ((binarySearchWhile reg base).lowerForLoop fuelReg fuel) (worstCaseBsearchState nsplits) = some sFor ∧
      evalOp (binarySearchWhile reg base).cond sFor = some (Tile.scalar true) := by
  let s0 := worstCaseBsearchState nsplits
  have hL0 : s0.regs .nat [] "left" = some (Tile.scalar 0) := by simp [s0, worstCaseBsearchState]
  have hR0 : s0.regs .nat [] "right" = some (Tile.scalar nsplits) := by simp [s0, worstCaseBsearchState]
  have hSt0 : s0.regs .int [] "start_token" = some (Tile.scalar 0) := by simp [s0, worstCaseBsearchState]
  obtain ⟨sEnd, hUnroll, _, hLEnd, hREnd, _⟩ :=
    bsearch_unrolled_worstCase_step reg base fuel s0 nsplits rfl hL0 hR0 hSt0
  have hAux := stepForLoopAux_ifThen_agrees (binarySearchWhile reg base) fuelReg
    (binarySearch_cond_ignores_reg reg base fuelReg hFresh)
    (binarySearch_body_ignores_reg reg base fuelReg hFresh)
    fuel 0 s0 s0 sEnd (AgreeExcept.refl fuelReg s0) hUnroll
  rw [Nat.zero_add] at hAux
  obtain ⟨sFor, hFor, hAgree⟩ := hAux
  have hFuelLeLog : fuel ≤ nsplits.log2 := by
    rw [bsearchFuel_pos hPos] at hShort; omega
  have hPowLe : 2 ^ fuel ≤ nsplits :=
    Nat.le_trans (Nat.pow_le_pow_right (by decide) hFuelLeLog) (Nat.log2_self_le (Nat.ne_of_gt hPos))
  have hDivPos : 0 < nsplits / 2 ^ fuel := Nat.div_pos hPowLe (Nat.pow_pos (by decide))
  have hCondEnd : evalOp (binarySearchWhile reg base).cond sEnd = some (Tile.scalar true) := by
    rw [eval_bsearch_cond reg base hLEnd hREnd]; simp [hDivPos]
  refine ⟨sFor, ?_, ?_⟩
  · simpa [WhileLoop.lowerForLoop, stepForLoopAux.forLoop_unfold] using hFor
  · rw [binarySearch_cond_ignores_reg reg base fuelReg hFresh _ _ hAgree, hCondEnd]

/-- **Concrete Refusal Control (`nsplits = 2 ^ 31` exceeds fixed 31-step cap):**
At `nsplits = 2 ^ 31`, `bsearchFixedCap = 31` is strictly insufficient and leaves
the binary-search loop condition `true`. -/
theorem binarySearch_cap31_insufficient_at_2pow31
    (reg : Region .int) (base : Nat) (fuelReg : RegName) (hFresh : fuelReg ∉ binarySearchUsedRegs) :
    ∃ sFor,
      stepStmt ((binarySearchWhile reg base).lowerForLoop fuelReg bsearchFixedCap)
        (worstCaseBsearchState (2 ^ 31)) = some sFor ∧
      evalOp (binarySearchWhile reg base).cond sFor = some (Tile.scalar true) := by
  have hPos : 0 < 2 ^ 31 := by decide
  have hShort : bsearchFixedCap < bsearchFuel (2 ^ 31) := by
    rw [bsearchFuel_pos hPos, bsearchFixedCap]
    have hEq : (2 ^ 31 : Nat).log2 = 31 := by decide
    omega
  exact binarySearch_insufficient_fuel_not_exhausted reg base fuelReg hFresh hPos hShort

/-- Worst-case sparse-splits `BlockState` for the cursor loop: `output_splits`
are all `0` so `valid_chunk_len ≤ 0` on every step, `cur_token_pos = 0 < 1 = end_token`,
and `curr_task_idx = currTask₀`. Every step advances `curr_task_idx` by 1 without
advancing `cur_token_pos`. -/
def worstCaseCursorState (currTask₀ nsplits : Nat) : BlockState :=
  let base : BlockState :=
    { mem := fun _ _ => MemCell.of .int 0
    , regs := fun _ _ _ => none
    , pids := fun _ => 0
    , undef := fun _ _ => 0 }
  (((((base.setReg "cur_token_pos" .int [] (Tile.scalar 0)).setReg
    "end_token" .int [] (Tile.scalar 1)).setReg
    "curr_task_idx" .nat [] (Tile.scalar currTask₀)).setReg
    "nsplits" .nat [] (Tile.scalar nsplits)).setReg
    "token_len_i64" .int [] (Tile.scalar 1)).setReg
    "token_len_bytes_i64" .int [] (Tile.scalar 2)

private theorem cursor_unrolled_worstCase_step
    (sReg : Region .int) (sBase : Nat) (oReg srcReg : Region .int) (srcBase : Nat)
    (rir : Bool) (m : Nat)
    (k : Nat) (s : BlockState) (idx nsplits : Nat)
    (hMem : s.mem = fun _ _ => MemCell.of .int 0)
    (hCur : s.regs .int [] "cur_token_pos" = some (Tile.scalar 0))
    (hEnd : s.regs .int [] "end_token" = some (Tile.scalar 1))
    (hIdx : s.regs .nat [] "curr_task_idx" = some (Tile.scalar idx))
    (hN : s.regs .nat [] "nsplits" = some (Tile.scalar nsplits))
    (hTok : s.regs .int [] "token_len_i64" = some (Tile.scalar 1))
    (hBytes : s.regs .int [] "token_len_bytes_i64" = some (Tile.scalar 2))
    (hBound : idx + k ≤ nsplits) :
    ∃ s',
      stepStmts ((cursorWhile sReg sBase oReg srcReg srcBase rir m).lowerUnrolled k) s = some s' ∧
      s'.mem = s.mem ∧
      s'.regs .int [] "cur_token_pos" = some (Tile.scalar 0) ∧
      s'.regs .int [] "end_token" = some (Tile.scalar 1) ∧
      s'.regs .nat [] "curr_task_idx" = some (Tile.scalar (idx + k)) ∧
      s'.regs .nat [] "nsplits" = some (Tile.scalar nsplits) := by
  induction k generalizing s idx with
  | zero =>
    exact ⟨s, stepStmts_unrolled_zero _ s, rfl, hCur, hEnd, by simpa using hIdx, hN⟩
  | succ k ih =>
    have hlt : idx < nsplits := by omega
    have hCond : evalOp (cursorWhile sReg sBase oReg srcReg srcBase rir m).cond s =
        some (Tile.scalar true) := by
      rw [eval_cursor_cond sReg sBase oReg srcReg srcBase rir m hCur hEnd hIdx hN]
      simp [hlt]
    obtain ⟨sMid, hBody, hMem', hEnd', hN', hTok', hBytes', hCur', hIdx', _⟩ :=
      cursor_step_exact sReg sBase oReg srcReg srcBase rir m hCur hEnd hIdx hN hTok hBytes
    have hRead0 : ∀ (r : RegionName) (o : Nat), s.readMemValue .int r o = 0 :=
      fun r o => readMemValue_const_int s 0 r o hMem
    have hCur0 : sMid.regs .int [] "cur_token_pos" = some (Tile.scalar 0) := by
      simpa [hRead0] using hCur'
    obtain ⟨s', hRest, hMem2, hCur2, hEnd2, hIdx2, hN2⟩ :=
      ih sMid (idx + 1) (hMem'.trans hMem) hCur0 hEnd' hIdx' hN' hTok' hBytes' (by omega)
    refine ⟨s', ?_, hMem2.trans hMem', hCur2, hEnd2, ?_, hN2⟩
    · rw [stepStmts_unrolled_succ, stepStmt_ifThen_true _ hCond, hBody]
      exact hRest
    · simpa [Nat.add_assoc, Nat.add_comm 1 k] using hIdx2

/-- **Headline Refusal Control (Universal Sharpness of `D2:436` Bound):**
For EVERY `currTask₀ < nsplits` and EVERY strictly smaller fuel
`fuel < nsplits - currTask₀`, executing the lowered finite signed `Stmt.forLoop`
on `worstCaseCursorState currTask₀ nsplits` DOES NOT exhaust the loop:
`evalOp cond sFor = some (Tile.scalar true)`! -/
theorem cursor_insufficient_fuel_not_exhausted
    (sReg : Region .int) (sBase : Nat) (oReg srcReg : Region .int) (srcBase : Nat)
    (rir : Bool) (m : Nat)
    (fuelReg : RegName) (hFresh : fuelReg ∉ cursorUsedRegs)
    {currTask₀ nsplits fuel : Nat}
    (hLt : currTask₀ < nsplits) (hShort : fuel < cursorFuel currTask₀ nsplits) :
    ∃ sFor,
      stepStmt ((cursorWhile sReg sBase oReg srcReg srcBase rir m).lowerForLoop fuelReg fuel)
        (worstCaseCursorState currTask₀ nsplits) = some sFor ∧
      evalOp (cursorWhile sReg sBase oReg srcReg srcBase rir m).cond sFor = some (Tile.scalar true) := by
  let s0 := worstCaseCursorState currTask₀ nsplits
  have hCur0 : s0.regs .int [] "cur_token_pos" = some (Tile.scalar 0) := by simp [s0, worstCaseCursorState]
  have hEnd0 : s0.regs .int [] "end_token" = some (Tile.scalar 1) := by simp [s0, worstCaseCursorState]
  have hIdx0 : s0.regs .nat [] "curr_task_idx" = some (Tile.scalar currTask₀) := by simp [s0, worstCaseCursorState]
  have hN0 : s0.regs .nat [] "nsplits" = some (Tile.scalar nsplits) := by simp [s0, worstCaseCursorState]
  have hTok0 : s0.regs .int [] "token_len_i64" = some (Tile.scalar 1) := by simp [s0, worstCaseCursorState]
  have hBytes0 : s0.regs .int [] "token_len_bytes_i64" = some (Tile.scalar 2) := by simp [s0, worstCaseCursorState]
  have hBound : currTask₀ + fuel < nsplits := by unfold cursorFuel at hShort; omega
  obtain ⟨sEnd, hUnroll, _, hCurE, hEndE, hIdxE, hNE⟩ :=
    cursor_unrolled_worstCase_step sReg sBase oReg srcReg srcBase rir m fuel s0 currTask₀ nsplits
      rfl hCur0 hEnd0 hIdx0 hN0 hTok0 hBytes0 (Nat.le_of_lt hBound)
  have hAux := stepForLoopAux_ifThen_agrees (cursorWhile sReg sBase oReg srcReg srcBase rir m) fuelReg
    (cursor_cond_ignores_reg sReg sBase oReg srcReg srcBase rir m fuelReg hFresh)
    (cursor_body_ignores_reg sReg sBase oReg srcReg srcBase rir m fuelReg hFresh)
    fuel 0 s0 s0 sEnd (AgreeExcept.refl fuelReg s0) hUnroll
  rw [Nat.zero_add] at hAux
  obtain ⟨sFor, hFor, hAgree⟩ := hAux
  have hCondEnd : evalOp (cursorWhile sReg sBase oReg srcReg srcBase rir m).cond sEnd =
      some (Tile.scalar true) := by
    rw [eval_cursor_cond sReg sBase oReg srcReg srcBase rir m hCurE hEndE hIdxE hNE]
    simp [hBound]
  refine ⟨sFor, ?_, ?_⟩
  · simpa [WhileLoop.lowerForLoop, stepForLoopAux.forLoop_unfold] using hFor
  · rw [cursor_cond_ignores_reg sReg sBase oReg srcReg srcBase rir m fuelReg hFresh _ _ hAgree, hCondEnd]

/-- Mutated binary search with `left = mid` instead of `left = mid + 1`. -/
def mutatedBinarySearchNoPlusOneWhile (storeOffsetRegion : Region .int) (storeOffsetBase : Nat) :
    WhileLoop where
  cond := .lt .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")
  body := [
    .assign .nat [] "mid"
      (.floorDiv .nat .nil
        (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right"))
        (.constNat 2)),
    .assign .int [] "mid_val"
      (.load .int
        (.region storeOffsetRegion (.add .nat .nil (.constNat storeOffsetBase) (.ref .nat [] "mid")))
        .none),
    .ifThenElse
      (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
      [.assign .nat [] "left" (.ref .nat [] "mid")]
      [.assign .nat [] "right" (.ref .nat [] "mid")]
  ]

/-- **Semantic Non-Termination Control:**
Replacing `left = mid + 1` with `left = mid` genuinely diverges under `WhileLoop.BigStep`
on `left = 0, right = 1, store_offset[0] = 0 ≤ 0 = start_token`, justifying why
the adapter refuses `.mutatedBinarySearchNoPlusOne`. -/
theorem mutated_bsearch_left_eq_mid_nonterminating
    (reg : Region .int) (base : Nat) :
    let s0 : BlockState :=
      let b : BlockState :=
        { mem := fun _ _ => MemCell.of .int 0
        , regs := fun _ _ _ => none
        , pids := fun _ => 0
        , undef := fun _ _ => 0 }
      ((b.setReg "left" .nat [] (Tile.scalar 0)).setReg "right" .nat [] (Tile.scalar 1)).setReg
        "start_token" .int [] (Tile.scalar 0)
    ∀ sEnd, ¬ (mutatedBinarySearchNoPlusOneWhile reg base).BigStep s0 sEnd := by
  intro s0 sEnd hBig
  have hInvLoop : ∀ t tEnd,
      (mutatedBinarySearchNoPlusOneWhile reg base).BigStep t tEnd →
      t.mem = (fun _ _ => MemCell.of .int 0) →
      t.regs .nat [] "left" = some (Tile.scalar 0) →
      t.regs .nat [] "right" = some (Tile.scalar 1) →
      t.regs .int [] "start_token" = some (Tile.scalar 0) →
      False := by
    intro t tEnd hB
    induction hB with
    | @stop t hcond =>
      intro _ hL hR _
      have hT : evalOp (mutatedBinarySearchNoPlusOneWhile reg base).cond t = some (Tile.scalar true) := by
        simp [mutatedBinarySearchNoPlusOneWhile, evalOp, hL, hR, Tile.cop, ComparableDType.lt]
      rw [hT] at hcond
      have h := scalar_bool_ne (Option.some.inj hcond)
      cases h
    | @step t tMid _ _ hbody _ ih =>
      intro hMem hL hR hSt
      let t1 := t.setReg "mid" .nat [] (Tile.scalar 0)
      let t2 := t1.setReg "mid_val" .int [] (Tile.scalar 0)
      let t3 := t2.setReg "left" .nat [] (Tile.scalar 0)
      have hA : stepStmt (.assign .nat [] "mid"
          (.floorDiv .nat .nil (.add .nat .nil (.ref .nat [] "left") (.ref .nat [] "right")) (.constNat 2))) t = some t1 :=
        stepStmt_assign_of_eval (by
          have h01 : (0 + 1) / 2 = 0 := rfl
          simp [evalOp, hL, hR, Tile.bop, NumericDType.add, IntegralDType.floorDiv, h01])
      have hRead : t1.readMemValue .int (Region.cast reg) base = 0 :=
        readMemValue_const_int t1 0 (Region.cast reg) base hMem
      have hB' : stepStmt (.assign .int [] "mid_val"
          (.load .int (.region reg (.add .nat .nil (.constNat base) (.ref .nat [] "mid"))) .none)) t1 = some t2 := by
        have hm : t1.regs .nat [] "mid" = some (Tile.scalar 0) := by simp [t1]
        exact stepStmt_assign_of_eval (by simp [evalOp, hm, Tile.bop, NumericDType.add, hRead])
      have hBr : stepStmt (.ifThenElse
          (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token"))
          [.assign .nat [] "left" (.ref .nat [] "mid")]
          [.assign .nat [] "right" (.ref .nat [] "mid")]) t2 = some t3 := by
        have hm : t2.regs .int [] "mid_val" = some (Tile.scalar 0) := by simp [t2]
        have hs : t2.regs .int [] "start_token" = some (Tile.scalar 0) := by simp [t2, t1, hSt]
        have hmid : t2.regs .nat [] "mid" = some (Tile.scalar 0) := by simp [t2, t1]
        have hCond : evalOp (.le .int .nil (.ref .int [] "mid_val") (.ref .int [] "start_token")) t2 =
            some (Tile.scalar true) := by
          simp [evalOp, hm, hs, Tile.cop, ComparableDType.le]
        unfold stepStmt
        rw [hCond]
        simp only [Bind.bind, Option.bind, Tile.scalar_data, ↓reduceIte]
        have hL' : stepStmt (.assign .nat [] "left" (.ref .nat [] "mid")) t2 = some t3 :=
          stepStmt_assign_of_eval (by simp [evalOp, hmid])
        rw [stepStmts.cons_some hL', stepStmts.nil]
      have hStep : stepStmts (mutatedBinarySearchNoPlusOneWhile reg base).body t = some t3 := by
        simp only [mutatedBinarySearchNoPlusOneWhile]
        rw [stepStmts.cons_some hA, stepStmts.cons_some hB', stepStmts.cons_some hBr, stepStmts.nil]
      rw [hStep] at hbody
      injection hbody with hEq
      subst hEq
      exact ih hMem (by simp [t3]) (by simp [t3, t2, t1, hR]) (by simp [t3, t2, t1, hSt])
  exact hInvLoop s0 sEnd hBig rfl (by simp [s0]) (by simp [s0]) (by simp [s0])

/-! ## Section 6: Axiom and Trust-Assumption Audits -/

#axiomsClean while_lower_equiv_of_rank
#axiomsClean bsearchFuel_le_31
#axiomsClean bsearchFuel_halve_lt
#axiomsClean binarySearch_bigStep_and_lowerForLoop_equiv
#axiomsClean binarySearch_fixedCap31_equiv
#axiomsClean binarySearch_monotone_postcondition
#axiomsClean cursor_bigStep_and_lower_equiv
#axiomsClean cursor_trace_equiv
#axiomsClean v2LoopsPipeline_equiv
#axiomsClean lowerBinarySearchAdapter_sound
#axiomsClean lowerBinarySearchFixedCapAdapter_sound
#axiomsClean lowerCursorAdapter_sound
#axiomsClean lowerCursorDynamicAdapter_sound
#axiomsClean refuse_binarySearch_zero_splits
#axiomsClean refuse_binarySearch_invalid_range
#axiomsClean refuse_binarySearch_insufficient_fuel
#axiomsClean refuse_binarySearch_exceeds_int32_cap
#axiomsClean refuse_binarySearch_fuelReg_collision
#axiomsClean refuse_cursor_zero_splits
#axiomsClean refuse_cursor_invalid_range
#axiomsClean refuse_cursor_insufficient_fuel
#axiomsClean refuse_cursor_fuelReg_collision
#axiomsClean refuse_unsupported_while_shapes
#axiomsClean binarySearch_insufficient_fuel_not_exhausted
#axiomsClean binarySearch_cap31_insufficient_at_2pow31
#axiomsClean cursor_insufficient_fuel_not_exhausted
#axiomsClean mutated_bsearch_left_eq_mid_nonterminating

/--
info: Trust assumptions used by binarySearch_bigStep_and_lowerForLoop_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions binarySearch_bigStep_and_lowerForLoop_equiv

/--
info: Trust assumptions used by binarySearch_fixedCap31_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions binarySearch_fixedCap31_equiv

/--
info: Trust assumptions used by cursor_bigStep_and_lower_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions cursor_bigStep_and_lower_equiv

/--
info: Trust assumptions used by cursor_trace_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions cursor_trace_equiv

/--
info: Trust assumptions used by v2LoopsPipeline_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions v2LoopsPipeline_equiv

/--
info: Trust assumptions used by lowerBinarySearchAdapter_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions lowerBinarySearchAdapter_sound

/--
info: Trust assumptions used by lowerBinarySearchFixedCapAdapter_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions lowerBinarySearchFixedCapAdapter_sound

/--
info: Trust assumptions used by lowerCursorAdapter_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions lowerCursorAdapter_sound

/--
info: Trust assumptions used by lowerCursorDynamicAdapter_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions lowerCursorDynamicAdapter_sound

/--
info: Trust assumptions used by binarySearch_insufficient_fuel_not_exhausted:
  none
-/
#guard_msgs in
#print_trust_assumptions binarySearch_insufficient_fuel_not_exhausted

/--
info: Trust assumptions used by binarySearch_cap31_insufficient_at_2pow31:
  none
-/
#guard_msgs in
#print_trust_assumptions binarySearch_cap31_insufficient_at_2pow31

/--
info: Trust assumptions used by cursor_insufficient_fuel_not_exhausted:
  none
-/
#guard_msgs in
#print_trust_assumptions cursor_insufficient_fuel_not_exhausted

/--
info: Trust assumptions used by mutated_bsearch_left_eq_mid_nonterminating:
  none
-/
#guard_msgs in
#print_trust_assumptions mutated_bsearch_left_eq_mid_nonterminating

end VeriTile.Bench.AllToAllVdev2DOffset.V2FiniteLoopAdapter
