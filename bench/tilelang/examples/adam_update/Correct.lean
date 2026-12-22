import bench.tilelang.examples.adam_update.Kernels
import bench.examples.AdamUpdateGridLaunch.RealCorrect
import VeriTile.Triton.Math.Optimizer
import VeriTile.TileLang.DSL.RegionName
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness proofs for TileLang AdamUpdateGridLaunch (Lion update,
#2585, Part A), matching `bench/examples/AdamUpdateGridLaunch/RealCorrect.lean` (unchanged)
and `TiledOptimizer.lionParam` / `TiledOptimizer.lionMomentum`.

Proves:
- Per-CTA and arbitrary `Nodup` covering-schedule whole-grid correctness for `adam_update`
  and `adam_update_commuted`:
  * Active lanes `i < n`: `P[i]` and `POut[i]` hold `TiledOptimizer.lionParam` and
    `ExpAvg[i]` holds `TiledOptimizer.lionMomentum`.
  * Inactive tail lanes `n ≤ i < m`: `P[i]`, `POut[i]`, and `ExpAvg[i]` preserve initial
    `pInit i` / `expAvgInit i` via `Expr.storeCell` (exact under `RoundingModel.triv`).
  * Full frame preservation for every address outside `P[0..m-1]`, `ExpAvg[0..m-1]`, `POut[0..m-1]`.
- Negative controls:
  1. `adam_update_wrong_sign_disagrees_spec`: flipping `-lr`/`lr` disagrees with
     `TiledOptimizer.lionParam` on any active lane with `lr ≠ 0` and `lionUpdateDir ≠ 0`.
  2. `adam_update_unmasked_corrupts_tail`: dropping the store guard overwrites any nonzero
     inactive tail lane `n ≤ i < m` in `P` and `ExpAvg` with `0.0`. -/
namespace VeriTile.Bench.TileLang.Examples.AdamUpdate
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

private def vecView (n : Lean.Name) (len : Nat) (dt : TileDType := .fp32) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := dt }

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num

private theorem addr_ne_of_offset_any {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := fun heq => h (congrArg Addr.offset heq)

private theorem addr_ne_of_region (r1 r2 : Lean.Name) {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem forIn_singleton_except {α β : Type} (a : α) (init : β)
    (f : α → β → Except String (ForInStep β)) :
    (forIn [a] init f : Except String β) = (do
      match ← f a init with
      | .done b => pure b
      | .yield b => pure b) := by
  change List.forIn' [a] init (fun x _ b => f x b) = _
  unfold List.forIn' List.forIn'.loop
  cases h : f a init with
  | error e => simp [Bind.bind, Except.bind]
  | ok step => cases step <;> simp [List.forIn'.loop, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem region_select_1d (base : Addr) (len idx : Nat) (dtype : TileDType)
    (hidx : idx < len) :
    Expr.Region.select { base := base, axes := [⟨len, 1⟩], dtype := dtype }
      [.point (idx : Int)] =
      .ok { base := { base with offset := base.offset + idx }, axes := [], dtype := dtype } := by
  unfold Expr.Region.select
  have h0 : (0 : Int) ≤ (idx : Int) := Int.natCast_nonneg idx
  have hlt : (idx : Int) < (len : Int) := Int.ofNat_lt.mpr hidx
  simp [h0, hlt, Int.toNat_natCast]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_vec_at_i_fp32 (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len idx : Nat) (hidx : idx < len) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hreg : f.names.lookup name = some (vecView name len .fp32))
    (hcell : f.memory.cell (addr name idx) = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex (.ident `i)]) = .ok (.float .fp32 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hi, hreg, vecView,
    region_select_1d (addr name 0) len idx .fp32 hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + idx } : Addr) =
      addr name idx := by simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_params_at (f : Expr.Frame) (R : RoundingModel)
    (k : Nat) (hk : k < 4) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `Params = some (vecView `Params 4 .fp32))
    (hcell : f.memory.cell (addr `Params k) = .of .fp32 (some v)) :
    Expr.eval f (.index `Params [.atIndex (.integer k)]) = .ok (.float .fp32 (some v)) := by
  have hk31 : k < 2 ^ 31 := by omega
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hk31, ↓reduceIte, hreg,
    vecView, region_select_1d (addr `Params 0) 4 k .fp32 hk,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr `Params 0 with offset := (addr `Params 0).offset + k } : Addr) =
      addr `Params k := by simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_0_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_0_0]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_1_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_1_0]
  with_unfolding_all rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_i_lt_n (f : Expr.Frame) (idx n : Nat) (hn : n < 2 ^ 31)
    (hi : f.names.lookup `i = some (.integer idx)) :
    Expr.eval f (.binary .lt (.ident `i) (.integer n)) =
      .ok (.boolean (decide (idx < n))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hi, hn, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Int.ofNat_lt, Pure.pure, Except.pure]
  all_goals intro h; cases h

open private Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_ite_true (f : Expr.Frame) (cond yes no : Value) (v : Expr.Scalar)
    (hc : Expr.eval f cond = .ok (.boolean Bool.true))
    (hy : Expr.eval f yes = .ok v) :
    Expr.eval f (.call `T.if_then_else [.pos cond, .pos yes, .pos no]) = .ok v := by
  rw [Expr.eval, hc]
  simp only [Expr.boolean, ↓reduceIte, Bind.bind, Except.bind, hy]

open private Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_ite_false (f : Expr.Frame) (cond yes no : Value) (v : Expr.Scalar)
    (hc : Expr.eval f cond = .ok (.boolean Bool.false))
    (hn : Expr.eval f no = .ok v) :
    Expr.eval f (.call `T.if_then_else [.pos cond, .pos yes, .pos no]) = .ok v := by
  rw [Expr.eval, hc]
  simp only [Expr.boolean, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, hn]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_float (f : Expr.Frame) (vname : Lean.Name) (rhs : Value)
    (dt : FloatDType) (v : ℝ)
    (hnotfixed : f.fixed.elem vname = Bool.false)
    (hnotold : f.names.lookup vname = none)
    (hrhs : Expr.eval f rhs = .ok (.float dt (some v)))
    (hdt : dt = .fp32 ∨ dt = .real := by simp) :
    Expr.step f (.assign (.variable vname) rhs) =
      .ok { f with names := (vname, .float .fp32 (some v)) :: f.names } := by
  have hnf : vname ∉ f.fixed := by simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotold, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  rcases hdt with rfl | rfl <;> rfl

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_1d_fp32 (f : Expr.Frame) (R : RoundingModel)
    (outName : Lean.Name) (len idx : Nat) (hidx : idx < len) (src : FloatDType)
    (rhs : Value) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hreg : f.names.lookup outName = some (vecView outName len .fp32))
    (hrhs : Expr.eval f rhs = .ok (.float src (some v))) :
    Expr.step f (.assign (.index outName [.atIndex (.ident `i)]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr outName idx)
        (Expr.storeCell R (.global 0) .fp32 src (some v))) } := by
  have haddr : ({ addr outName 0 with offset := (addr outName 0).offset + idx } : Addr) =
      addr outName idx := by simp [addr]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, Expr.eval,
    Expr.integer, hi, hreg, vecView, region_select_1d (addr outName 0) len idx .fp32 hidx,
    haddr, Expr.floats, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private def adamFrame0 (R : RoundingModel) (m n idx : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer idx), (`P, vecView `P m .fp32), (`Grad, vecView `Grad n .fp32),
              (`ExpAvg, vecView `ExpAvg m .fp32), (`Params, vecView `Params 4 .fp32),
              (`POut, vecView `POut m .fp32)]
    fixed := [`P, `Grad, `ExpAvg, `Params, `POut, `i]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem adamUpdateBound_allocations (m n : Nat) :
    (adamUpdateBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [adamUpdateBound, adamUpdateBody, adamCommonPrefix, adamStepExpr, Alloc.parts,
    Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames,
    Alloc.isAllocation, Alloc.form, List.any, List.cons_append, List.flatMap, List.map,
    List.append_nil, List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem adamUpdateCommutedBound_allocations (m n : Nat) :
    (adamUpdateCommutedBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [adamUpdateCommutedBound, adamUpdateCommutedBody, adamCommonPrefix, adamStepExpr,
    Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames,
    Params.statementNames, Alloc.isAllocation, Alloc.form, List.any, List.cons_append,
    List.flatMap, List.map, List.append_nil, List.nil_append, Bool.false_or, Bind.bind,
    Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem adamUpdateWrongSignBound_allocations (m n : Nat) :
    (adamUpdateWrongSignBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [adamUpdateWrongSignBound, adamUpdateWrongSignBody, adamCommonPrefix, adamStepExpr,
    Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames,
    Params.statementNames, Alloc.isAllocation, Alloc.form, List.any, List.cons_append,
    List.flatMap, List.map, List.append_nil, List.nil_append, Bool.false_or, Bind.bind,
    Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem adamUpdateUnmaskedBound_allocations (m n : Nat) :
    (adamUpdateUnmaskedBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [adamUpdateUnmaskedBound, adamUpdateUnmaskedBody, adamCommonPrefix, adamStepExpr,
    Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames,
    Params.statementNames, Alloc.isAllocation, Alloc.form, List.any, List.cons_append,
    List.flatMap, List.map, List.append_nil, List.nil_append, Bool.false_or, Bind.bind,
    Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runAdamLikeBody (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin m)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `P, .required `Grad, .required `ExpAvg, .required `Params],
      body := [
        .annotate `P (.list [.integer m]) (.ident `T.float32),
        .annotate `Grad (.list [.integer n]) (.ident `T.float32),
        .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
        .annotate `Params (.list [.integer 4]) (.ident `T.float32),
        .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] body,
        .ret (.ident `POut)] })
    (halloc : p.allocations = .ok []) :
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← body.foldlM Expr.step (adamFrame0 R m n i.val s); pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer m], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hmode, hacc, hctx, halloc, hp]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < m) = Bool.true := decide_eq_true i.isLt
  have hmle : decide (m ≤ 2 ^ 31) = Bool.true := decide_eq_true hm
  have hpre : Params.readPrelude {} [
      .annotate `P (.list [.integer m]) (.ident `T.float32),
      .annotate `Grad (.list [.integer n]) (.ident `T.float32),
      .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
      .annotate `Params (.list [.integer 4]) (.ident `T.float32),
      .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`P, .list [.integer m], .ident `T.float32),
              (`Grad, .list [.integer n], .ident `T.float32),
              (`ExpAvg, .list [.integer m], .ident `T.float32),
              (`Params, .list [.integer 4], .ident `T.float32)],
            created := [(`POut, .list [.integer m], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`P, `Grad, `ExpAvg, `Params, `POut, `i] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, hdev, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Grad == `P) = Bool.false from rfl,
    show (`ExpAvg == `P) = Bool.false from rfl,
    show (`ExpAvg == `Grad) = Bool.false from rfl,
    show (`Params == `P) = Bool.false from rfl,
    show (`Params == `Grad) = Bool.false from rfl,
    show (`Params == `ExpAvg) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hmle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private theorem foldlM_append_except {α β : Type} (f : β → α → Except String β)
    (l1 l2 : List α) (init : β) :
    (l1 ++ l2).foldlM f init = (l1.foldlM f init >>= fun mid => l2.foldlM f mid) := by
  induction l1 generalizing init with
  | nil => simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
  | cons hd tl ih =>
    simp only [List.cons_append, List.foldlM_cons, Bind.bind, Except.bind]
    cases f init hd with
    | error e => rfl
    | ok m => exact ih m

/-- Frame reached after running `adamCommonPrefix n` on `adamFrame0 R m n i.val s`. -/
private def adamPrefixFrame (R : RoundingModel) (m n idx : Nat) (s : DistState)
    (lr wd beta1 beta2 pv gv eav : ℝ) : Expr.Frame :=
  let diff := eav - gv
  let upd := diff * beta1 + gv
  let pdec := pv * (1 - lr * wd)
  { adamFrame0 R m n idx s with
    names := (`update, .float .fp32 (some upd)) ::
             (`diff, .float .fp32 (some diff)) ::
             (`p_decayed, .float .fp32 (some pdec)) ::
             (`exp_avg, .float .fp32 (some eav)) ::
             (`grad, .float .fp32 (some gv)) ::
             (`p, .float .fp32 (some pv)) ::
             (`beta2, .float .fp32 (some beta2)) ::
             (`beta1, .float .fp32 (some beta1)) ::
             (`wd, .float .fp32 (some wd)) ::
             (`lr, .float .fp32 (some lr)) ::
             (adamFrame0 R m n idx s).names }

private theorem run_adamCommonPrefix (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (lr wd beta1 beta2 : ℝ) (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ)
    (i : Fin m)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : ∀ _ : i.val < n, s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : ∀ h : i.val < n, s.cell (addr `Grad i.val) = .of .fp32 (some (gs ⟨i.val, h⟩)))
    (hea : ∀ _ : i.val < n, s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    (adamCommonPrefix n).foldlM Expr.step (adamFrame0 R m n i.val s) =
      .ok (adamPrefixFrame R m n i.val s lr wd beta1 beta2
        (if i.val < n then pInit i else 0)
        (if h : i.val < n then gs ⟨i.val, h⟩ else 0)
        (if i.val < n then eaInit i else 0)) := by
  have hn31 : n < 2 ^ 31 := Nat.lt_of_le_of_lt hn hm
  unfold adamCommonPrefix
  simp only [List.foldlM_cons, List.foldlM_nil]
  rw [step_var_float _ `lr _ .fp32 lr rfl rfl (eval_params_at _ R 0 (by decide) lr rfl rfl hlr)]
  simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { adamFrame0 R m n i.val s with names := (`lr, .float .fp32 (some lr)) :: (adamFrame0 R m n i.val s).names }
  rw [step_var_float f1 `wd _ .fp32 wd rfl rfl (eval_params_at f1 R 1 (by decide) wd rfl rfl hwd)]
  simp only [Bind.bind, Except.bind]
  set f2 : Expr.Frame := { f1 with names := (`wd, .float .fp32 (some wd)) :: f1.names }
  rw [step_var_float f2 `beta1 _ .fp32 beta1 rfl rfl (eval_params_at f2 R 2 (by decide) beta1 rfl rfl hb1)]
  simp only [Bind.bind, Except.bind]
  set f3 : Expr.Frame := { f2 with names := (`beta1, .float .fp32 (some beta1)) :: f2.names }
  rw [step_var_float f3 `beta2 _ .fp32 beta2 rfl rfl (eval_params_at f3 R 3 (by decide) beta2 rfl rfl hb2)]
  simp only [Bind.bind, Except.bind]
  set f4 : Expr.Frame := { f3 with names := (`beta2, .float .fp32 (some beta2)) :: f3.names }
  -- Evaluate p, grad, exp_avg via i < n
  have hstep_pge :
      ∀ (pv gv eav : ℝ),
        pv = (if i.val < n then pInit i else 0) →
        gv = (if h : i.val < n then gs ⟨i.val, h⟩ else 0) →
        eav = (if i.val < n then eaInit i else 0) →
        ([.assign (.variable `p) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `P [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
          .assign (.variable `grad) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `Grad [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
          .assign (.variable `exp_avg) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `ExpAvg [.atIndex (.ident `i)]), .pos (.decimal "0.0")])].foldlM Expr.step f4) =
        .ok { f4 with names := (`exp_avg, .float .fp32 (some eav)) :: (`grad, .float .fp32 (some gv)) :: (`p, .float .fp32 (some pv)) :: f4.names } := by
    intro pv gv eav hpv hgv heav
    simp only [List.foldlM_cons, List.foldlM_nil]
    by_cases hlt : i.val < n
    · subst hpv; subst hgv; subst heav
      simp only [hlt, ↓reduceIte, ↓reduceDIte]
      have hc4 : Expr.eval f4 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
        simpa [hlt] using eval_i_lt_n f4 i.val n hn31 rfl
      have hep := eval_ite_true f4 _ _ (.decimal "0.0") _ hc4
        (eval_vec_at_i_fp32 f4 R `P m i.val i.isLt (pInit i) rfl rfl rfl (hp hlt))
      rw [step_var_float f4 `p _ .fp32 (pInit i) rfl rfl hep]
      simp only [Bind.bind, Except.bind]
      set f5 : Expr.Frame := { f4 with names := (`p, .float .fp32 (some (pInit i))) :: f4.names }
      have hc5 : Expr.eval f5 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
        simpa [hlt] using eval_i_lt_n f5 i.val n hn31 rfl
      have heg := eval_ite_true f5 _ _ (.decimal "0.0") _ hc5
        (eval_vec_at_i_fp32 f5 R `Grad n i.val hlt (gs ⟨i.val, hlt⟩) rfl rfl rfl (hg hlt))
      rw [step_var_float f5 `grad _ .fp32 (gs ⟨i.val, hlt⟩) rfl rfl heg]
      simp only [Bind.bind, Except.bind]
      set f6 : Expr.Frame := { f5 with names := (`grad, .float .fp32 (some (gs ⟨i.val, hlt⟩))) :: f5.names }
      have hc6 : Expr.eval f6 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
        simpa [hlt] using eval_i_lt_n f6 i.val n hn31 rfl
      have heea := eval_ite_true f6 _ _ (.decimal "0.0") _ hc6
        (eval_vec_at_i_fp32 f6 R `ExpAvg m i.val i.isLt (eaInit i) rfl rfl rfl (hea hlt))
      rw [step_var_float f6 `exp_avg _ .fp32 (eaInit i) rfl rfl heea]
      rfl
    · subst hpv; subst hgv; subst heav
      simp only [hlt, ↓reduceIte, ↓reduceDIte]
      have hc4 : Expr.eval f4 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
        simpa [hlt] using eval_i_lt_n f4 i.val n hn31 rfl
      have hep := eval_ite_false f4 _ (.index `P [.atIndex (.ident `i)]) _ _ hc4 (eval_decimal_0_0 f4 R rfl)
      rw [step_var_float f4 `p _ .real 0 rfl rfl hep]
      simp only [Bind.bind, Except.bind]
      set f5 : Expr.Frame := { f4 with names := (`p, .float .fp32 (some 0)) :: f4.names }
      have hc5 : Expr.eval f5 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
        simpa [hlt] using eval_i_lt_n f5 i.val n hn31 rfl
      have heg := eval_ite_false f5 _ (.index `Grad [.atIndex (.ident `i)]) _ _ hc5 (eval_decimal_0_0 f5 R rfl)
      rw [step_var_float f5 `grad _ .real 0 rfl rfl heg]
      simp only [Bind.bind, Except.bind]
      set f6 : Expr.Frame := { f5 with names := (`grad, .float .fp32 (some 0)) :: f5.names }
      have hc6 : Expr.eval f6 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
        simpa [hlt] using eval_i_lt_n f6 i.val n hn31 rfl
      have heea := eval_ite_false f6 _ (.index `ExpAvg [.atIndex (.ident `i)]) _ _ hc6 (eval_decimal_0_0 f6 R rfl)
      rw [step_var_float f6 `exp_avg _ .real 0 rfl rfl heea]
      rfl
  set pv : ℝ := if i.val < n then pInit i else 0
  set gv : ℝ := if h : i.val < n then gs ⟨i.val, h⟩ else 0
  set eav : ℝ := if i.val < n then eaInit i else 0
  have h3steps := hstep_pge pv gv eav rfl rfl rfl
  have h6list :
      ([.assign (.variable `p) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `P [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
        .assign (.variable `grad) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `Grad [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
        .assign (.variable `exp_avg) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `ExpAvg [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
        .assign (.variable `p_decayed) (.binary .mul (.ident `p) (.binary .sub (.decimal "1.0") (.binary .mul (.ident `lr) (.ident `wd)))),
        .assign (.variable `diff) (.binary .sub (.ident `exp_avg) (.ident `grad)),
        .assign (.variable `update) (.binary .add (.binary .mul (.ident `diff) (.ident `beta1)) (.ident `grad))] : List Statement) =
      [.assign (.variable `p) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `P [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
       .assign (.variable `grad) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `Grad [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
       .assign (.variable `exp_avg) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `ExpAvg [.atIndex (.ident `i)]), .pos (.decimal "0.0")])] ++
      [.assign (.variable `p_decayed) (.binary .mul (.ident `p) (.binary .sub (.decimal "1.0") (.binary .mul (.ident `lr) (.ident `wd)))),
       .assign (.variable `diff) (.binary .sub (.ident `exp_avg) (.ident `grad)),
       .assign (.variable `update) (.binary .add (.binary .mul (.ident `diff) (.ident `beta1)) (.ident `grad))] := rfl
  have hfold6 := foldlM_append_except Expr.step
    [.assign (.variable `p) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `P [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
     .assign (.variable `grad) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `Grad [.atIndex (.ident `i)]), .pos (.decimal "0.0")]),
     .assign (.variable `exp_avg) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.index `ExpAvg [.atIndex (.ident `i)]), .pos (.decimal "0.0")])]
    [.assign (.variable `p_decayed) (.binary .mul (.ident `p) (.binary .sub (.decimal "1.0") (.binary .mul (.ident `lr) (.ident `wd)))),
     .assign (.variable `diff) (.binary .sub (.ident `exp_avg) (.ident `grad)),
     .assign (.variable `update) (.binary .add (.binary .mul (.ident `diff) (.ident `beta1)) (.ident `grad))]
    f4
  rw [← h6list] at hfold6
  rw [h3steps] at hfold6
  simp only [List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind] at hfold6 ⊢
  rw [hfold6]
  set f7 : Expr.Frame := { f4 with names := (`exp_avg, .float .fp32 (some eav)) :: (`grad, .float .fp32 (some gv)) :: (`p, .float .fp32 (some pv)) :: f4.names }
  -- Step: p_decayed = p * (1.0 - lr * wd)
  have hlrwd : Expr.eval f7 (.binary .mul (.ident `lr) (.ident `wd)) = .ok (.float .fp32 (some (lr * wd))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f7, f4, f3, f2, f1, adamFrame0, List.lookup, beq_self_eq_true,
        show (`lr == `exp_avg) = Bool.false from rfl, show (`lr == `grad) = Bool.false from rfl,
        show (`lr == `p) = Bool.false from rfl, show (`lr == `beta2) = Bool.false from rfl,
        show (`lr == `beta1) = Bool.false from rfl, show (`lr == `wd) = Bool.false from rfl,
        show (`wd == `exp_avg) = Bool.false from rfl, show (`wd == `grad) = Bool.false from rfl,
        show (`wd == `p) = Bool.false from rfl, show (`wd == `beta2) = Bool.false from rfl,
        show (`wd == `beta1) = Bool.false from rfl,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have h1sub : Expr.eval f7 (.binary .sub (.decimal "1.0") (.binary .mul (.ident `lr) (.ident `wd))) =
      .ok (.float .fp32 (some (1 - lr * wd))) := by
    rw [Expr.eval]
    · rw [eval_decimal_1_0 f7 R rfl, hlrwd]
      simp only [f7, f4, f3, f2, f1, adamFrame0, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hpdec : Expr.eval f7 (.binary .mul (.ident `p) (.binary .sub (.decimal "1.0") (.binary .mul (.ident `lr) (.ident `wd)))) =
      .ok (.float .fp32 (some (pv * (1 - lr * wd)))) := by
    rw [Expr.eval]
    · rw [h1sub]
      simp only [Expr.eval, f7, f4, f3, f2, f1, adamFrame0, List.lookup, beq_self_eq_true,
        show (`p == `exp_avg) = Bool.false from rfl, show (`p == `grad) = Bool.false from rfl,
        Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_var_float f7 `p_decayed _ .fp32 (pv * (1 - lr * wd)) rfl rfl hpdec]
  simp only [Bind.bind, Except.bind]
  set f8 : Expr.Frame := { f7 with names := (`p_decayed, .float .fp32 (some (pv * (1 - lr * wd)))) :: f7.names }
  -- Step: diff = exp_avg - grad
  have hdiff : Expr.eval f8 (.binary .sub (.ident `exp_avg) (.ident `grad)) =
      .ok (.float .fp32 (some (eav - gv))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f8, f7, f4, f3, f2, f1, adamFrame0, List.lookup, beq_self_eq_true,
        show (`exp_avg == `p_decayed) = Bool.false from rfl, show (`grad == `p_decayed) = Bool.false from rfl,
        show (`grad == `exp_avg) = Bool.false from rfl,
        Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_var_float f8 `diff _ .fp32 (eav - gv) rfl rfl hdiff]
  simp only [Bind.bind, Except.bind]
  set f9 : Expr.Frame := { f8 with names := (`diff, .float .fp32 (some (eav - gv))) :: f8.names }
  -- Step: update = diff * beta1 + grad
  have hdb1 : Expr.eval f9 (.binary .mul (.ident `diff) (.ident `beta1)) =
      .ok (.float .fp32 (some ((eav - gv) * beta1))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f9, f8, f7, f4, f3, f2, f1, adamFrame0, List.lookup, beq_self_eq_true,
        show (`beta1 == `diff) = Bool.false from rfl, show (`beta1 == `p_decayed) = Bool.false from rfl,
        show (`beta1 == `exp_avg) = Bool.false from rfl, show (`beta1 == `grad) = Bool.false from rfl,
        show (`beta1 == `p) = Bool.false from rfl, show (`beta1 == `beta2) = Bool.false from rfl,
        Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hupd : Expr.eval f9 (.binary .add (.binary .mul (.ident `diff) (.ident `beta1)) (.ident `grad)) =
      .ok (.float .fp32 (some ((eav - gv) * beta1 + gv))) := by
    rw [Expr.eval]
    · rw [hdb1]
      simp only [Expr.eval, f9, f8, f7, f4, f3, f2, f1, adamFrame0, List.lookup, beq_self_eq_true,
        show (`grad == `diff) = Bool.false from rfl, show (`grad == `p_decayed) = Bool.false from rfl,
        show (`grad == `exp_avg) = Bool.false from rfl,
        Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_var_float f9 `update _ .fp32 ((eav - gv) * beta1 + gv) rfl rfl hupd]
  rfl

private theorem floats_real_lt_true (R : RoundingModel) {x y : ℝ} (h : x < y) :
    (Expr.Floats.real R).lt (some x) (some y) = Bool.true := by
  unfold Expr.Floats.real
  exact decide_eq_true (WithBot.coe_lt_coe.mpr h)

private theorem floats_real_lt_false (R : RoundingModel) {x y : ℝ} (h : ¬ x < y) :
    (Expr.Floats.real R).lt (some x) (some y) = Bool.false := by
  unfold Expr.Floats.real
  exact decide_eq_false (fun hlt => h (WithBot.coe_lt_coe.mp hlt))

open private Expr.binary Expr.floatBinary Expr.floatPair Expr.target Expr.castTo Expr.negate Expr.wider
    from VeriTile.TileLang.DSL.Expr in
private theorem step_adam_step (f : Expr.Frame) (R : RoundingModel) (lr u : ℝ) (wrongSign : Bool)
    (hfl : f.floats = some (.real R))
    (hnotfixed : f.fixed.elem `step = Bool.false)
    (hnotold : f.names.lookup `step = none)
    (hlr : f.names.lookup `lr = some (.float .fp32 (some lr)))
    (hupd : f.names.lookup `update = some (.float .fp32 (some u))) :
    Expr.step f (.assign (.variable `step) (adamStepExpr wrongSign)) =
      .ok { f with names := (`step, .float .fp32
        (some ((if wrongSign then lr else -lr) * Real.sign u))) :: f.names } := by
  have hupd_eval : Expr.eval f (.ident `update) = .ok (.float .fp32 (some u)) := by
    rw [Expr.eval, hupd]; rfl
  have hne_eval : Expr.eval f (.binary .ne (.ident `update) (.decimal "0.0")) =
      .ok (.boolean ((Expr.Floats.real R).lt (some u) (some 0) || (Expr.Floats.real R).lt (some 0) (some u))) := by
    rw [Expr.eval]
    · rw [hupd_eval, eval_decimal_0_0 f R hfl]
      simp only [hfl, Bind.bind, Except.bind]
      unfold Expr.binary Expr.floatBinary Expr.floatPair Expr.target Expr.castTo Expr.wider
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, beq_self_eq_true, Bool.true_or,
        Bool.or_true, ↓reduceIte]
    all_goals intro h; cases h
  have hgt_eval : Expr.eval f (.binary .gt (.ident `update) (.decimal "0.0")) =
      .ok (.boolean ((Expr.Floats.real R).lt (some 0) (some u))) := by
    rw [Expr.eval]
    · rw [hupd_eval, eval_decimal_0_0 f R hfl]
      simp only [hfl, Bind.bind, Except.bind]
      unfold Expr.binary Expr.floatBinary Expr.floatPair Expr.target Expr.castTo Expr.wider
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure, beq_self_eq_true, Bool.true_or,
        Bool.or_true, ↓reduceIte]
    all_goals intro h; cases h
  have hlr_eval : Expr.eval f (.ident `lr) = .ok (.float .fp32 (some lr)) := by
    rw [Expr.eval, hlr]; rfl
  have hnlr_eval : Expr.eval f (.neg (.ident `lr)) = .ok (.float .fp32 (some (-lr))) := by
    rw [Expr.eval]
    · rw [hlr_eval]; simp only [Bind.bind, Except.bind]; with_unfolding_all rfl
    · intro d h; cases h
  rcases lt_trichotomy u 0 with hu | rfl | hu
  · have hlt_t := floats_real_lt_true R hu
    have hgt_f := floats_real_lt_false R (not_lt.mpr hu.le)
    rw [hlt_t, hgt_f] at hne_eval; rw [hgt_f] at hgt_eval
    simp only [Bool.true_or] at hne_eval
    cases wrongSign
    · have hinner := eval_ite_false f _ (.neg (.ident `lr)) _ _ hgt_eval hlr_eval
      have hstep := eval_ite_true f _ _ (.decimal "0.0") _ hne_eval hinner
      have hres := step_var_float f `step (adamStepExpr Bool.false) .fp32 lr hnotfixed hnotold hstep
      simpa [Real.sign_of_neg hu] using hres
    · have hinner := eval_ite_false f _ (.ident `lr) _ _ hgt_eval hnlr_eval
      have hstep := eval_ite_true f _ _ (.decimal "0.0") _ hne_eval hinner
      have hres := step_var_float f `step (adamStepExpr Bool.true) .fp32 (-lr) hnotfixed hnotold hstep
      simpa [Real.sign_of_neg hu] using hres
  · have hlt_f := floats_real_lt_false R (lt_irrefl (0 : ℝ))
    rw [hlt_f] at hne_eval
    simp only [Bool.or_self] at hne_eval
    have hstep := eval_ite_false f _
      (if wrongSign then
        .call `T.if_then_else [.pos (.binary .gt (.ident `update) (.decimal "0.0")), .pos (.ident `lr), .pos (.neg (.ident `lr))]
       else
        .call `T.if_then_else [.pos (.binary .gt (.ident `update) (.decimal "0.0")), .pos (.neg (.ident `lr)), .pos (.ident `lr)])
      _ _ hne_eval (eval_decimal_0_0 f R hfl)
    have hres := step_var_float f `step (adamStepExpr wrongSign) .real 0 hnotfixed hnotold hstep
    simpa [Real.sign_zero] using hres
  · have hgt_t := floats_real_lt_true R hu
    rw [hgt_t] at hne_eval hgt_eval
    simp only [Bool.or_true] at hne_eval
    cases wrongSign
    · have hinner := eval_ite_true f _ _ (.ident `lr) _ hgt_eval hnlr_eval
      have hstep := eval_ite_true f _ _ (.decimal "0.0") _ hne_eval hinner
      have hres := step_var_float f `step (adamStepExpr Bool.false) .fp32 (-lr) hnotfixed hnotold hstep
      simpa [Real.sign_of_pos hu] using hres
    · have hinner := eval_ite_true f _ _ (.neg (.ident `lr)) _ hgt_eval hlr_eval
      have hstep := eval_ite_true f _ _ (.decimal "0.0") _ hne_eval hinner
      have hres := step_var_float f `step (adamStepExpr Bool.true) .fp32 lr hnotfixed hnotold hstep
      simpa [Real.sign_of_pos hu] using hres

open private Expr.binary Expr.floatBinary Expr.floatPair Expr.target Expr.castTo
    from VeriTile.TileLang.DSL.Expr in
private theorem eval_add_pdecayed_step (f : Expr.Frame) (R : RoundingModel)
    (dt : FloatDType) (hdt : dt = .fp32 ∨ dt = .real) (a b : ℝ)
    (hfl : f.floats = some (.real R))
    (ha : f.names.lookup `p_decayed = some (.float .fp32 (some a)))
    (hb : f.names.lookup `step = some (.float dt (some b))) :
    Expr.eval f (.binary .add (.ident `p_decayed) (.ident `step)) =
      .ok (.float .fp32 (some (a + b))) := by
  have ha' : Expr.eval f (.ident `p_decayed) = .ok (.float .fp32 (some a)) := by
    rw [Expr.eval, ha]; rfl
  have hb' : Expr.eval f (.ident `step) = .ok (.float dt (some b)) := by
    rw [Expr.eval, hb]; rfl
  rw [Expr.eval]
  · rw [ha', hb']
    simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rcases hdt with rfl | rfl <;>
      (unfold Expr.binary Expr.floatBinary Expr.floatPair Expr.target Expr.castTo
       simp only [Bind.bind, Except.bind, Pure.pure, Except.pure]
       with_unfolding_all rfl)
  all_goals intro h; cases h

/-- Shared per-CTA theorem for masked `adam_update`, `adam_update_commuted`, and
`adam_update_wrong_sign`. -/
private theorem adam_masked_cta_aux (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (lr wd beta1 beta2 : ℝ)
    (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ) (i : Fin m)
    (p : Program) (fname : Lean.Name) (commuted wrongSign : Bool)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true) (halloc : p.allocations = .ok [])
    (hpdef : p.definition = .direct {
      name := fname, params := [.required `P, .required `Grad, .required `ExpAvg, .required `Params],
      body := [
        .annotate `P (.list [.integer m]) (.ident `T.float32),
        .annotate `Grad (.list [.integer n]) (.ident `T.float32),
        .annotate `ExpAvg (.list [.integer m]) (.ident `T.float32),
        .annotate `Params (.list [.integer 4]) (.ident `T.float32),
        .assign (.variable `POut) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i]
          (adamCommonPrefix n ++ [
            .assign (.variable `step) (adamStepExpr wrongSign),
            .assign (.variable `p_new) (.binary .add (.ident `p_decayed) (.ident `step)),
            .assign (.variable `exp_avg_new) (if commuted then
                .binary .add (.ident `grad) (.binary .mul (.ident `diff) (.ident `beta2))
              else .binary .add (.binary .mul (.ident `diff) (.ident `beta2)) (.ident `grad)),
            .assign (.variable `p_out) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.ident `p_new), .pos (.index `P [.atIndex (.ident `i)])]),
            .assign (.variable `exp_avg_out) (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)), .pos (.ident `exp_avg_new), .pos (.index `ExpAvg [.atIndex (.ident `i)])]),
            .assign (.index `P [.atIndex (.ident `i)]) (.ident `p_out),
            .assign (.index `ExpAvg [.atIndex (.ident `i)]) (.ident `exp_avg_out),
            .assign (.index `POut [.atIndex (.ident `i)]) (.ident `p_out)
          ]),
        .ret (.ident `POut)] })
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : ∀ h : i.val < n, s.cell (addr `Grad i.val) = .of .fp32 (some (gs ⟨i.val, h⟩)))
    (hea : s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    let pVal : ℝ :=
      if h : i.val < n then
        (1 - lr * wd) * pInit i +
          (if wrongSign then lr else -lr) * Real.sign (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, h⟩) beta1)
      else pInit i
    let eaVal : ℝ :=
      if h : i.val < n then
        TiledOptimizer.lionMomentum (eaInit i) (gs ⟨i.val, h⟩) beta2
      else eaInit i
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (((s.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some pVal))).putCell
              (addr `ExpAvg i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some eaVal))).putCell
              (addr `POut i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some pVal))) := by
  have hn31 : n < 2 ^ 31 := Nat.lt_of_le_of_lt hn hm
  rw [runAdamLikeBody p fname _ R m n (Nat.le_of_lt hm) s hr i hmode hacc hpdef halloc]
  rw [foldlM_append_except,
      run_adamCommonPrefix R m n hn hm s lr wd beta1 beta2 pInit gs eaInit i hlr hwd hb1 hb2
        (fun _ => hp) hg (fun _ => hea)]
  simp only [Bind.bind, Except.bind, List.foldlM_cons, List.foldlM_nil]
  set pv : ℝ := if i.val < n then pInit i else 0
  set gv : ℝ := if h : i.val < n then gs ⟨i.val, h⟩ else 0
  set eav : ℝ := if i.val < n then eaInit i else 0
  set fp := adamPrefixFrame R m n i.val s lr wd beta1 beta2 pv gv eav
  set u : ℝ := (eav - gv) * beta1 + gv
  set stv : ℝ := (if wrongSign then lr else -lr) * Real.sign u
  have hst := step_adam_step fp R lr u wrongSign rfl rfl rfl rfl rfl
  rw [hst]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { fp with names := (`step, .float .fp32 (some stv)) :: fp.names }
  -- p_new = p_decayed + step
  have hpnew_eval : Expr.eval f1 (.binary .add (.ident `p_decayed) (.ident `step)) =
      .ok (.float .fp32 (some (pv * (1 - lr * wd) + stv))) :=
    eval_add_pdecayed_step f1 R .fp32 (Or.inl rfl) (pv * (1 - lr * wd)) stv rfl rfl rfl
  rw [step_var_float f1 `p_new _ .fp32 (pv * (1 - lr * wd) + stv) rfl rfl hpnew_eval]
  simp only [Bind.bind, Except.bind]
  set f2 : Expr.Frame := { f1 with names := (`p_new, .float .fp32 (some (pv * (1 - lr * wd) + stv))) :: f1.names }
  -- exp_avg_new = diff * beta2 + grad (or commuted)
  have hdb2 : Expr.eval f2 (.binary .mul (.ident `diff) (.ident `beta2)) =
      .ok (.float .fp32 (some ((eav - gv) * beta2))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, fp, adamPrefixFrame, adamFrame0, List.lookup, beq_self_eq_true,
        show (`diff == `p_new) = Bool.false from rfl, show (`diff == `step) = Bool.false from rfl,
        show (`diff == `update) = Bool.false from rfl,
        show (`beta2 == `p_new) = Bool.false from rfl, show (`beta2 == `step) = Bool.false from rfl,
        show (`beta2 == `update) = Bool.false from rfl, show (`beta2 == `diff) = Bool.false from rfl,
        show (`beta2 == `p_decayed) = Bool.false from rfl, show (`beta2 == `exp_avg) = Bool.false from rfl,
        show (`beta2 == `grad) = Bool.false from rfl, show (`beta2 == `p) = Bool.false from rfl,
        Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hea_new_eval : Expr.eval f2
      (if commuted then .binary .add (.ident `grad) (.binary .mul (.ident `diff) (.ident `beta2))
       else .binary .add (.binary .mul (.ident `diff) (.ident `beta2)) (.ident `grad)) =
      .ok (.float .fp32 (some ((eav - gv) * beta2 + gv))) := by
    cases commuted
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [Expr.eval]
      · rw [hdb2]
        simp only [Expr.eval, f2, f1, fp, adamPrefixFrame, adamFrame0, List.lookup, beq_self_eq_true,
          show (`grad == `p_new) = Bool.false from rfl, show (`grad == `step) = Bool.false from rfl,
          show (`grad == `update) = Bool.false from rfl, show (`grad == `diff) = Bool.false from rfl,
          show (`grad == `p_decayed) = Bool.false from rfl, show (`grad == `exp_avg) = Bool.false from rfl,
          Bind.bind, Except.bind]
        with_unfolding_all rfl
      all_goals intro h; cases h
    · simp only [↓reduceIte]
      have hcomm : Expr.eval f2 (.binary .add (.ident `grad) (.binary .mul (.ident `diff) (.ident `beta2))) =
          .ok (.float .fp32 (some (gv + (eav - gv) * beta2))) := by
        rw [Expr.eval]
        · rw [hdb2]
          simp only [Expr.eval, f2, f1, fp, adamPrefixFrame, adamFrame0, List.lookup, beq_self_eq_true,
            show (`grad == `p_new) = Bool.false from rfl, show (`grad == `step) = Bool.false from rfl,
            show (`grad == `update) = Bool.false from rfl, show (`grad == `diff) = Bool.false from rfl,
            show (`grad == `p_decayed) = Bool.false from rfl, show (`grad == `exp_avg) = Bool.false from rfl,
            Bind.bind, Except.bind]
          with_unfolding_all rfl
        all_goals intro h; cases h
      rw [add_comm] at hcomm
      exact hcomm
  rw [step_var_float f2 `exp_avg_new _ .fp32 ((eav - gv) * beta2 + gv) rfl rfl hea_new_eval]
  simp only [Bind.bind, Except.bind]
  set f3 : Expr.Frame := { f2 with names := (`exp_avg_new, .float .fp32 (some ((eav - gv) * beta2 + gv))) :: f2.names }
  by_cases hlt : i.val < n
  · have hc3 : Expr.eval f3 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f3 i.val n hn31 rfl
    have hpout_eval : Expr.eval f3 (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)),
        .pos (.ident `p_new), .pos (.index `P [.atIndex (.ident `i)])]) =
        .ok (.float .fp32 (some (pv * (1 - lr * wd) + stv))) :=
      eval_ite_true f3 _ _ _ _ hc3 (by rw [Expr.eval]; rfl)
    rw [step_var_float f3 `p_out _ .fp32 (pv * (1 - lr * wd) + stv) rfl rfl hpout_eval]
    simp only [Bind.bind, Except.bind]
    set f4 : Expr.Frame := { f3 with names := (`p_out, .float .fp32 (some (pv * (1 - lr * wd) + stv))) :: f3.names }
    have hc4 : Expr.eval f4 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f4 i.val n hn31 rfl
    have heaout_eval : Expr.eval f4 (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)),
        .pos (.ident `exp_avg_new), .pos (.index `ExpAvg [.atIndex (.ident `i)])]) =
        .ok (.float .fp32 (some ((eav - gv) * beta2 + gv))) :=
      eval_ite_true f4 _ _ _ _ hc4 (by rw [Expr.eval]; rfl)
    rw [step_var_float f4 `exp_avg_out _ .fp32 ((eav - gv) * beta2 + gv) rfl rfl heaout_eval]
    simp only [Bind.bind, Except.bind]
    set f5 : Expr.Frame := { f4 with names := (`exp_avg_out, .float .fp32 (some ((eav - gv) * beta2 + gv))) :: f4.names }
    rw [step_store_1d_fp32 f5 R `P m i.val i.isLt .fp32 (.ident `p_out) (pv * (1 - lr * wd) + stv)
      rfl rfl rfl (by rw [Expr.eval]; rfl)]
    simp only [Bind.bind, Except.bind]
    set f6 : Expr.Frame := { f5 with memory := f5.memory.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (pv * (1 - lr * wd) + stv))) }
    rw [step_store_1d_fp32 f6 R `ExpAvg m i.val i.isLt .fp32 (.ident `exp_avg_out) ((eav - gv) * beta2 + gv)
      rfl rfl rfl (by rw [Expr.eval]; rfl)]
    dsimp only
    set f7 : Expr.Frame := { f6 with memory := f6.memory.putCell (addr `ExpAvg i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some ((eav - gv) * beta2 + gv))) }
    rw [step_store_1d_fp32 f7 R `POut m i.val i.isLt .fp32 (.ident `p_out) (pv * (1 - lr * wd) + stv)
      rfl rfl rfl (by rw [Expr.eval]; rfl)]
    have hpv_eq : pv = pInit i := if_pos hlt
    have hgv_eq : gv = gs ⟨i.val, hlt⟩ := dif_pos hlt
    have heav_eq : eav = eaInit i := if_pos hlt
    have hu_eq : u = TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1 := by
      simp only [u, hgv_eq, heav_eq, TiledOptimizer.lionUpdateDir]; ring
    have hp_alg : pv * (1 - lr * wd) + stv =
        (1 - lr * wd) * pInit i + (if wrongSign then lr else -lr) * Real.sign (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1) := by
      simp only [stv, hpv_eq, hu_eq]; ring
    have hea_alg : (eav - gv) * beta2 + gv = TiledOptimizer.lionMomentum (eaInit i) (gs ⟨i.val, hlt⟩) beta2 := by
      simp only [heav_eq, hgv_eq, TiledOptimizer.lionMomentum]; ring
    simp only [hlt, ↓reduceDIte, hp_alg, hea_alg, f7, f6]; rfl
  · have hc3 : Expr.eval f3 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n f3 i.val n hn31 rfl
    have hpout_eval := eval_ite_false f3 _ (.ident `p_new) _ _ hc3
      (eval_vec_at_i_fp32 f3 R `P m i.val i.isLt (pInit i) rfl rfl rfl hp)
    rw [step_var_float f3 `p_out _ .fp32 (pInit i) rfl rfl hpout_eval]
    simp only [Bind.bind, Except.bind]
    set f4 : Expr.Frame := { f3 with names := (`p_out, .float .fp32 (some (pInit i))) :: f3.names }
    have hc4 : Expr.eval f4 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n f4 i.val n hn31 rfl
    have heaout_eval := eval_ite_false f4 _ (.ident `exp_avg_new) _ _ hc4
      (eval_vec_at_i_fp32 f4 R `ExpAvg m i.val i.isLt (eaInit i) rfl rfl rfl hea)
    rw [step_var_float f4 `exp_avg_out _ .fp32 (eaInit i) rfl rfl heaout_eval]
    simp only [Bind.bind, Except.bind]
    set f5 : Expr.Frame := { f4 with names := (`exp_avg_out, .float .fp32 (some (eaInit i))) :: f4.names }
    rw [step_store_1d_fp32 f5 R `P m i.val i.isLt .fp32 (.ident `p_out) (pInit i)
      rfl rfl rfl (by rw [Expr.eval]; rfl)]
    simp only [Bind.bind, Except.bind]
    set f6 : Expr.Frame := { f5 with memory := f5.memory.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (pInit i))) }
    rw [step_store_1d_fp32 f6 R `ExpAvg m i.val i.isLt .fp32 (.ident `exp_avg_out) (eaInit i)
      rfl rfl rfl (by rw [Expr.eval]; rfl)]
    dsimp only
    set f7 : Expr.Frame := { f6 with memory := f6.memory.putCell (addr `ExpAvg i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (eaInit i))) }
    rw [step_store_1d_fp32 f7 R `POut m i.val i.isLt .fp32 (.ident `p_out) (pInit i)
      rfl rfl rfl (by rw [Expr.eval]; rfl)]
    simp only [hlt, ↓reduceDIte, f7, f6]; rfl

/-- Per-CTA correctness of `adam_update` against `TiledOptimizer.lionParam` and
`TiledOptimizer.lionMomentum`. -/
theorem adam_update_cta (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (lr wd beta1 beta2 : ℝ)
    (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ) (i : Fin m)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : ∀ h : i.val < n, s.cell (addr `Grad i.val) = .of .fp32 (some (gs ⟨i.val, h⟩)))
    (hea : s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    let pVal : ℝ :=
      if h : i.val < n then
        TiledOptimizer.lionParam (pInit i) (eaInit i) (gs ⟨i.val, h⟩) lr wd beta1
      else pInit i
    let eaVal : ℝ :=
      if h : i.val < n then
        TiledOptimizer.lionMomentum (eaInit i) (gs ⟨i.val, h⟩) beta2
      else eaInit i
    (adamUpdateBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (((s.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some pVal))).putCell
              (addr `ExpAvg i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some eaVal))).putCell
              (addr `POut i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some pVal))) := by
  have _ := adamUpdateBound_fastMath m n
  have h := adam_masked_cta_aux R m n hn hm s hr lr wd beta1 beta2 pInit gs eaInit i
    (adamUpdateBound m n) `adam_update Bool.false Bool.false rfl (adamUpdateBound_accepted m n)
    (adamUpdateBound_allocations m n) rfl hlr hwd hb1 hb2 hp hg hea
  simpa [TiledOptimizer.lionParam, sub_eq_add_neg, neg_mul] using h

/-- Per-CTA correctness of `adam_update_commuted`, matching `adam_update` identically. -/
theorem adam_update_commuted_cta (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (lr wd beta1 beta2 : ℝ)
    (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ) (i : Fin m)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : ∀ h : i.val < n, s.cell (addr `Grad i.val) = .of .fp32 (some (gs ⟨i.val, h⟩)))
    (hea : s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    let pVal : ℝ :=
      if h : i.val < n then
        TiledOptimizer.lionParam (pInit i) (eaInit i) (gs ⟨i.val, h⟩) lr wd beta1
      else pInit i
    let eaVal : ℝ :=
      if h : i.val < n then
        TiledOptimizer.lionMomentum (eaInit i) (gs ⟨i.val, h⟩) beta2
      else eaInit i
    (adamUpdateCommutedBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (((s.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some pVal))).putCell
              (addr `ExpAvg i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some eaVal))).putCell
              (addr `POut i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some pVal))) := by
  have _ := adamUpdateCommutedBound_fastMath m n
  have h := adam_masked_cta_aux R m n hn hm s hr lr wd beta1 beta2 pInit gs eaInit i
    (adamUpdateCommutedBound m n) `adam_update_commuted Bool.true Bool.false rfl
    (adamUpdateCommutedBound_accepted m n) (adamUpdateCommutedBound_allocations m n) rfl
    hlr hwd hb1 hb2 hp hg hea
  simpa [TiledOptimizer.lionParam, sub_eq_add_neg, neg_mul] using h

/-- Execute a 1-D schedule of CTAs sequentially on `DistState`. -/
def runSchedule (R : RoundingModel) (p : Program) {m : Nat} :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | i :: rest, s => do
      let s' ← p.evalFloatThread R ⟨0, [i.val]⟩ 0 s
      runSchedule R p rest s'

private theorem runSchedule_adam_3out (R : RoundingModel) (p : Program) {m : Nat}
    (pCell eaCell : Fin m → MemCell) (inv : DistState → Fin m → Prop)
    (hstep : ∀ s i, 0 < s.numRanks → inv s i →
      p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
        .ok (((s.putCell (addr `P i.val) (pCell i)).putCell
                (addr `ExpAvg i.val) (eaCell i)).putCell
                (addr `POut i.val) (pCell i)))
    (hpres : ∀ s i j, j ≠ i → inv s j →
      inv (((s.putCell (addr `P i.val) (pCell i)).putCell
              (addr `ExpAvg i.val) (eaCell i)).putCell
              (addr `POut i.val) (pCell i)) j)
    (sched : List (Fin m)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks) (hinv : ∀ j ∈ sched, inv s j) :
    ∃ sFinal, runSchedule R p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ sched, sFinal.cell (addr `P i.val) = pCell i) ∧
      (∀ i ∈ sched, sFinal.cell (addr `ExpAvg i.val) = eaCell i) ∧
      (∀ i ∈ sched, sFinal.cell (addr `POut i.val) = pCell i) ∧
      (∀ a : Addr, (∀ i ∈ sched, a ≠ addr `P i.val ∧ a ≠ addr `ExpAvg i.val ∧ a ≠ addr `POut i.val) →
        sFinal.cell a = s.cell a) := by
  have hP_EA : ∀ k l, addr `P k ≠ addr `ExpAvg l := fun k l =>
    addr_ne_of_region `P `ExpAvg DSL.atomicName_toString_ne
  have hP_PO : ∀ k l, addr `P k ≠ addr `POut l := fun k l =>
    addr_ne_of_region `P `POut DSL.atomicName_toString_ne
  have hEA_PO : ∀ k l, addr `ExpAvg k ≠ addr `POut l := fun k l =>
    addr_ne_of_region `ExpAvg `POut DSL.atomicName_toString_ne
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp, by simp, by simp⟩
  | cons b rest ih =>
      rcases List.nodup_cons.mp hnodup with ⟨hbnot, hnodup_rest⟩
      have hb := hstep s b hr (hinv b List.mem_cons_self)
      let s' := ((s.putCell (addr `P b.val) (pCell b)).putCell
                   (addr `ExpAvg b.val) (eaCell b)).putCell
                   (addr `POut b.val) (pCell b)
      have hinv' : ∀ j ∈ rest, inv s' j := fun j hj =>
        hpres s b j (fun heq => hbnot (heq ▸ hj)) (hinv j (List.mem_cons_of_mem b hj))
      obtain ⟨sFinal, hrun, hranks, hpOut, heaOut, hpoutOut, hframe⟩ := ih hnodup_rest s' hr hinv'
      refine ⟨sFinal, ?_, hranks, ?_, ?_, ?_, ?_⟩
      · simp only [runSchedule, hb, Bind.bind, Except.bind]; exact hrun
      · intro i hi
        by_cases hmem : i ∈ rest
        · exact hpOut i hmem
        · have heq : i = b := (List.mem_cons.mp hi).resolve_right hmem
          subst heq
          have hno : ∀ j ∈ rest, addr `P i.val ≠ addr `P j.val ∧ addr `P i.val ≠ addr `ExpAvg j.val ∧ addr `P i.val ≠ addr `POut j.val :=
            fun j hj => ⟨addr_ne_of_offset_any (fun h => hmem (Fin.ext h ▸ hj)), hP_EA _ _, hP_PO _ _⟩
          rw [hframe (addr `P i.val) hno]
          simp [s', DistState.putCell, hP_PO, hP_EA]
      · intro i hi
        by_cases hmem : i ∈ rest
        · exact heaOut i hmem
        · have heq : i = b := (List.mem_cons.mp hi).resolve_right hmem
          subst heq
          have hno : ∀ j ∈ rest, addr `ExpAvg i.val ≠ addr `P j.val ∧ addr `ExpAvg i.val ≠ addr `ExpAvg j.val ∧ addr `ExpAvg i.val ≠ addr `POut j.val :=
            fun j hj => ⟨(hP_EA _ _).symm, addr_ne_of_offset_any (fun h => hmem (Fin.ext h ▸ hj)), hEA_PO _ _⟩
          rw [hframe (addr `ExpAvg i.val) hno]
          simp [s', DistState.putCell, hEA_PO]
      · intro i hi
        by_cases hmem : i ∈ rest
        · exact hpoutOut i hmem
        · have heq : i = b := (List.mem_cons.mp hi).resolve_right hmem
          subst heq
          have hno : ∀ j ∈ rest, addr `POut i.val ≠ addr `P j.val ∧ addr `POut i.val ≠ addr `ExpAvg j.val ∧ addr `POut i.val ≠ addr `POut j.val :=
            fun j hj => ⟨(hP_PO _ _).symm, (hEA_PO _ _).symm, addr_ne_of_offset_any (fun h => hmem (Fin.ext h ▸ hj))⟩
          rw [hframe (addr `POut i.val) hno]
          simp [s', DistState.putCell]
      · intro a ha
        rw [hframe a (fun j hj => ha j (List.mem_cons_of_mem b hj))]
        have hba := ha b List.mem_cons_self
        simp [s', DistState.putCell, hba.1, hba.2.1, hba.2.2]

private theorem adam_inv_preserved (pCell eaCell : MemCell) (s : DistState)
    (lr wd beta1 beta2 : ℝ) (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ)
    (i j : Fin m) (hji : j ≠ i)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : s.cell (addr `P j.val) = .of .fp32 (some (pInit j)))
    (hg : ∀ h : j.val < n, s.cell (addr `Grad j.val) = .of .fp32 (some (gs ⟨j.val, h⟩)))
    (hea : s.cell (addr `ExpAvg j.val) = .of .fp32 (some (eaInit j))) :
    let s' := ((s.putCell (addr `P i.val) pCell).putCell
                 (addr `ExpAvg i.val) eaCell).putCell
                 (addr `POut i.val) pCell
    s'.cell (addr `Params 0) = .of .fp32 (some lr) ∧
    s'.cell (addr `Params 1) = .of .fp32 (some wd) ∧
    s'.cell (addr `Params 2) = .of .fp32 (some beta1) ∧
    s'.cell (addr `Params 3) = .of .fp32 (some beta2) ∧
    s'.cell (addr `P j.val) = .of .fp32 (some (pInit j)) ∧
    (∀ h : j.val < n, s'.cell (addr `Grad j.val) = .of .fp32 (some (gs ⟨j.val, h⟩))) ∧
    s'.cell (addr `ExpAvg j.val) = .of .fp32 (some (eaInit j)) := by
  have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
  have hPar_P : ∀ k l, addr `Params k ≠ addr `P l := fun k l => addr_ne_of_region `Params `P DSL.atomicName_toString_ne
  have hPar_EA : ∀ k l, addr `Params k ≠ addr `ExpAvg l := fun k l => addr_ne_of_region `Params `ExpAvg DSL.atomicName_toString_ne
  have hPar_PO : ∀ k l, addr `Params k ≠ addr `POut l := fun k l => addr_ne_of_region `Params `POut DSL.atomicName_toString_ne
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [DistState.putCell, hPar_P, hPar_EA, hPar_PO, hlr]
  · simp [DistState.putCell, hPar_P, hPar_EA, hPar_PO, hwd]
  · simp [DistState.putCell, hPar_P, hPar_EA, hPar_PO, hb1]
  · simp [DistState.putCell, hPar_P, hPar_EA, hPar_PO, hb2]
  · simp [DistState.putCell, addr_ne_of_offset_any hne, hp]
  · intro h; simp [DistState.putCell, addr_ne_of_offset_any hne, hg h]
  · simp [DistState.putCell, addr_ne_of_offset_any hne, hea]

/-- Whole-grid schedule-independent correctness of `adam_update` against `TiledOptimizer.lionParam`
and `TiledOptimizer.lionMomentum`, with tail preservation and exterior frame. -/
theorem adam_update_grid (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (lr wd beta1 beta2 : ℝ) (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ)
    (sched : List (Fin m)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin m, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : ∀ i : Fin m, s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : ∀ i : Fin n, s.cell (addr `Grad i.val) = .of .fp32 (some (gs i)))
    (hea : ∀ i : Fin m, s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    let pVal : Fin m → ℝ := fun i =>
      if h : i.val < n then
        TiledOptimizer.lionParam (pInit i) (eaInit i) (gs ⟨i.val, h⟩) lr wd beta1
      else pInit i
    let eaVal : Fin m → ℝ := fun i =>
      if h : i.val < n then
        TiledOptimizer.lionMomentum (eaInit i) (gs ⟨i.val, h⟩) beta2
      else eaInit i
    ∃ sFinal, runSchedule R (adamUpdateBound m n) sched s = .ok sFinal ∧
      (∀ i : Fin m, sFinal.cell (addr `P i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (pVal i))) ∧
      (∀ i : Fin m, sFinal.cell (addr `ExpAvg i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (eaVal i))) ∧
      (∀ i : Fin m, sFinal.cell (addr `POut i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (pVal i))) ∧
      (∀ a : Addr, (∀ i : Fin m, a ≠ addr `P i.val ∧ a ≠ addr `ExpAvg i.val ∧ a ≠ addr `POut i.val) →
        sFinal.cell a = s.cell a) := by
  intro pVal eaVal
  obtain ⟨sFinal, hrun, _, hpOut, heaOut, hpoutOut, hframe⟩ :=
    runSchedule_adam_3out R (adamUpdateBound m n)
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (pVal i)))
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (eaVal i)))
      (fun st j => st.cell (addr `Params 0) = .of .fp32 (some lr) ∧
                   st.cell (addr `Params 1) = .of .fp32 (some wd) ∧
                   st.cell (addr `Params 2) = .of .fp32 (some beta1) ∧
                   st.cell (addr `Params 3) = .of .fp32 (some beta2) ∧
                   st.cell (addr `P j.val) = .of .fp32 (some (pInit j)) ∧
                   (∀ h : j.val < n, st.cell (addr `Grad j.val) = .of .fp32 (some (gs ⟨j.val, h⟩))) ∧
                   st.cell (addr `ExpAvg j.val) = .of .fp32 (some (eaInit j)))
      (fun st i hri ⟨h0, h1, h2, h3, hpi, hgi, heai⟩ =>
        adam_update_cta R m n hn hm st hri lr wd beta1 beta2 pInit gs eaInit i h0 h1 h2 h3 hpi hgi heai)
      (fun st i j hji ⟨h0, h1, h2, h3, hpj, hgj, heaj⟩ =>
        adam_inv_preserved _ _ st lr wd beta1 beta2 pInit gs eaInit i j hji h0 h1 h2 h3 hpj hgj heaj)
      sched hnodup s hr (fun j _ => ⟨hlr, hwd, hb1, hb2, hp j, fun h => hg ⟨j.val, h⟩, hea j⟩)
  exact ⟨sFinal, hrun, fun i => hpOut i (hcov i), fun i => heaOut i (hcov i),
    fun i => hpoutOut i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-- Whole-grid schedule-independent correctness of `adam_update_commuted`, matching `adam_update`. -/
theorem adam_update_commuted_grid (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (lr wd beta1 beta2 : ℝ) (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ)
    (sched : List (Fin m)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin m, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : ∀ i : Fin m, s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : ∀ i : Fin n, s.cell (addr `Grad i.val) = .of .fp32 (some (gs i)))
    (hea : ∀ i : Fin m, s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    let pVal : Fin m → ℝ := fun i =>
      if h : i.val < n then
        TiledOptimizer.lionParam (pInit i) (eaInit i) (gs ⟨i.val, h⟩) lr wd beta1
      else pInit i
    let eaVal : Fin m → ℝ := fun i =>
      if h : i.val < n then
        TiledOptimizer.lionMomentum (eaInit i) (gs ⟨i.val, h⟩) beta2
      else eaInit i
    ∃ sFinal, runSchedule R (adamUpdateCommutedBound m n) sched s = .ok sFinal ∧
      (∀ i : Fin m, sFinal.cell (addr `P i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (pVal i))) ∧
      (∀ i : Fin m, sFinal.cell (addr `ExpAvg i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (eaVal i))) ∧
      (∀ i : Fin m, sFinal.cell (addr `POut i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (pVal i))) ∧
      (∀ a : Addr, (∀ i : Fin m, a ≠ addr `P i.val ∧ a ≠ addr `ExpAvg i.val ∧ a ≠ addr `POut i.val) →
        sFinal.cell a = s.cell a) := by
  intro pVal eaVal
  obtain ⟨sFinal, hrun, _, hpOut, heaOut, hpoutOut, hframe⟩ :=
    runSchedule_adam_3out R (adamUpdateCommutedBound m n)
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (pVal i)))
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (eaVal i)))
      (fun st j => st.cell (addr `Params 0) = .of .fp32 (some lr) ∧
                   st.cell (addr `Params 1) = .of .fp32 (some wd) ∧
                   st.cell (addr `Params 2) = .of .fp32 (some beta1) ∧
                   st.cell (addr `Params 3) = .of .fp32 (some beta2) ∧
                   st.cell (addr `P j.val) = .of .fp32 (some (pInit j)) ∧
                   (∀ h : j.val < n, st.cell (addr `Grad j.val) = .of .fp32 (some (gs ⟨j.val, h⟩))) ∧
                   st.cell (addr `ExpAvg j.val) = .of .fp32 (some (eaInit j)))
      (fun st i hri ⟨h0, h1, h2, h3, hpi, hgi, heai⟩ =>
        adam_update_commuted_cta R m n hn hm st hri lr wd beta1 beta2 pInit gs eaInit i h0 h1 h2 h3 hpi hgi heai)
      (fun st i j hji ⟨h0, h1, h2, h3, hpj, hgj, heaj⟩ =>
        adam_inv_preserved _ _ st lr wd beta1 beta2 pInit gs eaInit i j hji h0 h1 h2 h3 hpj hgj heaj)
      sched hnodup s hr (fun j _ => ⟨hlr, hwd, hb1, hb2, hp j, fun h => hg ⟨j.val, h⟩, hea j⟩)
  exact ⟨sFinal, hrun, fun i => hpOut i (hcov i), fun i => heaOut i (hcov i),
    fun i => hpoutOut i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-! ### Negative controls -/

/-- Negative control 1 (wrong sign): `adam_update_wrong_sign` flips `-lr`/`lr` and disagrees
with `TiledOptimizer.lionParam` on any active lane with `lr ≠ 0` and `lionUpdateDir ≠ 0`. -/
theorem adam_update_wrong_sign_disagrees_spec (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (lr wd beta1 beta2 : ℝ)
    (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ) (i : Fin m)
    (hlt : i.val < n) (hlr_nz : lr ≠ 0)
    (hdir_nz : TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1 ≠ 0)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2))
    (hp : s.cell (addr `P i.val) = .of .fp32 (some (pInit i)))
    (hg : s.cell (addr `Grad i.val) = .of .fp32 (some (gs ⟨i.val, hlt⟩)))
    (hea : s.cell (addr `ExpAvg i.val) = .of .fp32 (some (eaInit i))) :
    let badP : ℝ :=
      (1 - lr * wd) * pInit i +
        lr * Real.sign (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1)
    ∃ sBad, (adamUpdateWrongSignBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `P i.val) = .of .fp32 (some badP) ∧
      sBad.cell (addr `P i.val) ≠
        .of .fp32 (some (TiledOptimizer.lionParam (pInit i) (eaInit i) (gs ⟨i.val, hlt⟩) lr wd beta1)) := by
  have _ := adamUpdateWrongSignBound_fastMath m n
  have hrun := adam_masked_cta_aux .triv m n hn hm s hr lr wd beta1 beta2 pInit gs eaInit i
    (adamUpdateWrongSignBound m n) `adam_update_wrong_sign Bool.false Bool.true rfl
    (adamUpdateWrongSignBound_accepted m n) (adamUpdateWrongSignBound_allocations m n) rfl
    hlr hwd hb1 hb2 hp (fun _ => hg) hea
  have hP_PO : addr `P i.val ≠ addr `POut i.val := addr_ne_of_region `P `POut DSL.atomicName_toString_ne
  have hP_EA : addr `P i.val ≠ addr `ExpAvg i.val := addr_ne_of_region `P `ExpAvg DSL.atomicName_toString_ne
  have hstore : ∀ v : ℝ, Expr.storeCell .triv (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some v) :=
    fun _ => rfl
  refine ⟨_, hrun, ?_, ?_⟩
  · simp only [DistState.putCell, hlt, ↓reduceDIte, ↓reduceIte, Function.update_of_ne hP_PO,
      Function.update_of_ne hP_EA, Function.update_self, hstore]
  · simp only [DistState.putCell, hlt, ↓reduceDIte, ↓reduceIte, Function.update_of_ne hP_PO,
      Function.update_of_ne hP_EA, Function.update_self, hstore, TiledOptimizer.lionParam]
    intro heq
    have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
    simp [MemCell.readAs, MemCell.of] at hval
    injection hval with hval
    have hsign_nz : Real.sign (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1) ≠ 0 := by
      rcases lt_trichotomy (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1) 0 with h | h | h
      · rw [Real.sign_of_neg h]; norm_num
      · exact absurd h hdir_nz
      · rw [Real.sign_of_pos h]; norm_num
    have hprod : lr * Real.sign (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1) = 0 := by
      have h2 : 2 * (lr * Real.sign (TiledOptimizer.lionUpdateDir (eaInit i) (gs ⟨i.val, hlt⟩) beta1)) = 0 := by
        linear_combination hval
      linarith
    rcases mul_eq_zero.mp hprod with hlr0 | hs0
    · exact hlr_nz hlr0
    · exact hsign_nz hs0

/-- Negative control 2 (unmasked tail): `adam_update_unmasked` overwrites inactive tail lane
`n ≤ i < m` in `P` and `ExpAvg` with `0.0`, failing tail preservation whenever `pInit i ≠ 0`. -/
theorem adam_update_unmasked_corrupts_tail (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (lr wd beta1 beta2 : ℝ)
    (pInit : Fin m → ℝ) (gs : Fin n → ℝ) (eaInit : Fin m → ℝ) (i : Fin m)
    (htail : ¬ i.val < n) (hp_nz : pInit i ≠ 0)
    (hlr : s.cell (addr `Params 0) = .of .fp32 (some lr))
    (hwd : s.cell (addr `Params 1) = .of .fp32 (some wd))
    (hb1 : s.cell (addr `Params 2) = .of .fp32 (some beta1))
    (hb2 : s.cell (addr `Params 3) = .of .fp32 (some beta2)) :
    ∃ sBad, (adamUpdateUnmaskedBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `P i.val) = .of .fp32 (some 0) ∧
      sBad.cell (addr `P i.val) ≠ .of .fp32 (some (pInit i)) := by
  have _ := adamUpdateUnmaskedBound_fastMath m n
  have hrun : (adamUpdateUnmaskedBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s =
      .ok (((s.putCell (addr `P i.val) (.of .fp32 (some 0))).putCell
              (addr `ExpAvg i.val) (.of .fp32 (some 0))).putCell
              (addr `POut i.val) (.of .fp32 (some 0))) := by
    rw [runAdamLikeBody (adamUpdateUnmaskedBound m n) `adam_update_unmasked
      (adamUpdateUnmaskedBody n) .triv m n (Nat.le_of_lt hm) s hr i rfl
      (adamUpdateUnmaskedBound_accepted m n) rfl (adamUpdateUnmaskedBound_allocations m n)]
    unfold adamUpdateUnmaskedBody
    rw [foldlM_append_except,
        run_adamCommonPrefix .triv m n hn hm s lr wd beta1 beta2 pInit gs eaInit i hlr hwd hb1 hb2
          (fun h => absurd h htail) (fun h => absurd h htail) (fun h => absurd h htail)]
    simp only [htail, ↓reduceIte, ↓reduceDIte, Bind.bind, Except.bind, List.foldlM_cons, List.foldlM_nil]
    set fp := adamPrefixFrame .triv m n i.val s lr wd beta1 beta2 0 0 0
    have hu0 : ((0 : ℝ) - 0) * beta1 + 0 = 0 := by ring
    have hst := step_adam_step fp .triv lr (((0 : ℝ) - 0) * beta1 + 0) Bool.false rfl rfl rfl rfl rfl
    rw [hst]; simp only [hu0, ↓reduceIte, Bool.false_eq_true, Real.sign_zero, mul_zero]
    set f1 : Expr.Frame := { fp with names := (`step, .float .fp32 (some 0)) :: fp.names }
    have hpnew_eval : Expr.eval f1 (.binary .add (.ident `p_decayed) (.ident `step)) =
        .ok (.float .fp32 (some 0)) := by
      have h := eval_add_pdecayed_step f1 .triv .fp32 (Or.inl rfl) ((0 : ℝ) * (1 - lr * wd)) 0 rfl rfl rfl
      simpa using h
    rw [step_var_float f1 `p_new _ .fp32 0 rfl rfl hpnew_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`p_new, .float .fp32 (some 0)) :: f1.names }
    have hdb2 : Expr.eval f2 (.binary .mul (.ident `diff) (.ident `beta2)) =
        .ok (.float .fp32 (some (((0 : ℝ) - 0) * beta2))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, fp, adamPrefixFrame, adamFrame0, List.lookup, beq_self_eq_true,
          show (`diff == `p_new) = Bool.false from rfl, show (`diff == `step) = Bool.false from rfl,
          show (`diff == `update) = Bool.false from rfl,
          show (`beta2 == `p_new) = Bool.false from rfl, show (`beta2 == `step) = Bool.false from rfl,
          show (`beta2 == `update) = Bool.false from rfl, show (`beta2 == `diff) = Bool.false from rfl,
          show (`beta2 == `p_decayed) = Bool.false from rfl, show (`beta2 == `exp_avg) = Bool.false from rfl,
          show (`beta2 == `grad) = Bool.false from rfl, show (`beta2 == `p) = Bool.false from rfl,
          Bind.bind, Except.bind]
        with_unfolding_all rfl
      all_goals intro h; cases h
    have hea0 : ((0 : ℝ) - 0) * beta2 + 0 = 0 := by ring
    have hea_eval : Expr.eval f2 (.binary .add (.binary .mul (.ident `diff) (.ident `beta2)) (.ident `grad)) =
        .ok (.float .fp32 (some (((0 : ℝ) - 0) * beta2 + 0))) := by
      rw [Expr.eval]
      · rw [hdb2]
        simp only [Expr.eval, f2, f1, fp, adamPrefixFrame, adamFrame0, List.lookup, beq_self_eq_true,
          show (`grad == `p_new) = Bool.false from rfl, show (`grad == `step) = Bool.false from rfl,
          show (`grad == `update) = Bool.false from rfl, show (`grad == `diff) = Bool.false from rfl,
          show (`grad == `p_decayed) = Bool.false from rfl, show (`grad == `exp_avg) = Bool.false from rfl,
          Bind.bind, Except.bind]
        with_unfolding_all rfl
      all_goals intro h; cases h
    rw [hea0] at hea_eval
    rw [step_var_float f2 `exp_avg_new _ .fp32 0 rfl rfl hea_eval]
    dsimp only
    set f3 : Expr.Frame := { f2 with names := (`exp_avg_new, .float .fp32 (some 0)) :: f2.names }
    rw [step_store_1d_fp32 f3 .triv `P m i.val i.isLt .fp32 (.ident `p_new) 0 rfl rfl rfl (by rw [Expr.eval]; rfl)]
    dsimp only
    set f4 : Expr.Frame := { f3 with memory := f3.memory.putCell (addr `P i.val) (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some 0)) }
    rw [step_store_1d_fp32 f4 .triv `ExpAvg m i.val i.isLt .fp32 (.ident `exp_avg_new) 0 rfl rfl rfl (by rw [Expr.eval]; rfl)]
    dsimp only
    set f5 : Expr.Frame := { f4 with memory := f4.memory.putCell (addr `ExpAvg i.val) (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some 0)) }
    rw [step_store_1d_fp32 f5 .triv `POut m i.val i.isLt .fp32 (.ident `p_new) 0 rfl rfl rfl (by rw [Expr.eval]; rfl)]
    rfl
  have hP_PO : addr `P i.val ≠ addr `POut i.val := addr_ne_of_region `P `POut DSL.atomicName_toString_ne
  have hP_EA : addr `P i.val ≠ addr `ExpAvg i.val := addr_ne_of_region `P `ExpAvg DSL.atomicName_toString_ne
  refine ⟨_, hrun, by simp only [DistState.putCell, Function.update_of_ne hP_PO, Function.update_of_ne hP_EA, Function.update_self], ?_⟩
  simp only [DistState.putCell, Function.update_of_ne hP_PO, Function.update_of_ne hP_EA,
    Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
  simp [MemCell.readAs, MemCell.of] at hval
  injection hval with hval
  exact hp_nz hval.symm

#axiomsClean adam_update_cta
#axiomsClean adam_update_commuted_cta
#axiomsClean adam_update_grid
#axiomsClean adam_update_commuted_grid
#axiomsClean adam_update_wrong_sign_disagrees_spec
#axiomsClean adam_update_unmasked_corrupts_tail

#print_trust_assumptions adam_update_grid
#print_trust_assumptions adam_update_commuted_grid
#print_trust_assumptions adam_update_wrong_sign_disagrees_spec
#print_trust_assumptions adam_update_unmasked_corrupts_tail

end
end VeriTile.Bench.TileLang.Examples.AdamUpdate
