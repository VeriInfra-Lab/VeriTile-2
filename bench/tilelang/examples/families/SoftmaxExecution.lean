import bench.tilelang.examples.families.Bindings
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A2. Run the one-thread row kernel after binding its tensors and two
private fragments. Serial iteration rebinds the column and drops local
scalar names at the end of each iteration. Only memory crosses iterations. -/
namespace VeriTile.Bench.TileLang.Examples.Families.Softmax
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
noncomputable section
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

def matrix (nm : String) (rows n : Nat) : Expr.Region :=
  { base := globalCell nm 0, axes := [⟨rows,n⟩,⟨n,1⟩], dtype := .fp32 }

def point (a : Addr) : Expr.Region := {base := a, axes := [], dtype := .fp32}

def localCell (row : Nat) (nm : String) : Addr := ⟨.fragment ⟨0,[row]⟩, ⟨nm⟩, 0⟩

def slot (a : Addr) : Expr.Region := {base := a, axes := [⟨1,1⟩], dtype := .fp32}

def fp (x : ℝ) := MemCell.of .fp32 (some x)

variable {rows n : Nat} (r : Fin rows) (c : Fin n) (mask : Bool) (s : DistState)

theorem select (nm : String) :
    (matrix nm rows n).select [.point r.val, .point c.val] =
      .ok (point (globalCell nm (r.val*n+c.val))) := by
  have hr := Int.ofNat_lt.mpr r.isLt
  have hc := Int.ofNat_lt.mpr c.isLt
  simp [matrix, globalCell, point, Expr.Region.select, hr, hc]
  rfl

def frame : Expr.Frame :=
  { memory := s
    names := [(`row, .integer r.val), (`col, .integer c.val), (`Masked, .boolean mask),
      (`X, .region (matrix "X" rows n)), (`Mask, .region (matrix "Mask" rows n)),
      (`Out, .region (matrix "Out" rows n)), (`Log2e, .region (slot (globalCell "Log2e" 0))),
      (`peak, .region (slot (localCell r.val "peak"))), (`total, .region (slot (localCell r.val "total")))]
    fixed := [`row, `col, `Masked, `X, `Mask, `Out, `Log2e, `peak, `total]
    floats := some (.real .triv) }

def zero : List Index := [.atIndex (.integer 0)]
def rc : List Index := [.atIndex (.ident `row), .atIndex (.ident `col)]
def findMax : Statement := .assign (.index `peak zero)
  (.call `T.max [.pos (.index `peak zero), .pos (.index `X rc)])

def seed : Statement := .assign (.index `peak zero)
  (.index `X [.atIndex (.ident `row), .atIndex (.integer 0)])
def reset : Statement := .assign (.index `total zero) (.decimal "0.0")
def center (z : Lean.Name) : Statement := .assign (.variable z)
  (.binary .sub (.index `X rc) (.index `peak zero))
def masking (inc : Lean.Name) : Statement := .assign (.variable inc)
  (.call `T.if_then_else [.pos (.ident `Masked), .pos (.index `Mask rc), .pos (.decimal "0.0")])
def term (z inc : Lean.Name) : Value :=
  .call `T.exp2 [.pos (.binary .mul (.binary .add (.ident z) (.ident inc)) (.index `Log2e zero))]
def addWeight : Statement := .assign (.index `total zero)
  (.binary .add (.index `total zero) (term `z `inc))
def normalize : Statement := .assign (.index `Out rc)
  (.binary .div (term `z2 `inc2) (.index `total zero))
def serial (body : List Statement) : Statement :=
  .loop [`col] `T.Serial [.pos (.ident `N)] body

/-- Only the single-thread launch with these two fragment allocations
is in scope. Extract its actual statements from the public DSL. -/
def code (p : Program) : Except String (List Statement) := do
  let parts ← Alloc.parts p
  let [.pos (.ident `Rows), .keyword `threads (.integer 1)] := parts.grid
    | throw "expected one thread per row"
  let [`row] := parts.binders | throw "expected row binder"
  let .assign (.variable `peak) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]) ::
      .assign (.variable `total) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]) ::
      body := parts.body | throw "expected two singleton FP32 fragments"
  return body

theorem source :
    code row_softmaxProgram = .ok [seed, serial [findMax], reset,
      serial [center `z, masking `inc, addWeight],
      serial [center `z2, masking `inc2, normalize]] := by kernel_rfl

def iter (body : List Statement) (state : DistState) (j : Fin n) : Except String DistState := do
  return (← body.foldlM Expr.step (frame r j mask state)).memory

def execute (p : Program) (r : Fin rows) (c : Fin n) (mask : Bool) (s : DistState) :
    Except String DistState := do
  (← code p).foldlM (fun mem cmd => match cmd with
    | .loop [`col] `T.Serial [.pos (.ident `N)] body =>
      (List.finRange n).foldlM (iter r (n := n) mask body) mem
    | _ => iter r mask [cmd] mem c) s

theorem slot_select (a : Addr) : (slot a).select [.point 0] = .ok (point a) := by
  simp [slot, Expr.Region.select, point]
  rfl

private theorem literal (f : Expr.Frame) :
    Expr.eval f (.integer 0) = .ok (.integer 0) := by rw [Expr.eval]; rfl

private theorem ident (f : Expr.Frame) (i : Lean.Name) (v : Expr.Scalar)
    (h : f.names.lookup i = some v) :
    Expr.eval f (.ident i) = .ok v := by rw [Expr.eval, h]; rfl

open private Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem sub0 (f : Expr.Frame) :
    Expr.subscripts f zero = .ok [.point 0] := by
  simp only [zero, Expr.subscripts, literal, Bind.bind, Except.bind]
  rfl

open private Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem sub2 (f : Expr.Frame) (j : Value) (h : Expr.eval f (.ident `row) = .ok (.integer r.val))
    (k : Expr.eval f j = .ok (.integer c.val)) :
    Expr.subscripts f [.atIndex (.ident `row), .atIndex j] = .ok [.point r.val,.point c.val] := by
  simp only [Expr.subscripts, h, k, Bind.bind, Except.bind]
  rfl

open private Expr.read Expr.lookupView Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem load (f : Expr.Frame) (nm : Lean.Name) (cs : List Index) (reg : Expr.Region)
    (idx : List Expr.Subscript) (a : Addr) (x : ℝ)
    (hf : f.floats = some (.real .triv)) (hn : f.names.lookup nm = some (.region reg))
    (hc : Expr.subscripts f cs = .ok idx) (ha : reg.select idx = .ok (point a))
    (hx : f.memory.cell a = fp x) :
    Expr.eval f (.index nm cs) = .ok (.float .fp32 (some x)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, hn, hc, ha, Bind.bind, Except.bind]
  unfold Expr.read point
  simp only [Expr.floats, hf, hx, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.assign Expr.lookupView Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem store (f : Expr.Frame) (nm : Lean.Name) (cs : List Index) (reg : Expr.Region)
    (idx : List Expr.Subscript) (a : Addr) (x : ℝ) (v : Value) (d : FloatDType)
    (hf : f.floats = some (.real .triv)) (hn : f.names.lookup nm = some (.region reg))
    (hc : Expr.subscripts f cs = .ok idx) (ha : reg.select idx = .ok (point a))
    (hv : Expr.eval f v = .ok (.float d (some x))) :
    Expr.step f (.assign (.index nm cs) v) =
      .ok {f with memory := f.memory.putCell a (Expr.storeCell .triv a.space .fp32 d (some x))} := by
  simp only [Expr.step, Expr.assign, Expr.lookupView, hv, hn, hc, ha, point, Expr.floats,
    hf, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem input (f : Expr.Frame) (nm : Lean.Name) (buf : String) (x : ℝ)
    (hf : f.floats = some (.real .triv))
    (hn : f.names.lookup nm = some (.region (matrix buf rows n)))
    (hr : f.names.lookup `row = some (.integer r.val))
    (hc : f.names.lookup `col = some (.integer c.val))
    (hx : f.memory.cell (globalCell buf (r.val*n+c.val)) = fp x) :
    Expr.eval f (.index nm rc) = .ok (.float .fp32 (some x)) :=
  load f nm rc _ _ _ _ hf hn (sub2 r c f _ (ident _ _ _ hr) (ident _ _ _ hc)) (select r c buf) hx

private theorem readSlot (f : Expr.Frame) (nm : Lean.Name) (a : Addr) (x : ℝ)
    (hf : f.floats = some (.real .triv)) (hn : f.names.lookup nm = some (.region (slot a)))
    (hx : f.memory.cell a = fp x) :
    Expr.eval f (.index nm zero) = .ok (.float .fp32 (some x)) :=
  load f nm zero _ _ _ _ hf hn (sub0 f) (slot_select a) hx

theorem max_step (x m : ℝ) (hx : s.cell (globalCell "X" (r.val*n+c.val)) = fp x)
    (hm : s.cell (localCell r.val "peak") = fp m) :
    iter r mask [findMax] s c = .ok (s.putCell (localCell r.val "peak") (fp (max m x))) := by
  let f := frame r c mask s
  have val : Expr.eval f (.call `T.max [.pos (.index `peak zero), .pos (.index `X rc)]) =
      .ok (.float .fp32 (some (max m x))) := by
    rw [Expr.eval, readSlot f `peak (localCell r.val "peak") m rfl rfl hm,
        input r c f `X "X" x rfl rfl rfl rfl hx]
    simp only [Bind.bind, Except.bind]
    change Except.ok (Expr.Scalar.float .fp32 (if (Expr.Floats.real .triv).lt (some m) (some x) == Bool.true
      then some x else some m)) = _
    have lt : (Expr.Floats.real .triv).lt (some m) (some x) = decide (m < x) := by
      change decide ((m : WithBot ℝ) < (x : WithBot ℝ)) = _
      simp
    rw [lt]
    rcases lt_or_ge m x with h | h
    · simp [h, max_eq_right h.le]
    · simp [not_lt.mpr h, max_eq_left h]
  have hs := store f `peak zero (slot (localCell r.val "peak")) _ _ _ _ _ rfl
    rfl (sub0 f) (slot_select _) val
  dsimp only [f] at hs
  unfold iter findMax
  simp only [List.foldlM_cons, List.foldlM_nil, hs, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

theorem seed_step (x : ℝ) (hx : s.cell (globalCell "X" (r.val*n+0)) = fp x) :
    iter r mask [seed] s c = .ok (s.putCell (localCell r.val "peak") (fp x)) := by
  let f := frame r c mask s
  let i : Fin n := ⟨0,Nat.zero_lt_of_lt c.isLt⟩
  have val := load f `X _ (matrix "X" rows n) _ _ x rfl rfl
    (sub2 r i f (.integer 0) (ident _ _ _ rfl) (literal f)) (select r i "X") hx
  have hs := store f `peak zero (slot (localCell r.val "peak")) _ _ _ _ _ rfl
    rfl (sub0 f) (slot_select _) val
  dsimp only [f] at hs
  unfold iter seed
  simp only [List.foldlM_cons, List.foldlM_nil, hs, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem decimal (f : Expr.Frame) (hf : f.floats = some (.real .triv)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hf, Bind.bind, Except.bind]
  change Except.ok (Expr.Scalar.float .real (some (0.0 : ℝ))) = _
  norm_num

theorem reset_step :
    iter r mask [reset] s c = .ok (s.putCell (localCell r.val "total") (fp 0)) := by
  let f := frame r c mask s
  have hs := store f `total zero (slot (localCell r.val "total")) _ _ _ _ _ rfl
    rfl (sub0 f) (slot_select _) (decimal f rfl)
  dsimp only [f] at hs
  unfold iter reset
  simp only [List.foldlM_cons, List.foldlM_nil, hs, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem simulate {α β : Type}
    (step : DistState → α → Except String DistState)
    (next : β → α → β) (P : β → DistState → Prop)
    (ok : ∀ b u i, P b u → ∃ v, step u i = .ok v ∧ P (next b i) v)
    (xs : List α) (b : β) (u : DistState) (hu : P b u) :
    ∃ v, xs.foldlM step u = .ok v ∧ P (xs.foldl next b) v := by
  induction xs generalizing b u with
  | nil => exact ⟨u,rfl,hu⟩
  | cons a as ih =>
    obtain ⟨t,ht,post⟩ := ok b u a hu
    obtain ⟨v,hv,hp⟩ := ih _ _ post
    exact ⟨v, by rw [List.foldlM_cons,ht]; exact hv, hp⟩

structure Inputs (r : Fin rows) (xs ms : Fin n → ℝ) (s : DistState) : Prop where
  data : ∀ i : Fin n, s.cell (globalCell "X" (r.val*n+i.val)) = fp (xs i)
  biases : ∀ i : Fin n, s.cell (globalCell "Mask" (r.val*n+i.val)) = fp (ms i)
  scale : s.cell (globalCell "Log2e" 0) = fp (1 / Real.log 2)

theorem Inputs.write {xs ms : Fin n → ℝ} {u : DistState} {r : Fin rows}
    (h : Inputs r xs ms u) (a : Addr) (x : ℝ)
    (disj : ∀ nm, nm ∈ ["X","Mask","Log2e"] → ∀ j, globalCell nm j ≠ a) :
    Inputs r xs ms (u.putCell a (fp x)) :=
  ⟨fun i => (u.cell_putCell_ne (disj "X" (by simp) _) _).trans (h.data i),
   fun i => (u.cell_putCell_ne (disj "Mask" (by simp) _) _).trans (h.biases i),
   (u.cell_putCell_ne (disj "Log2e" (by simp) _) _).trans h.scale⟩

private def bind (f : Expr.Frame) (nm : Lean.Name) (x : ℝ) : Expr.Frame :=
  {f with names := (nm, .float .fp32 (some x)) :: f.names}

open private Expr.unary Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem term_eval (f : Expr.Frame) (z inc : Lean.Name) (x m b : ℝ)
    (hf : f.floats = some (.real .triv))
    (hz : f.names.lookup z = some (.float .fp32 (some (x-m))))
    (hi : f.names.lookup inc = some (.float .fp32 (some b)))
    (hl : f.names.lookup `Log2e = some (.region (slot (globalCell "Log2e" 0))))
    (he : f.memory.cell (globalCell "Log2e" 0) = fp (1 / Real.log 2)) :
    Expr.eval f (term z inc) = .ok (.float .fp32 (some (softWeight x m b))) := by
  have add : Expr.eval f (.binary .add (.ident z) (.ident inc)) =
      .ok (.float .fp32 (some (x-m+b))) := by
    rw [Expr.eval, ident _ _ _ hz, ident _ _ _ hi] <;> try (intro h; cases h)
    simp only [Bind.bind, Except.bind, hf]
    with_unfolding_all rfl
  have mul : Expr.eval f (.binary .mul (.binary .add (.ident z) (.ident inc)) (.index `Log2e zero)) =
      .ok (.float .fp32 (some ((x-m+b) * (1 / Real.log 2)))) := by
    rw [Expr.eval, add, readSlot f _ _ _ hf hl he] <;> try (intro h; cases h)
    simp only [Bind.bind, Except.bind, hf]
    with_unfolding_all rfl
  unfold term
  rw [Expr.eval, mul]
  simp only [Expr.unary, Expr.floats, Bind.bind, Except.bind, hf, Pure.pure, Except.pure]
  unfold softWeight pow2
  rw [mul_comm (Real.log 2)]
  with_unfolding_all rfl

private theorem center_eval (x m : ℝ) (hx : s.cell (globalCell "X" (r.val*n+c.val)) = fp x)
    (hm : s.cell (localCell r.val "peak") = fp m) :
    Expr.eval (frame r c mask s) (.binary .sub (.index `X rc) (.index `peak zero)) =
      .ok (.float .fp32 (some (x-m))) := by
  rw [Expr.eval, input r c (frame r c mask s) `X "X" x rfl rfl rfl rfl hx,
    readSlot (frame r c mask s) `peak (localCell r.val "peak") m rfl rfl hm] <;> try (intro h; cases h)
  with_unfolding_all rfl

def accumulate := [center `z, masking `inc, addWeight]
def emit := [center `z2, masking `inc2, normalize]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
theorem sum_step (x b m d : ℝ)
    (hx : s.cell (globalCell "X" (r.val*n+c.val)) = fp x)
    (hb : s.cell (globalCell "Mask" (r.val*n+c.val)) = fp b)
    (he : s.cell (globalCell "Log2e" 0) = fp (1 / Real.log 2))
    (hm : s.cell (localCell r.val "peak") = fp m)
    (hd : s.cell (localCell r.val "total") = fp d) :
    iter r mask accumulate s c =
      .ok (s.putCell (localCell r.val "total") (fp (d + softWeight x m (if mask then b else 0)))) := by
  let f := frame r c mask s
  let g := bind f `z (x-m)
  let l := bind g `inc (if mask then b else 0)
  have hz : Expr.step f (center `z) = .ok g := by
    unfold center f
    rw [Expr.step, center_eval r c mask s x m hx hm]
    with_unfolding_all rfl
  have hi : Expr.step g (masking `inc) = .ok l := by
    have hg := input r c g `Mask "Mask" b rfl rfl rfl rfl hb
    have hmask := ident g `Masked (.boolean mask) rfl
    unfold masking
    rw [Expr.step, Expr.eval, hmask]
    cases mask
    · change (do let v ← Expr.eval g (.decimal "0.0"); Expr.assign g (.variable `inc) v) = _
      rw [decimal g rfl]
      with_unfolding_all rfl
    · change (do let v ← Expr.eval g (.index `Mask rc); Expr.assign g (.variable `inc) v) = _
      rw [hg]
      with_unfolding_all rfl
  have hv : Expr.eval l (.binary .add (.index `total zero) (term `z `inc)) =
      .ok (.float .fp32 (some (d + softWeight x m (if mask then b else 0)))) := by
    rw [Expr.eval, term_eval l `z `inc x m (if mask then b else 0) rfl rfl rfl rfl he,
      readSlot l `total (localCell r.val "total") d rfl rfl hd] <;> try (intro h; cases h)
    with_unfolding_all rfl
  have hs := store l `total zero (slot (localCell r.val "total")) _ _ _ _ _ rfl
    rfl (sub0 l) (slot_select _) hv
  dsimp only [f] at hz
  simp only [iter, accumulate, addWeight, List.foldlM_cons, List.foldlM_nil, hz, hi, hs,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
theorem out_step (x b m d : ℝ)
    (hx : s.cell (globalCell "X" (r.val*n+c.val)) = fp x)
    (hb : s.cell (globalCell "Mask" (r.val*n+c.val)) = fp b)
    (he : s.cell (globalCell "Log2e" 0) = fp (1 / Real.log 2))
    (hm : s.cell (localCell r.val "peak") = fp m)
    (hd : s.cell (localCell r.val "total") = fp d) :
    iter r mask emit s c =
      .ok (s.putCell (globalCell "Out" (r.val*n+c.val)) (fp (softWeight x m (if mask then b else 0) / d))) := by
  let f := frame r c mask s
  let g := bind f `z2 (x-m)
  let l := bind g `inc2 (if mask then b else 0)
  have hz : Expr.step f (center `z2) = .ok g := by
    unfold center f
    rw [Expr.step, center_eval r c mask s x m hx hm]
    with_unfolding_all rfl
  have hi : Expr.step g (masking `inc2) = .ok l := by
    have hg := input r c g `Mask "Mask" b rfl rfl rfl rfl hb
    have hmask := ident g `Masked (.boolean mask) rfl
    unfold masking
    rw [Expr.step, Expr.eval, hmask]
    cases mask
    · change (do let v ← Expr.eval g (.decimal "0.0"); Expr.assign g (.variable `inc2) v) = _
      rw [decimal g rfl]
      with_unfolding_all rfl
    · change (do let v ← Expr.eval g (.index `Mask rc); Expr.assign g (.variable `inc2) v) = _
      rw [hg]
      with_unfolding_all rfl
  have hv : Expr.eval l (.binary .div (term `z2 `inc2) (.index `total zero)) =
      .ok (.float .fp32 (some (softWeight x m (if mask then b else 0) / d))) := by
    rw [Expr.eval, term_eval l `z2 `inc2 x m (if mask then b else 0) rfl rfl rfl rfl he,
      readSlot l `total (localCell r.val "total") d rfl rfl hd] <;> try (intro h; cases h)
    with_unfolding_all rfl
  have hs := store l `Out rc (matrix "Out" rows n) _ _ _ _ _ rfl rfl
    (sub2 r c l _ (ident l `row (.integer r.val) rfl) (ident l `col (.integer c.val) rfl))
    (select r c "Out") hv
  dsimp only [f] at hz
  simp only [iter, emit, normalize, List.foldlM_cons, List.foldlM_nil, hz, hi, hs,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

/-- All three loops use the same memory. A later output store preserves the
earlier columns, with no restriction on the old contents of the output. -/
theorem row (xs ms : Fin n → ℝ) (h : Inputs r xs ms s) :
    row_softmaxProgram.fastMath = some Bool.false ∧
    ∃ t, execute row_softmaxProgram r c mask s = .ok t ∧
      ∀ j : Fin n, t.cell (globalCell "Out" (r.val*n+j.val)) =
        fp (runSoftmax xs (if mask then some ms else none) j) := by
  let cols := List.finRange n
  let i : Fin n := ⟨0,Nat.zero_lt_of_lt c.isLt⟩
  let peak := cols.foldl (fun m j => max m (xs j)) (xs i)
  let w := fun j => softWeight (xs j) peak (if mask then ms j else 0)
  let den := cols.foldl (fun a j => a + w j) 0
  let P := fun (m : ℝ) (u : DistState) =>
    Inputs r xs ms u ∧ u.cell (localCell r.val "peak") = fp m
  let Q := fun (d : ℝ) (u : DistState) => P peak u ∧ u.cell (localCell r.val "total") = fp d
  let R := fun (done : Fin n → Prop) (u : DistState) =>
    Q den u ∧ ∀ j, done j → u.cell (globalCell "Out" (r.val*n+j.val)) = fp (w j / den)
  have start := seed_step r c mask s (xs i) (h.data i)
  have first : P (xs i) (s.putCell (localCell r.val "peak") (fp (xs i))) :=
    ⟨h.write _ _ (by simp [globalCell, localCell]), by simp⟩
  obtain ⟨u, hu, pu⟩ := simulate (iter r mask [findMax]) (fun m j => max m (xs j)) P
    (by
      intro m u j pre
      refine ⟨_, max_step r j mask u (xs j) m (pre.1.data j) pre.2, ?_⟩
      exact ⟨pre.1.write _ _ (by simp [globalCell, localCell]), by simp⟩)
    cols _ _ first
  have init : Q 0 (u.putCell (localCell r.val "total") (fp 0)) :=
    ⟨⟨pu.1.write _ _ (by simp [globalCell, localCell]),
       (u.cell_putCell_ne (by simp [localCell]) _).trans pu.2⟩, by simp⟩
  obtain ⟨v, hv, qv⟩ := simulate (iter r mask accumulate) (fun d j => d + w j) Q
    (by
      intro d u j pre
      refine ⟨_, sum_step r j mask u (xs j) (ms j) peak d (pre.1.1.data j)
        (pre.1.1.biases j) pre.1.1.scale pre.1.2 pre.2, ?_⟩
      exact ⟨⟨pre.1.1.write _ _ (by simp [globalCell, localCell]),
        (u.cell_putCell_ne (by simp [localCell]) _).trans pre.1.2⟩, by simp [w]⟩)
    cols _ _ init
  obtain ⟨t, ht, post⟩ := simulate (iter r mask emit) (fun done j i => i = j ∨ done i) R
    (by
      intro done u j pre
      obtain ⟨⟨⟨input, hm⟩,hd⟩, out⟩ := pre
      refine ⟨_, out_step r j mask u (xs j) (ms j) peak den (input.data j)
        (input.biases j) input.scale hm hd, ?_⟩
      refine ⟨⟨⟨input.write _ _ ?_, (u.cell_putCell_ne (by simp [globalCell, localCell]) _).trans hm⟩,
        (u.cell_putCell_ne (by simp [globalCell, localCell]) _).trans hd⟩, ?_⟩
      · intro nm hn k
        simp at hn
        rcases hn with rfl | rfl | rfl <;> simp [globalCell]
      · intro i hi
        by_cases e : i = j
        · subst i; exact DistState.cell_putCell _ _ _
        · refine (u.cell_putCell_ne ?_ _).trans (out i (hi.resolve_left e))
          intro eq
          exact e (Fin.ext (Nat.add_left_cancel (congrArg Addr.offset eq))))
    cols (fun _ => False) v ⟨qv, by simp⟩
  refine ⟨by kernel_rfl, t, ?_, ?_⟩
  · unfold execute
    rw [source]
    simp only [Bind.bind, Except.bind]
    change (do
      let start ← iter r mask [seed] s c
      let u ← cols.foldlM (iter r mask [findMax]) start
      let z ← iter r mask [reset] u c
      let v ← cols.foldlM (iter r mask accumulate) z
      let t ← cols.foldlM (iter r mask emit) v
      pure t) = .ok t
    simp only [start, hu, reset_step, hv, ht, Bind.bind, Except.bind, Pure.pure, Except.pure]
  · intro j
    have mem (l : List (Fin n)) (p : Fin n → Prop) :
        l.foldl (fun done j i => i = j ∨ done i) p j ↔ j ∈ l ∨ p j := by
      induction l generalizing p with
      | nil => simp
      | cons a l ih => simp only [List.foldl_cons, ih, List.mem_cons]; tauto
    have hj := post.2 j ((mem cols _).mpr (.inl (by simp [cols])))
    cases mask <;> simpa [runSoftmax, bias, w, peak, den, cols, i] using hj

/-- At an arbitrary row of nonzero width, both mask specializations return
the restated real output in every physical column. -/
theorem outputs (xs ms : Fin n → ℝ) (h : Inputs r xs ms s) :
    ∃ t, execute row_softmaxProgram r c mask s = .ok t ∧
      ∀ j : Fin n, t.cell (globalCell "Out" (r.val*n+j.val)) =
        fp (if mask then Bindings.softmax xs ms j else Real.exp (xs j) / ∑ i, Real.exp (xs i)) := by
  obtain ⟨_, t, ht, out⟩ := row r c mask s xs ms h
  refine ⟨t, ht, fun j => ?_⟩
  rw [out]
  cases mask
  · exact congrArg fp (Bindings.softmax_output xs ms j).2
  · exact congrArg fp (Bindings.softmax_output xs ms j).1

/-- Two different inputs and additive masks cancel. Both stores replace
the negative sentinel in the shared output allocation. -/
def exampleState : DistState where
  numRanks := 1
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell a :=
    if a.region = "X" then fp a.offset
    else if a.region = "Mask" then fp (-(a.offset : ℝ))
    else if a.region = "Log2e" then fp (1 / Real.log 2)
    else fp (-7)

theorem masked_pair :
    (∀ j : Fin 2, exampleState.cell (globalCell "Out" j.val) = fp (-7)) ∧
      ∃ t, execute row_softmaxProgram (0 : Fin 1) (0 : Fin 2) Bool.true exampleState = .ok t ∧
        ∀ j : Fin 2, t.cell (globalCell "Out" j.val) = fp (1/2) := by
  let x := fun j : Fin 2 => (j.val : ℝ)
  let m := fun j : Fin 2 => -x j
  have h : Inputs (0 : Fin 1) x m exampleState := by
    constructor <;> simp [exampleState, globalCell, x, m]
  obtain ⟨t, ht, out⟩ := outputs _ (0 : Fin 2) Bool.true _ x m h
  refine ⟨fun _ => rfl, t, ht, fun j => ?_⟩
  specialize out j
  norm_num [Bindings.softmax, x, m, Fin.sum_univ_two] at out
  exact out

#axiomsClean masked_pair
#axiomsClean outputs
#print_trust_assumptions outputs
end
end VeriTile.Bench.TileLang.Examples.Families.Softmax
