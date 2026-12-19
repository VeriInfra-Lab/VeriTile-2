import bench.tilelang.examples.families.SoftmaxExecution

/-! C2. Execute one row of the quoted rotary loop, given decoded launch
metadata. The two reads precede either write, including for aliased views. -/
namespace VeriTile.Bench.TileLang.Examples.Families.RotaryExec
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton Softmax
open private Softmax.ident Softmax.load Softmax.store
  from bench.tilelang.examples.families.SoftmaxExecution
noncomputable section
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

structure Geometry where
  first : Nat
  row : Nat
  shift : Nat
  tokens : Nat
  heads : Nat
  head : Fin heads
  width : Nat
  half : Nat
  rows : Nat
  token : first + row < tokens
  fits : 2 * half ≤ width
  tokenBound : tokens < 2^31
  headBound : heads < 2^31
  widthBound : width < 2^31
  rowBound : rows < 2^31
  posBound : row + shift < 2^31

variable (g : Geometry) (ip il cj : Bool)

def pos := g.row + g.shift
def off := (g.first+g.row)*(g.heads*g.width)+g.head.val*g.width
def cell (name : String) (j : Nat) := globalCell name (off g + j)
def tensor (name : String) : Expr.Region :=
  {base := globalCell name 0, axes := [⟨g.tokens,g.heads*g.width⟩,⟨g.heads,g.width⟩,⟨g.width,1⟩],
   dtype := .fp32}

def cond (p x y : Value) : Value := .call `T.if_then_else [.pos p,.pos x,.pos y]
def twice := Value.binary .mul (.integer 2) (.ident `k)
def lhs := cond (.ident `Interleaved) twice (.ident `k)
def rhs := cond (.ident `Interleaved) (.binary .add twice (.integer 1))
  (.binary .add (.ident `k) (.ident `Half))
def coords (column : Lean.Name) : List Index :=
  [.atIndex (.binary .add (.ident `first) (.ident `row)), .atIndex (.ident `head),
   .atIndex (.ident column)]
def index := Value.binary .add (.ident `row) (.ident `shift)
def coeff (name : Lean.Name) (fallback : String) :=
  cond (.binary .lt index (.ident `Rows))
    (.index name [.atIndex index,.atIndex (.ident `k)]) (.decimal fallback)
def sign := cond (.ident `Conjugate) (.neg (.ident `sn)) (.ident `sn)
def prod (x y : Lean.Name) := Value.binary .mul (.ident x) (.ident y)
def leftVal := Value.binary .sub (prod `a `co) (prod `b `signed)
def rightVal := Value.binary .add (prod `a `signed) (prod `b `co)
def body : List Statement :=
  [.assign (.variable `left) lhs, .assign (.variable `right) rhs,
   .assign (.variable `a) (.index `X (coords `left)), .assign (.variable `b) (.index `X (coords `right)),
   .assign (.variable `co) (coeff `Cos "1.0"), .assign (.variable `sn) (coeff `Sin "0.0"),
   .assign (.variable `signed) sign,
   .assign (.index `Out (coords `left)) leftVal, .assign (.index `Out (coords `right)) rightVal]

def code (p : Program) : Except String (List Statement) := do
  let parts ← Alloc.parts p
  let [.pos (.ident `B), .pos (.ident `Heads), .keyword `threads (.integer 1)] := parts.grid
    | throw "expected one thread per batch and head"
  let [`batch, `head] := parts.binders | throw "expected two binders"
  let [.assign (.variable `first) _, .assign (.variable `stop) _, .assign (.variable `shift) _,
       .loop [`row] `T.Serial [.pos (.binary .sub (.ident `stop) (.ident `first))]
         [.loop [`k] `T.Serial [.pos (.ident `Half)] steps]] := parts.body
    | throw "expected the two serial rotary loops"
  return steps

theorem source : code rotaryProgram = .ok body := by kernel_rfl

def inputName := if ip then "Out" else "X"
def start (s : DistState) (k : Nat) : Expr.Frame :=
  { memory := s
    names := [(`first, .integer g.first), (`row, .integer g.row), (`shift, .integer g.shift),
      (`head, .integer g.head.val), (`Half, .integer g.half), (`Rows, .integer g.rows),
      (`k, .integer k), (`Interleaved, .boolean il), (`Conjugate, .boolean cj),
      (`X, .region (tensor g (inputName ip))), (`Out, .region (tensor g "Out")),
      (`Cos, .region (matrix "Cos" g.rows g.half)), (`Sin, .region (matrix "Sin" g.rows g.half))]
    floats := some (.real .triv) }

def iteration (steps : List Statement) (s : DistState) (k : Nat) : Except String DistState := do
  return (← steps.foldlM Expr.step (start g ip il cj s k)).memory

def run (p : Program) (s : DistState) : Except String DistState := do
  let steps ← code p
  (List.range g.half).foldlM (iteration g ip il cj steps) s

private theorem select3 (name : String) (j : Nat) (hj : j < g.width) :
    (tensor g name).select [.point (g.first+g.row : Nat), .point g.head.val, .point j] =
      .ok (point (cell g name j)) := by
  have ht : (0 : Int) ≤ g.first + g.row ∧ (g.first : Int) + g.row < g.tokens := by have := g.token; omega
  have hh := Int.ofNat_lt.mpr g.head.isLt
  have hw := Int.ofNat_lt.mpr hj
  simp [tensor, point, cell, globalCell, off, Expr.Region.select, ht.1, ht.2, hh, hw]
  rfl

open private Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem checked (i : Nat) (hi : i < 2^31) :
    Expr.int32 i = .ok (.integer i) := by
  simp [Expr.int32, show i < 2147483648 by omega]
  rfl

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem binary (f : Expr.Frame) (a b : Value) (x y : Expr.Scalar) (op : Binary)
    (ha : Expr.eval f a = .ok x) (hb : Expr.eval f b = .ok y)
    (h1 : op ≠ .and) (h2 : op ≠ .or) :
    Expr.eval f (.binary op a b) = Expr.binary f.floats op x y := by
  rw [Expr.eval, ha, hb] <;> first | rfl | assumption

open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem add (f : Expr.Frame) (a b : Value) (i j : Nat)
    (ha : Expr.eval f a = .ok (.integer i)) (hb : Expr.eval f b = .ok (.integer j))
    (h : i+j < 2^31) :
    Expr.eval f (.binary .add a b) = .ok (.integer (i+j : Nat)) := by
  rw [binary _ _ _ _ _ _ ha hb (by intro he; cases he) (by intro he; cases he)]
  refine Eq.trans (b := Expr.int32 ((i:Int) + (j:Int))) ?_ ?_
  · simp only [Expr.binary, Expr.intOf, Expr.signed, Bool.false_or, Bool.false_eq_true, if_false, Expr.int32]
  · rw [← Nat.cast_add]
    exact checked _ h

open private Expr.binary Expr.intOf Expr.signed Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem timesTwo (f : Expr.Frame) (k : Nat)
    (hk : f.names.lookup `k = some (.integer k)) (h : 2*k < 2^31) :
    Expr.eval f twice = .ok (.integer (2*k : Nat)) := by
  have two : Expr.eval f (.integer 2) = .ok (.integer 2) := by rw [Expr.eval]; rfl
  unfold twice
  rw [binary _ _ _ _ _ _ two (Softmax.ident _ _ _ hk) (by intro he; cases he) (by intro he; cases he)]
  refine Eq.trans (b := Expr.int32 (2 * (k:Int))) ?_ ?_
  · simp only [Expr.binary, Expr.intOf, Expr.signed, Bool.false_or, Bool.false_eq_true, if_false, Expr.int32]
  · have eq : ((2*k : Nat) : Int) = 2*(k:Int) := by omega
    rw [← eq]
    exact checked _ h

def push (f : Expr.Frame) (n : Lean.Name) (v : Expr.Scalar) : Expr.Frame :=
  {f with names := (n,v) :: f.names}

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem save (f : Expr.Frame) (n : Lean.Name) (v : Value) (x : Expr.Scalar)
    (he : Expr.eval f v = .ok x) (hn : f.names.lookup n = none) (hf : f.fixed = [])
    (hx : (match x with | .region _ | .float .real _ => Bool.false | _ => Bool.true) = Bool.true) :
    Expr.step f (.assign (.variable n) v) = .ok (push f n x) := by
  rw [Expr.step, he]
  cases x with
  | «float» d v => cases d <;> first | contradiction | (simp [Expr.assign, hf, hn, push]; rfl)
  | _ => first | contradiction | (simp [Expr.assign, hf, hn, push]; rfl)

private theorem choose (f : Expr.Frame) (p x y : Value) (b : Bool)
    (h : Expr.eval f p = .ok (.boolean b)) :
    Expr.eval f (cond p x y) = Expr.eval f (if b then x else y) := by
  unfold cond
  rw [Expr.eval, h]
  cases b <;> rfl

private theorem indices (f : Expr.Frame) (k : Nat)
    (hi : f.names.lookup `Interleaved = some (.boolean il))
    (hk : f.names.lookup `k = some (.integer k))
    (hh : f.names.lookup `Half = some (.integer g.half)) (h : k < g.half) :
    Expr.eval f lhs = .ok (.integer (left il k)) ∧
    Expr.eval f rhs = .ok (.integer (right il g.half k)) := by
  have hb := lt_of_le_of_lt g.fits g.widthBound
  have twiceOk := timesTwo f k hk (by omega)
  have hk' := Softmax.ident _ _ _ hk
  have one : Expr.eval f (.integer 1) = .ok (.integer (1:Nat)) := by rw [Expr.eval]; rfl
  unfold lhs rhs
  rw [choose _ _ _ _ _ (Softmax.ident _ _ _ hi), choose _ _ _ _ _ (Softmax.ident _ _ _ hi)]
  cases il
  · exact ⟨hk', add _ _ _ _ _ hk' (Softmax.ident _ _ _ hh) (by omega)⟩
  · exact ⟨twiceOk, add _ _ _ _ _ twiceOk one (by omega)⟩

open private Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem sub3 (f : Expr.Frame) (nm : Lean.Name) (j : Nat)
    (hfirst : f.names.lookup `first = some (.integer g.first))
    (hr : f.names.lookup `row = some (.integer g.row))
    (hh : f.names.lookup `head = some (.integer g.head.val))
    (hj : f.names.lookup nm = some (.integer j)) :
    Expr.subscripts f (coords nm) =
      .ok [.point (g.first+g.row : Nat),.point g.head.val,.point j] := by
  have tok := add _ _ _ _ _ (Softmax.ident _ _ _ hfirst) (Softmax.ident _ _ _ hr) (g.token.trans g.tokenBound)
  simp only [coords, Expr.subscripts, tok, Softmax.ident _ _ _ hh, Softmax.ident _ _ _ hj, Bind.bind, Except.bind]
  rfl

private theorem readInput (f : Expr.Frame) (nm : Lean.Name) (j : Nat) (x : ℝ)
    (hf : f.floats = some (.real .triv))
    (ht : f.names.lookup `X = some (.region (tensor g (inputName ip))))
    (hfirst : f.names.lookup `first = some (.integer g.first))
    (hr : f.names.lookup `row = some (.integer g.row))
    (hh : f.names.lookup `head = some (.integer g.head.val))
    (hj : f.names.lookup nm = some (.integer j)) (h : j < g.width)
    (hx : f.memory.cell (cell g (inputName ip) j) = fp x) :
    Expr.eval f (.index `X (coords nm)) = .ok (.float .fp32 (some x)) :=
  Softmax.load f _ _ _ _ _ _ hf ht (sub3 g f nm j hfirst hr hh hj) (select3 g _ _ h) hx

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem literal (f : Expr.Frame) (hf : f.floats = some (.real .triv)) (one : Bool) :
    Expr.eval f (.decimal (if one then "1.0" else "0.0")) =
    .ok (.float .real (some (if one then 1 else 0))) := by
  cases one
  · rw [Expr.eval]
    simp only [Expr.floats, hf, Bind.bind, Except.bind]
    change Except.ok (Expr.Scalar.float .real (some (0.0 : ℝ))) = _
    norm_num
  · rw [Expr.eval]
    simp only [Expr.floats, hf, Bind.bind, Except.bind]
    change Except.ok (Expr.Scalar.float .real (some (1.0 : ℝ))) = _
    norm_num

def factor (one : Bool) (tab : Nat → Nat → ℝ) (k : Nat) :=
  if pos g < g.rows then tab (pos g) k else if one then 1 else 0

open private Expr.integer Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem readCoeff (f : Expr.Frame) (nm dest : Lean.Name) (buf : String)
    (one : Bool) (tab : Nat → Nat → ℝ) (k : Nat) (hk : k < g.half)
    (hf : f.floats = some (.real .triv)) (fixed : f.fixed = [])
    (fresh : f.names.lookup dest = none)
    (ht : f.names.lookup nm = some (.region (matrix buf g.rows g.half)))
    (hr : f.names.lookup `row = some (.integer g.row))
    (hs : f.names.lookup `shift = some (.integer g.shift))
    (hc : f.names.lookup `Rows = some (.integer g.rows))
    (hi : f.names.lookup `k = some (.integer k))
    (mem : pos g < g.rows → f.memory.cell (globalCell buf (pos g*g.half+k)) = fp (tab (pos g) k)) :
    Expr.step f (.assign (.variable dest) (coeff nm (if one then "1.0" else "0.0"))) =
      .ok (push f dest (.float .fp32 (some (factor g one tab k)))) := by
  have hj : Expr.eval f index = .ok (.integer (pos g)) :=
    add _ _ _ _ _ (Softmax.ident _ _ _ hr) (Softmax.ident _ _ _ hs) g.posBound
  have pred : Expr.eval f (.binary .lt index (.ident `Rows)) =
      .ok (.boolean (decide (pos g < g.rows))) := by
    rw [Expr.eval, hj, Softmax.ident _ _ _ hc] <;> try (intro h; cases h)
    change Except.ok (Expr.Scalar.boolean (decide ((pos g : Int) < g.rows))) = _
    simp
  have branch := choose f _ (.index nm [.atIndex index,.atIndex (.ident `k)])
    (.decimal (if one then "1.0" else "0.0")) _ pred
  unfold coeff factor
  by_cases hp : pos g < g.rows
  · simp only [hp, decide_true, if_true] at branch ⊢
    have subs : Expr.subscripts f [.atIndex index,.atIndex (.ident `k)] =
        .ok [.point (pos g), .point k] := by
      simp only [Expr.subscripts, hj, Softmax.ident _ _ _ hi, Bind.bind, Except.bind]
      rfl
    exact save _ _ _ _ (branch.trans (Softmax.load _ _ _ _ _ _ _ hf ht subs
      (Softmax.select ⟨_,hp⟩ ⟨_,hk⟩ buf) (mem hp))) fresh fixed rfl
  · simp only [hp, decide_false, Bool.false_eq_true, if_false] at branch ⊢
    rw [Expr.step, branch, literal f hf one]
    simp [Expr.assign, fixed, fresh, push]
    with_unfolding_all rfl

private theorem evalSign (f : Expr.Frame) (v : ℝ)
    (hc : f.names.lookup `Conjugate = some (.boolean cj))
    (hs : f.names.lookup `sn = some (.float .fp32 (some v))) :
    Expr.eval f sign = .ok (.float .fp32 (some (if cj then -v else v))) := by
  unfold sign
  rw [choose _ _ _ _ _ (Softmax.ident _ _ _ hc)]
  cases cj
  · exact Softmax.ident _ _ _ hs
  · change Expr.eval f (.neg (.ident `sn)) = _
    rw [Expr.eval, Softmax.ident _ _ _ hs]
    · rfl
    · simp

private theorem mul (f : Expr.Frame) (a b : Lean.Name) (x y : ℝ)
    (hf : f.floats = some (.real .triv))
    (ha : f.names.lookup a = some (.float .fp32 (some x)))
    (hb : f.names.lookup b = some (.float .fp32 (some y))) :
    Expr.eval f (prod a b) = .ok (.float .fp32 (some (x*y))) := by
  unfold prod
  rw [Expr.eval, Softmax.ident _ _ _ ha, Softmax.ident _ _ _ hb] <;> try (intro h; cases h)
  simp only [Bind.bind, Except.bind, hf]
  with_unfolding_all rfl

def writes (k : Nat) (v : ℝ × ℝ) (s : DistState) :=
  (s.putCell (cell g "Out" (left il k)) (fp v.1)).putCell
    (cell g "Out" (right il g.half k)) (fp v.2)

private theorem left_eval (f : Expr.Frame) (a b co si : ℝ)
    (hf : f.floats = some (.real .triv))
    (ha : f.names.lookup `a = some (.float .fp32 (some a)))
    (hb : f.names.lookup `b = some (.float .fp32 (some b)))
    (hco : f.names.lookup `co = some (.float .fp32 (some co)))
    (hsi : f.names.lookup `signed = some (.float .fp32 (some si))) :
    Expr.eval f leftVal = .ok (.float .fp32 (some (a*co-b*si))) := by
  unfold leftVal
  rw [binary _ _ _ _ _ _ (mul f `a `co a co hf ha hco)
    (mul f `b `signed b si hf hb hsi) (by intro h; cases h) (by intro h; cases h), hf]
  with_unfolding_all rfl

private theorem right_eval (f : Expr.Frame) (a b co si : ℝ)
    (hf : f.floats = some (.real .triv))
    (ha : f.names.lookup `a = some (.float .fp32 (some a)))
    (hb : f.names.lookup `b = some (.float .fp32 (some b)))
    (hco : f.names.lookup `co = some (.float .fp32 (some co)))
    (hsi : f.names.lookup `signed = some (.float .fp32 (some si))) :
    Expr.eval f rightVal = .ok (.float .fp32 (some (a*si+b*co))) := by
  unfold rightVal
  rw [binary _ _ _ _ _ _ (mul f `a `signed a si hf ha hsi)
    (mul f `b `co b co hf hb hco) (by intro h; cases h) (by intro h; cases h), hf]
  with_unfolding_all rfl

private theorem joinSteps (s : DistState) (k : Nat)
    (f₁ f₂ f₃ f₄ f₅ f₆ f₇ f₈ f₉ : Expr.Frame)
    (h₁ : Expr.step (start g ip il cj s k) (.assign (.variable `left) lhs) = .ok f₁)
    (h₂ : Expr.step f₁ (.assign (.variable `right) rhs) = .ok f₂)
    (h₃ : Expr.step f₂ (.assign (.variable `a) (.index `X (coords `left))) = .ok f₃)
    (h₄ : Expr.step f₃ (.assign (.variable `b) (.index `X (coords `right))) = .ok f₄)
    (h₅ : Expr.step f₄ (.assign (.variable `co) (coeff `Cos "1.0")) = .ok f₅)
    (h₆ : Expr.step f₅ (.assign (.variable `sn) (coeff `Sin "0.0")) = .ok f₆)
    (h₇ : Expr.step f₆ (.assign (.variable `signed) sign) = .ok f₇)
    (h₈ : Expr.step f₇ (.assign (.index `Out (coords `left)) leftVal) = .ok f₈)
    (h₉ : Expr.step f₈ (.assign (.index `Out (coords `right)) rightVal) = .ok f₉) :
    iteration g ip il cj body s k = .ok f₉.memory := by
  simp only [iteration, body, List.foldlM_cons, List.foldlM_nil, h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈,
    h₉, Bind.bind, Except.bind, Pure.pure, Except.pure]

theorem step (s : DistState) (k : Nat) (hk : k < g.half)
    (x : Nat → ℝ) (cos sin : Nat → Nat → ℝ)
    (hx : ∀ j, j < g.width → s.cell (cell g (inputName ip) j) = fp (x j))
    (hc : pos g < g.rows →
      s.cell (globalCell "Cos" (pos g*g.half+k)) = fp (cos (pos g) k))
    (hs : pos g < g.rows →
      s.cell (globalCell "Sin" (pos g*g.half+k)) = fp (sin (pos g) k)) :
    iteration g ip il cj body s k = .ok (writes g il k
      (pairValues il cj g.half g.rows (pos g) k x cos sin) s) := by
  let i := left il k
  let j := right il g.half k
  let a := x i
  let b := x j
  let co := factor g Bool.true cos k
  let sn := factor g Bool.false sin k
  let si := if cj then -sn else sn
  have bound := pair_bounds il g.half k hk
  have hi : i < g.width := lt_of_lt_of_le bound.1 g.fits
  have hj : j < g.width := lt_of_lt_of_le bound.2.1 g.fits
  let f := start g ip il cj s k
  let f₁ := push f `left (.integer i)
  let f₂ := push f₁ `right (.integer j)
  let f₃ := push f₂ `a (.float .fp32 (some a))
  let f₄ := push f₃ `b (.float .fp32 (some b))
  let f₅ := push f₄ `co (.float .fp32 (some co))
  let f₆ := push f₅ `sn (.float .fp32 (some sn))
  let f₇ := push f₆ `signed (.float .fp32 (some si))
  let f₈ := { f₇ with memory := s.putCell (cell g "Out" i) (fp (a*co-b*si)) }
  have h₁ : Expr.step f (.assign (.variable `left) lhs) = .ok f₁ :=
    save _ _ _ _ (indices g il f k rfl rfl rfl hk).1 rfl rfl rfl
  have h₂ : Expr.step f₁ (.assign (.variable `right) rhs) = .ok f₂ :=
    save _ _ _ _ (indices g il f₁ k rfl rfl rfl hk).2 rfl rfl rfl
  have h₃ : Expr.step f₂ (.assign (.variable `a) (.index `X (coords `left))) = .ok f₃ :=
    save _ _ _ _ (readInput g ip f₂ `left i a rfl rfl rfl rfl rfl rfl hi (hx i hi)) rfl rfl rfl
  have h₄ : Expr.step f₃ (.assign (.variable `b) (.index `X (coords `right))) = .ok f₄ :=
    save _ _ _ _ (readInput g ip f₃ `right j b rfl rfl rfl rfl rfl rfl hj (hx j hj)) rfl rfl rfl
  have h₅ : Expr.step f₄ (.assign (.variable `co) (coeff `Cos "1.0")) = .ok f₅ :=
    readCoeff g f₄ `Cos `co "Cos" Bool.true cos k hk rfl rfl rfl rfl rfl rfl rfl rfl hc
  have h₆ : Expr.step f₅ (.assign (.variable `sn) (coeff `Sin "0.0")) = .ok f₆ :=
    readCoeff g f₅ `Sin `sn "Sin" Bool.false sin k hk rfl rfl rfl rfl rfl rfl rfl rfl hs
  have h₇ : Expr.step f₆ (.assign (.variable `signed) sign) = .ok f₇ :=
    save _ _ _ _ (evalSign cj f₆ sn rfl rfl) rfl rfl rfl
  have lv := left_eval f₇ a b co si rfl rfl rfl rfl rfl
  have rv := right_eval f₈ a b co si rfl rfl rfl rfl rfl
  have h₈ : Expr.step f₇ (.assign (.index `Out (coords `left)) leftVal) = .ok f₈ :=
    Softmax.store f₇ `Out _ (tensor g "Out") _ _ _ _ _ rfl rfl
      (sub3 g f₇ `left i rfl rfl rfl rfl) (select3 g "Out" i hi) lv
  have h₉ := Softmax.store f₈ `Out _ (tensor g "Out") _ _ _ _ _ rfl rfl
    (sub3 g f₈ `right j rfl rfl rfl rfl) (select3 g "Out" j hj) rv
  exact joinSteps g ip il cj s k _ _ _ _ _ _ _ _ _ h₁ h₂ h₃ h₄ h₅ h₆ h₇ h₈ h₉

structure Inputs (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ) (s : DistState) : Prop where
  data : ip = Bool.false → ∀ j, j < g.width → s.cell (cell g "X" j) = fp (x j)
  output : ∀ j, j < g.width → s.cell (cell g "Out" j) = fp (entry j)
  cosines : ∀ k, k < g.half → pos g < g.rows →
    s.cell (globalCell "Cos" (pos g*g.half+k)) = fp (cos (pos g) k)
  sines : ∀ k, k < g.half → pos g < g.rows →
    s.cell (globalCell "Sin" (pos g*g.half+k)) = fp (sin (pos g) k)

private theorem preserve (s : DistState) (k : Nat) (v : ℝ × ℝ) (name : String)
    (hne : name ≠ "Out") (offset : Nat) :
    (writes g il k v s).cell (globalCell name offset) = s.cell (globalCell name offset) := by
  unfold writes
  rw [DistState.cell_putCell_ne _ (by simp [cell, globalCell, hne]),
      DistState.cell_putCell_ne _ (by simp [cell, globalCell, hne])]

theorem updated (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ)
    (s : DistState) (k : Nat) (hk : k < g.half) (h : Inputs g ip x entry cos sin s) :
    ∃ t, iteration g ip il cj body s k = .ok t ∧ Inputs g ip x
      (pairStep ip il cj g.half g.rows (pos g) k x cos sin entry) cos sin t := by
  let data := if ip then entry else x
  let v := pairValues il cj g.half g.rows (pos g) k data cos sin
  have read : ∀ j, j < g.width → s.cell (cell g (inputName ip) j) = fp (data j) := by
    cases ip
    · exact h.data rfl
    · exact h.output
  refine ⟨_, step g ip il cj s k hk data cos sin read (h.cosines k hk) (h.sines k hk), ?_⟩
  constructor
  · intro b j hj
    exact (preserve g il s k v "X" (by decide) _).trans (h.data b j hj)
  · intro j hj
    change (writes g il k v s).cell _ =
      fp (if j = left il k then v.1 else if j = right il g.half k then v.2 else entry j)
    have ne (p q : Nat) (he : p ≠ q) : cell g "Out" p ≠ cell g "Out" q := by
      intro eq
      exact he (Nat.add_left_cancel (congrArg Addr.offset eq))
    unfold writes
    split
    · subst j
      rw [DistState.cell_putCell_ne _ (ne _ _ (pair_bounds il g.half k hk).2.2.1), DistState.cell_putCell]
    · rename_i hl
      split
      · subst j; exact DistState.cell_putCell _ _ _
      · rename_i hr
        rw [DistState.cell_putCell_ne _ (ne _ _ hr),DistState.cell_putCell_ne _ (ne _ _ hl)]
        exact h.output _ hj
  · intro i hi hp
    exact (preserve g il s k v "Cos" (by decide) _).trans (h.cosines i hi hp)
  · intro i hi hp
    exact (preserve g il s k v "Sin" (by decide) _).trans (h.sines i hi hp)

theorem row (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ) (s : DistState)
    (h : Inputs g ip x entry cos sin s) :
    rotaryProgram.fastMath = some Bool.false ∧ ∃ t, run g ip il cj rotaryProgram s = .ok t ∧
      ∀ j, j < g.width → t.cell (cell g "Out" j) =
        fp (runPairs ip il cj g.half g.rows (pos g) x entry cos sin g.half j) := by
  have aux (k : Nat) (hk : k ≤ g.half) :
      ∃ t, (List.range k).foldlM (iteration g ip il cj body) s = .ok t ∧
        Inputs g ip x (runPairs ip il cj g.half g.rows (pos g) x entry cos sin k) cos sin t := by
    induction k with
    | zero => exact ⟨_,rfl,h⟩
    | succ k ih =>
      obtain ⟨u,hu,pu⟩ := ih (by omega)
      obtain ⟨v,hv,pv⟩ := updated g ip il cj x _ cos sin u k hk pu
      refine ⟨v, ?_, pv⟩
      rw [List.range_succ, List.foldlM_append, hu]
      simp only [List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind, hv, Pure.pure, Except.pure]
  obtain ⟨t,ht,post⟩ := aux g.half le_rfl
  refine ⟨by kernel_rfl, t, ?_, post.output⟩
  unfold run
  rw [source]
  exact ht

theorem outputs (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ) (s : DistState)
    (h : Inputs g ip x entry cos sin s) (aliasing : ip = Bool.true → entry = x)
    (suffix : ∀ j, 2*g.half ≤ j → entry j = x j) :
    ∃ t, run g ip il cj rotaryProgram s = .ok t ∧
      ∀ j, j < g.width → t.cell (cell g "Out" j) =
        fp (Bindings.rotation il cj g.half g.rows (pos g) x cos sin j) := by
  obtain ⟨_,t,ht,out⟩ := row g ip il cj x entry cos sin s h
  refine ⟨t, ht, fun j hj => ?_⟩
  rw [out j hj, Bindings.rotation_output _ _ _ _ _ _ _ _ _ _ aliasing suffix]

def exampleGeometry : Geometry :=
  ⟨0,0,0,1,1,0,5,2,1,by decide,by decide,by decide,by decide,by decide,by decide,by decide⟩

def exampleMemory : DistState where
  numRanks := 1
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell a := if a.region = "Out" then fp (a.offset + 1 : ℝ)
    else if a.region = "Cos" then fp 0 else fp 1

/-- Two interleaved pairs in place. The second store uses the saved
old first operand. Column four lies outside the rotated prefix. -/
theorem in_place :
    ∃ t, run exampleGeometry Bool.true Bool.true Bool.true rotaryProgram exampleMemory = .ok t ∧
      (List.range 5).map (fun j => t.cell (globalCell "Out" j)) =
        [fp 2, fp (-1), fp 4, fp (-3), fp 5] := by
  let x := fun i : Nat => (i : ℝ) + 1
  have h : Inputs exampleGeometry Bool.true x x (fun _ _ => 0) (fun _ _ => 1) exampleMemory := by
    constructor <;> simp [cell, off, globalCell, exampleGeometry, exampleMemory, x]
  obtain ⟨t, ht, vals⟩ := outputs _ _ Bool.true Bool.true _ _ _ _ _ h (fun _ => rfl) (fun _ _ => rfl)
  refine ⟨t, ht, ?_⟩
  have eq (j : Nat) (hj : j < 5) :
      t.cell (globalCell "Out" j) =
        fp (Bindings.rotation Bool.true Bool.true 2 1 0 x (fun _ _ => 0) (fun _ _ => 1) j) := by
    simpa [cell, off, pos, exampleGeometry] using vals j hj
  rw [show List.range 5 = [0,1,2,3,4] by decide]
  simp only [List.map_cons, List.map_nil, eq 0 (by decide), eq 1 (by decide), eq 2 (by decide),
    eq 3 (by decide), eq 4 (by decide)]
  norm_num [Bindings.rotation, x, pairAt, left, right, isSecond]

#axiomsClean in_place
#axiomsClean outputs
#print_trust_assumptions outputs

end
end VeriTile.Bench.TileLang.Examples.Families.RotaryExec
