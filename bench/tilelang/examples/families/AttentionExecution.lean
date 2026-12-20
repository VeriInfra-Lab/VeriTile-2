import bench.tilelang.examples.families.SoftmaxExecution

/-! C1. Execute the arithmetic at one decoded head, query row and output
coordinate. Tensor elements become scalar bindings. Only the addresses and
serial schedule below are supported. No rounding or layout claim. -/
namespace VeriTile.Bench.TileLang.Examples.Families.AttentionExec
open VeriTile.TileLang VeriTile.Dist VeriTile.Triton
noncomputable section
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

/-- Coordinates of the active key in the two 64-lane loops. -/
def isKey : Value → Bool
  | .binary .add (.binary .mul (.ident `tile) (.integer 64)) (.ident `j) => Bool.true
  | _ => Bool.false
def isQueryBlock : Value → Bool
  | .binary .floorDiv (.ident `row) (.integer 128) => Bool.true
  | _ => Bool.false
def active : Value → Bool
  | .binary .lt k (.ident `N) => isKey k
  | _ => Bool.false

/-- Scalarize a point expression. Reject an unknown operand instead of
supplying a default value. The environments below bind the same key's
K, V, KS and score, and the same query's Q and QS. -/
def projectFuel : Nat → Value → Option Value
  | 0, _ => none
  | fuel + 1, v => match v with
    | .index `Q [.atIndex (.ident `bh), .atIndex (.ident `row), .atIndex (.ident `d)] =>
      some (.ident `query)
    | .index `K [.atIndex (.ident `bh), .atIndex k, .atIndex (.ident `d)] =>
      if isKey k then some (.ident `keyVal) else none
    | .index `V [.atIndex (.ident `bh), .atIndex k, .atIndex (.ident `d)] =>
      if isKey k then some (.ident `value) else none
    | .index `QS [.atIndex (.ident `bh), .atIndex q] =>
      if isQueryBlock q then some (.ident `queryScale) else none
    | .index `KS [.atIndex (.ident `bh), .atIndex (.ident `tile)] => some (.ident `keyScale)
    | .index `dots [.atIndex (.ident `j)] => some (.ident `dot)
    | .index `acc [.atIndex (.ident `d)] => some (.ident `acc)
    | .index `partial [.atIndex (.ident `d)] => some (.ident `partial)
    | .index n [.atIndex (.integer 0)] =>
      if [`peak,`next_peak,`den,`val,`weight].contains n then some (.ident n) else none
    | .ident `alpha => some (.ident `alpha)
    | .ident `p => some (.ident `p)
    | .decimal "0.0" => some (.decimal "0.0")
    | .binary .eq (.ident `tile) (.integer 0) => some (.ident `firstBlock)
    | .binary .eq k (.integer 0) => if isKey k then some (.ident `firstKey) else none
    | .binary op x y => do return .binary op (← projectFuel fuel x) (← projectFuel fuel y)
    | .call `T.exp2 [.pos x] => do return .call `T.exp2 [.pos (← projectFuel fuel x)]
    | .call `T.max [.pos x, .pos y] => do return .call `T.max [.pos (← projectFuel fuel x), .pos (← projectFuel fuel y)]
    | .call `T.if_then_else [.pos c, .pos x, .pos y] =>
      do return .call `T.if_then_else [.pos (← projectFuel fuel c), .pos (← projectFuel fuel x), .pos (← projectFuel fuel y)]
    | _ => none

def project := projectFuel 12

structure Steps where
  dot : Value
  scale : Value
  high : Value
  alpha : Value
  rescale : Value
  prob : Value
  denom : Value
  product : Value
  merge : Value
  write : Value

/-- The projection keeps the expressions from the program. Copies, zero
initializations, guarded loop bounds and output coordinates are matched
here. A change to any of those must pass the source equality again. -/
def extract (p : Program) : Option Steps := do
  let parts ← (Alloc.parts p).toOption
  let [.pos (.ident `N), .pos (.ident `BH), .keyword `threads (.integer 1)] := parts.grid | none
  let [`row,`bh] := parts.binders | none
  let [.assign (.variable `peak) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .assign (.variable `den) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .assign (.variable `acc) (.call `T.alloc_fragment [.pos (.list [.integer 96]), .pos (.ident `T.float32)]),
       .assign (.variable `dots) (.call `T.alloc_fragment [.pos (.list [.integer 64]), .pos (.ident `T.float32)]),
       .assign (.variable `next_peak) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .assign (.variable `weight) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float16)]),
       .assign (.variable `val) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float16)]),
       .assign (.variable `partial) (.call `T.alloc_fragment [.pos (.list [.integer 96]), .pos (.ident `T.float16)]),
       .assign (.index `peak [.atIndex (.integer 0)]) (.decimal "0.0"),
       .assign (.index `den [.atIndex (.integer 0)]) (.decimal "0.0"),
       .invoke `T.clear [.pos (.ident `acc)],
       .loop [`tile] `T.Serial [.pos (.call `T.ceildiv [.pos (.ident `N),.pos (.integer 64)])] tile,
       .loop [`d] `T.Serial [.pos (.integer 96)]
        [.assign (.index `Out [.atIndex (.ident `bh),.atIndex (.ident `row),.atIndex (.ident `d)]) write]]
        := parts.body | none
  let [.assign (.index `next_peak [.atIndex (.integer 0)]) (.index `peak [.atIndex (.integer 0)]),
       .loop [`j] `T.Serial [.pos (.integer 64)] [.branch guard1 dots []],
       .assign (.variable `alpha) alpha, .assign (.index `den [.atIndex (.integer 0)]) rescale,
       .invoke `T.clear [.pos (.ident `partial)],
       .loop [`j] `T.Serial [.pos (.integer 64)] [.branch guard2 values []],
       .loop [`d] `T.Serial [.pos (.integer 96)] [.assign (.index `acc [.atIndex (.ident `d)]) merge],
       .assign (.index `peak [.atIndex (.integer 0)]) (.index `next_peak [.atIndex (.integer 0)])]
        := tile | none
  guard (active guard1 && active guard2)
  let [.assign (.index `dots [.atIndex (.ident `j)]) (.decimal "0.0"),
       .loop [`d] `T.Serial [.pos (.integer 96)] [.assign (.index `dots [.atIndex (.ident `j)]) dot],
       .assign (.index `dots [.atIndex (.ident `j)]) scale,
       .assign (.index `next_peak [.atIndex (.integer 0)]) high] := dots | none
  let [.assign (.variable `p) prob, .assign (.index `den [.atIndex (.integer 0)]) denom,
       .assign (.index `weight [.atIndex (.integer 0)]) (.ident `p),
       .loop [`d] `T.Serial [.pos (.integer 96)]
         [.assign (.index `val [.atIndex (.integer 0)]) value,
          .assign (.index `partial [.atIndex (.ident `d)]) product]] := values | none
  let .ident `value ← project value | none
  return ⟨← project dot, ← project scale, ← project high, ← project alpha,
    ← project rescale, ← project prob, ← project denom, ← project product,
    ← project merge, ← project write⟩

def quoted : Steps where
  dot := .binary .add (.ident `dot) (.binary .mul (.ident `query) (.ident `keyVal))
  scale := .binary .mul (.binary .mul (.ident `dot) (.ident `queryScale)) (.ident `keyScale)
  high := .call `T.if_then_else [.pos (.ident `firstKey),.pos (.ident `dot),
    .pos (.call `T.max [.pos (.ident `next_peak),.pos (.ident `dot)])]
  alpha := .call `T.if_then_else [.pos (.ident `firstBlock), .pos (.decimal "0.0"),
    .pos (.call `T.exp2 [.pos (.binary .sub (.ident `peak) (.ident `next_peak))])]
  rescale := .binary .mul (.ident `den) (.ident `alpha)
  prob := .call `T.exp2 [.pos (.binary .sub (.ident `dot) (.ident `next_peak))]
  denom := .binary .add (.ident `den) (.ident `p)
  product := .binary .add (.ident `partial) (.binary .mul (.ident `weight) (.ident `val))
  merge := .binary .add (.binary .mul (.ident `acc) (.ident `alpha)) (.ident `partial)
  write := .binary .div (.ident `acc) (.ident `den)

theorem source : extract attentionProgram = some quoted := by kernel_rfl

def val (n : Lean.Name) (x : ℝ) : Lean.Name × Expr.Scalar := (n,.float .fp32 (some x))

def frame (args : List (Lean.Name × Expr.Scalar)) : Expr.Frame :=
  { names := args, floats := some (.real .triv)
    memory := ⟨1, (fun _ => .of .fp32 none), fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩⟩ }

/-- Execute a projected assignment and read back the scalar register.
An expression error or non-real result fails the whole projection. -/
def assignReal (v : Value) (args : List (Lean.Name × Expr.Scalar)) : Option ℝ := do
  let f ← (Expr.step (frame args) (.assign (.variable `result) v)).toOption
  let some (.float _ (some y)) := f.names.lookup `result | none
  return y

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem compute (v : Value) (args : List (Lean.Name × Expr.Scalar)) (x : ℝ)
    (hf : args.lookup `result = none)
    (h : Expr.eval (frame args) v = .ok (.float .fp32 (some x))) :
    assignReal v args = some x := by
  unfold assignReal
  rw [Expr.step, h]
  simp only [Bind.bind, Except.bind]
  simp [Expr.assign, frame, hf]
  rfl

private theorem dot (z q k : ℝ) :
    assignReal quoted.dot [val `dot z, val `query q, val `keyVal k] = some (z + q * k) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl


private theorem scale (z q k : ℝ) :
    assignReal quoted.scale [val `dot z, val `queryScale q, val `keyScale k] = some (z * q * k) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem rescale (z a : ℝ) :
    assignReal quoted.rescale [val `den z, val `alpha a] = some (z*a) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem denom (z p : ℝ) :
    assignReal quoted.denom [val `den z, val `p p] = some (z+p) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem product (z p v : ℝ) :
    assignReal quoted.product [val `partial z, val `weight p, val `val v] = some (z + p*v) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem merge (z a v : ℝ) :
    assignReal quoted.merge [val `acc z, val `alpha a, val `partial v] = some (z*a+v) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem write (a b : ℝ) :
    assignReal quoted.write [val `acc a, val `den b] = some (a / b) := by
  apply compute _ _ _ rfl
  simp only [quoted, Expr.eval, frame, val, List.lookup, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Softmax.ident Softmax.decimal from bench.tilelang.examples.families.SoftmaxExecution

private theorem exp (args : List (Lean.Name × Expr.Scalar)) (n : Lean.Name) (x m : ℝ)
    (hx : args.lookup n = some (.float .fp32 (some x)))
    (hm : args.lookup `next_peak = some (.float .fp32 (some m))) :
    Expr.eval (frame args) (.call `T.exp2 [.pos (.binary .sub (.ident n) (.ident `next_peak))]) =
      .ok (.float .fp32 (some (pow2 (x-m)))) := by
  have sub : Expr.eval (frame args) (.binary .sub (.ident n) (.ident `next_peak)) =
      .ok (.float .fp32 (some (x-m))) := by
    rw [Expr.eval, Softmax.ident (frame args) _ _ hx, Softmax.ident (frame args) _ _ hm]
      <;> try (intro h; cases h)
    with_unfolding_all rfl
  rw [Expr.eval, sub]
  unfold pow2
  rw [mul_comm (Real.log 2)]
  with_unfolding_all rfl

private theorem prob (x m : ℝ) :
    assignReal quoted.prob [val `dot x, val `next_peak m] = some (pow2 (x-m)) :=
  compute _ _ _ rfl (exp _ `dot x m rfl rfl)

private theorem alpha (first : Bool) (x m : ℝ) :
    assignReal quoted.alpha [(`firstBlock, .boolean first), val `peak x, val `next_peak m] =
      some (if first then 0 else pow2 (x-m)) := by
  let args := [(`firstBlock, Expr.Scalar.boolean first), val `peak x, val `next_peak m]
  have h := Softmax.ident (frame args) `firstBlock (.boolean first) rfl
  change assignReal _ args = _
  cases first
  · apply compute _ _ _ rfl
    unfold quoted
    rw [Expr.eval, h]
    exact exp args `peak x m rfl rfl
  · have zero : Expr.eval (frame args) quoted.alpha = .ok (.float .real (some 0)) := by
      unfold quoted
      rw [Expr.eval, h]
      exact Softmax.decimal _ rfl
    unfold assignReal
    rw [Expr.step, zero]
    with_unfolding_all rfl

private theorem high (first : Bool) (m x : ℝ) :
    assignReal quoted.high [(`firstKey, .boolean first), val `next_peak m, val `dot x] =
      some (if first then x else max m x) := by
  let args := [(`firstKey, Expr.Scalar.boolean first), val `next_peak m, val `dot x]
  have h := Softmax.ident (frame args) `firstKey (.boolean first) rfl
  change assignReal _ args = _
  apply compute _ _ _ rfl
  cases first
  · have hh : Expr.eval (frame args) (.call `T.max [.pos (.ident `next_peak),.pos (.ident `dot)]) =
        .ok (.float .fp32 (some (max m x))) := by
      rw [Expr.eval, Softmax.ident (frame args) `next_peak (.float .fp32 (some m)) rfl,
        Softmax.ident (frame args) `dot (.float .fp32 (some x)) rfl]
      change Except.ok (Expr.Scalar.float .fp32 (if (Expr.Floats.real .triv).lt (some m) (some x) == Bool.true
        then some x else some m)) = _
      have lt : (Expr.Floats.real .triv).lt (some m) (some x) = decide (m < x) := by
        change decide ((m : WithBot ℝ) < (x : WithBot ℝ)) = _
        simp
      rw [lt]
      rcases lt_or_ge m x with h' | h'
      · simp [h', max_eq_right h'.le]
      · simp [not_lt.mpr h', max_eq_left h']
    unfold quoted
    rw [Expr.eval, h]
    exact hh
  · unfold quoted
    rw [Expr.eval, h]
    exact Softmax.ident (frame args) `dot _ rfl

private theorem serial {α β : Type} (xs : List α) (f : β → α → Option β)
    (op : β → α → β) (h : ∀ z i, f z i = some (op z i)) (start : β) :
    xs.foldlM f start = some (xs.foldl op start) := by
  induction xs generalizing start with
  | nil => rfl
  | cons a xs ih => simp [List.foldlM_cons, h, ih]

/-- The flattened schedule exactly enumerates the active serial keys.
Each key has a unique tile/lane pair, including the short last tile. -/
theorem active_keys (n j : Nat) :
    j < n ↔ ∃ t i : Nat, t < (n+63)/64 ∧ i < 64 ∧ t*64+i < n ∧
      t*64+i = j ∧ j/64 = t ∧ j%64 = i := by
  constructor
  · intro h
    exact ⟨j/64, j%64, by omega⟩
  · rintro ⟨_, _, h⟩
    omega

def key (a : Steps) (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ)
    (m d j : Nat) : Option (ℝ × ℝ) := do
  let z ← (List.range 96).foldlM (fun z i =>
    assignReal a.dot [val `dot z, val `query (q m i), val `keyVal (k j i)]) 0
  let s ← assignReal a.scale [val `dot z, val `queryScale (qs (m/128)), val `keyScale (ks (j/64))]
  return (s, v j d)

private theorem keys (xs : List Nat) (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ)
    (m d : Nat) :
    xs.mapM (key quoted q k v qs ks m d) = some (xs.map fun j =>
      ((List.range 96).foldl (fun z i => z + q m i * k j i) 0 * qs (m/128) * ks (j/64), v j d)) := by
  induction xs with
  | nil => rfl
  | cons j xs ih =>
    rw [List.mapM_cons, ih]
    unfold key
    rw [serial _ _ (fun z i => z + q m i * k j i) (fun z i => dot z (q m i) (k j i))]
    simp [scale]

abbrev Block := List (ℝ × ℝ)
abbrev State := ℝ × ℝ × ℝ

def peakLoop (a : Steps) (first : Bool) (m : ℝ) (b : Block) : Option ℝ :=
  let next := fun (flag : Bool) (z : ℝ) (p : ℝ × ℝ) =>
    assignReal a.high [(`firstKey, .boolean flag), val `next_peak z, val `dot p.1]
  match first, b with
  | Bool.true, p :: ps => do ps.foldlM (next Bool.false) (← next Bool.true m p)
  | _, _ => b.foldlM (next Bool.false) m

private theorem peak (first : Bool) (m : ℝ) (b : Block) :
    peakLoop quoted first m b =
      some (blockMax (if first then (b.headD (m,0)).1 else m) b) := by
  have h (xs : Block) (z : ℝ) :
      xs.foldlM (fun a p => assignReal quoted.high
        [(`firstKey, .boolean Bool.false), val `next_peak a, val `dot p.1]) z =
        some (blockMax z xs) :=
    serial xs _ (fun a (p : ℝ × ℝ) => max a p.1) (fun a p => high Bool.false a p.1) _
  cases first
  · exact h b m
  · cases b with
    | nil => rfl
    | cons p ps =>
      simp only [peakLoop, high, ↓reduceIte, Bind.bind, Option.bind]
      simp [blockMax]
      exact serial ps _ _ (fun _ _ => rfl) _

def weightLoop (a : Steps) (m : ℝ) (b : Block) (z : ℝ × ℝ) : Option (ℝ × ℝ) :=
  b.foldlM (fun st x => do
    let p ← assignReal a.prob [val `dot x.1, val `next_peak m]
    let l ← assignReal a.denom [val `den st.1, val `p p]
    let u ← assignReal a.product [val `partial st.2, val `weight p, val `val x.2]
    return (l,u)) z

private theorem weights (m : ℝ) (b : Block) (l u : ℝ) :
    weightLoop quoted m b (l,u) =
      some (l + (b.map fun p => pow2 (p.1 - m)).sum,
        u + (b.map fun p => pow2 (p.1 - m) * p.2).sum) := by
  unfold weightLoop
  simp only [prob, denom, product, Bind.bind, Option.bind, Pure.pure]
  induction b generalizing l u with
  | nil => simp
  | cons p ps ih =>
    simp only [List.foldlM_cons, Bind.bind, Option.bind, ih, List.map_cons, List.sum_cons, add_assoc]

def block (a : Steps) (first : Bool) (st : State) (b : Block) : Option State := do
  let m ← peakLoop a first st.1 b
  let r ← assignReal a.alpha [(`firstBlock, .boolean first), val `peak st.1, val `next_peak m]
  let l ← assignReal a.rescale [val `den st.2.1, val `alpha r]
  let (l',u) ← weightLoop a m b (l,0)
  let y ← assignReal a.merge [val `acc st.2.2, val `alpha r, val `partial u]
  return (m,l',y)

private theorem later (st : State) (b : Block) :
    block quoted Bool.false st b = some (osBlockStep st b) := by
  simp [block, peak, alpha, rescale, weights, merge, osBlockStep]

def reduce (a : Steps) : List Block → Option ℝ
  | [] => none
  | b :: bs => do
    let init ← block a Bool.true (0,0,0) b
    let st ← bs.foldlM (block a Bool.false) init
    assignReal a.write [val `acc st.2.2, val `den st.2.1]

theorem online (b : Block) (bs : List Block) :
    reduce quoted (b :: bs) = some (runOnline (b :: bs)) := by
  simp only [reduce, serial bs _ _ later]
  simp [block, peak, alpha, rescale, weights, merge, write, runOnline, serial_sum]

def execute (p : Program) (n m d : Nat) (q k v : Nat → Nat → ℝ)
    (qs ks : Nat → ℝ) : Option ℝ := do
  let a ← extract p
  let xs ← (List.range n).mapM (key a q k v qs ks m d)
  reduce a (blocks64 xs)

theorem output (n : Nat) (m : Fin n) (d : Fin 96)
    (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) :
    execute attentionProgram n m.val d.val q k v qs ks =
      some (Bindings.attention n q k v qs ks m.val d.val) := by
  have h (xs : Block) : reduce quoted (blocks64 xs) = some (runOnline (blocks64 xs)) := by
    rw [blocks64]
    split <;> apply online
  simp only [execute, source, Bind.bind, Option.bind, keys, h, Bindings.attention_output n m d]

/-- One BF16 cell with the real-model store conversion. -/
def store (p : Program) (n m d : Nat) (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) :
    Option MemCell := do
  let x ← execute p n m d q k v qs ks
  return Expr.storeCell .triv (.global 0) .bf16 .fp32 (some x)

theorem stored (n : Nat) (m : Fin n) (d : Fin 96)
    (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) :
    attentionProgram.fastMath = some Bool.false ∧
    store attentionProgram n m.val d.val q k v qs ks =
      some (.of .bf16 (some (Bindings.attention n q k v qs ks m.val d.val))) := by
  refine ⟨by kernel_rfl, ?_⟩
  unfold store
  rw [output]
  with_unfolding_all rfl

/-- The final key is alone in the second block. Its contribution is
nonzero and dropping it changes the output from one to zero. -/
theorem tail_key :
    (blocks64 (List.range 65)).map List.length = [64,1] ∧
    execute attentionProgram 65 64 95 (fun _ _ => 0) (fun _ _ => 1)
      (fun j _ => if j = 64 then 65 else 0) (fun _ => 1) (fun _ => 1) = some 1 := by
  refine ⟨by decide +kernel, ?_⟩
  rw [output 65 ⟨64,by decide⟩ ⟨95,by decide⟩]
  simp [Bindings.attention, Bindings.attentionScore, List.range_succ]
  norm_num

#axiomsClean active_keys
#axiomsClean tail_key
#axiomsClean source
#axiomsClean stored
#print_trust_assumptions stored

end
end VeriTile.Bench.TileLang.Examples.Families.AttentionExec
