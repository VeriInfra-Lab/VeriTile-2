import VeriTile.TileLang

namespace TileLangExprTests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

private def matrix : Program := tilelang {
  @tilelang.jit def add(X, Y): {
    X: T.Tensor([2, 4], T.int32); Y: T.Tensor([2, 4], T.int32); Z = T.empty([2, 4], T.int32);
    with T.Kernel(2, 4, threads=1) as (r, c): {
      Z[r,c] = X[r,c] + Y[r,c]
    }; return Z
  }
}

private def initial : DistState :=
  { DistState.single default with
    cell := fun a => .of .int (if a.region == "X" then (a.offset : Int) + 1
      else if a.region == "Y" then 10 * (a.offset : Int) else -97) }

private def word (s : DistState) (region : RegionName) (offset : Nat) : Option Int :=
  (s.cell ⟨.global 0,region,offset⟩).readAs .int

private def matrixOutput : Except String (List (Option Int)) := do
  let mut s := initial
  for r in [:2] do
    for c in [:4] do
      s ← matrix.evalExprThread ⟨0,[r,c]⟩ 0 s
  return (List.range 9).map (word s "Z")

#guard decide (matrixOutput = .ok [some 1, some 12, some 23, some 34, some 45,
    some 56, some 67, some 78, some (-97)])

private def rankOutput : Except String (List (Option Int)) := do
  let s ← matrix.evalExprThread ⟨1,[1,3]⟩ 0 { initial with numRanks := 2 }
  return [(s.cell ⟨.global 1,"Z",7⟩).readAs .int, (s.cell ⟨.global 0,"Z",7⟩).readAs .int,
    (s.cell ⟨.global 1,"Z",6⟩).readAs .int, (s.cell ⟨.global 1,"X",7⟩).readAs .int]
#guard decide (rankOutput = .ok [some 78,some (-97),some (-97),some 8])

private def indexed : Program := tilelang {
  @tilelang.jit def elements(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([2], T.int32);
    with T.Kernel(3, threads=2) as b: {
      X[1,b+1] += 3; Z[b] = T.if_then_else(b < 1, X[1,b+1], X[0,0])
    }; return Z
  }
}

private def observe (p : Program) (b t : Nat) : Except String (List (Option Int)) := do
  let s ← p.evalExprThread ⟨0,[b]⟩ t initial
  return [word s "X" 4, word s "X" 5, word s "X" 6, word s "X" 7, word s "Z" b]

#guard decide (observe indexed 0 1 = .ok [some 5,some 9,some 7,some 8,some 9])
#guard decide (observe indexed 1 1 = .ok [some 5,some 6,some 10,some 8,some 1])
#guard decide (observe indexed 2 0 = .error "element index outside region")
#guard decide (observe indexed 0 2 = .error "thread outside block")

private def guarded : Program := tilelang {
  @tilelang.jit def select(X: T.Tensor([4], T.int32)): {
    Z = T.empty([1], T.int32);
    with T.Kernel(1, threads=1) as b: {
      tmp = T.alloc_local([2], T.int32);
      tmp[0] = T.if_then_else(b == 0, X[2] * 3 - 1, X[99]);
      Z[b] = tmp[0]
    }; return Z
  }
}

private def returnsInput : Program := tilelang {
  @tilelang.jit def wrong(X: T.Tensor([1], T.int32)): {
    with T.Kernel(1, threads=1) as b: { X[b] = 0 }; return X
  }
}
#guard decide (observe returnsInput 0 0 = .error "program outside the admitted TileLang syntax")

private def values : Except String (List (Option Int)) := do
  let s ← guarded.evalExprThread ⟨0,[0]⟩ 0 initial
  return [word s "Z" 0, word s "Z" 1,
    (s.cell ⟨.local ⟨0,[0]⟩ 0, "tmp", 0⟩).readAs .int]

#guard decide (values = .ok [some 8, some (-97), some 8])

/-- Nonzero CTA and thread distinguish CTA-wide and thread-local storage. -/
private def scopes : Program := tilelang {
  @tilelang.jit def scoped(): {
    Z = T.empty([2], T.int32);
    with T.Kernel(2, threads=4) as b: {
      shared = T.alloc_shared([1], T.int32); frag = T.alloc_fragment([1], T.int32);
      lane = T.alloc_local([1], T.int32);
      shared[0] = b + 2; frag[0] = shared[0] * 2; lane[0] = frag[0] + 1;
      Z[b] = lane[0]
    }; return Z
  }
}

private def scopeReadback : Except String (List (Option Int)) := do
  let cta : Cta := ⟨0,[1]⟩
  let s ← scopes.evalExprThread cta 2 initial
  return [(s.cell ⟨.shared cta,"shared",0⟩).readAs .int, (s.cell ⟨.fragment cta,"frag",0⟩).readAs .int,
    (s.cell ⟨.local cta 2,"lane",0⟩).readAs .int, (s.cell ⟨.local cta 1,"lane",0⟩).readAs .int,
    word s "Z" 1]

#guard decide (scopeReadback = .ok [some 3,some 6,some 7,some (-97),some 7])

private def checked (v : Value) : Except String Int := do
  let .integer n ← Expr.eval ⟨initial, [], [], none⟩ v | throw "expected integer"
  return n

-- Signed int32 overflow fails instead of wrapping (#971); both boundaries still evaluate.
private def minInt : Value := .binary .sub (.neg (.integer (2^31-1))) (.integer 1)
#guard decide (checked (.binary .add (.integer (2^31-2)) (.integer 1)) = .ok (2^31-1))
#guard decide (checked minInt = .ok (-(2^31)))
#guard decide (checked (.binary .add (.integer (2^31-1)) (.integer 1)) = .error "signed int32 overflow")
#guard decide (checked (.binary .sub minInt (.integer 1)) = .error "signed int32 overflow")
#guard decide (checked (.binary .mul (.integer (2^16)) (.integer (2^15))) = .error "signed int32 overflow")
#guard decide (checked (.binary .mul (.neg (.integer (2^16))) (.integer (2^15))) = .ok (-(2^31)))
#guard decide (checked (.binary .floorDiv minInt (.neg (.integer 1))) = .error "signed int32 overflow")
#guard decide (checked (.binary .mod minInt (.neg (.integer 1))) = .ok 0)
#guard decide (checked (.neg minInt) = .error "signed int32 overflow")

private def atMax : Program := tilelang {
  @tilelang.jit def atMax(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([1], T.int32);
    with T.Kernel(1, threads=1) as b: { Z[b] = X[0,0] + 2147483646 }; return Z
  }
}
private def pastMax : Program := tilelang {
  @tilelang.jit def pastMax(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([1], T.int32);
    with T.Kernel(1, threads=1) as b: { Z[b] = 2147483647; Z[b] += X[0,0] }; return Z
  }
}
#guard decide (observe atMax 0 0 = .ok [some 5,some 6,some 7,some 8,some (2^31-1)])
#guard decide (observe pastMax 0 0 = .error "signed int32 overflow")
#guard decide (checked (.binary .floorDiv (.neg (.integer 7)) (.integer 3)) = .ok (-3))
#guard decide (checked (.binary .mod (.integer 7) (.neg (.integer 3))) = .ok (-2))
#guard decide (checked (.binary .floorDiv (.integer 2) (.integer 0)) = .error "integer division by zero")
private def checkRead : Program := tilelang {
  @tilelang.jit def read(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: { Z[b] = X[1,b+3] }; return Z
  }
}
#guard decide (observe checkRead 0 0 = .ok [some 5,some 6,some 7,some 8,some 8])
#guard decide (observe checkRead 1 0 = .error "element index outside region")

private def boundRead : Program := tilelang {
  @tilelang.jit def readSlice(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: { row = X[0,1:3]; Z[b] = row[b] }; return Z
  }
}
private def boundWrite : Program := tilelang {
  @tilelang.jit def writeSlice(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: { row = X[0,1:3]; row[b] += 3; Z[b] = X[0,b] }; return Z
  }
}
#guard decide (observe boundRead 0 0 = .error "vector-valued slice load is unsupported")
#guard decide (observe boundWrite 0 0 = .error "vector-valued slice load is unsupported")

private def beyond : Program := tilelang {
  @tilelang.jit def oversized(X: T.Tensor([2,4], T.int32)): {
    Z = T.empty([1], T.int32);
    with T.Kernel(1, threads=1) as b: { row = X[b,1:5]; Z[0] = 0 }; return Z
  }
}
#guard decide (observe beyond 0 0 = .error "slice outside region")

private def logic (op : Binary) (lhs : Bool) : Except String Bool := do
  let .boolean v ← Expr.eval ⟨initial, [], [], none⟩ (.binary op (.boolean lhs) (.ident `missing))
    | throw "expected boolean"
  return v
#guard decide (logic .and false = .ok false)
#guard decide (logic .or true = .ok true)
#guard decide (logic .and true = .error "unbound name missing")
#guard decide (logic .or false = .error "unbound name missing")

#guard decide (checked (.binary .div (.integer 2) (.integer 1)) =
  .error "ambiguous signed integer division; use floor division")
#guard decide (checked (.binary .pow (.integer 2) (.integer 3)) =
  .error "power is unavailable on signed integer expressions")
#guard decide (observe checkRead 2 0 = .error "CTA outside int32 grid")

/-! #1296: signed int64. An int32 operand meets an int64 one as int64; the guard is at 2^63. -/
private def wide : Program := tilelang {
  @tilelang.jit def wide(X: T.Tensor([2], T.int64)): {
    Z = T.empty([2], T.int64);
    with T.Kernel(2, threads=1) as b: { Z[b] = X[b] * 2147483647 * 2147483647 * 2 }; return Z
  }
}
#guard decide (observe wide 0 0 = .ok [some 5, some 6, some 7, some 8, some 9223372028264841218])
#guard decide (observe wide 1 0 = .error "signed int64 overflow")

private def narrowing : Program := tilelang {
  @tilelang.jit def narrowing(X: T.Tensor([2], T.int64)): {
    Z = T.empty([2], T.int32);
    with T.Kernel(1, threads=1) as b: { Z[b] = X[b] }; return Z
  }
}
/-! #2804: the pinned TVMScript `BufferStore` casts the int64 value to the int32 cell dtype
(TVM `src/script/ir_builder/tir/ir.cc:649` at TileScale `9ba8a605`); GPU batch #2902's generated
CUDA prints it as an `(int)` cast. -/
#guard decide (observe narrowing 0 0 = .ok [some 5, some 6, some 7, some 8, some 1])

private def checked64 (v : Value) : Except String Int := do
  let .int64 n ← Expr.eval ⟨initial, [(`big, .int64 (2^63-1)), (`small, .int64 (-2^63))], [], none⟩ v
    | throw "expected int64"
  return n
#guard decide (checked64 (.binary .add (.ident `big) (.integer 0)) = .ok (2^63-1))
#guard decide (checked64 (.binary .sub (.ident `small) (.integer 0)) = .ok (-2^63))
#guard decide (checked64 (.binary .add (.ident `big) (.integer 1)) = .error "signed int64 overflow")
#guard decide (checked64 (.binary .sub (.ident `small) (.integer 1)) = .error "signed int64 overflow")
#guard decide (checked64 (.neg (.ident `small)) = .error "signed int64 overflow")
#guard decide (checked64 (.binary .floorDiv (.ident `small) (.neg (.integer 1))) = .error "signed int64 overflow")
#guard decide (checked64 (.binary .xor (.ident `big) (.integer 1)) = .ok (2^63-2))
#guard decide (checked64 (.call `T.max [.pos (.ident `small), .pos (.integer 3)]) = .ok 3)

/-! #1296: the int32/bool layer refuses floating expressions. -/
private def scaled : Program := tilelang {
  @tilelang.jit def scaled(X: T.Tensor([2], T.float32)): {
    Z = T.empty([2], T.float32);
    with T.Kernel(2, threads=1) as b: { Z[b] = X[b] * 0.5 }; return Z
  }
}
#guard decide (observe scaled 0 0 = .error "floating-point evaluation needs Program.evalFloatThread")

/-! #1296: floating scalars under an arbitrary rounding model `R` (owner decision of
2026-12-10, item 14): real-number semantics, rounding abstracted at cast and store, no
claim about IEEE or GPU behaviour. The whole-program entry does not reduce under `rfl`,
so the theorems below run the quoted kernel body (`workedBody`, checked against the
quotation) with `Expr.step` from the frame that `Program.evalExprThread` builds. -/
private def worked : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}) def worked(X: T.Tensor([2], T.float32)): {
    Z = T.empty([2], T.float16);
    with T.Kernel(1, threads=1) as b: {
      m = T.alloc_fragment([1], T.float32); h = T.alloc_fragment([1], T.float16);
      n = T.alloc_fragment([1], T.float32);
      m[0] = -T.infinity(T.float32);
      Z[0] = m[0];
      n[0] = -T.infinity(m.dtype);
      m[0] = T.max(m[0], X[0] * 0.5);
      h[0] = m[0];
      Z[1] = T.exp2(m[0] - X[1])
    }; return Z
  }
}

private def at0 (n : Lean.Name) : Place := .index n [.atIndex (.integer 0)]
private def get (n : Lean.Name) (i : Nat) : Value := .index n [.atIndex (.integer i)]

private def workedBody : List Statement :=
  [.assign (at0 `m) (.neg (.call `T.infinity [.pos (.ident `T.float32)])),
   .assign (at0 `Z) (get `m 0),
   .assign (at0 `n) (.neg (.call `T.infinity [.pos (.ident `m.dtype)])),
   .assign (at0 `m) (.call `T.max [.pos (get `m 0), .pos (.binary .mul (get `X 0) (.decimal "0.5"))]),
   .assign (at0 `h) (get `m 0),
   .assign (.index `Z [.atIndex (.integer 1)]) (.call `T.exp2 [.pos (.binary .sub (get `m 0) (get `X 1))])]

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard (kernelBody worked).drop 3 == workedBody
example : worked.accepted = true := by with_unfolding_all rfl
example : worked.fastMath = some true := by with_unfolding_all rfl

private def cta : Cta := ⟨0, [0]⟩
private def view (space : Space) (n : String) (len : Nat) (d : TileDType) : Expr.Scalar :=
  .region { base := ⟨space, n, 0⟩, axes := [⟨len, 1⟩], dtype := d }
private def floatState : DistState :=
  { DistState.single default with
    cell := fun a => if a = ⟨.global 0, "X", 0⟩ then .of .fp32 (some 2)
      else if a = ⟨.global 0, "X", 1⟩ then .of .fp32 (some 3) else .of .int 0 }
private def frame (F : Expr.Floats) : Expr.Frame :=
  { memory := floatState
    names := [(`X, view (.global 0) "X" 2 .fp32), (`Z, view (.global 0) "Z" 2 .fp16),
      (`m, view (.fragment cta) "m" 1 .fp32), (`h, view (.fragment cta) "h" 1 .fp16),
      (`n, view (.fragment cta) "n" 1 .fp32)]
    floats := some F }
private def cells : List Addr :=
  [⟨.global 0, "Z", 0⟩, ⟨.global 0, "Z", 1⟩, ⟨.fragment cta, "m", 0⟩, ⟨.fragment cta, "h", 0⟩,
   ⟨.fragment cta, "n", 0⟩]

/-- Floating operations without real arithmetic, only to run the whole-program entry. -/
private def shapeOnly : Expr.Floats :=
  ⟨.triv, fun _ _ _ => 0, fun _ _ => true, fun x _ => x, fun x _ => x, id, id, id⟩
#guard (worked.evalExprThread cta 0 floatState (some shapeOnly)).toOption.isSome

/-- The worked example. Global writes round at the buffer dtype and store `-inf` as 0
(`Z[0]`); the narrowing store `Z[1]` rounds once at f16; the fragment keeps `-inf` (`n`),
an f32 value written to the f32 fragment `m` is exact, and writing it to the f16
fragment `h` is the cast. `Z[0]` is the regression test of the `⊥ ↦ 0` store convention
itself; every other theorem through a global or shared write carries or proves that the
written value is finite (owner item 14). -/
theorem worked_example (R : RoundingModel) (_ : worked.fastMath = some true) :
    (workedBody.foldlM Expr.step (frame (.real R))).map (fun f => cells.map f.memory.cell) =
      .ok [.of .fp16 (some (R.round .fp16 0)),
        .of .fp16 (some (R.round .fp16 (Real.exp (-2 * Real.log 2)))),
        .of .fp32 (some 1), .of .fp16 (some (R.round .fp16 1)), .of .fp32 ⊥] := by
  have raw : (workedBody.foldlM Expr.step (frame (.real R))).map (fun f => cells.map f.memory.cell) =
      .ok [Expr.storeCell R (.global 0) .fp16 .fp32 ⊥,
        Expr.storeCell R (.global 0) .fp16 .fp32
          (WithBot.realExp2 (WithBot.realSub (some (2 * OfScientific.ofScientific 5 true 1)) (some 3))),
        Expr.storeCell R (.fragment cta) .fp32 .fp32 (some (2 * OfScientific.ofScientific 5 true 1)),
        Expr.storeCell R (.fragment cta) .fp16 .fp32 (some (2 * OfScientific.ofScientific 5 true 1)),
        Expr.storeCell R (.fragment cta) .fp32 .fp32 ⊥] := by
    with_unfolding_all rfl
  rw [raw]
  have half : (2 : ℝ) * OfScientific.ofScientific 5 true 1 = 1 := by norm_num
  simp only [Expr.storeCell, RoundingModel.storeValue, RoundingModel.roundW, FloatDType.storeValue,
    WithBot.realSub, WithBot.realExp2, half]
  norm_num [FloatDType.ofReal]
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- GELU's scalar form: `T.erf` is the mathematical error function (#1296 scope increase). -/
theorem gelu_store (R : RoundingModel) :
    ([.assign (at0 `Z) (.binary .mul (.binary .mul (get `X 0)
        (.binary .add (.decimal "1.0") (.call `T.erf [.pos (.binary .mul (get `X 0) (.decimal "0.5"))])))
        (.decimal "0.5"))].foldlM Expr.step
      { frame (.real R) with names := [(`X, view (.global 0) "X" 2 .fp32), (`Z, view (.global 0) "Z" 1 .fp32)] }).map
      (fun f => f.memory.cell ⟨.global 0, "Z", 0⟩) =
    .ok (Expr.storeCell R (.global 0) .fp32 .fp32 (some (2 * (OfScientific.ofScientific 10 true 1 +
      VeriTile.Math.realErf (2 * OfScientific.ofScientific 5 true 1)) * OfScientific.ofScientific 5 true 1))) := by
  with_unfolding_all rfl

private noncomputable def outcome (R : RoundingModel) (v : Value) : Except String Unit :=
  (Expr.eval (frame (.real R)) v).map fun _ => ()

example (R : RoundingModel) : outcome R (.call `T.infinity [.pos (.ident `T.float32)]) =
    .error "+inf is outside the WithBot ℝ carrier" := by with_unfolding_all rfl
example (R : RoundingModel) : outcome R (.neg (.neg (.call `T.infinity [.pos (.ident `T.float32)]))) =
    .error "negating -inf gives +inf, outside the WithBot ℝ carrier" := by with_unfolding_all rfl
example (R : RoundingModel) : outcome R (.neg (.call `T.infinity [.pos (.ident `T.int32)])) =
    .error "expected a floating dtype" := by with_unfolding_all rfl
example (R : RoundingModel) : outcome R (.binary .floorDiv (get `X 0) (.decimal "2.0")) =
    .error "unsupported operator on floating operands" := by with_unfolding_all rfl
example (R : RoundingModel) : outcome R (.call `T.exp2 [.pos (.integer 1)]) =
    .error "expected a floating operand" := by with_unfolding_all rfl
example (R : RoundingModel) : outcome R (.binary .and (get `X 0) (.boolean true)) =
    .error "expected boolean" := by with_unfolding_all rfl
example (R : RoundingModel) :
    (Expr.eval (frame (.real R)) (.call `T.log2 [.pos (get `X 0)])).map (fun
      | .float d v => some (d, v) | _ => none) = .ok (some (.fp32, WithBot.realLog2 (some 2))) := by
  with_unfolding_all rfl
example (R : RoundingModel) :
    (Expr.eval (frame (.real R)) (.binary .lt (.neg (.call `T.infinity [.pos (.ident `T.float32)])) (get `X 0))).map
      (fun | .boolean b => b | _ => false) = .ok true := by
  with_unfolding_all rfl
example (R : RoundingModel) :
    ([.assign (.index `I [.atIndex (.integer 0)]) (get `X 0)].foldlM Expr.step
      { frame (.real R) with names := (`I, view (.global 0) "I" 1 .int) :: (frame (.real R)).names }).map
      (fun _ => ()) = .error "buffer store dtype mismatch" := by
  with_unfolding_all rfl

/-- #2804 (K22 `DL:98`, `DL:133`): an int64 value stored into an int32 cell keeps its low 32 bits,
two's complement, as the pinned TVMScript `BufferStore` cast (TVM `src/script/ir_builder/tir/ir.cc:649`
at TileScale `9ba8a605`) and the `(int)` cast in GPU batch #2902's generated CUDA do. -/
private def store64 (i : Int) : Except String (Option Int) := do
  let f ← Expr.step ⟨initial, [(`v, .int64 i), (`Z, view (.global 0) "Z" 1 .int)], [], none⟩
    (.assign (at0 `Z) (.ident `v))
  return (f.memory.cell ⟨.global 0, "Z", 0⟩).readAs .int
-- a value that fits is unchanged
#guard decide (store64 7 = .ok (some 7))
-- 2^31 wraps to -2^31
#guard decide (store64 (2^31) = .ok (some (-2^31)))
-- a negative int64 stays negative
#guard decide (store64 (-1) = .ok (some (-1)))

/-! #1296 review A1–A3, A5: the casts of TVM's `BinaryOpMatchTypes` and `BufferStore`. -/
private def g16 : Addr → MemCell := fun a =>
  if a = ⟨.global 0, "O", 0⟩ then .of .fp16 (some 5) else if a = ⟨.global 0, "D", 0⟩ then .of .fp16 (some 7)
  else if a = ⟨.global 0, "W", 0⟩ then .of .fp16 (some 3) else if a = ⟨.global 0, "B", 0⟩ then .of .bf16 (some 1)
  else if a = ⟨.fragment cta, "A", 0⟩ then .of .fp32 (some 11) else .of .int 0
private def mixed (F : Expr.Floats) : Expr.Frame :=
  { memory := { DistState.single default with cell := g16 }
    names := [(`O, view (.global 0) "O" 1 .fp16), (`D, view (.global 0) "D" 1 .fp16),
      (`W, view (.global 0) "W" 1 .fp16), (`B, view (.global 0) "B" 1 .bf16),
      (`Q, view (.global 0) "Q" 1 .fp16), (`G, view (.global 0) "G" 1 .fp32),
      (`A, view (.fragment cta) "A" 1 .fp32), (`H, view (.fragment cta) "H" 1 .fp16),
      (`M, view (.fragment cta) "M" 1 .fp32), (`K, view (.fragment cta) "K" 1 .fp16),
      (`L, view (.fragment cta) "L" 1 .fp16)]
    floats := some F }

/-- `A[0] += O[0] * D[0]` is `example_mha_bwd_bhsd.py:114` (f32 fragment += f16 · f16);
`Q[0] = A[0] * W[0]` is `example_fusedmoe_tilelang.py:225` (f32 · f16, here stored to f16);
`H[0] = O[0] * 0.1` and `M[0] = O[0] * 0.5` type the literal as f32; `K[0] = 3` and
`L[0] = O[0] + 1` cast the integer; `G[0] = M[0]` pins the f32 global store's rounding. -/
private def castBody : List Statement :=
  [.update (at0 `A) .add (.binary .mul (get `O 0) (get `D 0)),
   .assign (at0 `Q) (.binary .mul (get `A 0) (get `W 0)),
   .assign (at0 `H) (.binary .mul (get `O 0) (.decimal "0.1")),
   .assign (at0 `M) (.binary .mul (get `O 0) (.decimal "0.5")),
   .assign (at0 `K) (.integer 3),
   .assign (at0 `L) (.binary .add (get `O 0) (.integer 1)),
   .assign (at0 `G) (get `M 0)]

theorem casts (R : RoundingModel) :
    (castBody.foldlM Expr.step (mixed (.real R))).map (fun f =>
      [⟨.fragment cta, "A", 0⟩, ⟨.global 0, "Q", 0⟩, ⟨.fragment cta, "H", 0⟩, ⟨.fragment cta, "M", 0⟩,
       ⟨.fragment cta, "K", 0⟩, ⟨.fragment cta, "L", 0⟩, ⟨.global 0, "G", 0⟩].map f.memory.cell) =
    .ok [.of .fp32 (some (11 + R.round .fp32 (5 * 7))),
      .of .fp16 (some (R.round .fp16 ((11 + R.round .fp32 (5 * 7)) * R.round .fp32 3))),
      .of .fp16 (some (R.round .fp16 (R.round .fp32 5 * OfScientific.ofScientific 1 true 1))),
      .of .fp32 (some (R.round .fp32 5 * OfScientific.ofScientific 5 true 1)),
      .of .fp16 (some (R.round .fp16 ((3 : Int) : ℝ))),
      .of .fp16 (some (5 + R.round .fp16 ((1 : Int) : ℝ))),
      .of .fp32 (some (R.round .fp32 (R.round .fp32 5 * OfScientific.ofScientific 5 true 1)))] := by
  with_unfolding_all rfl

private noncomputable def mixedOutcome (R : RoundingModel) (v : Value) : Except String Unit :=
  (Expr.eval (mixed (.real R)) v).map fun _ => ()

example (R : RoundingModel) : mixedOutcome R (.binary .add (get `O 0) (get `B 0)) =
    .error "float16 against bfloat16 needs an explicit cast" := by with_unfolding_all rfl
-- An integer against a decimal literal is a cast to `float32`, in comparisons too.
example (R : RoundingModel) : mixedOutcome R (.binary .lt (.integer 1) (.decimal "0.5")) = .ok () := by
  with_unfolding_all rfl
-- A comparison widens like arithmetic: the f16 operand is cast to `float32` (`R.roundW .fp32 ⊥ = ⊥`).
example (R : RoundingModel) :
    (Expr.eval (mixed (.real R)) (.binary .lt (.neg (.call `T.infinity [.pos (.ident `T.float16)]))
      (.decimal "0.5"))).map (fun | .boolean b => b | _ => false) = .ok true := by
  with_unfolding_all rfl
example (R : RoundingModel) :
    (Expr.eval (mixed (.real R)) (.binary .lt (get `O 0) (.decimal "0.5"))).map
      (fun | .boolean b => b | _ => false) = .ok (decide (R.round .fp32 5 < 0.5)) := by
  have h : (Expr.eval (mixed (.real R)) (.binary .lt (get `O 0) (.decimal "0.5"))).map
      (fun | .boolean b => b | _ => false) =
      .ok (decide (((R.round .fp32 5 : ℝ) : WithBot ℝ) < ((0.5 : ℝ) : WithBot ℝ))) := by
    with_unfolding_all rfl
  rw [h]; simp only [WithBot.coe_lt_coe]

end TileLangExprTests
