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
  let .integer n ← Expr.eval ⟨initial, [], []⟩ v | throw "expected integer"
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
  let .boolean v ← Expr.eval ⟨initial, [], []⟩ (.binary op (.boolean lhs) (.ident `missing))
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

end TileLangExprTests
