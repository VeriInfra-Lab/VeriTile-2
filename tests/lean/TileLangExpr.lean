import VeriTile.TileLang

namespace TileLangExprTests
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

private def matrix : Program := tilelang {
  @tilelang.jit def add(X, Y, Z): {
    X: T.Tensor([2, 4], T.int32); Y: T.Tensor([2, 4], T.int32); Z: T.Tensor([2, 4], T.int32);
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

private def sliced : Program := tilelang {
  @tilelang.jit def views(X: T.Tensor([2,4], T.int32), Z: T.Tensor([2], T.int32)): {
    with T.Kernel(3, threads=2) as b: {
      A = X[:,1:3]; row = A[1,:]; row[b] += 3;
      Z[b] = T.if_then_else(b < 1, row[b], X[0,0])
    }; return Z
  }
}

private def observe (p : Program) (b t : Nat) : Except String (List (Option Int)) := do
  let s ← p.evalExprThread ⟨0,[b]⟩ t initial
  return [word s "X" 4, word s "X" 5, word s "X" 6, word s "X" 7, word s "Z" b]

#guard decide (observe sliced 0 1 = .ok [some 5,some 9,some 7,some 8,some 9])
#guard decide (observe sliced 1 1 = .ok [some 5,some 6,some 10,some 8,some 1])
-- b=2 lies in the grid and in the backing row, but outside the sliced view.
#guard decide (observe sliced 2 0 = .error "element index outside region")
#guard decide (observe sliced 0 2 = .error "thread outside block")

private def guarded : Program := tilelang {
  @tilelang.jit def select(X: T.Tensor([4], T.int32), Z: T.Tensor([1], T.int32)): {
    with T.Kernel(1, threads=1) as b: {
      tmp = T.alloc_local([2], T.int32);
      tmp[0] = T.if_then_else(b == 0, X[2] * 3 - 1, X[99]);
      Z[b] = tmp[0]
    }; return Z
  }
}

private def values : Except String (List (Option Int)) := do
  let s ← guarded.evalExprThread ⟨0,[0]⟩ 0 initial
  return [word s "Z" 0, word s "Z" 1,
    (s.cell ⟨.local ⟨0,[0]⟩ 0, "tmp", 0⟩).readAs .int]

#guard decide (values = .ok [some 8, some (-97), some 8])

/-- Nonzero CTA and thread distinguish CTA-wide and thread-local storage. -/
private def scopes : Program := tilelang {
  @tilelang.jit def scoped(Z: T.Tensor([2], T.int32)): {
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

#guard decide (checked (.binary .add (.integer (2^31-1)) (.integer 1)) = .ok (-(2^31)))
#guard decide (checked (.binary .floorDiv (.neg (.integer 7)) (.integer 3)) = .ok (-3))
#guard decide (checked (.binary .mod (.integer 7) (.neg (.integer 3))) = .ok (-2))
#guard decide (checked (.binary .floorDiv (.integer 2) (.integer 0)) = .error "integer division by zero")
private def checkRead : Program := tilelang {
  @tilelang.jit def read(X: T.Tensor([2,4], T.int32), Z: T.Tensor([2], T.int32)): {
    with T.Kernel(2, threads=1) as b: {
      row = X[0,1:2]; Z[b] = row[b]
    }; return Z
  }
}
#guard decide (observe checkRead 1 0 = .error "element index outside region")
#guard decide (checked (.binary .div (.integer 2) (.integer 1)) =
  .error "ambiguous signed integer division; use floor division")
#guard decide (checked (.binary .pow (.integer 2) (.integer 3)) =
  .error "power is unavailable on signed integer expressions")
#guard decide (observe checkRead 2 0 = .error "CTA outside int32 grid")

end TileLangExprTests
