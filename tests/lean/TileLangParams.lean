import VeriTile.TileLang
import tests.lean.TileLangPinnedRoots

/-! A3.2 (#84) public clients: outer parameters become Lean variables, and the
kernel signature records tensor parameters, symbolic dimensions and dtypes.
The GEMM skeleton is a hand-written regression sample after the pinned
`examples/gemm/example_gemm.py` (root 8), with `num_stages` made an outer parameter. -/
open Lean VeriTile.TileLang
namespace TileLangParamsTests

private def gemm : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared((block_M, block_K), dtype);
      B_shared = T.alloc_shared((block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
        T.copy(A[by * block_M, k * block_K], A_shared);
        T.copy(B[k * block_K, bx * block_N], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, C[by * block_M, bx * block_N])
    };
    return C
  }
}
example : gemm.accepted = true := by decide +kernel

/-- The elaborated GEMM with `num_stages` and the three block sizes free. -/
def gemmAt (num_stages block_M block_N block_K : Nat) : Except String Program :=
  gemm.bind [(`num_stages, .integer num_stages), (`block_M, .integer block_M),
    (`block_N, .integer block_N), (`block_K, .integer block_K)]

private def i (n : Nat) : Value := .integer n
private def v (n : Name) : Value := .ident n
private def call (c : Name) (xs : List Value) : Value := .call c (xs.map .pos)
private def at2 (a b : Value) : List Index := [.atIndex a, .atIndex b]
private def mul (a b : Value) : Value := .binary .mul a b

private def launch (ns bM bN bK : Nat) : Statement :=
  .kernel [.pos (call `T.ceildiv [v `N, i bN]), .pos (call `T.ceildiv [v `M, i bM]), .keyword `threads (i 128)]
    [`bx, `by] [
    .assign (.variable `A_shared) (call `T.alloc_shared [.tuple [i bM, i bK], v `T.float16]),
    .assign (.variable `B_shared) (call `T.alloc_shared [.tuple [i bK, i bN], v `T.float16]),
    .assign (.variable `C_local) (call `T.alloc_fragment [.tuple [i bM, i bN], v `T.float32]),
    .invoke `T.clear [.pos (v `C_local)],
    .loop [`k] `T.Pipelined [.pos (call `T.ceildiv [v `K, i bK]), .keyword `num_stages (i ns)] [
      .invoke `T.copy [.pos (.index `A (at2 (mul (v `by) (i bM)) (mul (v `k) (i bK)))), .pos (v `A_shared)],
      .invoke `T.copy [.pos (.index `B (at2 (mul (v `k) (i bK)) (mul (v `bx) (i bN)))), .pos (v `B_shared)],
      .invoke `T.gemm [.pos (v `A_shared), .pos (v `B_shared), .pos (v `C_local)]],
    .invoke `T.copy [.pos (v `C_local), .pos (.index `C (at2 (mul (v `by) (i bM)) (mul (v `bx) (i bN))))]]

/-- The tensor declarations stay; the dtype defaults are substituted. -/
private def gemmPrelude : List Statement := [
  .assign (.unpack [`M, `N, `K]) (call `T.const [.string "M, N, K"]),
  .annotate `A (.tuple [v `M, v `K]) (v `T.float16),
  .annotate `B (.tuple [v `K, v `N]) (v `T.float16),
  .assign (.variable `C) (call `T.empty [.tuple [v `M, v `N], v `T.float16])]

private def bound (ns bM bN bK : Nat) : Procedure :=
  ⟨`matmul, [.required `A, .required `B], gemmPrelude ++ [launch ns bM bN bK, .ret (v `C)]⟩

/-- Acceptance 1: binding is a term in the four Lean variables. The scalar
parameters leave the signature, and each occurrence carries its variable. -/
theorem gemm_bind (num_stages block_M block_N block_K : Nat) :
    gemmAt num_stages block_M block_N block_K = .ok { gemm with definition := .direct (bound
      num_stages block_M block_N block_K) } := rfl

private def pipelinedStages : Statement → Option Value
  | .kernel _ _ body => body.findSome? fun
    | .loop _ `T.Pipelined args _ => args.findSome? fun | .keyword `num_stages x => some x | _ => none
    | _ => none
  | _ => none

private def launchOf (p : Program) : Option Statement :=
  match p.definition with
  | .direct f => f.body.find? fun | .kernel .. => true | _ => false
  | _ => none

/-- Acceptance 2: a theorem stated with `∀ num_stages`. -/
theorem gemm_pipeline_stages : ∀ num_stages : Nat,
    (gemmAt num_stages 128 128 32).map (launchOf · >>= pipelinedStages) = .ok (some (.integer num_stages)) :=
  fun _ => rfl

/-- The kernel signature of every instance: symbolic `M N K`, float16 operands. -/
theorem gemm_signature : ∀ num_stages block_M block_N block_K : Nat,
    (gemmAt num_stages block_M block_N block_K).bind Program.signature = .ok
      ⟨`matmul, [(`M, .int32), (`N, .int32), (`K, .int32)],
        [⟨`A, [.dynamic `M, .dynamic `K], .float16⟩, ⟨`B, [.dynamic `K, .dynamic `N], .float16⟩],
        [⟨`C, [.dynamic `M, .dynamic `N], .float16⟩]⟩ :=
  fun _ _ _ _ => rfl

-- A bound instance stays inside the admitted fragment.
example : (gemmAt 3 128 128 32).map Program.accepted = .ok true := by decide +kernel

-- An argument overrides a default.
example : ((gemm.bind [(`num_stages, i 2), (`block_M, i 64), (`block_N, i 64), (`block_K, i 32),
    (`dtype, v `T.bfloat16)]).bind Program.signature).map (·.params.map (·.dtype)) =
      .ok [.bfloat16, .bfloat16] := by decide +kernel

/-- A factory whose `prim_func` signature uses outer parameters, `T.dynamic`
dimensions of both dtypes and a prim-local static assignment. -/
private def tiled : Program := tilelang {
  @tilelang.jit(out_idx=[1]) def tile(block_M, block_N, dtype=T.float16): {
    M = T.dynamic("m");
    B, H = T.dynamic("b h", dtype=T.int64);
    width = block_N;
    @T.prim_func def run(X: T.Tensor([B, H, M, width], dtype), Y: T.Tensor((block_M, width), T.float32)): {
      rows = block_M;
      with T.Kernel(T.ceildiv(M, rows), threads=128) as b: {T.copy(X[0, 0, b * rows, 0], Y)}
    };
    return run
  }
}
example : tiled.accepted = true := by decide +kernel

/-- Acceptance 3: `T.Tensor` arguments, `T.dynamic` dimensions and dtypes in the signature. -/
theorem tiled_signature : ∀ block_M block_N : Nat,
    ((tiled.bind [(`block_M, .integer block_M), (`block_N, .integer block_N)]).bind Program.signature) = .ok
      ⟨`run, [(`M, .int32), (`B, .int64), (`H, .int64)],
        [⟨`X, [.dynamic `B, .dynamic `H, .dynamic `M, .static block_N], .float16⟩,
         ⟨`Y, [.static block_M, .static block_N], .float32⟩], []⟩ :=
  fun _ _ => rfl

-- The prim-local name is substituted in the launch only.
theorem tiled_launch : ∀ block_M block_N : Nat,
    ((tiled.bind [(`block_M, .integer block_M), (`block_N, .integer block_N)]).map fun p =>
      match p.definition with | .factory _ _ prim _ => prim.body | _ => []) = .ok
      [.kernel [.pos (call `T.ceildiv [v `M, i block_M]), .keyword `threads (i 128)] [`b]
        [.invoke `T.copy [.pos (.index `X [.atIndex (i 0), .atIndex (i 0), .atIndex (mul (v `b) (i block_M)),
          .atIndex (i 0)]), .pos (v `Y)]]] :=
  fun _ _ => rfl

private def bindError? (p : Program) (args : Bindings) : Option String :=
  match p.bind args with | .error e => some e | .ok _ => none

private def signatureError? (p : Except String Program) : Option String :=
  match p.bind Program.signature with | .error e => some e | .ok _ => none

private def gemmArgs : Bindings := [(`num_stages, i 2), (`block_M, i 64), (`block_N, i 64), (`block_K, i 32)]

#guard bindError? gemm ((`foo, i 1) :: gemmArgs) == some "unknown outer parameter foo"
#guard bindError? gemm ((`A, i 1) :: gemmArgs) == some "unknown outer parameter A"
#guard bindError? gemm ((`block_M, i 1) :: gemmArgs) == some "an outer parameter is bound twice"
#guard bindError? gemm gemmArgs.tail == some "outer parameter num_stages is not bound"
#guard signatureError? (.ok gemm) == some "dtype must be a bound dtype value"
#guard signatureError? (.ok tiled) == some "outer parameters must be bound first"

-- A bound name cannot be rebound, written or used as a buffer, callee or attribute base.
#guard bindError? (tilelang {
  @tilelang.jit def f(X, n): {
    X: T.Tensor([4], T.float32);
    with T.Kernel(1) as b: {for n in T.Parallel(4): {X[n] = 0}};
    return X
  }
}) [(`n, i 4)] == some "bound name n is rebound, written or used as a buffer, callee or attribute base"
#guard bindError? (tilelang {
  @tilelang.jit def f(X, n): {
    X: T.Tensor([4], T.float32);
    with T.Kernel(1) as b: {n = 2; X[b] = n};
    return X
  }
}) [(`n, i 4)] == some "bound name n is rebound, written or used as a buffer, callee or attribute base"
#guard bindError? (tilelang {
  @tilelang.jit def f(X, n): {
    X: T.Tensor([4], T.float32);
    with T.Kernel(1) as b: {X[b] = n[0]};
    return X
  }
}) [(`n, i 4)] == some "bound name n is rebound, written or used as a buffer, callee or attribute base"

-- A static prelude branch takes the arm its bound condition selects (#90; see TileLangMacro.lean).
#guard bindError? (tilelang {
  def factory(n, enabled): {
    if enabled: {width = n} else: {width = 1};
    @T.prim_func def run(X: T.Tensor([width], T.float32)): {with T.Kernel(width) as b: {T.clear(X)}};
    return run
  }
}) [(`n, i 4), (`enabled, .boolean true)] == none

-- Signature failures on bound programs.
#guard signatureError? (gemm.bind ((`dtype, .string "float8") :: gemmArgs)) == some "unsupported dtype float8"
#guard signatureError? ((tilelang {
  @tilelang.jit def f(X, w): {
    M, N = T.dynamic("m");
    X: T.Tensor([M, w], T.float32);
    with T.Kernel(1) as b: {T.clear(X)};
    return X
  }
}).bind [(`w, i 4)]) == some "the number of declared dimensions differs from the number of binders"
-- Dimension expressions (#1297): a symbolic operand keeps the expression symbolic.
#guard ((tilelang {
  @tilelang.jit def f(X, w): {
    M = T.dynamic("m");
    X: T.Tensor([M * w, T.ceildiv(M, w) + 1], T.float32);
    with T.Kernel(1) as b: {T.clear(X)};
    return X
  }
}).bind [(`w, i 4)] |>.bind Program.signature) ==
  .ok ⟨`f, [(`M, .int32)], [⟨`X, [.mul (.dynamic `M) (.static 4),
    .add (.ceilDiv (.dynamic `M) (.static 4)) (.static 1)], .float32⟩], []⟩
-- A scalar `T.Tensor` shape is a one-dimensional shape, as in the pinned `TensorProxy`;
-- `T.empty` keeps requiring a list or tuple.
#guard ((tilelang {
  @tilelang.jit def f(X, w): {
    X: T.Tensor(w * 2, T.float32);
    with T.Kernel(1) as b: {T.clear(X)};
    return X
  }
}).bind [(`w, i 4)] |>.bind Program.signature) == .ok ⟨`f, [], [⟨`X, [.static 8], .float32⟩], []⟩
#guard signatureError? ((tilelang {
  @tilelang.jit def f(w): {
    C = T.empty(w, T.float32);
    with T.Kernel(1) as b: {T.clear(C)};
    return C
  }
}).bind [(`w, i 4)]) == some "a tensor shape must be a list or tuple"
private def dimOf (x : Value) : Except String Dim := Params.dim [(`M, .int32)] x
private def bin (op : Binary) (x y : Value) : Value := .binary op x y
private def ceil (x y : Value) : Value := .call `math.ceil [.pos (bin .div x y)]
-- Static operands are evaluated.
#guard dimOf (bin .add (bin .mul (i 4) (i 3)) (i 1)) == .ok (.static 13)
#guard dimOf (bin .floorDiv (i 7) (i 2)) == .ok (.static 3)
#guard dimOf (call `T.ceildiv [i 7, i 2]) == .ok (.static 4)
#guard dimOf (call `T.ceildiv [i 0, i 2]) == .ok (.static 0)
#guard dimOf (ceil (i 1000) (i 128)) == .ok (.static 8)
#guard dimOf (ceil (i 1024) (i 128)) == .ok (.static 8)
#guard dimOf (bin .floorDiv (v `M) (i 2)) == .ok (.floorDiv (.dynamic `M) (.static 2))
-- Every other dimension expression is refused with a reason.
#guard dimOf (bin .sub (v `M) (i 1)) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (bin .div (i 8) (i 2)) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (bin .mod (i 8) (i 3)) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (.neg (i 1)) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (call `T.ceildiv [i 8]) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (call `math.ceil [i 8]) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (call `math.floor [bin .div (i 8) (i 2)]) == .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"
#guard dimOf (ceil (v `M) (i 2)) == .error "math.ceil needs static operands"
#guard dimOf (bin .floorDiv (v `M) (i 0)) == .error "integer division by zero"
#guard dimOf (call `T.ceildiv [v `M, i 0]) == .error "integer division by zero"
#guard dimOf (ceil (i 1) (i 0)) == .error "integer division by zero"
#guard dimOf (bin .mul (i 65536) (i 32768)) == .error "signed int32 overflow"
#guard dimOf (bin .add (v `M) (i (2^31))) == .error "signed int32 overflow"
-- `T.ceildiv` also guards the pinned TVM intermediate `a + b - 1`; `math.ceil` has none.
#guard dimOf (call `T.ceildiv [i (2^31 - 1), i 2]) == .error "signed int32 overflow"
#guard dimOf (ceil (i (2^31 - 1)) (i 2)) == .ok (.static (2^30))
#guard dimOf (bin .add (v `L) (i 1)) == .error "dimension L is not bound"
-- The fusedmoe routed root (census root 7): `M = math.ceil(group_sum / block_token) + group_count`
-- is the shape of `group_idx_for_bx`; with 1000 tokens, 3 groups and `block_token=128` it is 11.
private def routedShape (group_sum group_count : Nat) : Option (List Dim) :=
  match (PinnedRoots.programs[6]!).bind [(`group_sum, i group_sum), (`group_count, i group_count),
      (`dtype, v `T.float16)] >>= Program.signature with
  | .ok s => (s.params.find? (·.name == `group_idx_for_bx)).map (·.shape)
  | .error _ => none
#guard routedShape 1000 3 == some [.static 11]
#guard routedShape 1024 3 == some [.static 11]
#guard routedShape 0 0 == some [.static 0]
#guard signatureError? ((tilelang {
  @tilelang.jit def f(X, w): {
    X: T.Tensor([L, w], T.float32);
    with T.Kernel(1) as b: {T.clear(X)};
    return X
  }
}).bind [(`w, i 4)]) == some "dimension L is not bound"
#guard signatureError? ((tilelang {
  @tilelang.jit def f(X, w): {
    M, N = T.const("M N");
    M = 3;
    X: T.Tensor([M, N], T.float32);
    with T.Kernel(1) as b: {T.clear(X)};
    return X
  }
}).bind [(`w, i 4)]) == some "bound name M is rebound, written or used as a buffer, callee or attribute base"

-- A consumed value may not contain a creating call: each use would make a fresh
-- dimension or tensor (review of #787, blocking 1).
#guard bindError? (tilelang {
  @tilelang.jit def f(X, Y, n=T.dynamic("n")): {
    X: T.Tensor([n], T.float32); Y: T.Tensor([n], T.float32);
    with T.Kernel(1) as b: {T.copy(X, Y)}; return X }
}) [] == some "consumed value n contains T.const, T.dynamic or T.empty"
#guard bindError? (tilelang {
  @tilelang.jit def f(X, Y): {
    n = T.max(T.dynamic("n"), 1);
    X: T.Tensor([n], T.float32); Y: T.Tensor([n], T.float32);
    with T.Kernel(1) as b: {T.copy(X, Y)}; return X }
}) [] == some "consumed value n contains T.const, T.dynamic or T.empty"

-- A consumed value may not refer to a name the launch binds or writes (blocking 2).
#guard bindError? (tilelang {
  @tilelang.jit def f(X, w): {
    M = T.const("M"); width = M; X: T.Tensor([M], T.float32);
    with T.Kernel(1) as b: {for M in T.Parallel(4): {X[M] = width}}; return X }
}) [(`w, i 4)] == some "consumed value width refers to M, which the launch, a macro or the prim_func binds or writes"
-- Only the name's own earlier declaration is exempt (re-review of #787, item 2 (a)).
private def captured (k r : String) (by_ : String := "the launch, a macro or the prim_func binds or writes") :
    Option String := some s!"consumed value {k} refers to {r}, which {by_}"
private def again := "the prelude assigns again or later"
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    X: T.Tensor([4], T.float32);
    C = T.empty((4,), T.float32); D = C; C = T.empty((4,), T.float32);
    with T.Kernel(1) as b: {T.copy(X, D)}; return C }
}) [] == captured "D" "C" again
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    M = T.const("M"); width = M; M = T.const("K"); X: T.Tensor([width], T.float32);
    with T.Kernel(1) as b: {T.clear(X)}; return X }
}) [] == captured "width" "M" again
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    M = T.const("M"); width = M; M, N = T.const("K N"); X: T.Tensor([width], T.float32);
    with T.Kernel(1) as b: {T.clear(X)}; return X }
}) [] == captured "width" "M" again
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    width = M; M = T.const("M"); X: T.Tensor([width], T.float32);
    with T.Kernel(1) as b: {T.clear(X)}; return X }
}) [] == captured "width" "M" again

-- Layout-lambda coordinates are binders (item 2 (b)).
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    i = T.const("i"); w = i; X: T.Tensor([i], T.float32);
    with T.Kernel(1) as b: {T.annotate_layout({X: T.Layout(X.shape, lambda i: [w])})}; return X }
}) [] == captured "w" "i"
#guard bindError? (tilelang {
  @tilelang.jit def f(X, k): {
    X: T.Tensor([4], T.float32);
    with T.Kernel(1) as b: {T.annotate_layout({X: T.Layout(X.shape, lambda i: [k])})}; return X }
}) [(`k, v `i)] == captured "k" "i"

-- The factory check covers macro bindings and the prim_func prelude (item 2 (c)).
#guard bindError? (tilelang {
  def factory(n): {
    @T.macro def touch(X): {t = 1; X[0] = t};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {with T.Kernel(1) as b: {touch(X)}};
    return run }
}) [(`n, v `t)] == captured "n" "t"
#guard bindError? (tilelang {
  def factory(n): {
    M = T.const("M"); width = M;
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      M: T.Tensor([4], T.float32);
      with T.Kernel(width) as b: {T.clear(X)}};
    return run }
}) [(`n, i 1)] == captured "width" "M"

-- A scalar bound to a tensor parameter's name is rejected in both forms (#806).
#guard bindError? (tilelang {
  @tilelang.jit def f(X, Y, w): {
    X: T.Tensor([4], T.float32); Y: T.Tensor([4], T.float32);
    with T.Kernel(1) as b: {T.copy(X, Y)}; return Y }
}) [(`w, v `X)] == captured "w" "X"
#guard bindError? (tilelang {
  def factory(w): {
    @T.prim_func def run(X: T.Tensor([4], T.float32), Y: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {T.copy(X, Y)}};
    return run }
}) [(`w, v `X)] == captured "w" "X"
-- The direct kernel's own name counts as bound, as a factory's prim_func name does
-- (coordinator decision on #809); a factory's outer name is not bound.
#guard bindError? (tilelang {
  @tilelang.jit def f(X, Y, w): {
    X: T.Tensor([4], T.float32); Y: T.Tensor([4], T.float32);
    with T.Kernel(1) as b: {T.copy(X, Y)}; return Y }
}) [(`w, v `f)] == captured "w" "f"
-- A prelude alias of a tensor parameter keeps its meaning and binds (review of #809).
#guard ((tilelang {
  @tilelang.jit def f(X, Y, w): {
    X: T.Tensor([4], T.float32); Y: T.Tensor([4], T.float32);
    k = X;
    with T.Kernel(1) as b: {T.copy(k, Y)}; return Y }
}).bind [(`w, i 1)]).toBool

-- The name's own kept declaration is not a capture.
#guard ((tilelang {
  @tilelang.jit def f(X, w): {
    M = T.const("M"); width = M; X: T.Tensor([width, w], T.float32);
    with T.Kernel(1) as b: {for i in T.Parallel(4): {X[i, 0] = width}}; return X }
}).bind [(`w, i 4)] |>.bind Program.signature) ==
  .ok ⟨`f, [(`M, .int32)], [⟨`X, [.dynamic `M, .static 4], .float32⟩], []⟩

-- As the pinned Python, a declaration string without a comma or a space is one name.
#guard ((tilelang {
  @tilelang.jit def f(X): {
    M = T.dynamic("m\tn"); X: T.Tensor([M], T.float32);
    with T.Kernel(1) as b: {T.clear(X)}; return X }
}).bind [] |>.bind Program.signature) == .ok ⟨`f, [(`M, .int32)], [⟨`X, [.dynamic `M], .float32⟩], []⟩

-- T.dynamic admission (coordinator decision Q1 (a) on #84): prelude only, one name
-- string, optionally `dtype`.
private def dynamicIn (prelude launch : List Statement) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`f, [], .assign (.variable `O) (call `T.empty [.list [i 1], v `T.int32]) ::
    prelude ++ [.kernel [.pos (i 1)] [`b] launch, .ret (v `O)]⟩⟩
private def use : Statement := .invoke `T.clear [.pos (v `X)]
#guard (dynamicIn [.assign (.variable `M) (call `T.dynamic [.string "m"])] [use]).accepted
#guard (dynamicIn [.assign (.variable `M) (.call `T.dynamic [.pos (.string "m"), .keyword `dtype (v `T.int64)])] [use]).accepted
#guard !(dynamicIn [.assign (.variable `M) (call `T.dynamic [.string "m", v `T.int64])] [use]).accepted
#guard !(dynamicIn [.assign (.variable `M) (.call `T.dynamic [.pos (.string "m"), .keyword `kind (v `T.int64)])] [use]).accepted
#guard !(dynamicIn [] [.assign (.variable `M) (call `T.dynamic [.string "m"])]).accepted

-- All seven admitted pinned roots (1–5, 8, 9) bind and produce a signature (#806).
-- Factories bind every outer parameter; the direct GEMMs bind their block sizes.
private def rootArgs (p : Program) : Bindings :=
  let ps := match p.definition with
    | .factory f .. => f.params
    | .direct f => f.params.filter fun | .required n => [`block_M, `block_N, `block_K].contains n | _ => false
  ps.filterMap fun
    | .required n => some (n, if n == `is_causal then .boolean true else i 4)
    | _ => none
private def rootSigns (p : Program) : Bool :=
  match p.bind (rootArgs p) >>= Program.signature with | .ok _ => true | .error _ => false
#guard ((PinnedRoots.programs.zip (List.range 9)).filter (·.1.accepted)).map (·.2 + 1) == [1, 2, 3, 4, 5, 8, 9]
#guard (PinnedRoots.programs.filter (·.accepted)).map rootSigns == List.replicate 7 true

-- Prelude assignments reading an undefined local name fail closed (#823).
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    X: T.Tensor([4], T.float32);
    n = n + 1;
    with T.Kernel(1) as b: {X[b] = n}; return X }
}) [] == some "prelude assignment to n reads undefined name n"
#guard bindError? (tilelang {
  def factory(w): {
    n = n + 1;
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {with T.Kernel(1) as b: {X[b] = n}};
    return run }
}) [(`w, i 4)] == some "prelude assignment to n reads undefined name n"
#guard bindError? (tilelang {
  def factory(w): {
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      n = n + 1;
      with T.Kernel(1) as b: {X[b] = n}};
    return run }
}) [(`w, i 4)] == some "prelude assignment to n reads undefined name n"
#guard bindError? (tilelang {
  @tilelang.jit def f(X): {
    X: T.Tensor([4], T.float32);
    k = u + 1;
    with T.Kernel(1) as b: {X[b] = k}; return X }
}) [] == some "prelude assignment to k reads undefined name u"
-- A `@T.macro` name is not in the static `prim_func` prelude scope (#823 review).
#guard bindError? (tilelang {
  def factory(w): {
    @T.macro def helper(A): {T.clear(A)};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      n = helper + 1;
      with T.Kernel(1) as b: {helper(X)}};
    return run }
}) [(`w, i 4)] == some "prelude assignment to n reads undefined name helper"
-- Sequential update of a defined prelude variable, an outer parameter, a tensor
-- parameter alias, or a parameter bound to a symbolic name still binds (#823).
#guard ((tilelang {
  @tilelang.jit def f(X): {
    X: T.Tensor([4], T.float32);
    n = 1; n = n + 1;
    with T.Kernel(1) as b: {X[b] = n}; return X }
}).bind []).toBool
#guard ((tilelang {
  @tilelang.jit def f(X, n): {
    X: T.Tensor([4], T.float32);
    n = n + 1;
    with T.Kernel(1) as b: {X[b] = n}; return X }
}).bind [(`n, i 4)]).toBool
#guard ((tilelang {
  @tilelang.jit def f(X, Y, w): {
    X: T.Tensor([4], T.float32); Y: T.Tensor([4], T.float32);
    k = X; m = w + 1;
    with T.Kernel(m) as b: {T.copy(k, Y)}; return Y }
}).bind [(`w, v `free_sym)]).toBool

end TileLangParamsTests
