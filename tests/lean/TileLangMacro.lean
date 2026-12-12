import VeriTile.TileLang
import tests.lean.TileLangPinnedRoots

/-! A3.8 (#90): `T.macro` inlining, static branches and the segment projection.
Roots 8 (`gemm/example_gemm.py`) and 9 (`warp_specialize/…_barrierpipe_stage2.py`) are the
transcriptions in `tests/lean/TileLangPinnedRoots.lean`. -/
namespace TileLangMacroTests
open Lean VeriTile.TileLang

private def i (n : Nat) : Value := .integer n

private def expandError? (p : Program) (args : Bindings) : Option String :=
  match p.bind args >>= Program.expand with
  | .error e => some e
  | .ok _ => none

private def primBody? (p : Program) (args : Bindings) : Option (List Statement) :=
  match p.bind args >>= Program.expand with
  | .ok { definition := .factory _ [] prim _, .. } => some prim.body
  | .ok { definition := .direct f, .. } => some f.body
  | _ => none

/-- A summary of a piece: `c<n>` for code of `n` statements, the sync call, loops in brackets. -/
private partial def shape : Piece → String
  | .code b => s!"c{b.length}"
  | .sync op => match op with
    | .blockBarrier => "sync" | .namedBarrier .. => "named" | .namedArrive .. => "namedArrive"
    | .mbarrierArrive _ => "arrive" | .mbarrierExpectTx .. => "expect"
    | .mbarrierWaitParity .. => "wait" | .tmaCopy .. => "tma"
  | .loop _ _ _ body => "loop[" ++ ",".intercalate (body.map shape) ++ "]"
  | .branch _ a b => "if[" ++ ",".intercalate (a.map shape) ++ "|" ++ ",".intercalate (b.map shape) ++ "]"

private def shapes (pr : Projection) : List String × List (Nat × List String) :=
  (pr.common.map shape, pr.roles.map fun (n, ps) => (n, ps.map shape))

private def projected? (p : Program) (args : Bindings) : Option (List String × List (Nat × List String)) :=
  match p.bind args >>= Program.project with
  | .ok pr => some (shapes pr)
  | .error _ => none

/-! ## Acceptance: root 8 projects to one segment, root 9 to per-role segments -/

private def root8 : Program := PinnedRoots.programs.getD 7 default
private def root9 : Program := PinnedRoots.programs.getD 8 default
private def blocks (k : Nat) : Bindings := [(`block_M, i 128), (`block_N, i 128), (`block_K, i k)]

-- The sequential GEMM: one segment holding the whole launch body (3 allocations, clear,
-- the pipelined loop and the final copy), and no role.
#guard projected? root8 (blocks 32) == some (["c6"], [])
#guard match root8.bind (blocks 32) >>= Program.project,
    root8.bind (blocks 32) >>= Program.expand with
  | .ok pr, .ok { definition := .direct f, .. } =>
    match f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) with
    | some body => pr == ⟨[.code body], []⟩
    | none => false
  | _, _ => false

-- The warp-specialized GEMM: the four allocations outside every role; role 0 clears,
-- waits, multiplies and arrives in the loop, then copies out; role 1 waits, issues two
-- TMA copies and arrives in the loop.
#guard projected? root9 (blocks 64) == some (["c4"],
  [(0, ["c1", "loop[wait,c1,arrive]", "c1"]), (1, ["loop[wait,tma,tma,arrive]"])])

-- The parity of root 9 stays the symbolic source expression.
#guard match root9.bind (blocks 64) >>= Program.project with
  | .ok { roles := (1, [.loop _ _ _ (.sync (.mbarrierWaitParity _ p) :: _)]) :: _, .. }
  | .ok { roles := _ :: (1, [.loop _ _ _ (.sync (.mbarrierWaitParity _ p) :: _)]) :: _, .. } =>
    p == .binary .xor (.binary .mod (.binary .floorDiv (.ident `ko) (i 2)) (i 2)) (i 1)
  | _ => false

/-! ## The main theorem and its negative example -/

-- Without its premise the conclusion fails: one synchronization call is a sync piece.
theorem syncCall_projects :
    Elab.projectBody [.invoke `T.sync_threads []] = .ok ⟨[.sync .blockBarrier], []⟩ := rfl
example : Elab.projectBody [.invoke `T.sync_threads []] ≠ .ok ⟨[.code [.invoke `T.sync_threads []]], []⟩ := by
  rw [syncCall_projects]; simp
/-- A sync-free launch body: a clear, a serial loop of copies and a final copy. -/
def syncFreeBody : List Statement :=
  [.invoke `T.clear [.pos (.ident `C_local)],
   .loop [`k] `T.serial [.pos (i 4)] [.invoke `T.copy [.pos (.ident `A), .pos (.ident `A_shared)]],
   .invoke `T.copy [.pos (.ident `C_local), .pos (.ident `C)]]

/-- Witness of `Elab.projectBody_syncFree` (#90 row 1): this three-statement body, with a
loop, projects to one code piece holding all three statements, and to no role. -/
theorem syncFree_one_piece :
    Elab.projectBody syncFreeBody = .ok ⟨[.code syncFreeBody], []⟩ :=
  Elab.projectBody_syncFree syncFreeBody (by decide) (by simp [syncFreeBody])

-- A role without a synchronization call is a synchronization primitive too.
#guard (Elab.projectBody [.role (i 0) [.invoke `T.clear [.pos (.ident `X)]]]).toOption.map shapes ==
  some ([], [(0, ["c1"])])

/-! ## Static branches -/

private def copyWhen : Program := tilelang {
  def factory(n, enabled): {
    if enabled: {width = n} else: {width = 1};
    @T.macro def move(src, dst): {T.copy(src, dst)};
    @T.prim_func def run(X: T.Tensor([width], T.float32), Y: T.Tensor([width], T.float32)): {
      with T.Kernel(width) as b: {move(X, Y)}
    };
    return run
  }
}

private def copyKernel (w : Nat) : List Statement :=
  [.kernel [.pos (i w)] [`b] [.invoke `T.copy [.pos (.ident `X), .pos (.ident `Y)]]]

#guard primBody? copyWhen [(`n, i 4), (`enabled, .boolean true)] == some (copyKernel 4)
#guard primBody? copyWhen [(`n, i 4), (`enabled, .boolean false)] == some (copyKernel 1)
-- Python truthiness of an integer condition.
#guard primBody? copyWhen [(`n, i 4), (`enabled, i 0)] == some (copyKernel 1)
#guard match copyWhen.bind [(`n, i 4), (`enabled, .boolean true)] with
  | .ok { definition := .factory _ _ prim _, .. } => prim.params ==
      [.tensor `X (.list [i 4]) (.ident `T.float32), .tensor `Y (.list [i 4]) (.ident `T.float32)]
  | _ => false
-- CPython floor division and modulo round toward negative infinity: -7 // 2 == -4, -7 % 2 == 1.
#guard primBody? copyWhen [(`n, i 4), (`enabled, .binary .eq (.binary .floorDiv (.neg (i 7)) (i 2)) (.neg (i 4)))] ==
  some (copyKernel 4)
#guard primBody? copyWhen [(`n, i 4), (`enabled, .binary .eq (.binary .mod (.neg (i 7)) (i 2)) (i 1))] ==
  some (copyKernel 4)
-- A prelude condition that stays symbolic is an error, not a device branch.
#guard (match (tilelang {
  def factory(n): {
    if n > 2: {w = 1} else: {w = 2};
    @T.prim_func def run(X: T.Tensor([w], T.float32)): {with T.Kernel(w) as b: {T.clear(X)}};
    return run
  }
}).bind [(`n, .ident `m)] with | .error e => e.startsWith "static branch condition" | .ok _ => false)
-- A name only one arm defines is not defined after the branch.
#guard (match (tilelang {
  def factory(c): {
    if c: {w = 1} else: {v = 2};
    u = w;
    @T.prim_func def run(X: T.Tensor([u], T.float32)): {with T.Kernel(u) as b: {T.clear(X)}};
    return run
  }
}).bind [(`c, .boolean true)] with
  | .error e => e == "prelude assignment to u reads undefined name w" | .ok _ => false)

private def launchBranch : Program := tilelang {
  def factory(k): {
    @T.prim_func def run(X: T.Tensor([4], T.float32), Y: T.Tensor([4], T.float32)): {
      with T.Kernel(4) as b: {
        if k > 1: {T.clear(X)} else: {T.copy(X, Y)};
        if b < 2: {T.clear(Y)} else: {T.clear(X)}
      }
    };
    return run
  }
}

private def launchBody? (p : Program) (args : Bindings) : Option (List Statement) :=
  (primBody? p args).bind fun b => b.findSome? fun | .kernel _ _ b => some b | _ => none

-- The closed condition selects its arm; the device condition on `b` stays a branch.
#guard launchBody? launchBranch [(`k, i 2)] == some [.invoke `T.clear [.pos (.ident `X)],
  .branch (.binary .lt (.ident `b) (i 2)) [.invoke `T.clear [.pos (.ident `Y)]] [.invoke `T.clear [.pos (.ident `X)]]]
#guard (launchBody? launchBranch [(`k, i 0)]).bind List.head? ==
  some (.invoke `T.copy [.pos (.ident `X), .pos (.ident `Y)])
-- A launch-body name assigned a Python value makes its branch undecided: an error.
#guard expandError? (tilelang {
  def factory(k): {
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(4) as b: {flag = k; if flag: {T.clear(X)}}
    };
    return run
  }
}) [(`k, i 1)] == some "branch condition reads flag, which may be a Python value; it is not decided statically"
-- An attribute is not decided either.
#guard expandError? (tilelang {
  def factory(k): {
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(4) as b: {if X.shape: {T.clear(X)}}
    };
    return run
  }
}) [(`k, i 1)] == some "branch condition reads X.shape, which may be a Python value; it is not decided statically"
-- Division by zero in a closed condition is an error.
#guard (expandError? (tilelang {
  def factory(k): {
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(4) as b: {if k // 0: {T.clear(X)}}
    };
    return run
  }
}) [(`k, i 1)]).any (·.endsWith "integer division by zero")

/-! ## Macro inlining -/

private def withMacros : Program := tilelang {
  def factory(s): {
    @T.macro def scale(A, f): {t = f * 2; A[0] = t};
    @T.macro def twice(A, B): {scale(A, s); scale(B, s + 1)};
    @T.macro def first(A): {return A};
    @T.prim_func def run(X: T.Tensor([4], T.float32), Y: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {twice(X, Y); Z = first(X); T.copy(Y[0:2], Z[2:4])}
    };
    return run
  }
}

-- Macros inline in order, through another macro, with buffer renaming and value substitution.
#guard launchBody? withMacros [(`s, i 3)] == some [
  .assign (.variable `t) (.binary .mul (i 3) (i 2)),
  .assign (.index `X [.atIndex (i 0)]) (.ident `t),
  .assign (.variable `t) (.binary .mul (.binary .add (i 3) (i 1)) (i 2)),
  .assign (.index `Y [.atIndex (i 0)]) (.ident `t),
  .assign (.variable `Z) (.ident `X),
  .invoke `T.copy [.pos (.index `Y [.slice (some (i 0)) (some (i 2))]),
    .pos (.index `Z [.slice (some (i 2)) (some (i 4))])]]
-- The expanded program has no macro left.
#guard match withMacros.bind [(`s, i 3)] >>= Program.expand with
  | .ok { definition := .factory _ ms _ _, .. } => ms.isEmpty
  | _ => false

-- Fail-closed cases. Each program is admitted; only expansion rejects it.
#guard (expandError? (tilelang {
  def factory(s): {
    @T.macro def put(A, v): {A[0] = v};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {put(X, X[1])}
    };
    return run
  }
}) [(`s, i 0)]).any fun e => e.startsWith "macro put: argument" &&
  e.endsWith "is not a name, literal, region or arithmetic over them; the pin binds it once at the call"
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def bump(v): {v = v + 1};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {bump(b)}
    };
    return run
  }
}) [(`s, i 0)] == some "macro bump rebinds its parameter v"
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def put(A, v): {A[0] = v};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {put(X[0:2], 1)}
    };
    return run
  }
}) [(`s, i 0)] == some "macro put: parameter A is a buffer, callee or attribute base, so its argument must be a name"
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def put(A): {A[0] = b};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {put(X)}
    };
    return run
  }
}) [(`s, i 0)] == some "macro put reads b, which its caller binds or writes"
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def put(A): {t = 1; A[0] = t};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as t: {put(X)}
    };
    return run
  }
}) [(`s, i 0)] == some "macro put binds t, a name of the prim_func or of another macro"
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def put(A, v): {A[0] = v};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {c = T.alloc_var(T.int32); put(X, c + 1)}
    };
    return run
  }
}) [(`s, i 0)] == some "macro put: argument mentions T.alloc_var c, whose reads are loads"
-- A return before the last statement is refused here. This is conservative: with `s` a
-- Python value the pin accepts it; it rejects a return only inside device control flow.
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def get(A): {if s: {return A} else: {return A}};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {get(X)}
    };
    return run
  }
}) [(`s, i 0)] == some "macro get returns before its last statement; a return there is refused here (the pin rejects one inside device control flow)"
#guard expandError? (tilelang {
  def factory(s): {
    @T.macro def one(A): {return 1};
    @T.prim_func def run(X: T.Tensor([4], T.float32)): {
      with T.Kernel(1) as b: {X[0] = one(X) + 1}
    };
    return run
  }
}) [(`s, i 0)] == some "macro one is called inside an expression; only `m(…)` and `x = m(…)` are inlined"
-- TileScale mode is outside this expansion.
#guard expandError? { copyWhen with mode := .tileScale } [(`n, i 4), (`enabled, .boolean true)] ==
  some "program outside the admitted TileLang syntax"

end TileLangMacroTests
