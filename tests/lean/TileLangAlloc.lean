import VeriTile.TileLang
import tests.lean.TileLangPinnedRoots

/-! A3.3 (#85) public clients: the kernel context and the allocation forms, each
mapped to its S1 space, and a read outside an allocation's lifetime failing in
the S1 state. Roots 2 and 9 are the transcribed programs of
`tests/lean/TileLangPinnedRoots.lean`. -/
open Lean VeriTile.TileLang VeriTile.Dist
open VeriTile.Triton (MemCell)
namespace TileLangAllocTests

/-! ## Worked example: every admitted allocation form -/

private def worked : Program := tilelang {
  @tilelang.jit def worked(A, n): {
    A: T.Tensor([n], T.float32);
    O = T.empty([1], T.float32);
    with T.Kernel(T.ceildiv(n, 64)) as bx: {
      S = T.alloc_shared([64], T.float32);
      F = T.alloc_fragment([64], dtype=T.float32);
      L = T.alloc_local([4], T.int32);
      v = T.alloc_var(T.int32);
      w = T.alloc_var(T.float32, 0);
      u = T.alloc_var(T.int32, init=1);
      B = T.alloc_barrier(128);
      T.copy(A[bx * 64], S);
      v[0] = L[0] + u[0];
      T.copy(S, A[bx * 64])
    };
    return O
  }
}
example : worked.accepted = true := by decide +kernel

private def i (n : Nat) : Value := .integer n
private def v (n : Name) : Value := .ident n

theorem worked_context (n : Nat) :
    ((worked.bind [(`n, .integer n)]).bind Program.kernelContext) =
      .ok ⟨[.call `T.ceildiv [.pos (i n), .pos (i 64)]], [`bx], [i 128, i 1, i 1]⟩ := by
  rfl

theorem worked_allocations (n : Nat) :
    ((worked.bind [(`n, .integer n)]).bind Program.allocations) = .ok [
      ⟨`S, .shared (.list [i 64]) (v `T.float32)⟩,
      ⟨`F, .fragment (.list [i 64]) (v `T.float32)⟩,
      ⟨`L, .local (.list [i 4]) (v `T.int32)⟩,
      ⟨`v, .var (v `T.int32) none⟩,
      ⟨`w, .var (v `T.float32) (some (i 0))⟩,
      ⟨`u, .var (v `T.int32) (some (i 1))⟩,
      ⟨`B, .barrier (i 128)⟩] := by
  rfl

/-- Each form lands in its S1 space: CTA spaces for shared, fragment and barrier,
the allocating thread's local space for `alloc_local` and `alloc_var`. -/
theorem worked_spaces (n : Nat) (c : Cta) (t : Nat) :
    ((worked.bind [(`n, .integer n)]).bind Program.allocations).map
        (·.map fun a => (a.name, a.form.space c t, a.form.lifetime)) = .ok [
      (`S, .shared c, .cta), (`F, .fragment c, .cta), (`L, .local c t, .thread),
      (`v, .local c t, .thread), (`w, .local c t, .thread), (`u, .local c t, .thread),
      (`B, .barrier c, .cta)] := by
  rfl

/-! ## Lifetime: reading outside it is an execution failure -/

private def c0 : Cta := ⟨0, [0]⟩
private def c1 : Cta := ⟨0, [1]⟩
private def shared : Allocation := ⟨`S, .shared (.list [i 64]) (v `T.float32)⟩
private def var : Allocation := ⟨`v, .var (v `T.int32) none⟩

/-- A live read returns the cell of the S1 state at the allocation's address. -/
theorem read_live (σ : DistState) :
    shared.read σ [(c0, 0)] (.thread c0 0 0) c0 0 3 = .ok (σ.cell (shared.addr c0 0 3)) ∧
    (shared.addr c0 0 3).space = .shared c0 ∧
    var.read σ [(c0, 5)] (.thread c0 1 5) c0 5 0 = .ok (σ.cell (var.addr c0 5 0)) ∧
    (var.addr c0 5 0).space = .local c0 5 := by
  simp [Allocation.read, Allocation.addr, AllocForm.space, liveIn, Accessible, Agent.within,
    Agent.cta?, shared, var, c0]

/-- After every thread of CTA `c0` ended, its shared memory is not live, while CTA
`c1` still runs. -/
theorem read_shared_after_cta (σ : DistState) :
    shared.read σ [(c1, 0)] (.thread c0 0 0) c0 0 3 = .error (.notLive (.shared c0)) := by
  rfl

/-- A thread's variable is not live once that thread ended, although its CTA runs. -/
theorem read_var_after_thread (σ : DistState) :
    var.read σ [(c0, 0)] (.thread c0 0 5) c0 5 0 = .error (.notLive (.local c0 5)) := by
  rfl

/-- Liveness is checked against S1's `Space.live`: the general statement. -/
theorem read_outside_lifetime (σ : DistState) (running : List (Cta × Nat)) (reader : Agent)
    (a : Allocation) (c : Cta) (t offset : Nat)
    (h : ¬ (a.form.space c t).live (fun c t => (c, t) ∈ running)) :
    a.read σ running reader c t offset = .error (.notLive (a.form.space c t)) :=
  Allocation.read_not_live h

/-- Another thread may not read a thread's variable even while both run. -/
theorem read_var_other_thread (σ : DistState) :
    var.read σ [(c0, 5), (c0, 6)] (.thread c0 1 6) c0 5 0 =
      .error (.notAccessible (.thread c0 1 6) (.local c0 5)) := by
  rfl

/-! ## Pinned roots 2 (no `threads=`) and 9 (barrier) -/

private def root2 : Program := PinnedRoots.programs.getD 1 default

private def root2At (b h s d : Nat) := root2.bind
  [(`batch, .integer b), (`heads, .integer h), (`seq_len, .integer s), (`dim, .integer d)]

theorem root2_context (b h s d : Nat) : ((root2At b h s d).bind Program.kernelContext) =
    .ok ⟨[i h, .call `T.ceildiv [.pos (i s), .pos (i 32)], i b], [`bx, `by, `bz], [i 128, i 1, i 1]⟩ := by
  rfl

theorem root2_allocations (b h s d : Nat) : ((root2At b h s d).bind Program.allocations) = .ok [
    ⟨`o, .fragment (.list [i 32, i 32]) (v `T.float16)⟩,
    ⟨`do, .fragment (.list [i 32, i 32]) (v `T.float16)⟩,
    ⟨`acc, .fragment (.list [i 32, i 32]) (v `T.float32)⟩,
    ⟨`delta, .fragment (.list [i 32]) (v `T.float32)⟩] := by
  rfl

private def root9 : Program := PinnedRoots.programs.getD 8 default

private def root9At (bM bN bK : Nat) := root9.bind
  [(`block_M, .integer bM), (`block_N, .integer bN), (`block_K, .integer bK)]

theorem root9_context (bM bN bK : Nat) : ((root9At bM bN bK).bind Program.kernelContext) =
    .ok ⟨[.call `T.ceildiv [.pos (v `N), .pos (i bN)], .call `T.ceildiv [.pos (v `M), .pos (i bM)]],
      [`bx, `by], [i 256, i 1, i 1]⟩ := by
  rfl

set_option maxHeartbeats 4000000 in
theorem root9_allocations (bM bN bK : Nat) : ((root9At bM bN bK).bind Program.allocations) = .ok [
    ⟨`A_shared, .shared (.tuple [i 2, i bM, i bK]) (v `T.float16)⟩,
    ⟨`B_shared, .shared (.tuple [i 2, i bK, i bN]) (v `T.float16)⟩,
    ⟨`C_local, .fragment (.tuple [i bM, i bN]) (v `T.float32)⟩,
    ⟨`mbars, .barrier (.binary .mul (.list [i 128, i 128]) (i 2))⟩] := by
  rfl

/-! ## Admission (coordinator decision Q2 (a′) on #85) -/

private def one : Value := .integer 1
private def launch (ss : List Statement) : Statement := .kernel [.pos one] [`b] ss
-- The returned output that the pinned frontend requires (#959).
private def empty : Statement := .assign (.variable `Z) (.call `T.empty [.pos (.list [one]), .pos (.ident `T.int32)])
private def direct (body : List Statement) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [], [empty, launch body, .ret (.ident `Z)]⟩⟩
private def alloc (c : Name) (args : List Argument) : Statement := .assign (.variable `x) (.call c args)
private def use : Statement := .invoke `T.clear [.pos (.ident `x)]

-- Top level of the launch body: admitted.
example : (direct [alloc `T.alloc_local [.pos one, .pos one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_local [.pos one, .keyword `dtype one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .pos one]]).accepted = true := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .keyword `init one]]).accepted = true := by decide +kernel
-- Both modes admit the same forms.
example : ({ direct [alloc `T.alloc_var [.pos one]] with mode := .tileScale } : Program).accepted = true := by
  decide +kernel
example : ({ direct [alloc `T.alloc_local [.pos one, .pos one]] with mode := .tileScale } : Program).accepted = true := by
  decide +kernel
-- Single-change negatives: nesting, arity, keywords, a string scope or init.
example : (direct [.loop [`i] `range [.pos one] [alloc `T.alloc_local [.pos one, .pos one]]]).accepted = false := by decide +kernel
example : (direct [.branch (.ident `c) [alloc `T.alloc_var [.pos one]] []]).accepted = false := by decide +kernel
example : (direct [.role one [alloc `T.alloc_var [.pos one]]]).accepted = false := by decide +kernel
example : (direct [.assign (.variable `x) (.list [.call `T.alloc_var [.pos one]])]).accepted = false := by decide +kernel
example : (direct [.invoke `T.alloc_var [.pos one]]).accepted = false := by decide +kernel
example : (direct [.assign (.unpack [`x, `y]) (.call `T.alloc_var [.pos one])]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_local [.pos one]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_local [.pos one, .keyword `scope (.string "local")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .pos one, .pos one]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .pos (.string "local.var")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .keyword `init (.string "local.var")]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos one, .keyword `scope (.string "local.var")]]).accepted = false := by decide +kernel
-- In a macro body or the static prelude, with an unadmitted operand, or with a keyword as target.
example : (⟨.tileLang, [], none, .factory ⟨`outer, [], []⟩ [⟨`work, [], [alloc `T.alloc_var [.pos one]]⟩]
    ⟨`inner, [], [launch [.invoke `work []]]⟩ `inner⟩ : Program).accepted = false := by decide +kernel
example : (⟨.tileLang, [], none, .factory ⟨`outer, [], []⟩ [⟨`work, [], [.assign (.variable `y) one]⟩]
    ⟨`inner, [], [launch [.invoke `work []]]⟩ `inner⟩ : Program).accepted = true := by decide +kernel
example : (⟨.tileLang, [], some [], .direct ⟨`outer, [],
    [empty, alloc `T.alloc_var [.pos one], launch [use], .ret (.ident `Z)]⟩⟩ : Program).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos (.call `T.sqrt [.pos one])]]).accepted = false := by decide +kernel
example : (direct [alloc `T.alloc_var [.pos (.call `T.exp2 [.pos one])]]).accepted = true := by decide +kernel
example : (direct [.assign (.variable `if) (.call `T.alloc_var [.pos one])]).accepted = false := by decide +kernel

/-! ## Fail-closed allocation reading -/

/-- The allocation names that `Program.allocations` recognizes are the pinned exports
with the `alloc_` prefix, and the TVM block allocation. -/
example : exportedNames.filter (fun f => f.startsWith "alloc_" || f == "sblock_alloc_buffer") =
    Alloc.allocationExports := by decide +kernel

private def allocs (p : Program) : Bool := (p.allocations).isOk

-- Admitted elsewhere, but #85 maps only top-level allocations: a nested shared buffer is an error.
example : (direct [.loop [`i] `range [.pos one] [alloc `T.alloc_shared [.pos one, .pos one]]]).accepted = true := by
  decide +kernel
example : allocs (direct [.loop [`i] `range [.pos one] [alloc `T.alloc_shared [.pos one, .pos one]]]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_shared [.pos one, .pos one]]) = true := by decide +kernel
-- An allocation inside another call's operands, or inside an allocation's own operands.
example : allocs (direct [.assign (.variable `x) (.call `T.exp2 [.pos (.call `T.alloc_var [.pos one])])]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_shared [.pos (.call `T.alloc_var [.pos one]), .pos one]]) = false := by
  decide +kernel
-- An allocation in a macro or the host prelude.
example : allocs ⟨.tileLang, [], none, .factory ⟨`outer, [], []⟩
    [⟨`work, [], [alloc `T.alloc_shared [.pos one, .pos one]]⟩] ⟨`inner, [], [launch [use]]⟩ `inner⟩ = false := by
  decide +kernel
example : allocs ⟨.tileLang, [], some [], .direct ⟨`outer, [],
    [empty, alloc `T.alloc_shared [.pos one, .pos one], launch [use], .ret (.ident `Z)]⟩⟩ = false := by decide +kernel
-- A rebinding of an allocated name, by assignment, by a loop binder, or a second allocation.
example : allocs (direct [alloc `T.alloc_var [.pos one], .assign (.variable `x) one]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], .assign (.index `x [.atIndex (.integer 0)]) one]) = true := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], .loop [`x] `range [.pos one] [use]]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], alloc `T.alloc_local [.pos one, .pos one]]) = false := by
  decide +kernel
example : allocs (direct [.assign (.variable `b) (.call `T.alloc_var [.pos one])]) = false := by decide +kernel
-- An unknown or excluded form, a string initializer after binding, a TileScale scope.
example : allocs (direct [alloc `T.alloc_tmem [.pos one, .pos one]]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one, .pos (.string "local.var")]]) = false := by decide +kernel
-- Each form keeps its exact operand shape after admission.
example : allocs (direct [alloc `T.alloc_barrier [.pos one]]) = true := by decide +kernel
example : allocs (direct [alloc `T.alloc_barrier [.pos one, .pos one]]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_barrier [.pos one, .keyword `dtype one]]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_fragment [.pos one, .pos one]]) = true := by decide +kernel
example : allocs (direct [alloc `T.alloc_fragment [.pos one]]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_fragment [.pos one, .pos one, .keyword `scope (.string "local.fragment")]]) = false := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_local [.pos one]]) = false := by decide +kernel
-- Rebinding by update or annotation.
example : allocs (direct [alloc `T.alloc_var [.pos one], .update (.variable `x) .add one]) = false := by decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], .update (.index `x [.atIndex (.integer 0)]) .add one]) = true := by
  decide +kernel
example : allocs (direct [alloc `T.alloc_var [.pos one], .annotate `x (.list [one]) (.ident `T.int32)]) = false := by
  decide +kernel
-- An allocated name that is a parameter or a prelude name of the kernel.
private def hosted (params : List Parameter) (pre : List Statement) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, params, empty :: pre ++ [launch [alloc `T.alloc_var [.pos one], use], .ret (.ident `Z)]⟩⟩
example : allocs (hosted [.required `y] [.assign (.variable `z) one]) = true := by decide +kernel
example : allocs (hosted [.required `x] []) = false := by decide +kernel
example : allocs (hosted [] [.assign (.variable `x) one]) = false := by decide +kernel
-- A prelude name bound to a string: admitted, because admission sees only the name, and
-- rejected by `Program.allocations` after binding, where the operand is a scope string.
private def preludeString : Program := tilelang {
  @tilelang.jit def k(A): {
    A: T.Tensor([4], T.float32);
    O = T.empty([1], T.float32);
    s = "local.var";
    with T.Kernel(1) as b: {
      v = T.alloc_var(T.int32, s);
      T.clear(A)
    };
    return O
  }
}
example : preludeString.accepted = true := by decide +kernel
example : ((preludeString.bind []).bind Program.allocations).isOk = false := by decide +kernel
example : ((preludeString.bind []).bind Program.kernelContext).isOk = true := by decide +kernel
private def scopedShared (m : VeriTile.TileLang.Mode) (sc : String) : Program :=
  { direct [alloc `T.alloc_shared [.pos one, .pos one, .keyword `scope (.string sc)]] with mode := m }
example : allocs (scopedShared .tileScale "shared") = true := by decide +kernel
example : allocs (scopedShared .tileScale "shared.dyn") = true := by decide +kernel
example : allocs (scopedShared .tileScale "local") = false := by decide +kernel
example : allocs (scopedShared .tileLang "shared") = false := by decide +kernel

/-! ## Reducer allocation (#1323) -/

private def reducer (keys : List Argument) : Statement := alloc `T.alloc_reducer ([.pos one, .pos one] ++ keys)
private def op (s : String) : Argument := .keyword `op (.string s)
private def rep (s : String) : Argument := .keyword `replication (.string s)
-- `Value` has no decidable equality; compare the recorded `op` and `replication`, and that
-- the shape and dtype are the source operands.
private def readReducer (p : Program) : Option (String × Option String) :=
  match p.allocations with
  | .ok [⟨_, .reducer (.integer 1) (.integer 1) op rep⟩] => some (op, rep)
  | _ => none
-- Admitted at the top of the launch body, with `op`, `replication`, both, or neither.
example : (direct [reducer [op "max"]]).accepted = true := by decide +kernel
example : (direct [reducer []]).accepted = true := by decide +kernel
example : (direct [reducer [rep "all"]]).accepted = true := by decide +kernel
example : (direct [reducer [rep "none", op "min"]]).accepted = true := by decide +kernel
example : (direct [reducer [op "bitxor"]]).accepted = true := by decide +kernel
-- `Program.allocations` records `op` (default `"sum"`) and `replication`.
example : readReducer (direct [reducer [op "max"]]) = some ("max", none) := by decide +kernel
example : readReducer (direct [reducer []]) = some ("sum", none) := by decide +kernel
example : readReducer (direct [reducer [rep "none", op "min"]]) = some ("min", some "none") := by
  decide +kernel
-- Nested in a loop, a branch or another operand.
example : (direct [.loop [`i] `range [.pos one] [reducer [op "sum"]]]).accepted = false := by decide +kernel
example : (direct [.branch (.ident `c) [reducer [op "sum"]] []]).accepted = false := by decide +kernel
example : (direct [.assign (.variable `x) (.list [.call `T.alloc_reducer [.pos one, .pos one]])]).accepted = false := by
  decide +kernel
example : allocs (direct [.loop [`i] `range [.pos one] [reducer [op "sum"]]]) = false := by decide +kernel
-- An unknown keyword, and `op` repeated.
example : (direct [reducer [.keyword `scope (.string "local.reducer")]]).accepted = false := by decide +kernel
example : (direct [reducer [op "sum", op "sum"]]).accepted = false := by decide +kernel
example : allocs (direct [reducer [.keyword `scope (.string "local.reducer")]]) = false := by decide +kernel
-- String operands outside the pinned literals: `op` positional, an unknown `op` or
-- `replication`, a bitwise `op` with the legacy `replication`, and `op` not a literal.
example : (direct [alloc `T.alloc_reducer [.pos one, .pos one, .pos (.string "sum")]]).accepted = false := by
  decide +kernel
example : (direct [reducer [op "prod"]]).accepted = false := by decide +kernel
example : (direct [reducer [rep "some"]]).accepted = false := by decide +kernel
example : (direct [reducer [op "bitand", rep "all"]]).accepted = false := by decide +kernel
example : (direct [reducer [.keyword `op (.ident `o)]]).accepted = false := by decide +kernel
example : allocs (direct [reducer [op "prod"]]) = false := by decide +kernel
-- TileLang mode only: the TileScale pin's reducer is a different fragment buffer.
example : ({ direct [reducer [op "sum"]] with mode := .tileScale } : Program).accepted = false := by decide +kernel
example : allocs ({ direct [reducer [op "sum"]] with mode := .tileScale } : Program) = false := by decide +kernel

/-- A reducer lives in its CTA's fragment space. -/
theorem reducer_space (c : Cta) (t : Nat) :
    (AllocForm.reducer one one "sum" none).space c t = .fragment c ∧
    (AllocForm.reducer one one "sum" none).lifetime = .cta := ⟨rfl, rfl⟩

/-! ### Linked to `T.finalize_reducer` (#88) -/

private def withFinalize (body : List Statement) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [], [empty, launch body, .ret (.ident `Z)]⟩⟩
private def finalize (r : Name) (dst : List Argument := []) : Statement :=
  .invoke `T.finalize_reducer (.pos (.ident r) :: dst)
private def links (p : Program) : Option (List (Name × Option String × Option Name)) :=
  match p.reducerFinalizations with
  | .ok xs => some (xs.map fun (a, c) =>
    (a.name, (match a.form with | .reducer _ _ op _ => some op | _ => none),
      match c.operand? `dst with | some (.ident d) => some d | _ => none))
  | .error _ => none
private def linked : Program := withFinalize [reducer [op "max"], .assign (.variable `d) one,
  .loop [`i] `range [.pos one] [finalize `x [.pos (.ident `d)]]]
example : linked.accepted = true := by decide +kernel
example : links linked = some [(`x, some "max", some `d)] := by decide +kernel
-- Admitted programs whose finalize is not linked: a name that is not a reducer allocation, an
-- operand that is not a name, and a finalize in a macro body.
private def unlinked : List Program := [
  withFinalize [reducer [], finalize `y],
  withFinalize [alloc `T.alloc_fragment [.pos one, .pos one], finalize `x],
  withFinalize [reducer [], .invoke `T.finalize_reducer [.pos one]],
  ⟨.tileLang, [], none, .factory ⟨`outer, [], []⟩ [⟨`work, [.required `r], [finalize `r]⟩]
    ⟨`inner, [], [launch [reducer [], .invoke `work [.pos (.ident `x)]]]⟩ `inner⟩]
example : unlinked.map (·.accepted) = [true, true, true, true] := by decide +kernel
example : unlinked.all (links · |>.isNone) = true := by decide +kernel
example : links (withFinalize [reducer [], finalize `x]) = some [(`x, some "sum", none)] := by
  decide +kernel

/-! ## Thread extents -/

private def threads (x : Value) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [], [empty, .kernel [.pos one, .keyword `threads x] [`b] [use], .ret (.ident `Z)]⟩⟩
example : (threads (.tuple [i 64, i 2])).kernelContext = .ok ⟨[one], [`b], [i 64, i 2, i 1]⟩ := by rfl
example : (threads (.list [i 32])).kernelContext = .ok ⟨[one], [`b], [i 32, i 1, i 1]⟩ := by rfl
example : (threads (i 0)).kernelContext.isOk = false := by decide +kernel
example : (threads (.ident `n)).kernelContext.isOk = false := by decide +kernel
example : (threads (.list [i 1, i 1, i 1, i 1])).kernelContext.isOk = false := by decide +kernel
example : (threads (.list [])).kernelContext.isOk = false := by decide +kernel

#print axioms worked_context
#print axioms worked_allocations
#print axioms worked_spaces
#print axioms read_live
#print axioms read_shared_after_cta
#print axioms read_var_after_thread
#print axioms read_outside_lifetime
#print axioms read_var_other_thread
#print axioms root2_context
#print axioms root2_allocations
#print axioms root9_context
#print axioms root9_allocations
#print axioms reducer_space

end TileLangAllocTests
