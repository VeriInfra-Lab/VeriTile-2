import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 P5. Serial loops whose header the loop cursor evaluates in the frame it reaches them in
(`Scale.Unroll.dynamic?`, `Unroll.dynPlan`), as the pin does: the trip count and the iteration
values of TileScale `9ba8a605` `T.serial(start, stop, step)` with a literal step, evaluated
once, at loop entry. The positive site is the quoted K23 `DD:67`
`for i in T.serial(num_local_experts)`, whose bound is a name; the K27 `DC:52` header
`T.serial(token_end_idx - 1, token_start_idx - 1, -32)` evaluates too, but its body of seven
statements keeps the DL-121 refusal. -/
namespace TileScaleCursorLoopDynamicTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def frame (names : List (Name × Expr.Scalar)) (fixed : List Name := []) : Expr.Frame :=
  ⟨.single default, names, fixed, none⟩
private def cta : Cta := ⟨0, [0]⟩
private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }
private def w : Worker := ⟨ctx, some (0, 0)⟩
private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()
private noncomputable def walk (l : List Statement) (f : Expr.Frame) : Except String (List Statement) :=
  ((Unroll.walkL w [] okChk l [] (.leaf (okChk []) [])).run f).map Prod.snd

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)
private def site : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `i]), .pos (.integer 1), .keyword `dst_pe (.integer 0)]
private def loop (args : List Value) (body : List Statement := [site]) : Statement :=
  .loop [`i] `T.serial (args.map .pos) body
private def units (vs : List Nat) : List Statement := vs.map fun v => Unroll.unit `i v [site]

/-! ## The quoted references -/

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def loopsOf (p : Program) : List Statement := (kernelBody p).flatMap Statement.loops

/-- K23 `DD:67`, with its `DD:68` `T.st` body, as quoted. -/
private def dd67 : Option Statement :=
  (loopsOf VeriTile.Bench.References.NotifyDispatchPatched.programP1).find? fun
    | .loop _ `T.serial [.pos (.ident `num_local_experts)] [.invoke `T.st _] => Bool.true
    | _ => Bool.false
/-- K27 `DC:52`, as quoted. -/
private def dc52 : Option Statement :=
  (loopsOf VeriTile.Bench.References.CachedNotifyCombinePatched.program).find? fun
    | .loop [`token_idx_tail] .. => Bool.true
    | _ => Bool.false

-- K23 `DD:67` is admitted: one `T.st` that binds nothing, a header that reads no buffer and the
-- default step 1. Before #2804 P5 its name bound failed `Unroll.plan?`, which needs literals.
#guard match dd67 with
  | some s => (Unroll.plan? [] s).isNone && (Unroll.dynamic? [] s).isSome
  | none => Bool.false
-- In the rewritten launch (`Nested.rewrittenLaunchAt`) the store hoist binds the memory-reading
-- `DD:68` value first (`MemCut.hoistStores`), so the body has two statements: a site after a
-- local prefix. Since #2804 P5b the walk enters the iteration's scope, so the loop is admitted.
#guard match dd67 with
  | some (.loop bs it args body) =>
    (MemCut.hoistStores body).length == 2 &&
      (Unroll.dynamic? [] (.loop bs it args (MemCut.hoistStores body))).isSome
  | _ => Bool.false
-- K27 `DC:52`: the header evaluates (step `-32` is a literal, no buffer is read), and since
-- #2804 P5b its body of seven statements, with the `DC:56` `T.ld` under a branch, is walked in
-- the iteration's scope.
#guard match dc52 with
  | some s@(.loop _ _ _ body) => match s.loopForm with
    | .ok l => body.length == 7 && !valuesReadMemory (loopValues l) &&
        l.ranges.all (Unroll.literalStep ·.step) && (Unroll.dynamic? [] s).isSome
    | .error _ => Bool.false
  | _ => Bool.false

/-! ## Accepted: the header is evaluated at loop entry -/

-- `T.serial(n)` with `n = 2`: the walk stops before the first of two unit iterations.
example : walk [loop [.ident `n]] (frame [(`n, .integer 2)]) = .ok (units [0, 1]) := by rfl'
-- The K27 `DC:52` header on a one-site body: `T.serial(e - 1, s - 1, -32)` with `s = 0`,
-- `e = 70` visits 69, 37, 5 (`ceildiv(69 - (-1), 32) = 3` iterations).
private def dc52Header : List Value :=
  [.binary .sub (.ident `e) (.integer 1), .binary .sub (.ident `s) (.integer 1), .neg (.integer 32)]
example : walk [loop dc52Header] (frame [(`s, .integer 0), (`e, .integer 70)]) =
    .ok (units [69, 37, 5]) := by rfl'
-- A stepped header `T.serial(a, b, 3)`: 1, 4, 7 below 8.
example : walk [loop [.ident `a, .ident `b, .integer 3]] (frame [(`a, .integer 1), (`b, .integer 8)]) =
    .ok (units [1, 4, 7]) := by rfl'
-- No iteration: the walk goes on past the loop, here to the end.
example : walk [loop [.ident `n]] (frame [(`n, .integer 0)]) = .ok [] := by rfl'
example : walk [loop dc52Header] (frame [(`s, .integer 5), (`e, .integer 5)]) = .ok [] := by rfl'
-- The statements after the loop stay after the iterations.
example : walk [loop [.ident `n], site] (frame [(`n, .integer 1)]) = .ok (units [0] ++ [site]) := by
  rfl'

/-- The unit iterations have the loop's meaning wherever the header evaluates (`dynamic_run`). -/
theorem dynamic_meaning (f : Expr.Frame) (vs : List Nat)
    (hp : Unroll.dynPlan ⟨.serial, [⟨`i, .integer 0, .ident `n, .integer 1⟩], [site]⟩ `i f = .ok vs) :
    (stmtFx w (loop [.ident `n])).run f = (stmtsFx w (Unroll.units `i [site] vs)).run f :=
  Unroll.dynamic_run w (signals := []) (by rfl') hp

/-! ## Refused -/

-- A header that reads a buffer: the pin's C loop re-reads it before every iteration.
#guard (Unroll.dynamic? [] (loop [idx `n [.integer 0]])).isNone
example : walk [loop [idx `n [.integer 0]]] (frame []) = .error Nested.loopRefusal := by rfl'
-- #2804 P5 (option 1B): a side-effect-free constant-in-frame step (`k`, `warps - 1`) is admitted;
-- a zero runtime step is refused by `dynPlan` (`"zero loop step"`), and a memory-reading or
-- call step stays refused by `Unroll.dynamic?`.
#guard (Unroll.dynamic? [] (loop [.integer 0, .ident `n, .ident `k])).isSome
#guard (Unroll.dynamic? [] (loop [.integer 0, .ident `n, .binary .sub (.ident `warps) (.integer 1)])).isSome
#guard (Unroll.dynamic? [] (loop [.integer 0, .ident `n, idx `step_buf [.integer 0]])).isNone
#guard (Unroll.dynamic? [] (loop [.integer 0, .ident `n, .call `T.shuffle_elect [.pos (.integer 32)]])).isNone
example : walk [loop [.integer 0, .ident `n, .ident `k]] (frame [(`n, .integer 6), (`k, .integer 2)]) =
    .ok (units [0, 2, 4]) := by rfl'
-- B1 refusal control (#2994 review 8109539837): a non-literal step evaluating to `≤ 0` (here
-- `k = -2`) is refused at planning because the pin's non-constant step path (`tir.ceildiv`)
-- differs from `Exec.loopPlan` on negative steps (literal `-32` above still uses the sign-aware
-- constant path).
example : walk [loop [.integer 4, .integer 0, .ident `k]] (frame [(`k, .integer (-2))]) =
    .error Unroll.nonPositiveStepRefusal := by rfl'
example : walk [loop [.integer 0, .ident `n, .binary .sub (.ident `warps) (.integer 1)]]
    (frame [(`n, .integer 7), (`warps, .integer 4)]) = .ok (units [0, 3, 6]) := by rfl'
example : walk [loop [.integer 0, .ident `n, .ident `k]] (frame [(`n, .integer 6), (`k, .integer 0)]) =
    .error "zero loop step" := by rfl'
-- Non-blocking control: a `T.alloc_var` scalar region used as a step is refused at planning.
private def dummyRegion : Expr.Scalar :=
  .region { base := ⟨.local cta 0, ⟨"k"⟩, 0⟩, axes := Expr.denseAxes [1], dtype := .int }
example : walk [loop [.integer 0, .ident `n, .ident `k]] (frame [(`n, .integer 6), (`k, dummyRegion)]) =
    .error "expected a signed int32 loop bound" := by rfl'
-- CTA uniformity (DL-120) still refuses a thread-dependent step around a CTA barrier.
#guard match Nested.uniformCheck
    [.assign (.variable `tx) (.call `T.get_thread_binding []),
     .loop [`i] `T.serial [.pos (.integer 0), .pos (.ident `n), .pos (.ident `tx)] [.invoke `T.sync_threads []]] with
  | .error e => e == Nested.divergentRefusal
  | .ok _ => Bool.false
-- A site that binds a name: the walk cannot leave the iteration's scope after it (DL-121).
example : walk [loop [.ident `n]
    [.assign (.variable `old) (.call `T.atom_add [.pos (idx `out [.integer 0]), .pos (.integer 1)])]]
    (frame [(`n, .integer 2)]) = .error Nested.loopRefusal := by rfl'
-- A `T.vectorized` loop and a `while` loop around a site.
#guard (Unroll.dynamic? [] (.loop [`i] `T.vectorized [.pos (.ident `n)] [site])).isNone
example : walk [.whileLoop (.binary .lt (.ident `i) (.ident `n)) [site]] (frame []) =
    .error Nested.loopRefusal := by rfl'
-- A negative iteration value: unit iterations hold natural numbers.
example : walk [loop [.neg (.integer 2), .integer 1]] (frame []) = .error Unroll.valueRefusal := by
  rfl'
-- A shadowed binder, an unbound name, a zero step.
example : walk [loop [.ident `n]] (frame [(`n, .integer 2)] [`i]) =
    .error "duplicate or shadowed loop binder" := by rfl'
example : (walk [loop [.ident `n]] (frame [])).toOption = none := by rfl'
example : walk [loop [.integer 0, .ident `n, .integer 0]] (frame [(`n, .integer 2)]) =
    .error "zero loop step" := by rfl'

/-! ## #2804 P5b: a site after a local prefix in the iteration's scope -/

-- The hoisted `DD:67` shape: the iteration binds `x` (here `i + 1`; in K23 the `DD:68` load),
-- then stores. The walk enters iteration 0's scope, runs the prefix and stops at the site; it
-- has left the scope (only memory escapes, `Exec.iteration`), and the next segment is the unit
-- iteration that rebinds `x` to its value before the site, then the remaining iterations.
private def bindX : Statement := .assign (.variable `x) (.binary .add (.ident `i) (.integer 1))
private def stX : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `i]), .pos (.ident `x), .keyword `dst_pe (.integer 0)]
example : walk [loop [.ident `n] [bindX, stX]] (frame [(`n, .integer 2)]) =
    .ok [Unroll.unit `i 0 [.assign (.variable `x) (.integer 1), stX], Unroll.unit `i 1 [bindX, stX]] := by
  rfl'
-- The rebuilt unit iteration is a stop: its prefix is replayable and its site binds nothing.
#guard Unroll.stop [] (Unroll.unit `i 0 [.assign (.variable `x) (.integer 1), stX])
-- An iteration that reaches no site (here the branch is not taken) leaves the scope and the
-- walk goes on with the next iteration, which stops at the site.
private def onOne : Statement := .branch (.binary .eq (.ident `i) (.integer 1)) [site] []
example : walk [loop [.ident `n] [onOne]] (frame [(`n, .integer 2)]) =
    .ok [Unroll.unit `i 1 [site]] := by rfl'
-- The K27 `DC:52` shape: a prefix, the site under a branch, and a rest of the iteration. The
-- walk stops at the site; the rest runs in the next segment, in the rebuilt scope.
private def restY : Statement := .assign (.variable `y) (.ident `x)
example : walk [loop [.ident `n] [bindX, .branch (.boolean Bool.true) [stX] [], restY]]
    (frame [(`n, .integer 1)]) =
    .ok [Unroll.unit `i 0 [.assign (.variable `x) (.integer 1), stX, restY]] := by rfl'
-- With a negative prefix value the rebinding is a negated literal.
private def bindM : Statement := .assign (.variable `x) (.binary .sub (.ident `i) (.integer 1))
example : walk [loop [.ident `n] [bindM, stX]] (frame [(`n, .integer 1)]) =
    .ok [Unroll.unit `i 0 [.assign (.variable `x) (.neg (.integer 1)), stX]] := by rfl'
-- #2804 P5 (option 1A): an `.int64` iteration binding is rebuilt from an enclosing `.int64`
-- variable (`w - w` + base `2^30` limbs) without reading memory.
private def bindW : Statement := .assign (.variable `x) (.binary .add (.ident `w) (.integer 1))
private def rebuilt4 : Value :=
  .binary .add (.binary .sub (.ident `w) (.ident `w)) (.integer 4)
example : walk [loop [.ident `n] [bindW, stX]] (frame [(`n, .integer 1), (`w, .int64 3)]) =
    .ok [Unroll.unit `i 0 [.assign (.variable `x) rebuilt4, stX]] := by rfl'
#guard Unroll.stop [] (Unroll.unit `i 0 [.assign (.variable `x) rebuilt4, stX])
-- Replaying the rebuilt `.int64` prefix recovers the exact `.int64 4` and negative `.int64 (-4)` values.
example : (Expr.eval (frame [(`w, .int64 3)]) rebuilt4) = .ok (.int64 4) := by rfl'
private def rebuiltNeg4 : Value :=
  .binary .add (.binary .sub (.ident `w) (.ident `w)) (.neg (.integer 4))
example : walk [loop [.ident `n] [bindW, stX]] (frame [(`n, .integer 1), (`w, .int64 (-5))]) =
    .ok [Unroll.unit `i 0 [.assign (.variable `x) rebuiltNeg4, stX]] := by rfl'
example : (Expr.eval (frame [(`w, .int64 (-5))]) rebuiltNeg4) = .ok (.int64 (-4)) := by rfl'

-- B2 / M2 (#2996 review 8110136596): exercise the base-2^30 limb branch of `int64Lit` across
-- edge values (`-2^63`, `2^63 - 1`, `±2^31`, `±(2^31 - 1)`, `2^40 + 12345`, `-2^47 - 99`, `0`).
private def replayInt64RoundTrip (z : Int) : Bool :=
  match Unroll.replayWith? [(`w, .int64 7)] `i [(`x, .int64 z)] with
  | some [.assign (.variable `x) v] =>
    match Expr.eval (frame [(`w, .int64 7)]) v with
    | .ok (.int64 z') => z' == z
    | _ => Bool.false
  | _ => Bool.false

#guard replayInt64RoundTrip (-(2^63 : Int))
#guard replayInt64RoundTrip ((2^63 : Int) - 1)
#guard replayInt64RoundTrip (-(2^31 : Int))
#guard replayInt64RoundTrip (2^31 : Int)
#guard replayInt64RoundTrip (-((2^31 : Int) - 1))
#guard replayInt64RoundTrip ((2^31 : Int) - 1)
#guard replayInt64RoundTrip ((2^40 : Int) + 12345)
#guard replayInt64RoundTrip (-(2^47 : Int) - 99)
#guard replayInt64RoundTrip 0

-- Int64 refusal controls (non-blocking review note): with no enclosing int64 witness, or when
-- the only int64 binding is the loop binder `i`, `replayWith?` returns `none` (and the walk
-- refuses with `Unroll.replayRefusal`).
#guard (Unroll.replayWith? [(`n, .integer 1)] `i [(`x, .int64 4)]).isNone
#guard (Unroll.replayWith? [(`i, .int64 7)] `i [(`x, .int64 4)]).isNone
-- Negative control: an iteration binding whose scalar type cannot be rebuilt (here a float scalar)
-- is still refused with `Unroll.replayRefusal`.
private def bindFloat : Statement := .assign (.variable `x) (.ident `z)
example : walk [loop [.ident `n] [bindFloat, stX]] (frame [(`n, .integer 1), (`z, .float .real ⊥)]) =
    .error Unroll.replayRefusal := by rfl'

/-! ## #2804 P5 (option 1A): nested unit-iteration stack for nested `T.serial` loops -/

private def bindY : Statement := .assign (.variable `y) (.binary .add (.ident `x) (.ident `j))
private def stXY : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `y]), .pos (.ident `x), .keyword `dst_pe (.integer 0)]
private def innerLoop (m : Value) : Statement :=
  .loop [`j] `T.serial [.pos m] [bindY, stXY]
private def outerLoop (n m : Value) : Statement :=
  .loop [`i] `T.serial [.pos n] [bindX, innerLoop m]

-- 2-deep nested `T.serial`: walking enters the outer iteration, runs `bindX`, enters the inner
-- iteration, runs `bindY`, and stops at `stXY` wrapped in a 2-deep nested unit stack.
private def nestedStop2 : Statement :=
  Unroll.unit `i 0
    [.assign (.variable `x) (.integer 1),
     Unroll.unit `j 0 [.assign (.variable `y) (.integer 1), stXY],
     Unroll.unit `j 1 [bindY, stXY]]

example : walk [outerLoop (.ident `n) (.ident `m)]
    (frame [(`n, .integer 2), (`m, .integer 2)]) =
    .ok [nestedStop2, Unroll.unit `i 1 [bindX, innerLoop (.ident `m)]] := by rfl'

-- Both the outer and inner unit iterations are recognized by `Unroll.unitHead?` and `Unroll.stop`.
#guard Unroll.stop [] nestedStop2
#guard (Unroll.unitHead? [] nestedStop2).isSome

-- 3-deep nested `T.serial` (the K28 `DC:308` → `DC:310` → `DC:311` depth after `VectorizedDesugar`):
private def st3 : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `k]), .pos (.integer 1), .keyword `dst_pe (.integer 0)]
private def nest3 : Statement :=
  .loop [`i] `T.serial [.pos (.integer 1)]
    [.loop [`j] `T.serial [.pos (.integer 1)]
      [.loop [`k] `T.serial [.pos (.integer 2)] [st3]]]

private def nestedStop3 : Statement :=
  Unroll.unit `i 0
    [Unroll.unit `j 0
      [Unroll.unit `k 0 [st3], Unroll.unit `k 1 [st3]]]

example : walk [nest3] (frame []) = .ok [nestedStop3] := by rfl'
#guard Unroll.stop [] nestedStop3

-- `Unroll.cutIn` recurses through the nested unit stack (`cutIn_unit_nested` + `cutIn_unit`):
-- stepping `nestedStop2` reduces to resolving `stXY` inside the inner scope and wrapping every
-- continuation through nested `exitAt`.
private def outBase : Addr := ⟨.global 0, ⟨"out"⟩, 0⟩
private def outRegion : Expr.Scalar := .region ⟨outBase, [⟨8, 1⟩], .int, Bool.false⟩
private def nestedFrame : Expr.Frame :=
  frame [(`n, .integer 2), (`m, .integer 2), (`out, outRegion)]
private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def innerStop : Statement :=
  Unroll.unit `j 0 [.assign (.variable `y) (.integer 1), stXY]
private def outerPrefix : List Statement := [.assign (.variable `x) (.integer 1)]
private def innerPrefix : List Statement := [.assign (.variable `y) (.integer 1)]
private def outerAfter : List Statement := [Unroll.unit `i 1 [bindX, innerLoop (.ident `m)]]
private def innerAfter : List Statement := [Unroll.unit `j 1 [bindY, stXY]]

private def gOuter : Expr.Frame :=
  frame [(`x, .integer 1), (`i, .integer 0), (`n, .integer 2), (`m, .integer 2), (`out, outRegion)] [`i]
private def gInner : Expr.Frame :=
  frame [(`y, .integer 1), (`j, .integer 0), (`x, .integer 1), (`i, .integer 0),
    (`n, .integer 2), (`m, .integer 2), (`out, outRegion)] [`j, `i]

private theorem inner_unitHead :
    Unroll.unitHead? [] innerStop = some (`j, 0, innerPrefix, stXY, []) :=
  Unroll.unit_stop (i := `j) (v := 0) (Rb := innerPrefix) (t := stXY) (S := [])
    (by decide) rfl rfl rfl

private theorem outer_unitHead :
    Unroll.unitHead? [] nestedStop2 = some (`i, 0, outerPrefix, innerStop, innerAfter) :=
  Unroll.unit_stop_nested (i := `i) (v := 0) (Rb := outerPrefix) (t := innerStop) (S := innerAfter)
    (by decide) rfl (by rw [inner_unitHead]; rfl)

theorem nested_cutIn_isOk_eq (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (Unroll.cutIn w layout
      (Cursor.start nestedFrame [nestedStop2, Unroll.unit `i 1 [bindX, innerLoop (.ident `m)]] [])
      nestedFrame).isOk =
    ((Cursor.start gInner [] []).resolveCut stXY w.agent layout).isOk := by
  have h1 := Unroll.cutIn_unit_nested w layout
    (p := Cursor.start nestedFrame [nestedStop2, Unroll.unit `i 1 [bindX, innerLoop (.ident `m)]] [])
    (f := nestedFrame) (g := gOuter) (s := nestedStop2) (ss := outerAfter)
    (i := `i) (v := 0) (Rb := outerPrefix) (t := innerStop) (S := innerAfter)
    rfl rfl outer_unitHead
    (by show (Unroll.unitHead? [] innerStop).isSome = Bool.true; rw [inner_unitHead]; rfl)
    rfl (by rfl')
  have h2 := Unroll.cutIn_unit w layout
    (p := Cursor.start gOuter (innerStop :: innerAfter) [])
    (f := gOuter) (g := gInner) (s := innerStop) (ss := innerAfter)
    (i := `j) (v := 0) (Rb := innerPrefix) (t := stXY) (S := [])
    rfl rfl inner_unitHead (Unroll.unitHead_site rfl) rfl (by rfl')
  change (Unroll.cutIn w layout
      (Cursor.start nestedFrame [nestedStop2, Unroll.unit `i 1 [bindX, innerLoop (.ident `m)]] [])
      nestedFrame).isOk = _
  rw [h1]
  have hsig : (Cursor.start nestedFrame [nestedStop2, Unroll.unit `i 1 [bindX, innerLoop (.ident `m)]] []).signals = [] := rfl
  rw [hsig, h2]
  have hsig2 : (Cursor.start gOuter (innerStop :: innerAfter) []).signals = [] := rfl
  rw [hsig2]
  cases (Cursor.start gInner [] []).resolveCut stXY w.agent layout <;> rfl

-- B2 / M3 (#2996 review 8110136596): pin the exact continuation `todo` that `Unroll.cutIn`
-- produces on `nestedStop2 :: outerAfter`, verifying that BOTH the inner rest (`innerAfter`) and
-- the outer rest (`outerAfter`) are preserved in source order (turning mutation M3 RED if
-- `exitAt f g i v Rb ss` drops `ss`).
private def cutNextTodo (e : Except String (Next (Except String Cursor))) :
    Except String (List Statement) :=
  match e with
  | .ok (.emitGroup _ _ k) => (k []).map (·.todo)
  | .ok .finish => .error "unexpected finish"
  | .error msg => .error msg

open private mapNext from VeriTile.TileLang.Scale.CursorLoop

-- Local-PE store (`dst_pe = -1` default) so `resolveCut` succeeds and returns the continuation
-- cursor wrapped through BOTH inner and outer `Unroll.exitAt` calls.
private def stXYLocal : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `y]), .pos (.ident `x)]
private def innerStopLocal : Statement :=
  Unroll.unit `j 0 [.assign (.variable `y) (.integer 1), stXYLocal]
private def nestedStop2Local : Statement :=
  Unroll.unit `i 0
    [.assign (.variable `x) (.integer 1),
     innerStopLocal,
     Unroll.unit `j 1 [bindY, stXYLocal]]
private def innerAfterLocal : List Statement := [Unroll.unit `j 1 [bindY, stXYLocal]]

private theorem innerLocal_unitHead :
    Unroll.unitHead? [] innerStopLocal = some (`j, 0, innerPrefix, stXYLocal, []) :=
  Unroll.unit_stop (i := `j) (v := 0) (Rb := innerPrefix) (t := stXYLocal) (S := [])
    (by decide) rfl rfl rfl

private theorem outerLocal_unitHead :
    Unroll.unitHead? [] nestedStop2Local = some (`i, 0, outerPrefix, innerStopLocal, innerAfterLocal) :=
  Unroll.unit_stop_nested (i := `i) (v := 0) (Rb := outerPrefix) (t := innerStopLocal)
    (S := innerAfterLocal) (by decide) rfl (by rw [innerLocal_unitHead]; rfl)

private def stXYEvent : Event :=
  Event.access .store ⟨.global 0, ⟨"out"⟩, 1⟩ .plain

private def nestedExpectedTodoLocal : List Statement :=
  Unroll.unit `i 0 (outerPrefix ++ [Unroll.unit `j 0 innerPrefix] ++ innerAfterLocal) :: outerAfter

theorem nested_cutIn_next_todo :
    cutNextTodo (Unroll.cutIn w emptyLayout
      (Cursor.start nestedFrame (nestedStop2Local :: outerAfter) []) nestedFrame) =
    .ok nestedExpectedTodoLocal := by
  have h1 := Unroll.cutIn_unit_nested w emptyLayout
    (p := Cursor.start nestedFrame (nestedStop2Local :: outerAfter) [])
    (f := nestedFrame) (g := gOuter) (s := nestedStop2Local) (ss := outerAfter)
    (i := `i) (v := 0) (Rb := outerPrefix) (t := innerStopLocal) (S := innerAfterLocal)
    rfl rfl outerLocal_unitHead
    (by show (Unroll.unitHead? [] innerStopLocal).isSome = Bool.true; rw [innerLocal_unitHead]; rfl)
    rfl (by rfl')
  have h2 := Unroll.cutIn_unit w emptyLayout
    (p := Cursor.start gOuter (innerStopLocal :: innerAfterLocal) [])
    (f := gOuter) (g := gInner) (s := innerStopLocal) (ss := innerAfterLocal)
    (i := `j) (v := 0) (Rb := innerPrefix) (t := stXYLocal) (S := [])
    rfl rfl innerLocal_unitHead (Unroll.unitHead_site rfl) rfl (by rfl')
  have hsig1 : (Cursor.start nestedFrame (nestedStop2Local :: outerAfter) []).signals = [] := rfl
  have hsig2 : (Cursor.start gOuter (innerStopLocal :: innerAfterLocal) []).signals = [] := rfl
  rw [h1, hsig1, h2, hsig2]
  have hres : (Cursor.start gInner [] []).resolveCut stXYLocal w.agent emptyLayout =
      .ok (.emitGroup ⟨w.agent, stXYEvent, .store (VeriTile.Triton.MemCell.of .int (1 : Int))⟩ []
        fun _ => .ok (Cursor.start gInner [] [])) := by rfl'
  rw [hres]
  simp only [Functor.map, Except.map, mapNext, Function.comp, cutNextTodo, bind, Except.bind,
    Unroll.exitAt, Unroll.exitTo, Cursor.start]
  rfl

-- Quoted K28 (`CombinePatched.programP1`) nested `T.serial` inventory rows (B1):
-- Mechanism landed here; cleared together with `#2993` (`VectorizedDesugar`), `#2994`
-- (`constantStep`), and `#2999` (`dynamicCells?`):
-- * `K28.37/38` (`DC:330`) clears `Unroll.dynamic?` directly (enclosing `DC:276` uses `#2994`).
-- * `K28.29/30` (`DC:308`) and `K28.31/32` (`DC:310/321`) clear `Unroll.dynamic?` and walk to a
--   2-deep nested `unitHead?` stop once `T.vectorized` is desugared (`#2993`).
private def desugarVec : Statement → Statement
  | .loop bs it args body =>
    .loop bs (if it == `T.vectorized then `T.serial else it) args (body.map desugarVec)
  | .branch c yes no => .branch c (yes.map desugarVec) (no.map desugarVec)
  | .whileLoop c body => .whileLoop c (body.map desugarVec)
  | .kernel g ps body => .kernel g ps (body.map desugarVec)
  | .role n body => .role n (body.map desugarVec)
  | s => s

private def k28Loops : List Statement :=
  loopsOf VeriTile.Bench.References.CombinePatched.programP1

private def dc330 : Option Statement :=
  k28Loops.find? fun
    | .loop [`i] `T.serial [.pos (.ident `num_topk_ranks)]
        (.assign (.variable `weight) (.call `T.alloc_var _) :: _) => Bool.true
    | _ => Bool.false

private def dc308 : Option Statement :=
  k28Loops.find? fun
    | .loop [`i] `T.serial [.pos (.ident `lane_id), _, .pos (.integer 32)] _ => Bool.true
    | _ => Bool.false

private def dc310 : Option Statement :=
  k28Loops.find? fun
    | .loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
        [.loop [`k] `T.vectorized [.pos (.integer 8)] [.invoke `T.ld _]] => Bool.true
    | _ => Bool.false

-- Exact quoted AST of K28 `DC:310` (`for j in T.serial(num_topk_ranks): for k in T.vectorized(8): T.ld(...)`),
-- verified byte-for-byte against `CombinePatched.programP1` (`dc310 == some dc310Quoted`).
private def dc310Ld : Statement :=
  .invoke `T.ld
    [.pos (idx `channel_x_buffers
      [.ident `responsible_channel, idx `topk_ranks [.ident `j], idx `slot_indices [.ident `j],
       .binary .add (.binary .mul (.ident `i) (.integer 8)) (.ident `k)]),
     .pos (idx `recv_value [.ident `j, .ident `k]),
     .keyword `nc (.boolean Bool.true)]

private def dc310InnerSerial : Statement :=
  .loop [`k] `T.serial [.pos (.integer 8)] [dc310Ld]

private def dc310Quoted : Statement :=
  .loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
    [.loop [`k] `T.vectorized [.pos (.integer 8)] [dc310Ld]]

#guard dc310 == some dc310Quoted

-- B1 live nested walk of quoted `DC:310` (desugared): reaches a 2-deep nested `unitHead?` stop
-- peeling outer `j = 0` and inner `k = 0` down to `dc310Ld`, keeping `k = 1..7` and `j = 1`!
private def dc310NestedStop : Statement :=
  Unroll.unit `j 0 ([0, 1, 2, 3, 4, 5, 6, 7].map fun k => Unroll.unit `k k [dc310Ld])

private def dc310Desugared : Statement :=
  .loop [`j] `T.serial [.pos (.ident `num_topk_ranks)] [dc310InnerSerial]

#guard desugarVec dc310Quoted == dc310Desugared

example : walk [dc310Desugared] (frame [(`num_topk_ranks, .integer 2)]) =
    .ok [dc310NestedStop, Unroll.unit `j 1 [dc310InnerSerial]] := by rfl'

-- Both outer (`j = 0`) and inner (`k = 0`) peels succeed via `Unroll.unitHead?` down to `dc310Ld`.
#guard match Unroll.unitHead? [] dc310NestedStop with
  | some (`j, 0, [], inner, restJ) =>
    restJ.length == 7 &&
    match Unroll.unitHead? [] inner with
    | some (`k, 0, [], t, []) => t == dc310Ld
    | _ => Bool.false
  | _ => Bool.false

#guard match dc330 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false
#guard match dc310 with
  | some s => (Unroll.dynamic? [] (desugarVec s)).isSome
  | none => Bool.false
#guard match dc308 with
  | some s => (Unroll.dynamic? [] (desugarVec s)).isSome
  | none => Bool.false

-- The bridge to `Nested.program` (`Unroll.program_eq_nested`) applies to statements with no loop
-- hiding a site, at any depth.
#guard !Macro.anyNestedList (Unroll.loopHides []) [site, .branch (.boolean Bool.true) [site] []]
#guard Macro.anyNestedList (Unroll.loopHides []) [.branch (.boolean Bool.true) [loop [.ident `n]] []]

/-! ## #2943 review follow-up: CTA uniformity (DL-120) of an evaluated header -/

-- A CTA barrier inside an evaluated-header loop whose bound depends on the thread is refused
-- by `uniformCheck`; with a bound that every thread shares, the same loop passes.
private def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
private def syncIn (bound : Value) : Statement := .loop [`i] `T.serial [.pos bound] [.invoke `T.sync_threads []]
#guard (Unroll.dynamic? [] (syncIn (.ident `tx))).isSome
#guard match Nested.uniformCheck [tid, syncIn (.ident `tx)] with
  | .error e => e == Nested.divergentRefusal
  | .ok _ => Bool.false
#guard match Nested.uniformCheck [tid, syncIn (.ident `n)] with
  | .ok _ => Bool.true
  | .error _ => Bool.false

/-! ## #2804 P5 (option 1B): quoted K25/K26/K28 constant-in-frame step loops -/

private def k25Loops := loopsOf VeriTile.Bench.References.DispatchPatched.programP1P2
private def k26Loops := loopsOf VeriTile.Bench.References.CachedDispatchPatched.programP1
private def k28Loops := loopsOf VeriTile.Bench.References.CombinePatched.programP1

-- K25.17 / K25.18 (`DD:467`): `T.serial(recv_warp_id_in_rank, num_cur_recv_tokens, num_warps_per_rank)`
private def k25Dd467 : Option Statement :=
  k25Loops.find? fun
    | .loop [`chunk_idx] `T.serial [_, _, .pos (.ident `num_warps_per_rank)] _ => Bool.true
    | _ => Bool.false

-- K25.19 / K25.20 (`DD:481`): `T.serial(cached_channel_head_idx + recv_thread_id_in_rank, cached_channel_tail_idx, num_threads_per_rank)`
private def k25Dd481 : Option Statement :=
  k25Loops.find? fun
    | .loop [`chunk_idx] `T.serial [_, _, .pos (.ident `num_threads_per_rank)] _ => Bool.true
    | _ => Bool.false

-- K26.16 / K26.17 (`DD:709`): `T.serial(recv_warp_id_in_rank, num_cur_recv_tokens, num_warps_per_rank)`
private def k26Dd709 : Option Statement :=
  k26Loops.find? fun
    | .loop [`chunk_idx] `T.serial [_, _, .pos (.ident `num_warps_per_rank)] _ => Bool.true
    | _ => Bool.false

-- K26.18 / K26.19 (`DD:722`): `T.serial(cached_channel_head_idx + recv_thread_id_in_rank, cached_channel_tail_idx, num_threads_per_rank)`
private def k26Dd722 : Option Statement :=
  k26Loops.find? fun
    | .loop [`chunk_idx] `T.serial [_, _, .pos (.ident `num_threads_per_rank)] _ => Bool.true
    | _ => Bool.false

-- K28.6 / K28.7 (`DC:183`): `T.serial(send_warp_id_in_rank, num_round_tokens, warps_per_rank)`
private def k28Dc183 : Option Statement :=
  k28Loops.find? fun
    | .loop [`i] `T.serial [_, _, .pos (.ident `warps_per_rank)] _ => Bool.true
    | _ => Bool.false

-- K28.19 / K28.20 (`DC:276`): `T.serial(token_start_idx + warp_id - 1, token_end_idx, warps - 1)`
private def k28Dc276 : Option Statement :=
  k28Loops.find? fun
    | .loop [`token_idx] `T.serial [_, _, .pos (.binary .sub (.ident `warps) (.integer 1))] _ => Bool.true
    | _ => Bool.false

-- All six quoted K25/K26/K28 symbolic-step loops satisfy `Unroll.constantStep` (failing the old
-- `Unroll.literalStep`), and are admitted by `Unroll.dynamic?`!
#guard match k25Dd467 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false
#guard match k25Dd481 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false
#guard match k26Dd709 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false
#guard match k26Dd722 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false
#guard match k28Dc183 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false
#guard match k28Dc276 with
  | some s => (Unroll.dynamic? [] s).isSome
  | none => Bool.false

#axiomsClean Unroll.literalStep_implies_constantStep

end TileScaleCursorLoopDynamicTests
