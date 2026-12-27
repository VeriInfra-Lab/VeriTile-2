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
-- An iteration binding that no literal rebuilds (here an int64 value) is refused at the stop.
private def bindW : Statement := .assign (.variable `x) (.binary .add (.ident `w) (.integer 1))
example : walk [loop [.ident `n] [bindW, stX]] (frame [(`n, .integer 1), (`w, .int64 3)]) =
    .error Unroll.replayRefusal := by rfl'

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
