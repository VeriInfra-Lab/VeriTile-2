import VeriTile.TileLang.Scale.ScalarAlloc
import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.UniformCells
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 P1/P2 gap 1: zero-move normalization `Scale.ScalarAlloc.execAlloc` / `execAllocs`,
wired into `Nested.withAllocs` / `Nested.entry`, admitting non-`int32` `T.alloc_var`
(`"int64"` at K25 `DD:382` `idx_value`, `"float32"` at K25 `DD:394` `weight_value` and K28
`DC:206`/`DC:332` `weight` + `DC:329` `weight_sum`, `"bool"` at K28 `DC:244` `retired`) in
`Exec.allocate` without modifying `VeriTile/TileLang/Exec/Stmt.lean`. Note: K28 rows clear
end-to-end only after gap 2 (shaped `T.alloc_local` inside `DC:276`). -/

namespace TileScaleScalarAllocTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta : Cta := ⟨0, [0]⟩
private def σ0 : DistState :=
  ⟨1, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩
private def f0 : Expr.Frame := ⟨σ0, [], [], none⟩
private def st (n : Name) : String := n.toString

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

private def varAlloc (n : Name) (ty : String) : Allocation := ⟨n, .var (.string ty) none⟩

/-! ## Before vs after `ScalarAlloc.execAlloc` on `"int64"`, `"float32"`, `"bool"` -/

-- Before normalization, `Exec.allocate` refuses non-`int32` `.var` records.
#guard errorOf (Exec.allocate st cta f0 (varAlloc `idx_value "int64") (some 0)) ==
  "expected a shaped element allocation"
#guard errorOf (Exec.allocate st cta f0 (varAlloc `weight_value "float32") (some 0)) ==
  "expected a shaped element allocation"
#guard errorOf (Exec.allocate st cta f0 (varAlloc `retired "bool") (some 0)) ==
  "expected a shaped element allocation"

-- After `ScalarAlloc.execAlloc`, `Exec.allocate` admits `"int64"` (K25 `DD:382` `idx_value`),
-- `"float32"` (K25 `DD:394` `weight_value`; K28 `DC:206`/`DC:332` `weight`, `DC:329` `weight_sum`),
-- and `"bool"` (K28 `DC:244` `retired`) with the exact 1-element thread-local region and dtype.
#guard match Exec.allocate st cta f0 (ScalarAlloc.execAlloc (varAlloc `idx_value "int64")) (some 0) with
  | .ok f => match f.names.lookup `idx_value with
    | some (.region r) => r.dtype == .int && r.int64 == Bool.true &&
        r.axes == Expr.denseAxes [1] && r.base.space == .local cta 0
    | _ => Bool.false
  | .error _ => Bool.false

#guard match Exec.allocate st cta f0 (ScalarAlloc.execAlloc (varAlloc `weight_value "float32")) (some 0) with
  | .ok f => match f.names.lookup `weight_value with
    | some (.region r) => r.dtype == .fp32 && r.int64 == Bool.false &&
        r.axes == Expr.denseAxes [1] && r.base.space == .local cta 0
    | _ => Bool.false
  | .error _ => Bool.false

#guard match Exec.allocate st cta f0 (ScalarAlloc.execAlloc (varAlloc `retired "bool")) (some 0) with
  | .ok f => match f.names.lookup `retired with
    | some (.region r) => r.dtype == .bool && r.int64 == Bool.false &&
        r.axes == Expr.denseAxes [1] && r.base.space == .local cta 0
    | _ => Bool.false
  | .error _ => Bool.false

-- `int32` `.var` records are untouched (`execAlloc a = a`) and still allocate cleanly.
#guard ScalarAlloc.execAlloc (varAlloc `x "int32") == varAlloc `x "int32"
#guard (Exec.allocate st cta f0 (ScalarAlloc.execAlloc (varAlloc `x "int32")) (some 0)).isOk

-- Every `T.alloc_var` record on K25 (`DispatchPatched.programP1P2.threadBody`, including
-- `idx_value : int64` and `weight_value : float32`) allocates cleanly through `Exec.allocate`
-- after `ScalarAlloc.execAllocs`.
#guard match VeriTile.Bench.References.DispatchPatched.programP1P2.threadBody with
  | .ok tb =>
    let vars := tb.allocs.filter fun a => a.form matches .var ..
    vars.any (fun a => a.name == `idx_value) &&
    vars.any (fun a => a.name == `weight_value) &&
    (ScalarAlloc.execAllocs vars).all fun a =>
      (Exec.allocate st cta f0 a (some 0)).isOk
  | .error _ => Bool.false

/-! ## Wiring through `Nested.launchBody` / `Nested.entry` and `UniformCells` preservation -/

-- A K25-shaped body declaring `idx_value = T.alloc_var("int64")` and `retired = T.alloc_var("bool")`:
-- `Nested.launchBody` keeps the `.var` records (so `Cells.scalarCells` still sees both), while
-- `Nested.entry` applies `ScalarAlloc.execAllocs` so `Exec.allocate` succeeds on every thread.
private def nonInt32Body : List Statement :=
  [.assign (.variable `idx_value) (.call `T.alloc_var [.pos (.string "int64")]),
   .assign (.variable `idx_value) (.integer 7),
   .assign (.variable `retired) (.call `T.alloc_var [.pos (.string "bool")]),
   .assign (.variable `retired) (.boolean Bool.true)]

private def mkArgs : ScaleArgs where
  rank := 0
  numRanks := 2
  cta := cta
  grid := [1]
  binders := [`bx]
  threads := [32, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := []
  allocs := []
  support := Ops.supportConservative

#guard match Nested.launchBody [] nonInt32Body with
  | .ok (some allocs, code) =>
    -- `Cells.scalarCells` still sees both `.var` records on `launchBody`'s raw `allocs`.
    (Nested.Cells.scalarCells allocs).contains `idx_value &&
    (Nested.Cells.scalarCells allocs).contains `retired &&
    -- `Nested.entry` normalizes them for `Exec.allocate`, so allocating both cells and
    -- stepping the lowered stores + reads succeeds with the exact int64 and bool values!
    let w := (Nested.entry (some allocs) mkArgs).worker
    match w.allocs.foldlM (fun f a => Exec.allocate w.storage w.cta f a w.tid w.consts) f0 with
    | .ok f1 =>
      match code.foldlM (fun f s =>
          match s with
          | .assign (.variable _) (.call `T.alloc_var _) => pure f
          | _ => Expr.step f s) f1 with
      | .ok f2 =>
        match Expr.eval f2 (.index `idx_value [.atIndex (.integer 0)]),
              Expr.eval f2 (.index `retired [.atIndex (.integer 0)]) with
        | .ok (.int64 7), .ok (.boolean Bool.true) => Bool.true
        | _, _ => Bool.false
      | .error _ => Bool.false
    | .error _ => Bool.false
  | _ => Bool.false

/-! ## Read-before-write behavior (F14 / P1 `zeroDecls` and loop refusal) -/

private def runLaunchBody (body : List Statement) : Except String (Option Expr.Scalar) := do
  let (some allocs, code) ← Nested.launchBody [] body | throw "no allocs"
  let w := (Nested.entry (some allocs) mkArgs).worker
  let f1 ← w.allocs.foldlM (fun f a => Exec.allocate w.storage w.cta f a w.tid w.consts) f0
  let f2 ← code.foldlM (fun f s => match s with
    | .assign (.variable _) (.call `T.alloc_var _) => pure f
    | _ => Expr.step f s) f1
  pure (f2.names.lookup `out)

-- Outside a loop, `Scale.scopedBody` inserts `zeroDecls` before a read-before-write; after
-- `ScalarAlloc.execAllocs` normalization at `Nested.entry`, `"int64"` reads back `0 : int64`,
-- `"bool"` reads back `false`, and `"float32"` allocates cleanly then stops at the float-model
-- boundary when `floats = none`.
private def rbwOutside (ty : String) : List Statement :=
  [.assign (.variable `v) (.call `T.alloc_var [.pos (.string ty)]),
   .assign (.variable `out) (.ident `v)]

#guard match runLaunchBody (rbwOutside "int64") with
  | .ok (some (.int64 0)) => Bool.true
  | _ => Bool.false
#guard match runLaunchBody (rbwOutside "bool") with
  | .ok (some (.boolean Bool.false)) => Bool.true
  | _ => Bool.false
#guard errorOf (runLaunchBody (rbwOutside "float32")) ==
  "floating-point evaluation needs Program.evalFloatThread"

-- Inside a loop, a read-before-write of a non-`int32` `T.alloc_var` is still refused by
-- `Scale.scopedBody` / `Nested.launchBody` with `Scale.scalarReadBeforeStore`.
private def rbwInLoop (ty : String) : List Statement :=
  [.assign (.variable `v) (.call `T.alloc_var [.pos (.string ty)]),
   .loop [`i] `T.serial [.pos (.integer 2)] [.assign (.variable `out) (.ident `v)]]

#guard errorOf (Nested.launchBody [] (rbwInLoop "int64")) == "scalar read before its first store: v"
#guard errorOf (Nested.launchBody [] (rbwInLoop "bool")) == "scalar read before its first store: v"
#guard errorOf (Nested.launchBody [] (rbwInLoop "float32")) == "scalar read before its first store: v"

/-! ## Refusal controls -/

-- Unsupported dtype (`"int8"`, `"complex64"`) is still refused by `Exec.allocate`.
#guard errorOf (Exec.allocate st cta f0 (ScalarAlloc.execAlloc (varAlloc `bad "int8")) (some 0)) ==
  "unsupported tensor dtype"
#guard errorOf (Exec.allocate st cta f0 (ScalarAlloc.execAlloc (varAlloc `bad "complex64")) (some 0)) ==
  "unsupported tensor dtype"

-- Initialized `.var d (some i)` is NOT rewritten by `execAlloc` and stays refused by `Exec.allocate`.
private def initVar : Allocation := ⟨`x, .var (.string "int64") (some (.integer 0))⟩
#guard ScalarAlloc.execAlloc initVar == initVar
#guard errorOf (Exec.allocate st cta f0 (ScalarAlloc.execAlloc initVar) (some 0)) ==
  "expected a shaped element allocation"

/-! ## Axiom audit -/

#axiomsClean ScalarAlloc.execAlloc_name
#axiomsClean ScalarAlloc.execAlloc_space
#axiomsClean ScalarAlloc.execAlloc_lifetime
#axiomsClean ScalarAlloc.execAlloc_addr
#axiomsClean ScalarAlloc.allocate_local1_eq_var_int32
#axiomsClean ScalarAlloc.allocate_execAlloc_int64
#axiomsClean ScalarAlloc.allocate_execAlloc_float32
#axiomsClean ScalarAlloc.allocate_execAlloc_bool
#axiomsClean ScalarAlloc.allocate_execAlloc_unsupported

#print axioms ScalarAlloc.execAlloc_addr
#print axioms ScalarAlloc.allocate_execAlloc_int64
#print axioms ScalarAlloc.allocate_execAlloc_float32
#print axioms ScalarAlloc.allocate_execAlloc_bool

end TileScaleScalarAllocTests
