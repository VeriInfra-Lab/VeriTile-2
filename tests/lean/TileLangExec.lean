import VeriTile.TileLang.Exec.Bridge
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! Local operator boundary of the two Program modes (#2594). -/
namespace TileLangExecTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (RoundingModel TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def buf (s : Space) (name : String) (shape : List Nat := [2,2])
    (ty : TileDType := .fp16) : Expr.Scalar :=
  .region ⟨⟨s, ⟨name⟩, 0⟩, Expr.denseAxes shape, ty, false⟩

private def names : List (Name × Expr.Scalar) :=
  [(`A, buf (.shared cta) "A"), (`B, buf (.shared cta) "B"),
   (`F, buf (.fragment cta) "F"), (`C, buf (.fragment cta) "C" [2,2] .fp32),
   (`Z, buf (.fragment cta) "Z" [1,2,2] .fp32), (`L, buf (.local cta 0) "L"),
   (`clear, .boolean true)]

private def bind (mode : Mode) (n : Name) (args : List Argument) :=
  (Statement.invoke n args).tileOpAt mode

private def pair : List Argument := [.pos (.ident `A), .pos (.ident `B)]

example : (bind .tileScale `T.copy (pair ++ [.keyword `dst_pe (.integer 3)])).toOption.bind
    (·.operand? `dst_pe) = some (.integer 3) := by rfl
example : (bind .tileLang `T.copy (pair ++ [.keyword `src_pe (.integer 3)])).toOption = none := by rfl
example : (bind .tileScale `T.copy (pair ++ [.pos (.integer 3)])).toOption = none := by rfl
example : (bind .tileScale `T.copy (pair ++ [.keyword `disable_tma (.boolean true)])).toOption =
    none := by rfl
example : (bind .tileScale `T.gemm (pair ++ [.pos (.ident `C), .keyword `wg_wait (.integer 0)])).toOption =
    none := by rfl

private noncomputable def build (mode : Mode) (n : Name) (args : List Argument) :
    Except String Contract := do
  let call ← bind mode n args
  let some builder := libraryAt mode supportConservative .triv call.contract | throw "missing builder"
  builder (.cta cta) names call

private def diagnostic (r : Except String Contract) : Option String :=
  match r with | .error e => some e | .ok _ => none

-- Check resolution separately from the contract's state-dependent precondition.
example : diagnostic (build .tileScale `T.copy pair) = none := by rfl
example : diagnostic (build .tileScale `T.copy (pair ++ [.keyword `src_pe (.integer 1)])) =
    some "T.copy: peer transfer requires a communication step" := by rfl

private def point (n : Name) : Argument :=
  .pos (.index n [.atIndex (.integer 0), .atIndex (.integer 0)])

example : diagnostic (build .tileLang `T.copy [point `A, point `C]) = none := by rfl
example : diagnostic (build .tileScale `T.copy [point `A, point `C]) =
    some "T.copy: TileScale scalar copy requires the same dtype" := by rfl
example : diagnostic (build .tileScale `T.copy [point `A, point `B]) = none := by rfl

private def offset (n : Name) (i j : Nat) : Argument :=
  .pos (.index n [.atIndex (.integer i), .atIndex (.integer j)])

-- The first point is inside A. A 2×2 tile starting there crosses the row boundary.
example : diagnostic (build .tileLang `T.copy [offset `A 1 0, .pos (.ident `B)]) =
    some "slice outside region" := by rfl
example : diagnostic (build .tileLang `T.copy [.pos (.ident `B), offset `A 0 1]) =
    some "slice outside region" := by rfl
example : diagnostic (build .tileLang `T.copy [point `A, .pos (.ident `Z)]) =
    some "T.copy: tile origin rank mismatch" := by rfl
example : copySide .tileLang ((`X, buf (.global 0) "X" [4,6]) :: names)
    (some (.index `X [.atIndex (.integer 1), .atIndex (.integer 2)])) (some (.ident `B)) =
    .ok ⟨⟨.global 0, ⟨"X"⟩, 8⟩, [⟨2,6⟩,⟨2,1⟩], .fp16, false⟩ := by rfl

private def gemm (a b : Name) (clear : Value) : List Argument :=
  [.pos (.ident a), .pos (.ident b), .pos (.ident `C), .keyword `clear_accum clear]

example : diagnostic (build .tileScale `T.gemm (gemm `A `B (.boolean true))) = none := by rfl
example : diagnostic (build .tileLang `T.gemm (gemm `F `B (.boolean true))) = none := by rfl
example : diagnostic (build .tileScale `T.gemm (gemm `F `B (.boolean false))) = none := by rfl
example : diagnostic (build .tileScale `T.gemm (gemm `F `B (.boolean true))) =
    some "T.gemm: TileScale fragment input with clear_accum=True" := by rfl
example : diagnostic (build .tileScale `T.gemm (gemm `A `F (.ident `clear))) =
    some "T.gemm: TileScale fragment input with clear_accum=True" := by rfl

private def full : Index := .slice none none
example : diagnostic (build .tileScale `T.gemm
    (pair ++ [.pos (.index `Z [.atIndex (.integer 0), full, full])])) =
    some "T.gemm: TileScale C must have rank two" := by rfl
example : diagnostic (build .tileScale `T.gemm
    [.pos (.index `A [.slice (some (.integer 1)) none, full]), .pos (.ident `B), .pos (.ident `C)]) =
    some "T.gemm: nonzero TileScale row offset" := by rfl
example : diagnostic (build .tileScale `T.reduce_sum
    [.pos (.ident `L), .pos (.ident `B), .pos (.integer 0)]) =
    some "TileScale reduction needs shared or fragment buffers" := by rfl
example : diagnostic (build .tileScale `T.reduce_sum
    [.pos (.index `A [full, full]), .pos (.ident `B), .pos (.integer 0)]) =
    some "TileScale reduction needs whole buffers" := by rfl

private def simple : Program := tilelang {
  @tilelang.jit def once(): {
    Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: { Y[b] = b }; return Y
  }
}
private def store (s : DistState) (i : Nat) :=
  s.putCell ⟨.global 0, ⟨(`Y).toString⟩, i⟩ (.of .int i)
set_option maxRecDepth 6000
set_option maxHeartbeats 500000
#guard simple.accepted
private def s : DistState := { DistState.single default with cell := fun _ => .of .int (-97) }

example :
    simple.execGrid .triv supportConservative 0 s = .ok (store (store s 0) 1) := by
  with_unfolding_all rfl

example : ({ simple with mode := .tileScale } : Program).execCta .triv supportConservative
    ⟨0,[1]⟩ s = .ok (store s 1) := by with_unfolding_all rfl

example : (simple.execCta .triv supportConservative ⟨0,[2]⟩ s).toOption = none :=
  by with_unfolding_all rfl

example : (simple.execGrid .triv supportConservative 1 s).toOption = none :=
  by with_unfolding_all rfl

private def loopFrame : Expr.Frame :=
  ⟨s, [(`i, .integer 0), (`Y, buf (.global 0) "Y" [2,2] .int)], [`Y], none⟩

private def values (r : Except String Expr.Frame) : Option (List Int) := do
  let f ← r.toOption
  (List.range 4).mapM fun j => (f.memory.cell ⟨.global 0, "Y", j⟩).readAs .int

private def run (stmt : Statement) : Except String Expr.Frame := do
  let l ← stmt.loopForm
  Exec.runLoop (fun f => l.body.foldlM Expr.step f) loopFrame l

private def row (idx : Value) : Statement :=
  .assign (.index `Y [.atIndex (.ident `r), .atIndex idx]) (.binary .add (.ident `r) idx)

#guard values (run (.loop [`r,`j] `T.Parallel [.pos (.integer 2), .pos (.integer 2)]
    [row (.ident `j)])) == some [0,1,1,2]
#guard values (run (.loop [`r] `T.Pipelined [.pos (.integer 2), .keyword `num_stages (.integer 2)]
    [row (.integer 0), row (.integer 1)])) == some [0,1,1,2]
#guard values (run (.loop [`r] `range [.pos (.integer 1), .pos (.neg (.integer 1)), .pos (.neg (.integer 1))]
    [row (.integer 0), row (.integer 1)])) == some [0,1,1,2]
#guard (run (.loop [`r] `range [.pos (.integer 0), .pos (.integer 2), .pos (.integer 0)]
    [row (.integer 0)])).toOption.isNone

private def count (step : Nat) : Except String Expr.Frame :=
  let code := [Statement.update (.variable `i) .add (.integer step)]
  Exec.runCounter (fun f => code.foldlM Expr.step f) loopFrame
    (.binary .lt (.ident `i) (.integer 3)) code

#guard match count 1 with
  | .ok f => match f.names.lookup `i with | some (.integer 3) => true | _ => false
  | _ => false
#guard (count 0).toOption.isNone

private def byTiles : Program := tilelang {
  @tilelang.jit def by_tiles(): {
    Y = T.empty([2], T.int32);
    with T.Kernel(T.ceildiv(3, 2), threads=1) as b: { Y[b] = b }; return Y
  }
}

example : byTiles.execGrid .triv supportConservative 0 s = .ok (store (store s 0) 1) := by
  with_unfolding_all rfl

private def tileLoop (n d : Nat) : Statement :=
  .loop [`r] `T.Pipelined
    [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer d)]), .keyword `num_stages (.integer 2)]
    [row (.integer 0), row (.integer 1)]

#guard values (run (tileLoop 3 2)) == some [0,1,1,2]
#guard match run (tileLoop 3 0) with
  | .error e => e == "integer division by zero"
  | _ => false
#guard match run (tileLoop 1073741824 1073741825) with
  | .error e => e == "signed int32 overflow"
  | _ => false


private def clearLaunch : Program := tilelang {
  @tilelang.jit def clear_output(): {
    Y = T.empty([1], T.int32);
    with T.Kernel(1, threads=1) as b: { T.clear(Y) }; return Y
  }
}

-- Start at -97 and check the actual write from a launched tile call.
example : ∃ out, clearLaunch.execCta .triv supportConservative cta s = .ok out ∧
    (out.cell ⟨.global 0, ⟨(`Y).toString⟩, 0⟩).readAs .int = some 0 := by
  let r : Expr.Region := ⟨⟨.global 0, ⟨(`Y).toString⟩, 0⟩, Expr.denseAxes [1], .int, false⟩
  let k := clearContract (.cta cta) r
  have run : k.run s = some (k.effect s) := by rfl
  refine ⟨k.effect s, ?_, ?_⟩
  · with_unfolding_all rfl
  · have read := clearContract_read (.cta cta) (buffer := r) run
      (p := ⟨.global 0, ⟨(`Y).toString⟩, 0⟩) (by exact ⟨[0], { r with axes := [] }, rfl, rfl⟩)
    rw [read]
    rfl

private def inc : Statement := .update (.variable `i) .add (.integer 1)
private def below : Value := .binary .lt (.ident `i) (.ident `n)

private noncomputable def counterRun (cond : Value) (ss : List Statement) : Except String Expr.Scalar :=
  do
    let f := {loopFrame with names := (`n, Expr.Scalar.integer 3) :: loopFrame.names}
    let out ← Exec.execStmt ({ mode := .tileLang, rounding := .triv, support := supportConservative, allocs := [], cta := cta, storage := (·.toString), consts := [] } : Exec.Context) f
      (.whileLoop cond ss)
    let some v := out.names.lookup `i | throw "lost counter"
    return v

example : counterRun below [inc] = .ok (.integer 3) := by with_unfolding_all rfl
example : counterRun (.binary .le (.ident `i) (.ident `n)) [inc] =
    .error "expected a counter while loop" := by rfl
example : counterRun below [.assign (.variable `n) (.integer 4), inc] =
    .error "while bound is reassigned" := by rfl
example : counterRun below [inc, .assign (.variable `x) (.integer 1)] =
    .error "expected a final unit counter increment" := by rfl
example : counterRun (.ident `flag) [inc] = .error "expected a counter while loop" := by rfl
example : counterRun below [inc, inc] = .error "expected a final unit counter increment" := by rfl

-- The shared walker executes exactly the selected arm and propagates errors.
private noncomputable def branchRun (cond : Value) : Except String Expr.Scalar := do
  let out ← Exec.execStmt ({ mode := .tileLang, rounding := .triv, support := supportConservative, allocs := [], cta := cta, storage := (·.toString), consts := [] } : Exec.Context) loopFrame
    (.branch cond [inc] [inc, inc])
  let some v := out.names.lookup `i | throw "lost counter"
  return v

example : branchRun (.boolean true) = .ok (.integer 1) := by with_unfolding_all rfl
example : branchRun (.boolean false) = .ok (.integer 2) := by with_unfolding_all rfl
example : branchRun (.integer 0) = .error "expected a boolean condition" := by with_unfolding_all rfl

-- The shape reader folds one sum of two bound constants (`S + N`, #2586) and still refuses
-- every shape that is not static after specialization.
private def shapeOf (dims : List Value) : Except String (List Expr.Axis) :=
  (·.axes) <$> Exec.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list dims) (.ident `T.float32)

example : shapeOf [.integer 2, .binary .add (.integer 3) (.integer 4), .integer 5] =
    .ok [⟨2, 35⟩, ⟨7, 5⟩, ⟨5, 1⟩] := by rfl
example : shapeOf [.binary .add (.ident `S) (.integer 4)] = .error "shape needs specialization" := by rfl
example : shapeOf [.binary .add (.integer 3) (.ident `N)] = .error "shape needs specialization" := by rfl
example : shapeOf [.binary .mul (.integer 3) (.integer 4)] = .error "shape needs specialization" := by rfl
example : shapeOf [.binary .sub (.integer 4) (.integer 3)] = .error "shape needs specialization" := by rfl
example : shapeOf [.binary .add (.binary .add (.integer 1) (.integer 2)) (.integer 3)] =
    .error "shape needs specialization" := by rfl

/-! #2804 (K22 `DL:88`, `DL:119`, `DL:128`). The pin compiles these allocations: TVMScript reads a
closure constant such as `threads` as the Python int it holds (TileLang/tvm `23bce012`
`python/tvm/script/parser/core/utils.py` L49–66, `inspect_function_capture`), and
`T.alloc_shared`/`T.alloc_local` hand the dtype string to `T.alloc_buffer` (TileScale `9ba8a605`
`tilelang/language/allocate.py` L40–55, L58–69; TVM `python/tvm/script/ir_builder/tir/ir.py`
L472–474, `dtype: str`). The executor reads an extent from the launch's factory captures
(`Context.consts`), never from the runtime frame, and the string `"int32"` as `T.int32`. -/

-- The factory captures of K22 (`DL:2–4`, `FactoryBinding`), and one view to show that a view is
-- never an extent.
private def k22Consts : List (Name × Expr.Scalar) :=
  [(`threads, .integer 256), (`experts_per_sm, .integer 4), (`ranks_per_sm, .integer 8),
   (`cell, buf (.local cta 0) "cell" [1] .int)]

-- The three shaped records of the K22 lowering, as `Program.threadBody` gives them.
private def expSh : Allocation :=
  ⟨`tokens_per_expert_per_thread,
    .shared (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32")⟩
private def rankSh : Allocation :=
  ⟨`tokens_per_rank_per_thread,
    .shared (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32")⟩
private def isInRank : Allocation := ⟨`is_in_rank, .local (.list [.ident `ranks_per_sm]) (.string "int32")⟩

-- The view a record binds: its first name after `Exec.allocate` with the captures `consts`,
-- in any frame.
private def viewOf (f : Expr.Frame) (a : Allocation) (tid : Option Nat := none)
    (consts : List (Name × Expr.Scalar) := k22Consts) : Except String (Option (Name × Expr.Scalar)) :=
  (·.names.head?) <$> Exec.allocate (fun n => n.toString) cta f a tid consts

-- Each K22 shape allocates literal extents with the `T.int32` cell type (`.int`, not int64).
example (f : Expr.Frame) : viewOf f expSh = .ok (some (`tokens_per_expert_per_thread,
    .region ⟨⟨.shared cta, ⟨(`tokens_per_expert_per_thread).toString⟩, 0⟩, Expr.denseAxes [256, 4], .int, false⟩)) :=
  by rfl
example (f : Expr.Frame) : viewOf f rankSh = .ok (some (`tokens_per_rank_per_thread,
    .region ⟨⟨.shared cta, ⟨(`tokens_per_rank_per_thread).toString⟩, 0⟩, Expr.denseAxes [256, 8], .int, false⟩)) :=
  by rfl
example (f : Expr.Frame) : viewOf f isInRank (some 3) = .ok (some (`is_in_rank,
    .region ⟨⟨.local cta 3, ⟨(`is_in_rank).toString⟩, 0⟩, Expr.denseAxes [8], .int, false⟩)) := by rfl
-- The string and the ident give the same region.
example : Exec.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list [.ident `threads]) (.string "int32") k22Consts =
    Exec.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list [.integer 256]) (.ident `T.int32) := by rfl

-- A data-dependent extent still refuses: a cell read, a name bound to a view, an unbound name,
-- a negative integer, and a constant outside the frame (the region default binds none).
private def extentOf (dims : List Value) (consts : List (Name × Expr.Scalar) := k22Consts) :
    Except String (List Expr.Axis) :=
  (·.axes) <$> Exec.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list dims) (.ident `T.int32) consts

example : extentOf [.index `cell [.atIndex (.integer 0)]] = .error "shape needs specialization" := by rfl
example : extentOf [.ident `cell] = .error "shape needs specialization" := by rfl
example : extentOf [.ident `num_tokens] = .error "shape needs specialization" := by rfl
example : extentOf [.ident `neg] [(`neg, .integer (-1))] = .error "shape needs specialization" := by rfl
example : extentOf [.ident `threads] [] = .error "shape needs specialization" := by rfl
example (f : Expr.Frame) :
    viewOf f ⟨`x, .local (.list [.binary .mul (.ident `threads) (.integer 2)]) (.string "int32")⟩ =
      .error "shape needs specialization" := by rfl

-- A dtype string outside the six the executor models still refuses: `"int8"`, `"float8_e4m3"`
-- and `"int16"` are TVM dtypes with no cell type here (false refusals against the pin, #2804);
-- `"Int32"` is no TVM dtype string, refused for its case.
private def dtypeOf (ty : Value) : Except String (TileDType × Bool) :=
  (fun r => (r.dtype, r.int64)) <$> Exec.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list [.integer 8]) ty

example : dtypeOf (.string "int32") = .ok (.int, false) := by rfl
example : dtypeOf (.string "int64") = .ok (.int, true) := by rfl
example : dtypeOf (.string "float16") = .ok (.fp16, false) := by rfl
example : dtypeOf (.string "int8") = .error "unsupported tensor dtype" := by rfl
example : dtypeOf (.string "float8_e4m3") = .error "unsupported tensor dtype" := by rfl
example : dtypeOf (.string "Int32") = .error "unsupported tensor dtype" := by rfl
example (f : Expr.Frame) : viewOf f ⟨`x, .local (.list [.ident `ranks_per_sm]) (.string "int16")⟩ =
    .error "unsupported tensor dtype" := by rfl

-- The runtime frame is never read for an extent: a loop binder `i`, the thread index `tx`, a grid
-- binder `bx` and even a capture's name bound only in the frame refuse when `consts` is empty.
private def binderFrame (f : Expr.Frame) : Expr.Frame :=
  { f with names := [(`i, .integer 2), (`tx, .integer 3), (`bx, .integer 0), (`threads, .integer 256)] }

example (f : Expr.Frame) (n : Name) (h : n ∈ [`i, `tx, `bx, `threads]) :
    viewOf (binderFrame f) ⟨`b, .local (.list [.ident n]) (.string "int32")⟩ none [] =
      .error "shape needs specialization" := by
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl <;> rfl
-- With the captures the same allocation in the same frame succeeds.
example (f : Expr.Frame) :
    (viewOf (binderFrame f) ⟨`b, .local (.list [.ident `threads]) (.string "int32")⟩).isOk = true := by rfl

/-! #2804 item 4: `Expr.region` aligns with `Exec.region` on string dtypes and factory captures,
including K22 `DL:88`, `DL:119`, and `DL:128`. -/

section ExprRegionAlign

open private Expr.dims Expr.region from VeriTile.TileLang.DSL.Expr

private theorem except_map_bind {α β γ : Type} (g : β → γ) (x : Except String α)
    (f : α → Except String β) :
    g <$> (x >>= f) = x >>= fun a => g <$> f a := by
  cases x <;> rfl

private theorem expr_region_eq_exec_region (base : Addr) (shape ty : Value)
    (consts : List (Name × Expr.Scalar)) :
    Expr.region base shape ty consts = Expr.Scalar.region <$> Exec.region base shape ty consts := by
  unfold Expr.region Expr.dims Exec.region
  cases shape <;> try rfl
  all_goals
    rw [except_map_bind]
    congr 1
    funext ns
    dsimp only
    split <;> try rfl
    split <;> first | contradiction | rfl

-- K22 DL:88, DL:119, DL:128: `Expr.region` and `Exec.region` agree on all three allocations.
example :
    Expr.region ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩
      (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32") k22Consts =
    Expr.Scalar.region <$> Exec.region ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩
      (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32") k22Consts := by rfl

example :
    Expr.region ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩
      (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32") k22Consts =
    .ok (.region ⟨⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩,
      Expr.denseAxes [256, 4], .int, false⟩) := by rfl

example :
    Expr.region ⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩
      (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32") k22Consts =
    Expr.Scalar.region <$> Exec.region ⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩
      (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32") k22Consts := by rfl

example :
    Expr.region ⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩
      (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32") k22Consts =
    .ok (.region ⟨⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩,
      Expr.denseAxes [256, 8], .int, false⟩) := by rfl

example :
    Expr.region ⟨.local cta 3, ⟨"is_in_rank"⟩, 0⟩
      (.list [.ident `ranks_per_sm]) (.string "int32") k22Consts =
    Expr.Scalar.region <$> Exec.region ⟨.local cta 3, ⟨"is_in_rank"⟩, 0⟩
      (.list [.ident `ranks_per_sm]) (.string "int32") k22Consts := by rfl

example :
    Expr.region ⟨.local cta 3, ⟨"is_in_rank"⟩, 0⟩
      (.list [.ident `ranks_per_sm]) (.string "int32") k22Consts =
    .ok (.region ⟨⟨.local cta 3, ⟨"is_in_rank"⟩, 0⟩,
      Expr.denseAxes [8], .int, false⟩) := by rfl

-- Negative controls on `Expr.region`: unknown dtype, unbound extent, and negative extent still refuse.
example : Expr.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list [.integer 8]) (.string "int8") k22Consts =
    .error "unsupported tensor dtype" := by rfl
example : Expr.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list [.ident `threads]) (.string "int32") [] =
    .error "shape needs specialization" := by rfl
example : Expr.region ⟨.global 0, ⟨"O"⟩, 0⟩ (.list [.ident `neg]) (.string "int32") [(`neg, .integer (-1))] =
    .error "shape needs specialization" := by rfl

-- #2981 F2 (8108026478): exercise `Program.evalExprThread` with non-empty `consts` (reaching
-- `Expr.deviceStepWith`, catching mutation M3 where `deviceStepWith` drops `consts`).
private def k22LocalCaptureProg : Program := tilelang {
  @tilelang.jit def k22_local_capture(): {
    O = T.empty([1], T.int32);
    with T.Kernel(1, threads=1) as bx: {
      is_in_rank = T.alloc_local([ranks_per_sm], "int32");
      is_in_rank[0] = 7;
      O[0] = is_in_rank[0]
    };
    return O
  }
}

private def emptyDistState : DistState := DistState.single default

-- With `consts := k22Consts`, `Program.evalExprThread` routes through `deviceStepWith`, allocates
-- `is_in_rank` with extent `ranks_per_sm = 8`, and stores `7` into `O[0]`.
#guard decide (((fun s => (s.cell ⟨.global 0, ⟨"O"⟩, 0⟩).readAs .int) <$>
    k22LocalCaptureProg.evalExprThread cta 0 emptyDistState (consts := k22Consts)) =
    .ok (some 7))

-- Without `consts`, the same program is refused with `"shape needs specialization"`.
#guard decide (((fun _ => ()) <$> k22LocalCaptureProg.evalExprThread cta 0 emptyDistState) =
    .error "shape needs specialization")

end ExprRegionAlign

end TileLangExecTests
