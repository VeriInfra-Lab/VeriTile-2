import VeriTile.TileLang.Scale.LaunchRewrite
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 P1 (refusal inventory rows K25.1, K26.1, K28.1). Before P1 the Scoped rewrite refused
these three launch bodies before any thread started. Each cause, with the pinned behaviour:

- K25 `DD:382` `idx_value = T.alloc_var("int64")`: the pinned `alloc_var` takes any dtype
  string (TileScale `9ba8a605` `allocate.py:94`, `:142`); the model admits the dtypes it knows.
- K26 `DD:682` `total_offset`, read on the lanes that `T.shuffle_elect(32)` skips: the pinned
  codegen starts a `local.var` cell at 0 (`codegen_cuda.cc:3024–3036`). Outside every loop
  the rewrite stores that 0 at the declaration; inside a loop body the read stays refused.
- K28 `weight`, declared at `DC:206` in the sender arm and at `DC:332` in a receiver loop: the
  pin parses each arm and loop body under its own variable frame (TVM `23bce012`
  `tir/parser.py:215`, `:521–537`), so the second is a fresh binding. -/
namespace TileLangScaleScopedP1Tests
open Lean VeriTile.TileLang VeriTile.TileLang.Scale

private def z : List Index := [.atIndex (.integer 0)]

private def lowered (body : List Statement) : Except String Scale.ThreadBody :=
  Scale.scopedBody .tileScale [] body

private def result (body : List Statement) : String :=
  match lowered body with
  | .ok _ => "accepted"
  | .error e => e

private def declD (n : Name) (d : String) : Statement :=
  .assign (.variable n) (.call `T.alloc_var [.pos (.string d)])
private def ld (n : Name) : Statement := .invoke `T.ld [.pos (.index `src z), .pos (.ident n)]
private def ldC (n : Name) : Statement := .invoke `T.ld [.pos (.index `src z), .pos (.index n z)]
private def use (n : Name) : Statement := .assign (.index `out z) (.ident n)
private def useC (n : Name) : Statement := .assign (.index `out z) (.index n z)
private def loop (body : List Statement) : Statement := .loop [`i] `T.serial [.pos (.integer 2)] body
private def cond : Value := .binary .lt (.ident `tx) (.integer 2)
private def readBefore (n : Name) : String := s!"{scalarReadBeforeStore}: {n}"

/-! ## K25 `DD:382`: dtype strings -/

#guard ["int32", "int64", "float32", "bool"].all fun d => result [declD `x d, ld `x, use `x] == "accepted"
#guard (lowered [declD `x "int64", ld `x, use `x]).toOption.map (·.allocs) ==
  some [⟨`x, .var (.string "int64") none⟩]
-- The cell backs the load's result operand and the read, as for int32.
#guard (lowered [declD `x "float32", ld `x, use `x]).toOption.map (·.code) ==
  some [declD `x "float32", ldC `x, useC `x]
#guard (lowered [.assign (.variable `x) (.call `T.alloc_var [.pos (.ident `T.int64)]), ld `x, use `x]).toOption.isSome
-- Refusals: a dtype the pin's `DataType` parser rejects, and (shortcut) an initializer on a
-- non-int32 scalar.
#guard result [declD `x "foo"] == "unsupported dtype foo"
#guard result [.assign (.variable `x) (.call `T.alloc_var [.pos (.string "float32"), .pos (.integer 1)])] ==
  "expected an uninitialized int32 scalar declaration"
-- The scoping rules hold for every dtype: an int64 scalar of an arm does not escape it.
#guard result [.branch cond [declD `x "int64", ld `x] [], use `x] == "allocation shadows or escapes its scope"
#guard result [loop [declD `x "int64", use `x, ld `x]] == readBefore `x

/-! ## K26 `DD:682`: a read before any store gets the pinned 0 -/

#guard (lowered [declD `x "int32", use `x]).toOption.map (·.code) ==
  some [declD `x "int32", .assign (.index `x z) (.integer 0), useC `x]
#guard (lowered [declD `b "bool", use `b]).toOption.map (·.code) ==
  some [declD `b "bool", .assign (.index `b z) (.boolean Bool.false), useC `b]
-- A body that stores before every read keeps its code: no zero store is added.
#guard (lowered [declD `x "int32", ld `x, use `x]).toOption.map (·.code) ==
  some [declD `x "int32", ldC `x, useC `x]
-- In an arm outside every loop (the K26 receiver arm), each arm declaration gets its 0.
#guard (lowered [.branch cond [declD `x "int32", use `x] []]).toOption.map (·.code) ==
  some [.branch cond [declD `x "int32", .assign (.index `x z) (.integer 0), useC `x] []]
-- The K26 shape: stored only under the election, then read by every lane.
private def elect : Value := .call `T.shuffle_elect [.pos (.integer 32)]
private def shuffle (n : Name) : Statement := .assign (.variable n)
  (.call `T.tvm_warp_shuffle [.pos (.neg (.integer 1)), .pos (.ident n), .pos (.integer 0),
    .pos (.integer 32), .pos (.integer 32)])
#guard result [declD `t "int32", .branch elect [ld `t] [], shuffle `t] == "accepted"
-- Refusals kept: a read before the store inside a loop or `while` body, also under an arm there,
-- and an initializer that names the declared scalar (the pin evaluates it before binding).
#guard result [loop [declD `x "int32", use `x]] == readBefore `x
#guard result [loop [.branch cond [declD `x "int32", use `x] []]] == readBefore `x
#guard result [.whileLoop cond [declD `x "int32", use `x, .update (.variable `k) .add (.integer 1)]] ==
  readBefore `x
-- Review 8064038569: a first read inside a loop that does not hold the declaration stays refused;
-- without warp specialization the pin allocates the cell in that loop body and writes 0 each iteration.
#guard result [declD `x "int32", loop [use `x, .assign (.variable `x) (.integer 5)]] == readBefore `x
#guard result [declD `x "int32", loop [.whileLoop cond [use `x, .assign (.variable `x) (.integer 5)]]] ==
  readBefore `x
#guard result [declD `x "int32", .whileLoop (.binary .lt (.ident `x) (.integer 2)) [.assign (.variable `x) (.integer 5)]] ==
  readBefore `x
#guard result [declD `x "int32", .loop [`i] `T.serial [.pos (.ident `x)] []] == readBefore `x
-- A read after the loop, or inside it after a store outside it, is not affected.
#guard result [declD `x "int32", loop [.assign (.variable `x) (.integer 5)], use `x] == "accepted"
#guard result [declD `x "int32", .assign (.variable `x) (.integer 1), loop [use `x]] == "accepted"
#guard result [.assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32"),
    .keyword `init (.binary .add (.ident `x) (.integer 1))])] == readBefore `x

/-! ## K28 `DC:206`/`DC:332`: `weight` in two frames -/

private def weightArm : List Statement := [declD `weight "float32", ld `weight, use `weight]
#guard result [.branch cond [loop [.branch cond weightArm []]] [loop weightArm]] == "accepted"
#guard (lowered [.branch cond [loop [.branch cond weightArm []]] [loop weightArm]]).toOption.map
  (·.allocs.map (·.name)) == some [`weight, `weight]
-- A loop binder of the other arm is bound in that loop's frame (K28 DC:276 `for token_idx`
-- beside the sender's scalar `token_idx`).
#guard result [.branch cond [declD `token_idx "int32", ld `token_idx, use `token_idx]
    [.loop [`token_idx] `T.serial [.pos (.integer 2)] [use `token_idx]]] == "accepted"
#guard result [.loop [`token_idx] `T.serial [.pos (.integer 2)] [use `token_idx],
    declD `token_idx "int32", ld `token_idx] == "accepted"
-- Refusals kept: a use in the other arm outside the loop that declares it, a use after the `if`,
-- a declaration in an arm while the same name of the enclosing scope is in scope, and (shortcut)
-- a non-scalar declared below the other arm's top level.
#guard result [.branch cond weightArm [loop weightArm, use `weight]] == "allocation shadows or escapes its scope"
#guard result [.branch cond [loop weightArm] [loop weightArm], use `weight] ==
  "allocation shadows or escapes its scope"
#guard result [declD `weight "float32", ld `weight, .branch cond [loop weightArm] []] ==
  "allocation shadows or escapes its scope"
private def localA : Statement := .assign (.variable `a)
  (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])
private def useA : Statement := .assign (.index `out z) (.index `a z)
#guard result [.branch cond [localA, useA] [.branch cond [localA, useA] []]] ==
  "allocation shadows or escapes its scope"

/-! ## The three launch bodies get past `Nested.launchBody` -/

private def launch (p : Program) : String :=
  match Alloc.parts p with
  | .error e => e
  | .ok parts => match Nested.launchBody (parts.host ++ parts.binders) parts.body with
    | .ok _ => "accepted"
    | .error e => e

#guard launch VeriTile.Bench.References.DispatchPatched.programP1P2 == "accepted"
#guard launch VeriTile.Bench.References.CachedDispatchPatched.programP1 == "accepted"
-- #2804 gap 2, option (c) (owner list 85): K28's in-loop `T.alloc_local` buffers (`DC:294`,
-- `DC:295`, `DC:305`, `DC:306`) pass `localFirstStoreOK` (arbitrary initial values + semantic
-- store-before-read obligation in `Scale.LoopLocalAlloc`), so K28 enters `Nested.launchBody`.
#guard launch VeriTile.Bench.References.CombinePatched.programP1 == "accepted"

/-! ## #2804 item 3 option 3(b): K25.14 and K26.13 records on `Program.threadBody`'s allocation list

DL-162 and the `#85` top-level `Program.allocations` refusals stay unchanged. -/

private def k2514Record : Allocation :=
  ⟨`shared_channel_tail_idx, .shared (.list [.ident `num_ranks]) (.string "int32")⟩

private def k2613Record : Allocation :=
  ⟨`shared_channel_tail_idx, .shared (.list [.ident `num_ranks]) (.string "int32")⟩

private def wrongDtypeTailIdxRecord : Allocation :=
  ⟨`shared_channel_tail_idx, .shared (.list [.ident `num_ranks]) (.string "int64")⟩

private def wrongShapeTailIdxRecord : Allocation :=
  ⟨`shared_channel_tail_idx, .shared (.list [.integer 32]) (.string "int32")⟩

-- K25.14 (DD:445) is on `DispatchPatched.programP1P2.threadBody`'s allocation list (15 records);
-- wrong dtype (`"int64"`) and wrong shape (`[32]`) records are not.
#guard match VeriTile.Bench.References.DispatchPatched.programP1P2.threadBody with
  | .ok tb => tb.allocs.length == 15 && tb.allocs.contains k2514Record &&
      !tb.allocs.contains wrongDtypeTailIdxRecord && !tb.allocs.contains wrongShapeTailIdxRecord
  | .error _ => Bool.false

-- K26.13 (DD:687) is on `CachedDispatchPatched.programP1.threadBody`'s allocation list (14 records);
-- wrong dtype (`"int64"`) and wrong shape (`[32]`) records are not.
#guard match VeriTile.Bench.References.CachedDispatchPatched.programP1.threadBody with
  | .ok tb => tb.allocs.length == 14 && tb.allocs.contains k2613Record &&
      !tb.allocs.contains wrongDtypeTailIdxRecord && !tb.allocs.contains wrongShapeTailIdxRecord
  | .error _ => Bool.false

-- `#85` top-level `Program.allocations` refusals stay unchanged on nested K25/K26 launch bodies.
#guard VeriTile.Bench.References.DispatchPatched.programP1P2.allocations matches
  .error "a nested allocation; #85 admits only top-level statements of the launch body"
#guard VeriTile.Bench.References.CachedDispatchPatched.programP1.allocations matches
  .error "a nested allocation; #85 admits only top-level statements of the launch body"

-- Option (c) (owner list 85): K28 enters `Program.threadBody`, recording `topk_ranks`,
-- `slot_indices`, `recv_value`, and `values` as in-loop `.local` allocations.
#guard match VeriTile.Bench.References.CombinePatched.programP1.threadBody with
  | .ok tb => [`topk_ranks, `slot_indices, `recv_value, `values].all fun n =>
      tb.allocs.any (·.name == n)
  | .error _ => Bool.false

end TileLangScaleScopedP1Tests
