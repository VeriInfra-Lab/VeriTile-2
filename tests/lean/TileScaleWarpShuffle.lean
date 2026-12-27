import VeriTile.TileLang.Scale.WarpShuffle
import bench.tilelang.deepep_v1.intranode.References
import bench.tilelang.deepep_v1.intranode.NcAdmission
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched

/-! #2804 F6b. Warp exchanges on the DeepEP sites, taken from the quoted references:
`T.tvm_warp_shuffle` at K25 `DD:440`/`DD:442`, K26 `DD:682`/`DD:684`, K27 `DC:62` and K28
`DC:297`, and `T.warp_any` at K28 `DC:285`. The last part (#2804 P12) takes the K27 body that the
generated launch runs. The part after it (#2804 P14) takes the K23 body and its `T.warp_reduce_sum`
at `DD:111`. -/
namespace TileScaleWarpShuffleTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def k25 := kernelBody VeriTile.Bench.References.NcAdmission.k25Original
private def k26 := kernelBody VeriTile.Bench.References.NcAdmission.k26Original
private def k27 := kernelBody VeriTile.Bench.References.CachedNotifyCombine.program
private def k28 := kernelBody VeriTile.Bench.References.NcAdmission.k28Original

private def block : List Nat := [768, 1, 1]
/-- Every lane of warp 0 and a spread of the other threads. -/
private def sample : List Nat := List.range 32 ++ (List.range 768).filter (· % 13 == 5)

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

private def shfl (x : Name) (mask src : Value) : Value :=
  .call `T.tvm_warp_shuffle [.pos mask, .pos (.ident x), .pos src, .pos (.integer 32), .pos (.integer 32)]

/-- The first statement, at any depth, satisfying `p`. -/
private partial def find (p : Statement → Bool) : List Statement → Option Statement
  | [] => none
  | s :: ss => if p s then some s else
    let inner := match s with
      | .branch _ y n => (find p y).orElse fun _ => find p n
      | .loop _ _ _ b | .role _ b | .whileLoop _ b | .kernel _ _ b => find p b
      | _ => none
    inner.orElse fun _ => find p ss

/-- Apply `f` to every statement, at any depth. -/
private partial def mapS (f : Statement → Statement) : List Statement → List Statement :=
  List.map fun s => match f s with
    | .branch c y n => .branch c (mapS f y) (mapS f n)
    | .loop bs it a b => .loop bs it a (mapS f b)
    | .whileLoop c b => .whileLoop c (mapS f b)
    | .role n b => .role n (mapS f b)
    | .kernel g bs b => .kernel g bs (mapS f b)
    | s => s

private def calls (c : Name) (b : List Statement) : Bool := Macro.anyNestedList (fun
  | .assign _ v | .ret v | .branch v _ _ | .whileLoop v _ => WarpShuffle.mentions (· == c) v
  | _ => Bool.false) b

/-! ## The quoted sites -/

-- K25 `DD:440`/`DD:442` and K26 `DD:682`/`DD:684`: the broadcasts of `total_offset` and
-- `num_tokens_to_recv` from lane 0, as quoted.
#guard [k25, k26].all fun b =>
  (find (· == .assign (.variable `total_offset) (shfl `total_offset (.neg (.integer 1)) (.integer 0))) b).isSome &&
  (find (· == .assign (.variable `num_tokens_to_recv)
    (shfl `num_tokens_to_recv (.neg (.integer 1)) (.integer 0))) b).isSome
-- K27 `DC:62`: the source lane is the loop variable `j`.
#guard (find (· == .assign (.variable `head) (shfl `current_head (.neg (.integer 1)) (.ident `j))) k27).isSome
-- K28 `DC:297` (source lane `i`) and `DC:285` (`while T.warp_any(…)`).
#guard (find (· == .assign (.variable `expected_head_i)
  (shfl `expected_head (.neg (.integer 1)) (.ident `i))) k28).isSome
#guard (find (fun | .whileLoop (.call `T.warp_any _) _ => Bool.true | _ => Bool.false) k28).isSome

/-! ## Positive: converged, with the elected lane as the source -/

-- With elected lane 0 (DL-152), all four bodies pass the convergence and source-lane check with
-- no launch premise: the sites sit under `bx % 2 == 0` (K25, K26), `rank_id >= num_ranks` with
-- `rank_id = tx // 32` (K27), and `tx < 32` (K28).
#guard [k25, k26, k27, k28].map (fun b => sample.all fun t =>
  WarpShuffle.check 0 block t b matches .ok (_, [])) = [Bool.true, Bool.true, Bool.true, Bool.true]
#guard [k25, k26, k27, k28].map (fun b => (WarpShuffle.rewrite b).2) = [2, 2, 1, 2]
-- The DL-153 refusal is lifted for these sites: each body lowers at every sampled thread, and
-- no warp exchange is left in the lowered body.
#guard [k25, k26, k27, k28].all fun b => sample.all fun t => match WarpShuffle.lower 0 block t b with
  | .ok l => !calls `T.tvm_warp_shuffle l && !calls `T.warp_any l
  | .error _ => Bool.false
-- F6 alone still refuses them (DL-153), unchanged.
#guard [k25, k26, k27, k28].all fun b => errorOf (WarpOps.lowerL 0 block 0 b) == WarpOps.shuffleRefusal
-- `DD:440` becomes a read of this thread's cell for site 0, then its counter advances.
#guard match WarpShuffle.lower 0 block 0 k25 with
  | .ok l => (find (· == .assign (.variable `total_offset) (WarpShuffle.received 0)) l).isSome &&
      (find (· == WarpShuffle.advance 0) l).isSome
  | .error _ => Bool.false
-- `DC:285` becomes a test of the cell, with the counter advanced on each pass and at the exit.
#guard match WarpShuffle.lower 0 block 0 k28 with
  | .ok l => (find (fun | .whileLoop c (s :: _) => c == .binary .ne (WarpShuffle.received 0) (.integer 0) &&
      s == WarpShuffle.advance 0 | _ => Bool.false) l).isSome
  | .error _ => Bool.false

/-! ## The elected lane (DL-152) -/

-- K25 `DD:430`–`DD:440`: `total_offset` is stored only under `T.shuffle_elect(32)`. With lane 5
-- elected, lane 0 (the broadcast source) reads it before its first store, and is refused; lane 5
-- is not a source and passes.
#guard errorOf (WarpShuffle.check 5 block 0 k25) ==
  "warp exchange source lane 0 reads total_offset before its first store"
#guard errorOf (WarpShuffle.check 5 block 5 k25) == ""
#guard errorOf (WarpShuffle.check 5 block 0 k26) ==
  "warp exchange source lane 0 reads total_offset before its first store"

/-! ## Refusals and the mutation -/

private def remask (m : Value) : Statement → Statement
  | .assign p (.call `T.tvm_warp_shuffle (_ :: as)) => .assign p (.call `T.tvm_warp_shuffle (.pos m :: as))
  | s => s

-- A mask that leaves lanes out: `0xFFFF` at K25 `DD:440`/`DD:442`.
#guard errorOf (WarpShuffle.check 0 block 0 (mapS (remask (.integer 65535)) k25)) ==
  WarpShuffle.maskRefusal
#guard errorOf (WarpShuffle.check 0 block 0 (mapS (fun
  | .whileLoop (.call `T.warp_any [.pos v]) b => .whileLoop (.call `T.warp_any [.pos v, .pos (.integer 65535)]) b
  | s => s) k28)) == WarpShuffle.maskRefusal

-- Mutation, a wrong source lane: `DD:440` broadcasting from lane 1. Lane 1 is not elected, so it
-- reads `total_offset` before its first store.
private def fromLane1 : Statement → Statement
  | .assign (.variable `total_offset) (.call `T.tvm_warp_shuffle [m, v, _, w, z]) =>
    .assign (.variable `total_offset) (.call `T.tvm_warp_shuffle [m, v, .pos (.integer 1), w, z])
  | s => s
#guard errorOf (WarpShuffle.check 0 block 1 (mapS fromLane1 k25)) ==
  "warp exchange source lane 1 reads total_offset before its first store"
#guard errorOf (WarpShuffle.check 0 block 0 (mapS fromLane1 k25)) == ""

private def tx : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
private def xDecl : List Statement :=
  [.assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32")]), .assign (.variable `x) (.integer 1)]
private def site : Statement := .assign (.variable `y) (shfl `x (.neg (.integer 1)) (.integer 0))
private def under (c : Value) : List Statement := tx :: xDecl ++ [.branch c [site] []]

-- Divergent control: half a warp (`tx % 32 < 16`), and `tx < 48`, which splits warp 1.
#guard errorOf (WarpShuffle.check 0 block 0
  (under (.binary .lt (.binary .mod (.ident `tx) (.integer 32)) (.integer 16)))) == WarpShuffle.divergentRefusal
#guard errorOf (WarpShuffle.check 0 block 0 (under (.binary .lt (.ident `tx) (.integer 48)))) ==
  WarpShuffle.divergentRefusal
-- #2804 P7: a name bound by unpacking keeps its class: `lane, warp = tx % 32, tx // 32`.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.assign (.unpack [`lane, `warp]) (.tuple [.binary .mod (.ident `tx) (.integer 32),
    .binary .floorDiv (.ident `tx) (.integer 32)]),
   .branch (.binary .lt (.ident `lane) (.integer 16)) [site] []])) == WarpShuffle.divergentRefusal
-- Whole warps: `tx < 64` is checked, and `tx // K == 0` holds on whole warps under the returned
-- launch premise `32 ∣ K ∧ 0 < K`.
#guard WarpShuffle.check 0 block 0 (under (.binary .lt (.ident `tx) (.integer 64))) matches .ok (1, [])
#guard WarpShuffle.check 0 block 0
  (under (.binary .eq (.binary .floorDiv (.ident `tx) (.ident `K)) (.integer 0))) matches .ok (1, [.ident `K])
-- A lane-divergent return before the site.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.branch (.binary .eq (.binary .mod (.ident `tx) (.integer 32)) (.integer 3)) [.invoke `T.thread_return []] [],
   site])) == WarpShuffle.exitRefusal
-- Lane-divergent exits from a loop: a `continue` before a site, and a `break` after one (seen on
-- the next pass).
private def lane3 : Value := .binary .eq (.binary .mod (.ident `tx) (.integer 32)) (.integer 3)
private def serial (body : List Statement) : Statement := .loop [`k] `T.serial [.pos (.integer 4)] body
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [serial [.branch lane3 [.continueLoop] [], site]])) == WarpShuffle.exitRefusal
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [serial [site, .branch lane3 [.breakLoop] []]])) == WarpShuffle.exitRefusal
-- Reviewer probes on loops (8031890792): the loop head is iterated to a fixpoint.
-- P1, a `while` condition that becomes lane-varying in the body.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++ [.assign (.variable `go) (.integer 0),
  .whileLoop (.binary .eq (.ident `go) (.integer 0)) [site, .assign (.variable `go) (.ident `tx)]])) ==
  WarpShuffle.divergentRefusal
-- P2, a loop-carried dependence chain of three steps.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.assign (.variable `a) (.integer 0), .assign (.variable `b) (.integer 0), .assign (.variable `c) (.integer 0),
   serial [.branch (.binary .eq (.ident `a) (.integer 0)) [site] [], .assign (.variable `a) (.ident `b),
     .assign (.variable `b) (.ident `c), .assign (.variable `c) (.ident `tx)]])) == WarpShuffle.divergentRefusal
-- P3, a lane-divergent return inside a `while T.warp_any` body: the next vote misses lane 3.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.whileLoop (.call `T.warp_any [.pos (.ident `x)]) [.branch lane3 [.invoke `T.thread_return []] []]])) ==
  WarpShuffle.exitRefusal
-- The same loops with warp-uniform updates pass.
#guard WarpShuffle.check 0 block 0 (tx :: xDecl ++ [.assign (.variable `go) (.integer 0),
  .whileLoop (.binary .eq (.ident `go) (.integer 0)) [site, .assign (.variable `go) (.integer 1)]]) matches .ok (1, [])
#guard WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.whileLoop (.call `T.warp_any [.pos (.ident `x)]) [.branch lane3 [.continueLoop] []], site]) matches .ok (2, [])
-- Re-review probes (8033985492): the state at a `continue` joins the loop head and the state at
-- a `break` joins the loop exit, and the head compares the stored scalars.
private def a0 : Statement := .assign (.variable `a) (.integer 0)
private def atx : Statement := .assign (.variable `a) (.ident `tx)
private def k0 : Value := .binary .eq (.ident `k) (.integer 0)
private def ifA0 (ss : List Statement) : Statement := .branch (.binary .eq (.ident `a) (.integer 0)) ss []
private def readsX : String := "warp exchange source lane 0 reads x before its first store"
-- C1, a warp-uniform `continue` skips `a = 0`: on the next pass only lane 0 reaches the site.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [a0, serial [ifA0 [site], atx, .branch k0 [.continueLoop] [], a0]])) == WarpShuffle.divergentRefusal
-- Control: without the `continue` the same loop passes.
#guard WarpShuffle.check 0 block 0 (tx :: xDecl ++ [a0, serial [ifA0 [site], atx, a0]]) matches .ok (1, [])
-- B1, a warp-uniform `break` skips `a = 0`, so `a` is lane-varying after the loop.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [a0, serial [atx, .branch k0 [.breakLoop] [], a0], ifA0 [site]])) == WarpShuffle.divergentRefusal
-- S1, a warp-uniform `continue` skips the store after a redeclaration of `x`.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [serial [site, xDecl.head!, .branch k0 [.continueLoop] [], .assign (.variable `x) (.integer 1)]])) == readsX
-- S0, a redeclaration with no store: the next pass reads `x` unstored.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++ [serial [site, xDecl.head!]])) == readsX
-- The quoted jumps: K25 `DD:354` (continue) and `DD:458` (break), K26 `DD:623` and `DD:700`, K28
-- `DC:249` (break) and `DC:287` (continue); K27 has none. All four bodies still pass `check` at
-- every sampled thread (the positive test above).
private partial def jumps : List Statement → Nat
  | [] => 0
  | s :: ss => jumps ss + match s with
    | .breakLoop | .continueLoop => 1
    | .branch _ y n => jumps y + jumps n
    | .loop _ _ _ b | .role _ b | .whileLoop _ b | .kernel _ _ b => jumps b
    | _ => 0
#guard [k25, k26, k27, k28].map jumps = [2, 2, 0, 2]
-- Up/down deltas: PTX reads the delta mod 32 (`b[4:0]`) and `srcLane` reads 0..31, so 33, -1
-- and a non-literal delta are refused by name; delta 1 passes.
private def shflUp (d : Value) : Statement := .assign (.variable `y) (.call `T.tvm_warp_shuffle_up
  [.pos (.neg (.integer 1)), .pos (.ident `x), .pos d, .pos (.integer 32), .pos (.integer 32)])
#guard [.integer 33, .neg (.integer 1), .ident `tx].all fun d =>
  errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++ [shflUp d])) == WarpShuffle.deltaRefusal
#guard WarpShuffle.check 0 block 0 (tx :: xDecl ++ [shflUp (.integer 1)]) matches .ok (1, [])
-- A site the reading does not cover keeps the DL-153 refusal, here a shuffle inside an expression.
#guard errorOf (WarpShuffle.lower 0 block 0 (tx :: xDecl ++
  [.assign (.variable `y) (.binary .add (shfl `x (.neg (.integer 1)) (.integer 0)) (.integer 1))])) ==
  WarpOps.shuffleRefusal
-- A shuffle stored into a buffer element is not a site either.
#guard errorOf (WarpShuffle.lower 0 block 0 (tx :: xDecl ++
  [.assign (.index `buf [.atIndex (.integer 0)]) (shfl `x (.neg (.integer 1)) (.integer 0))])) ==
  WarpOps.shuffleRefusal
-- `T.warp_any` outside a `while` condition, `T.warp_all`, a width of 16, and a partial block.
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.assign (.variable `y) (.call `T.warp_any [.pos (.ident `x)])])) == WarpShuffle.voteRefusal
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++
  [.whileLoop (.call `T.warp_all [.pos (.ident `x)]) []])) == WarpShuffle.voteRefusal
#guard errorOf (WarpShuffle.check 0 block 0 (tx :: xDecl ++ [.assign (.variable `y) (.call `T.tvm_warp_shuffle
  [.pos (.neg (.integer 1)), .pos (.ident `x), .pos (.integer 0), .pos (.integer 16), .pos (.integer 32)])])) ==
  "warp shuffle needs width and warp size 32"
#guard errorOf (WarpShuffle.check 0 [48, 1, 1] 0 (under (.boolean Bool.true))) == "warp exchange needs whole warps"

/-! ## Symbolic statements -/

example (vals : Fin 32 → Int) (l : Fin 32) : WarpShuffle.receive .idx vals 0 l = vals 0 :=
  WarpShuffle.receive_broadcast vals (by decide) l
example {K w l : Nat} (hK : 32 ∣ K) (hl : l < 32) : (32 * w + l) / K = 32 * w / K :=
  WarpShuffle.div_warp hK hl

#print axioms WarpShuffle.receive_broadcast
#print axioms WarpShuffle.receive_idx_uniform
#print axioms WarpShuffle.receive_any_uniform
#print axioms WarpShuffle.receive_any_iff
#print axioms WarpShuffle.receive_up
#print axioms WarpShuffle.receive_down
#print axioms WarpShuffle.div_warp
#print axioms WarpShuffle.mod_div_warp
#print axioms WarpShuffle.lt_warp
#print axioms WarpShuffle.threadLaunch_program
#print axioms WarpShuffle.threadLaunch_refused
#print axioms WarpShuffle.bindings_scoped

/-! ## The generated launch (#2804 P12, K27 `DC:62`) -/

/-- The K27 body the generated launch runs (`Program.threadBody`, F14): the alloc_var scalars
are cells `x[0]`, so `DC:62` reads `current_head[0]` and `DC:56` loads into it. -/
private def k27Gen : Scale.ThreadBody :=
  match VeriTile.Bench.References.CachedNotifyCombinePatched.program.threadBody with
  | .ok b => b
  | .error _ => ⟨[], []⟩

private def fact (n : Name) (v : Nat) : Statement := .assign (.variable n) (.integer v)
/-- One rank, one scan CTA, four tokens: the factory parameters, then the generated code. -/
private def genBody (code : List Statement) : List Statement :=
  [fact `num_ranks 1, fact `num_channels 1, fact `num_recv_tokens 4] ++ code

private def dense (region : String) (shape : List Nat) : Expr.Scalar :=
  .region { base := ⟨.global 0, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }
/-- Thread `tx` of CTA `b` of `T.Kernel(num_channels + 1, threads=128)` on rank 0 of 1. -/
private def genArgs (b tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := ⟨0, [b]⟩
  grid := [2]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := [(`send_head, dense "send_head" [4, 1]), (`channel_head_idx, dense "channel_head_idx" [1, 1]),
    (`channel_tail_idx, dense "channel_tail_idx" [1, 1]), (`barrier_signal, dense "barrier_signal" [1])]
  allocs := k27Gen.allocs
  support := Ops.supportConservative

private def σ1 : DistState := ⟨1, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private def startOf (code : List Statement) (b tx : Nat) : Except String Cursor :=
  WarpShuffle.generatedStart (genArgs b tx) σ1 (genBody code) []

private def dc62 : Statement :=
  .assign (.variable `head) (.call `T.tvm_warp_shuffle [.pos (.neg (.integer 1)),
    .pos (.index `current_head [.atIndex (.integer 0)]), .pos (.ident `j), .pos (.integer 32), .pos (.integer 32)])

-- `DC:62` is the one site of the generated body, in its cell form.
#guard (find (· == dc62) k27Gen.code).isSome
#guard (WarpShuffle.rewrite k27Gen.code).2 == 1
#guard Nested.uniformCheck (genBody k27Gen.code) matches .ok _
-- Before #2804 P12 the start was `initialCursor` on the unrewritten body, and `DC:62`'s value has
-- no `Expr.eval` reading.
#guard match (genArgs 1 0).toExecFrame σ1 with
  | .ok f => match Expr.eval f (match dc62 with | .assign _ v => v | _ => .integer 0) with
    | .error e => e == "unsupported scalar expression"
    | .ok _ => Bool.false
  | .error _ => Bool.false
-- Now every thread of both CTAs starts: the convergence check passes (`rank_id = tx // 32` is
-- warp-uniform), `DC:62` reads this thread's cell `#warp_exchange[0, #warp_occurrence[0]]`, the
-- counter starts at 0, and no shuffle is left.
#guard [0, 1].all fun b => (List.range 128).all fun tx => match startOf k27Gen.code b tx with
  | .ok p => p.todo.head? == some (.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0)) &&
      (find (· == .assign (.variable `head) (WarpShuffle.received 0)) p.todo).isSome &&
      !calls `T.tvm_warp_shuffle p.todo &&
      (p.names.lookup WarpShuffle.exchangeName).isSome && (p.names.lookup WarpShuffle.occurrenceName).isSome
  | .error _ => Bool.false
-- In the start frame (all-zero memory here) the cell read of `DC:62` evaluates.
#guard match startOf k27Gen.code 1 0 with
  | .ok p => (Expr.eval (p.frame σ1) (WarpShuffle.received 0)).toBool
  | .error _ => Bool.false
-- A body with no exchange site starts as before (`generatedStart_none`).
#guard match startOf k27Gen.code.dropLast 1 0, (genArgs 1 0).initialCursor σ1 (genBody k27Gen.code.dropLast) [] with
  | .ok p, .ok q => p.todo == q.todo && p.names.length == q.names.length
  | _, _ => Bool.false

/-! ### Refusals in the generated launch -/

private def setDc62 (v : Value) : Statement → Statement
  | s@(.assign (.variable `head) (.call `T.tvm_warp_shuffle _)) => if s == dc62 then .assign (.variable `head) v else s
  | s => s
private def dc62With (c : Name) (mask src : Value) : Value :=
  .call c [.pos mask, .pos (.index `current_head [.atIndex (.integer 0)]), .pos src, .pos (.integer 32), .pos (.integer 32)]
private def startErr (code : List Statement) : String := errorOf (startOf code 1 0)

-- A partial mask, and an up shuffle whose delta 33 is outside 0..31 (PTX reads it mod 32). A
-- source lane outside 0..31 of `tvm_warp_shuffle` itself is not refused: `__shfl_sync` reads it
-- mod the width (`srcLane`).
#guard startErr (mapS (setDc62 (dc62With `T.tvm_warp_shuffle (.integer 65535) (.ident `j))) k27Gen.code) ==
  WarpShuffle.maskRefusal
#guard startErr (mapS (setDc62 (dc62With `T.tvm_warp_shuffle_up (.neg (.integer 1)) (.integer 33))) k27Gen.code) ==
  WarpShuffle.deltaRefusal
#guard startErr (mapS (setDc62 (dc62With `T.tvm_warp_shuffle (.neg (.integer 1))
  (.binary .add (.ident `j) (.integer 32)))) k27Gen.code) == ""
-- `DC:62` under the lane-divergent `token_idx >= token_start_idx` of `DC:55`.
private def underDc55 : Statement → Statement
  | s@(.loop [`j] it a body) => if body.head? == some dc62 then
      .loop [`j] it a (.branch (.binary .ge (.ident `token_idx) (.ident `token_start_idx)) [dc62] [] :: body.tail) else s
  | s => s
#guard startErr (mapS underDc55 k27Gen.code) == WarpShuffle.divergentRefusal
-- Without the `DC:57` `else` store, a source lane reads `current_head` before its first store.
private def dropElse : Statement → Statement
  | .branch c [.invoke `T.ld a] [.assign (.index `current_head _) _] => .branch c [.invoke `T.ld a] []
  | s => s
#guard startErr (mapS dropElse k27Gen.code) ==
  "warp exchange source lane 0 reads current_head before its first store"
-- #2956 review: a site under `tx < K` with `K = 100` passes `check` only under the launch premise
-- `32 ∣ K ∧ 0 < K`, which is false here (warp 3 splits); the generated start refuses it.
private def underK : List Statement :=
  [fact `K 100, .assign (.variable `tx) (.call `T.get_thread_binding []), fact `v 7,
   .branch (.binary .lt (.ident `tx) (.ident `K)) [.assign (.variable `head) (.call `T.tvm_warp_shuffle
     [.pos (.neg (.integer 1)), .pos (.ident `v), .pos (.integer 0), .pos (.integer 32), .pos (.integer 32)])] []]
#guard WarpShuffle.check 0 [128, 1, 1] 99 underK matches .ok (1, [.ident `K])
#guard errorOf (WarpShuffle.generatedStart (genArgs 0 99) σ1 underK []) == WarpShuffle.premiseRefusal
-- K27 needs no launch premise at any thread of either CTA.
#guard [0, 1].all fun b => (List.range 128).all fun tx =>
  WarpShuffle.check 0 [128, 1, 1] tx (genBody k27Gen.code) matches .ok (1, [])
-- Only the cell `x[0]` is a store of `x`: with `DC:56` loading into `current_head[1]`, the `DC:55`
-- arm no longer stores `current_head`, so after the join a source lane reads it unstored.
private def ldCell1 : Statement → Statement
  | .branch c [.invoke `T.ld [src, .pos (.index `current_head _), nc]] e =>
    .branch c [.invoke `T.ld [src, .pos (.index `current_head [.atIndex (.integer 1)]), nc]] e
  | s => s
#guard startErr (mapS ldCell1 k27Gen.code) ==
  "warp exchange source lane 0 reads current_head before its first store"
-- A shuffle that is not a site keeps the executor's refusal: the start keeps it and `Expr.eval`
-- has no reading for it.
private def inExpr : Value := .binary .add (dc62With `T.tvm_warp_shuffle (.neg (.integer 1)) (.ident `j)) (.integer 1)
#guard match startOf (mapS (setDc62 inExpr) k27Gen.code) 1 0 with
  | .ok p => calls `T.tvm_warp_shuffle p.todo && match Expr.eval (p.frame σ1) inExpr with
    | .error e => e == "unsupported scalar expression"
    | .ok _ => Bool.false
  | .error _ => Bool.false

/-! ## `T.warp_reduce_sum` in the generated launch (#2804 P14, K23 `DD:111`) -/

/-- The K23 body the generated launch runs (`Program.threadBody`, F14): `cnt` is the cell
`cnt[0]`, so `DD:111` is `cnt[0] = T.warp_reduce_sum(cnt[0])`. -/
private def k23Gen : Scale.ThreadBody :=
  match VeriTile.Bench.References.NotifyDispatchPatched.programP1.threadBody with
  | .ok b => b
  | .error _ => ⟨[], []⟩

private def cnt0 : Value := .index `cnt [.atIndex (.integer 0)]
private def dd111 : Statement := .assign (.index `cnt [.atIndex (.integer 0)]) (.call `T.warp_reduce_sum [.pos cnt0])

/-- One rank, two channels (so CTA 1 has one dst rank), four tokens: the factory parameters and
statements, P1′ as `rank = 0`, then the generated code. -/
private def k23Body (code : List Statement) : List Statement :=
  [fact `num_ranks 1, fact `num_experts 2, fact `num_channels 2, fact `expert_alignment 1,
   fact `threads 128, fact `num_local_experts 2, fact `num_warps 4, fact `num_tokens 4, fact `rank 0] ++ code

private def boolTensor : Expr.Scalar :=
  .region { base := ⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, axes := Expr.denseAxes [4, 1], dtype := .bool }

/-- Thread `tx` of CTA `b` of `T.Kernel(num_ranks + 1, threads=threads)` on rank 0 of 1. -/
private def k23Args (b tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := ⟨0, [b]⟩
  grid := [2]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := [(`num_tokens_per_rank, dense "num_tokens_per_rank" [1]),
    (`num_tokens_per_expert, dense "num_tokens_per_expert" [2]),
    (`is_token_in_rank, boolTensor),
    (`moe_recv_counter_mapped, dense "moe_recv_counter_mapped" [1]),
    (`moe_recv_expert_counter_mapped, dense "moe_recv_expert_counter_mapped" [2]),
    (`per_rank_buffer, dense "per_rank_buffer" [1, 1]), (`per_expert_buffer, dense "per_expert_buffer" [1, 2]),
    (`barrier_signal, dense "barrier_signal" [1]), (`rank_prefix_matrix, dense "rank_prefix_matrix" [1, 1]),
    (`channel_prefix_matrix, dense "channel_prefix_matrix" [1, 2]),
    (`channel_start_offset, dense "channel_start_offset" [2, 1]), (`channel_end_offset, dense "channel_end_offset" [2, 1]),
    (`channel_head_idx, dense "channel_head_idx" [2, 1]), (`channel_tail_idx, dense "channel_tail_idx" [2, 1])]
  allocs := k23Gen.allocs
  support := Ops.supportConservative

private def k23Start (code : List Statement) (b tx : Nat) : Except String Cursor :=
  WarpShuffle.generatedStart (k23Args b tx) σ1 (k23Body code) []
private def k23Err (code : List Statement) : String := errorOf (k23Start code 1 0)

-- `DD:111` is the one site of the generated K23 body, in its cell form.
#guard (find (· == dd111) k23Gen.code).isSome
#guard (WarpShuffle.rewrite k23Gen.code).2 == 1
-- Before #2804 P14 the start was `initialCursor` on the unrewritten body, and `DD:111`'s value
-- has no `Expr.eval` reading.
#guard match (k23Args 1 0).toExecFrame σ1 with
  | .ok f => match Expr.eval f (.call `T.warp_reduce_sum [.pos (.integer 0)]) with
    | .error e => e == "unsupported scalar expression"
    | .ok _ => Bool.false
  | .error _ => Bool.false
-- The convergence and source-lane check passes at every thread with no launch premise: the
-- `DD:57` unpacking now classifies `warp_id = tx // 32` as warp-uniform on its own, the
-- `DD:102` channel loop starts at `warp_id`, and `cnt` is stored at `DD:108` before the lane
-- loop of `DD:109`.
#guard (List.range 128).all fun tx => WarpShuffle.check 0 [128, 1, 1] tx (k23Body k23Gen.code) matches .ok (1, [])
-- Every thread of both CTAs starts: `DD:111` reads this thread's cell
-- `#warp_exchange[0, #warp_occurrence[0]]`, the counter starts at 0, and no reduction is left.
#guard [0, 1].all fun b => (List.range 128).all fun tx => match k23Start k23Gen.code b tx with
  | .ok p => p.todo.head? == some (.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0)) &&
      (find (· == .assign (.index `cnt [.atIndex (.integer 0)]) (WarpShuffle.received 0)) p.todo).isSome &&
      !calls `T.warp_reduce_sum p.todo &&
      (p.names.lookup WarpShuffle.exchangeName).isSome && (p.names.lookup WarpShuffle.occurrenceName).isSome
  | .error _ => Bool.false
-- In the start frame the cell read of `DD:111` evaluates.
#guard match k23Start k23Gen.code 1 0 with
  | .ok p => (Expr.eval (p.frame σ1) (WarpShuffle.received 0)).toBool
  | .error _ => Bool.false

/-! ### Refusals of `T.warp_reduce_sum` -/

private def setDd111 (v : Value) : Statement → Statement
  | s => if s == dd111 then .assign (.index `cnt [.atIndex (.integer 0)]) v else s

-- The four other reductions have no reading.
#guard [`T.warp_reduce_max, `T.warp_reduce_min, `T.warp_reduce_bitand, `T.warp_reduce_bitor].all fun c =>
  k23Err (mapS (setDd111 (.call c [.pos cnt0])) k23Gen.code) == WarpShuffle.reduceKindRefusal
-- The pinned call takes one value; the `value=` keyword is that value.
#guard k23Err (mapS (setDd111 (.call `T.warp_reduce_sum [.pos cnt0, .pos (.integer 1)])) k23Gen.code) ==
  WarpShuffle.reduceArgsRefusal
#guard k23Err (mapS (setDd111 (.call `T.warp_reduce_sum [.keyword `val cnt0])) k23Gen.code) ==
  WarpShuffle.reduceArgsRefusal
#guard k23Err (mapS (setDd111 (.call `T.warp_reduce_sum [.keyword `value cnt0])) k23Gen.code) == ""
/-- Put `DD:111` under the condition `c`, in the loop body that holds it. -/
private def under111 (c : Value) : Statement → Statement
  | s@(.loop bs it a body) => if body.contains dd111 then
      .loop bs it a (body.map fun x => if x == dd111 then .branch c [dd111] [] else x) else s
  | s => s
-- `DD:111` under the lane-divergent `lane_id < 16`.
#guard k23Err (mapS (under111 (.binary .lt (.ident `lane_id) (.integer 16))) k23Gen.code) ==
  WarpShuffle.divergentRefusal
-- Under `tx < num_tokens` it needs the launch premise `32 ∣ num_tokens ∧ 0 < num_tokens`, which
-- the generated launch does not state.
#guard k23Err (mapS (under111 (.binary .lt (.ident `tx) (.ident `num_tokens))) k23Gen.code) ==
  WarpShuffle.premiseRefusal
-- Without the `DD:108` store `cnt = 0`, a lane reads `cnt` before its first store.
private def dropInit : Statement → Statement
  | .loop bs it a body => .loop bs it a (body.filter (· != .assign (.index `cnt [.atIndex (.integer 0)]) (.integer 0)))
  | s => s
#guard k23Err (mapS dropInit k23Gen.code) == "warp exchange source lane 0 reads cnt before its first store"
-- A reduction that is not the whole value of an assignment is refused by the check; with no
-- other site in the body the start keeps it, and `Expr.eval` has no reading for it.
private def plusOne : Value := .binary .add (.call `T.warp_reduce_sum [.pos cnt0]) (.integer 1)
#guard errorOf (WarpShuffle.check 0 [128, 1, 1] 0 (k23Body (mapS (setDd111 plusOne) k23Gen.code))) ==
  WarpShuffle.reduceShapeRefusal
#guard (WarpShuffle.rewrite (mapS (setDd111 plusOne) k23Gen.code)).2 == 0
-- With a second site (a warp sum into a name) the start refuses it by name.
#guard k23Err (mapS (setDd111 plusOne) k23Gen.code ++
  [.assign (.variable `y) (.call `T.warp_reduce_sum [.pos (.integer 1)])]) == WarpShuffle.reduceShapeRefusal

-- The reading: every lane receives the sum of the 32 operands.
example (vals : Fin 32 → Int) (l l' : Fin 32) :
    WarpShuffle.receive .sum vals 0 l = WarpShuffle.receive .sum vals 5 l' := rfl

#print axioms WarpShuffle.receive_sum
#print axioms WarpShuffle.faithful_sum

#print axioms WarpShuffle.generatedStart_none
#print axioms Unroll.threadLaunchLib_start
#print axioms Unroll.threadLaunchLib_start_warp
#print axioms Unroll.threadLaunchLib_refused
#print axioms Nested.threadLaunchAt_start
#print axioms Nested.threadLaunchAt_start_warp
#print axioms Nested.threadLaunchAt_refused

/-! ## Kernel-decided `K27Check 1 1 0` (#2804) -/

private def k27Tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
private def k27ClearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]
private def k27Acq : Statement :=
  .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])
private def k27Ld42 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
    .pos (.index `barrier_acq [.atIndex (.integer 0)]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]
private def k27If41 : Statement := .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [k27Ld42] []
private def k27Sync43 : Statement := .invoke `T.sync_threads []

private def k27Clear110 : List Statement :=
  [Cursor.rendezvousCall Bool.false `barrier_signal, k27ClearCall `channel_head_idx,
   k27ClearCall `channel_tail_idx, Cursor.rendezvousCall Bool.true `barrier_signal,
   k27Acq, k27If41, k27Sync43]

private def k27Scan110 : List Statement :=
  [Statement.assign (Place.variable `channel_id) (Value.binary Binary.sub (Value.ident `bx) (Value.integer 1)),
   Statement.assign (Place.variable `rank_id) (Value.binary Binary.floorDiv (Value.ident `tx) (Value.integer 32)),
   Statement.assign (Place.variable `lane_id) (Value.binary Binary.mod (Value.ident `tx) (Value.integer 32)),
   Statement.branch (Value.binary Binary.ge (Value.ident `rank_id) (Value.ident `num_ranks))
     [Statement.invoke `T.thread_return []] [],
   Statement.assign (Place.variable `tokens_per_channel)
     (Value.call `T.ceildiv [Argument.pos (Value.ident `num_recv_tokens), Argument.pos (Value.ident `num_channels)]),
   Statement.assign (Place.variable `token_start_idx)
     (Value.call `T.min
       [Argument.pos (Value.binary Binary.mul (Value.ident `tokens_per_channel) (Value.ident `channel_id)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign (Place.variable `token_end_idx)
     (Value.call `T.min
       [Argument.pos (Value.binary Binary.add (Value.ident `token_start_idx) (Value.ident `tokens_per_channel)),
        Argument.pos (Value.ident `num_recv_tokens)]),
   Statement.assign (Place.variable `last_head) (Value.call `T.alloc_var [Argument.pos (Value.string "int32")]),
   Statement.assign (Place.index `last_head [Index.atIndex (Value.integer 0)]) (Value.integer 33554432),
   Statement.loop [`token_idx_tail] `T.serial
     [Argument.pos (Value.binary Binary.sub (Value.ident `token_end_idx) (Value.integer 1)),
      Argument.pos (Value.binary Binary.sub (Value.ident `token_start_idx) (Value.integer 1)),
      Argument.pos (Value.neg (Value.integer 32))]
     [Statement.assign (Place.variable `token_idx) (Value.binary Binary.sub (Value.ident `token_idx_tail) (Value.ident `lane_id)),
      Statement.assign (Place.variable `current_head) (Value.call `T.alloc_var [Argument.pos (Value.string "int32")]),
      Statement.branch (Value.binary Binary.ge (Value.ident `token_idx) (Value.ident `token_start_idx))
        [Statement.invoke `T.ld
          [Argument.pos (Value.index `send_head [Index.atIndex (Value.ident `token_idx), Index.atIndex (Value.ident `rank_id)]),
           Argument.pos (Value.index `current_head [Index.atIndex (Value.integer 0)]),
           Argument.keyword `nc (Value.boolean Bool.true)]]
        [Statement.assign (Place.index `current_head [Index.atIndex (Value.integer 0)]) (Value.neg (Value.integer 1))],
      Statement.assign (Place.variable `expected_head) (Value.call `T.alloc_var [Argument.pos (Value.string "int32")]),
      Statement.assign (Place.index `expected_head [Index.atIndex (Value.integer 0)]) (Value.integer 0),
      Statement.loop [`j] `T.serial
        [Argument.pos (Value.call `T.min
          [Argument.pos (Value.integer 32),
           Argument.pos (Value.binary Binary.add
             (Value.binary Binary.sub (Value.ident `token_idx_tail) (Value.ident `token_start_idx))
             (Value.integer 1))])]
        [dc62,
         Statement.branch (Value.binary Binary.lt (Value.ident `head) (Value.integer 0))
           [Statement.branch (Value.binary Binary.eq (Value.ident `lane_id) (Value.ident `j))
             [Statement.assign (Place.index `expected_head [Index.atIndex (Value.integer 0)])
               (Value.binary Binary.sub (Value.neg (Value.index `last_head [Index.atIndex (Value.integer 0)])) (Value.integer 1))]
             []]
           [Statement.assign (Place.index `last_head [Index.atIndex (Value.integer 0)]) (Value.ident `head)]],
      Statement.branch
        (Value.binary Binary.and
          (Value.binary Binary.lt (Value.index `current_head [Index.atIndex (Value.integer 0)]) (Value.integer 0))
          (Value.binary Binary.ge (Value.ident `token_idx) (Value.ident `token_start_idx)))
        [Statement.assign
          (Place.index `send_head [Index.atIndex (Value.ident `token_idx), Index.atIndex (Value.ident `rank_id)])
          (Value.index `expected_head [Index.atIndex (Value.integer 0)])]
        []]]

private def k27Bx0 : Value := .binary .eq (.ident `bx) (.integer 0)
private def k27Code110 : List Statement := [k27Tid, .branch k27Bx0 k27Clear110 k27Scan110]

private def k27Allocs110 : List Allocation :=
  [⟨`barrier_acq, .var (.string "int32") none⟩, ⟨`last_head, .var (.string "int32") none⟩,
   ⟨`current_head, .var (.string "int32") none⟩, ⟨`expected_head, .var (.string "int32") none⟩]

-- Check that the literal AST matches `CachedNotifyCombinePatched.program.threadBody` exactly.
#guard match VeriTile.Bench.References.CachedNotifyCombinePatched.program.threadBody with
  | .ok b => b == ⟨k27Allocs110, k27Code110⟩
  | .error _ => Bool.false

/-- Launch facts + generated K27 body for `N = 1, C = 1, M = 0` (`threadsOf 1 = 128`). -/
private def k27GenBody110 : List Statement :=
  [fact `num_ranks 1, fact `num_channels 1, fact `num_recv_tokens 0,
    SyncCut.declareThreads 128] ++ BlocksCut.declare `barrier_signal 0 128 ++ k27Code110

private def checkOk1Empty : Except String (Nat × List Value) → Bool
  | .ok (1, []) => Bool.true
  | _ => Bool.false

private theorem checkOk1Empty_eq {x : Except String (Nat × List Value)}
    (h : checkOk1Empty x = Bool.true) : x = .ok (1, []) := by
  cases x with
  | error _ => cases h
  | ok p =>
    rcases p with ⟨n, ps⟩
    cases n with
    | zero => cases h
    | succ m =>
      cases m with
      | succ _ => cases h
      | zero =>
        cases ps with
        | nil => rfl
        | cons _ _ => cases h

private def checkErrEq (msg : String) : Except String (Nat × List Value) → Bool
  | .error e => e == msg
  | .ok _ => Bool.false

private theorem checkErrEq_eq {msg : String} {x : Except String (Nat × List Value)}
    (h : checkErrEq msg x = Bool.true) : x = .error msg := by
  cases x with
  | ok _ => cases h
  | error e =>
    simp only [checkErrEq, beq_iff_eq] at h
    rw [h]

/-- Kernel-decided `WarpShuffle.check` at thread `0` of K27 `(N=1, C=1, M=0)`. -/
theorem k27_check_110_tx0 :
    WarpShuffle.check 0 [128, 1, 1] 0 k27GenBody110 = .ok (1, []) :=
  checkOk1Empty_eq (by decide +kernel)

/-- Kernel-decided syntactic thread-independence of K27 `(N=1, C=1, M=0)`. -/
theorem k27_threadIndep_110 :
    WarpShuffle.threadIndepL k27GenBody110 = Bool.true := by
  decide +kernel

/-- The kernel decides `K27Check 1 1 0` across all 128 threads: thread `0` is decided in the
kernel (`k27_check_110_tx0`), and `WarpShuffle.check_indep_of_ok` transports it to every `tx < 128`. -/
theorem k27_check_110_kernel :
    ∀ tx, tx < 128 → WarpShuffle.check 0 [128, 1, 1] tx k27GenBody110 = .ok (1, []) :=
  fun _ _ => WarpShuffle.check_indep_of_ok k27_threadIndep_110 k27_check_110_tx0

/-- Negative control decided in the kernel: `DC:62` guarded by lane-divergent `lane_id < 16`
is refused with `WarpShuffle.divergentRefusal`. -/
private def k27GenBody110Divergent : List Statement :=
  [fact `num_ranks 1, fact `num_channels 1, fact `num_recv_tokens 0,
    SyncCut.declareThreads 128] ++ BlocksCut.declare `barrier_signal 0 128 ++
    [k27Tid, .branch k27Bx0 k27Clear110
      [Statement.assign (Place.variable `lane_id) (Value.binary Binary.mod (Value.ident `tx) (Value.integer 32)),
       Statement.assign (Place.variable `current_head) (Value.call `T.alloc_var [Argument.pos (Value.string "int32")]),
       Statement.assign (Place.index `current_head [Index.atIndex (Value.integer 0)]) (Value.integer 0),
       Statement.branch (Value.binary Binary.lt (Value.ident `lane_id) (Value.integer 16)) [dc62] []]]

theorem k27_check_110_divergent_refused :
    WarpShuffle.check 0 [128, 1, 1] 0 k27GenBody110Divergent = .error WarpShuffle.divergentRefusal :=
  checkErrEq_eq (by decide +kernel)

#axiomsClean WarpShuffle.valueEq_iff
#axiomsClean WarpShuffle.valueListEq_iff
#axiomsClean WarpShuffle.argListEq_iff
#axiomsClean WarpShuffle.indexListEq_iff
#axiomsClean WarpShuffle.check_indep_of_ok
#axiomsClean k27_check_110_tx0
#axiomsClean k27_threadIndep_110
#axiomsClean k27_check_110_kernel
#axiomsClean k27_check_110_divergent_refused

#print axioms WarpShuffle.valueEq_iff
#print axioms WarpShuffle.check_indep_of_ok
#print axioms k27_check_110_tx0
#print axioms k27_check_110_kernel
#print axioms k27_check_110_divergent_refused

/-! ## F14 cell-form `T.tvm_warp_shuffle` (#2804 P4, K25 `DD:440`/`DD:442`, K26 `DD:682`/`DD:684`) -/

private def dd440Cell : Statement :=
  .assign (.index `total_offset [.atIndex (.integer 0)])
    (.call `T.tvm_warp_shuffle [.pos (.neg (.integer 1)),
      .pos (.index `total_offset [.atIndex (.integer 0)]), .pos (.integer 0),
      .pos (.integer 32), .pos (.integer 32)])

private def dd442Cell : Statement :=
  .assign (.index `num_tokens_to_recv [.atIndex (.integer 0)])
    (.call `T.tvm_warp_shuffle [.pos (.neg (.integer 1)),
      .pos (.index `num_tokens_to_recv [.atIndex (.integer 0)]), .pos (.integer 0),
      .pos (.integer 32), .pos (.integer 32)])

-- Both quoted F14 generated bodies (K25 `DD:440`/`DD:442` and K26 `DD:682`/`DD:684`) contain the
-- cell-form shuffles; `WarpShuffle.rewrite` counts both sites and removes every `T.tvm_warp_shuffle`.
private def k25GenCode : List Statement :=
  match VeriTile.Bench.References.DispatchPatched.programP1P2.threadBody with
  | .ok b => b.code
  | .error _ => []

private def k26GenCode : List Statement :=
  match VeriTile.Bench.References.CachedDispatchPatched.programP1.threadBody with
  | .ok b => b.code
  | .error _ => []

#guard (find (· == dd440Cell) k25GenCode).isSome
#guard (find (· == dd442Cell) k25GenCode).isSome
#guard (WarpShuffle.rewrite k25GenCode).2 == 2
#guard !calls `T.tvm_warp_shuffle (WarpShuffle.rewrite k25GenCode).1
#guard (find (· == .assign (.index `total_offset [.atIndex (.integer 0)]) (WarpShuffle.received 0))
  (WarpShuffle.rewrite k25GenCode).1).isSome
#guard (find (· == .assign (.index `num_tokens_to_recv [.atIndex (.integer 0)]) (WarpShuffle.received 1))
  (WarpShuffle.rewrite k25GenCode).1).isSome

#guard (find (· == dd440Cell) k26GenCode).isSome
#guard (find (· == dd442Cell) k26GenCode).isSome
#guard (WarpShuffle.rewrite k26GenCode).2 == 2
#guard !calls `T.tvm_warp_shuffle (WarpShuffle.rewrite k26GenCode).1

-- #2987 F1 (8108028278): a cell store whose shuffle operand is a DIFFERENT cell `y[0]` stays
-- outside the admitted forms (DL-153); `(WarpShuffle.rewrite [s]).2 == 0` (catches mutation M5).
private def dd440DiffOperandCell : Statement :=
  .assign (.index `buf [.atIndex (.integer 0)])
    (.call `T.tvm_warp_shuffle [.pos (.neg (.integer 1)),
      .pos (.index `y [.atIndex (.integer 0)]), .pos (.integer 0),
      .pos (.integer 32), .pos (.integer 32)])

theorem k25_dd440_diff_operand_not_site :
    (WarpShuffle.rewrite [dd440DiffOperandCell]).2 = 0 := by
  decide +kernel

-- #2987 F2 (8108028278): on the generated K25 body (`DispatchPatched.programP1P2.threadBody`),
-- F14's zero store (`zeroDecls`) initializes `total_offset[0]` on lane 0 regardless of election,
-- so `WarpShuffle.check` passes at `ℓ = 7` as well as `ℓ = 0`; the `ℓ = 0` dependence on the
-- generated body is carried by DL-152 alone (unlike hand-written `k25Dd440CellBody` below).
#guard match WarpShuffle.check 0 [768, 1, 1] 0 k25GenCode with
  | .ok (2, []) => Bool.true
  | _ => Bool.false
#guard match WarpShuffle.check 7 [768, 1, 1] 0 k25GenCode with
  | .ok (2, []) => Bool.true
  | _ => Bool.false

/-- Minimal K25 `DD:440`/`DD:442` F14 cell body without `zeroDecls`: `total_offset` and
`num_tokens_to_recv` are stored only under `T.shuffle_elect(32)` before the lane-0 broadcast. -/
private def k25Dd440CellBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .assign (.variable `total_offset) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.variable `num_tokens_to_recv) (.call `T.alloc_var [.pos (.string "int32")]),
   .branch (.call `T.shuffle_elect [.pos (.integer 32)])
     [.assign (.index `total_offset [.atIndex (.integer 0)]) (.integer 1),
      .assign (.index `num_tokens_to_recv [.atIndex (.integer 0)]) (.integer 2)] [],
   dd440Cell,
   .update (.index `total_offset [.atIndex (.integer 0)]) .add (.integer 4),
   dd442Cell]

private def k25Dd440UnstoredBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .assign (.variable `total_offset) (.call `T.alloc_var [.pos (.string "int32")]),
   dd440Cell]

private def k25Dd440DivergentBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .assign (.variable `lane_id) (.binary .mod (.ident `tx) (.integer 32)),
   .assign (.variable `total_offset) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `total_offset [.atIndex (.integer 0)]) (.integer 1),
   .branch (.binary .lt (.ident `lane_id) (.integer 16)) [dd440Cell] []]

private def k25Dd440DynamicLaneBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .assign (.variable `j) (.integer 0),
   .assign (.variable `total_offset) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `total_offset [.atIndex (.integer 0)]) (.integer 1),
   .assign (.index `total_offset [.atIndex (.integer 0)])
     (.call `T.tvm_warp_shuffle [.pos (.neg (.integer 1)),
       .pos (.index `total_offset [.atIndex (.integer 0)]), .pos (.ident `j),
       .pos (.integer 32), .pos (.integer 32)])]

private def checkOk2Empty : Except String (Nat × List Value) → Bool
  | .ok (2, []) => Bool.true
  | _ => Bool.false

private theorem checkOk2Empty_eq {x : Except String (Nat × List Value)}
    (h : checkOk2Empty x = Bool.true) : x = .ok (2, []) := by
  cases x with
  | error _ => cases h
  | ok p =>
    rcases p with ⟨n, ps⟩
    cases n with
    | zero => cases h
    | succ m =>
      cases m with
      | zero => cases h
      | succ k =>
        cases k with
        | succ _ => cases h
        | zero =>
          cases ps with
          | nil => rfl
          | cons _ _ => cases h

theorem k25_dd440_cell_check_lane0 :
    WarpShuffle.check 0 [768, 1, 1] 0 k25Dd440CellBody = .ok (2, []) :=
  checkOk2Empty_eq (by decide +kernel)

theorem k25_dd440_cell_check_lane1 :
    WarpShuffle.check 0 [768, 1, 1] 1 k25Dd440CellBody = .ok (2, []) :=
  checkOk2Empty_eq (by decide +kernel)

theorem k25_dd440_cell_check_warp1_lane0 :
    WarpShuffle.check 0 [768, 1, 1] 32 k25Dd440CellBody = .ok (2, []) :=
  checkOk2Empty_eq (by decide +kernel)

theorem k25_dd440_cell_unstored_refused :
    (WarpShuffle.check 0 [768, 1, 1] 0 k25Dd440UnstoredBody).isOk = Bool.false := by
  decide +kernel

#guard errorOf (WarpShuffle.check 0 [768, 1, 1] 0 k25Dd440UnstoredBody) ==
  "warp exchange source lane 0 reads total_offset before its first store"

theorem k25_dd440_cell_divergent_refused :
    WarpShuffle.check 0 [768, 1, 1] 0 k25Dd440DivergentBody =
      .error WarpShuffle.divergentRefusal :=
  checkErrEq_eq (by decide +kernel)

theorem k25_dd440_cell_partial_warp_refused :
    WarpShuffle.check 0 [48, 1, 1] 0 k25Dd440CellBody =
      .error "warp exchange needs whole warps" :=
  checkErrEq_eq (by decide +kernel)

theorem k25_dd440_cell_lit_lane_not_indep :
    WarpShuffle.threadIndepL [dd440Cell] = Bool.false := by
  decide +kernel

theorem k25_dd440_cell_dynamic_lane_tx0 :
    WarpShuffle.check 0 [768, 1, 1] 0 k25Dd440DynamicLaneBody = .ok (1, []) :=
  checkOk1Empty_eq (by decide +kernel)

theorem k25_dd440_cell_dynamic_lane_indep :
    ∀ tx, tx < 768 → WarpShuffle.check 0 [768, 1, 1] tx k25Dd440DynamicLaneBody = .ok (1, []) :=
  fun _ _ => WarpShuffle.check_indep_of_ok (by decide +kernel) k25_dd440_cell_dynamic_lane_tx0

#axiomsClean k25_dd440_diff_operand_not_site
#axiomsClean k25_dd440_cell_check_lane0
#axiomsClean k25_dd440_cell_check_lane1
#axiomsClean k25_dd440_cell_check_warp1_lane0
#axiomsClean k25_dd440_cell_unstored_refused
#axiomsClean k25_dd440_cell_divergent_refused
#axiomsClean k25_dd440_cell_partial_warp_refused
#axiomsClean k25_dd440_cell_lit_lane_not_indep
#axiomsClean k25_dd440_cell_dynamic_lane_indep

end TileScaleWarpShuffleTests
