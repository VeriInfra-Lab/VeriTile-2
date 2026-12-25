import VeriTile.TileLang.Scale.CursorLoop
import bench.tilelang.deepep_v1.intranode.References
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! #2804 F7c. Static serial loops around a communication site, unrolled before the cursor
starts. The positive site is K23 `DD:67`:

    for i in T.serial(num_local_experts):
        T.st(per_expert_buffer[rank, i], num_tokens_per_expert[tx * num_local_experts + i], dst_pe=tx)

The K23 reference does not elaborate before F9 (scalar `rank`, then the `DD:57` tuple), so
the statement is written out here, specialized to `num_local_experts = 2`. The loops of the
quoted K25, K26, K27 and K28 references keep the DL-121 refusal; the last section checks why. -/
namespace TileScaleCursorLoopTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)

/-- `DD:68`. -/
private def st : Statement :=
  .invoke `T.st [.pos (idx `per_expert_buffer [.ident `rank, .ident `i]),
    .pos (idx `num_tokens_per_expert [.binary .add (.binary .mul (.ident `tx) (.integer 2)) (.ident `i)]),
    .keyword `dst_pe (.ident `tx)]

/-- `DD:67` around `DD:68`, under `DD:65` `if tx < num_ranks:`. -/
private def dd67 : Statement := .loop [`i] `T.serial [.pos (.integer 2)] [st]
private def dd65 : Statement := .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [dd67] []

/-! ## The transformation -/

-- DD:67 becomes its two iterations, also inside the DD:65 branch.
#guard Unroll.unrollL [] [dd67] == [Unroll.unit `i 0 [st], Unroll.unit `i 1 [st]]
#guard Unroll.unrollL [] [dd65] ==
  [.branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [Unroll.unit `i 0 [st], Unroll.unit `i 1 [st]] []]
-- `range` and an explicit step: `for i in range(1, 6, 2)` visits 1, 3, 5.
#guard Unroll.unrollL [] [.loop [`i] `range [.pos (.integer 1), .pos (.integer 6), .pos (.integer 2)] [st]] ==
  [Unroll.unit `i 1 [st], Unroll.unit `i 3 [st], Unroll.unit `i 5 [st]]

/-- The unrolled DD:65 branch has the source's meaning, in every frame. -/
theorem dd65_unroll (ctx : Worker) (f : Expr.Frame) :
    (stmtsFx ctx (Unroll.unrollL [] [dd65])).run f = (stmtsFx ctx [dd65]).run f :=
  Unroll.unrollL_run ctx [] [dd65] f

/-! ## The walk stops at each iteration -/

private def frame (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  ⟨.single default, names, [], none⟩

private def cta : Cta := ⟨0, [0]⟩
private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }
private def w : Worker := ⟨ctx, some (0, 0)⟩
private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

-- The F7a walk refuses the source loop ...
example : ((Nested.walkL w [] okChk [dd67] [] (.leaf (okChk []) [])).run (frame [])).map Prod.snd =
    .error Nested.loopRefusal := by rfl'
-- ... and this module's walk stops before the first iteration of the unrolled stream.
example : ((Unroll.walkL w [] okChk (Unroll.unrollL [] [dd65]) [] (.leaf (okChk []) [])).run
    (frame [(`tx, .integer 0), (`num_ranks, .integer 4)])).map Prod.snd =
      .ok [Unroll.unit `i 0 [st], Unroll.unit `i 1 [st]] := by rfl'

/-! ## End to end through the unchanged resolver -/

private def flag : Addr := ⟨.global 0, ⟨"flag"⟩, 0⟩
-- The resolver on main admits literal signal indices only, so the site does not use `i`.
private def inc : Statement :=
  .invoke `T.atom_add [.pos (.index `flag [.atIndex (.integer 0)]), .pos (.integer 1)]
private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32
private def cw : Worker := ⟨ctx, none⟩

/-- `for i in T.serial(2): T.atom_add(flag[0], 1)`, unrolled at the start. -/
private def start : Cursor := Unroll.unrollStart
  { names := [(`flag, .region ⟨flag, [⟨2, 1⟩], .int, Bool.false⟩)], fixed := [`flag],
    floats := none, signals := [`flag], todo := [.loop [`i] `T.serial [.pos (.integer 2)] [inc]] }

private noncomputable def event (pc : Except String Cursor) (σ : DistState) :
    Option (Addr × Except String Cursor) :=
  match (Unroll.program cw layout).next pc σ with
  | .emitGroup ⟨_, .access .update dst (.atomic .gpu .relaxed), _⟩ [] k => some (dst, k [some (VeriTile.Triton.MemCell.of .nat (0 : Nat))])
  | _ => none

-- The unchanged cursor and the F7a program refuse the segment.
example (σ : DistState) :
    ((Cursor.program cw layout).segment (.ok { start with todo := [.loop [`i] `T.serial
      [.pos (.integer 2)] [inc]] })).run σ = none := by rfl'
-- The first event updates `flag[0]`, resolved in the scope of iteration 0.
example (σ : DistState) : (event (.ok start) σ).map Prod.fst = some flag := by rfl'
-- Its continuation has left the scope and holds the rest of iteration 0, then iteration 1.
example (σ : DistState) : (event (.ok start) σ).map (fun e => e.2.map fun c => (c.names.length,
    c.fixed, c.todo)) = some (.ok (1, [`flag], [Unroll.unit `i 0 [], Unroll.unit `i 1 [inc]])) := by
  rfl'
-- The second event is iteration 1's, and then the program finishes.
example (σ : DistState) : ((event (.ok start) σ).bind fun e => event e.2 σ).map Prod.fst =
    some flag := by rfl'
example (σ : DistState) : ((event (.ok start) σ).bind fun e => (event e.2 σ).map fun e' =>
    match (Unroll.program cw layout).next e'.2 σ with | .finish => Bool.true | _ => Bool.false) =
    some Bool.true := by rfl'
-- After F1 (#2825) the `T.st` arm resolves at DD:67; it refuses the stored value, which reads
-- `num_tokens_per_expert` (DL-111).
example : (Unroll.cutIn w layout (Cursor.start (frame [(`tx, .integer 0)]) [Unroll.unit `i 0 [st]] [])
    (frame [(`tx, .integer 0)])).map (fun _ => ()) = .error "st value reads memory" := by rfl'

/-! ## Refusals -/

-- A bound that is not a literal, a body that binds its result, a body of two statements and
-- a zero-iteration loop are not unrolled. A name bound is evaluated by the walk since #2804 P5,
-- and since #2804 P5b the walk takes a body of two sites iteration by iteration
-- (`TileScaleCursorLoopDynamic`).
private def dyn : Statement := .loop [`i] `T.serial [.pos (.ident `n)] [inc]
private def binds : Statement := .loop [`i] `T.serial [.pos (.integer 2)]
  [.assign (.variable `old) (.call `T.atom_add [.pos (.index `flag [.atIndex (.integer 0)]), .pos (.integer 1)])]
private def two : Statement := .loop [`i] `T.serial [.pos (.integer 2)] [inc, inc]
private def none0 : Statement := .loop [`i] `T.serial [.pos (.integer 0)] [inc]
#guard [dyn, binds, two, none0].all fun s => Unroll.unrollL [`flag] [s] == [s]
example : ((Unroll.walkL w [`flag] okChk [two] [] (.leaf (okChk []) [])).run (frame [])).map Prod.snd =
    .ok [Unroll.unit `i 0 [inc, inc], Unroll.unit `i 1 [inc, inc]] := by rfl'

/-! ## CTA uniformity (DL-120) applies to admitted loops -/

private def sync : Statement := .invoke `T.sync_threads []
private def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
private def syncLoop : Statement := .loop [`i] `T.serial [.pos (.integer 2)] [sync]
-- A barrier in an admitted loop is unrolled, and passes the uniformity check under a
-- grid-binder branch ...
#guard Unroll.unrollL [] [syncLoop] == [Unroll.unit `i 0 [sync], Unroll.unit `i 1 [sync]]
#guard match Nested.uniformCheck [.branch (.binary .eq (.ident `bx) (.integer 0)) [syncLoop] []] with
  | .ok _ => Bool.true | .error _ => Bool.false
-- ... and refuses the launch under a thread-index branch.
example (env : Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (Unroll.threadLaunch env σ threads [tid, .branch (.binary .lt (.ident `tx) (.integer 1))
      [syncLoop] []] [] none).start actor =
      (threads actor).map fun _ => .error Nested.divergentRefusal :=
  Unroll.threadLaunch_refused (by rfl) actor

/-! ## A continuation that changes the scope is refused (DL-123) -/

-- The frame binds no block thread count, so the F5 `T.sync_threads()` arm refuses the
-- barrier's cut (DL-110).
example : (Unroll.cutIn w layout (Cursor.start (frame []) [Unroll.unit `i 0 [sync]] [])
    (frame [])).map (fun _ => ()) = .error "sync_threads needs the block thread count" := by rfl'
-- The F5 sync arm continues with a phase name added to the scope
-- (`(SyncCut.phaseName, k + 1)`). Since the arm above stops before that, this stand-in
-- continuation adds a name (`phase`) itself; it is refused by name instead of losing the name.
private def scope0 : Cursor := Cursor.start (Unroll.enter (frame []) `i 0) [] []
private def phased : Cursor := { scope0 with names := (`phase, .integer 1) :: scope0.names }
example : Unroll.exitChecked (frame []) `i 0 [] phased = .error Unroll.scopeRefusal := by rfl'
-- A continuation that keeps the scope leaves it, with the rest of the iteration.
example : (Unroll.exitChecked (frame []) `i 0 [] scope0).map (·.todo) =
    .ok [Unroll.unit `i 0 []] := by rfl'
-- Changed fixed names are refused as well.
example : Unroll.exitChecked (frame []) `i 0 [] { scope0 with fixed := [] } =
    .error Unroll.scopeRefusal := by rfl'

/-! ## The loops of the quoted K25–K28 references stay refused -/

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

/-- Every `for` or `while` statement that hides a site, outer first. -/
private partial def siteLoops : List Statement → List Statement
  | [] => []
  | s :: ss =>
    let here := match s with
      | .loop _ _ _ b | .whileLoop _ b => if Macro.anyNestedList (Cursor.site []) b then [s] else []
      | _ => []
    let inner := match s with
      | .branch _ a b => siteLoops a ++ siteLoops b
      | .loop _ _ _ b | .whileLoop _ b | .role _ b => siteLoops b
      | _ => []
    here ++ inner ++ siteLoops ss

/-- The shape (b) needs whatever the bounds: a `for` loop around one site that binds nothing. -/
private def oneSite : Statement → Bool
  | .loop [_] _ _ [t] => Cursor.site [] t && (Macro.rebinds t).isEmpty
  | _ => Bool.false

private def k25 := kernelBody VeriTile.Bench.References.NcAdmission.k25Original
private def k26 := kernelBody VeriTile.Bench.References.NcAdmission.k26Original
private def k27 := kernelBody VeriTile.Bench.References.CachedNotifyCombine.program
private def k28 := kernelBody VeriTile.Bench.References.NcAdmission.k28Original

-- The scan uses `Cursor.site []`, with no signal names, so a loop whose only site is a signal
-- guard would be missed; none was found in these references.
-- K25: `DD:332`/`DD:343` (sender) and `DD:451`/`DD:452` (receiver) are
-- `while` loops, and the receiver's `DD:467`/`DD:481` `for` loops bind
-- `token_idx_in_buffer`/`local_src_idx`. K26 has the same six at `DD:601`/`DD:612`,
-- `DD:693`/`DD:694` (694 is the spin) and `DD:709`/`DD:722`.
#guard (siteLoops k25).length == 6 && (siteLoops k25).all (!oneSite ·)
#guard (siteLoops k26).length == 6 && (siteLoops k26).all (!oneSite ·)
-- K27: `DC:52` binds `token_idx`, `current_head` and `expected_head`.
#guard (siteLoops k27).length == 1 && (siteLoops k27).all (!oneSite ·)
-- K28: `DC:171`, `DC:242` and `DC:285` are `while` loops; `DC:183`, `DC:276`, `DC:308`,
-- `DC:310` and `DC:331` bind names or hold several statements. The `DC:311` `T.vectorized`
-- loop around `DC:312` has one site but is not serial.
#guard (siteLoops k28).length == 9 &&
  (siteLoops k28).all fun s => !oneSite s || match s with
    | .loop _ `T.vectorized .. => Bool.true
    | _ => Bool.false
#guard [k25, k26, k27, k28].all fun b => Unroll.unrollL [] b == b
-- K22 (`get_dispatch_layout`) and K24 (`cached_notify_dispatch`) have no site in a loop.
#guard (siteLoops (kernelBody VeriTile.Bench.References.GetDispatchLayout.program)).isEmpty
#guard (siteLoops (kernelBody VeriTile.Bench.References.CachedNotifyDispatch.program)).isEmpty

end TileScaleCursorLoopTests
