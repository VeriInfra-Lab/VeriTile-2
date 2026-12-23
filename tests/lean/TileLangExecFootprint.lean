import VeriTile.TileLang.Scale.Cursor
import VeriTile.TileLang.DSL.RegionName
import bench.tilelang.examples.reduce.Kernels
import bench.tilelang.examples.softmax.Kernels
import bench.tilelang.moe.all_to_all_single_2d.Kernels
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.nanogpt.layernorm.tilelang.Kernels
import VeriTile.TileLang.Scale.TileLangLaunch
import VeriTile.Dist.Protocol.Basic

/-! Non-vacuity of `Segment.ofTileStmts_footprintSound` (#2596): every hypothesis holds for the
LayerNorm forward body of the nanoGPT pilot, so its segment has sound footprints. -/
namespace TileLangExecFootprintTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Bench.NanoGPT.LayerNorm.Tile (forwardBody)

private def cta : Cta := ⟨0, [0]⟩

private def frag (n : Name) (k : Nat) : Allocation :=
  ⟨n, .fragment (.list [.integer k]) (.ident `T.float32)⟩

private def ctx : Context :=
  { mode := .tileLang, rounding := .triv, support := Ops.supportConservative,
    allocs := [frag `x_frag 4, frag `diff_sq 4, frag `sum_x 1, frag `sum_sq 1], cta }

private def glob (name : String) (shape : List Nat) : Expr.Scalar :=
  .region ⟨⟨.global 0, ⟨name⟩, 0⟩, Expr.denseAxes shape, .fp32, Bool.false⟩

private def names : List (Name × Expr.Scalar) :=
  [(`row, .integer 1), (`X, glob "X" [2, 4]), (`W, glob "W" [4]), (`B, glob "B" [4]),
   (`Y, glob "Y" [2, 4]), (`Mean, glob "Mean" [2]), (`Rstd, glob "Rstd" [2])]

private noncomputable def frame (σ : DistState) : Expr.Frame :=
  ⟨σ, names, names.map Prod.fst, some (.real .triv)⟩

theorem allocsScoped : AllocsScoped ctx := by
  intro a ha
  simp only [ctx, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl | rfl <;> decide

theorem namesScoped (σ : DistState) : Expr.Scoped (.cta ctx.cta) (frame σ).names := by
  intro n r h
  simp only [frame, names, glob, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ <;> cases h <;> decide

/-- The LayerNorm forward segment of CTA 0 has sound footprints. -/
theorem forward_footprintSound (σ : DistState) :
    (Segment.ofTileStmts ctx (frame σ) (forwardBody 4 Bool.true)).FootprintSound :=
  Segment.ofTileStmts_footprintSound ctx (frame σ) _ (contractsSound ctx) allocsScoped
    (namesScoped σ)

end TileLangExecFootprintTests

namespace ThreadLaunchTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist.Protocol.Examples
open VeriTile.Triton (MemCell)

set_option maxRecDepth 8000
set_option maxHeartbeats 3000000

private def word (i : Nat) : Addr := ⟨.global 1, ⟨"flag"⟩, i⟩

private def args : ScaleArgs where
  rank := 1
  numRanks := 2
  cta := ⟨1, [2]⟩
  binders := [`bx]
  grid := [4]
  threads := [64, 1, 1]
  threadCoord := [37, 0, 0]
  tensors := [(`flag, .region ⟨word 0, [⟨64, 1⟩], .int, Bool.false⟩)]
  signalRegion _ := some .int32
  support := Ops.supportConservative

private def actor : Agent := .thread ⟨1, [2]⟩ 1 37
private def slot : Value := .index `flag [.atIndex (.ident `i)]
private def setup : Statement := .assign (.variable `i) (.call `T.get_thread_binding [])
private def inc : Statement := .invoke `T.atom_add [.pos slot, .pos (.call `T.get_num_ranks [])]
private def guardSite : Statement := .branch (.binary .lt (.call `T.get_rank []) slot) [] []

private noncomputable def fixture (a : ScaleArgs) (site : Statement) :=
  threadLaunch (exampleEnv writes) exampleState (fun t => if t = actor then some a else none)
    [setup, site] [`flag]

/-- Check segment success before inspecting the emitted action. -/
private noncomputable def fire (a : ScaleArgs) (site : Statement) :
    Option (Next (Except String Cursor)) := do
  let launch := fixture a site
  let pc ← launch.start actor
  let _ ← ((launch.program actor).segment pc).run exampleState
  return (launch.program actor).next pc exampleState

example : (match fire args inc with
    | some (.emitGroup ⟨agent, .access .update dst (.atomic .gpu .relaxed), .update f⟩ [] _) =>
      some (agent, dst, f (.of .nat 7))
    | _ => none) = some (actor, word 37, MemCell.of .nat 9) := by rfl'

example : (match fire args guardSite with
    | some (.emitGroup ⟨agent, .access .load dst .plain, .noValue⟩ [] _) => some (agent, dst)
    | _ => none) = some (actor, word 37) := by rfl'

example : (fixture args inc).start (.thread ⟨1, [2]⟩ 0 5) = none := by rfl'
example : (fixture {args with threadCoord := [5, 0, 0]} inc).start actor =
    some (.error "TileScale thread identity mismatch") := by rfl'
example : fire {args with threadCoord := [5, 0, 0]} inc = none := by rfl'
example : (fixture {args with numRanks := 3} inc).start actor =
    some (.error "ScaleArgs.numRanks differs from DistState.numRanks") := by rfl'
example : (fixture args (.kernel [] [] [])).start actor =
    some (.error "nested kernel in TileScale thread body") := by rfl'

-- The launch-time queryFrame has no local bindings, including the prefix's i.
example : (fixture args (.invoke `T.atom_add [.pos slot,
    .pos (.call `T.get_thread_binding [.pos (.ident `i)])])).start actor =
    some (.error s!"unbound name {(`i : Name)}") := by rfl'
#guard s!"unbound name {(`i : Name)}" == "unbound name i"

-- The int64 signal region passes entry. Cursor rejects it inside the segment.
example : ((fixture {args with signalRegion := fun _ => some .int64} guardSite).start actor).map
    (·.map fun _ => ()) = some (.ok ()) := by rfl'
example : fire {args with signalRegion := fun _ => some .int64} guardSite = none := by rfl'

end ThreadLaunchTests

/-! #2637, adapted: counter spelling of an existing loop. Read the staging body from K-L.3. Only its loop header and final
increment are adapted here. The original quotation still uses T.serial. -/
namespace TileLangCounterTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Bench.TileLang.Examples.Reduce (rowWiseSumKernel)
open VeriTile.TileLang.Ops (floatCell)

private def cta : Cta := ⟨0, [0]⟩

private def ctx : Context :=
  { mode := .tileLang, rounding := .triv, support := Ops.supportConservative,
    allocs := [], cta }

private def staging : List Statement :=
  match rowWiseSumKernel.definition with
  | .direct ⟨_, _, [_, _, .kernel _ _ [_, _, .loop [`j] `T.serial [.pos (.ident `B)] body, _, _], _]⟩ => body
  | _ => []

example : staging = [.assign (.index `Row [.atIndex (.integer 0), .atIndex (.ident `j)])
    (.index `X [.atIndex (.ident `i), .atIndex (.ident `j)])] := by rfl

private def test : Value := .binary .lt (.ident `j) (.ident `B)
private def stage (step : Nat) : List Statement :=
  [.assign (.variable `j) (.integer 0),
   .whileLoop test (staging ++ [.update (.variable `j) .add (.integer step)])]

private def row (j : Nat) : Addr := ⟨.fragment cta, ⟨"Row"⟩, j⟩

private noncomputable def initial : DistState :=
  { DistState.single default with
    cell := fun p => floatCell .fp32 (some (if p.region.name = "X" then (p.offset : ℝ) + 1 else 0)) }

private noncomputable def input : Expr.Frame :=
  ⟨initial, [(`i, .integer 0), (`B, .integer 2),
    (`Row, .region ⟨row 0, Expr.denseAxes [1, 2], .fp32, Bool.false⟩),
    (`X, .region ⟨⟨.global 0, ⟨"X"⟩, 0⟩, Expr.denseAxes [1, 2], .fp32, Bool.false⟩)],
    [`i, `B, `Row, `X], some (.real .triv)⟩

private theorem input_scoped : Expr.Scoped (.cta cta) input.names := by
  intro n r h
  simp only [input, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ <;> cases h <;> decide

theorem stage_sound : (Segment.ofTileStmts ctx input (stage 1)).FootprintSound :=
  Segment.ofTileStmts_footprintSound ctx input _ (contractsSound ctx)
    (by simp [AllocsScoped, ctx]) input_scoped

set_option maxRecDepth 8000 in
set_option maxHeartbeats 1000000 in
theorem staging_runs :
    ((Segment.ofTileStmts ctx input (stage 1)).run initial).map
        (fun σ => (σ.cell (row 0), σ.cell (row 1))) =
      some (initial.cell ⟨.global 0, ⟨"X"⟩, 0⟩, initial.cell ⟨.global 0, ⟨"X"⟩, 1⟩) := by
  rfl'

example : execStmts ctx input (stage 2) = .error "expected a final unit counter increment" := by
  rfl'

private def waitSite : Statement := .invoke `T.wait_eq [.pos (.ident `flag), .pos (.integer 2)]

set_option maxRecDepth 8000 in
set_option maxHeartbeats 1000000 in
example :
    let p := Scale.Cursor.start input (stage 1 ++ [waitSite, .ret (.ident `j)])
    ((p.next ctx initial).toOption.join.map fun (s, q) => (s, q.names.lookup `j, q.todo)) =
      some (waitSite, some (.integer 2), [.ret (.ident `j)]) := by
  rfl'

/-- #2648. Local control flow must never erase a nested wait. -/
example : (Scale.Cursor.start input [.whileLoop test [waitSite,
    .update (.variable `j) .add (.integer 1)]]).next ctx initial =
    .error "nested communication site inside local control flow" := by rfl'

example : (Scale.Cursor.start input [.branch (.boolean Bool.false) [waitSite] []]).next ctx initial =
    .error "nested communication site inside local control flow" := by rfl'

end TileLangCounterTests

namespace TileLangCutTests
open Lean VeriTile.Dist VeriTile.TileLang
open VeriTile.Triton (MemCell)

private def a : Agent := .cta ⟨0, [0]⟩
private def flag : Addr := ⟨.global 0, ⟨"flag"⟩, 0⟩
private def cell : Value := .index `flag [.atIndex (.integer 0)]
private def inc : Statement :=
  .assign (.variable `old) (.call `T.atom_add [.pos cell, .pos (.integer 1)])
private def cmp : Value := .binary .lt (.ident `i) cell
private def step : Statement := .update (.variable `i) .add (.integer 1)
private def loop : Statement := .whileLoop cmp [step]
private def branch : Statement := .branch cmp [inc] [.ret (.ident `i)]
private def pc : Scale.Cursor :=
  { names := [(`i, .integer 1), (`flag, .region ⟨flag, [⟨1, 1⟩], .int, Bool.false⟩)],
    signals := [`flag], fixed := [`flag], floats := none, todo := [] }

example : ({pc with todo := [loop]} : Scale.Cursor).code = [] := by rfl'
example : ({pc with todo := [branch]} : Scale.Cursor).code = [] := by rfl'

/-- One atomic update returns 7 and writes 8. It emits no second access. -/
example :
    (match pc.atomCut inc a flag "gpu" "acq_rel" 1 with
    | some (.emitGroup ⟨agent, .access .update p (.atomic .gpu .acqRel), .update f⟩ [] k) =>
      some (agent, p, f (.of .nat 7), (k [some (.of .nat 7)]).toOption.bind
        fun q => q.names.lookup `old)
    | _ => none) = some (a, flag, MemCell.of .nat 8, some (.integer 7)) := by rfl'

example : pc.atomCut inc a flag "cta" "acq_rel" 1 = none := by rfl'
example : Scale.CursorEvent.addWord 1 (.of .nat (2^32-1)) = .of .nat 0 := by rfl'

/-- Project the result of the actual emitted load into the selected source tail. -/
private noncomputable def resume (s : Statement) (n : Nat) : Option (List Statement) :=
  match pc.guardCut s a flag .int32 .plain with
  | .ok (.emitGroup ⟨agent, .access .load p .plain, .noValue⟩ [] k) =>
    if agent = a ∧ p = flag then (k [some (.of .nat n)]).toOption.map (·.todo) else none
  | _ => none

private theorem guard_eval (b : Bool) :
    pc.guardValue flag .int32 cmp (.of .nat (if b then 2 else 1)) = .ok b := by
  let n : Nat := if b then 2 else 1
  have read : Frontend.SignalRegion.Reading.toStorage .int32 "guard" (.of .nat n) =
      .ok (.of .int n) := by cases b <;> rfl'
  have hr : Expr.evalReads (pc.frame ((DistState.single default).putCell flag (.of .int n))) cmp =
      {flag} := by
    simp only [cmp, cell, Expr.evalReads, Expr.indexReads, Set.empty_union]
    rfl'
  change pc.guardValue flag .int32 cmp (.of .nat n) = _
  simp only [Scale.Cursor.guardValue, read, bind, Except.bind, hr, if_true, pure, Except.pure]
  cases b <;> rfl'

example : resume branch 2 = some [inc] ∧ resume branch 1 = some [.ret (.ident `i)] ∧
    resume loop 2 = some [step, loop] ∧ resume loop 1 = some [] := by
  have h2 : pc.guardValue flag .int32 cmp (.of .nat 2) = .ok Bool.true := guard_eval Bool.true
  have h1 : pc.guardValue flag .int32 cmp (.of .nat 1) = .ok Bool.false := guard_eval Bool.false
  have go (s : Statement) (n : Nat) (ys ns : List Statement)
      (hs : pc.guardCut s a flag .int32 .plain = .ok
        (Scale.CursorEvent.signalGuard a flag .plain (pc.guardValue flag .int32 cmp)
          (fun b => .ok {pc with todo := (if b then ys else ns) ++ pc.todo})))
      (b : Bool) (hb : pc.guardValue flag .int32 cmp (.of .nat n) = .ok b) :
      resume s n = some (if b then ys else ns) := by
    unfold resume
    rw [hs]
    change (pc.guardValue flag .int32 cmp (.of .nat n) >>= fun b =>
      Except.ok {pc with todo := (if b then ys else ns) ++ pc.todo}).toOption.map (·.todo) = _
    rw [hb]
    simp [bind, Except.bind, pc, Except.toOption]
  exact ⟨go branch 2 [inc] [.ret (.ident `i)] (by rfl') _ h2,
         go branch 1 [inc] [.ret (.ident `i)] (by rfl') _ h1,
         go loop 2 [step, loop] [] (by rfl') _ h2, go loop 1 [step, loop] [] (by rfl') _ h1⟩

example : pc.guardCut (.whileLoop cmp [.update (.variable `i) .add (.integer 2)])
    a flag .int32 .plain = .error "expected a final unit counter increment" := by rfl'

example : pc.guardValue flag .int32 (.boolean Bool.true) (.of .nat 1) =
    .error "guard must read exactly one signal word" := by
  have empty : Expr.evalReads (pc.frame ((DistState.single default).putCell flag (.of .int 1)))
      (.boolean Bool.true) ≠ {flag} := by simp [Expr.evalReads]
  have read : Frontend.SignalRegion.Reading.toStorage .int32 "guard" (.of .nat 1) =
      .ok (.of .int 1) := by rfl'
  simp only [Scale.Cursor.guardValue, read, bind, Except.bind, if_neg empty]

/-- Resolve the index, scope, mode and increment from the call, without passing
a second copy as test parameters. Thread 37 is in warp 1, lane 5. -/
private def words : Scale.Cursor :=
  {pc with names := [(`i, .integer 1), (`flag, .region ⟨flag, [⟨2, 1⟩], .int, Bool.false⟩)]}

private def byIndex : Value := .index `flag [.atIndex (.ident `i)]

private def sourceAtom : Statement :=
  .invoke `T.atom_add [.pos byIndex, .keyword `sem (.string "release"),
    .keyword `scope (.string "sys"), .keyword `value (.integer 3)]

private def thread : Agent := .thread ⟨0, [0]⟩ 1 37
private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

set_option maxRecDepth 4000 in
example :
    (match words.resolveCut sourceAtom thread layout with
    | .ok (.emitGroup ⟨actor, .access .update dst (.atomic .sys .release), .update f⟩ [] _) =>
        some (actor, dst, f (.of .nat 7))
    | _ => none) = some (thread, {flag with offset := 1}, MemCell.of .nat 10) := by rfl'

example :
    (match pc.resolveCut inc thread layout with
    | .ok (.emitGroup ⟨_, .access .update dst (.atomic .gpu .relaxed), _⟩ [] _) => some dst
    | _ => none) = some flag := by rfl'

example :
    (match words.resolveCut (.branch (.binary .lt (.integer 0) byIndex) [] []) thread layout with
    | .ok (.emitGroup ⟨actor, .access .load dst .plain, .noValue⟩ [] _) => some (actor, dst)
    | _ => none) = some (thread, {flag with offset := 1}) := by rfl'

example : pc.resolveCut inc thread (fun _ => none) =
    .error "signal layout mismatch" := by rfl'

/-- A refused final cut cannot advance to a completed PC. -/
example (w : Exec.Worker) (σ : DistState) :
    ((Scale.Cursor.program w (fun _ => none)).segment (.ok {pc with todo := [inc]})).run σ =
      none := by rfl'

example : pc.resolveCut loop thread (fun _ => some .int64) =
    .error "signal layout mismatch" := by rfl'

example : pc.resolveCut (.invoke `T.atom_add [.pos cell, .pos cell]) thread layout =
    .error "expected a scalar atom_add value" := by rfl'

example : pc.resolveCut (.invoke `T.atom_add [.pos cell, .pos (.integer 1),
    .keyword `value (.integer 2)]) thread layout = .error "invalid atom_add arguments" := by rfl'

end TileLangCutTests

/-! #2648. Two local regions. The source AST checks in
`examples/softmax/check_correspondence.py` and `moe/all_to_all_single_2d/check_sources.py`
pin the enclosing quotations. These do not establish full launch admission. -/
namespace ThreadRegionTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Bench.TileLang.Examples.Softmax (onlineKernel)
open VeriTile.Bench.TileScaleAllToAllSingle2D (recvProgram)
open VeriTile.Triton (MemCell)
open VeriTile.TileLang.Ops (floatCell)

private def globalCell (n : String) (i : Nat) : Addr := ⟨.global 0, ⟨n⟩, i⟩
private def privateCell (c : Cta) (t : Nat) (n : String) : Addr := ⟨.local c t, ⟨n⟩, 0⟩

/-- Local region of onlineKernel, not a whole-kernel launch.
`examples/softmax/kernels.py:77–80`. Keep both initializations. -/
private def staging : List Statement :=
  match onlineKernel.definition with
  | .direct ⟨_, _, [_, _, _, .kernel _ _ body, _]⟩ => body.take 4
  | _ => []

private def soft (c : Cta) : Context :=
  { mode := .tileLang, rounding := .triv, support := Ops.supportConservative, cta := c,
    allocs := [`Peak, `Total].map fun n => ⟨n, .local (.list [.integer 1]) (.ident `T.float32)⟩ }

private noncomputable def softFrame (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`Consts, .region ⟨globalCell "Consts" 0, Expr.denseAxes [2], .fp32, Bool.false⟩)],
    [`Consts], some (.real .triv)⟩

theorem staging_sound (c : Cta) (g t : Nat) (σ : DistState) :
    (Segment.ofTileStmts ⟨soft c, some (g, t)⟩ (softFrame σ) staging).FootprintSound := by
  apply thread_footprintSound
  intro n r h
  simp [softFrame] at h
  cases h.2
  exact ViewName.visible_global _ _ _ _

private noncomputable def softInput : DistState :=
  { DistState.single default with
    cell := fun p =>
      floatCell .fp32 (some (if p = globalCell "Consts" 1 then 7 else 2)) }

set_option maxRecDepth 8000 in
set_option maxHeartbeats 1500000 in
example :
    let c : Cta := ⟨0, [0]⟩
    ((Segment.ofTileStmts ⟨soft c, some (0, 0)⟩ (softFrame softInput) staging).run softInput).map
      (fun σ => σ.cell (privateCell c 0 (`Peak).toString)) = some (floatCell .fp32 (some 7)) := by
  let c : Cta := ⟨0, [0]⟩
  let init := softFrame softInput
  let buf (s : String) := Expr.Scalar.region
    ⟨privateCell c 0 s, Expr.denseAxes [1], .fp32, Bool.false⟩
  change (((stmtsFx ⟨soft c, some (0, 0)⟩ (staging.drop 2)).run
    {init with names := (`Total, buf (`Total).toString) :: (`Peak, buf (`Peak).toString) :: init.names,
               fixed := `Total :: `Peak :: init.fixed}).toOption.map (·.memory)).map
    (fun σ => σ.cell (privateCell c 0 (`Peak).toString)) = _
  rcases DSL.atomicName_toString_eq_or_escaped "Peak" with hp | hp <;>
    rcases DSL.atomicName_toString_eq_or_escaped "Total" with ht | ht <;>
    simp only [hp, ht] <;> rfl'

/-- Local region of recvProgram, not a whole-kernel launch.
`all_to_all_single_2d_tilescale.py:86–89`. Reify the scalar lvalues as cell zero
so an iteration's store persists after its lexical bindings go out of scope.
A different allocation, initialization or update fails this extraction. -/
private def accumulation : List Statement :=
  match recvProgram.definition with
  | .factory _ _ ⟨_, _, [.kernel _ _ body]⟩ _ =>
    match (body.drop 4).take 3 with
    | [decl@(.assign (.variable `output_row_offset) (.call `T.alloc_var [.pos (.string "int32")])),
       .assign (.variable `output_row_offset) init,
       .loop bs it args [.update (.variable `output_row_offset) op rhs]] =>
      let cell := Place.index `output_row_offset [.atIndex (.integer 0)]
      [decl, .assign cell init, .loop bs it args [.update cell op rhs]]
    | _ => []
  | _ => []

private def recv (c : Cta) : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, cta := c,
    allocs := [⟨`output_row_offset, .var (.string "int32") none⟩] }

private def recvFrame (σ : DistState) (pid count : Nat) : Expr.Frame :=
  ⟨σ, [(`pid, .integer pid), (`output_splits, .region
      ⟨globalCell "output_splits" 0, Expr.denseAxes [count], .int, Bool.false⟩)], [`pid, `output_splits], none⟩

theorem accumulation_sound (c : Cta) (g t pid count : Nat) (σ : DistState) :
    (Segment.ofTileStmts ⟨recv c, some (g, t)⟩ (recvFrame σ pid count) accumulation).FootprintSound := by
  apply thread_footprintSound
  intro n r h
  simp [recvFrame] at h
  cases h.2
  exact ViewName.visible_global _ _ _ _

private noncomputable def splits : DistState :=
  { DistState.single default with
    cell := fun p =>
      MemCell.of .int (if p = globalCell "output_splits" 0 then 3
        else if p = globalCell "output_splits" 1 then 5 else 17) }

/- Two distinct prefix contributions. Thread 37 writes 8. Thread 5 (same lane
in a different warp) and thread 0 keep the initial sentinel. -/
set_option maxRecDepth 8000 in
set_option maxHeartbeats 2000000 in
example :
    let c : Cta := ⟨0, [2]⟩
    let cell := fun t => privateCell c t (`output_row_offset).toString
    ((Segment.ofTileStmts ⟨recv c, some (1, 37)⟩ (recvFrame splits 2 3) accumulation).run splits).map
      (fun σ => (σ.cell (cell 37), σ.cell (cell 5), σ.cell (cell 0))) =
        some (MemCell.of .int 8, MemCell.of .int 17, MemCell.of .int 17) := by
  let c : Cta := ⟨0, [2]⟩
  let init := recvFrame splits 2 3
  let cell := fun t => privateCell c t (`output_row_offset).toString
  let x := cell 37
  let frame := fun m => {init with
    memory := m, names := (`output_row_offset,
      Expr.Scalar.region ⟨x, Expr.denseAxes [1], .int, Bool.false⟩) :: init.names,
    fixed := `output_row_offset :: init.fixed}
  let body := [Statement.update (.index `output_row_offset [.atIndex (.integer 0)]) .add
    (.index `output_splits [.atIndex (.ident `k)])]
  let iter := fun (f : Expr.Frame) (k : Int) =>
    iteration (stmtsFx ⟨recv c, some (1, 37)⟩ body).run f [(`k, .integer k)]
  let m₀ := splits.putCell x (.of .int 0)
  let m₁ := m₀.putCell x (.of .int 3)
  let m₂ := m₁.putCell x (.of .int 8)
  let w : Worker := ⟨recv c, some (1, 37)⟩
  let loop := Statement.loop [`k] `T.serial [.pos (.ident `pid)] body
  have initialRun : (stmtsFx w (accumulation.take 2)).run init = .ok (frame m₀) := by rfl'
  have loopRun : (stmtFx w loop).run (frame m₀) =
      (iter (frame m₀) 0 >>= fun f => iter f 1 >>= Except.ok) := by rfl'
  have one : iter (frame m₀) 0 = .ok (frame m₁) := by
    rcases DSL.atomicName_toString_eq_or_escaped "output_row_offset" with h | h <;>
      simp only [iter, frame, m₀, m₁, x, cell, h] <;> rfl'
  have two : iter (frame m₁) 1 = .ok (frame m₂) := by
    rcases DSL.atomicName_toString_eq_or_escaped "output_row_offset" with h | h <;>
      simp only [iter, frame, m₀, m₁, m₂, x, cell, h] <;> rfl'
  have run : (stmtsFx w accumulation).run init = .ok (frame m₂) := by
    have l : (stmtFx w loop).run (frame m₀) = .ok (frame m₂) := by
      rw [loopRun, one]
      change (iter (frame m₁) 1 >>= Except.ok) = _
      rw [two]
      rfl
    have prefixRun : (stmtsFx w accumulation).run init =
        ((stmtsFx w (accumulation.take 2)).run init >>= fun f =>
          (stmtFx w loop).run f >>= Except.ok) := by rfl'
    rw [prefixRun, initialRun]
    simp only [bind, Except.bind, l]
  change (((stmtsFx w accumulation).run init).toOption.map (·.memory)).map
    (fun σ => (σ.cell x, σ.cell (cell 5), σ.cell (cell 0))) = _
  rw [run]
  change some (m₂.cell x, m₂.cell (cell 5), m₂.cell (cell 0)) = _
  have ne5 : cell 5 ≠ x := by simp [x, cell, privateCell]
  have ne0 : cell 0 ≠ x := by simp [x, cell, privateCell]
  simp only [m₂, m₁, m₀, DistState.cell_putCell, DistState.cell_putCell_ne _ ne5,
    DistState.cell_putCell_ne _ ne0]
  rfl'

end ThreadRegionTests

namespace LocalTileLangLaunchTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist.Protocol.Examples VeriTile.Bench.TileLang.Examples.Softmax

set_option maxHeartbeats 8000000
set_option maxRecDepth 16000

private def soft := onlineKernel.bind [(`M, .integer 2), (`B, .integer 2)]

private def actor (i : Nat) : Agent := .thread ⟨0, [i]⟩ 0 0

private noncomputable def σ : DistState :=
  { DistState.single default with
    cell := fun _ => Ops.floatCell .fp32 (some 1) }

-- As in Program.execGrid, bind global buffers by source name. The local
-- buffers use the worker's default name mapping.
private def globalName : Name → String
  | .str .anonymous s => s
  | n => n.toString

-- All inputs are 1. The test comparator always takes the tie branch.
-- This checks control flow only.
private noncomputable def launch := do
  let p ← soft
  tileLangLaunch p (exampleEnv writes) σ
    ({ Expr.Floats.real .triv with lt := fun _ _ => Bool.false }) Ops.supportConservative globalName

private noncomputable def outcome (i : Nat) : Option (Next (Except String Cursor)) := do
  let l ← launch.toOption
  let pc ← l.start (actor i)
  let _ ← ((l.program (actor i)).segment pc).run σ
  return (l.program (actor i)).next pc σ

-- Replay exposes the storage function only for the proof below. Name.toString
-- can return an escaped string and does not reduce in the kernel.
private noncomputable def replay (i : Nat) (storage : Name → String) :
    Option (Next (Except String Cursor)) := do
  let l ← launch.toOption
  let pc ← l.start (actor i)
  let p ← soft.toOption
  let k ← (Exec.prepare { p with mode := .tileScale } 0 globalName).toOption
  let w : Exec.Worker := ⟨{
    mode := .tileScale, rounding := .triv, support := Ops.supportConservative
    cta := ⟨0, [i]⟩, allocs := k.allocs, storage := storage }, some (0, 0)⟩
  let pr := Cursor.program w (fun _ => none)
  let _ ← (pr.segment pc).run σ
  return pr.next pc σ

/-- The program must execute its segment successfully before returning finish. -/
example (i : Fin 2) : outcome i.val = some .finish := by
  refine Eq.trans (b := replay i.val (fun n => n.toString)) ?_ ?_
  · fin_cases i <;> rfl'
  have named : (fun n : Name => n.toString) = (fun n =>
      if n == `Peak then (`Peak : Name).toString
      else if n == `Total then (`Total : Name).toString else n.toString) := by
    funext n
    split_ifs with h k
    · rw [eq_of_beq h]
    · rw [eq_of_beq k]
    · rfl
  rw [named]
  rcases DSL.atomicName_toString_eq_or_escaped "Peak" with hp|hp <;>
    rcases DSL.atomicName_toString_eq_or_escaped "Total" with ht|ht <;>
    rw [show (`Peak : Name).toString = _ from hp, show (`Total : Name).toString = _ from ht] <;>
    fin_cases i <;> rfl'

-- Both CTAs start on rank zero. All six source statements reach the cursor.
example : (do
    let l ← launch
    let some (.ok c) := l.start (actor 0) | throw "missing entry"
    return (c.todo.length, (l.start (.thread ⟨0, [1]⟩ 0 0)).isSome,
      (l.start (.thread ⟨0, [2]⟩ 0 0)).isNone,
      (l.start (.thread ⟨1, [0]⟩ 0 0)).isNone, (l.start (.thread ⟨0, [0]⟩ 1 0)).isNone,
      (l.start (.thread ⟨0, [0]⟩ 0 1)).isNone, (l.start (.cta ⟨0, [0]⟩)).isNone)
    : Except String (Nat × Bool × Bool × Bool × Bool × Bool × Bool)) =
    .ok (6, Bool.true, Bool.true, Bool.true, Bool.true, Bool.true, Bool.true) := by rfl'

example : (do
    let p ← soft
    let _ ← tileLangLaunch {p with mode := .tileScale} (exampleEnv writes) σ
      (.real .triv) Ops.supportConservative
    return ()
    : Except String Unit) = .error "expected TileLang" := by rfl'

example : (do
    let p ← soft
    let _ ← localScaleLaunch p (exampleEnv writes) σ (.real .triv) Ops.supportConservative
    return ()
    : Except String Unit) = .error "expected TileScale" := by rfl'

example : (do
    let p ← soft
    let _ ← tileLangLaunch p (exampleEnv writes) {σ with numRanks := 2}
      (.real .triv) Ops.supportConservative
    return ()
    : Except String Unit) = .error "expected a single rank" := by rfl'

end LocalTileLangLaunchTests
