import VeriTile.TileLang.Scale.Cursor
import bench.tilelang.examples.reduce.Kernels
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.nanogpt.layernorm.tilelang.Kernels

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

end TileLangCutTests
