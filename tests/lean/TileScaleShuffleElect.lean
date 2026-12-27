import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.ShuffleElect
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched

/-! #2804 P4: `T.shuffle_elect(n)` rewrite pass in `Scale.ShuffleElect`, composed into
`Nested.threadLaunchAt` / `Nested.rewrittenLaunchAt` via `ShuffleElect.generatedStartAt`.
Tested on:
- K25.2/6/8/22 and K26.2/5/7 conditions through `Nested.rewrittenLaunchAt` / `generatedStartAt`
  and `Expr.eval`, plus the full quoted K25 (`DispatchPatched.programP1P2`) and K26
  (`CachedDispatchPatched.programP1`) bodies across all 17 inventory threads;
- DL-159 B1 refusal control (`if T.shuffle_elect(32): y = T.tvm_warp_shuffle(-1, tx, 0, 32, 32)`)
  refused with `WarpShuffle.divergentRefusal` because `WarpShuffle.check` runs before `lowerL`;
- agreement between `ShuffleElect.evalElect` / `lowerV` and `Expr.shuffleElect` / `Expr.eval`;
- partial-warp, non-1D block, invalid-extent, and invalid-lane refusal controls. -/

namespace TileScaleShuffleElectTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def elect (n : Nat) : Value := .call `T.shuffle_elect [.pos (.integer n)]

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

private theorem uniform_of {body : List Statement}
    (h : (match Nested.uniformCheck body with | .ok () => Bool.true | .error _ => Bool.false) = Bool.true) :
    Nested.uniformCheck body = .ok () := by
  cases hck : Nested.uniformCheck body with
  | ok u => cases u; rfl
  | error e => simp [hck] at h

private def k25StSite : Statement :=
  .invoke `T.st [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.integer 1),
    .keyword `sem (.string "release"), .keyword `scope (.string "sys")]

/-- K25.2 / K26.2 (`DD:311` / `DD:581`) shaped condition:
`if ((send_warp_id_in_rank == 0) and T.shuffle_elect(32)): T.st(sig[0], 1, sem="release", scope="sys")`. -/
private def k25ConditionBody : List Statement :=
  [.assign (.variable `send_warp_id_in_rank) (.binary .floorDiv (.ident `tx) (.integer 32)),
   .branch (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0)) (elect 32))
     [k25StSite] []]

/-- K25.6 / K25.8 / K25.22 / K26.5 / K26.7 shaped bare `if T.shuffle_elect(32):` condition. -/
private def k25BareElectBody : List Statement :=
  [.branch (elect 32) [k25StSite] []]

/-- K26.10 / K28.9 shaped `if T.shuffle_elect(96):` condition. -/
private def k26Elect96Body : List Statement :=
  [.branch (elect 96) [k25StSite] []]

/-- B1 refusal probe: warp shuffle inside a `T.shuffle_elect(32)` branch.
`WarpShuffle.check` must see `T.shuffle_elect(32)` before lowering and refuse it as lane-divergent
control (DL-159). -/
private def b1DivergentShuffleBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (elect 32)
     [.assign (.variable `y) (.call `T.tvm_warp_shuffle
       [.pos (.neg (.integer 1)), .pos (.ident `tx), .pos (.integer 0),
        .pos (.integer 32), .pos (.integer 32)])]
     []]

/-- The 17 representative thread indices used by the DeepEP refusal inventory on `[768, 1, 1]`. -/
private def inventoryThreads : List Nat :=
  [0, 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 160, 255, 256, 767]

private def sigRegion : Expr.Scalar :=
  .region { base := ⟨.global 0, ⟨"sig"⟩, 0⟩, axes := Expr.denseAxes [1], dtype := .int }

private def mkArgs (threads : List Nat) (tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 2
  cta := ⟨0, [0]⟩
  grid := [2]
  binders := [`bx]
  threads := threads
  threadCoord := [tx, 0, 0]
  tensors := [(`sig, sigRegion)]
  allocs := []
  support := Ops.supportConservative

private def σ0 : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

/-- Start thread `tx` through `ShuffleElect.generatedStartAt ℓ` (the start function of
`Nested.threadLaunchAt` / `Nested.rewrittenLaunchAt` at `ℓ = 0`) and evaluate the branch condition
in `p.todo` on `Expr.eval`, matching the condition evaluation step in `Nested.walkS`. -/
private def evalGeneratedCond (ℓ : Nat) (threads : List Nat) (tx : Nat)
    (body : List Statement) : Except String Bool := do
  let p ← ShuffleElect.generatedStartAt ℓ (mkArgs threads tx) σ0 body []
  let f0 := { p.frame σ0 with names := (`tx, .integer tx) :: p.names }
  let v ← match p.todo with
    | [s1, .branch c _ _] => do
      let f1 ← Expr.step f0 s1
      Expr.eval f1 c
    | [.branch c _ _] => Expr.eval f0 c
    | _ => throw "unexpected started body"
  match v with
  | .boolean b => pure b
  | _ => throw "expected a boolean condition"

/-! ## Positive tests: K25/K26-shaped conditions on the generated launch path -/

-- Before `ShuffleElect` lowering (`WarpShuffle.generatedStart` alone), `Expr.eval` on the unlowered
-- K25 condition refuses `T.shuffle_elect(32)` because `ScaleArgs.toExecFrame` binds none of
-- `#thread_idx_x`, `#elect_lane`, or `#block_threads`.
#guard match (do
    let p ← WarpShuffle.generatedStart (mkArgs [768, 1, 1] 0) σ0 k25ConditionBody []
    let f0 := { p.frame σ0 with names := (`tx, .integer 0) :: p.names }
    match p.todo with
    | [s1, .branch c _ _] => do
      let f1 ← Expr.step f0 s1
      Expr.eval f1 c
    | _ => throw "unexpected") with
  | .error _ => Bool.true
  | .ok _ => Bool.false

-- After wiring `ShuffleElect.generatedStartAt 0` into `Nested.threadLaunchAt` /
-- `Nested.rewrittenLaunchAt`:
-- * Lane 0 of warp 0 (`send_warp_id_in_rank = 0`, elected lane 0): condition evaluates to `true`.
-- * Lanes 1..31 of warp 0 (`send_warp_id_in_rank = 0`, non-elected): condition evaluates to `false`.
-- * All lanes of warp 1 (`tx = 32..63`, `send_warp_id_in_rank = 1`): condition evaluates to `false`.
#guard evalGeneratedCond 0 [768, 1, 1] 0 k25ConditionBody == .ok Bool.true
#guard (List.range 31).all fun k =>
  evalGeneratedCond 0 [768, 1, 1] (k + 1) k25ConditionBody == .ok Bool.false
#guard evalGeneratedCond 0 [768, 1, 1] 32 k25ConditionBody == .ok Bool.false
#guard evalGeneratedCond 0 [768, 1, 1] 33 k25ConditionBody == .ok Bool.false

-- Alternate elected lane `ℓ = 7`: thread 7 takes the branch; thread 0 skips it.
#guard evalGeneratedCond 7 [768, 1, 1] 7 k25ConditionBody == .ok Bool.true
#guard evalGeneratedCond 7 [768, 1, 1] 0 k25ConditionBody == .ok Bool.false

-- Bare `if T.shuffle_elect(32):` (K25.6/8/22, K26.5/7) elects exactly one lane per warp across
-- all 24 warps of a 768-thread block.
#guard (List.range 768).filter (fun tx =>
  evalGeneratedCond 0 [768, 1, 1] tx k25BareElectBody == .ok Bool.true) ==
  (List.range 24).map (· * 32)
#guard (List.range 768).filter (fun tx =>
  evalGeneratedCond 5 [768, 1, 1] tx k25BareElectBody == .ok Bool.true) ==
  (List.range 24).map (· * 32 + 5)

-- `if T.shuffle_elect(96):` (K26.10 / K28.9) elects one lane per 3 warps (8 leaders in 768 threads).
#guard (List.range 768).filter (fun tx =>
  evalGeneratedCond 0 [768, 1, 1] tx k26Elect96Body == .ok Bool.true) ==
  (List.range 8).map (· * 96)

-- On the generated launch start (`ShuffleElect.generatedStartAt 0`, used by `Nested.threadLaunchAt`,
-- `Nested.rewrittenLaunchAt`, and `Nested.rewrittenLaunchAtCells`), the full quoted K25
-- (`DispatchPatched.programP1P2`) and K26 (`CachedDispatchPatched.programP1`) bodies start cleanly
-- across all 17 inventory threads with every `T.shuffle_elect` (K25.2/6/8/22, K26.2/5/7/10)
-- eliminated from `p.todo`.
#guard match VeriTile.Bench.References.DispatchPatched.programP1P2.threadBody with
  | .ok b =>
    ShuffleElect.hasElectL b.code &&
    inventoryThreads.all fun t =>
      match ShuffleElect.generatedStartAt 0 (mkArgs [768, 1, 1] t) σ0 b.code [] with
      | .ok p => !ShuffleElect.hasElectL p.todo
      | .error _ => Bool.false
  | .error _ => Bool.false

#guard match VeriTile.Bench.References.CachedDispatchPatched.programP1.threadBody with
  | .ok b =>
    ShuffleElect.hasElectL b.code &&
    inventoryThreads.all fun t =>
      match ShuffleElect.generatedStartAt 0 (mkArgs [768, 1, 1] t) σ0 b.code [] with
      | .ok p => !ShuffleElect.hasElectL p.todo
      | .error _ => Bool.false
  | .error _ => Bool.false

-- `ThreadReturn.uniformCheck` accepts `k25ConditionBody` and `k25BareElectBody`, and
-- `ShuffleElect.generatedStartAt 0` starts all 17 inventory threads on `[768, 1, 1]` with no
-- remaining `T.shuffle_elect`.
#guard ThreadReturn.uniformCheck k25ConditionBody matches .ok ()
#guard ThreadReturn.uniformCheck k25BareElectBody matches .ok ()
#guard inventoryThreads.all fun t =>
  match ShuffleElect.generatedStartAt 0 (mkArgs [768, 1, 1] t) σ0 k25ConditionBody [] with
  | .ok p => !ShuffleElect.hasElectL p.todo
  | .error _ => Bool.false

/-- Through `Nested.rewrittenLaunchAt` itself, `k25ConditionBody` starts every thread at
`ShuffleElect.generatedStartAt 0` (clearing K25.2 / K26.2 on the generated launch path). -/
example (plan : Ops.FillPlan) (env : Launch Unit) (a : ScaleArgs) :
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    (Nested.rewrittenLaunchAt plan env σ0 threads [] k25ConditionBody []).start a.threadAgent =
      some (ShuffleElect.generatedStartAt 0 a σ0 k25ConditionBody []) := by
  intro threads
  have hth : threads a.threadAgent = some a := by simp [threads]
  have hb : Nested.launchBody [] k25ConditionBody = .ok (none, k25ConditionBody) := rfl
  have hu : ThreadReturn.uniformCheck k25ConditionBody = .ok () := by
    rw [ThreadReturn.uniformCheck_of_not_hasReturn (by decide +kernel)]
    exact uniform_of (by decide +kernel)
  rw [Nested.rewrittenLaunchAt_start_elect hb hth hu
    (Nested.preLowerBody_id_of_empty _ (by decide +kernel) (by decide +kernel) (by decide +kernel))]
  rfl

/-! ## B1 refusal control: warp exchange under `T.shuffle_elect` (DL-159) -/

-- `WarpShuffle.check` runs on the unlowered source body before `ShuffleElect.lowerL`, so a warp
-- shuffle inside `if T.shuffle_elect(32):` is refused with `WarpShuffle.divergentRefusal` on both
-- elected (`t = 0`) and non-elected (`t = 1`) lanes of `[64, 1, 1]`.
#guard errorOf (ShuffleElect.generatedStartAt 0 (mkArgs [64, 1, 1] 0) σ0 b1DivergentShuffleBody []) ==
  WarpShuffle.divergentRefusal
#guard errorOf (ShuffleElect.generatedStartAt 0 (mkArgs [64, 1, 1] 1) σ0 b1DivergentShuffleBody []) ==
  WarpShuffle.divergentRefusal

/-- `Nested.rewrittenLaunchAt` refuses `b1DivergentShuffleBody` whenever `WarpShuffle.generatedStart`
refuses it (as checked concretely above at `t = 0` and `t = 1` on `[64, 1, 1]`). -/
example (plan : Ops.FillPlan) (env : Launch Unit) (a : ScaleArgs)
    (hw : WarpShuffle.generatedStart a σ0 b1DivergentShuffleBody [] =
      .error WarpShuffle.divergentRefusal) :
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    (Nested.rewrittenLaunchAt plan env σ0 threads [] b1DivergentShuffleBody []).start
      a.threadAgent = some (.error WarpShuffle.divergentRefusal) := by
  intro threads
  have hth : threads a.threadAgent = some a := by simp [threads]
  have hb : Nested.launchBody [] b1DivergentShuffleBody = .ok (none, b1DivergentShuffleBody) := rfl
  have hu : ThreadReturn.uniformCheck b1DivergentShuffleBody = .ok () := by
    rw [ThreadReturn.uniformCheck_of_not_hasReturn (by decide +kernel)]
    exact uniform_of (by decide +kernel)
  rw [Nested.rewrittenLaunchAt_start_elect hb hth hu
    (Nested.preLowerBody_id_of_empty _ (by decide +kernel) (by decide +kernel) (by decide +kernel))]
  dsimp only [Nested.entry]
  rw [ShuffleElect.generatedStartAt_refused_warp hw]

/-! ## Agreement with `Expr.shuffleElect` -/

private def frameWithBindings (nx ℓ t : Nat) : Expr.Frame :=
  ⟨σ0, [(Expr.threadIdxName, .integer t), (Expr.electLaneName, .integer ℓ),
        (Expr.blockThreadsName, .integer nx)], [], none⟩

#guard [0, 1, 7, 31, 32, 33, 95, 96, 767].all fun t =>
  match ShuffleElect.evalElect 0 [768, 1, 1] t [.pos (.integer 32)] with
  | .ok v =>
    match Expr.eval (frameWithBindings 768 0 t) v,
          Expr.shuffleElect (frameWithBindings 768 0 t).names [.pos (.integer 32)] with
    | .ok (.boolean b1), .ok (.boolean b2) => b1 == b2
    | _, _ => Bool.false
  | .error _ => Bool.false

#guard [0, 7, 32, 96, 103, 767].all fun t =>
  match ShuffleElect.evalElect 7 [768, 1, 1] t [.keyword `thread_extent (.integer 96)] with
  | .ok v =>
    match Expr.eval (frameWithBindings 768 7 t) v,
          Expr.eval (frameWithBindings 768 7 t) (.call `T.shuffle_elect [.keyword `thread_extent (.integer 96)]) with
    | .ok (.boolean b1), .ok (.boolean b2) => b1 == b2
    | _, _ => Bool.false
  | .error _ => Bool.false

/-! ## Refusal controls: partial warps, non-1D blocks, bad extents, bad lane -/

-- Partial warp blocks (`[48, 1, 1]`, `[16, 1, 1]`, `[0, 1, 1]`) are refused by name.
#guard errorOf (ShuffleElect.lowerL 0 [48, 1, 1] 0 k25ConditionBody) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.lowerL 0 [16, 1, 1] 0 k25ConditionBody) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.lowerL 0 [0, 1, 1] 0 k25ConditionBody) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.lowerV 0 [48, 1, 1] 0 (elect 32)) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.generatedStartAt 0 (mkArgs [48, 1, 1] 0) σ0 k25ConditionBody []) ==
  ShuffleElect.wholeWarpRefusal

-- Non-1D block, extent below 32, non-multiple extent (48), symbolic extent, and `ℓ ≥ 32` are refused.
#guard errorOf (ShuffleElect.lowerV 0 [32, 2, 1] 0 (elect 32)) ==
  "shuffle_elect needs a one-dimensional thread block"
#guard errorOf (ShuffleElect.lowerV 0 [768, 1, 1] 0 (elect 16)) ==
  "shuffle_elect thread extent below the warp width"
#guard errorOf (ShuffleElect.lowerV 0 [768, 1, 1] 0 (elect 48)) ==
  ShuffleElect.extentMultipleRefusal
#guard errorOf (ShuffleElect.lowerV 0 [768, 1, 1] 0 (.call `T.shuffle_elect [.pos (.ident `n)])) ==
  "shuffle_elect needs a literal thread extent"
#guard errorOf (ShuffleElect.lowerV 32 [768, 1, 1] 0 (elect 32)) ==
  ShuffleElect.laneRefusal

-- Partial warp refusal through `Nested.rewrittenLaunchAt`: on any partial-warp `[48, 1, 1]`
-- thread whose `WarpShuffle.generatedStart` yields a cursor with `k25ConditionBody`, the launch
-- starts it with `.error wholeWarpRefusal`.
example (plan : Ops.FillPlan) (env : Launch Unit) (a : ScaleArgs) (p : Cursor)
    (ht : a.threads = [48, 1, 1])
    (hw : WarpShuffle.generatedStart a σ0 k25ConditionBody [] = .ok p)
    (htodo : p.todo = k25ConditionBody) :
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    (Nested.rewrittenLaunchAt plan env σ0 threads [] k25ConditionBody []).start
      a.threadAgent = some (.error ShuffleElect.wholeWarpRefusal) := by
  intro threads
  have hth : threads a.threadAgent = some a := by simp [threads]
  have hb : Nested.launchBody [] k25ConditionBody = .ok (none, k25ConditionBody) := rfl
  have hu : ThreadReturn.uniformCheck k25ConditionBody = .ok () := by
    rw [ThreadReturn.uniformCheck_of_not_hasReturn (by decide +kernel)]
    exact uniform_of (by decide +kernel)
  have hpart : ShuffleElect.lowerV 0 [48, 1, 1] a.linearThreadIdx (elect 32) =
      .error ShuffleElect.wholeWarpRefusal :=
    ShuffleElect.lowerV_elect_partial_warp (n := 32) (.inr ⟨by decide, by decide⟩) (by decide)
  have hl : ShuffleElect.lowerL 0 a.threads a.linearThreadIdx p.todo =
      .error ShuffleElect.wholeWarpRefusal := by
    simp only [ht, htodo, k25ConditionBody, ShuffleElect.lowerL, ShuffleElect.lowerS,
      ShuffleElect.lowerP, ShuffleElect.lowerV, hpart,
      bind, Except.bind, pure, Except.pure]
  rw [Nested.rewrittenLaunchAt_start_elect hb hth hu
    (Nested.preLowerBody_id_of_empty _ (by decide +kernel) (by decide +kernel) (by decide +kernel))]
  dsimp only [Nested.entry]
  rw [ShuffleElect.generatedStartAt_refused_elect hw (by decide +kernel) hl]

-- Divergent CTA barrier inside `if T.shuffle_elect(32):` is still refused by `ThreadReturn.uniformCheck`.
private def divergentBarrierBody : List Statement :=
  [.branch (elect 32) [.invoke `T.sync_threads []] []]
#guard ThreadReturn.uniformCheck divergentBarrierBody matches .error _

/-! ## Symbolic theorems & axiom audit -/

#axiomsClean ShuffleElect.elected_32_iff
#axiomsClean ShuffleElect.elected_unique_per_warp
#axiomsClean ShuffleElect.lowerV_elect
#axiomsClean ShuffleElect.lowerV_elect_partial_warp
#axiomsClean ShuffleElect.evalElect_eq_expr_shuffleElect
#axiomsClean ShuffleElect.lowerV_elect_eq_expr_eval
#axiomsClean ShuffleElect.generatedStartAt_of_not_hasElect
#axiomsClean ShuffleElect.generatedStartAt_none
#axiomsClean ShuffleElect.generatedStartAt_refused_warp
#axiomsClean ShuffleElect.generatedStartAt_refused_elect
#axiomsClean Nested.rewrittenLaunchAt_start_elect
#axiomsClean ShuffleElect.rewrittenLaunchAt_program
#axiomsClean ShuffleElect.rewrittenLaunchAt_start
#axiomsClean ShuffleElect.rewrittenLaunchAt_refused_elect
#axiomsClean ShuffleElect.rewrittenLaunchAt_footprints

#print axioms ShuffleElect.evalElect_eq_expr_shuffleElect
#print axioms ShuffleElect.generatedStartAt_refused_warp
#print axioms Nested.rewrittenLaunchAt_start_elect

end TileScaleShuffleElectTests
