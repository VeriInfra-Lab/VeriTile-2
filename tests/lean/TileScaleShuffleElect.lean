import VeriTile.TileLang.Scale.ShuffleElect
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched

/-! #2804 P4: `T.shuffle_elect(32)` rewrite pass in `Scale.ShuffleElect`, tested on
K25/K26-shaped conditions through `Nested.walkS` / `Expr.eval`, with partial-warp and
invalid-extent refusal controls. -/

namespace TileScaleShuffleElectTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def elect (n : Nat) : Value := .call `T.shuffle_elect [.pos (.integer n)]

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

private def k25StSite : Statement :=
  .invoke `T.st [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.integer 1),
    .keyword `sem (.string "release"), .keyword `scope (.string "sys")]

/-- K25.2 / K26.2 (`DD:311` / `DD:581`) shaped condition:
`if ((send_warp_id_in_rank == 0) and T.shuffle_elect(32)): T.st(sig[0], 1, sem="release", scope="sys")`. -/
private def k25ConditionBody : List Statement :=
  [.assign (.variable `send_warp_id_in_rank) (.binary .floorDiv (.ident `tx) (.integer 32)),
   .branch (.binary .and (.binary .eq (.ident `send_warp_id_in_rank) (.integer 0)) (elect 32))
     [k25StSite] []]

/-- K25.6 / K26.5 shaped bare `if T.shuffle_elect(32):` condition. -/
private def k25BareElectBody : List Statement :=
  [.branch (elect 32) [k25StSite] []]

/-- K26.10 / K28.9 shaped `if T.shuffle_elect(96):` condition. -/
private def k26Elect96Body : List Statement :=
  [.branch (elect 96) [k25StSite] []]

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

/-- Evaluate the lowered K25 condition at thread `tx` (with `send_warp_id_in_rank = tx // 32`)
on `Expr.eval`, matching the condition evaluation step in `Nested.walkS`. -/
private def evalLoweredCond (ℓ : Nat) (threads : List Nat) (tx : Nat)
    (body : List Statement) : Except String Bool := do
  let lowered ← ShuffleElect.lowerL ℓ threads tx body
  let a := mkArgs threads tx
  let f0 ← a.toExecFrame σ0
  let f0 := { f0 with names := (`tx, .integer tx) :: f0.names }
  let v ← match lowered with
    | [s1, .branch c _ _] => do
      let f1 ← Expr.step f0 s1
      Expr.eval f1 c
    | [.branch c _ _] => Expr.eval f0 c
    | _ => throw "unexpected lowered body"
  match v with
  | .boolean b => pure b
  | _ => throw "expected a boolean condition"

/-! ## Positive tests: K25/K26-shaped conditions -/

-- Before lowering, `Expr.eval` on the unlowered K25 condition refuses `T.shuffle_elect(32)` because
-- `#thread_idx_x` / `#elect_lane` are not bound in `ScaleArgs.toExecFrame`.
#guard match (do
    let f0 ← (mkArgs [768, 1, 1] 0).toExecFrame σ0
    let f0 := { f0 with names := (`tx, .integer 0) :: f0.names }
    match k25ConditionBody with
    | [s1, .branch c _ _] => do
      let f1 ← Expr.step f0 s1
      Expr.eval f1 c
    | _ => throw "unexpected") with
  | .error _ => Bool.true
  | .ok _ => Bool.false

-- After `ShuffleElect.lowerL 0 [768, 1, 1] tx`:
-- * Lane 0 of warp 0 (`send_warp_id_in_rank = 0`, elected lane 0): condition evaluates to `true`.
-- * Lanes 1..31 of warp 0 (`send_warp_id_in_rank = 0`, non-elected): condition evaluates to `false`.
-- * All lanes of warp 1 (`tx = 32..63`, `send_warp_id_in_rank = 1`): condition evaluates to `false`.
#guard evalLoweredCond 0 [768, 1, 1] 0 k25ConditionBody == .ok Bool.true
#guard (List.range 31).all fun k =>
  evalLoweredCond 0 [768, 1, 1] (k + 1) k25ConditionBody == .ok Bool.false
#guard evalLoweredCond 0 [768, 1, 1] 32 k25ConditionBody == .ok Bool.false
#guard evalLoweredCond 0 [768, 1, 1] 33 k25ConditionBody == .ok Bool.false

-- Alternate elected lane `ℓ = 7`: thread 7 takes the branch; thread 0 skips it.
#guard evalLoweredCond 7 [768, 1, 1] 7 k25ConditionBody == .ok Bool.true
#guard evalLoweredCond 7 [768, 1, 1] 0 k25ConditionBody == .ok Bool.false

-- Bare `if T.shuffle_elect(32):` elects exactly one lane per warp across all 24 warps of 768 threads.
#guard (List.range 768).filter (fun tx =>
  evalLoweredCond 0 [768, 1, 1] tx k25BareElectBody == .ok Bool.true) ==
  (List.range 24).map (· * 32)
#guard (List.range 768).filter (fun tx =>
  evalLoweredCond 5 [768, 1, 1] tx k25BareElectBody == .ok Bool.true) ==
  (List.range 24).map (· * 32 + 5)

-- `if T.shuffle_elect(96):` elects one lane per 3 warps (8 leaders in a 768-thread block).
#guard (List.range 768).filter (fun tx =>
  evalLoweredCond 0 [768, 1, 1] tx k26Elect96Body == .ok Bool.true) ==
  (List.range 8).map (· * 96)

-- Lowering the full quoted K25 (`DispatchPatched.programP1P2`) and K26 (`CachedDispatchPatched.programP1`)
-- thread bodies succeeds on `[768, 1, 1]` without refusing their `T.tvm_warp_shuffle` sites.
#guard match VeriTile.Bench.References.DispatchPatched.programP1P2.threadBody with
  | .ok b => (ShuffleElect.lowerL 0 [768, 1, 1] 0 b.code).isOk &&
             (ShuffleElect.lowerL 0 [768, 1, 1] 1 b.code).isOk
  | .error _ => Bool.false
#guard match VeriTile.Bench.References.CachedDispatchPatched.programP1.threadBody with
  | .ok b => (ShuffleElect.lowerL 0 [768, 1, 1] 0 b.code).isOk &&
             (ShuffleElect.lowerL 0 [768, 1, 1] 1 b.code).isOk
  | .error _ => Bool.false

-- `Nested.uniformCheck` accepts `k25ConditionBody` (only `T.st` inside, no CTA collective),
-- and `ShuffleElect.rewrittenLaunchAt` starts every thread of a 768-thread block.
#guard Nested.uniformCheck k25ConditionBody matches .ok ()
#guard match ShuffleElect.lowerL 0 [768, 1, 1] 0 k25ConditionBody with
  | .ok lowered => (WarpShuffle.generatedStart (mkArgs [768, 1, 1] 0) σ0 lowered []).isOk
  | .error _ => Bool.false

/-! ## Refusal controls: partial warps, non-1D blocks, bad extents, bad lane -/

-- Partial warp blocks (`[48, 1, 1]`, `[16, 1, 1]`, `[0, 1, 1]`) are refused by name.
#guard errorOf (ShuffleElect.lowerL 0 [48, 1, 1] 0 k25ConditionBody) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.lowerL 0 [16, 1, 1] 0 k25ConditionBody) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.lowerL 0 [0, 1, 1] 0 k25ConditionBody) == ShuffleElect.wholeWarpRefusal
#guard errorOf (ShuffleElect.lowerV 0 [48, 1, 1] 0 (elect 32)) == ShuffleElect.wholeWarpRefusal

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

-- Partial warp refusal through `ShuffleElect.rewrittenLaunchAt`: thread starts with `.error wholeWarpRefusal`.
example (plan : Ops.FillPlan) (env : Launch Unit) (a : ScaleArgs) (ht : a.threads = [48, 1, 1]) :
    let threads : Agent → Option ScaleArgs := fun act => if act = a.threadAgent then some a else none
    (ShuffleElect.rewrittenLaunchAt 0 plan env σ0 threads [] k25ConditionBody []).start
      a.threadAgent = some (.error ShuffleElect.wholeWarpRefusal) := by
  intro threads
  have hth : threads a.threadAgent = some a := by simp [threads]
  have hb : Nested.launchBody [] k25ConditionBody = .ok (none, k25ConditionBody) := rfl
  have hu : Nested.uniformCheck k25ConditionBody = .ok () := rfl
  have hpart : ShuffleElect.lowerV 0 [48, 1, 1] a.linearThreadIdx (elect 32) =
      .error ShuffleElect.wholeWarpRefusal :=
    ShuffleElect.lowerV_elect_partial_warp (n := 32) (.inr ⟨by decide, by decide⟩) (by decide)
  have hl : ShuffleElect.lowerL 0 (Nested.entry none a).threads
      (Nested.entry none a).linearThreadIdx k25ConditionBody = .error ShuffleElect.wholeWarpRefusal := by
    simp only [Nested.entry, ht, k25ConditionBody, ShuffleElect.lowerL, ShuffleElect.lowerS,
      ShuffleElect.lowerP, ShuffleElect.lowerV, hpart,
      bind, Except.bind, pure, Except.pure]
  exact ShuffleElect.rewrittenLaunchAt_refused_elect hb hth hu hl

-- Divergent CTA barrier inside `if T.shuffle_elect(32):` is still refused by `Nested.uniformCheck`.
private def divergentBarrierBody : List Statement :=
  [.branch (elect 32) [.invoke `T.sync_threads []] []]
#guard Nested.uniformCheck divergentBarrierBody matches .error _

/-! ## Symbolic theorems & axiom audit -/

#axiomsClean ShuffleElect.elected_32_iff
#axiomsClean ShuffleElect.elected_unique_per_warp
#axiomsClean ShuffleElect.lowerV_elect
#axiomsClean ShuffleElect.lowerV_elect_partial_warp
#axiomsClean ShuffleElect.rewrittenLaunchAt_program
#axiomsClean ShuffleElect.rewrittenLaunchAt_start
#axiomsClean ShuffleElect.rewrittenLaunchAt_refused_elect
#axiomsClean ShuffleElect.rewrittenLaunchAt_footprints

#print axioms ShuffleElect.elected_unique_per_warp
#print axioms ShuffleElect.lowerV_elect_partial_warp
#print axioms ShuffleElect.rewrittenLaunchAt_start

end TileScaleShuffleElectTests
