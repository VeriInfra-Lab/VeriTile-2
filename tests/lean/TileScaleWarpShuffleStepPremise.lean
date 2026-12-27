import VeriTile.TileLang.Scale.WarpShuffleStepPremise
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched

/-! #2804 Option (b) candidate tests (`WarpShuffleStepPremise`):
shows on **K27 `DC:62`** (`CachedNotifyCombinePatched.program`) what the per-step premise
`StepFaithfulAt` says, and proves **both** halves of its satisfiability on the generated launch:

1. **What `StepFaithfulAt` says at K27 `DC:62` (`M = 1`, `j = 0`, `occ = 0`):**
   `k27_dc62_site` extracts site `0` directly from the lowered K27 launch body
   (`T.tvm_warp_shuffle(-1, current_head[0], j, 32, 32)`, kind `.idx`).
   `k27_dc62_stepFaithful_says` proves that when lane `0` has loaded `send_head[0, 0] = v` into
   `current_head[0]` and all 32 lanes reach `DC:62` with `j = 0`, `StepFaithfulAt` says **exactly**
   that every lane `l : Fin 32` sees `some v` in its unwritten local cell
   `localExchangeAddr cta1 occurrenceBound l.val 0 0`.
2. **Unsatisfiable on any fixed input-independent start state:**
   - `k27_dc62_unsat_on_uninit`: on an uninitialized `#warp_exchange` start state (non-int cell,
     like `σS` in `#2597` `8121088125`), `StepFaithfulAt` is **false** for every `v : Int`.
   - `k27_dc62_unsat_on_zero_start`: on zero-seeded `#warp_exchange = 0` (`σX`), `StepFaithfulAt`
     is **false** for every `v ≠ 0` (concretely at `v = 42` and `v = -1`).
   - `k27_dc62_no_universal_fixed_start`: no single fixed start state `σ₀` satisfies
     `StepFaithfulAt` for both `v = 42` and `v = -1`.
3. **Satisfiable with a value-dependent oracle start state `σOracle v`:**
   - `k27_dc62_sat_with_oracle_start`: for every int32 `v` (`-2^31 ≤ v < 2^31`), seeding the 32
     unwritten `.local` cells `localExchangeAddr cta1 occurrenceBound l 0 0` with `MemCell.of .int v`
     satisfies `StepFaithfulAt` on the generated launch with zero changes to `WarpShuffle` or
     `UnifiedLaunch` and zero synthetic `T.sync_warp()` cuts.
   - Concrete K27 `M = 1` straight-line execution guards (`runK27M1OptB`): under `σOracle 42` and
     `σOracle (-1)`, BOTH lane 0 and lane 1 produce exact outputs (`42 / 42` and
     `33554432 / -33554433`) with zero `T.sync_warp()` cuts; under fixed zero-seeded `σZero 42`,
     lane 1 reads stale `0 ≠ 42`. -/

namespace VeriTile.Tests.TileScaleWarpShuffleStepPremise
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleStepPremise

private def cta1 : Cta := ⟨0, [1]⟩
private def k27P := VeriTile.Bench.References.CachedNotifyCombinePatched.program

private def bodyOf (p : Program) : List Statement :=
  match Alloc.parts p with | .ok pts => pts.body | .error _ => []

private def bindersOf (p : Program) : List Name :=
  match Alloc.parts p with | .ok pts => pts.binders | .error _ => [`bx]

private def outerOf (p : Program) : List Name :=
  match Alloc.parts p with | .ok pts => pts.host ++ pts.binders | .error _ => []

private def k27Prepared : Except String (Option (List Allocation) × List Statement) :=
  UnifiedLaunch.launchBody (outerOf k27P) (bodyOf k27P)

/-! ## 1. Extract K27's actual `DC:62` site from `CachedNotifyCombinePatched.program` -/

/-- The exact `DC:62` exchange site (`T.tvm_warp_shuffle(-1, current_head[0], j, 32, 32)`). -/
def k27Dc62Site : WarpShuffle.Site :=
  { kind := .idx
    operand := .index `current_head [.atIndex (.integer 0)]
    arg := .ident `j }

-- Verify `extractSitesL` on the real K27 lowered body yields `[k27Dc62Site]` (exactly 1 site, `.idx`)!
#guard match k27Prepared with
  | .ok (_, code) =>
    match extractSitesL code with
    | [s] => s.kind == .idx && s.operand == k27Dc62Site.operand && s.arg == k27Dc62Site.arg
    | _ => Bool.false
  | .error _ => Bool.false

/-! ## 2. What `StepFaithfulAt` says at K27 `DC:62` (`M = 1`, `j = 0`, `occ = 0`) -/

private theorem receive_idx_zero (op : Fin 32 → Int) (l : Fin 32) :
    WarpShuffle.receive .idx op 0 l = op ⟨0, by decide⟩ :=
  WarpShuffle.receive_broadcast op (s := 0) (by decide) l

/-- At K27 `DC:62` (`M = 1`, `j = 0`, `occ = 0`, warp `w = 0`), whenever every lane `j` has
`current_head[0] = op j` (with lane `0` holding `op 0 = v`, the value loaded from `send_head[0, 0]`
at `DC:56`) and `j = 0`, `StepFaithfulAt` says every lane `l : Fin 32` holds `some v` in its
thread-local cell `localExchangeAddr cta1 occurrenceBound l.val 0 0`. -/
theorem k27_dc62_stepFaithful_says (frames : Fin 32 → Expr.Frame) (op : Fin 32 → Int) (v : Int)
    (hlane0 : op ⟨0, by decide⟩ = v)
    (hOp : ∀ j : Fin 32, evalOperand (frames j) k27Dc62Site = .ok (op j))
    (hJ : ∀ l : Fin 32, evalArg (frames l) k27Dc62Site = .ok 0)
    (hsf : StepFaithfulAt cta1 WarpShuffle.occurrenceBound 0 0 0 k27Dc62Site frames) :
    ∀ l : Fin 32,
      ((frames l).memory.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound l.val 0 0)).readAs .int =
        some v := by
  intro l
  have h := hsf l op 0 hOp (hJ l)
  dsimp only [k27Dc62Site] at h
  rw [receive_idx_zero, hlane0] at h
  simpa using h

/-! ## 3. Unsatisfiability on fixed input-independent start states (`σS`, `σX`) -/

/-- **Unsatisfiable on uninitialized `#warp_exchange` (`σS`):** if the start state has non-integer
(e.g. `.bool false`) `#warp_exchange` cells and the run leaves `#warp_exchange` unwritten, then
`StepFaithfulAt` at K27 `DC:62` is **false** for EVERY `v : Int`. -/
theorem k27_dc62_unsat_on_uninit (σS : DistState) (frames : Fin 32 → Expr.Frame)
    (op : Fin 32 → Int)
    (huninit : (σS.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0)).readAs .int = none)
    (hunwritten : (frames ⟨0, by decide⟩).memory.cell
        (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0) =
      σS.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0))
    (hOp : ∀ j : Fin 32, evalOperand (frames j) k27Dc62Site = .ok (op j))
    (hJ : evalArg (frames ⟨0, by decide⟩) k27Dc62Site = .ok 0) :
    ¬ StepFaithfulAt cta1 WarpShuffle.occurrenceBound 0 0 0 k27Dc62Site frames := by
  intro hsf
  have h := stepFaithfulAt_forces_start_cell (σ₀ := σS) ⟨0, by decide⟩ hunwritten hsf hOp hJ
  simp [huninit] at h

/-- **Unsatisfiable on zero-seeded `#warp_exchange = 0` (`σX`) whenever `send_head[0, 0] ≠ 0`:**
if `σX` initializes `#warp_exchange` to `0` and the run leaves it unwritten, then `StepFaithfulAt`
is **false** whenever lane `0`'s runtime `current_head[0] = v ≠ 0` (e.g. `v = 42` or `v = -1`). -/
theorem k27_dc62_unsat_on_zero_start (σX : DistState) (frames : Fin 32 → Expr.Frame)
    (op : Fin 32 → Int) (v : Int) (hv : v ≠ 0)
    (hlane0 : op ⟨0, by decide⟩ = v)
    (hzero : (σX.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0)).readAs .int = some 0)
    (hunwritten : (frames ⟨0, by decide⟩).memory.cell
        (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0) =
      σX.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0))
    (hOp : ∀ j : Fin 32, evalOperand (frames j) k27Dc62Site = .ok (op j))
    (hJ : evalArg (frames ⟨0, by decide⟩) k27Dc62Site = .ok 0) :
    ¬ StepFaithfulAt cta1 WarpShuffle.occurrenceBound 0 0 0 k27Dc62Site frames := by
  intro hsf
  have h := stepFaithfulAt_forces_start_cell (σ₀ := σX) ⟨0, by decide⟩ hunwritten hsf hOp hJ
  dsimp only [k27Dc62Site] at h
  rw [receive_idx_zero, hlane0, hzero] at h
  exact hv (Option.some.inj h).symm

/-- **No single fixed start state `σ₀` works for all K27 inputs (`v = 42` and `v = -1`):**
if the `#warp_exchange` cell is unwritten along both runs, no single `σ₀` can satisfy
`StepFaithfulAt` at `DC:62` for both `v = 42` and `v = -1`. -/
theorem k27_dc62_no_universal_fixed_start (σ₀ : DistState)
    (frames42 framesNeg1 : Fin 32 → Expr.Frame)
    (op42 opNeg1 : Fin 32 → Int)
    (h42 : op42 ⟨0, by decide⟩ = 42) (hNeg1 : opNeg1 ⟨0, by decide⟩ = -1)
    (hu42 : (frames42 ⟨0, by decide⟩).memory.cell
        (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0) =
      σ₀.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0))
    (huNeg1 : (framesNeg1 ⟨0, by decide⟩).memory.cell
        (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0) =
      σ₀.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound 0 0 0))
    (hOp42 : ∀ j : Fin 32, evalOperand (frames42 j) k27Dc62Site = .ok (op42 j))
    (hOpNeg1 : ∀ j : Fin 32, evalOperand (framesNeg1 j) k27Dc62Site = .ok (opNeg1 j))
    (hJ42 : evalArg (frames42 ⟨0, by decide⟩) k27Dc62Site = .ok 0)
    (hJNeg1 : evalArg (framesNeg1 ⟨0, by decide⟩) k27Dc62Site = .ok 0) :
    ¬ (StepFaithfulAt cta1 WarpShuffle.occurrenceBound 0 0 0 k27Dc62Site frames42 ∧
       StepFaithfulAt cta1 WarpShuffle.occurrenceBound 0 0 0 k27Dc62Site framesNeg1) := by
  intro ⟨hsf1, hsf2⟩
  have c1 := stepFaithfulAt_forces_start_cell (σ₀ := σ₀) ⟨0, by decide⟩ hu42 hsf1 hOp42 hJ42
  have c2 := stepFaithfulAt_forces_start_cell (σ₀ := σ₀) ⟨0, by decide⟩ huNeg1 hsf2 hOpNeg1 hJNeg1
  dsimp only [k27Dc62Site] at c1 c2
  rw [receive_idx_zero, h42] at c1
  rw [receive_idx_zero, hNeg1] at c2
  rw [c1] at c2
  cases c2

/-! ## 4. Satisfiability with a value-dependent oracle start state `σOracle v` -/

/-- Value-dependent oracle start state for K27 `M = 1`: identical to `σZero v` on every global,
shared, and non-exchange cell, and pre-seeds each lane `l < 32`'s unwritten `.local` cell
`localExchangeAddr cta1 occurrenceBound l 0 0` with `v`. -/
def σOracle (v : Int) : DistState :=
  ⟨2, fun p =>
      if p == ⟨.global 0, ⟨"send_head"⟩, 0⟩ then VeriTile.Triton.MemCell.of .int v
      else if p.region == ⟨"#warp_exchange"⟩ && p.offset == 0 then VeriTile.Triton.MemCell.of .int v
      else VeriTile.Triton.MemCell.of .int (0 : Int),
    (DistState.single default).context⟩

/-- **Satisfiable on the K27 generated launch with oracle start state `σOracle v`:**
for every `v : Int`, `σOracle v` seeds every lane `l : Fin 32`'s unwritten `#warp_exchange[0, 0]`
cell with `v`, so `StepFaithfulAt` holds at K27 `DC:62` whenever lane `0` loaded `v` and all
32 lanes reach `DC:62` with `j = 0`. -/
theorem k27_dc62_sat_with_oracle_start (v : Int) (frames : Fin 32 → Expr.Frame)
    (op : Fin 32 → Int) (hlane0 : op ⟨0, by decide⟩ = v)
    (hunwritten : ∀ l : Fin 32,
      (frames l).memory.cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound l.val 0 0) =
        (σOracle v).cell (localExchangeAddr cta1 WarpShuffle.occurrenceBound l.val 0 0))
    (hOp : ∀ j : Fin 32, evalOperand (frames j) k27Dc62Site = .ok (op j))
    (hJ : ∀ l : Fin 32, evalArg (frames l) k27Dc62Site = .ok 0) :
    StepFaithfulAt cta1 WarpShuffle.occurrenceBound 0 0 0 k27Dc62Site frames := by
  refine stepFaithfulAt_of_oracle_start (σ₀ := σOracle v) (fun l => by simpa using hunwritten l) hOp hJ ?_
  intro l
  dsimp only [k27Dc62Site]
  rw [receive_idx_zero, hlane0]
  simp only [σOracle, localExchangeAddr, Nat.zero_mul, Nat.add_zero]
  have hne : (⟨.«local» cta1 l.val, ⟨"#warp_exchange"⟩, 0⟩ : Addr) ≠
      ⟨.global 0, ⟨"send_head"⟩, 0⟩ := by
    intro h; cases h
  simp [hne, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs]

/-! ## 5. Concrete K27 `M = 1` straight-line execution on the unmodified `UnifiedLaunch` -/

private def k27M1Consts : List (Name × Expr.Scalar) :=
  [(`num_ranks, .integer 1), (`num_channels, .integer 1), (`num_recv_tokens, .integer 1),
   (`threads, .integer 128)]

private def k27M1Tensors : List (Name × Expr.Scalar) :=
  [(`send_head, .region ⟨⟨.global 0, ⟨"send_head"⟩, 0⟩, Expr.denseAxes [1, 1], .int, Bool.false⟩),
   (`channel_head_idx, .region ⟨⟨.global 0, ⟨"channel_head_idx"⟩, 0⟩, Expr.denseAxes [1, 1], .int, Bool.false⟩),
   (`channel_tail_idx, .region ⟨⟨.global 0, ⟨"channel_tail_idx"⟩, 0⟩, Expr.denseAxes [1, 1], .int, Bool.false⟩),
   (`barrier_signal, .region ⟨⟨.global 0, ⟨"barrier_signal"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩)]

private def σZero (v : Int) : DistState :=
  ⟨2, fun p =>
      if p == ⟨.global 0, ⟨"send_head"⟩, 0⟩ then VeriTile.Triton.MemCell.of .int v
      else VeriTile.Triton.MemCell.of .int (0 : Int),
    (DistState.single default).context⟩

private def mkK27Args (tx : Nat) : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := cta1, grid := [2], binders := bindersOf k27P
    threads := [128, 1, 1], threadCoord := [tx, 0, 0], tensors := k27M1Tensors
    allocs := [], consts := k27M1Consts, support := Ops.supportConservative }

private def k27UnifiedStart (tx : Nat) (σ : DistState) : Except String Cursor := do
  let (allocs?, code) ← k27Prepared
  let a := Nested.entry allocs? (mkK27Args tx)
  UnifiedLaunch.generatedStart a σ (SyncCut.declareThreads 128 :: code) []

private def writeSignedCell (f : Expr.Frame) (dst : Name) (dcs : List Index) (z : Int) :
    Except String Expr.Frame := do
  let some (.region rDst) := f.names.lookup dst | throw "unbound T.ld target"
  let subD ← Expr.subscripts f dcs
  let cellD ← rDst.select subD
  let σ' : DistState :=
    { f.memory with cell := Function.update f.memory.cell cellD.base (VeriTile.Triton.MemCell.of .int z) }
  return { f with memory := σ' }

-- Straight-line runner on the unmodified `UnifiedLaunch` (zero `T.sync_warp()` cuts!).
private partial def runStraightLine (w : Worker) (f : Expr.Frame) (ss : List Statement) :
    Except String Expr.Frame := do
  match ss with
  | [] => return f
  | s :: rest =>
    match s with
    | .assign (.variable nm) (.call `T.alloc_var as) =>
      let form ← Alloc.form .tileScale `T.alloc_var as
      let f' ← Exec.allocate w.storage w.cta f ⟨nm, form⟩ w.tid w.consts
      runStraightLine w f' rest
    | .assign (.variable nm) (.call `T.get_thread_binding []) =>
      match w.agent with
      | .thread _ _ t =>
        let f' ← Expr.step f (.assign (.variable nm) (.integer t))
        runStraightLine w f' rest
      | _ => throw "thread binding requires thread agent"
    | .invoke `T.ld [.pos (.index src cs), .pos (.index dst dcs), .keyword `nc (.boolean Bool.true)] =>
      let some (.region rSrc) := f.names.lookup src | throw "unbound T.ld source"
      let subS ← Expr.subscripts f cs
      let cellS ← rSrc.select subS
      let some z := (f.memory.cell cellS.base).readAs .int | throw "non-int T.ld cell"
      let f' ← writeSignedCell f dst dcs z
      runStraightLine w f' rest
    | .branch c yes no =>
      match ← Expr.eval f c with
      | .boolean Bool.true => runStraightLine w f (yes ++ rest)
      | .boolean Bool.false => runStraightLine w f (no ++ rest)
      | _ => throw "non-bool branch"
    | .loop [b] `T.serial args body =>
      let vs : List Expr.Scalar ← args.mapM fun
        | .pos v => Expr.eval f v
        | .keyword _ v => Expr.eval f v
      let iterVal? : Option Int :=
        match vs with
        | [.integer stop] => if 0 < stop then some 0 else none
        | [.integer start, .integer stop, .integer step] =>
          if (step > 0 && start < stop) || (step < 0 && start > stop) then some start else none
        | _ => none
      match iterVal? with
      | none => runStraightLine w f rest
      | some iv =>
        let fIn : Expr.Frame := { f with names := (b, .integer iv) :: f.names, fixed := b :: f.fixed }
        runStraightLine w fIn (body ++ rest)
    | _ =>
      let f' ← Expr.step f s
      runStraightLine w f' rest

private def runK27M1OptB (σ : DistState) : Except String (Int × Int × Int) := do
  let c0 ← k27UnifiedStart 0 σ
  let c1 ← k27UnifiedStart 1 σ
  let (allocs?, _) ← k27Prepared
  let a0 := Nested.entry allocs? (mkK27Args 0)
  let a1 := Nested.entry allocs? (mkK27Args 1)
  let f0 ← runStraightLine a0.worker { c0.frame σ with names := k27M1Consts ++ c0.names } c0.todo
  let f1 ← runStraightLine a1.worker { c1.frame σ with names := k27M1Consts ++ c1.names } c1.todo
  let readInt (m : DistState) (p : Addr) : Except String Int :=
    match (m.cell p).readAs .int with | some z => .ok z | none => .error "missing int cell"
  let sendVal ← readInt f0.memory ⟨.global 0, ⟨"send_head"⟩, 0⟩
  let some (.region rLH0) := f0.names.lookup `last_head | throw "missing last_head 0"
  let some (.region rLH1) := f1.names.lookup `last_head | throw "missing last_head 1"
  let lh0 ← readInt f0.memory rLH0.base
  let lh1 ← readInt f1.memory rLH1.base
  return (lh0, sendVal, lh1)

-- Under oracle-seeded `σOracle 42`, BOTH lanes produce `last_head = 42` and `send_head = 42`
-- straight-line on the unmodified `UnifiedLaunch` (0 `T.sync_warp()` cuts!):
#guard match runK27M1OptB (σOracle 42) with
  | .ok (lh0, sendVal, lh1) => lh0 == 42 && sendVal == 42 && lh1 == 42
  | .error _ => Bool.false

-- Under oracle-seeded `σOracle (-1)`, lane 0 writes `send_head = -33554433` and BOTH lanes keep
-- `last_head = 33554432` straight-line (0 `T.sync_warp()` cuts!):
#guard match runK27M1OptB (σOracle (-1)) with
  | .ok (lh0, sendVal, lh1) => lh0 == 33554432 && sendVal == -33554433 && lh1 == 33554432
  | .error _ => Bool.false

-- Contrast with fixed zero-seeded `σZero 42`: without oracle seeding, BOTH lanes read stale `0`
-- from their unwritten local `#warp_exchange[0, 0]` (`lh0 = lh1 = 0 ≠ 42`)!
#guard match runK27M1OptB (σZero 42) with
  | .ok (lh0, _, lh1) => lh0 == 0 && lh1 == 0
  | .error _ => Bool.false

/-! ## 6. Axiom cleanliness audit -/

#axiomsClean WarpShuffleStepPremise.bindings_lookup_exchange
#axiomsClean WarpShuffleStepPremise.localExchangeRegion_select
#axiomsClean WarpShuffleStepPremise.localExchangeAddr_peer_inaccessible
#axiomsClean WarpShuffleStepPremise.localCell_eval_eq
#axiomsClean WarpShuffleStepPremise.stepFaithfulAt_of_faithful
#axiomsClean WarpShuffleStepPremise.stepFaithfulAt_idx_broadcast
#axiomsClean WarpShuffleStepPremise.stepFaithfulAt_sum_uniform
#axiomsClean WarpShuffleStepPremise.localCell_eval_of_stepFaithful
#axiomsClean WarpShuffleStepPremise.stepFaithfulAt_forces_start_cell
#axiomsClean WarpShuffleStepPremise.stepFaithfulAt_of_oracle_start
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleStepPremise.k27_dc62_stepFaithful_says
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleStepPremise.k27_dc62_unsat_on_uninit
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleStepPremise.k27_dc62_unsat_on_zero_start
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleStepPremise.k27_dc62_no_universal_fixed_start
#axiomsClean VeriTile.Tests.TileScaleWarpShuffleStepPremise.k27_dc62_sat_with_oracle_start

end VeriTile.Tests.TileScaleWarpShuffleStepPremise
