import VeriTile.Equiv.SegmentCongruence
import VeriTile.Equiv.Reorder
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.DSL.Lower
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #247 (V2.2): Cross-front-end comparison adapters, positive Triton/TileLang
pairs, and reduction-order separation theorems.

This module belongs to the main fork target `VeriTileEquiv` and imports nothing
from `VeriTile.Staging.*`. The four frozen V2.1 declarations
(`FrontendSemantics`, `Projection`, `CrossFrontendEquiv`,
`crossFrontend_of_sameAlg`) remain untouched in
`VeriTile/Staging/Equiv/CrossFrontendSpec.lean` (with the unsigned segment and
distributed helpers in `VeriTile/Staging/Equiv/CrossFrontendSegments.lean`) so
that `documents/dist/FrozenStatements.tsv` and `FrozenWitnesses.tsv` are not
modified; moving those declarations into this module (as in commits `c2cf63d53`
and `02221ab17`) is a clean coordinator-authorized follow-up. The public client
`tests/lean/equiv/CrossFrontend.lean` instantiates those frozen interfaces
directly against every adapter and counterexample proved here.

Contents:
1. **Same-algorithm pair (`tritonCopy` vs `tilelangCopy`):** a concrete Triton
   `ComputeKernel` and a concrete `tilelang { ... }` `Program` that both lower
   to the exact same `AlgKernel` (`sharedCopyKernel`), reading `X[pid]` and
   storing the int32-wrapped value into `Y[pid]`.
2. **Distinct-but-agreeing sequential segments (`tilelangRedundantStore` vs
   `tritonSingleStore`):** a concrete `tilelang { ... }` `Program` and a
   concrete Triton `ComputeKernel` that lower to distinct `AlgKernel`s sharing
   a prefix `[storeIntY 7]` whose middle segments `[storeIntY 7]` and `[]`
   disagree on an arbitrary state (`segZeroState`) yet agree at every state
   reachable after the prefix, yielding `GridEquiv` via `GridEquiv.segment_congr`.
3. **Distributed launch pairs:** a shared-segment one-actor launch
   (`distCopyLaunch`) for `tritonCopy` / `tilelangCopy`, and a distinct-segment
   pair (`tilelangCopy` vs `tritonSingleStore`) whose distributed segments
   disagree globally (at `distInitZero`) yet agree at `distInitSeven`
   (yielding `DistEquiv` via `DistEquiv.segment_congr`).
4. **Required acceptance negative example (reduction order without `R`):**
   left-associated `((x₀ + x₁) + x₂)` versus right-associated `(x₀ + (x₁ + x₂))`
   over three lanes.
   - Under exact reals (`RoundingModel.triv`), the two rounded kernels satisfy
     `GridEquiv` on every `BlockState`.
   - Under the concrete non-associative rounding model `floorModel`, they fail
     `GridEquiv` at `halves3State` (`x = (0, 1/2, 1/2)`): left stores `0` and
     right stores `1`.
   - In the structural rule-table semantics (`TermEq` / `Spec.Equiv`), the two
     reduction orders are provably **not** related under the empty rule table
     `[]` (`¬ TermEq [] leftTerm3 rightTerm3` and
     `¬ Spec.Equiv leftReduceIO rightReduceIO []`), whereas adding the reported
     FP32 associativity rule `R = [reportedRule]` relates them. -/

namespace VeriTile.Equiv.CrossFrontend
open VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Triton.FP.Equational
open VeriTile.Equiv.Optimization.Reduction

noncomputable section

/-! ### 1. Same-algorithm pair: concrete Triton `ComputeKernel` vs TileLang `Program` -/

/-- One-dimensional `int32` elementwise copy written in the public `tilelang { ... }` DSL. -/
def tilelangCopy : TileLang.Program := tilelang {
  @tilelang.jit(out_idx=[1]) def make(): {
    @T.prim_func def run(X: T.Tensor([4], T.int32), Y: T.Tensor([4], T.int32)): {
      with T.Kernel(4, threads=1) as b: { Y[b] = X[b] }
    };
    return run
  }
}

/-- Common `int32` load-narrow-store statement at `programId 0`. -/
def copyIntStmt : Stmt :=
  .store .int [] (.region "Y" (.programId 0))
    (.intToSigned 32 (.load .int (.region "X" (.programId 0)) .none)) .none

/-- Shared `AlgKernel` produced by lowering both `tilelangCopy` and `tritonCopy`. -/
def sharedCopyKernel : AlgKernel :=
  ⟨["X", "Y"], ["Y"], [copyIntStmt]⟩

/-- Matching Triton `ComputeKernel` exposing the same ports and `int32` copy body. -/
def tritonCopy : ComputeKernel :=
  .mk ["X", "Y"] ["Y"] [.alg copyIntStmt]

/-- `tilelangCopy` lowers through `TileLang.Program.lower` to `sharedCopyKernel`. -/
theorem tilelangCopy_lowers :
    tilelangCopy.lower.map (·.kernel) = .ok sharedCopyKernel := by
  with_unfolding_all rfl

/-- `tritonCopy` lowers through `ComputeKernel.toAlgorithm?` to the exact same `sharedCopyKernel`. -/
theorem tritonCopy_lowers :
    tritonCopy.toAlgorithm? = .ok sharedCopyKernel := rfl

/-- Signed 32-bit two's-complement wrap matching `Op.intToSigned 32`. -/
def wrapInt32 (x : Int) : Int :=
  let bits : Nat := (x % (2 ^ 32 : Int)).toNat % (2 ^ 32)
  if 2 * bits < 2 ^ 32 then Int.ofNat bits else Int.ofNat bits - (2 ^ 32 : Int)

/-- `sharedCopyKernel` succeeds on every rounding model and block state, writing
the 32-bit wrapped value of `X[pid]` into `Y[pid]`. -/
theorem sharedCopyKernel_execR (R : RoundingModel) (s : BlockState) :
    execR R sharedCopyKernel s =
      some (s.writeMemTyped .int "Y" (s.pids 0)
        (wrapInt32 (s.readMemValue .int "X" (s.pids 0)))) := by
  simp [-Tile.scalar_eta, sharedCopyKernel, copyIntStmt, execR, stepStmtsR, stepStmtR,
    Op.intToSigned, Op.unsignedToInt, Op.intToUnsigned, Op.natToUnsigned,
    IntegerExpr.sameShape, evalOpR, IntegralDType.mod, NumericDType.mul,
    ComparableDType.lt, NumericDType.sub, Tile.bop, Tile.cop, Tile.scalar,
    Tile.select, Broadcast.leftIndex, Broadcast.rightIndex, BlockState.writeMemTypedR,
    Region.cast, wrapInt32]

/-- Concrete initial state with `X[0] = 42` and all other cells `0`. -/
def copyInitState : BlockState :=
  { (default : BlockState) with
    mem := fun r o => .of .int (if r = "X" ∧ o = 0 then 42 else 0) }

private theorem default_pids_zero : (default : BlockState).pids 0 = 0 := rfl

/-- Non-vacuity: executing `sharedCopyKernel` on `copyInitState` writes `42` to `Y[0]`. -/
theorem sharedCopyKernel_copies_42 (R : RoundingModel) :
    ∃ f, execR R sharedCopyKernel copyInitState = some f ∧
      (f.mem "Y" 0).readAs .int = some 42 := by
  refine ⟨_, sharedCopyKernel_execR R copyInitState, ?_⟩
  simp [copyInitState, BlockState.writeMemTyped, BlockState.readMemValue,
    BlockState.readMemTyped, default_pids_zero, wrapInt32]

/-- Single-block `GridEquiv` for the shared Triton/TileLang `int32` copy kernel. -/
theorem sameAlg_copy_gridEquiv (R : RoundingModel) (s : BlockState) :
    GridEquiv R sharedCopyKernel sharedCopyKernel .single .single s
      (fun m (i : Fin 1) n => m (["Y"].get i) n) :=
  GridEquiv.refl R sharedCopyKernel .single s _

/-! ### 2. Distinct-but-agreeing sequential segments: TileLang vs Triton -/

/-- Constant `int32` store of `v` into `Y[programId 0]`. -/
def storeIntY (v : Int) : Stmt :=
  .store .int [] (.region "Y" (.programId 0)) (.constInt v) .none

/-- Base port signature for the single-buffer segment comparison. -/
def segBaseKernel : AlgKernel :=
  ⟨["Y"], ["Y"], []⟩

/-- TileLang program performing an idempotent double store `Y[b] = 7; Y[b] = 7`. -/
def tilelangRedundantStore : TileLang.Program := tilelang {
  @tilelang.jit(out_idx=[0]) def make(): {
    @T.prim_func def run(Y: T.Tensor([4], T.int32)): {
      with T.Kernel(4, threads=1) as b: { Y[b] = 7; Y[b] = 7 }
    };
    return run
  }
}

/-- Triton program performing the trimmed single store `Y[b] = 7`. -/
def tritonSingleStore : ComputeKernel :=
  .mk ["Y"] ["Y"] [.alg (storeIntY 7)]

/-- Lowered `AlgKernel` of `tilelangRedundantStore`: prefix `[storeIntY 7]` + middle `[storeIntY 7]`. -/
def tilelangRedundantKernel : AlgKernel :=
  splice segBaseKernel [storeIntY 7] [storeIntY 7] []

/-- Lowered `AlgKernel` of `tritonSingleStore`: prefix `[storeIntY 7]` + empty middle `[]`. -/
def tritonSingleKernel : AlgKernel :=
  splice segBaseKernel [storeIntY 7] [] []

theorem tilelangRedundantStore_lowers :
    tilelangRedundantStore.lower.map (·.kernel) = .ok tilelangRedundantKernel := by
  with_unfolding_all rfl

theorem tritonSingleStore_lowers :
    tritonSingleStore.toAlgorithm? = .ok tritonSingleKernel := rfl

/-- Initial state with all cells initialized to `int` `0`. -/
def segZeroState : BlockState :=
  { (default : BlockState) with mem := fun _ _ => .of .int 0 }

theorem stepStmtsR_storeIntY (R : RoundingModel) (v : Int) (s : BlockState) :
    stepStmtsR R [storeIntY v] s = some (s.writeMemTyped .int "Y" (s.pids 0) v) := by
  simp [storeIntY, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR]

theorem writeMemTyped_int_unchanged (s : BlockState) (buf : RegionName) (idx : Nat) (v : Int)
    (h : s.mem buf idx = .of .int v) :
    s.writeMemTyped .int buf idx v = s := by
  have hmem : (fun r i => if r = buf ∧ i = idx then MemCell.of .int v else s.mem r i) = s.mem := by
    funext r i
    split_ifs with hi
    · obtain ⟨rfl, rfl⟩ := hi
      exact h.symm
    · rfl
  change { s with mem := _ } = s
  rw [hmem]

/-- After executing the shared prefix `[storeIntY 7]`, the distinct middle segments
`[storeIntY 7]` and `[]` agree at the reached state. -/
theorem segmentPair_agree_after_prefix (R : RoundingModel) (s t : BlockState)
    (hbefore : stepStmtsR R [storeIntY 7] s = some t) :
    stepStmtsR R [storeIntY 7] t = stepStmtsR R [] t := by
  rw [stepStmtsR_storeIntY] at hbefore
  cases hbefore
  rw [stepStmtsR_storeIntY]
  have hpid : (s.writeMemTyped .int "Y" (s.pids 0) 7).pids 0 = s.pids 0 := rfl
  rw [hpid, writeMemTyped_int_unchanged _ "Y" (s.pids 0) 7 (by simp [BlockState.writeMemTyped])]
  simp [stepStmtsR]

/-- Execution witness for `tilelangRedundantKernel`. -/
theorem tilelangRedundantKernel_execR (R : RoundingModel) (s : BlockState) :
    execR R tilelangRedundantKernel s =
      some (s.writeMemTyped .int "Y" (s.pids 0) 7) := by
  simp only [tilelangRedundantKernel, splice, segBaseKernel, List.append_nil, execR]
  have h1 := stepStmtsR_storeIntY R 7 s
  simp only [stepStmtsR, List.cons_append, List.nil_append] at h1 ⊢
  cases hst : stepStmtR R (storeIntY 7) s with
  | none => simp [hst] at h1
  | some t =>
    simp [hst] at h1
    subst h1
    have h2 := stepStmtsR_storeIntY R 7 (s.writeMemTyped .int "Y" (s.pids 0) 7)
    simp only [stepStmtsR] at h2
    rw [h2]
    have hpid : (s.writeMemTyped .int "Y" (s.pids 0) 7).pids 0 = s.pids 0 := rfl
    rw [hpid, writeMemTyped_int_unchanged _ "Y" (s.pids 0) 7 (by simp [BlockState.writeMemTyped])]

/-- Execution witness for `tritonSingleKernel`. -/
theorem tritonSingleKernel_execR (R : RoundingModel) (s : BlockState) :
    execR R tritonSingleKernel s =
      some (s.writeMemTyped .int "Y" (s.pids 0) 7) :=
  stepStmtsR_storeIntY R 7 s

/-- Non-vacuity: the lowered TileLang and Triton kernels are syntactically distinct,
and their middle segments disagree on `segZeroState`. -/
theorem segmentPair_distinct :
    tilelangRedundantKernel ≠ tritonSingleKernel ∧
    stepStmtsR .triv [storeIntY 7] segZeroState ≠ stepStmtsR .triv [] segZeroState := by
  constructor
  · intro h
    have hlen := congrArg (fun k : AlgKernel => k.body.length) h
    simp [tilelangRedundantKernel, tritonSingleKernel, splice, segBaseKernel] at hlen
  · intro heq
    rw [stepStmtsR_storeIntY] at heq
    simp [stepStmtsR] at heq
    have obs := congrArg (fun t : BlockState => (t.mem "Y" 0).readAs .int) heq
    simp [BlockState.writeMemTyped, segZeroState, default_pids_zero] at obs

/-- Distinct TileLang and Triton kernels satisfy `GridEquiv` via `GridEquiv.segment_congr`. -/
theorem segmentPair_gridEquiv (R : RoundingModel) (s : BlockState) :
    GridEquiv R tilelangRedundantKernel tritonSingleKernel .single .single s
      (fun m (i : Fin 1) n => m (["Y"].get i) n) := by
  apply GridEquiv.segment_congr R segBaseKernel [storeIntY 7] [storeIntY 7] [] [] .single s
    (fun m (i : Fin 1) n => m (["Y"].get i) n)
  intro entry t hentry hbefore
  cases hentry
  exact segmentPair_agree_after_prefix R s t hbefore

/-! ### 3. Distributed launch pairs: same-segments and distinct-but-agreeing segments -/

/-- Standard physical-cell write interface for one-actor distributed launches. -/
def distWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Canonical single CTA actor for one-actor launches. -/
def cta0 : Agent := .cta ⟨0, []⟩

/-- Output physical address `Y[0]` on rank `0`. -/
def outAddrY : Addr := ⟨.global 0, "Y", 0⟩

/-- One-actor distributed launch for `sharedCopyKernel` (shared by `tritonCopy` and `tilelangCopy`). -/
def distCopyLaunch (R : RoundingModel) (s : BlockState) : Launch Unit :=
  singleLaunch distWrites R sharedCopyKernel s

/-- Segment map of `distCopyLaunch`. -/
def distCopySeg (R : RoundingModel) (s : BlockState) : Agent → Unit → Segment :=
  fun a => ((distCopyLaunch R s).program a).segment

theorem replaceSegments_distCopyLaunch (R : RoundingModel) (s : BlockState) :
    replaceSegments (distCopyLaunch R s) (distCopySeg R s) = distCopyLaunch R s := rfl

/-- `distCopyLaunch` has a real complete run on `copyInitState` writing `42` to `Y[0]`. -/
theorem distCopyLaunch_completes :
    ∃ sched final,
      Run (distCopyLaunch .triv copyInitState)
        ((distCopyLaunch .triv copyInitState).initial (singleInitial copyInitState))
        sched final ∧
      Complete final ∧
      (final.mem.cell outAddrY).readAs .int = some 42 := by
  have hrun := sharedCopyKernel_execR .triv copyInitState
  have h42 : ((copyInitState.writeMemTyped .int "Y" (copyInitState.pids 0)
      (wrapInt32 (copyInitState.readMemValue .int "X" (copyInitState.pids 0)))).mem "Y" 0).readAs .int =
      some 42 := by
    simp [copyInitState, BlockState.writeMemTyped, BlockState.readMemValue,
      BlockState.readMemTyped, default_pids_zero, wrapInt32]
  have hOut : CompleteOutput (distCopyLaunch .triv copyInitState) (singleInitial copyInitState)
      (fun cells => (rankZeroMemory cells "Y" 0).readAs .int) (some 42) :=
    (oneActorOutputs distWrites hrun (fun m => (m "Y" 0).readAs .int)).mpr h42
  obtain ⟨sched, final, hR, hC, hObs⟩ := hOut
  exact ⟨sched, final, hR, hC, hObs⟩

/-- Initial state with `X[0] = 7` and `Y[0] = 0`: `tilelangCopy` and `tritonSingleStore`
both store `7` into `Y[0]`. -/
def distInitSeven : BlockState :=
  { (default : BlockState) with
    mem := fun r o => .of .int (if r = "X" ∧ o = 0 then 7 else 0) }

/-- Initial state with all cells `0`: `tilelangCopy` stores `0` into `Y[0]` while
`tritonSingleStore` stores `7`. -/
def distInitZero : BlockState := segZeroState

/-- One-actor distributed launch for `tilelangCopy` (`sharedCopyKernel`). -/
def distTileLangLaunch (s : BlockState) : Launch Unit :=
  singleLaunch distWrites .triv sharedCopyKernel s

/-- One-actor distributed launch for `tritonSingleStore` (`tritonSingleKernel`). -/
def distTritonLaunch (s : BlockState) : Launch Unit :=
  singleLaunch distWrites .triv tritonSingleKernel s

def distTileLangSeg (s : BlockState) : Agent → Unit → Segment :=
  fun a => ((distTileLangLaunch s).program a).segment

def distTritonSeg (s : BlockState) : Agent → Unit → Segment :=
  fun a => ((distTritonLaunch s).program a).segment

theorem replaceSegments_distTileLang (s : BlockState) :
    replaceSegments (distTileLangLaunch s) (distTileLangSeg s) = distTileLangLaunch s := rfl

theorem replaceSegments_distTriton (s : BlockState) :
    replaceSegments (distTileLangLaunch s) (distTritonSeg s) = distTritonLaunch s := rfl

private theorem dist_halted {l : Launch P} (run : Run l c cs f)
    (stop : ∀ a, c.pc a = none) (empty : c.pending = []) : f = c := by
  cases run with
  | nil => rfl
  | cons st _ =>
    cases st with
    | segment atPC _ _ _ _ => simp [stop] at atPC
    | fire atPC _ _ => simp [stop] at atPC
    | deliver pending _ _ _ _ _ _ => simp [empty] at pending

/-- In `distTileLangLaunch s`, any reachable ready configuration still holds the initial memory. -/
theorem distTileLangLaunch_ready_initial {s0 : BlockState} {d : DistState}
    (run : Run (distTileLangLaunch s0) ((distTileLangLaunch s0).initial d) cs c)
    (ready : c.pc a = some (.ready pc)) : c.mem = d := by
  cases run with
  | nil => rfl
  | cons first rest =>
    cases first with
    | @segment b pc seg mem atPC code owner access success =>
      have eq : b = cta0 := by
        simpa [Launch.initial, distTileLangLaunch, singleLaunch, cta0] using atPC
      clear owner
      subst b
      have stop : ∀ x, (Function.update ((distTileLangLaunch s0).initial d).pc cta0
          (((distTileLangLaunch s0).program cta0).next pc ((distTileLangLaunch s0).initial d).mem).cursor) x =
          none := by
        intro x
        by_cases h : x = cta0
        · subst x; simp [distTileLangLaunch, singleLaunch, Next.cursor]
        · change x ≠ .cta ⟨0, []⟩ at h
          simp [Function.update, h, distTileLangLaunch, singleLaunch, Launch.initial, cta0]
      rw [dist_halted rest stop rfl] at ready
      cases (stop a).symm.trans ready
    | fire atPC _ _ => simp [distTileLangLaunch, singleLaunch, Launch.initial] at atPC
    | deliver pending _ _ _ _ _ _ => simp [Launch.initial] at pending

/-- At `singleInitial distInitSeven`, the distinct TileLang (`tilelangCopy`) and
Triton (`tritonSingleStore`) segments agree via `SegmentAgrees`. -/
theorem distPair_segmentAgrees_at_seven (a : Agent) :
    SegmentAgrees (distTileLangSeg distInitSeven a ())
      (distTritonSeg distInitSeven a ()) (singleInitial distInitSeven) := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  change (execR .triv sharedCopyKernel _).map _ = (execR .triv tritonSingleKernel _).map _
  have hmem : { distInitSeven with mem := rankZeroMemory (singleInitial distInitSeven).cell } =
      distInitSeven := by
    cases distInitSeven; rfl
  rw [hmem, sharedCopyKernel_execR, tritonSingleKernel_execR]
  have hw : wrapInt32 (distInitSeven.readMemValue .int "X" (distInitSeven.pids 0)) = 7 := by
    simp [distInitSeven, BlockState.readMemValue, BlockState.readMemTyped,
      default_pids_zero, wrapInt32]
  rw [hw]

/-- Non-vacuity: the distributed segments and launches of `tilelangCopy` and
`tritonSingleStore` are genuinely distinct (they disagree on `singleInitial distInitZero`). -/
theorem distPair_segments_distinct :
    distTileLangSeg distInitSeven cta0 () ≠ distTritonSeg distInitSeven cta0 () ∧
    distTileLangLaunch distInitSeven ≠ distTritonLaunch distInitSeven := by
  have hseg : distTileLangSeg distInitSeven cta0 () ≠ distTritonSeg distInitSeven cta0 () := by
    intro eq
    have h := congrArg (fun seg : Segment =>
      (seg.run (singleInitial distInitZero)).bind (fun f => (f.cell outAddrY).readAs .int)) eq
    change ((execR .triv sharedCopyKernel _).map _).bind _ =
      ((execR .triv tritonSingleKernel _).map _).bind _ at h
    rw [sharedCopyKernel_execR, tritonSingleKernel_execR] at h
    simp [outAddrY, singleInitial, rankZeroMemory, BlockState.writeMemTyped,
      BlockState.readMemValue, BlockState.readMemTyped, distInitSeven, distInitZero,
      segZeroState, default_pids_zero, wrapInt32] at h
  exact ⟨hseg, fun hl => hseg (congrArg (fun l : Launch Unit => (l.program cta0).segment ()) hl)⟩

/-- `distTileLangLaunch distInitSeven` has a complete run writing `7` to `Y[0]`. -/
theorem distTileLangLaunch_seven_completes :
    ∃ sched final,
      Run (distTileLangLaunch distInitSeven)
        ((distTileLangLaunch distInitSeven).initial (singleInitial distInitSeven))
        sched final ∧
      Complete final := by
  have hOut : CompleteOutput (distTileLangLaunch distInitSeven) (singleInitial distInitSeven)
      (fun cells => (rankZeroMemory cells "Y" 0).readAs .int) (some 7) := by
    apply (oneActorOutputs distWrites (sharedCopyKernel_execR .triv distInitSeven)
      (fun m => (m "Y" 0).readAs .int)).mpr
    simp [distInitSeven, BlockState.writeMemTyped, BlockState.readMemValue,
      BlockState.readMemTyped, default_pids_zero, wrapInt32]
  obtain ⟨sched, final, hR, hC, -⟩ := hOut
  exact ⟨sched, final, hR, hC⟩

/-- Distinct-segment distributed equivalence at `distInitSeven` via `DistEquiv.segment_congr`. -/
theorem distPair_equiv_at_seven :
    DistEquiv (distTileLangLaunch distInitSeven) (distTritonLaunch distInitSeven)
      (singleInitial distInitSeven) (fun mem (i : Fin 1) => mem ([outAddrY].get i)) := by
  rw [← replaceSegments_distTileLang distInitSeven, ← replaceSegments_distTriton distInitSeven]
  apply DistEquiv.segment_congr (distTileLangLaunch distInitSeven)
    (distTileLangSeg distInitSeven) (distTritonSeg distInitSeven)
    (singleInitial distInitSeven) (fun mem (i : Fin 1) => mem ([outAddrY].get i))
  intro path c run a pc ready
  have hmem := distTileLangLaunch_ready_initial (by simpa only [replaceSegments_distTileLang] using run) ready
  rw [hmem]
  cases pc
  exact distPair_segmentAgrees_at_seven a

/-- Negative witness: at `distInitZero`, the same two distributed launches are not `DistEquiv`. -/
theorem distPair_not_equiv_at_zero :
    ¬ DistEquiv (distTileLangLaunch distInitZero) (distTritonLaunch distInitZero)
      (singleInitial distInitZero) (fun mem (i : Fin 1) => mem ([outAddrY].get i)) := by
  intro hequiv
  have hObsEq :
      (fun mem (i : Fin 1) => mem ([outAddrY].get i)) =
      (fun cells (_ : Fin 1) => rankZeroMemory cells "Y" 0) := by
    funext mem i; fin_cases i; rfl
  rw [hObsEq] at hequiv
  have hOutL : CompleteOutput (distTileLangLaunch distInitZero) (singleInitial distInitZero)
      (fun cells (_ : Fin 1) => rankZeroMemory cells "Y" 0) (fun _ => .of .int 0) := by
    apply (oneActorOutputs distWrites (sharedCopyKernel_execR .triv distInitZero)
      (fun m (_ : Fin 1) => m "Y" 0)).mpr
    funext i
    simp [distInitZero, segZeroState, BlockState.writeMemTyped, BlockState.readMemValue,
      BlockState.readMemTyped, default_pids_zero, wrapInt32]
  have hOutR := (hequiv _).mp hOutL
  have hEq := (oneActorOutputs distWrites (tritonSingleKernel_execR .triv distInitZero)
    (fun m (_ : Fin 1) => m "Y" 0)).mp hOutR
  have hCell := congrArg (fun f : Fin 1 → MemCell => (f ⟨0, by decide⟩).readAs .int) hEq
  simp [BlockState.writeMemTyped, distInitZero, segZeroState, default_pids_zero] at hCell

/-! ### 4. Required acceptance negative example: reduction order without `R`

Two 3-lane reduction trees differing only in association:
- `leftTree3`:  `((x₀ + x₁) + x₂)`
- `rightTree3`: `(x₀ + (x₁ + x₂))`

We prove separation in both layers:
(a) Operational `RoundingModel` / `GridEquiv` layer (used directly by `CrossFrontendEquiv`):
    both rounded kernels agree under exact reals (`RoundingModel.triv`) on every
    `BlockState`, and disagree under the concrete non-associative `floorModel`
    at `halves3State` (`x = (0, 1/2, 1/2)`).
(b) Structural rule-table `TermEq` / `Spec.Equiv` layer:
    without rule `R` (empty table `[]`), the two reduction orders are provably
    not related (`¬ TermEq [] leftTerm3 rightTerm3` and
    `¬ Spec.Equiv leftReduceIO rightReduceIO []`); adding `R = [reportedRule]`
    (`fp32_add_assoc`) relates them. -/

/-- Left-associated 3-lane reduction tree `((x₀ + x₁) + x₂)`. -/
def leftTree3 : ReductionTree 3 :=
  .add (.add (.input 0) (.input 1)) (.input 2)

/-- Right-associated 3-lane reduction tree `(x₀ + (x₁ + x₂))`. -/
def rightTree3 : ReductionTree 3 :=
  .add (.input 0) (.add (.input 1) (.input 2))

/-- Single-block `AlgKernel` computing a rounded 3-lane reduction into `y[0]`. -/
def roundedReduceKernel (t : ReductionTree 3) : AlgKernel :=
  ⟨["x"], ["y"], [.store .real [] (.region "y" (.constNat 0)) (SixLanes.roundOp t) .none]⟩

/-- Direct evaluation of `SixLanes.roundOp` on an unflattened `BlockState`. -/
theorem evalRoundOpDirect (R : RoundingModel) (s : BlockState) (t : ReductionTree 3) :
    evalOpR R (SixLanes.roundOp t) s =
      some (Tile.scalar (some (SixLanes.roundValue R (fun i => s.readMem "x" i.val) t))) := by
  induction t with
  | input i =>
    simp [SixLanes.roundOp, SixLanes.roundValue, evalOpR]
  | zero =>
    simp [SixLanes.roundOp, SixLanes.roundValue, evalOpR]
  | add a b iha ihb =>
    simp only [SixLanes.roundOp]
    erw [evalOpR_castFloat, evalOpR_castFloat]
    simp [plus, evalOpR, iha, ihb, SixLanes.roundValue, RoundingModel.cast]
    rfl

/-- Direct execution of `roundedReduceKernel` on any rounding model and block state. -/
theorem execR_roundedReduceKernel (R : RoundingModel) (s : BlockState) (t : ReductionTree 3) :
    execR R (roundedReduceKernel t) s =
      some (s.writeMem "y" 0 (SixLanes.roundValue R (fun i => s.readMem "x" i.val) t)) := by
  simp [roundedReduceKernel, execR, stepStmtsR, stepStmtR, evalRoundOpDirect, evalOpR,
    BlockState.writeMemTypedR, BlockState.writeMem]

/-- Concrete 3-lane input state `x = (0, 1/2, 1/2)` (exact dyadic rationals). -/
def halves3State : BlockState :=
  { (default : BlockState) with
    mem := fun r o => MemCell.real (if r = "x" ∧ (o = 1 ∨ o = 2) then 1 / 2 else 0) }

/-- Under exact real arithmetic (`RoundingModel.triv`), left- and right-associated
rounded reductions agree on every `BlockState`. -/
theorem reductionOrder_triv_execR_eq (s : BlockState) :
    execR .triv (roundedReduceKernel leftTree3) s =
      execR .triv (roundedReduceKernel rightTree3) s := by
  rw [execR_roundedReduceKernel, execR_roundedReduceKernel]
  rw [SixLanes.roundValue_triv, SixLanes.roundValue_triv]
  rw [realValue_leaves (fun i : Fin 3 => s.readMem "x" i.val) (show leftTree3.leaves = rightTree3.leaves from rfl)]

/-- Positive `GridEquiv` under `RoundingModel.triv` for every `BlockState`. -/
theorem reductionOrder_triv_gridEquiv (s : BlockState) :
    GridEquiv .triv (roundedReduceKernel leftTree3) (roundedReduceKernel rightTree3)
      .single .single s (fun m (i : Fin 1) n => m (["y"].get i) n) := by
  intro out
  simp only [ambientOutput, reductionOrder_triv_execR_eq]

/-- Under `floorModel`, `leftTree3` evaluates to `0` on `halves3State`, while `rightTree3` evaluates to `1`. -/
theorem reductionOrder_floor_values :
    SixLanes.roundValue SixLanes.floorModel (fun i => halves3State.readMem "x" i.val) leftTree3 = 0 ∧
    SixLanes.roundValue SixLanes.floorModel (fun i => halves3State.readMem "x" i.val) rightTree3 = 1 := by
  constructor <;> (
    simp [leftTree3, rightTree3, SixLanes.roundValue, SixLanes.floorModel,
      halves3State, BlockState.readMem]
    norm_num
  )

/-- Negative `GridEquiv` under non-associative rounding `floorModel` at `halves3State`. -/
theorem reductionOrder_floor_not_gridEquiv :
    ¬ GridEquiv SixLanes.floorModel (roundedReduceKernel leftTree3) (roundedReduceKernel rightTree3)
      .single .single halves3State (fun m (i : Fin 1) n => m (["y"].get i) n) := by
  intro hequiv
  have hval := reductionOrder_floor_values
  have hL : GridOutput SixLanes.floorModel (roundedReduceKernel leftTree3) .single halves3State
      (fun m (i : Fin 1) n => m (["y"].get i) n)
      (fun (i : Fin 1) n => (halves3State.writeMem "y" 0 0).mem (["y"].get i) n) := by
    rw [ambientOutput]
    refine ⟨_, ?_, rfl⟩
    rw [execR_roundedReduceKernel, hval.1]
  have hR := (hequiv _).mp hL
  rw [ambientOutput] at hR
  obtain ⟨f, hf, hobs⟩ := hR
  rw [execR_roundedReduceKernel, hval.2] at hf
  cases hf
  have hcell := congrArg (fun g : Fin 1 → Nat → MemCell => (g ⟨0, by decide⟩ 0).readAs .real) hobs
  simp [BlockState.writeMem, MemCell.real] at hcell
  exact one_ne_zero (Option.some.inj hcell)

/-- Left-associated 3-leaf term `((x₀ + x₁) + x₂)` in the FP equational model. -/
def leftTerm3 : Term (Fin 3) :=
  (leftTree3.expand (fun i => .leaf i) (.leaf 0)).eval

/-- Right-associated 3-leaf term `(x₀ + (x₁ + x₂))` in the FP equational model. -/
def rightTerm3 : Term (Fin 3) :=
  (rightTree3.expand (fun i => .leaf i) (.leaf 0)).eval

/-- Required negative theorem (term level): without an associativity rule `R`,
`leftTerm3` and `rightTerm3` are NOT related by `TermEq []`. -/
theorem reductionOrder_not_termEq_without_R :
    ¬ TermEq ([] : Spec.Assumptions ComputeStmt) leftTerm3 rightTerm3 := by
  intro h
  have eq := termEq_empty h
  simp [leftTerm3, rightTerm3, leftTree3, rightTree3, ReductionTree.expand,
    SumTree.eval, Term.add] at eq

/-- Positive counterpart (term level): adding the reported FP32 associativity rule
`reportedRule` relates `leftTerm3` and `rightTerm3`. -/
theorem reductionOrder_termEq_with_R
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    TermEq [reportedRule] leftTerm3 rightTerm3 :=
  .addAssociate (reportedDerivation evidence) (.leaf 0) (.leaf 1) (.leaf 2)

/-- Three-lane `KernelIO₁` pair computing `leftTree3` vs `rightTree3` over `x[0..2]`. -/
def leftReduceIO : KernelIO₁ := treeIO leftTree3
def rightReduceIO : KernelIO₁ := treeIO rightTree3

private def leftPlan3 : ReductionPlan 3 where
  tree := leftTree3
  padding := 0
  valid := by decide

private def rightPlan3 : ReductionPlan 3 where
  tree := rightTree3
  padding := 0
  valid := by decide

/-- Positive `Spec.Equiv` with the reported FP32 associativity rule `R = [reportedRule]`. -/
theorem reductionOrder_specEquiv_with_R
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv leftReduceIO rightReduceIO [reportedRule] :=
  reorder leftReduceIO rightReduceIO leftPlan3 rightPlan3 [reportedRule]
    Nat.one_pos rfl (exposesTree leftPlan3 rightPlan3)
    (reportedAssociation (.input 0) (.input 1) (.input 2) evidence)

/-- Negative `Spec.Equiv`: without `R` (empty rule table `[]`), `leftReduceIO` and
`rightReduceIO` are NOT `Spec.Equiv`. -/
theorem reductionOrder_not_specEquiv_without_R :
    ¬ Spec.Equiv leftReduceIO rightReduceIO [] := by
  intro h
  have hsame := empty_keeps_output seededSchedules probe h Nat.one_pos
  rw [leftReduceIO, rightReduceIO, firstOutput_tree, firstOutput_tree] at hsame
  simp [leftTree3, rightTree3, ReductionTree.expand,
    SumTree.eval, Term.add, treeInputs, probe] at hsame

/-! ### 5. Axiom and trust-assumption audits -/

#axiomsClean tilelangCopy_lowers
#axiomsClean tritonCopy_lowers
#axiomsClean sharedCopyKernel_execR
#axiomsClean sharedCopyKernel_copies_42
#axiomsClean sameAlg_copy_gridEquiv
#axiomsClean tilelangRedundantStore_lowers
#axiomsClean tritonSingleStore_lowers
#axiomsClean segmentPair_distinct
#axiomsClean segmentPair_gridEquiv
#axiomsClean distCopyLaunch_completes
#axiomsClean distPair_segments_distinct
#axiomsClean distPair_equiv_at_seven
#axiomsClean distPair_not_equiv_at_zero
#axiomsClean reductionOrder_triv_gridEquiv
#axiomsClean reductionOrder_floor_not_gridEquiv
#axiomsClean reductionOrder_not_termEq_without_R
#axiomsClean reductionOrder_termEq_with_R
#axiomsClean reductionOrder_not_specEquiv_without_R
#axiomsClean reductionOrder_specEquiv_with_R

/--
info: Trust assumptions used by sameAlg_copy_gridEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions sameAlg_copy_gridEquiv

/--
info: Trust assumptions used by sharedCopyKernel_copies_42:
  none
-/
#guard_msgs in
#print_trust_assumptions sharedCopyKernel_copies_42

/--
info: Trust assumptions used by segmentPair_gridEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions segmentPair_gridEquiv

/--
info: Trust assumptions used by segmentPair_distinct:
  none
-/
#guard_msgs in
#print_trust_assumptions segmentPair_distinct

/--
info: Trust assumptions used by distCopyLaunch_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions distCopyLaunch_completes

/--
info: Trust assumptions used by distPair_equiv_at_seven:
  none
-/
#guard_msgs in
#print_trust_assumptions distPair_equiv_at_seven

/--
info: Trust assumptions used by distPair_not_equiv_at_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions distPair_not_equiv_at_zero

/--
info: Trust assumptions used by reductionOrder_triv_gridEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_triv_gridEquiv

/--
info: Trust assumptions used by reductionOrder_floor_not_gridEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_floor_not_gridEquiv

/--
info: Trust assumptions used by reductionOrder_not_termEq_without_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_not_termEq_without_R

/--
info: Trust assumptions used by reductionOrder_termEq_with_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_termEq_with_R

/--
info: Trust assumptions used by reductionOrder_not_specEquiv_without_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_not_specEquiv_without_R

/--
info: Trust assumptions used by reductionOrder_specEquiv_with_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_specEquiv_with_R

end
end VeriTile.Equiv.CrossFrontend
