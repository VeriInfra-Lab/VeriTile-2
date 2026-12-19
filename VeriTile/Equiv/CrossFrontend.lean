import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Equiv.Reorder
import VeriTile.Triton.DSL
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.DSL.Lower
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #247 (V2.2) & #2211: Cross-front-end comparison kernels, public
Triton/TileLang frontend adapters, positive pairs, and reduction-order
separation theorems.

This module belongs to the main fork target `VeriTileEquiv` and imports nothing
from `VeriTile.Staging.*`. The four frozen V2.1 declarations
(`FrontendSemantics`, `Projection`, `CrossFrontendEquiv`,
`crossFrontend_of_sameAlg`) live in `VeriTile.Equiv.CrossFrontendSpec` and the
unsigned segment and distributed helpers (`crossFrontend_of_segmentAgree`,
`DistFrontendSemantics`, `DistSegmentProjection`, `DistCrossFrontendEquiv`,
`distCrossFrontend_of_segmentAgree`, `distCrossFrontend_of_sameSegments`) live
in `VeriTile.Equiv.CrossFrontendSegments` (#2211).

**Adequacy boundary:** Every `FrontendSemantics` / `Projection` and
`DistFrontendSemantics` / `DistSegmentProjection` adapter exported below defines
its source semantics by its lowering (adequacy by construction), so these
theorems compare lowered kernels and launches only; no source-level semantics
independent of lowering and no TIR or source correspondence is claimed.

Contents:
1. **Same-algorithm pair (`tritonCopy` vs `tilelangCopy`):** a `triton { ... }`
   program (`ComputeKernel`) and a `tilelang { ... }` `Program` that both lower
   to the exact same `AlgKernel` (`sharedCopyKernel`), reading `X[pid]` and
   storing the int32-wrapped value into `Y[pid]`.
2. **Distinct-but-agreeing sequential segments (`tilelangRedundantStore` vs
   `tritonSingleStore`):** a `tilelang { ... }` `Program` and a `triton { ... }`
   program (`ComputeKernel`) that lower to distinct `AlgKernel`s sharing
   a prefix `[storeIntY 7]` whose middle segments `[storeIntY 7]` and `[]`
   disagree on an arbitrary state (`segZeroState`) yet agree at every state
   reachable after the prefix, yielding `GridEquiv` via `GridEquiv.segment_congr`.
3. **Distributed launch pairs:** a shared-segment one-actor launch
   (`distCopyLaunch`) for `tritonCopy` / `tilelangCopy`, and a distinct-segment
   pair (`tilelangCopy` vs `tritonSingleStore`) whose distributed segments
   disagree globally (at `distInitZero`) yet agree at `distInitSeven`
   (yielding `DistEquiv` via `DistEquiv.segment_congr`).
4. **Reduction-order separation (`leftTree3 = ((x₀ + x₁) + x₂)` vs
   `rightTree3 = (x₀ + (x₁ + x₂))` over three lanes):**
   - Operational `RoundingModel` / `GridEquiv` layer (no IEEE or bitwise claim):
     under exact real arithmetic (`RoundingModel.triv`), the two rounded kernels
     satisfy `GridEquiv` on every `BlockState`. Under `SixLanes.floorModel`—a
     non-associative stand-in that rounds the FP32 channel down to the integer
     grid while keeping the real channel exact (not IEEE fp32/bf16 rounding)—
     they fail `GridEquiv` at `halves3State` (`x = (0, 1/2, 1/2)`): left stores
     `0` and right stores `1`.
   - Structural rule-table layer (`TermEq` / `Spec.Equiv` on `leftTerm3` /
     `rightTerm3` and the `KernelIO₁` pair `leftReduceIO` / `rightReduceIO`):
     under the empty rule table `[]`, these terms and `KernelIO₁` specs are
     provably not related (`¬ TermEq [] leftTerm3 rightTerm3` and
     `¬ Spec.Equiv leftReduceIO rightReduceIO []`). Given validated evidence for
     `fp32_add_assoc` (`Spec.EvidenceValidated reportedRule.rule
     reportedRule.evidence`, an explicit opaque hypothesis not displayed by
     `#print_trust_assumptions`), `R = [reportedRule]` relates them. -/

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

/-- Matching Triton program written in the public `triton { ... }` DSL.
Loading as `tl.int64` and narrowing with `.to(tl.int32)` emits the exact same
`Op.intToSigned 32` wrap on load that TileLang's `T.int32` tensor read emits,
so both front ends lower to the identical `AlgKernel` (`sharedCopyKernel`). -/
def tritonCopy : ComputeKernel :=
  (fun X Y : RegionName => triton {
    tl.ports inputs=[X, Y], outputs=[Y]
    tl.store(Y + tl.program_id(0), tl.load(X + tl.program_id(0), dtype=tl.int64).to(tl.int32))
  }) "X" "Y"

/-- `tilelangCopy` lowers through `TileLang.Program.lower` to `sharedCopyKernel`. -/
theorem tilelangCopy_lowers :
    tilelangCopy.lower.map (·.kernel) = .ok sharedCopyKernel := by
  with_unfolding_all rfl

/-- `tritonCopy` lowers through `ComputeKernel.toAlgorithm?` to the exact same `sharedCopyKernel`. -/
theorem tritonCopy_lowers :
    tritonCopy.toAlgorithm? = .ok sharedCopyKernel := by
  with_unfolding_all rfl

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

/-- Triton program written in the public `triton { ... }` DSL performing the
trimmed single integer store `Y[pid] = 7` (lowering to `[storeIntY 7]`). -/
def tritonSingleStore : ComputeKernel :=
  (fun Y : RegionName => triton {
    tl.ports inputs=[Y], outputs=[Y]
    tl.store(Y + tl.program_id(0), tl.cast($((7 : Int)), tl.int64))
  }) "Y"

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
    tritonSingleStore.toAlgorithm? = .ok tritonSingleKernel := by
  with_unfolding_all rfl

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

/-! ### 4. Reduction-order separation (`leftTree3` vs `rightTree3`)

Two 3-lane reduction trees differing only in association:
- `leftTree3`:  `((x₀ + x₁) + x₂)`
- `rightTree3`: `(x₀ + (x₁ + x₂))`

We prove separation in two distinct layers (no IEEE or bitwise claim):
(a) Operational `RoundingModel` / `GridEquiv` layer (used directly by
    `CrossFrontendEquiv`, which has no rule-table parameter):
    both rounded kernels agree under exact real arithmetic (`RoundingModel.triv`)
    on every `BlockState`, and disagree under `SixLanes.floorModel`—a
    non-associative stand-in that rounds the FP32 channel down to the integer
    grid while keeping the real channel exact (not IEEE fp32/bf16 rounding)—at
    `halves3State` (`x = (0, 1/2, 1/2)`).
(b) Structural rule-table layer (`TermEq` / `Spec.Equiv` on `leftTerm3` /
    `rightTerm3` and the `KernelIO₁` pair `leftReduceIO` / `rightReduceIO`,
    separate from the operational `Projection` layer):
    under the empty rule table `[]`, these terms and `KernelIO₁` specs are
    provably not related (`¬ TermEq [] leftTerm3 rightTerm3` and
    `¬ Spec.Equiv leftReduceIO rightReduceIO []`). Given validated evidence for
    `fp32_add_assoc` (`Spec.EvidenceValidated reportedRule.rule
    reportedRule.evidence`, an explicit opaque premise not displayed by
    `#print_trust_assumptions`), `R = [reportedRule]` relates them. -/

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

/-- Positive `GridEquiv` under exact real arithmetic (`RoundingModel.triv`) for
every `BlockState` (no IEEE or bitwise claim). -/
theorem reductionOrder_triv_gridEquiv (s : BlockState) :
    GridEquiv .triv (roundedReduceKernel leftTree3) (roundedReduceKernel rightTree3)
      .single .single s (fun m (i : Fin 1) n => m (["y"].get i) n) := by
  intro out
  simp only [ambientOutput, reductionOrder_triv_execR_eq]

/-- Under `SixLanes.floorModel` (which rounds the FP32 channel down to the integer
grid while keeping the real channel exact; not IEEE fp32/bf16 rounding), `leftTree3`
evaluates to `0` on `halves3State`, while `rightTree3` evaluates to `1`. -/
theorem reductionOrder_floor_values :
    SixLanes.roundValue SixLanes.floorModel (fun i => halves3State.readMem "x" i.val) leftTree3 = 0 ∧
    SixLanes.roundValue SixLanes.floorModel (fun i => halves3State.readMem "x" i.val) rightTree3 = 1 := by
  constructor <;> (
    simp [leftTree3, rightTree3, SixLanes.roundValue, SixLanes.floorModel,
      halves3State, BlockState.readMem]
    norm_num
  )

/-- Negative `GridEquiv` under the non-associative stand-in `SixLanes.floorModel`
(integer-grid floor on the FP32 channel, not IEEE rounding) at `halves3State`. -/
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

/-- Negative theorem in the structural term layer: without an associativity rule
(empty table `[]`), `leftTerm3` and `rightTerm3` are not related by `TermEq []`. -/
theorem reductionOrder_not_termEq_without_R :
    ¬ TermEq ([] : Spec.Assumptions ComputeStmt) leftTerm3 rightTerm3 := by
  intro h
  have eq := termEq_empty h
  simp [leftTerm3, rightTerm3, leftTree3, rightTree3, ReductionTree.expand,
    SumTree.eval, Term.add] at eq

/-- Positive counterpart in the structural term layer: given validated evidence
for `fp32_add_assoc` (`Spec.EvidenceValidated reportedRule.rule
reportedRule.evidence`, an explicit opaque hypothesis), `TermEq [reportedRule]`
relates `leftTerm3` and `rightTerm3`. -/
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

/-- Positive `Spec.Equiv` on the `KernelIO₁` pair `leftReduceIO` / `rightReduceIO`
given validated evidence for `fp32_add_assoc` (`Spec.EvidenceValidated
reportedRule.rule reportedRule.evidence`, an explicit opaque hypothesis). -/
theorem reductionOrder_specEquiv_with_R
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv leftReduceIO rightReduceIO [reportedRule] :=
  reorder leftReduceIO rightReduceIO leftPlan3 rightPlan3 [reportedRule]
    Nat.one_pos rfl (exposesTree leftPlan3 rightPlan3)
    (reportedAssociation (.input 0) (.input 1) (.input 2) evidence)

/-- Negative `Spec.Equiv` on the `KernelIO₁` pair `leftReduceIO` / `rightReduceIO`:
under the empty rule table `[]`, `leftReduceIO` and `rightReduceIO` are not `Spec.Equiv`. -/
theorem reductionOrder_not_specEquiv_without_R :
    ¬ Spec.Equiv leftReduceIO rightReduceIO [] := by
  intro h
  have hsame := empty_keeps_output seededSchedules probe h Nat.one_pos
  rw [leftReduceIO, rightReduceIO, firstOutput_tree, firstOutput_tree] at hsame
  simp [leftTree3, rightTree3, ReductionTree.expand,
    SumTree.eval, Term.add, treeInputs, probe] at hsame

/-! ### 5. Public frontend adapters and `CrossFrontendEquiv` / `DistCrossFrontendEquiv` theorems

All adapters below define source semantics by lowering (adequacy by construction;
no source-level semantics independent of lowering and no TIR or source
correspondence is claimed). -/

/-- Triton single-block frontend over `ComputeKernel`, with source semantics
defined by lowering through `ComputeKernel.toAlgorithm?` (adequacy by construction;
no source-level semantics independent of lowering). -/
def tritonFrontend : FrontendSemantics ComputeKernel where
  inputs p := (p.toAlgorithm?.toOption.map (·.inputs)).getD []
  outputs p := (p.toAlgorithm?.toOption.map (·.outputs)).getD []
  run p R s := p.toAlgorithm?.toOption.bind fun k => execR R k s

/-- Projection from Triton `ComputeKernel` to `AlgKernel` whose source semantics
is defined by its lowering (adequacy by construction). -/
def tritonProjection : Projection tritonFrontend where
  lower p := p.toAlgorithm?.toOption
  ports p k h := by
    simp [tritonFrontend, h]
  adequate p k h R s := by
    simp [tritonFrontend, h]

/-- TileLang single-block frontend over `TileLang.Program`, with source semantics
defined by lowering through `TileLang.Program.lower` (adequacy by construction;
no source-level semantics independent of lowering). -/
def tileLangFrontend : FrontendSemantics TileLang.Program where
  inputs p := (p.lower.toOption.map (·.kernel.inputs)).getD []
  outputs p := (p.lower.toOption.map (·.kernel.outputs)).getD []
  run p R s := p.lower.toOption.bind fun lo => execR R lo.kernel s

/-- Projection from TileLang `TileLang.Program` to `AlgKernel` whose source
semantics is defined by its lowering (adequacy by construction). -/
def tileLangProjection : Projection tileLangFrontend where
  lower p := p.lower.toOption.map (·.kernel)
  ports p k h := by
    cases hlo : p.lower with
    | error e => simp [hlo, Except.toOption] at h
    | ok lo =>
      simp [hlo, Except.toOption] at h
      subst h
      simp [tileLangFrontend, hlo, Except.toOption]
  adequate p k h R s := by
    cases hlo : p.lower with
    | error e => simp [hlo, Except.toOption] at h
    | ok lo =>
      simp [hlo, Except.toOption] at h
      subst h
      simp [tileLangFrontend, hlo, Except.toOption]

theorem tritonProjection_copy : tritonProjection.lower tritonCopy = some sharedCopyKernel := by
  change tritonCopy.toAlgorithm?.toOption = some sharedCopyKernel
  rw [tritonCopy_lowers]
  rfl

theorem tileLangProjection_copy : tileLangProjection.lower tilelangCopy = some sharedCopyKernel := by
  change tilelangCopy.lower.toOption.map (·.kernel) = some sharedCopyKernel
  have h := tilelangCopy_lowers
  cases hlo : tilelangCopy.lower with
  | error e => simp [hlo, Except.map] at h
  | ok lo =>
    simp [hlo, Except.map] at h
    simp [Except.toOption, h]

/-- Positive (same-algorithm, universal): concrete Triton `tritonCopy` and concrete
TileLang `tilelangCopy` lower to the exact same `AlgKernel` (`sharedCopyKernel`)
and satisfy frozen `CrossFrontendEquiv` via `crossFrontend_of_sameAlg` for every
rounding model and block state. -/
theorem triton_tilelang_sameAlg_all (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tritonProjection tileLangProjection tritonCopy tilelangCopy R s :=
  crossFrontend_of_sameAlg tritonProjection tileLangProjection
    tritonProjection_copy tileLangProjection_copy (sharedCopyKernel_execR R s)

/-- Closed zero-premise positive witness exercising frozen `crossFrontend_of_sameAlg`
on `tritonCopy` vs `tilelangCopy` at `copyInitState` (where `X[0] = 42` is copied to `Y[0]`). -/
theorem triton_tilelang_sameAlg_closed :
    CrossFrontendEquiv tritonProjection tileLangProjection tritonCopy tilelangCopy
      .triv copyInitState :=
  triton_tilelang_sameAlg_all .triv copyInitState

theorem tileLangProjection_redundant :
    tileLangProjection.lower tilelangRedundantStore = some tilelangRedundantKernel := by
  change tilelangRedundantStore.lower.toOption.map (·.kernel) = some tilelangRedundantKernel
  have h := tilelangRedundantStore_lowers
  cases hlo : tilelangRedundantStore.lower with
  | error e => simp [hlo, Except.map] at h
  | ok lo =>
    simp [hlo, Except.map] at h
    simp [Except.toOption, h]

theorem tritonProjection_single :
    tritonProjection.lower tritonSingleStore = some tritonSingleKernel := by
  change tritonSingleStore.toAlgorithm?.toOption = some tritonSingleKernel
  rw [tritonSingleStore_lowers]
  rfl

/-- Positive (distinct segments, universal): concrete TileLang `tilelangRedundantStore`
and concrete Triton `tritonSingleStore` lower to distinct `AlgKernel`s whose middle
segments agree after their shared prefix, satisfying `CrossFrontendEquiv` via
`crossFrontend_of_segmentAgree`. -/
theorem tilelang_triton_segmentAgree_all (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tileLangProjection tritonProjection
      tilelangRedundantStore tritonSingleStore R s := by
  apply crossFrontend_of_segmentAgree tileLangProjection tritonProjection segBaseKernel
    [storeIntY 7] [storeIntY 7] [] []
    tileLangProjection_redundant tritonProjection_single
    (tilelangRedundantKernel_execR R s)
  intro t hbefore
  exact segmentPair_agree_after_prefix R s t hbefore

/-- Closed zero-premise positive witness exercising `crossFrontend_of_segmentAgree`
on distinct TileLang and Triton programs at `segZeroState`. -/
theorem tilelang_triton_segmentAgree_closed :
    CrossFrontendEquiv tileLangProjection tritonProjection
      tilelangRedundantStore tritonSingleStore .triv segZeroState :=
  tilelang_triton_segmentAgree_all .triv segZeroState

/-- Distributed Triton frontend whose source semantics is defined by lowering
`ComputeKernel` to its one-actor launch at `s0` (adequacy by construction). -/
def distTritonFrontend (s0 : BlockState) : DistFrontendSemantics ComputeKernel where
  outputs _ := [outAddrY]
  complete p s mem :=
    match p.toAlgorithm?.toOption with
    | none => False
    | some k =>
      let l := singleLaunch distWrites .triv k s0
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Distributed Triton projection whose source semantics is defined by its
lowering (adequacy by construction). -/
def distTritonProjection (s0 : BlockState) :
    DistSegmentProjection (P := Unit) (distTritonFrontend s0) where
  lower p := p.toAlgorithm?.toOption.map fun k => singleLaunch distWrites .triv k s0
  adequate p l hl s mem := by
    cases hk : p.toAlgorithm?.toOption with
    | none => simp [hk] at hl
    | some k =>
      simp [hk] at hl
      subst hl
      simp [distTritonFrontend, hk]

/-- Distributed TileLang frontend whose source semantics is defined by lowering
`TileLang.Program` to its one-actor launch at `s0` (adequacy by construction). -/
def distTileLangFrontend (s0 : BlockState) : DistFrontendSemantics TileLang.Program where
  outputs _ := [outAddrY]
  complete p s mem :=
    match p.lower.toOption with
    | none => False
    | some lo =>
      let l := singleLaunch distWrites .triv lo.kernel s0
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Distributed TileLang projection whose source semantics is defined by its
lowering (adequacy by construction). -/
def distTileLangProjection (s0 : BlockState) :
    DistSegmentProjection (P := Unit) (distTileLangFrontend s0) where
  lower p := p.lower.toOption.map fun lo => singleLaunch distWrites .triv lo.kernel s0
  adequate p l hl s mem := by
    cases hlo : p.lower.toOption with
    | none => simp [hlo] at hl
    | some lo =>
      simp [hlo] at hl
      subst hl
      simp [distTileLangFrontend, hlo]

theorem distTritonProjection_copy (s0 : BlockState) :
    (distTritonProjection s0).lower tritonCopy =
      some (singleLaunch distWrites .triv sharedCopyKernel s0) := by
  simp [distTritonProjection, tritonCopy_lowers, Except.toOption]

theorem distTileLangProjection_copy (s0 : BlockState) :
    (distTileLangProjection s0).lower tilelangCopy =
      some (singleLaunch distWrites .triv sharedCopyKernel s0) := by
  have h := tilelangCopy_lowers
  cases hlo : tilelangCopy.lower with
  | error e => simp [hlo, Except.map] at h
  | ok lo =>
    simp [hlo, Except.map] at h
    simp [distTileLangProjection, hlo, Except.toOption, h]

theorem distTritonProjection_single (s0 : BlockState) :
    (distTritonProjection s0).lower tritonSingleStore =
      some (singleLaunch distWrites .triv tritonSingleKernel s0) := by
  simp [distTritonProjection, tritonSingleStore_lowers, Except.toOption]

/-- Closed zero-premise distributed positive witness exercising `distCrossFrontend_of_sameSegments`
on `tritonCopy` vs `tilelangCopy` at `singleInitial copyInitState`. -/
theorem triton_tilelang_dist_sameSegments :
    DistCrossFrontendEquiv (distTritonProjection copyInitState)
      (distTileLangProjection copyInitState)
      tritonCopy tilelangCopy (singleInitial copyInitState) := by
  obtain ⟨sched, final, hRun, hComp, -⟩ := distCopyLaunch_completes
  have lp : (distTritonProjection copyInitState).lower tritonCopy =
      some (replaceSegments (distCopyLaunch .triv copyInitState)
        (distCopySeg .triv copyInitState)) := by
    rw [replaceSegments_distCopyLaunch]
    exact distTritonProjection_copy copyInitState
  have rq : (distTileLangProjection copyInitState).lower tilelangCopy =
      some (replaceSegments (distCopyLaunch .triv copyInitState)
        (distCopySeg .triv copyInitState)) := by
    rw [replaceSegments_distCopyLaunch]
    exact distTileLangProjection_copy copyInitState
  exact distCrossFrontend_of_sameSegments (sched := sched)
    (distTritonProjection copyInitState) (distTileLangProjection copyInitState)
    (distCopyLaunch .triv copyInitState) (distCopySeg .triv copyInitState)
    lp rq rfl (by simpa only [replaceSegments_distCopyLaunch] using hRun) hComp

/-- Closed zero-premise distributed positive witness exercising `distCrossFrontend_of_segmentAgree`
on genuinely distinct TileLang (`tilelangCopy`) and Triton (`tritonSingleStore`) segments
that agree at `singleInitial distInitSeven`. -/
theorem tilelang_triton_dist_segmentAgree :
    DistCrossFrontendEquiv (distTileLangProjection distInitSeven)
      (distTritonProjection distInitSeven)
      tilelangCopy tritonSingleStore (singleInitial distInitSeven) := by
  obtain ⟨sched, final, hRun, hComp⟩ := distTileLangLaunch_seven_completes
  have lp : (distTileLangProjection distInitSeven).lower tilelangCopy =
      some (replaceSegments (distTileLangLaunch distInitSeven)
        (distTileLangSeg distInitSeven)) := by
    rw [replaceSegments_distTileLang]
    exact distTileLangProjection_copy distInitSeven
  have rq : (distTritonProjection distInitSeven).lower tritonSingleStore =
      some (replaceSegments (distTileLangLaunch distInitSeven)
        (distTritonSeg distInitSeven)) := by
    rw [replaceSegments_distTriton]
    exact distTritonProjection_single distInitSeven
  refine distCrossFrontend_of_segmentAgree (sched := sched)
    (distTileLangProjection distInitSeven) (distTritonProjection distInitSeven)
    (distTileLangLaunch distInitSeven) (distTileLangSeg distInitSeven)
    (distTritonSeg distInitSeven)
    lp rq rfl (by simpa only [replaceSegments_distTileLang] using hRun) hComp ?_
  intro path c run a pc ready
  have hmem := distTileLangLaunch_ready_initial
    (by simpa only [replaceSegments_distTileLang] using run) ready
  rw [hmem]
  cases pc
  exact distPair_segmentAgrees_at_seven a

/-- Closed zero-premise distributed negative witness: at `singleInitial distInitZero`,
`tilelangCopy` (writing `0`) and `tritonSingleStore` (writing `7`) do NOT satisfy
`DistCrossFrontendEquiv`. -/
theorem tilelang_triton_dist_segmentAgree_negative :
    ¬ DistCrossFrontendEquiv (distTileLangProjection distInitZero)
      (distTritonProjection distInitZero)
      tilelangCopy tritonSingleStore (singleInitial distInitZero) := by
  rintro ⟨l₁, l₂, hl, hr, -, -, -, hequiv⟩
  have hL := distTileLangProjection_copy distInitZero
  have hR := distTritonProjection_single distInitZero
  rw [hL] at hl
  rw [hR] at hr
  cases hl
  cases hr
  exact distPair_not_equiv_at_zero hequiv

/-- Left-associated 3-lane rounded reduction frontend `((x₀ + x₁) + x₂)`. -/
def leftReduceFrontend : FrontendSemantics Unit where
  inputs _ := ["x"]
  outputs _ := ["y"]
  run _ R s := execR R (roundedReduceKernel leftTree3) s

/-- Right-associated 3-lane rounded reduction frontend `(x₀ + (x₁ + x₂))`. -/
def rightReduceFrontend : FrontendSemantics Unit where
  inputs _ := ["x"]
  outputs _ := ["y"]
  run _ R s := execR R (roundedReduceKernel rightTree3) s

def leftReduceProjection : Projection leftReduceFrontend where
  lower _ := some (roundedReduceKernel leftTree3)
  ports _ _ h := by cases h; exact ⟨rfl, rfl⟩
  adequate _ _ h := by cases h; intros; rfl

def rightReduceProjection : Projection rightReduceFrontend where
  lower _ := some (roundedReduceKernel rightTree3)
  ports _ _ h := by cases h; exact ⟨rfl, rfl⟩
  adequate _ _ h := by cases h; intros; rfl

private theorem reduceObs_eq :
    (fun (m : RegionName → Nat → MemCell) (i : Fin (leftReduceFrontend.outputs ()).length) (n : Nat) =>
        m ((leftReduceFrontend.outputs ()).get i) n) =
      (fun (m : RegionName → Nat → MemCell) (i : Fin 1) (n : Nat) =>
        m (["y"].get i) n) := by
  funext m i n
  fin_cases i
  rfl

/-- Positive under exact real arithmetic (`RoundingModel.triv`, no IEEE or
bitwise claim): the left- and right-associated projections satisfy frozen
`CrossFrontendEquiv` on every `BlockState` with no rule table (`CrossFrontendEquiv`
has no rule-table parameter; separation at this layer is per rounding model). -/
theorem reductionOrder_crossFrontend_triv_all (s : BlockState) :
    CrossFrontendEquiv leftReduceProjection rightReduceProjection () () .triv s :=
  ⟨roundedReduceKernel leftTree3, roundedReduceKernel rightTree3,
    rfl, rfl, rfl, rfl,
    ⟨_, execR_roundedReduceKernel .triv s leftTree3⟩,
    ⟨_, execR_roundedReduceKernel .triv s rightTree3⟩,
    by rw [reduceObs_eq]; exact reductionOrder_triv_gridEquiv s⟩

/-- Closed zero-premise positive witness under exact real arithmetic
(`RoundingModel.triv`, no IEEE or bitwise claim) at `halves3State`. -/
theorem reductionOrder_crossFrontend_triv :
    CrossFrontendEquiv leftReduceProjection rightReduceProjection () () .triv halves3State :=
  reductionOrder_crossFrontend_triv_all halves3State

/-- Acceptance negative witness at the operational `CrossFrontendEquiv` layer:
two projections differing only in reduction order (`((x₀ + x₁) + x₂)` vs
`(x₀ + (x₁ + x₂))`) are NOT related by frozen `CrossFrontendEquiv` under
`SixLanes.floorModel`—a non-associative stand-in that rounds the FP32 channel
down to the integer grid while keeping the real channel exact (not IEEE
fp32/bf16 rounding)—at `halves3State` (`x = (0, 1/2, 1/2)`). -/
theorem reductionOrder_crossFrontend_not_floor :
    ¬ CrossFrontendEquiv leftReduceProjection rightReduceProjection () ()
      SixLanes.floorModel halves3State := by
  rintro ⟨k, l, hl, hr, -, -, -, -, hequiv⟩
  cases hl
  cases hr
  rw [reduceObs_eq] at hequiv
  exact reductionOrder_floor_not_gridEquiv hequiv

/-- Direct universal-negation acceptance form at the `CrossFrontendEquiv` layer:
`leftReduceProjection` and `rightReduceProjection` are NOT `CrossFrontendEquiv`
across all rounding models `R` and block states `s` (witnessed by
`SixLanes.floorModel` at `halves3State`). -/
theorem reductionOrder_crossFrontend_not_universal :
    ¬ ∀ R s, CrossFrontendEquiv leftReduceProjection rightReduceProjection () () R s :=
  fun h => reductionOrder_crossFrontend_not_floor (h SixLanes.floorModel halves3State)

/-- Negative witness in the separate structural rule-table layer: under the
empty rule table `[]`, the terms `leftTerm3` / `rightTerm3` are not related by
`TermEq []` and the `KernelIO₁` specs `leftReduceIO` / `rightReduceIO` are not
related by `Spec.Equiv ... []`. (These objects live in the rule-table layer,
separate from `leftReduceProjection` / `rightReduceProjection`.) -/
theorem reductionOrder_not_related_without_R :
    ¬ TermEq ([] : Spec.Assumptions ComputeStmt) leftTerm3 rightTerm3 ∧
    ¬ Spec.Equiv leftReduceIO rightReduceIO [] :=
  ⟨reductionOrder_not_termEq_without_R, reductionOrder_not_specEquiv_without_R⟩

/-- Positive counterpart in the structural rule-table layer: given validated
evidence for `fp32_add_assoc` (`Spec.EvidenceValidated reportedRule.rule
reportedRule.evidence`, an explicit opaque hypothesis not displayed by
`#print_trust_assumptions`), `R = [reportedRule]` relates `leftTerm3` /
`rightTerm3` in `TermEq` and `leftReduceIO` / `rightReduceIO` in `Spec.Equiv`. -/
theorem reductionOrder_related_with_R
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    TermEq [reportedRule] leftTerm3 rightTerm3 ∧
    Spec.Equiv leftReduceIO rightReduceIO [reportedRule] :=
  ⟨reductionOrder_termEq_with_R evidence, reductionOrder_specEquiv_with_R evidence⟩

/-! ### 6. Axiom and trust-assumption audits -/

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
#axiomsClean tritonFrontend
#axiomsClean tritonProjection
#axiomsClean tileLangFrontend
#axiomsClean tileLangProjection
#axiomsClean triton_tilelang_sameAlg_all
#axiomsClean triton_tilelang_sameAlg_closed
#axiomsClean tilelang_triton_segmentAgree_all
#axiomsClean tilelang_triton_segmentAgree_closed
#axiomsClean distTritonFrontend
#axiomsClean distTritonProjection
#axiomsClean distTileLangFrontend
#axiomsClean distTileLangProjection
#axiomsClean triton_tilelang_dist_sameSegments
#axiomsClean tilelang_triton_dist_segmentAgree
#axiomsClean tilelang_triton_dist_segmentAgree_negative
#axiomsClean leftReduceFrontend
#axiomsClean rightReduceFrontend
#axiomsClean leftReduceProjection
#axiomsClean rightReduceProjection
#axiomsClean reductionOrder_crossFrontend_triv_all
#axiomsClean reductionOrder_crossFrontend_triv
#axiomsClean reductionOrder_crossFrontend_not_floor
#axiomsClean reductionOrder_crossFrontend_not_universal
#axiomsClean reductionOrder_not_related_without_R
#axiomsClean reductionOrder_related_with_R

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

/--
info: Trust assumptions used by triton_tilelang_sameAlg_all:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_tilelang_sameAlg_all

/--
info: Trust assumptions used by triton_tilelang_sameAlg_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_tilelang_sameAlg_closed

/--
info: Trust assumptions used by tilelang_triton_segmentAgree_all:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_segmentAgree_all

/--
info: Trust assumptions used by tilelang_triton_segmentAgree_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_segmentAgree_closed

/--
info: Trust assumptions used by triton_tilelang_dist_sameSegments:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_tilelang_dist_sameSegments

/--
info: Trust assumptions used by tilelang_triton_dist_segmentAgree:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_dist_segmentAgree

/--
info: Trust assumptions used by tilelang_triton_dist_segmentAgree_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelang_triton_dist_segmentAgree_negative

/--
info: Trust assumptions used by reductionOrder_crossFrontend_triv_all:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_triv_all

/--
info: Trust assumptions used by reductionOrder_crossFrontend_triv:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_triv

/--
info: Trust assumptions used by reductionOrder_crossFrontend_not_floor:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_not_floor

/--
info: Trust assumptions used by reductionOrder_crossFrontend_not_universal:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_crossFrontend_not_universal

/--
info: Trust assumptions used by reductionOrder_not_related_without_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_not_related_without_R

/--
info: Trust assumptions used by reductionOrder_related_with_R:
  none
-/
#guard_msgs in
#print_trust_assumptions reductionOrder_related_with_R

end
end VeriTile.Equiv.CrossFrontend
