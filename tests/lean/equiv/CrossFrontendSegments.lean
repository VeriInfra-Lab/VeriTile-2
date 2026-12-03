import VeriTile.Staging.Equiv.CrossFrontendSegments
import VeriTile.Meta.StatementAudit

/-! Positive and negative Lean clients for #975 Item V-1 (#805): segment-level
cross-frontend comparison under both `CrossFrontendEquiv` (`GridEquiv.segment_congr`)
and `DistCrossFrontendEquiv` (`DistEquiv.segment_congr`), witnessing that neither
congruence collapses to syntactic equality or vacuous empty-output equivalence. -/
namespace VeriTile.Tests.CrossFrontendSegments
open Equiv Triton Dist
noncomputable section

private def put (buf : RegionName) (n : Nat) : Stmt :=
  .store .nat [] (.region buf (.constNat 0)) (.constNat n) .none

private def baseKernel : AlgKernel := ⟨[], ["out"], []⟩
private def state (n : Nat) : BlockState :=
  { (default : BlockState) with mem := fun _ _ => .of .nat n }

private theorem runPut (R : RoundingModel) (buf : RegionName) (n : Nat) (s : BlockState) :
    stepStmtsR R [put buf n] s = some (s.writeMemTyped .nat buf 0 n) := by
  simp [put, stepStmtsR, stepStmtR, evalOpR, BlockState.writeMemTypedR]

private theorem unchanged (s : BlockState) (buf : RegionName) (n : Nat)
    (h : s.mem buf 0 = .of .nat n) :
    s.writeMemTyped .nat buf 0 n = s := by
  have cell : (fun r i => if r = buf ∧ i = 0 then MemCell.of .nat n else s.mem r i) = s.mem := by
    funext r i
    split_ifs with hi
    · obtain ⟨rfl, rfl⟩ := hi
      exact h.symm
    · rfl
  change { s with mem := _ } = s
  rw [cell]

/-! ### 1. Single-block `CrossFrontendEquiv` via `crossFrontend_of_segmentAgree` -/

private def kernelRedundant : AlgKernel :=
  splice baseKernel [put "out" 7] [put "out" 7] [put "seen" 1]

private def kernelTrimmed : AlgKernel :=
  splice baseKernel [put "out" 7] [] [put "seen" 1]

private def kernelNoInitStore : AlgKernel :=
  splice baseKernel [] [put "out" 7] [put "seen" 1]

private def kernelNoInitEmpty : AlgKernel :=
  splice baseKernel [] [] [put "seen" 1]

/-- Source frontend A: parameterized by whether the initializing prefix is present. -/
private def langA : FrontendSemantics Bool where
  inputs _ := []
  outputs _ := ["out"]
  run hasInit R s := execR R (if hasInit then kernelRedundant else kernelNoInitStore) s

/-- Source frontend B: an independent language lowering to the trimmed segment. -/
private def langB : FrontendSemantics Bool where
  inputs _ := []
  outputs _ := ["out"]
  run hasInit R s := execR R (if hasInit then kernelTrimmed else kernelNoInitEmpty) s

private def projA : Projection langA where
  lower hasInit := some (if hasInit then kernelRedundant else kernelNoInitStore)
  ports b _ h := by cases b <;> cases h <;> exact ⟨rfl, rfl⟩
  adequate b _ h := by cases b <;> cases h <;> intros <;> rfl

private def projB : Projection langB where
  lower hasInit := some (if hasInit then kernelTrimmed else kernelNoInitEmpty)
  ports b _ h := by cases b <;> cases h <;> exact ⟨rfl, rfl⟩
  adequate b _ h := by cases b <;> cases h <;> intros <;> rfl

private theorem runKernelRedundant (R : RoundingModel) (s : BlockState) :
    ∃ f, execR R kernelRedundant s = some f := by
  refine ⟨((s.writeMemTyped .nat "out" 0 7).writeMemTyped .nat "out" 0 7).writeMemTyped .nat "seen" 0 1, ?_⟩
  simp [kernelRedundant, splice, baseKernel, put, execR, stepStmtsR, stepStmtR, evalOpR,
    BlockState.writeMemTypedR]

/-- Positive example (grid/sequential): two distinct frontends lowering to
distinct `AlgKernel`s (`kernelRedundant ≠ kernelTrimmed`) satisfy
`CrossFrontendEquiv` via `crossFrontend_of_segmentAgree` on every rounding model
and initial state. -/
theorem grid_crossFrontend_positive (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv projA projB true true R s := by
  obtain ⟨f, hrun⟩ := runKernelRedundant R s
  apply crossFrontend_of_segmentAgree projA projB baseKernel [put "out" 7] [put "out" 7] [] [put "seen" 1]
    rfl rfl hrun
  intro t hbefore
  rw [runPut] at hbefore
  cases hbefore
  rw [runPut, unchanged _ "out" 7 (by simp [BlockState.writeMemTyped])]
  simp [stepStmtsR]

/-- Non-vacuity: the two lowered `AlgKernel`s are distinct, and their middle
segments genuinely disagree on an arbitrary state (`state 0`). -/
theorem grid_segments_distinct :
    kernelRedundant ≠ kernelTrimmed ∧
    stepStmtsR .triv [put "out" 7] (state 0) ≠ stepStmtsR .triv [] (state 0) := by
  constructor
  · intro h
    have hlen := congrArg (fun k : AlgKernel => k.body.length) h
    simp [kernelRedundant, kernelTrimmed, splice, baseKernel] at hlen
  · intro heq
    rw [runPut] at heq
    simp [stepStmtsR] at heq
    have obs := congrArg (fun t : BlockState => (t.mem "out" 0).readAs .nat) heq
    simp [BlockState.writeMemTyped, state] at obs

/-- Negative example (grid/sequential): without the initializing prefix, the
exact same two segments do not satisfy `CrossFrontendEquiv` on `state 0`, even
though both frontends succeed and share identical ports. -/
theorem grid_crossFrontend_negative :
    ¬ CrossFrontendEquiv projA projB false false .triv (state 0) := by
  rintro ⟨k, l, hl, hr, -, -, -, -, hequiv⟩
  cases hl
  cases hr
  have hR : execR .triv kernelNoInitStore (state 0) =
      some (((state 0).writeMemTyped .nat "out" 0 7).writeMemTyped .nat "seen" 0 1) := by
    simp [kernelNoInitStore, splice, baseKernel, put, execR, stepStmtsR, stepStmtR, evalOpR,
      BlockState.writeMemTypedR]
  have hE : execR .triv kernelNoInitEmpty (state 0) =
      some ((state 0).writeMemTyped .nat "seen" 0 1) := by
    simp [kernelNoInitEmpty, splice, baseKernel, put, execR, stepStmtsR, stepStmtR, evalOpR,
      BlockState.writeMemTypedR]
  have hOutL : GridOutput .triv kernelNoInitStore .single (state 0)
      (fun m (i : Fin 1) n => m ((langA.outputs false).get i) n)
      (fun (i : Fin 1) n => (((state 0).writeMemTyped .nat "out" 0 7).writeMemTyped .nat "seen" 0 1).mem
        ((langA.outputs false).get i) n) :=
    ⟨.single, _, hR, rfl⟩
  obtain ⟨ord, final, hRunE, hObs⟩ := (hequiv _).mp hOutL
  cases ord
  change execR .triv kernelNoInitEmpty (state 0) = some final at hRunE
  rw [hE] at hRunE
  cases hRunE
  have hCell := congrArg (fun f : Fin 1 → Nat → MemCell => (f ⟨0, by decide⟩ 0).readAs .nat) hObs
  simp [langA, BlockState.writeMemTyped, state] at hCell

/-! ### 2. Distributed `DistCrossFrontendEquiv` via `distCrossFrontend_of_segmentAgree` -/

private def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

private def actor : Agent := .cta ⟨0, []⟩
private def outAddr : Addr := ⟨.global 0, "out", 0⟩
private def emptyK : AlgKernel := ⟨[], ["out"], []⟩
private def storeK : AlgKernel := ⟨[], ["out"], [put "out" 7]⟩

private def launchLeft (n : Nat) : Launch Unit := singleLaunch writes .triv emptyK (state n)
private def launchRight (n : Nat) : Launch Unit := singleLaunch writes .triv storeK (state n)

private def segLeft (n : Nat) : Agent → Unit → Segment :=
  fun a => ((launchLeft n).program a).segment

private def segRight (n : Nat) : Agent → Unit → Segment :=
  fun a => ((launchRight n).program a).segment

private theorem replace_left_eq (n : Nat) :
    replaceSegments (launchLeft n) (segLeft n) = launchLeft n := rfl

private theorem replace_right_eq (n : Nat) :
    replaceSegments (launchLeft n) (segRight n) = launchRight n := rfl

private def distLangA : DistFrontendSemantics Nat where
  outputs _ := [outAddr]
  complete n s mem :=
    ∃ sched final, Run (launchLeft n) ((launchLeft n).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

private def distLangB : DistFrontendSemantics Nat where
  outputs _ := [outAddr]
  complete n s mem :=
    ∃ sched final, Run (launchRight n) ((launchRight n).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

private def distProjA : DistSegmentProjection (P := Unit) distLangA where
  lower n := some (launchLeft n)
  adequate _ _ h := by cases h; intros; exact Iff.rfl

private def distProjB : DistSegmentProjection (P := Unit) distLangB where
  lower n := some (launchRight n)
  adequate _ _ h := by cases h; intros; exact Iff.rfl

private theorem runEmptyK (s : BlockState) :
    execR .triv emptyK s = some s := by
  simp [emptyK, execR, stepStmtsR]

private theorem runStoreK (s : BlockState) :
    execR .triv storeK s = some (s.writeMemTyped .nat "out" 0 7) :=
  runPut .triv "out" 7 s

private theorem halted {l : Launch P} (run : Run l c cs f)
    (stop : ∀ a, c.pc a = none) (empty : c.pending = []) : f = c := by
  cases run with
  | nil => rfl
  | cons st _ =>
    cases st with
    | segment atPC _ _ _ _ => simp [stop] at atPC
    | fire atPC _ _ => simp [stop] at atPC
    | deliver pending _ _ _ _ _ _ => simp [empty] at pending

private theorem ready_initial {s : DistState}
    (run : Run (launchLeft n) ((launchLeft n).initial s) cs c)
    (ready : c.pc a = some (.ready pc)) : c.mem = s := by
  cases run with
  | nil => rfl
  | cons first rest =>
    cases first with
    | @segment b pc seg mem atPC code owner access success =>
      have eq : b = actor := by
        simpa [Launch.initial, launchLeft, singleLaunch, actor] using atPC
      clear owner
      subst b
      have stop : ∀ a, (Function.update ((launchLeft n).initial s).pc actor
          (((launchLeft n).program actor).next pc ((launchLeft n).initial s).mem).cursor) a = none := by
        intro a
        by_cases h : a = actor
        · subst a; simp [launchLeft, singleLaunch, Next.cursor]
        · change a ≠ .cta ⟨0, []⟩ at h
          simp [Function.update, h, launchLeft, singleLaunch, Launch.initial, actor]
      rw [halted rest stop rfl] at ready
      cases (stop a).symm.trans ready
    | fire atPC _ _ => simp [launchLeft, singleLaunch, Launch.initial] at atPC
    | deliver pending _ _ _ _ _ _ => simp [Launch.initial] at pending

private theorem launchLeft_completes (n : Nat) :
    ∃ sched final, Run (launchLeft n) ((launchLeft n).initial (singleInitial (state n)))
      sched final ∧ Complete final := by
  have hOut : CompleteOutput (launchLeft n) (singleInitial (state n))
      (fun cells => rankZeroMemory cells "out" 0) (.of .nat n) :=
    (oneActorOutputs writes (runEmptyK (state n)) (fun m => m "out" 0)).mpr rfl
  obtain ⟨sched, final, hRun, hComp, -⟩ := hOut
  exact ⟨sched, final, hRun, hComp⟩

/-- Positive example (distributed): two distinct distributed frontends lowering
to distinct launches (`launchLeft 7 ≠ launchRight 7`) with distinct segments
(`segLeft 7 ≠ segRight 7`) satisfy `DistCrossFrontendEquiv` on initial state 7
via `distCrossFrontend_of_segmentAgree`. -/
theorem dist_crossFrontend_positive :
    DistCrossFrontendEquiv distProjA distProjB 7 7 (singleInitial (state 7)) := by
  obtain ⟨sched, final, hRun, hComp⟩ := launchLeft_completes 7
  have lp : distProjA.lower 7 = some (replaceSegments (launchLeft 7) (segLeft 7)) := by
    rw [replace_left_eq]; rfl
  have rq : distProjB.lower 7 = some (replaceSegments (launchLeft 7) (segRight 7)) := by
    rw [replace_right_eq]; rfl
  refine distCrossFrontend_of_segmentAgree (sched := sched) distProjA distProjB (launchLeft 7)
    (segLeft 7) (segRight 7) lp rq rfl ?_ hComp ?_
  · simpa only [replace_left_eq] using hRun
  · intro path c run a pc ready
    have hmem := ready_initial (by simpa only [replace_left_eq] using run) ready
    rw [hmem]
    refine ⟨rfl, rfl, rfl, ?_⟩
    change (execR .triv emptyK _).map _ = (execR .triv storeK _).map _
    rw [runEmptyK, runStoreK, unchanged _ "out" 7 rfl]

/-- Non-vacuity (distributed): the segment maps and launches are genuinely
distinct (they disagree away from initial state 7). -/
theorem dist_segments_distinct :
    segLeft 7 actor () ≠ segRight 7 actor () ∧ launchLeft 7 ≠ launchRight 7 := by
  have hseg : segLeft 7 actor () ≠ segRight 7 actor () := by
    intro eq
    have h := congrArg (fun seg : Segment =>
      (seg.run (singleInitial (state 0))).bind (fun f => (f.cell outAddr).readAs .nat)) eq
    change ((execR .triv emptyK _).map _).bind _ =
      ((execR .triv storeK _).map _).bind _ at h
    rw [runEmptyK, runStoreK] at h
    simp [outAddr, singleInitial, rankZeroMemory, BlockState.writeMemTyped, state] at h
  exact ⟨hseg, fun hl => hseg (congrArg (fun l : Launch Unit => (l.program actor).segment ()) hl)⟩

/-- Negative example (distributed): on initial state 0, the same two distributed
frontends do not satisfy `DistCrossFrontendEquiv` (left writes 0, right writes 7). -/
theorem dist_crossFrontend_negative :
    ¬ DistCrossFrontendEquiv distProjA distProjB 0 0 (singleInitial (state 0)) := by
  rintro ⟨l₁, l₂, hl, hr, -, -, -, hequiv⟩
  cases hl
  cases hr
  have hObsEq :
      (fun mem (i : Fin (distLangA.outputs 0).length) => mem ((distLangA.outputs 0).get i)) =
      (fun cells (_ : Fin 1) => rankZeroMemory cells "out" 0) := by
    funext mem i
    fin_cases i
    rfl
  rw [hObsEq] at hequiv
  have hOutL : CompleteOutput (launchLeft 0) (singleInitial (state 0))
      (fun cells (_ : Fin 1) => rankZeroMemory cells "out" 0)
      (fun _ => .of .nat 0) :=
    (oneActorOutputs writes (runEmptyK (state 0)) (fun m (_ : Fin 1) => m "out" 0)).mpr rfl
  have hOutR := (hequiv _).mp hOutL
  have hEq := (oneActorOutputs writes (runStoreK (state 0))
    (fun m (_ : Fin 1) => m "out" 0)).mp hOutR
  have hCell := congrArg (fun f : Fin 1 → MemCell => (f ⟨0, by decide⟩).readAs .nat) hEq
  change (some 7 : Option Nat) = some 0 at hCell
  contradiction

/-- Negative example (completeness non-vacuity): a distributed source with no
complete run cannot satisfy `DistCrossFrontendEquiv`, even with itself and the
same segments. -/
private def stuckDistLang : DistFrontendSemantics Unit where
  outputs _ := [outAddr]
  complete _ _ _ := False

private def stuckLaunch : Launch Unit :=
  replaceSegments (launchLeft 0) fun a _ =>
    { agent := a, reads := fun _ => ∅, writes := fun _ => ∅, run := fun _ => none }

private theorem stuckLaunch_no_complete (s : DistState) :
    ¬ ∃ sched final, Run stuckLaunch (stuckLaunch.initial s) sched final ∧ Complete final := by
  rintro ⟨sched, final, hRun, hComp⟩
  cases hRun with
  | nil =>
    have hpc := hComp.1 actor
    simp [stuckLaunch, replaceSegments, launchLeft, singleLaunch, Launch.initial, actor] at hpc
  | cons st _ =>
    cases st with
    | segment atPC code _ _ success =>
      cases code
      simp [stuckLaunch, replaceSegments] at success
    | fire atPC _ _ =>
      simp [stuckLaunch, replaceSegments, launchLeft, singleLaunch, Launch.initial] at atPC
    | deliver pending _ _ _ _ _ _ =>
      simp [Launch.initial] at pending

private def stuckProj : DistSegmentProjection (P := Unit) stuckDistLang where
  lower _ := some stuckLaunch
  adequate _ _ h s mem := by
    cases h
    constructor
    · rintro ⟨sched, final, hRun, hComp, -⟩
      exact stuckLaunch_no_complete s ⟨sched, final, hRun, hComp⟩
    · intro hf; exact False.elim hf

theorem dist_crossFrontend_rejects_stuck (s : DistState) :
    ¬ DistCrossFrontendEquiv stuckProj stuckProj () () s := by
  rintro ⟨_, _, _, _, _, ⟨_, hComp⟩, _, _⟩
  exact hComp

#axiomsClean grid_crossFrontend_positive
#axiomsClean grid_segments_distinct
#axiomsClean grid_crossFrontend_negative
#axiomsClean dist_crossFrontend_positive
#axiomsClean dist_segments_distinct
#axiomsClean dist_crossFrontend_negative
#axiomsClean dist_crossFrontend_rejects_stuck

end
end VeriTile.Tests.CrossFrontendSegments
