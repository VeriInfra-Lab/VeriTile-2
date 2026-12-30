import VeriTile.TileLang.Scale.LocalNormalCopy
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Positive witnesses, negative controls, multi-step `Cursor`/`Nested` execution
and frame witnesses, and axiom/trust audits for `VeriTile.TileLang.Scale.LocalNormalCopy`:

- **Positive witnesses**:
  1. `global -> global` with `dst_pe=-1` and with `src_pe=-1, dst_pe=-1` on `.thread` (2 threads):
     exact equivalence with plain `T.copy(src[0:8], dst[0:8])` and `Ops.threadCopyBuilder`,
     disjoint writes across threads (`Ops.threadCopy_writes_disjoint`), and whole-CTA composition
     (`Ops.threadCopy_all`).
  2. `global -> global` with `dst_pe=-1` on `.cta` via `libraryWithLocalNormalCopy`.
  3. `shared -> shared` with `dst_pe=-1` on `.thread` (2 threads), with disjoint writes proved.
  4. `global -> local` and `shared -> local` (scope `local` / `T.alloc_local`, non-singleton
     squeezed extents; `dst` in `.local cta 0`) with `dst_pe=-1` and plain `T.copy` on `.thread`,
     executing `localDstCopyContract` with exact cell readback and frame preservation, plus
     foreign-thread precondition refusal.
  5. Multi-step `cursorProgram`, `Nested.program`, and `threadLaunchWithLocalNormalCopy` execution
     witnesses (`T.copy(..., dst_pe=-1)` followed by `T.copy(..., src_pe=-1, dst_pe=-1)` and
     `T.sync_threads()`) with `FootprintSound`, `program_frame`, and exact post-state cell values.
- **Negative controls (exact refusal strings)**:
  1. Remote/symbolic PEs (`dst_pe=peer_rank`, `src_pe=1`, `dst_pe=0`, both remote) ->
     `remotePeRefusal`, and `siteWithLocalNormalCopy = true` (disjoint from `LocalNormalCopy`).
  2. `global -> shared` with `dst_pe=-1` (`T.copy(src[0:8], sh_dst[0:8], dst_pe=-1)`) ->
     `Ops.threadCopyRefusal` on thread builder and `ctaLocalNormalCopyRefusal` on CTA builder,
     plus `cursorProgram` segment refusal.
  3. `shared -> global` with `dst_pe=-1` -> `Ops.threadCopyRefusal` on thread builder and
     `ctaLocalNormalCopyRefusal` on CTA builder.
  4. `-> .fragment` -> `Ops.threadCopyFragmentRefusal`; `.fragment -> .local` ->
     `threadLocalFragmentSrcRefusal`.
  5. `.local -> .global` and `.local -> .shared` -> `threadLocalToSharedGlobalRefusal`.
  6. Non-`kNormal` hints (`prefer_instruction="tma"`, `prefer_instruction="cp_async"`,
     `loop_layout=...`, `annotations=...`, `dst_block=...`, `coalesced_width=4`) ->
     `nonNormalHintRefusal` (with `prefer_instruction="sync"` positive control).
  7. `local.var` (`T.alloc_var`, and any one-element `.local` destination, shapes `[1]` and `[]`)
     -> `threadLocalSingletonDstRefusal` AND `localDstCopyAdmits ... = false`. -/

namespace VeriTile.Tests.TileScaleLocalNormalCopy
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.LocalNormalCopy
open VeriTile.Triton (MemCell RoundingModel)

private def cta0 : Cta := ⟨0, [0]⟩
private def thread0 : Agent := .thread cta0 0 0
private def thread1 : Agent := .thread cta0 0 1
private def ctaAgent : Agent := .cta cta0

private def workerCta : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [],
     cta := cta0 }, none⟩

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [],
     cta := cta0 }, some (0, 0)⟩

private def worker1 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [],
     cta := cta0 }, some (0, 1)⟩

private def scaleArgs (tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 2
  cta := cta0
  grid := [1]
  threads := [2, 1, 1]
  threadCoord := [tx, 0, 0]
  support := Ops.supportConservative

private def gSrcReg : Expr.Region :=
  ⟨⟨.global 0, ⟨"src"⟩, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩

private def gTmpReg : Expr.Region :=
  ⟨⟨.global 0, ⟨"tmp"⟩, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩

private def gDstReg : Expr.Region :=
  ⟨⟨.global 0, ⟨"dst"⟩, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩

private def shSrcReg : Expr.Region :=
  ⟨⟨.shared cta0, ⟨"sh_src"⟩, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩

private def shDstReg : Expr.Region :=
  ⟨⟨.shared cta0, ⟨"sh_dst"⟩, 0⟩, Expr.denseAxes [8], .int, Bool.false⟩

private def locSrcReg : Expr.Region :=
  ⟨⟨.local cta0 0, ⟨"loc_src"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def locDstReg : Expr.Region :=
  ⟨⟨.local cta0 0, ⟨"loc_dst"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def fragSrcReg : Expr.Region :=
  ⟨⟨.fragment cta0, ⟨"frag_src"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def fragDstReg : Expr.Region :=
  ⟨⟨.fragment cta0, ⟨"frag_dst"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def gSrc1 : Expr.Region :=
  ⟨⟨.global 0, ⟨"src1"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def gSrc0 : Expr.Region :=
  ⟨⟨.global 0, ⟨"src0"⟩, 0⟩, Expr.denseAxes [], .int, Bool.false⟩

private def locVar1 : Expr.Region :=
  ⟨⟨.local cta0 0, ⟨"var0"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def locVar0 : Expr.Region :=
  ⟨⟨.local cta0 0, ⟨"var0_scalar"⟩, 0⟩, Expr.denseAxes [], .int, Bool.false⟩

private def otherAddr : Addr := ⟨.global 0, ⟨"untouched"⟩, 0⟩

private def baseNames : List (Name × Expr.Scalar) :=
  [(`src, .region gSrcReg),
   (`tmp, .region gTmpReg),
   (`dst, .region gDstReg),
   (`sh_src, .region shSrcReg),
   (`sh_dst, .region shDstReg),
   (`loc_src, .region locSrcReg),
   (`loc_dst, .region locDstReg),
   (`frag_src, .region fragSrcReg),
   (`frag_dst, .region fragDstReg),
   (`src1, .region gSrc1),
   (`src0, .region gSrc0),
   (`var0, .region locVar1),
   (`var0_scalar, .region locVar0),
   (`peer_rank, .integer 1),
   (SyncCut.threadsName, .integer 2),
   (SyncCut.phaseName, .integer 0)]

private def thread0ScopedNames : List (Name × Expr.Scalar) :=
  [(`src, .region gSrcReg),
   (`tmp, .region gTmpReg),
   (`dst, .region gDstReg),
   (`sh_src, .region shSrcReg),
   (`sh_dst, .region shDstReg),
   (`loc_dst, .region locDstReg),
   (SyncCut.threadsName, .integer 2),
   (SyncCut.phaseName, .integer 0)]

private def plan2 : Ops.FillPlan := fun _ => (0, 2, 1)

private noncomputable def threadLib : Ops.Library :=
  threadLibraryWithLocalNormalCopy .tileScale Ops.supportConservative .triv plan2

private noncomputable def ctaLib : Ops.Library :=
  libraryWithLocalNormalCopy .tileScale Ops.supportConservative .triv

private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def slice08 (n : Name) : Value :=
  .index n [.slice (some (.integer 0)) (some (.integer 8))]

private def slice04 (n : Name) : Value :=
  .index n [.slice (some (.integer 0)) (some (.integer 4))]

private def negOne : Value := .neg (.integer 1)

private def copyStmt (src dst : Value) (extra : List Argument := []) : Statement :=
  .invoke `T.copy (.pos src :: .pos dst :: extra)

private def mkFrame (σ : DistState := .single default)
    (names : List (Name × Expr.Scalar) := baseNames) : Expr.Frame :=
  ⟨σ, names, [], none⟩

private def gSrc4 : Expr.Region :=
  ⟨⟨.global 0, ⟨"src"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def shSrc4 : Expr.Region :=
  ⟨⟨.shared cta0, ⟨"sh_src"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def gDst4 : Expr.Region :=
  ⟨⟨.global 0, ⟨"dst"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def shDst4 : Expr.Region :=
  ⟨⟨.shared cta0, ⟨"sh_dst"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

/-! ## Positive witnesses -/

/-- P1a: `global -> global` on `.thread` with `dst_pe=-1` and with `src_pe=-1, dst_pe=-1` yield
the exact same `threadCopyContract` as plain `T.copy(src[0:8], dst[0:8])` and agree with
`Ops.threadCopyBuilder`. -/
theorem pos_global_global_thread_equiv (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe negOne]) thread0 threadLib =
      .ok (Ops.threadCopyContract .triv thread0 gSrcReg gDstReg 0 2 1) ∧
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `src_pe negOne, .keyword `dst_pe negOne])
        thread0 threadLib =
      .ok (Ops.threadCopyContract .triv thread0 gSrcReg gDstReg 0 2 1) ∧
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst)) thread0 threadLib =
      contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst)) thread0
        (Ops.threadLibraryAt .tileScale Ops.supportConservative .triv plan2) := by
  simp only [contractFor, hf]
  exact ⟨rfl, rfl, rfl⟩

/-- P1b: `global -> global` copy admits on 2 threads, with pairwise disjoint writes proved via
`Ops.threadCopy_writes_disjoint` and whole-CTA equivalence via `Ops.threadCopy_all`. -/
theorem pos_global_global_two_threads_disjoint_and_all (σ : DistState) :
    (∀ p, p ∈ (Ops.copyShare gDstReg 0 2 1 0).map (fun j => gDstReg.addrAt (Expr.expand gDstReg.extents j)) →
          p ∈ (Ops.copyShare gDstReg 0 2 1 1).map (fun j => gDstReg.addrAt (Expr.expand gDstReg.extents j)) →
          False) ∧
    ([thread0, thread1].foldlM (fun s a => (Ops.threadCopyContract .triv a gSrcReg gDstReg 0 2 1).run s) σ =
      (Ops.copyContract .triv ctaAgent gSrcReg gDstReg).run σ) := by
  have hadm0 : Ops.copyAdmits thread0 gSrcReg gDstReg = Bool.true := by decide
  have hadm1 : Ops.copyAdmits thread1 gSrcReg gDstReg = Bool.true := by decide
  have hadmC : Ops.copyAdmits ctaAgent gSrcReg gDstReg = Bool.true := by decide
  refine ⟨fun p hp0 hp1 => Ops.threadCopy_writes_disjoint hadm0 (by decide) hp0 hp1, ?_⟩
  refine Ops.threadCopy_all (by decide) [thread0, thread1] ?_ ?_ hadmC σ
  · intro a ha
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · exact ⟨hadm0, rfl, rfl⟩
    · exact ⟨hadm1, rfl, rfl⟩
  · intro t hlo hhi
    have h01 : t = 0 ∨ t = 1 := by omega
    rcases h01 with rfl | rfl
    · exact ⟨thread0, by simp, rfl⟩
    · exact ⟨thread1, by simp, rfl⟩

/-- P2: `global -> global` on `.cta` with `dst_pe=-1` yields `Ops.copyContract` and agrees with
plain `T.copy(src[0:8], dst[0:8])` under `Ops.libraryAt`. -/
theorem pos_global_global_cta_equiv (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor workerCta.toContext f
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe negOne]) ctaAgent ctaLib =
      .ok (Ops.copyContract .triv ctaAgent gSrcReg gDstReg) ∧
    contractFor workerCta.toContext f
        (copyStmt (slice08 `src) (slice08 `dst)) ctaAgent ctaLib =
      contractFor workerCta.toContext f
        (copyStmt (slice08 `src) (slice08 `dst)) ctaAgent
        (Ops.libraryAt .tileScale Ops.supportConservative .triv) := by
  simp only [contractFor, hf]
  exact ⟨rfl, rfl⟩

/-- P3: `shared -> shared` on `.thread` with `dst_pe=-1` yields `Ops.threadCopyContract` and has
disjoint writes across threads 0 and 1. -/
theorem pos_shared_shared_thread_disjoint (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor worker0.toContext f
        (copyStmt (slice08 `sh_src) (slice08 `sh_dst) [.keyword `dst_pe negOne]) thread0 threadLib =
      .ok (Ops.threadCopyContract .triv thread0 shSrcReg shDstReg 0 2 1) ∧
    contractFor worker1.toContext f
        (copyStmt (slice08 `sh_src) (slice08 `sh_dst) [.keyword `dst_pe negOne]) thread1 threadLib =
      .ok (Ops.threadCopyContract .triv thread1 shSrcReg shDstReg 0 2 1) ∧
    (∀ p, p ∈ (Ops.copyShare shDstReg 0 2 1 0).map (fun j => shDstReg.addrAt (Expr.expand shDstReg.extents j)) →
          p ∈ (Ops.copyShare shDstReg 0 2 1 1).map (fun j => shDstReg.addrAt (Expr.expand shDstReg.extents j)) →
          False) := by
  have hadm : Ops.copyAdmits thread0 shSrcReg shDstReg = Bool.true := by decide
  refine ⟨by simp only [contractFor, hf]; rfl, by simp only [contractFor, hf]; rfl,
    fun p hp0 hp1 => Ops.threadCopy_writes_disjoint hadm (by decide) hp0 hp1⟩

/-- P4a: `global -> local` and `shared -> local` on `.thread` (`dst` in `.local cta0 0`) with
`dst_pe=-1` and plain `T.copy` build `localDstCopyContract`, copy every element, preserve
outside cells, and reject a foreign thread's execution precondition. -/
theorem pos_global_and_shared_to_local_thread (f : Expr.Frame) (hf : f.names = baseNames)
    (σ : DistState) :
    contractFor worker0.toContext f
        (copyStmt (slice04 `src) (slice04 `loc_dst) [.keyword `dst_pe negOne]) thread0 threadLib =
      .ok (localDstCopyContract .triv thread0 gSrc4 locDstReg) ∧
    contractFor worker0.toContext f
        (copyStmt (slice04 `src) (slice04 `loc_dst)) thread0 threadLib =
      .ok (localDstCopyContract .triv thread0 gSrc4 locDstReg) ∧
    contractFor worker0.toContext f
        (copyStmt (slice04 `sh_src) (slice04 `loc_dst) [.keyword `dst_pe negOne]) thread0 threadLib =
      .ok (localDstCopyContract .triv thread0 shSrc4 locDstReg) ∧
    (∃ σ', (localDstCopyContract .triv thread0 gSrc4 locDstReg).run σ = some σ' ∧
      (∀ i < 4, σ'.cell (locDstReg.addrAt [i]) = σ.cell (gSrc4.addrAt [i])) ∧
      σ'.cell otherAddr = σ.cell otherAddr) ∧
    (localDstCopyContract .triv thread1 gSrc4 locDstReg).run σ = none := by
  have hadm : localDstCopyAdmits thread0 gSrc4 locDstReg = Bool.true := by decide
  have hrun := Ops.Contract.run_eq_some_of_pre (σ := σ)
    (localDstCopyContract .triv thread0 gSrc4 locDstReg) hadm
  have hfor : localDstCopyAdmits thread1 gSrc4 locDstReg = Bool.false :=
    localDstCopyAdmits_foreign_thread_false rfl (Or.inr (by decide))
  refine ⟨by simp only [contractFor, hf]; rfl, by simp only [contractFor, hf]; rfl,
    by simp only [contractFor, hf]; rfl, ⟨_, hrun, fun i hi => ?_, ?_⟩, ?_⟩
  · have hr := localDstCopyContract_read_at hrun rfl (idx := [i]) (by simp [locDstReg, Expr.Region.extents, Expr.denseAxes, Expr.inBounds, hi])
    simpa [Ops.copyCell, Ops.floatDType?, gSrc4, locDstReg] using hr
  · refine localDstCopyContract_frame hrun fun hm => ?_
    obtain ⟨idx, _, heq⟩ := List.mem_map.1 (Expr.mem_cells.1 hm)
    simp [Expr.Region.addrAt, locDstReg, otherAddr] at heq
  · exact Ops.Contract.run_eq_none_of_not_pre _ (by simp [localDstCopyContract, Ops.Contract.update, hfor])

/-- P4b: `prefer_instruction = "sync"` is admitted on `global -> global`. -/
theorem pos_prefer_instruction_sync_admitted :
    let c : TileOpCall :=
      ⟨`T.copy, [(`src, some (slice08 `src)), (`dst, some (slice08 `dst)),
        (`prefer_instruction, some (.string "sync")), (`dst_pe, some negOne)]⟩
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames c =
      .ok (Ops.threadCopyContract .triv thread0 gSrcReg gDstReg 0 2 1) := rfl

/-! ## Multi-step `cursorProgram`, `Nested.program`, and `threadLaunchWithLocalNormalCopy` witnesses -/

private def multiStepBody : List Statement :=
  [copyStmt (slice08 `src) (slice08 `tmp) [.keyword `dst_pe negOne],
   copyStmt (slice08 `tmp) (slice08 `dst) [.keyword `src_pe negOne, .keyword `dst_pe negOne],
   .invoke `T.sync_threads []]

private def multiStepCursor : Cursor :=
  Cursor.start (mkFrame (.single default) thread0ScopedNames) multiStepBody []

private theorem thread0Scoped : Expr.Scoped thread0 thread0ScopedNames := by
  intro n r hm
  simp only [thread0ScopedNames, List.mem_cons, List.not_mem_nil, Prod.mk.injEq,
    Expr.Scalar.region.injEq, reduceCtorEq, and_false, or_false] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  all_goals
    rw [ViewName.visible_iff_accessible]
    simp [gSrcReg, gTmpReg, gDstReg, shSrcReg, shDstReg, locDstReg, Accessible, Agent.within,
      Agent.cta?, thread0]

/-- P5a: Multi-step execution through `cursorProgram` directly on un-normalized
`T.copy(..., dst_pe=-1)` + `T.copy(..., src_pe=-1, dst_pe=-1)` followed by `T.sync_threads()`:
- `FootprintSound` holds on the segment;
- the segment succeeds on any `σ`, writes thread 0's share (`0, 2, 4, 6`) from `src` through `tmp`
  into `dst`, preserves `otherAddr` via `cursorProgram_frame`, and stops at `T.sync_threads()`
  emitting the block-barrier arrival event. -/
theorem pos_cursorProgram_multistep_witness (σ : DistState) :
    ((cursorProgram worker0 emptyLayout threadLib).segment (.ok multiStepCursor)).FootprintSound ∧
    ∃ σ' ev, ((cursorProgram worker0 emptyLayout threadLib).segment (.ok multiStepCursor)).run σ =
        some σ' ∧
      σ'.cell (gDstReg.addrAt [0]) = σ.cell (gSrcReg.addrAt [0]) ∧
      σ'.cell otherAddr = σ.cell otherAddr ∧
      SyncCut.blockEvent thread0 2 0 = .ok ev ∧
      (cursorProgram worker0 emptyLayout threadLib).next (.ok multiStepCursor) σ =
        .emitGroup ⟨thread0, ev, .noValue⟩ []
          (fun _ => .ok ((Cursor.start ⟨.single default, thread0ScopedNames, [], none⟩ [] []).barrierNext
            (.invoke `T.sync_threads []) 0)) := by
  have hsound : ((cursorProgram worker0 emptyLayout threadLib).segment
      (.ok multiStepCursor)).FootprintSound :=
    cursorProgram_sound (contractsSoundAt_threadLibraryWithLocalNormalCopy worker0 plan2)
      (fun _ h => by cases h) emptyLayout (.ok multiStepCursor)
      (fun p hp => by cases hp; exact thread0Scoped)
  have hpref : cursorLocalPrefix multiStepCursor =
      .ok [copyStmt (slice08 `src) (slice08 `tmp) [.keyword `dst_pe negOne],
           copyStmt (slice08 `tmp) (slice08 `dst) [.keyword `src_pe negOne, .keyword `dst_pe negOne]] := rfl
  obtain ⟨ev, hev⟩ : ∃ ev, SyncCut.blockEvent thread0 2 0 = .ok ev := by
    have hok : (SyncCut.blockEvent thread0 2 0).isOk = Bool.true := rfl
    cases h : SyncCut.blockEvent thread0 2 0 with
    | ok ev => exact ⟨ev, rfl⟩
    | error e => simp [h, Except.isOk, Except.toBool] at hok
  have hcut : ∀ f : Expr.Frame, f.names = thread0ScopedNames → f.fixed = [] → f.floats = none →
      cursorCutAfter worker0 multiStepCursor emptyLayout f =
        .ok (.emitGroup ⟨thread0, ev, .noValue⟩ []
          (fun _ => .ok ((Cursor.start ⟨.single default, thread0ScopedNames, [], none⟩ [] []).barrierNext
            (.invoke `T.sync_threads []) 0))) := by
    intro f hf hfx hfl
    have hrest : cursorRest multiStepCursor = [.invoke `T.sync_threads []] := rfl
    have hth : SyncCut.threadsOf thread0ScopedNames = .ok 2 := rfl
    have hph : SyncCut.phaseOf thread0ScopedNames = .ok 0 := rfl
    simp only [cursorCutAfter, show multiStepCursor.terminal = none from rfl, hrest,
      Cursor.resolveCut, Cursor.resolveBlockBarrier, Cursor.start, hf, hfx, hfl,
      show worker0.agent = thread0 from rfl, hth, hph, hev, bind, Except.bind, pure, Except.pure]
    rfl
  have hc1 : ∀ f : Expr.Frame, f.names = thread0ScopedNames →
      contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `tmp) [.keyword `dst_pe negOne]) thread0 threadLib =
      .ok (Ops.threadCopyContract .triv thread0 gSrcReg gTmpReg 0 2 1) := by
    intro f hf; simp only [contractFor, hf]; rfl
  have hc2 : ∀ f : Expr.Frame, f.names = thread0ScopedNames →
      contractFor worker0.toContext f
        (copyStmt (slice08 `tmp) (slice08 `dst) [.keyword `src_pe negOne, .keyword `dst_pe negOne])
        thread0 threadLib =
      .ok (Ops.threadCopyContract .triv thread0 gTmpReg gDstReg 0 2 1) := by
    intro f hf; simp only [contractFor, hf]; rfl
  have hok1 : Ops.ThreadCopyOk thread0 gSrcReg gTmpReg 0 2 := ⟨by decide, rfl, rfl⟩
  have hok2 : Ops.ThreadCopyOk thread0 gTmpReg gDstReg 0 2 := ⟨by decide, rfl, rfl⟩
  have hrun1 := Ops.Contract.run_eq_some_of_pre (σ := σ)
    (Ops.threadCopyContract .triv thread0 gSrcReg gTmpReg 0 2 1) hok1
  set σ₁ := (Ops.threadCopyContract .triv thread0 gSrcReg gTmpReg 0 2 1).effect σ
  have hrun2 := Ops.Contract.run_eq_some_of_pre (σ := σ₁)
    (Ops.threadCopyContract .triv thread0 gTmpReg gDstReg 0 2 1) hok2
  set σ₂ := (Ops.threadCopyContract .triv thread0 gTmpReg gDstReg 0 2 1).effect σ₁
  have hstmt1 : stmtFx worker0 (copyStmt (slice08 `src) (slice08 `tmp) [.keyword `dst_pe negOne]) threadLib =
      invokeFx worker0 (copyStmt (slice08 `src) (slice08 `tmp) [.keyword `dst_pe negOne]) threadLib := rfl
  have hstmt2 : stmtFx worker0
      (copyStmt (slice08 `tmp) (slice08 `dst) [.keyword `src_pe negOne, .keyword `dst_pe negOne]) threadLib =
      invokeFx worker0
      (copyStmt (slice08 `tmp) (slice08 `dst) [.keyword `src_pe negOne, .keyword `dst_pe negOne]) threadLib := rfl
  have heff : (cursorEffect worker0 multiStepCursor threadLib).run (multiStepCursor.frame σ) =
      .ok { multiStepCursor.frame σ with memory := σ₂ } := by
    simp only [cursorEffect, hpref, show multiStepCursor.pending = none from rfl,
      LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, hstmt1, hstmt2, invokeFx, bind, Except.bind,
      show worker0.agent = thread0 from rfl, hc1 (multiStepCursor.frame σ) rfl, applyContract,
      show (multiStepCursor.frame σ).memory = σ from rfl, hrun1, pure, Except.pure,
      hc2 { multiStepCursor.frame σ with memory := σ₁ } rfl, hrun2]
  have hseg : ((cursorProgram worker0 emptyLayout threadLib).segment (.ok multiStepCursor)).run σ =
      some σ₂ := by
    change ((cursorCheckedEffect worker0 multiStepCursor emptyLayout threadLib).run
      (multiStepCursor.frame σ)).toOption.map (·.memory) = some σ₂
    simp only [cursorCheckedEffect, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heff,
      hcut { multiStepCursor.frame σ with memory := σ₂ } rfl rfl rfl, Except.toOption, Option.map]
  have hval1 : σ₁.cell (gTmpReg.addrAt [0]) = σ.cell (gSrcReg.addrAt [0]) := by
    have hr := Ops.threadCopyContract_read_at hrun1 rfl (idx := [0]) (by decide) (by decide)
    simpa [Ops.copyCell, Ops.floatDType?, gSrcReg, gTmpReg] using hr
  have hval2 : σ₂.cell (gDstReg.addrAt [0]) = σ₁.cell (gTmpReg.addrAt [0]) := by
    have hr := Ops.threadCopyContract_read_at hrun2 rfl (idx := [0]) (by decide) (by decide)
    simpa [Ops.copyCell, Ops.floatDType?, gTmpReg, gDstReg] using hr
  have hframe : σ₂.cell otherAddr = σ.cell otherAddr := by
    refine cursorProgram_frame (contractsSoundAt_threadLibraryWithLocalNormalCopy worker0 plan2)
      (fun _ h => by cases h) emptyLayout (fun p hp => by cases hp; exact thread0Scoped) hseg ?_
    change otherAddr ∉ (cursorCheckedEffect worker0 multiStepCursor emptyLayout threadLib).writes
      (multiStepCursor.frame σ)
    simp only [cursorCheckedEffect, Fx.seq, Fx.cond, Fx.ok, cursorEffect, hpref,
      show multiStepCursor.pending = none from rfl, LocalWord.writeback, stmtsFx, hstmt1, hstmt2,
      invokeFx, show worker0.agent = thread0 from rfl, hc1 (multiStepCursor.frame σ) rfl,
      applyContract, bind, Except.bind, show (multiStepCursor.frame σ).memory = σ from rfl, hrun1,
      pure, Except.pure, hc2 { multiStepCursor.frame σ with memory := σ₁ } rfl, hrun2,
      hcut { multiStepCursor.frame σ with memory := σ₂ } rfl rfl rfl,
      Set.empty_union, Set.union_empty, Set.mem_union]
    intro hmem
    rcases hmem with hm | hm
    · obtain ⟨j, _, hj⟩ := List.mem_map.1 hm
      simp [Expr.Region.addrAt, gTmpReg, otherAddr] at hj
    · obtain ⟨j, _, hj⟩ := List.mem_map.1 hm
      simp [Expr.Region.addrAt, gDstReg, otherAddr] at hj
  refine ⟨hsound, σ₂, ev, hseg, hval2.trans hval1, hframe, hev, ?_⟩
  simp only [cursorProgram, bind, Except.bind, heff,
    hcut { multiStepCursor.frame σ with memory := σ₂ } rfl rfl rfl, Except.toOption, Option.getD]

/-- P5b: `Nested.program` and `threadLaunchWithLocalNormalCopy` have `FootprintSound` and
`program_frame` on the normalized multi-step `T.copy(..., dst_pe=-1)` body. -/
theorem pos_nested_and_launch_sound_and_frame (env : Dist.Launch Unit) (σ₀ σ : DistState) :
    let normCursor := normalizeCursor multiStepCursor
    ((Nested.program worker0 emptyLayout threadLib).segment (.ok normCursor)).FootprintSound ∧
    (((threadLaunchWithLocalNormalCopy plan2 env σ₀
        (fun a => if a = thread0 then some (scaleArgs 0) else none)
        multiStepBody []).program thread0).segment (.ok normCursor)).FootprintSound ∧
    (∀ σ', ((Nested.program worker0 emptyLayout threadLib).segment (.ok normCursor)).run σ = some σ' →
      ∀ p, p ∉ ((Nested.program worker0 emptyLayout threadLib).segment (.ok normCursor)).writes σ →
        σ'.cell p = σ.cell p) := by
  refine ⟨nestedProgram_thread_sound plan2 (fun _ h => by cases h) emptyLayout _
      (fun p hp => by cases hp; exact thread0Scoped),
    threadLaunchWithLocalNormalCopy_footprints plan2 env σ₀ _ multiStepBody [] none thread0 _
      (fun a p ha hp => by
        simp only [if_true] at ha
        cases ha; cases hp
        have hta : (scaleArgs 0).threadAgent = thread0 := rfl
        rw [hta]; exact thread0Scoped),
    fun σ' hrun p hp =>
      nestedProgram_thread_frame plan2 (fun _ h => by cases h) emptyLayout
        (fun p hp => by cases hp; exact thread0Scoped) hrun hp⟩

/-! ## Negative controls (exact refusal strings) -/

/-- N1: Remote or symbolic `src_pe`/`dst_pe` (`dst_pe=peer_rank`, `src_pe=1`, `dst_pe=0`, both
remote) are all refused with `remotePeRefusal`, and `siteWithLocalNormalCopy` marks them as
communication cut sites (strictly disjoint from `LocalNormalCopy`). -/
theorem neg_remote_pe_refused (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe (.ident `peer_rank)])
        thread0 threadLib = .error remotePeRefusal ∧
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `src_pe (.integer 1)])
        thread0 threadLib = .error remotePeRefusal ∧
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe (.integer 0)])
        thread0 threadLib = .error remotePeRefusal ∧
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `dst)
          [.keyword `src_pe (.integer 1), .keyword `dst_pe (.ident `peer_rank)])
        thread0 threadLib = .error remotePeRefusal ∧
    siteWithLocalNormalCopy []
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe (.ident `peer_rank)]) = Bool.true ∧
    normalizeLocalNormalCopyStmt
        (copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe (.ident `peer_rank)]) =
      copyStmt (slice08 `src) (slice08 `dst) [.keyword `dst_pe (.ident `peer_rank)] := by
  simp only [contractFor, hf]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- N2: `global -> shared` with `dst_pe=-1` (`T.copy(src[0:8], sh_dst[0:8], dst_pe=-1)`, the
exact `#3131` probe) is refused fail-closed with `Ops.threadCopyRefusal` on the per-thread
builder and `ctaLocalNormalCopyRefusal` on the CTA builder, and fails in `cursorProgram`. -/
theorem neg_global_to_shared_neg1_refused (f : Expr.Frame) (hf : f.names = baseNames)
    (σ : DistState) :
    contractFor worker0.toContext f
        (copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne])
        thread0 threadLib = .error Ops.threadCopyRefusal ∧
    contractFor workerCta.toContext f
        (copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne])
        ctaAgent ctaLib = .error ctaLocalNormalCopyRefusal ∧
    ((cursorProgram worker0 emptyLayout threadLib).segment
      (.ok (Cursor.start (mkFrame σ) [copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]] []))).run σ =
      none := by
  refine ⟨by simp only [contractFor, hf]; rfl, by simp only [contractFor, hf]; rfl, ?_⟩
  have hpref : cursorLocalPrefix
      (Cursor.start (mkFrame σ)
        [copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]] []) =
      .ok [copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]] := rfl
  have hstmt : stmtFx worker0
      (copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]) threadLib =
      invokeFx worker0
      (copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]) threadLib := rfl
  have hcf : contractFor worker0.toContext ⟨σ, baseNames, [], none⟩
      (copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]) thread0 threadLib =
      .error Ops.threadCopyRefusal := rfl
  change ((cursorCheckedEffect worker0
      (Cursor.start (mkFrame σ)
        [copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]] [])
      emptyLayout threadLib).run ⟨σ, baseNames, [], none⟩).toOption.map (·.memory) = none
  simp only [cursorCheckedEffect, cursorEffect, hpref, Fx.seq, Fx.ok,
    show (Cursor.start (mkFrame σ)
      [copyStmt (slice08 `src) (slice08 `sh_dst) [.keyword `dst_pe negOne]] []).pending = none from rfl,
    LocalWord.writeback, stmtsFx, hstmt, invokeFx, bind, Except.bind,
    show worker0.agent = thread0 from rfl, hcf, Except.toOption, Option.map]

/-- N3: `shared -> global` with `dst_pe=-1` is refused fail-closed with `Ops.threadCopyRefusal`
on the per-thread builder and `ctaLocalNormalCopyRefusal` on the CTA builder. -/
theorem neg_shared_to_global_neg1_refused (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor worker0.toContext f
        (copyStmt (slice08 `sh_src) (slice08 `dst) [.keyword `dst_pe negOne])
        thread0 threadLib = .error Ops.threadCopyRefusal ∧
    contractFor workerCta.toContext f
        (copyStmt (slice08 `sh_src) (slice08 `dst) [.keyword `dst_pe negOne])
        ctaAgent ctaLib = .error ctaLocalNormalCopyRefusal := by
  simp only [contractFor, hf]
  exact ⟨rfl, rfl⟩

/-- N4: `.fragment` destination (`Ops.threadCopyFragmentRefusal`, DL-133) and `.fragment` source
into `.local` (`threadLocalFragmentSrcRefusal`) are both refused fail-closed on `.thread`. -/
theorem neg_fragment_dst_and_src_refused (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor worker0.toContext f
        (copyStmt (slice04 `src) (slice04 `frag_dst) [.keyword `dst_pe negOne])
        thread0 threadLib = .error Ops.threadCopyFragmentRefusal ∧
    contractFor worker0.toContext f
        (copyStmt (slice04 `frag_src) (slice04 `loc_dst) [.keyword `dst_pe negOne])
        thread0 threadLib = .error threadLocalFragmentSrcRefusal := by
  simp only [contractFor, hf]
  exact ⟨rfl, rfl⟩

/-- N5: `.local -> .global` and `.local -> .shared` on `.thread` are refused fail-closed with
`threadLocalToSharedGlobalRefusal`. -/
theorem neg_local_to_global_and_shared_refused (f : Expr.Frame) (hf : f.names = baseNames) :
    contractFor worker0.toContext f
        (copyStmt (slice04 `loc_src) (slice04 `dst) [.keyword `dst_pe negOne])
        thread0 threadLib = .error threadLocalToSharedGlobalRefusal ∧
    contractFor worker0.toContext f
        (copyStmt (slice04 `loc_src) (slice04 `sh_dst) [.keyword `dst_pe negOne])
        thread0 threadLib = .error threadLocalToSharedGlobalRefusal := by
  simp only [contractFor, hf]
  exact ⟨rfl, rfl⟩

/-- N6: Non-`kNormal` instruction or layout hints (`prefer_instruction="tma"`,
`prefer_instruction="cp_async"`, `loop_layout`, `annotations`, `dst_block`, `coalesced_width`)
are refused fail-closed with `nonNormalHintRefusal`. -/
theorem neg_non_normal_hints_refused :
    let base : List (Name × Option Value) :=
      [(`src, some (slice08 `src)), (`dst, some (slice08 `dst)), (`dst_pe, some negOne)]
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames
        ⟨`T.copy, base ++ [(`prefer_instruction, some (.string "tma"))]⟩ =
      .error nonNormalHintRefusal ∧
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames
        ⟨`T.copy, base ++ [(`prefer_instruction, some (.string "cp_async"))]⟩ =
      .error nonNormalHintRefusal ∧
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames
        ⟨`T.copy, base ++ [(`loop_layout, some (.ident `my_layout))]⟩ =
      .error nonNormalHintRefusal ∧
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames
        ⟨`T.copy, base ++ [(`annotations, some (.list []))]⟩ =
      .error nonNormalHintRefusal ∧
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames
        ⟨`T.copy, base ++ [(`dst_block, some (.integer 0))]⟩ =
      .error nonNormalHintRefusal ∧
    threadLocalNormalCopyBuilder plan2 .tileScale .triv thread0 baseNames
        ⟨`T.copy, base ++ [(`coalesced_width, some (.integer 4))]⟩ =
      .error nonNormalHintRefusal :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- N7: `T.alloc_var` / `local.var` probe (one-element `.local cta0 0` destination, both shape
`[1]` and scalar shape `[]`, plain `T.copy(src1, var0)` and with `dst_pe=-1`) is refused
fail-closed with `threadLocalSingletonDstRefusal`, and `localDstCopyAdmits` evaluates directly
to `false`. -/
theorem neg_local_alloc_var_refused :
    threadLocalNormalCopyBuilder (fun _ => (0, 2, 1)) .tileScale .triv thread0 baseNames
        ⟨`T.copy, [(`src, some (.ident `src1)), (`dst, some (.ident `var0))]⟩ =
      .error threadLocalSingletonDstRefusal ∧
    threadLocalNormalCopyBuilder (fun _ => (0, 2, 1)) .tileScale .triv thread0 baseNames
        ⟨`T.copy, [(`src, some (.ident `src1)), (`dst, some (.ident `var0)),
          (`dst_pe, some negOne)]⟩ =
      .error threadLocalSingletonDstRefusal ∧
    threadLocalNormalCopyBuilder (fun _ => (0, 2, 1)) .tileScale .triv thread0 baseNames
        ⟨`T.copy, [(`src, some (.ident `src0)), (`dst, some (.ident `var0_scalar))]⟩ =
      .error threadLocalSingletonDstRefusal ∧
    localDstCopyAdmits thread0 gSrc1 locVar1 = Bool.false ∧
    localDstCopyAdmits thread0 gSrc0 locVar0 = Bool.false :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-! ## Axiom and trust audits -/

#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.localDstCopyContract_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.localDstCopyAdmits_singleton_false
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.localNormalCopyBuilder_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.libraryWithLocalNormalCopy_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLibraryWithLocalNormalCopy_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.localNormalCopyBuilder_home
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_home
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLibraryWithLocalNormalCopy_contractsHome
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_strip_pe
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_eq_threadCopyBuilder_partition
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_remote_pe_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_hint_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.localNormalCopyBuilder_global_shared_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.localNormalCopyBuilder_shared_global_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_global_shared_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_shared_global_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_fragment_dst_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_fragment_src_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_local_to_global_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_local_to_shared_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_local_singleton_refused
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.cursor_site_normalizeLocalNormalCopyStmt
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.cursorProgram_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.cursorProgram_frame
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.nestedProgram_thread_sound
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.nestedProgram_thread_frame
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLaunchWithLocalNormalCopy_footprints
#axiomsClean VeriTile.TileLang.Scale.LocalNormalCopy.threadLaunchWithLocalNormalCopy_frame

#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_global_global_thread_equiv
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_global_global_two_threads_disjoint_and_all
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_global_global_cta_equiv
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_shared_shared_thread_disjoint
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_global_and_shared_to_local_thread
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_prefer_instruction_sync_admitted
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_cursorProgram_multistep_witness
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.pos_nested_and_launch_sound_and_frame
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_remote_pe_refused
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_global_to_shared_neg1_refused
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_shared_to_global_neg1_refused
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_fragment_dst_and_src_refused
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_local_to_global_and_shared_refused
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_non_normal_hints_refused
#axiomsClean VeriTile.Tests.TileScaleLocalNormalCopy.neg_local_alloc_var_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.LocalNormalCopy.threadLibraryWithLocalNormalCopy_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.LocalNormalCopy.threadLibraryWithLocalNormalCopy_sound
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_home:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_home
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_remote_pe_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_remote_pe_refused
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_local_singleton_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.LocalNormalCopy.threadLocalNormalCopyBuilder_local_singleton_refused
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.LocalNormalCopy.cursorProgram_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.LocalNormalCopy.cursorProgram_sound
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.LocalNormalCopy.threadLaunchWithLocalNormalCopy_footprints:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.LocalNormalCopy.threadLaunchWithLocalNormalCopy_footprints
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleLocalNormalCopy.pos_cursorProgram_multistep_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleLocalNormalCopy.pos_cursorProgram_multistep_witness
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleLocalNormalCopy.neg_local_alloc_var_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleLocalNormalCopy.neg_local_alloc_var_refused

end VeriTile.Tests.TileScaleLocalNormalCopy
