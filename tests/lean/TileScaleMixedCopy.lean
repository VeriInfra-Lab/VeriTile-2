import VeriTile.TileLang.Scale.MixedCopyDispatch
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! (#2596). Positive mixed-body witnesses, mutual-exclusion / partition witnesses, frozen-agreement
witness, fail-closed negative controls, and axiom/trust audits for
`VeriTile.TileLang.Scale.MixedCopyDispatch`:

- **Mutual exclusion & partition**:
  - Concrete + universal checks across all 8 `(src_pe, dst_pe)` combinations (`(none, none)`,
    `(none, -1)`, `(-1, none)`, `(-1, -1)`, `(none, peer)`, `(-1, peer)`, `(peer, -1)`,
    `(peer, peer)`) plus dynamic `dst_pe=m1`,
    verifying `mixedCopy_disjoint_claim`, `mixedCopy_partition_copy`,
    `isLocalNormalCopyStmt_resolvePeerCopy_not_ok`, and
    `isRemotePeerCopyStmt_localNormalCopy_not_ok`.
- **Positive mixed-body per-agent dispatch witnesses (NOT a race-free kernel body)**:
  `mixedBody` is a per-agent dispatch witness, not a race-free kernel: thread 1 writes `tmp[1]`
  under the Regime A stride-2 partition while thread 0's remote push loads `tmp[0..3]` in
  4-element `PeerCopyCut` chunks, with no barrier between them. No DRF claim: race freedom of
  mixed bodies is a launch-level obligation.
  1. `Cursor.programWithMixedCopy` (per-thread, `B = 2`) on an un-normalized dispatch witness
     mixing:
     - `T.copy(src[0:8], tmp[0:8], dst_pe=-1)` (`LocalNormalCopy`, Regime A),
     - `T.copy(tmp[0:8], dst[0:8], dst_pe=peer_rank)` (`PeerCopyCut`, 16-byte chunks),
     - `T.copy(src[0:4], loc_dst[0:4], src_pe=-1, dst_pe=-1)` (`LocalNormalCopy`, Regime B),
     - `T.copy(src[0:8], tmp2[0:8])` (`LocalNormalCopy`, plain local),
     - `T.sync_threads()` (`SyncCut` block barrier),
     proving `FootprintSound`, frame preservation, W1 no-`SyncEdge`, full 8-event remote trace,
     and post-remote local segment readback.
  2. `Nested.programWithMixedCopy` (branch-nested mixed body) and
     `Nested.threadLaunchAtWithMixedCopy` (full per-thread launch on the mixed body, verifying
     `start`, `FootprintSound`, frame preservation, Segment 1 local update, and remote `next` cut).
  3. Exact frozen agreement on a body with neither `T.copy` nor `T.atomic_add`.
  4. Exact single-cut agreement witnesses:
     - `PeerCopyCut`-only body (flat + branch-nested) across `Cursor`, `Nested`, `Unroll`, and
       `Nested.threadLaunchAtWithMixedCopy` vs `Nested.threadLaunchAtWithPeerCopy`.
     - `LocalNormalCopy`-only body (plain + literal `-1`, flat + branch-nested + `T.atomic_add`)
       across `Cursor` (`LocalNormalCopy.cursorProgram`), `Nested`, `Unroll`, and per-thread
       launch (`LocalNormalCopy.threadLaunchWithLocalNormalCopy`).
- **Fail-closed negative controls (exact refusal strings)**:
  - Remote `T.copy` errors (unaligned offset, CTA agent, two remote PEs, TMA shared) -> exact
    `PeerCopyCut` refusal strings.
  - Literal `-1` `T.copy` into 1-element `.local` (`T.alloc_var`) -> exact
    `LocalNormalCopy.threadLocalSingletonDstRefusal`.
  - Literal `-1` `T.copy` under CTA agent -> exact `LocalNormalCopy.ctaLocalNormalCopyRefusal` and
    `LocalNormalCopy.ctaLocalNormalLocalRefusal`.
  - Dynamic `dst_pe = m1` (runtime `m1 = -1`): syntactic literal `-1` routes to `LocalNormalCopy`,
    while dynamic `-1` routes to `PeerCopyCut` and fails closed with `"non-literal peer -1"`.
  - Direct cut-resolver call on local normal `T.copy` -> `MixedCopyDispatch.localCopyNotACutRefusal`.
  - `T.atomic_add` (statement and assignment forms) -> exact `PeerCopyCut.atomicAddRefusal`.
  - Mixed body (`mixedBody`): neither `PeerCopyCut`-only nor `LocalNormalCopy`-only; both
    single-cut programs fail closed on `mixedBody` while `Cursor.programWithMixedCopy` succeeds. -/

namespace VeriTile.Tests.TileScaleMixedCopy
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.MixedCopyDispatch
open VeriTile.TileLang.Scale.LocalNormalCopy
open VeriTile.Triton (MemCell TileDType)

private def cta1 : Cta := ⟨1, [0]⟩
private def thread0 : Agent := .thread cta1 0 0
private def thread1 : Agent := .thread cta1 0 1
private def ctaAgent : Agent := .cta cta1

private def workerCta : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [],
     cta := cta1 }, none⟩

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [],
     cta := cta1 }, some (0, 0)⟩

private def worker1 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [],
     cta := cta1 }, some (0, 1)⟩

private def gReg (name : String) (shape : List Nat) (dtype : TileDType := .int) : Expr.Region :=
  ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def shReg (name : String) (shape : List Nat) (dtype : TileDType := .int) : Expr.Region :=
  ⟨⟨.shared cta1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def locReg (t : Nat) (name : String) (shape : List Nat) (dtype : TileDType := .int) :
    Expr.Region :=
  ⟨⟨.local cta1 t, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def gSrc : Expr.Region := gReg "src" [8]
private def gSrc4 : Expr.Region := gReg "src" [4]
private def gTmp : Expr.Region := gReg "tmp" [8]
private def gTmp2 : Expr.Region := gReg "tmp2" [8]
private def gDst : Expr.Region := gReg "dst" [8]
private def shDst : Expr.Region := shReg "sh_dst" [8]
private def locDst0 : Expr.Region := locReg 0 "loc_dst" [4]
private def gSrc1 : Expr.Region := gReg "src1" [1]
private def locVar0 : Expr.Region := locReg 0 "var0" [1]
private def otherAddr : Addr := ⟨.global 1, ⟨"untouched"⟩, 0⟩

private def scopedNames0 : List (Name × Expr.Scalar) :=
  [(SyncCut.threadsName, .integer 2),
   (SyncCut.phaseName, .integer 0),
   (MemCut.ranksName, .integer 4),
   (`peer_rank, .integer 2),
   (`p1, .integer 0),
   (`p2, .integer 3),
   (`m1, .integer (-1)),
   (`src, .region gSrc),
   (`tmp, .region gTmp),
   (`tmp2, .region gTmp2),
   (`dst, .region gDst),
   (`sh_dst, .region shDst),
   (`loc_dst, .region locDst0),
   (`src1, .region gSrc1),
   (`var0, .region locVar0)]

private def scopedNames1 : List (Name × Expr.Scalar) :=
  [(SyncCut.threadsName, .integer 2),
   (SyncCut.phaseName, .integer 0),
   (MemCut.ranksName, .integer 4),
   (`peer_rank, .integer 2),
   (`src, .region gSrc),
   (`tmp, .region gTmp),
   (`tmp2, .region gTmp2),
   (`dst, .region gDst)]

private def mkFrame0 (σ : DistState := .single default) : Expr.Frame :=
  ⟨σ, scopedNames0, [`peer_rank, `p1, `p2], none⟩

private def mkFrame1 (σ : DistState := .single default) : Expr.Frame :=
  ⟨σ, scopedNames1, [`peer_rank], none⟩

private def emptyLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none
private def plan2 : Ops.FillPlan := fun _ => (0, 2, 1)

private noncomputable def threadLib : Ops.Library :=
  Cursor.threadLibraryWithMixedCopy .tileScale Ops.supportConservative .triv plan2

private noncomputable def ctaLib : Ops.Library :=
  Cursor.localLibraryWithMixedCopy .tileScale Ops.supportConservative .triv

private def slice1 (b : Name) (lo hi : Nat) : Value :=
  .index b [.slice (some (.integer lo)) (some (.integer hi))]

private def elem1 (b : Name) (i : Nat) : Value :=
  .index b [.atIndex (.integer i)]

private def negOne : Value := .neg (.integer 1)

private def copyStmt (src dst : Value) (extra : List Argument := []) : Statement :=
  .invoke `T.copy (.pos src :: .pos dst :: extra)

private def localDstNeg1Stmt : Statement :=
  copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8) [.keyword `dst_pe negOne]

private def remotePushStmt : Statement :=
  copyStmt (slice1 `tmp 0 8) (slice1 `dst 0 8) [.keyword `dst_pe (.ident `peer_rank)]

private def localBothNeg1ToLocalStmt : Statement :=
  copyStmt (slice1 `src 0 4) (slice1 `loc_dst 0 4)
    [.keyword `src_pe negOne, .keyword `dst_pe negOne]

private def plainLocalCopyStmt : Statement :=
  copyStmt (slice1 `src 0 8) (slice1 `tmp2 0 8)

private def syncStmt : Statement := .invoke `T.sync_threads []

/-- Per-agent dispatch witness (NOT a race-free kernel) combining literal `-1` `T.copy` (Regime A
and Regime B), remote `T.copy(..., dst_pe=peer_rank)`, plain `T.copy`, and `T.sync_threads()`.
This witness races across threads: `tmp` is written by the Regime A stride-2 partition (thread 1
writes `tmp[1]`) and read by `PeerCopyCut` 4-element chunks (thread 0 loads `tmp[0..3]`) with no
barrier between them. No DRF claim: race freedom of mixed bodies is a launch-level obligation. -/
private def mixedBody : List Statement :=
  [localDstNeg1Stmt, remotePushStmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt]

private theorem scoped0 : Expr.Scoped thread0 scopedNames0 := by
  intro n r hm
  simp only [scopedNames0, List.mem_cons, List.not_mem_nil, Prod.mk.injEq,
    Expr.Scalar.region.injEq, reduceCtorEq, and_false, false_or, or_false] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  · rw [ViewName.visible_iff_accessible]; simp [gSrc, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [gTmp, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [gTmp2, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [gDst, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [shDst, shReg, Accessible, Agent.within, Agent.cta?, thread0]
  · rw [ViewName.visible_iff_accessible]; simp [locDst0, locReg, Accessible, thread0]
  · rw [ViewName.visible_iff_accessible]; simp [gSrc1, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [locVar0, locReg, Accessible, thread0]

private theorem scoped1 : Expr.Scoped thread1 scopedNames1 := by
  intro n r hm
  simp only [scopedNames1, List.mem_cons, List.not_mem_nil, Prod.mk.injEq,
    Expr.Scalar.region.injEq, reduceCtorEq, and_false, false_or, or_false] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
  · rw [ViewName.visible_iff_accessible]; simp [gSrc, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [gTmp, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [gTmp2, gReg, Accessible]
  · rw [ViewName.visible_iff_accessible]; simp [gDst, gReg, Accessible]

/-! ## 1. Mutual Exclusion & Partition Across All `src_pe`/`dst_pe` Combinations -/

/-- All 8 `(src_pe, dst_pe)` combinations (`(none, none)`, `(none, -1)`, `(-1, none)`, `(-1, -1)`,
`(none, peer)`, `(-1, peer)`, `(peer, -1)`, `(peer, peer)`) plus dynamic `dst_pe=m1` and
non-`T.copy` statements:
each `T.copy` is claimed by exactly one of `PeerCopyCut` or `LocalNormalCopy`, never both. -/
theorem disjoint_and_partition_all_pe_combos :
    let sNoneNone := copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8)
    let sNoneNeg1 := copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8) [.keyword `dst_pe negOne]
    let sNeg1None := copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8) [.keyword `src_pe negOne]
    let sNeg1Neg1 := copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8)
      [.keyword `src_pe negOne, .keyword `dst_pe negOne]
    let sNonePeer := copyStmt (slice1 `src 0 8) (slice1 `dst 0 8) [.keyword `dst_pe (.ident `peer_rank)]
    let sNeg1Peer := copyStmt (slice1 `src 0 8) (slice1 `dst 0 8)
      [.keyword `src_pe negOne, .keyword `dst_pe (.ident `peer_rank)]
    let sPeerNeg1 := copyStmt (slice1 `src 0 8) (slice1 `dst 0 8)
      [.keyword `src_pe (.ident `peer_rank), .keyword `dst_pe negOne]
    let sPeerPeer := copyStmt (slice1 `src 0 8) (slice1 `dst 0 8)
      [.keyword `src_pe (.ident `p1), .keyword `dst_pe (.ident `p2)]
    let sDynNeg1 := copyStmt (slice1 `src 0 8) (slice1 `dst 0 8) [.keyword `dst_pe (.ident `m1)]
    (isRemotePeerCopyStmt sNoneNone = Bool.false ∧ isLocalNormalCopyStmt sNoneNone = Bool.true ∧
      Cursor.siteWithMixedCopy [] sNoneNone = Bool.false) ∧
    (isRemotePeerCopyStmt sNoneNeg1 = Bool.false ∧ isLocalNormalCopyStmt sNoneNeg1 = Bool.true ∧
      Cursor.siteWithMixedCopy [] sNoneNeg1 = Bool.false) ∧
    (isRemotePeerCopyStmt sNeg1None = Bool.false ∧ isLocalNormalCopyStmt sNeg1None = Bool.true ∧
      Cursor.siteWithMixedCopy [] sNeg1None = Bool.false) ∧
    (isRemotePeerCopyStmt sNeg1Neg1 = Bool.false ∧ isLocalNormalCopyStmt sNeg1Neg1 = Bool.true ∧
      Cursor.siteWithMixedCopy [] sNeg1Neg1 = Bool.false) ∧
    (isRemotePeerCopyStmt sNonePeer = Bool.true ∧ isLocalNormalCopyStmt sNonePeer = Bool.false ∧
      Cursor.siteWithMixedCopy [] sNonePeer = Bool.true) ∧
    (isRemotePeerCopyStmt sNeg1Peer = Bool.true ∧ isLocalNormalCopyStmt sNeg1Peer = Bool.false ∧
      Cursor.siteWithMixedCopy [] sNeg1Peer = Bool.true) ∧
    (isRemotePeerCopyStmt sPeerNeg1 = Bool.true ∧ isLocalNormalCopyStmt sPeerNeg1 = Bool.false ∧
      Cursor.siteWithMixedCopy [] sPeerNeg1 = Bool.true) ∧
    (isRemotePeerCopyStmt sPeerPeer = Bool.true ∧ isLocalNormalCopyStmt sPeerPeer = Bool.false ∧
      Cursor.siteWithMixedCopy [] sPeerPeer = Bool.true) ∧
    (isRemotePeerCopyStmt sDynNeg1 = Bool.true ∧ isLocalNormalCopyStmt sDynNeg1 = Bool.false ∧
      Cursor.siteWithMixedCopy [] sDynNeg1 = Bool.true) ∧
    (isRemotePeerCopyStmt syncStmt = Bool.false ∧ isLocalNormalCopyStmt syncStmt = Bool.false) :=
  ⟨⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩,
   ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩,
   ⟨rfl, rfl, rfl⟩, ⟨rfl, rfl⟩⟩

/-- Universal instantiation of syntactic and semantic mutual exclusion. -/
theorem universal_mutual_exclusion_witness (s : Statement) (args : List Argument)
    (q : Cursor) (f : Expr.Frame) (a : Agent) :
    ¬ (isRemotePeerCopyStmt s = Bool.true ∧ isLocalNormalCopyStmt s = Bool.true) ∧
    ((isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.true ∧
        isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.false) ∨
     (isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.false ∧
        isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.true)) ∧
    (isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.true →
      ∀ n, q.resolvePeerCopy (.invoke `T.copy args) a args ≠ .ok n) ∧
    (isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.true →
      ∀ k, contractFor worker0.toContext f (.invoke `T.copy args) a threadLib ≠ .ok k) :=
  ⟨mixedCopy_disjoint_claim s,
   mixedCopy_partition_copy args,
   fun h => isLocalNormalCopyStmt_resolvePeerCopy_not_ok h,
   fun h => (isRemotePeerCopyStmt_localNormalCopy_not_ok (plan := plan2) h rfl).1⟩

/-! ## 2. Positive Mixed-Body Witnesses (`Cursor.programWithMixedCopy`) -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Drive a cursor through `Cursor.cutAfterWithMixedCopy` for a sequence of event responses. -/
private noncomputable def traceMixed (w : Worker) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PeerCopyCut.stepName).isSome))
  | vs :: rest, p =>
    match Cursor.cutAfterWithMixedCopy w p emptyLayout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := traceMixed w rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

private def intCell (i : Int) : Option MemCell := some (.of .int i)

/-- **P1a (Per-agent dispatch witness, Segment 1 — both thread 0 and thread 1):**
On the un-normalized per-agent dispatch witness `mixedBody` (NOT a race-free kernel: `tmp` is
written by the Regime A stride-2 partition — thread 1 writes `tmp[1]` — and read by `PeerCopyCut`
4-element chunks — thread 0 loads `tmp[0..3]` — with no barrier between; no DRF claim, as race
freedom of mixed bodies is a launch-level obligation):
- `FootprintSound` holds for both threads via `Cursor.programWithMixedCopy_thread_sound`;
- Segment 1 runs `T.copy(src, tmp, dst_pe=-1)` through `LocalNormalCopy`: thread 0 writes
  `tmp[0] := src[0]` and thread 1 writes `tmp[1] := src[1]`, both preserving `otherAddr`;
- Segment 1 stops at `T.copy(tmp, dst, dst_pe=peer_rank)` and dispatches to `PeerCopyCut`,
  emitting thread 0's plain load of `tmp[0]` (chunk 0) and thread 1's plain load of `tmp[4]`
  (chunk 1), with W1 no-`SyncEdge`. -/
theorem pos_mixed_body_cursor_seg1 (σ : DistState) :
    let p0 := Cursor.start (mkFrame0 σ) mixedBody []
    let p1 := Cursor.start (mkFrame1 σ) mixedBody []
    ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok p0)).FootprintSound ∧
    ((Cursor.programWithMixedCopy worker1 emptyLayout threadLib).segment (.ok p1)).FootprintSound ∧
    (∃ σ₀', ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok p0)).run σ =
        some σ₀' ∧
      σ₀'.cell (gTmp.addrAt [0]) = σ.cell (gSrc.addrAt [0]) ∧
      σ₀'.cell otherAddr = σ.cell otherAddr) ∧
    (∃ σ₁', ((Cursor.programWithMixedCopy worker1 emptyLayout threadLib).segment (.ok p1)).run σ =
        some σ₁' ∧
      σ₁'.cell (gTmp.addrAt [1]) = σ.cell (gSrc.addrAt [1]) ∧
      σ₁'.cell otherAddr = σ.cell otherAddr) ∧
    headEmission ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok p0) σ) =
      some (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue) ∧
    headEmission ((Cursor.programWithMixedCopy worker1 emptyLayout threadLib).next (.ok p1) σ) =
      some (thread1, .access .load ⟨.global 1, ⟨"tmp"⟩, 4⟩ .plain, .noValue) := by
  let p0 := Cursor.start (mkFrame0 σ) mixedBody []
  let p1 := Cursor.start (mkFrame1 σ) mixedBody []
  have hsound0 : ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok p0)).FootprintSound :=
    Cursor.programWithMixedCopy_thread_sound plan2 (fun _ h => by cases h) emptyLayout (.ok p0)
      (fun p hp => by cases hp; exact scoped0)
  have hsound1 : ((Cursor.programWithMixedCopy worker1 emptyLayout threadLib).segment (.ok p1)).FootprintSound :=
    Cursor.programWithMixedCopy_thread_sound plan2 (fun _ h => by cases h) emptyLayout (.ok p1)
      (fun p hp => by cases hp; exact scoped1)
  have hpref0 : Cursor.localPrefixWithMixedCopy p0 = .ok [localDstNeg1Stmt] := rfl
  have hpref1 : Cursor.localPrefixWithMixedCopy p1 = .ok [localDstNeg1Stmt] := rfl
  have hc0 : ∀ f : Expr.Frame, f.names = scopedNames0 →
      contractFor worker0.toContext f localDstNeg1Stmt thread0 threadLib =
        .ok (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) := by
    intro f hf; simp only [contractFor, hf]; rfl
  have hc1 : ∀ f : Expr.Frame, f.names = scopedNames1 →
      contractFor worker1.toContext f localDstNeg1Stmt thread1 threadLib =
        .ok (Ops.threadCopyContract .triv thread1 gSrc gTmp 0 2 1) := by
    intro f hf; simp only [contractFor, hf]; rfl
  have hok0 : Ops.ThreadCopyOk thread0 gSrc gTmp 0 2 := ⟨by decide, rfl, rfl⟩
  have hok1 : Ops.ThreadCopyOk thread1 gSrc gTmp 0 2 := ⟨by decide, rfl, rfl⟩
  have hrun0 := Ops.Contract.run_eq_some_of_pre (σ := σ)
    (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) hok0
  set σ₀' := (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1).effect σ
  have hrun1 := Ops.Contract.run_eq_some_of_pre (σ := σ)
    (Ops.threadCopyContract .triv thread1 gSrc gTmp 0 2 1) hok1
  set σ₁' := (Ops.threadCopyContract .triv thread1 gSrc gTmp 0 2 1).effect σ
  have hstmt0 : stmtFx worker0 localDstNeg1Stmt threadLib =
      invokeFx worker0 localDstNeg1Stmt threadLib := rfl
  have hstmt1 : stmtFx worker1 localDstNeg1Stmt threadLib =
      invokeFx worker1 localDstNeg1Stmt threadLib := rfl
  have heff0 : (Cursor.effectWithMixedCopy worker0 p0 threadLib).run (p0.frame σ) =
      .ok { p0.frame σ with memory := σ₀' } := by
    simp only [Cursor.effectWithMixedCopy, hpref0, show p0.pending = none from rfl,
      LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, hstmt0, invokeFx, bind, Except.bind,
      show worker0.agent = thread0 from rfl, hc0 (p0.frame σ) rfl, applyContract,
      show (p0.frame σ).memory = σ from rfl, hrun0, pure, Except.pure]
  have heff1 : (Cursor.effectWithMixedCopy worker1 p1 threadLib).run (p1.frame σ) =
      .ok { p1.frame σ with memory := σ₁' } := by
    simp only [Cursor.effectWithMixedCopy, hpref1, show p1.pending = none from rfl,
      LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, hstmt1, invokeFx, bind, Except.bind,
      show worker1.agent = thread1 from rfl, hc1 (p1.frame σ) rfl, applyContract,
      show (p1.frame σ).memory = σ from rfl, hrun1, pure, Except.pure]
  let q0 := Cursor.start (mkFrame0) [localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] []
  let q1 := Cursor.start (mkFrame1) [localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] []
  have hk0 : Cursor.cutAfterWithMixedCopy worker0 p0 emptyLayout
        { p0.frame σ with memory := σ₀' } =
      .ok (.emitGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ []
        (PeerCopyCut.loadResult .int (q0.peerCopyNext remotePushStmt 1))) := by
    rw [Cursor.cutAfterWithMixedCopy_memory]
    rfl'
  have hk1 : Cursor.cutAfterWithMixedCopy worker1 p1 emptyLayout
        { p1.frame σ with memory := σ₁' } =
      .ok (.emitGroup ⟨thread1, .access .load ⟨.global 1, ⟨"tmp"⟩, 4⟩ .plain, .noValue⟩ []
        (PeerCopyCut.loadResult .int (q1.peerCopyNext remotePushStmt 1))) := by
    rw [Cursor.cutAfterWithMixedCopy_memory]
    rfl'
  have hseg0 : ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok p0)).run σ =
      some σ₀' := by
    change ((Cursor.checkedEffectWithMixedCopy worker0 p0 emptyLayout threadLib).run
      (p0.frame σ)).toOption.map (·.memory) = some σ₀'
    simp only [Cursor.checkedEffectWithMixedCopy, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind,
      heff0, hk0, Except.toOption, Option.map]
  have hseg1 : ((Cursor.programWithMixedCopy worker1 emptyLayout threadLib).segment (.ok p1)).run σ =
      some σ₁' := by
    change ((Cursor.checkedEffectWithMixedCopy worker1 p1 emptyLayout threadLib).run
      (p1.frame σ)).toOption.map (·.memory) = some σ₁'
    simp only [Cursor.checkedEffectWithMixedCopy, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind,
      heff1, hk1, Except.toOption, Option.map]
  have hval0 : σ₀'.cell (gTmp.addrAt [0]) = σ.cell (gSrc.addrAt [0]) := by
    have hr := Ops.threadCopyContract_read_at hrun0 rfl (idx := [0]) (by decide) (by decide)
    simpa [Ops.copyCell, Ops.floatDType?, gSrc, gTmp, gReg] using hr
  have hval1 : σ₁'.cell (gTmp.addrAt [1]) = σ.cell (gSrc.addrAt [1]) := by
    have hr := Ops.threadCopyContract_read_at hrun1 rfl (idx := [1]) (by decide) (by decide)
    simpa [Ops.copyCell, Ops.floatDType?, gSrc, gTmp, gReg] using hr
  have hfr0 : σ₀'.cell otherAddr = σ.cell otherAddr := by
    refine hsound0.frame σ σ₀' hseg0 otherAddr ?_
    change otherAddr ∉ (Cursor.checkedEffectWithMixedCopy worker0 p0 emptyLayout threadLib).writes
      (p0.frame σ)
    simp only [Cursor.checkedEffectWithMixedCopy, Fx.seq, Fx.cond, Fx.ok,
      Cursor.effectWithMixedCopy, hpref0, show p0.pending = none from rfl, LocalWord.writeback,
      stmtsFx, hstmt0, invokeFx, show worker0.agent = thread0 from rfl, hc0 (p0.frame σ) rfl,
      applyContract, bind, Except.bind, show (p0.frame σ).memory = σ from rfl, hrun0,
      pure, Except.pure, hk0, Set.empty_union, Set.union_empty]
    intro hm
    obtain ⟨j, _, hj⟩ := List.mem_map.1 hm
    simp [Expr.Region.addrAt, gTmp, gReg, otherAddr] at hj
  have hfr1 : σ₁'.cell otherAddr = σ.cell otherAddr := by
    refine hsound1.frame σ σ₁' hseg1 otherAddr ?_
    change otherAddr ∉ (Cursor.checkedEffectWithMixedCopy worker1 p1 emptyLayout threadLib).writes
      (p1.frame σ)
    simp only [Cursor.checkedEffectWithMixedCopy, Fx.seq, Fx.cond, Fx.ok,
      Cursor.effectWithMixedCopy, hpref1, show p1.pending = none from rfl, LocalWord.writeback,
      stmtsFx, hstmt1, invokeFx, show worker1.agent = thread1 from rfl, hc1 (p1.frame σ) rfl,
      applyContract, bind, Except.bind, show (p1.frame σ).memory = σ from rfl, hrun1,
      pure, Except.pure, hk1, Set.empty_union, Set.union_empty]
    intro hm
    obtain ⟨j, _, hj⟩ := List.mem_map.1 hm
    simp [Expr.Region.addrAt, gTmp, gReg, otherAddr] at hj
  refine ⟨hsound0, hsound1, ⟨σ₀', hseg0, hval0, hfr0⟩, ⟨σ₁', hseg1, hval1, hfr1⟩, ?_, ?_⟩
  · show headEmission (((Cursor.effectWithMixedCopy worker0 p0 threadLib).run (p0.frame σ) >>=
        Cursor.cutAfterWithMixedCopy worker0 p0 emptyLayout).toOption.getD .finish) = _
    simp only [heff0, bind, Except.bind, hk0, Except.toOption, Option.getD, headEmission]
  · show headEmission (((Cursor.effectWithMixedCopy worker1 p1 threadLib).run (p1.frame σ) >>=
        Cursor.cutAfterWithMixedCopy worker1 p1 emptyLayout).toOption.getD .finish) = _
    simp only [heff1, bind, Except.bind, hk1, Except.toOption, Option.getD, headEmission]

/-- **P1b (Per-agent dispatch witness, remote trace + Segment 2 post-remote local copies):**
Continuing from `remotePushStmt` on thread 0 in the per-agent dispatch witness `mixedBody` (NOT a
race-free kernel: `tmp` is written by the Regime A stride-2 partition and read by `PeerCopyCut`
4-element chunks with no barrier between; no DRF claim, as race freedom of mixed bodies is a
launch-level obligation):
1. All 8 remote `PeerCopyCut` events emit plain loads `tmp[0..3]` (rank 1) and plain stores
   `dst[0..3]` (rank 2), clear reserved bindings, and resume at
   `[localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt]`.
2. Segment 2 executes BOTH `T.copy(src[0:4], loc_dst[0:4], src_pe=-1, dst_pe=-1)` (Regime B
   `localDstCopyContract`, updating thread 0's private `.local` buffer `loc_dst[0..3]`) AND plain
   `T.copy(src[0:8], tmp2[0:8])` (Regime A, updating `tmp2[0]`), preserves `otherAddr`, and stops
   at `T.sync_threads()`. -/
theorem pos_mixed_body_remote_trace_and_seg2 (σ : DistState) :
    let pRemote := Cursor.start (mkFrame0) [remotePushStmt, localBothNeg1ToLocalStmt,
      plainLocalCopyStmt, syncStmt] []
    let pAfter := Cursor.start (mkFrame0 σ) [localBothNeg1ToLocalStmt, plainLocalCopyStmt,
      syncStmt] []
    traceMixed worker0 [[intCell 10], [], [intCell 11], [], [intCell 12], [], [intCell 13], []]
        pRemote =
      ([(.access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 1, ⟨"tmp"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 1, ⟨"tmp"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 2⟩ .plain, .store (.of .int 12)),
        (.access .load ⟨.global 1, ⟨"tmp"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 3⟩ .plain, .store (.of .int 13))],
       some ([localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt], Bool.false)) ∧
    ∃ σ' ev, ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pAfter)).run σ =
        some σ' ∧
      (∀ i < 4, σ'.cell (locDst0.addrAt [i]) = σ.cell (gSrc4.addrAt [i])) ∧
      σ'.cell (gTmp2.addrAt [0]) = σ.cell (gSrc.addrAt [0]) ∧
      σ'.cell otherAddr = σ.cell otherAddr ∧
      SyncCut.blockEvent thread0 2 0 = .ok ev ∧
      headEmission ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok pAfter) σ) =
        some (thread0, ev, .noValue) := by
  refine ⟨by rfl', ?_⟩
  let pAfter := Cursor.start (mkFrame0 σ) [localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] []
  have hpref : Cursor.localPrefixWithMixedCopy pAfter =
      .ok [localBothNeg1ToLocalStmt, plainLocalCopyStmt] := rfl
  obtain ⟨ev, hev⟩ : ∃ ev, SyncCut.blockEvent thread0 2 0 = .ok ev := by
    have hok : (SyncCut.blockEvent thread0 2 0).isOk = Bool.true := rfl
    cases h : SyncCut.blockEvent thread0 2 0 with
    | ok ev => exact ⟨ev, rfl⟩
    | error _ => simp [h, Except.isOk, Except.toBool] at hok
  have hcut : ∀ f : Expr.Frame, f.names = scopedNames0 → f.fixed = [`peer_rank, `p1, `p2] →
      f.floats = none →
      Cursor.cutAfterWithMixedCopy worker0 pAfter emptyLayout f =
        .ok (.emitGroup ⟨thread0, ev, .noValue⟩ []
          (fun _ => .ok ((Cursor.start ⟨.single default, scopedNames0, [`peer_rank, `p1, `p2],
            none⟩ [] []).barrierNext syncStmt 0))) := by
    intro f hf hfx hfl
    have hrest : Cursor.restWithMixedCopy pAfter = [syncStmt] := rfl
    have hth : SyncCut.threadsOf scopedNames0 = .ok 2 := rfl
    have hph : SyncCut.phaseOf scopedNames0 = .ok 0 := rfl
    have hother : (Cursor.start f [] pAfter.signals).resolveCutWithMixedCopy syncStmt thread0
        emptyLayout = (Cursor.start f [] pAfter.signals).resolveCut syncStmt thread0 emptyLayout :=
      Cursor.resolveCutWithMixedCopy_other _ syncStmt thread0 emptyLayout rfl
    simp only [Cursor.cutAfterWithMixedCopy, show pAfter.terminal = none from rfl, hrest,
      show worker0.agent = thread0 from rfl]
    rw [hother]
    simp only [Cursor.resolveCut, Cursor.resolveBlockBarrier, Cursor.start, hf, hfx, hfl, hth,
      hph, hev, syncStmt, bind, Except.bind, pure, Except.pure]
    rfl
  have hcA : ∀ f : Expr.Frame, f.names = scopedNames0 →
      contractFor worker0.toContext f localBothNeg1ToLocalStmt thread0 threadLib =
        .ok (localDstCopyContract .triv thread0 gSrc4 locDst0) := by
    intro f hf; simp only [contractFor, hf]; rfl
  have hcB : ∀ f : Expr.Frame, f.names = scopedNames0 →
      contractFor worker0.toContext f plainLocalCopyStmt thread0 threadLib =
        .ok (Ops.threadCopyContract .triv thread0 gSrc gTmp2 0 2 1) := by
    intro f hf; simp only [contractFor, hf]; rfl
  have hadmA : localDstCopyAdmits thread0 gSrc4 locDst0 = Bool.true := by decide
  have hokB : Ops.ThreadCopyOk thread0 gSrc gTmp2 0 2 := ⟨by decide, rfl, rfl⟩
  have hrunA := Ops.Contract.run_eq_some_of_pre (σ := σ)
    (localDstCopyContract .triv thread0 gSrc4 locDst0) hadmA
  set σ₁ := (localDstCopyContract .triv thread0 gSrc4 locDst0).effect σ
  have hrunB := Ops.Contract.run_eq_some_of_pre (σ := σ₁)
    (Ops.threadCopyContract .triv thread0 gSrc gTmp2 0 2 1) hokB
  set σ₂ := (Ops.threadCopyContract .triv thread0 gSrc gTmp2 0 2 1).effect σ₁
  have hstmtA : stmtFx worker0 localBothNeg1ToLocalStmt threadLib =
      invokeFx worker0 localBothNeg1ToLocalStmt threadLib := rfl
  have hstmtB : stmtFx worker0 plainLocalCopyStmt threadLib =
      invokeFx worker0 plainLocalCopyStmt threadLib := rfl
  have heff : (Cursor.effectWithMixedCopy worker0 pAfter threadLib).run (pAfter.frame σ) =
      .ok { pAfter.frame σ with memory := σ₂ } := by
    simp only [Cursor.effectWithMixedCopy, hpref, show pAfter.pending = none from rfl,
      LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, hstmtA, hstmtB, invokeFx, bind, Except.bind,
      show worker0.agent = thread0 from rfl, hcA (pAfter.frame σ) rfl, applyContract,
      show (pAfter.frame σ).memory = σ from rfl, hrunA, pure, Except.pure,
      hcB { pAfter.frame σ with memory := σ₁ } rfl, hrunB]
  have hseg : ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pAfter)).run σ =
      some σ₂ := by
    change ((Cursor.checkedEffectWithMixedCopy worker0 pAfter emptyLayout threadLib).run
      (pAfter.frame σ)).toOption.map (·.memory) = some σ₂
    simp only [Cursor.checkedEffectWithMixedCopy, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heff,
      hcut { pAfter.frame σ with memory := σ₂ } rfl rfl rfl, Except.toOption, Option.map]
  have hlocVals : ∀ i < 4, σ₂.cell (locDst0.addrAt [i]) = σ.cell (gSrc4.addrAt [i]) := by
    intro i hi
    have h1 : σ₁.cell (locDst0.addrAt [i]) = σ.cell (gSrc4.addrAt [i]) := by
      have hr := localDstCopyContract_read_at hrunA rfl (idx := [i])
        (by simp [locDst0, locReg, Expr.Region.extents, Expr.denseAxes, Expr.inBounds, hi])
      simpa [Ops.copyCell, Ops.floatDType?, gSrc4, locDst0, gReg, locReg] using hr
    have h2 : σ₂.cell (locDst0.addrAt [i]) = σ₁.cell (locDst0.addrAt [i]) := by
      refine (Ops.threadCopyContract_sound .triv thread0 gSrc gTmp2 0 2 1).frame hrunB fun hw => ?_
      obtain ⟨j, _, hj⟩ := List.mem_map.1 hw
      simp [Expr.Region.addrAt, gTmp2, gReg, locDst0, locReg] at hj
    exact h2.trans h1
  have htmp2Val : σ₂.cell (gTmp2.addrAt [0]) = σ.cell (gSrc.addrAt [0]) := by
    have hr := Ops.threadCopyContract_read_at hrunB rfl (idx := [0]) (by decide) (by decide)
    have hsrcUnch : σ₁.cell (gSrc.addrAt [0]) = σ.cell (gSrc.addrAt [0]) := by
      refine localDstCopyContract_frame hrunA fun hm => ?_
      obtain ⟨idx, _, heq⟩ := List.mem_map.1 (Expr.mem_cells.1 hm)
      simp [Expr.Region.addrAt, locDst0, locReg, gSrc, gReg] at heq
    simpa [Ops.copyCell, Ops.floatDType?, gSrc, gTmp2, gReg, hsrcUnch] using hr
  have hfr : σ₂.cell otherAddr = σ.cell otherAddr := by
    have h1 : σ₁.cell otherAddr = σ.cell otherAddr := by
      refine localDstCopyContract_frame hrunA fun hm => ?_
      obtain ⟨idx, _, heq⟩ := List.mem_map.1 (Expr.mem_cells.1 hm)
      simp [Expr.Region.addrAt, locDst0, locReg, otherAddr] at heq
    have h2 : σ₂.cell otherAddr = σ₁.cell otherAddr := by
      refine (Ops.threadCopyContract_sound .triv thread0 gSrc gTmp2 0 2 1).frame hrunB fun hw => ?_
      obtain ⟨j, _, hj⟩ := List.mem_map.1 hw
      simp [Expr.Region.addrAt, gTmp2, gReg, otherAddr] at hj
    exact h2.trans h1
  refine ⟨σ₂, ev, hseg, hlocVals, htmp2Val, hfr, hev, ?_⟩
  show headEmission (((Cursor.effectWithMixedCopy worker0 pAfter threadLib).run (pAfter.frame σ) >>=
    Cursor.cutAfterWithMixedCopy worker0 pAfter emptyLayout).toOption.getD .finish) = _
  simp only [heff, bind, Except.bind,
    hcut { pAfter.frame σ with memory := σ₂ } rfl rfl rfl, Except.toOption, Option.getD,
    headEmission]

/-- **P1c (W1 No-SyncEdge witness for `resolveCutWithMixedCopy`):**
The remote `T.copy` emission produced by `Cursor.resolveCutWithMixedCopy` satisfies `CASGroup`
and never participates in any `SyncEdge`. -/
theorem pos_mixed_no_syncEdge_witness :
    let q := Cursor.start (mkFrame0) [syncStmt] []
    ∃ k, q.resolveCutWithMixedCopy remotePushStmt thread0 emptyLayout =
        .ok (.emitGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ [] k) ∧
      CASGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ [] ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain) x ∧
        ¬ SyncEdge reach p x (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain) := by
  let q := Cursor.start (mkFrame0) [syncStmt] []
  have hstep : q.resolveCutWithMixedCopy remotePushStmt thread0 emptyLayout =
      .ok (.emitGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ []
        (PeerCopyCut.loadResult .int (q.peerCopyNext remotePushStmt 1))) := by
    rfl'
  obtain ⟨-, hcas, -, -, hno⟩ := Cursor.resolveCutWithMixedCopy_no_syncEdge hstep
  exact ⟨_, hstep, hcas, hno⟩

/-! ## 3. Positive Mixed-Body Witnesses (`Nested.programWithMixedCopy` & `Nested.threadLaunchAtWithMixedCopy`) -/

private def launchTensors0 : List (Name × Expr.Scalar) :=
  [(`src, .region gSrc),
   (`tmp, .region gTmp),
   (`tmp2, .region gTmp2),
   (`dst, .region gDst),
   (`loc_dst, .region locDst0)]

private def scaleArgs0 : ScaleArgs where
  rank := 1
  numRanks := 4
  cta := cta1
  grid := [1]
  binders := [`bx]
  threads := [2, 1, 1]
  threadCoord := [0, 0, 0]
  support := Ops.supportConservative
  tensors := launchTensors0

private def launchStartCursor0 : Cursor :=
  Cursor.start ⟨.single default, (`bx, .integer 0) :: launchTensors0,
      launchTensors0.map Prod.fst ++ [`bx], none⟩
    (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) []

/-- **P2 (`Nested.programWithMixedCopy` and `Nested.threadLaunchAtWithMixedCopy`):**
1. Branch-nested mixed body `if true: T.copy(src, tmp, dst_pe=-1); T.copy(tmp, dst, dst_pe=peer_rank)`
   executes via `Nested.programWithMixedCopy` with `FootprintSound`, updates `tmp[0]`, and emits
   the remote `PeerCopyCut` load of `tmp[0]`.
2. Full per-thread launch `Nested.threadLaunchAtWithMixedCopy` on `mixedBody` starts thread 0
   cleanly at `launchStartCursor0`, has `FootprintSound` on the un-normalized mixed cursor
   `pMixed0`, executes the literal `-1` `T.copy` in Segment 1 with exact cell update and frame
   preservation (`threadLaunchAtWithMixedCopy_frame`), and emits the remote `PeerCopyCut` load
   at `next`. -/
theorem pos_nested_and_threadLaunchAt_mixed_witness (env : Dist.Launch Unit) (σ₀ σ : DistState)
    (hRanks : σ₀.numRanks = 4) :
    let branchBody : List Statement := [.branch (.boolean Bool.true) [localDstNeg1Stmt, remotePushStmt] []]
    let pBranch := Cursor.start (mkFrame0 σ) branchBody []
    let pMixed0 := Cursor.start (mkFrame0 σ) mixedBody []
    let L := Nested.threadLaunchAtWithMixedCopy plan2 env σ₀
      (fun a => if a = thread0 then some scaleArgs0 else none) mixedBody []
    ((Nested.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pBranch)).FootprintSound ∧
    headEmission ((Nested.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok pBranch) σ) =
      some (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue) ∧
    (L.start thread0 = some (.ok launchStartCursor0) ∧
      ((L.program thread0).segment (.ok pMixed0)).FootprintSound ∧
      (∃ σ', ((L.program thread0).segment (.ok pMixed0)).run σ = some σ' ∧
        σ'.cell (gTmp.addrAt [0]) = σ.cell (gSrc.addrAt [0]) ∧
        σ'.cell otherAddr = σ.cell otherAddr) ∧
      headEmission ((L.program thread0).next (.ok pMixed0) σ) =
        some (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue)) := by
  let branchBody : List Statement := [.branch (.boolean Bool.true) [localDstNeg1Stmt, remotePushStmt] []]
  let pBranch := Cursor.start (mkFrame0 σ) branchBody []
  let pMixed0 := Cursor.start (mkFrame0 σ) mixedBody []
  let L := Nested.threadLaunchAtWithMixedCopy plan2 env σ₀
    (fun a => if a = thread0 then some scaleArgs0 else none) mixedBody []
  have hsoundB : ((Nested.programWithMixedCopy worker0 emptyLayout threadLib).segment
      (.ok pBranch)).FootprintSound :=
    Nested.programWithMixedCopy_thread_sound plan2 (fun _ h => by cases h) emptyLayout (.ok pBranch)
      (fun p hp => by cases hp; exact scoped0)
  have hnextB : headEmission ((Nested.programWithMixedCopy worker0 emptyLayout threadLib).next
      (.ok pBranch) σ) =
      some (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue) := by
    let c1 : Statement := copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8)
    have hc0 : contractFor worker0.toContext (mkFrame0 σ) c1 thread0 threadLib =
        .ok (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) := rfl
    have hok0 : Ops.ThreadCopyOk thread0 gSrc gTmp 0 2 := ⟨by decide, rfl, rfl⟩
    have hrun0 := Ops.Contract.run_eq_some_of_pre (σ := σ)
      (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) hok0
    set σ₀' := (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1).effect σ
    let qB := Cursor.start (mkFrame0) [] []
    have hk : (Nested.resume (LocalNormalCopy.normalizeCursor pBranch) [remotePushStmt]).cutAfterWith
          Cursor.resolveCutWithMixedCopy worker0 emptyLayout { mkFrame0 σ with memory := σ₀' } =
        .ok (.emitGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ []
          (PeerCopyCut.loadResult .int (qB.peerCopyNext remotePushStmt 1))) := by
      rw [Cursor.cutAfterWith_memory]
      rfl'
    have hwalk : (Nested.walkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout
        (LocalNormalCopy.normalizeCursor pBranch) threadLib).run
        ((LocalNormalCopy.normalizeCursor pBranch).frame σ) =
        .ok ({ mkFrame0 σ with memory := σ₀' }, [remotePushStmt]) := by
      let pBN := LocalNormalCopy.normalizeCursor pBranch
      have hnest : Macro.anyNestedList (Cursor.site pBN.signals) pBN.code = Bool.true := by
        change Macro.anyNestedList (Cursor.site [])
          (Cursor.start (mkFrame0) (LocalNormalCopy.normalizeLocalNormalCopyBody branchBody) []).code =
          Bool.true
        rfl'
      have hnorm : pBN.todo = [.branch (.boolean Bool.true) [c1, remotePushStmt] []] := rfl
      have hpend : pBN.pending = none := rfl
      have hsig : pBN.signals = [] := rfl
      have hfr : pBN.frame σ = mkFrame0 σ := rfl
      have hstep0 : (Nested.walkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN threadLib).run
            (pBN.frame σ) =
          (Nested.walkS worker0 [] (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
            (.branch (.boolean Bool.true) [c1, remotePushStmt] []) []
            (.leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN []) [])
            threadLib).run (mkFrame0 σ) := by
        unfold Nested.walkWith
        rw [if_pos hnest]
        simp only [Walk.seq, hpend, LocalWord.writeback, Fx.ok,
          bind, Except.bind, hnorm, hsig, hfr, Nested.walkL, List.nil_append]
      rw [hstep0]
      have hbr := Nested.walkS_branch_lib (ctx := worker0) (signals := [])
        (chk := Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
        (c := .boolean Bool.true) (yes := [c1, remotePushStmt]) (no := []) (after := [])
        (K := .leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN []) [])
        threadLib rfl (by rfl') (mkFrame0 σ)
      rw [hbr]
      have heval : Expr.eval (mkFrame0 σ) (.boolean Bool.true) = .ok (.boolean Bool.true) := by
        simp [Expr.eval]; rfl
      simp only [heval, bind, Except.bind, ↓reduceIte]
      have hwalk1 : (Nested.walkL worker0 []
            (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
            [c1, remotePushStmt] []
            (.leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN []) [])
            threadLib).run (mkFrame0 σ) =
          (stmtFx worker0 c1 threadLib).run (mkFrame0 σ) >>= fun f' =>
            (Walk.leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN
              [remotePushStmt]) [remotePushStmt]).run f' := by
        have hs1 : Nested.walkS worker0 []
              (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
              c1 [remotePushStmt]
              (Nested.walkS worker0 []
                (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
                remotePushStmt []
                (.leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN []) [])
                threadLib)
              threadLib =
            Walk.seq (stmtFx worker0 c1 threadLib)
              (.leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN
                [remotePushStmt]) [remotePushStmt]) := by
          have hr1 : Nested.walkS worker0 []
                (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
                remotePushStmt []
                (.leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN []) [])
                threadLib =
              .leaf (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN
                [remotePushStmt]) [remotePushStmt] := by
            show Nested.plain worker0 []
              (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
              remotePushStmt [] _ threadLib = _
            simp only [Nested.plain, show Cursor.site [] remotePushStmt = Bool.true from rfl,
              ↓reduceIte]
          rw [hr1]
          show Nested.plain worker0 []
            (Nested.checkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout pBN)
            c1 [remotePushStmt] _ threadLib = _
          simp only [Nested.plain, show Cursor.site [] c1 = Bool.false from rfl,
            show Macro.anyNested (Cursor.site []) c1 = Bool.false from rfl,
            Bool.false_eq_true, ↓reduceIte]
        simp only [Nested.walkL, List.append_nil, hs1, Walk.seq]
      rw [hwalk1]
      have hstmt : (stmtFx worker0 c1 threadLib).run (mkFrame0 σ) =
          .ok { mkFrame0 σ with memory := σ₀' } := by
        change (invokeFx worker0 c1 threadLib).run (mkFrame0 σ) = _
        simp only [invokeFx, show worker0.agent = thread0 from rfl, hc0, applyContract,
          bind, Except.bind, show (mkFrame0 σ).memory = σ from rfl, hrun0, pure, Except.pure]
      rw [hstmt]
      have hk' : (Nested.resume pBN [remotePushStmt]).cutAfterWith
            Cursor.resolveCutWithMixedCopy worker0 emptyLayout { mkFrame0 σ with memory := σ₀' } =
          .ok (.emitGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ []
            (PeerCopyCut.loadResult .int (qB.peerCopyNext remotePushStmt 1))) := hk
      simp only [bind, Except.bind, Walk.leaf, Nested.checkWith, Functor.map, Except.map, hk']
    show headEmission (((Nested.walkWith Cursor.resolveCutWithMixedCopy worker0 emptyLayout
      (LocalNormalCopy.normalizeCursor pBranch) threadLib).run
      ((LocalNormalCopy.normalizeCursor pBranch).frame σ) >>= fun fr =>
        (Nested.resume (LocalNormalCopy.normalizeCursor pBranch) fr.2).cutAfterWith
          Cursor.resolveCutWithMixedCopy worker0 emptyLayout fr.1).toOption.getD .finish) = _
    simp only [hwalk, bind, Except.bind, hk, Except.toOption, Option.getD, headEmission]
  have hstart : L.start thread0 = some (.ok launchStartCursor0) := by
    have hu : ThreadReturn.uniformCheck (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) = .ok () := by rfl'
    have hpre : Nested.preLowerBody scaleArgs0 (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) =
        .ok (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) := by rfl'
    have hgen : Nested.generatedStart scaleArgs0 σ₀ (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) [] none =
        scaleArgs0.initialCursor σ₀ (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) [] none :=
      Nested.generatedStart_none hpre (by rfl') (by rfl') (by rfl')
    have hframe : scaleArgs0.toExecFrame σ₀ none =
        .ok ⟨σ₀, (`bx, .integer 0) :: launchTensors0, launchTensors0.map Prod.fst ++ [`bx], none⟩ := by
      have hv : scaleArgs0.valid = Bool.true := by decide
      simp only [ScaleArgs.toExecFrame, hv, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        show scaleArgs0.numRanks = 4 from rfl, hRanks, bne_self_eq_false]
      rfl
    have hinit : scaleArgs0.initialCursor σ₀ (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) [] none =
        .ok launchStartCursor0 := by
      simp only [ScaleArgs.initialCursor, hframe, bind, Except.bind]
      rfl'
    simp only [L, Nested.threadLaunchAtWithMixedCopy, hu, if_true, Option.map_some,
      show thread0 = scaleArgs0.threadAgent from rfl, hgen, hinit]
  have hfpL : ((L.program thread0).segment (.ok pMixed0)).FootprintSound :=
    Nested.threadLaunchAtWithMixedCopy_footprints thread0 (.ok pMixed0) fun a p ha hp => by
      simp only [if_true] at ha; cases ha; cases hp
      have hta : scaleArgs0.threadAgent = thread0 := rfl
      rw [hta]; exact scoped0
  have hprogL : L.program thread0 = Unroll.programWithMixedCopy scaleArgs0.worker scaleArgs0.signalRegion
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2) :=
    Nested.threadLaunchAtWithMixedCopy_program (a := scaleArgs0)
      (by rw [if_pos (show scaleArgs0.threadAgent = thread0 from rfl)])
  let pNorm := LocalNormalCopy.normalizeCursor pMixed0
  have hflat : Macro.anyNestedList (Cursor.site pNorm.signals) pNorm.code = Bool.false := by
    change Macro.anyNestedList (Cursor.site [])
      (Cursor.start (mkFrame0) (LocalNormalCopy.normalizeLocalNormalCopyBody mixedBody) []).code =
      Bool.false
    rfl'
  have hcStart : contractFor scaleArgs0.worker.toContext (pNorm.frame σ)
      (copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8)) thread0
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2) =
      .ok (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) := rfl
  have hok0 : Ops.ThreadCopyOk thread0 gSrc gTmp 0 2 := ⟨by decide, rfl, rfl⟩
  have hrun0 := Ops.Contract.run_eq_some_of_pre (σ := σ)
    (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) hok0
  set σ₀' := (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1).effect σ
  have hprefN : pNorm.localPrefix = .ok [copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8)] := rfl
  have hpendN : pNorm.pending = none := rfl
  let qL := Cursor.start (mkFrame0)
    (LocalNormalCopy.normalizeLocalNormalCopyBody [localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt]) []
  have hkN : pNorm.cutAfterWith Cursor.resolveCutWithMixedCopy scaleArgs0.worker
        scaleArgs0.signalRegion { pNorm.frame σ with memory := σ₀' } =
      .ok (.emitGroup ⟨thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue⟩ []
        (PeerCopyCut.loadResult .int (qL.peerCopyNext remotePushStmt 1))) := by
    rw [Cursor.cutAfterWith_memory]
    rfl'
  have heffN : (pNorm.effect scaleArgs0.worker
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2)).run (pNorm.frame σ) =
      .ok { pNorm.frame σ with memory := σ₀' } := by
    have hstmt : stmtFx scaleArgs0.worker (copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8))
        (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
          scaleArgs0.worker.rounding plan2) =
        invokeFx scaleArgs0.worker (copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8))
        (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
          scaleArgs0.worker.rounding plan2) := rfl
    simp only [Cursor.effect, hprefN, hpendN, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx,
      hstmt, invokeFx, bind, Except.bind, show scaleArgs0.worker.agent = thread0 from rfl,
      hcStart, applyContract, show (pNorm.frame σ).memory = σ from rfl, hrun0, pure, Except.pure]
  have hchkN : (pNorm.checkedEffectWith Cursor.resolveCutWithMixedCopy scaleArgs0.worker
      scaleArgs0.signalRegion
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2)).run (pNorm.frame σ) =
      .ok { pNorm.frame σ with memory := σ₀' } := by
    simp only [Cursor.checkedEffectWith, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heffN, hkN]
  have hsegL : ((L.program thread0).segment (.ok pMixed0)).run σ = some σ₀' := by
    rw [hprogL]
    change (Prod.fst <$> (Unroll.walkWith Cursor.resolveCutWithMixedCopy scaleArgs0.worker
      scaleArgs0.signalRegion pNorm
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2)).run (pNorm.frame σ)).toOption.map (·.memory) = some σ₀'
    simp only [Unroll.walkWith, hflat, Bool.false_eq_true, ↓reduceIte, Nested.flatWith,
      Functor.map, Except.map, hchkN, Except.toOption, Option.map]
  have hvalL : σ₀'.cell (gTmp.addrAt [0]) = σ.cell (gSrc.addrAt [0]) := by
    have hr := Ops.threadCopyContract_read_at hrun0 rfl (idx := [0]) (by decide) (by decide)
    simpa [Ops.copyCell, Ops.floatDType?, gSrc, gTmp, gReg] using hr
  have hfrL : σ₀'.cell otherAddr = σ.cell otherAddr := by
    refine Nested.threadLaunchAtWithMixedCopy_frame
      (fun a p ha hp => by
        simp only [if_true] at ha; cases ha; cases hp
        have hta : scaleArgs0.threadAgent = thread0 := rfl
        rw [hta]; exact scoped0) hsegL ?_
    rw [hprogL]
    change otherAddr ∉ (Unroll.walkWith Cursor.resolveCutWithMixedCopy scaleArgs0.worker
      scaleArgs0.signalRegion pNorm
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2)).writes (pNorm.frame σ)
    simp only [Unroll.walkWith, hflat, Bool.false_eq_true, ↓reduceIte, Nested.flatWith,
      Cursor.checkedEffectWith, Fx.seq, Fx.cond, Fx.ok, Cursor.effect, hprefN, hpendN,
      LocalWord.writeback, stmtsFx,
      show stmtFx scaleArgs0.worker (copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8))
        (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
          scaleArgs0.worker.rounding plan2) =
        invokeFx scaleArgs0.worker (copyStmt (slice1 `src 0 8) (slice1 `tmp 0 8))
        (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
          scaleArgs0.worker.rounding plan2) from rfl,
      invokeFx, show scaleArgs0.worker.agent = thread0 from rfl, hcStart, applyContract,
      bind, Except.bind, show (pNorm.frame σ).memory = σ from rfl, hrun0, pure, Except.pure,
      hkN, Set.empty_union, Set.union_empty]
    intro hm
    obtain ⟨j, _, hj⟩ := List.mem_map.1 hm
    simp [Expr.Region.addrAt, gTmp, gReg, otherAddr] at hj
  have hnextL : headEmission ((L.program thread0).next (.ok pMixed0) σ) =
      some (thread0, .access .load ⟨.global 1, ⟨"tmp"⟩, 0⟩ .plain, .noValue) := by
    rw [hprogL]
    change headEmission (((Unroll.walkWith Cursor.resolveCutWithMixedCopy scaleArgs0.worker
      scaleArgs0.signalRegion pNorm
      (Cursor.threadLibraryWithMixedCopy scaleArgs0.worker.mode scaleArgs0.worker.support
        scaleArgs0.worker.rounding plan2)).run (pNorm.frame σ) >>= fun fr =>
      Unroll.cutInWith Cursor.resolveCutWithMixedCopy scaleArgs0.worker scaleArgs0.signalRegion
        (Nested.resume pNorm fr.2) fr.1).toOption.getD .finish) = _
    simp only [Unroll.walkWith, hflat, Bool.false_eq_true, ↓reduceIte, Nested.flatWith,
      Functor.map, Except.map, hchkN, bind, Except.bind, Unroll.cutInWith_rest, hkN,
      Except.toOption, Option.getD, headEmission]
  exact ⟨hsoundB, hnextB, hstart, hfpL, ⟨σ₀', hsegL, hvalL, hfrL⟩, hnextL⟩

/-- **P3 (Exact frozen agreement):** on a body containing neither `T.copy` nor `T.atomic_add`,
`Cursor.programWithMixedCopy` and `Nested.programWithMixedCopy` agree identically with frozen
`Cursor.program` and `Nested.program`. -/
theorem pos_frozen_agreement_no_copy_or_atomic_add :
    let body : List Statement := [.assign (.variable `z) (.integer 1), syncStmt]
    let p := Cursor.start (mkFrame0) body []
    let lib := Ops.libraryAt worker0.mode worker0.support worker0.rounding
    (Cursor.programWithMixedCopy worker0 emptyLayout lib).segment (.ok p) =
        (Cursor.program worker0 emptyLayout lib).segment (.ok p) ∧
      (Nested.programWithMixedCopy worker0 emptyLayout lib).segment (.ok p) =
        (Nested.program worker0 emptyLayout lib).segment (.ok p) := by
  have hno : Macro.anyNestedList MixedCopyDispatch.isCopyOrAtomicAdd
      [.assign (.variable `z) (.integer 1), syncStmt] = Bool.false := by decide
  exact ⟨(Cursor.programWithMixedCopy_eq_program_of_noCopyOrAtomicAdd worker0 emptyLayout _ hno).1,
         (Nested.programWithMixedCopy_eq_program_of_noCopyOrAtomicAdd worker0 emptyLayout _ hno).1⟩

/-- **P4 (`PeerCopyCut`-only body agreement witness):**
On a `PeerCopyCut`-only body (`[remotePushStmt, syncStmt]`) and a branch-nested `PeerCopyCut`-only
body, `MixedCopyDispatch` agrees identically (`segment`, `next`, and launch `start`) with
`PeerCopyCut` at `Cursor` (both CTA default and per-thread libraries), `Nested`, `Unroll`, and
`Nested.threadLaunchAtWithMixedCopy` vs `Nested.threadLaunchAtWithPeerCopy`. -/
theorem pos_peerCopy_only_agreement_witness (env : Dist.Launch Unit) (σ₀ σ : DistState) :
    let peerOnlyBody : List Statement := [remotePushStmt, syncStmt]
    let peerBranchBody : List Statement := [.branch (.boolean Bool.true) [remotePushStmt] [syncStmt]]
    let pFlat := Cursor.start (mkFrame0 σ) peerOnlyBody []
    let pBranch := Cursor.start (mkFrame0 σ) peerBranchBody []
    let threads : Agent → Option ScaleArgs := fun a => if a = thread0 then some scaleArgs0 else none
    let lMixed := Nested.threadLaunchAtWithMixedCopy plan2 env σ₀ threads peerOnlyBody []
    let lPeer := Nested.threadLaunchAtWithPeerCopy plan2 env σ₀ threads peerOnlyBody []
    Macro.anyNestedList isLocalNormalCopyStmt peerOnlyBody = Bool.false ∧
    Macro.anyNestedList isLocalNormalCopyStmt peerBranchBody = Bool.false ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout).segment (.ok pFlat) =
      (Cursor.programWithPeerCopy worker0 emptyLayout).segment (.ok pFlat) ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout).next (.ok pFlat) σ =
      (Cursor.programWithPeerCopy worker0 emptyLayout).next (.ok pFlat) σ ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pFlat) =
      (Cursor.programWithPeerCopy worker0 emptyLayout
        (Ops.threadLibraryAt worker0.mode worker0.support worker0.rounding plan2)).segment (.ok pFlat) ∧
    (Nested.programWithMixedCopy worker0 emptyLayout).segment (.ok pBranch) =
      (Nested.programWithPeerCopy worker0 emptyLayout).segment (.ok pBranch) ∧
    (Nested.programWithMixedCopy worker0 emptyLayout).next (.ok pBranch) σ =
      (Nested.programWithPeerCopy worker0 emptyLayout).next (.ok pBranch) σ ∧
    (Unroll.programWithMixedCopy worker0 emptyLayout).segment (.ok pBranch) =
      (Unroll.programWithPeerCopy worker0 emptyLayout).segment (.ok pBranch) ∧
    (Unroll.programWithMixedCopy worker0 emptyLayout).next (.ok pBranch) σ =
      (Unroll.programWithPeerCopy worker0 emptyLayout).next (.ok pBranch) σ ∧
    lMixed.start = lPeer.start ∧
    (lMixed.program thread0).segment (.ok pFlat) = (lPeer.program thread0).segment (.ok pFlat) ∧
    (lMixed.program thread0).next (.ok pFlat) σ = (lPeer.program thread0).next (.ok pFlat) σ := by
  have hFlat : Macro.anyNestedList isLocalNormalCopyStmt [remotePushStmt, syncStmt] = Bool.false := by
    decide
  have hBranch : Macro.anyNestedList isLocalNormalCopyStmt
      [.branch (.boolean Bool.true) [remotePushStmt] [syncStmt]] = Bool.false := by
    decide
  have hCur := Cursor.programWithMixedCopy_eq_peerCopy worker0 emptyLayout
    (p := Cursor.start (mkFrame0 σ) [remotePushStmt, syncStmt] []) hFlat
  have hCurTh := Cursor.programWithMixedCopy_eq_peerCopy_thread worker0 emptyLayout plan2
    (p := Cursor.start (mkFrame0 σ) [remotePushStmt, syncStmt] []) hFlat
  have hNest := Nested.programWithMixedCopy_eq_peerCopy worker0 emptyLayout
    (p := Cursor.start (mkFrame0 σ) [.branch (.boolean Bool.true) [remotePushStmt] [syncStmt]] []) hBranch
  have hUnr := Unroll.programWithMixedCopy_eq_peerCopy worker0 emptyLayout
    (p := Cursor.start (mkFrame0 σ) [.branch (.boolean Bool.true) [remotePushStmt] [syncStmt]] []) hBranch
  have hLaunch := Nested.threadLaunchAtWithMixedCopy_eq_peerCopy plan2 env σ₀
    (fun a => if a = thread0 then some scaleArgs0 else none) [] none hFlat
  have hLProg := hLaunch.2 thread0 (.ok (Cursor.start (mkFrame0 σ) [remotePushStmt, syncStmt] []))
    (fun p hp => by cases hp; exact hFlat)
  exact ⟨hFlat, hBranch, hCur.1, hCur.2 σ, hCurTh.1, hNest.1, hNest.2 σ, hUnr.1, hUnr.2 σ,
    hLaunch.1, hLProg.1, hLProg.2 σ⟩

/-- **P5 (`LocalNormalCopy`-only body agreement witness):**
On a `LocalNormalCopy`-only body combining literal `-1` Regime A, literal `-1` Regime B, plain
`T.copy`, and `T.sync_threads()`, plus a branch-nested `LocalNormalCopy`-only body (and a body
containing `T.atomic_add`), `MixedCopyDispatch` agrees identically (`segment` and `next`) with
`LocalNormalCopy` across `Cursor` (`LocalNormalCopy.cursorProgram`), `Nested`, `Unroll`, and
per-thread launch (`LocalNormalCopy.threadLaunchWithLocalNormalCopy`). -/
theorem pos_localNormalCopy_only_agreement_witness (env : Dist.Launch Unit) (σ₀ σ : DistState) :
    let localOnlyBody : List Statement :=
      [localDstNeg1Stmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt]
    let localBranchBody : List Statement :=
      [.branch (.boolean Bool.true) [localDstNeg1Stmt, syncStmt] [plainLocalCopyStmt]]
    let atomLocalBody : List Statement :=
      [localDstNeg1Stmt, .invoke `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)]]
    let pFlat := Cursor.start (mkFrame0 σ) localOnlyBody []
    let pBranch := Cursor.start (mkFrame0 σ) localBranchBody []
    let pAtom := Cursor.start (mkFrame0 σ) atomLocalBody []
    let threads : Agent → Option ScaleArgs := fun a => if a = thread0 then some scaleArgs0 else none
    let lMixed := Nested.threadLaunchAtWithMixedCopy plan2 env σ₀ threads localOnlyBody []
    let lLocal := LocalNormalCopy.threadLaunchWithLocalNormalCopy plan2 env σ₀ threads localOnlyBody []
    Macro.anyNestedList isRemotePeerCopyStmt localOnlyBody = Bool.false ∧
    Macro.anyNestedList isRemotePeerCopyStmt localBranchBody = Bool.false ∧
    Macro.anyNestedList isRemotePeerCopyStmt atomLocalBody = Bool.false ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pFlat) =
      (LocalNormalCopy.cursorProgram worker0 emptyLayout threadLib).segment (.ok pFlat) ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok pFlat) σ =
      (LocalNormalCopy.cursorProgram worker0 emptyLayout threadLib).next (.ok pFlat) σ ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pAtom) =
      (LocalNormalCopy.cursorProgram worker0 emptyLayout threadLib).segment (.ok pAtom) ∧
    (Cursor.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok pAtom) σ =
      (LocalNormalCopy.cursorProgram worker0 emptyLayout threadLib).next (.ok pAtom) σ ∧
    (Nested.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pBranch) =
      (Nested.program worker0 emptyLayout threadLib).segment (.ok (LocalNormalCopy.normalizeCursor pBranch)) ∧
    (Nested.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok pBranch) σ =
      (Nested.program worker0 emptyLayout threadLib).next (.ok (LocalNormalCopy.normalizeCursor pBranch)) σ ∧
    (Unroll.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok pBranch) =
      (Unroll.program worker0 emptyLayout threadLib).segment (.ok (LocalNormalCopy.normalizeCursor pBranch)) ∧
    (Unroll.programWithMixedCopy worker0 emptyLayout threadLib).next (.ok pBranch) σ =
      (Unroll.program worker0 emptyLayout threadLib).next (.ok (LocalNormalCopy.normalizeCursor pBranch)) σ ∧
    (lMixed.program thread0).segment (.ok pFlat) =
      (lLocal.program thread0).segment (.ok (LocalNormalCopy.normalizeCursor pFlat)) ∧
    (lMixed.program thread0).next (.ok pFlat) σ =
      (lLocal.program thread0).next (.ok (LocalNormalCopy.normalizeCursor pFlat)) σ := by
  have hFlat : Macro.anyNestedList isRemotePeerCopyStmt
      [localDstNeg1Stmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] = Bool.false := by
    decide
  have hBranch : Macro.anyNestedList isRemotePeerCopyStmt
      [.branch (.boolean Bool.true) [localDstNeg1Stmt, syncStmt] [plainLocalCopyStmt]] = Bool.false := by
    decide
  have hAtom : Macro.anyNestedList isRemotePeerCopyStmt
      [localDstNeg1Stmt, .invoke `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)]] = Bool.false := by
    decide
  have hCur := Cursor.programWithMixedCopy_eq_localNormalCopy worker0 emptyLayout threadLib
    (p := Cursor.start (mkFrame0 σ)
      [localDstNeg1Stmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] []) hFlat
  have hCurAtom := Cursor.programWithMixedCopy_eq_localNormalCopy worker0 emptyLayout threadLib
    (p := Cursor.start (mkFrame0 σ)
      [localDstNeg1Stmt, .invoke `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)]] []) hAtom
  have hNest := Nested.programWithMixedCopy_eq_localNormalCopy worker0 emptyLayout threadLib
    (p := Cursor.start (mkFrame0 σ)
      [.branch (.boolean Bool.true) [localDstNeg1Stmt, syncStmt] [plainLocalCopyStmt]] []) hBranch
  have hUnr := Unroll.programWithMixedCopy_eq_localNormalCopy worker0 emptyLayout threadLib
    (p := Cursor.start (mkFrame0 σ)
      [.branch (.boolean Bool.true) [localDstNeg1Stmt, syncStmt] [plainLocalCopyStmt]] []) hBranch
  have hNoLoop : Macro.anyNestedList (Unroll.loopHides [])
      (LocalNormalCopy.normalizeLocalNormalCopyBody
        [localDstNeg1Stmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt]) = Bool.false := by
    decide
  have hLaunch := Nested.threadLaunchAtWithMixedCopy_program_eq_localNormalCopy plan2 env σ₀
    (fun a => if a = thread0 then some scaleArgs0 else none)
    [localDstNeg1Stmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] [] none thread0
    (p := Cursor.start (mkFrame0 σ)
      [localDstNeg1Stmt, localBothNeg1ToLocalStmt, plainLocalCopyStmt, syncStmt] [])
    hFlat (.inl hNoLoop)
  exact ⟨hFlat, hBranch, hAtom, hCur.1, hCur.2 σ, hCurAtom.1, hCurAtom.2 σ, hNest.1, hNest.2 σ,
    hUnr.1, hUnr.2 σ, hLaunch.1, hLaunch.2 σ⟩

/-! ## 4. Fail-Closed Negative Controls (Exact Refusal Strings) -/

private noncomputable def cutOf (s : Statement) (a : Agent := thread0) : Except String Unit :=
  match (Cursor.start (mkFrame0) [] []).resolveCutWithMixedCopy s a emptyLayout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-- **N1 (Remote `T.copy` -> exact `PeerCopyCut` refusal strings, not `LocalNormalCopy`):**
unaligned offset, CTA agent, two remote PEs, and remote shared/TMA all produce `PeerCopyCut`'s
exact refusal strings. -/
theorem neg_remote_peer_copy_exact_refusals :
    cutOf (copyStmt (slice1 `src 2 6) (slice1 `dst 0 4) [.keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy offset is not 16-byte aligned" ∧
    cutOf remotePushStmt ctaAgent =
      .error "peer copy needs a thread agent" ∧
    cutOf (copyStmt (slice1 `src 0 4) (slice1 `dst 0 4)
        [.keyword `src_pe (.ident `p1), .keyword `dst_pe (.ident `p2)]) =
      .error "SIMT remote copy cannot specify both src_pe and dst_pe" ∧
    cutOf (copyStmt (slice1 `src 0 4) (slice1 `sh_dst 0 4) [.keyword `src_pe (.ident `peer_rank)]) =
      .error "remote T.copy to or from shared memory may lower to TMA (E-TS4)" :=
  ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- **N2 (Literal `-1` `T.copy` into `T.alloc_var` / 1-element `.local` -> exact
`LocalNormalCopy.threadLocalSingletonDstRefusal`, not `PeerCopyCut`):**
classified as `isLocalNormalCopyStmt = true`, `siteWithMixedCopy = false`, refused by
`threadLib` with `threadLocalSingletonDstRefusal`, and fails closed in `Cursor.programWithMixedCopy`. -/
theorem neg_local_neg1_alloc_var_refused (σ : DistState) :
    let s1 := copyStmt (.ident `src1) (.ident `var0) [.keyword `dst_pe negOne]
    let s2 := copyStmt (.ident `src1) (.ident `var0) [.keyword `src_pe negOne, .keyword `dst_pe negOne]
    isLocalNormalCopyStmt s1 = Bool.true ∧
    Cursor.siteWithMixedCopy [] s1 = Bool.false ∧
    contractFor worker0.toContext (mkFrame0 σ) s1 thread0 threadLib =
      .error LocalNormalCopy.threadLocalSingletonDstRefusal ∧
    contractFor worker0.toContext (mkFrame0 σ) s2 thread0 threadLib =
      .error LocalNormalCopy.threadLocalSingletonDstRefusal ∧
    ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment
      (.ok (Cursor.start (mkFrame0 σ) [s1] []))).run σ = none := by
  refine ⟨rfl, rfl, rfl, rfl, ?_⟩
  let s1 := copyStmt (.ident `src1) (.ident `var0) [.keyword `dst_pe negOne]
  have hpref : Cursor.localPrefixWithMixedCopy (Cursor.start (mkFrame0 σ) [s1] []) = .ok [s1] := rfl
  have hstmt : stmtFx worker0 s1 threadLib = invokeFx worker0 s1 threadLib := rfl
  have hcf : contractFor worker0.toContext (mkFrame0 σ) s1 thread0 threadLib =
      .error LocalNormalCopy.threadLocalSingletonDstRefusal := rfl
  change ((Cursor.checkedEffectWithMixedCopy worker0 (Cursor.start (mkFrame0 σ) [s1] [])
    emptyLayout threadLib).run (mkFrame0 σ)).toOption.map (·.memory) = none
  simp only [Cursor.checkedEffectWithMixedCopy, Cursor.effectWithMixedCopy, hpref, Fx.seq, Fx.ok,
    show (Cursor.start (mkFrame0 σ) [s1] []).pending = none from rfl, LocalWord.writeback, stmtsFx,
    hstmt, invokeFx, bind, Except.bind, show worker0.agent = thread0 from rfl, hcf,
    Except.toOption, Option.map]

/-- **N3 (Literal `-1` `T.copy` under CTA agent -> exact `LocalNormalCopy` CTA refusals):**
`global -> shared` refuses with `ctaLocalNormalCopyRefusal` and `global -> local` refuses with
`ctaLocalNormalLocalRefusal`. -/
theorem neg_local_neg1_cta_refused :
    contractFor workerCta.toContext (mkFrame0)
        (copyStmt (slice1 `src 0 8) (slice1 `sh_dst 0 8) [.keyword `dst_pe negOne])
        ctaAgent ctaLib = .error LocalNormalCopy.ctaLocalNormalCopyRefusal ∧
    contractFor workerCta.toContext (mkFrame0)
        (copyStmt (slice1 `src 0 4) (slice1 `loc_dst 0 4) [.keyword `dst_pe negOne])
        ctaAgent ctaLib = .error LocalNormalCopy.ctaLocalNormalLocalRefusal :=
  ⟨rfl, rfl⟩

/-- **N4 (Dynamic `dst_pe = m1` with runtime `m1 = -1` and defensive local-copy cut refusal):**
Syntactic literal `-1` routes to `LocalNormalCopy`; dynamic `dst_pe = m1` routes to `PeerCopyCut`
and fails closed with `"non-literal peer -1"` (while `LocalNormalCopy` also refuses it with
`remotePeRefusal`). Passing a local normal `T.copy` directly to `resolveCutWithMixedCopy` fails
closed with `localCopyNotACutRefusal`. -/
theorem neg_dynamic_neg1_and_local_cut_guard :
    let sDyn := copyStmt (slice1 `src 0 4) (slice1 `dst 0 4) [.keyword `dst_pe (.ident `m1)]
    isRemotePeerCopyStmt sDyn = Bool.true ∧
    cutOf sDyn = .error "non-literal peer -1" ∧
    contractFor worker0.toContext (mkFrame0) sDyn thread0 threadLib =
      .error LocalNormalCopy.remotePeRefusal ∧
    cutOf localDstNeg1Stmt = .error MixedCopyDispatch.localCopyNotACutRefusal ∧
    cutOf plainLocalCopyStmt = .error MixedCopyDispatch.localCopyNotACutRefusal :=
  ⟨rfl, by rfl', rfl, rfl, rfl⟩

/-- **N5 (`T.atomic_add` statement & assignment forms -> exact `PeerCopyCut.atomicAddRefusal`):**
both statement and assignment forms preserve the W6 unscoped-atomic refusal and fail closed in
`Cursor.programWithMixedCopy`. -/
theorem neg_atomic_add_preserved :
    let stmtAtom : Statement := .invoke `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)]
    let assignAtom : Statement :=
      .assign (.variable `old) (.call `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)])
    cutOf stmtAtom = .error PeerCopyCut.atomicAddRefusal ∧
    cutOf assignAtom = .error PeerCopyCut.atomicAddRefusal ∧
    ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment
      (.ok (Cursor.start (mkFrame0) [stmtAtom] []))).run (.single default) = none ∧
    ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment
      (.ok (Cursor.start (mkFrame0) [assignAtom] []))).run (.single default) = none :=
  ⟨rfl, rfl, by rfl', by rfl'⟩

/-- **N6 (Tightness of single-cut predicates on `mixedBody`):**
On `mixedBody` (which mixes `localDstNeg1Stmt` and `remotePushStmt`):
- `isLocalNormalCopyStmt` holds somewhere in `mixedBody` (so `PeerCopyCut`-only agreement does not
  apply), and `Cursor.programWithPeerCopy` fails closed (`segment.run = none`, refusing
  `localDstNeg1Stmt` with `PeerCopyCut.noRemotePeRefusal`);
- `isRemotePeerCopyStmt` holds somewhere in `mixedBody` (so `LocalNormalCopy`-only agreement does
  not apply), and `LocalNormalCopy.cursorProgram` fails closed (`segment.run = none`, refusing
  `remotePushStmt` at frozen `Cursor.resolveCut` with `"unsupported communication site"`);
- Meanwhile `Cursor.programWithMixedCopy` succeeds on `mixedBody` (updates `tmp[0]`). -/
theorem neg_mixed_body_neither_single_cut_only (σ : DistState) :
    let p0 := Cursor.start (mkFrame0 σ) mixedBody []
    Macro.anyNestedList isLocalNormalCopyStmt mixedBody = Bool.true ∧
    Macro.anyNestedList isRemotePeerCopyStmt mixedBody = Bool.true ∧
    ((Cursor.programWithPeerCopy worker0 emptyLayout
      (Ops.threadLibraryAt worker0.mode worker0.support worker0.rounding plan2)).segment
      (.ok p0)).run σ = none ∧
    ((LocalNormalCopy.cursorProgram worker0 emptyLayout threadLib).segment (.ok p0)).run σ = none ∧
    ∃ σ', ((Cursor.programWithMixedCopy worker0 emptyLayout threadLib).segment (.ok p0)).run σ =
      some σ' := by
  let p0 := Cursor.start (mkFrame0 σ) mixedBody []
  have hhasLoc : Macro.anyNestedList isLocalNormalCopyStmt mixedBody = Bool.true := by decide
  have hhasRem : Macro.anyNestedList isRemotePeerCopyStmt mixedBody = Bool.true := by decide
  have hPeerNone : ((Cursor.programWithPeerCopy worker0 emptyLayout
      (Ops.threadLibraryAt worker0.mode worker0.support worker0.rounding plan2)).segment
      (.ok p0)).run σ = none := by
    change ((p0.checkedEffectWithPeerCopy worker0 emptyLayout
      (Ops.threadLibraryAt worker0.mode worker0.support worker0.rounding plan2)).run
      (p0.frame σ)).toOption.map (·.memory) = none
    have hpref : p0.localPrefix = .ok [] := rfl
    have heff : (p0.effect worker0
        (Ops.threadLibraryAt worker0.mode worker0.support worker0.rounding plan2)).run (p0.frame σ) =
        .ok (p0.frame σ) := by
      simp only [Cursor.effect, hpref, show p0.pending = none from rfl, LocalWord.writeback,
        Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
    have hcut : p0.cutAfterWithPeerCopy worker0 emptyLayout (p0.frame σ) =
        .error PeerCopyCut.noRemotePeRefusal := by
      show p0.cutAfterWith Cursor.resolveCutWithPeerCopy worker0 emptyLayout
        { mkFrame0 with memory := σ } = .error PeerCopyCut.noRemotePeRefusal
      rw [Cursor.cutAfterWith_memory]
      rfl'
    simp only [Cursor.checkedEffectWithPeerCopy, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Fx.ok,
      bind, Except.bind, heff,
      show p0.cutAfterWith Cursor.resolveCutWithPeerCopy worker0 emptyLayout (p0.frame σ) =
        p0.cutAfterWithPeerCopy worker0 emptyLayout (p0.frame σ) from rfl,
      hcut, Except.toOption, Option.map]
  have hLocNone : ((LocalNormalCopy.cursorProgram worker0 emptyLayout threadLib).segment
      (.ok p0)).run σ = none := by
    change ((LocalNormalCopy.cursorCheckedEffect worker0 p0 emptyLayout threadLib).run
      (p0.frame σ)).toOption.map (·.memory) = none
    have hpref : LocalNormalCopy.cursorLocalPrefix p0 = .ok [localDstNeg1Stmt] := rfl
    have hc0 : ∀ f : Expr.Frame, f.names = scopedNames0 →
        contractFor worker0.toContext f localDstNeg1Stmt thread0 threadLib =
          .ok (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) := by
      intro f hf; simp only [contractFor, hf]; rfl
    have hok0 : Ops.ThreadCopyOk thread0 gSrc gTmp 0 2 := ⟨by decide, rfl, rfl⟩
    have hrun0 := Ops.Contract.run_eq_some_of_pre (σ := σ)
      (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1) hok0
    set σ₀' := (Ops.threadCopyContract .triv thread0 gSrc gTmp 0 2 1).effect σ
    have hstmt0 : stmtFx worker0 localDstNeg1Stmt threadLib =
        invokeFx worker0 localDstNeg1Stmt threadLib := rfl
    have heff : (LocalNormalCopy.cursorEffect worker0 p0 threadLib).run (p0.frame σ) =
        .ok { p0.frame σ with memory := σ₀' } := by
      simp only [LocalNormalCopy.cursorEffect, hpref, show p0.pending = none from rfl,
        LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, hstmt0, invokeFx, bind, Except.bind,
        show worker0.agent = thread0 from rfl, hc0 (p0.frame σ) rfl, applyContract,
        show (p0.frame σ).memory = σ from rfl, hrun0, pure, Except.pure]
    have hcut : LocalNormalCopy.cursorCutAfter worker0 p0 emptyLayout
        { p0.frame σ with memory := σ₀' } = .error "unsupported communication site" := rfl
    simp only [LocalNormalCopy.cursorCheckedEffect, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind,
      heff, hcut, Except.toOption, Option.map]
  obtain ⟨-, -, ⟨σ', hrun, -, -⟩, -⟩ := pos_mixed_body_cursor_seg1 σ
  exact ⟨hhasLoc, hhasRem, hPeerNone, hLocNone, σ', hrun⟩

/-! ## 5. Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleMixedCopy.disjoint_and_partition_all_pe_combos
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.universal_mutual_exclusion_witness
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_mixed_body_cursor_seg1
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_mixed_body_remote_trace_and_seg2
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_mixed_no_syncEdge_witness
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_nested_and_threadLaunchAt_mixed_witness
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_frozen_agreement_no_copy_or_atomic_add
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_peerCopy_only_agreement_witness
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.pos_localNormalCopy_only_agreement_witness
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.neg_remote_peer_copy_exact_refusals
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.neg_local_neg1_alloc_var_refused
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.neg_local_neg1_cta_refused
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.neg_dynamic_neg1_and_local_cut_guard
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.neg_atomic_add_preserved
#axiomsClean VeriTile.Tests.TileScaleMixedCopy.neg_mixed_body_neither_single_cut_only

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_disjoint_claim:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_disjoint_claim

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_partition_copy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_partition_copy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.MixedCopyDispatch.isLocalNormalCopyStmt_resolvePeerCopy_not_ok:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.MixedCopyDispatch.isLocalNormalCopyStmt_resolvePeerCopy_not_ok

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.MixedCopyDispatch.isRemotePeerCopyStmt_localNormalCopy_not_ok:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.MixedCopyDispatch.isRemotePeerCopyStmt_localNormalCopy_not_ok

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_no_syncEdge

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_sound

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_frame

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.programWithMixedCopy_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.programWithMixedCopy_sound

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_footprints:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_footprints

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleMixedCopy.pos_mixed_body_cursor_seg1:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleMixedCopy.pos_mixed_body_cursor_seg1

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleMixedCopy.pos_mixed_body_remote_trace_and_seg2:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleMixedCopy.pos_mixed_body_remote_trace_and_seg2

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleMixedCopy.pos_nested_and_threadLaunchAt_mixed_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleMixedCopy.pos_nested_and_threadLaunchAt_mixed_witness

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_peerCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_peerCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_peerCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_peerCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_peerCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_peerCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_eq_peerCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_eq_peerCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_localNormalCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_localNormalCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_localNormalCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_localNormalCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_localNormalCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_localNormalCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_program_eq_localNormalCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_program_eq_localNormalCopy

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleMixedCopy.pos_peerCopy_only_agreement_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleMixedCopy.pos_peerCopy_only_agreement_witness

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleMixedCopy.pos_localNormalCopy_only_agreement_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleMixedCopy.pos_localNormalCopy_only_agreement_witness

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleMixedCopy.neg_mixed_body_neither_single_cut_only:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleMixedCopy.neg_mixed_body_neither_single_cut_only

end VeriTile.Tests.TileScaleMixedCopy
