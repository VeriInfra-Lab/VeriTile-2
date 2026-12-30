import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.PeerCopyCut
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Concrete positive witnesses, program/launch-layer tests, metatheorem
instantiations, and negative controls for `PeerCopyCut`, `Cursor.resolveCutWithPeerCopy`,
`Cursor.programWithPeerCopy`, `Nested.programWithPeerCopy`, `Nested.threadLaunchWithPeerCopy`,
`Nested.threadLaunchAtWithPeerCopy`, `Unroll.programWithPeerCopy`, and
`Unroll.threadLaunchWithPeerCopy`:
- **Positive witnesses**:
  - Remote push `T.copy(src[2:4], dst[0:2], dst_pe=peer_rank)` (local global `src` -> peer global
    `dst`, with resumption and cleared reserved bindings).
  - Remote pull `T.copy(src[0:2], sh_dst[0:2], src_pe=peer_rank)` (peer global `src` -> local CTA
    shared `sh_dst`).
  - Two-peer copy `T.copy(src_whole, dst_whole, src_pe=p1, dst_pe=p2)` (whole-buffer operands and
    distinct remote ranks).
  - Literal `-1` local copy `T.copy(src[0:2], dst[4:6], dst_pe=-1)`.
  - `Cursor.programWithPeerCopy`, `Nested.programWithPeerCopy`, `Unroll.programWithPeerCopy`, and
    `Nested.threadLaunchAtWithPeerCopy` witnesses, plus symbolic `FootprintSound`, W1 no-`SyncEdge`,
    `peerCopy_pair`, and frozen-program agreement instantiations.
- **Negative controls (exact error strings)**:
  - `T.atomic_add(dst[0], 1)` and `T.atomic_add(dst[0], 1, dst_pe=peer_rank)` -> W6 unscoped
    refusal.
  - Extra keywords (`use_tma=True`, `disable_tma=True`, `coalesced_width=16`,
    `eviction_policy=0`, `annotations={}`), duplicate keyword, wrong arity.
  - Non-literal `-1` PE (`dst_pe=m1`, `src_pe=m1`), out-of-range PE, negative PE `-2`.
  - Remote shared buffer (`src_pe=peer_rank` on shared `src`, `dst_pe=peer_rank` on shared `dst`).
  - Shape mismatch, dtype mismatch, overlapping local slices (`dst_pe=-1`), empty slice,
    memory-dependent index, and loaded-cell dtype mismatch. -/

namespace VeriTile.Tests.TileScaleCursorPeerCopy
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def shared (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.shared cta, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4 with local global and CTA shared buffers plus peer-rank scalar bindings. -/
def frame (dtype : TileDType) : Expr.Frame :=
  { memory := .single default,
    fixed := [`peer_rank, `p1, `p2],
    floats := none,
    names :=
      [(SyncCut.threadsName, .integer 2),
       (MemCut.ranksName, .integer 4),
       (`peer_rank, .integer 2),
       (`p1, .integer 0),
       (`p2, .integer 3),
       (`m1, .integer (-1)),
       (`oob_rank, .integer 99),
       (`neg_rank, .integer (-2)),
       (`src, global "src" [8] dtype),
       (`dst, global "dst" [8] dtype),
       (`src_small, global "src_small" [2] dtype),
       (`dst_small, global "dst_small" [2] dtype),
       (`dst_bf16, global "dst_bf16" [8] .bf16),
       (`sh_src, shared "sh_src" [8] dtype),
       (`sh_dst, shared "sh_dst" [8] dtype),
       (`idx_buf, global "idx_buf" [2] .int),
       (`signal_buf, global "signal_buf" [2] .int)] }

def slice1 (b : Name) (lo hi : Nat) : Value :=
  .index b [.slice (some (.integer lo)) (some (.integer hi))]

def elem1 (b : Name) (i : Nat) : Value :=
  .index b [.atIndex (.integer i)]

def z1 : Statement := .assign (.variable `z) (.integer 1)

def syncStmt : Statement := .invoke `T.sync_threads []

def pushStmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 2 4), .pos (slice1 `dst 0 2),
    .keyword `dst_pe (.ident `peer_rank)]

def pullSharedStmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 2), .pos (slice1 `sh_dst 0 2),
    .keyword `src_pe (.ident `peer_rank)]

def twoPeerStmt : Statement :=
  .invoke `T.copy [.pos (.ident `src_small), .pos (.ident `dst_small),
    .keyword `src_pe (.ident `p1), .keyword `dst_pe (.ident `p2)]

def localNeg1Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 2), .pos (slice1 `dst 4 6),
    .keyword `dst_pe (.neg (.integer 1))]

/-- Drive the cursor of thread `t` through `Cursor.cutAfterWithPeerCopy`. -/
noncomputable def trace (t : Nat) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PeerCopyCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithPeerCopy (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def intCell (i : Int) : Option MemCell := some (.of .int i)

/-! ## Positive Witnesses -/

/-- Remote push `T.copy(src[2:4], dst[0:2], dst_pe=peer_rank)`: loads local `src[2..3]` on rank 1
and stores to remote `dst[0..1]` on rank 2, then resumes at `z = 1` with reserved bindings cleared. -/
theorem peer_copy_remote_push :
    trace 0 [[intCell 10], [], [intCell 11], []]
        (Cursor.start (frame .int) [pushStmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 1⟩ .plain, .store (.of .int 11))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Remote pull `T.copy(src[0:2], sh_dst[0:2], src_pe=peer_rank)`: loads remote `src[0..1]` on rank
2 and stores into local CTA shared buffer `sh_dst[0..1]`, then resumes at `syncStmt`. -/
theorem peer_copy_remote_pull_shared :
    trace 0 [[intCell 20], [], [intCell 21], []]
        (Cursor.start (frame .int) [pullSharedStmt, syncStmt]) =
      ([(.access .load ⟨.global 2, ⟨"src"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"sh_dst"⟩, 0⟩ .plain, .store (.of .int 20)),
        (.access .load ⟨.global 2, ⟨"src"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.shared cta, ⟨"sh_dst"⟩, 1⟩ .plain, .store (.of .int 21))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-- Two-peer whole-buffer copy `T.copy(src_small, dst_small, src_pe=p1, dst_pe=p2)`: loads from
rank 0 and stores to rank 3. -/
theorem peer_copy_two_peers :
    trace 0 [[intCell 30], [], [intCell 31], []]
        (Cursor.start (frame .int) [twoPeerStmt, z1]) =
      ([(.access .load ⟨.global 0, ⟨"src_small"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 3, ⟨"dst_small"⟩, 0⟩ .plain, .store (.of .int 30)),
        (.access .load ⟨.global 0, ⟨"src_small"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 3, ⟨"dst_small"⟩, 1⟩ .plain, .store (.of .int 31))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Literal `dst_pe=-1` stays on the local rank 1 (`src[0..1]` -> `dst[4..5]`). -/
theorem peer_copy_local_neg1 :
    trace 0 [[intCell 40], [], [intCell 41], []]
        (Cursor.start (frame .int) [localNeg1Stmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"src"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst"⟩, 4⟩ .plain, .store (.of .int 40)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst"⟩, 5⟩ .plain, .store (.of .int 41))],
       some ([z1], Bool.false)) := by
  rfl'

/-! ## `Cursor`, `Nested`, `Unroll`, and Launch-Layer Witnesses -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Top-level peer `T.copy` resolves through `Cursor.programWithPeerCopy`. -/
theorem cursor_program_peer_copy :
    headEmission ((Cursor.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [pushStmt]))
        (.single default)) =
      some (.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue) := by
  rfl'

/-- Branch-nested peer `T.copy` resolves through `Nested.programWithPeerCopy`. -/
theorem nested_branch_peer_copy :
    headEmission ((Nested.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [.branch (.boolean Bool.true) [pullSharedStmt] []]))
        (.single default)) =
      some (.thread cta 0 0, .access .load ⟨.global 2, ⟨"src"⟩, 0⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-nested peer `T.copy` resolves through `Unroll.programWithPeerCopy`. -/
theorem unroll_loop_peer_copy :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [twoPeerStmt]
    headEmission ((Unroll.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread cta 0 0, .access .load ⟨.global 0, ⟨"src_small"⟩, 0⟩ .plain, .noValue) := by
  rfl'

/-- Symbolic `FootprintSound` instantiation for `Cursor.programWithPeerCopy`,
`Nested.programWithPeerCopy`, `Unroll.programWithPeerCopy`, and
`Nested.threadLaunchAtWithPeerCopy`. -/
theorem launch_and_program_footprints_witness (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (actor : Agent) (pc : Except String Cursor)
    (ha : AllocsScoped (ctx 0))
    (hs0 : ∀ p, pc = .ok p → Expr.Scoped (ctx 0).agent p.names)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    ((Cursor.programWithPeerCopy (ctx 0) layout).segment pc).FootprintSound ∧
    ((Nested.programWithPeerCopy (ctx 0) layout).segment pc).FootprintSound ∧
    ((Unroll.programWithPeerCopy (ctx 0) layout).segment pc).FootprintSound ∧
    (((Nested.threadLaunchAtWithPeerCopy plan env σ threads body signals).program actor).segment
      pc).FootprintSound :=
  ⟨Cursor.programWithPeerCopy_sound ha layout pc hs0,
   Nested.programWithPeerCopy_sound_lib (contractsSoundAt_libraryAt (ctx 0)) ha layout pc hs0,
   Unroll.programWithPeerCopy_sound_lib (contractsSoundAt_libraryAt (ctx 0)) ha layout pc hs0,
   Nested.threadLaunchAtWithPeerCopy_footprints actor pc hs⟩

/-! ## Metatheorem Instantiations -/

private def pushArgs : List Argument :=
  [.pos (slice1 `src 2 4), .pos (slice1 `dst 0 2), .keyword `dst_pe (.ident `peer_rank)]

private theorem pushPlan_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).peerCopyDone.peerCopyPlan (.thread cta 0 0) pushArgs =
      .ok ⟨[⟨.global 1, ⟨"src"⟩, 2⟩, ⟨.global 1, ⟨"src"⟩, 3⟩],
           [⟨.global 2, ⟨"dst"⟩, 0⟩, ⟨.global 2, ⟨"dst"⟩, 1⟩],
           .fp32, Bool.false⟩ := by
  rfl'

/-- Symbolic `Cursor.peerCopy_pair` witness: for every `fp32` carrier value `v`, element 0 loads
`src[2]` on rank 1 and stores `⟨.fp32, v⟩` verbatim to `dst[0]` on rank 2 (zero rounding added),
advancing to event 2. -/
theorem peerCopy_pair_fp32_symbolic (v : WithBot ℝ) :
    let body := [pushStmt, syncStmt]
    ∃ k1, (Cursor.start (frame .fp32) body).cutAfterWithPeerCopy (ctx 0) layout (frame .fp32) =
        .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain,
          .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithPeerCopy (ctx 0) layout (p1.frame σ) =
          .ok (.emitGroup ⟨.thread cta 0 0, .access .store ⟨.global 2, ⟨"dst"⟩, 0⟩ .plain,
            .store ⟨.fp32, v⟩⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = body ∧ PeerCopyCut.stepOf p2.names = .ok 2 := by
  obtain ⟨k1, h1, h2⟩ := Cursor.peerCopy_pair (ctx := ctx 0) (layout := layout)
    (f := frame .fp32) (p := Cursor.start (frame .fp32) [pushStmt, syncStmt])
    (ss := [syncStmt]) (args := pushArgs) (j := 0)
    (srcAddr := ⟨.global 1, ⟨"src"⟩, 2⟩) (dstAddr := ⟨.global 2, ⟨"dst"⟩, 0⟩)
    rfl rfl (by decide) pushPlan_fp32 (by rfl') rfl rfl
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.fp32, v⟩ (.float .fp32 v) rfl rfl
  refine ⟨k1, h1, p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, -, -, -, -, -, -, hnext⟩ := h4 ws
  have hlen : 0 + 1 < ([⟨.global 1, ⟨"src"⟩, 2⟩, ⟨.global 1, ⟨"src"⟩, 3⟩] : List Addr).length := by
    decide
  dsimp only at hnext
  rw [if_pos hlen] at hnext
  exact ⟨p2, hp2, hnext.1, hnext.2⟩

/-- W1 no-`SyncEdge` and `CASGroup` witness for `Cursor.resolvePeerCopy`. -/
theorem no_syncEdge_witness :
    let q := Cursor.start (frame .fp32) [syncStmt] []
    ∃ k1, q.resolvePeerCopy pushStmt (.thread cta 0 0) pushArgs =
        .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain,
          .noValue⟩ [] k1) ∧
      CASGroup ⟨.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue⟩ [] ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain) x ∧
        ¬ SyncEdge reach p x (.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain) := by
  let q := Cursor.start (frame .fp32) [syncStmt] []
  have hstep : q.resolvePeerCopy pushStmt (.thread cta 0 0) pushArgs =
      .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue⟩ []
        (PeerCopyCut.loadResult .fp32 (q.peerCopyNext pushStmt 1))) := by
    have hP : q.peerCopyDone.peerCopyPlan (.thread cta 0 0) pushArgs =
        .ok ⟨[⟨.global 1, ⟨"src"⟩, 2⟩, ⟨.global 1, ⟨"src"⟩, 3⟩],
             [⟨.global 2, ⟨"dst"⟩, 0⟩, ⟨.global 2, ⟨"dst"⟩, 1⟩],
             .fp32, Bool.false⟩ := pushPlan_fp32
    have hk : PeerCopyCut.stepOf q.names = .ok 0 := by rfl'
    simp only [Cursor.resolvePeerCopy, hP, hk, bind, Except.bind]
    exact PeerCopyCut.step_load (j := 0) rfl rfl
  obtain ⟨-, hcas, -, -, hno⟩ := Cursor.resolvePeerCopy_no_syncEdge hstep
  exact ⟨_, hstep, hcas, hno⟩

/-- Exact agreement with frozen `Cursor.program`, `Nested.program`, and `Unroll.program` on a
body with local `T.copy` (no `src_pe`/`dst_pe`) and `T.sync_threads`. -/
theorem frozen_agreement_witness :
    let localCopy : Statement := .invoke `T.copy [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2)]
    let p := Cursor.start (frame .int) [localCopy, syncStmt]
    (Cursor.programWithPeerCopy (ctx 0) layout).segment (.ok p) =
        (Cursor.program (ctx 0) layout).segment (.ok p) ∧
      (Nested.programWithPeerCopy (ctx 0) layout).segment (.ok p) =
        (Nested.program (ctx 0) layout).segment (.ok p) ∧
      (Unroll.programWithPeerCopy (ctx 0) layout).segment (.ok p) =
        (Unroll.program (ctx 0) layout).segment (.ok p) := by
  have hno : Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd
      [.invoke `T.copy [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2)], syncStmt] = Bool.false := by
    decide
  exact ⟨(Cursor.programWithPeerCopy_eq_program_of_noPeerCopy (ctx 0) layout (h := hno)).1,
         (Nested.programWithPeerCopy_eq_program_of_noPeerCopy (ctx 0) layout (h := hno)).1,
         (Unroll.programWithPeerCopy_eq_program_of_noPeerCopy (ctx 0) layout (h := hno)).1⟩

/-! ## Negative Controls -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (a : Agent := .thread cta 0 0) :
    Except String Unit :=
  match (Cursor.start f [] [`signal_buf]).resolveCutWithPeerCopy s a layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-- Negative control 1: `T.atomic_add` (both local and with `dst_pe`) is refused fail-closed with
the named W6 unscoped-atomic diagnostic, matching `PeerCopyCut.atomic_add_row_unscoped`. -/
theorem neg_atomic_add_unscoped :
    cutOf (frame .int) (.invoke `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)]) =
      .error "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add" ∧
    cutOf (frame .int) (.invoke `T.atomic_add
      [.pos (elem1 `dst 0), .pos (.integer 1), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 2: extra keywords (`use_tma`, `disable_tma`, `coalesced_width`,
`eviction_policy`, `annotations`), duplicate keywords, and wrong positional arity are refused. -/
theorem neg_extra_keywords_and_arity :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2),
       .keyword `dst_pe (.ident `peer_rank), .keyword `use_tma (.boolean Bool.true)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2),
       .keyword `dst_pe (.ident `peer_rank), .keyword `disable_tma (.boolean Bool.true)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2),
       .keyword `dst_pe (.ident `peer_rank), .keyword `coalesced_width (.integer 16)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2),
       .keyword `dst_pe (.ident `peer_rank), .keyword `eviction_policy (.integer 0)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2),
       .keyword `dst_pe (.ident `peer_rank), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "duplicate peer copy dst_pe keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy takes exactly two positional operands" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 3: non-literal `-1` PE (`dst_pe=m1`, `src_pe=m1`), out-of-range PE, and
negative PE `-2` are refused fail-closed. -/
theorem neg_invalid_pe :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2), .keyword `dst_pe (.ident `m1)]) =
      .error "non-literal peer -1" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2), .keyword `src_pe (.ident `m1)]) =
      .error "non-literal peer -1" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2), .keyword `dst_pe (.ident `oob_rank)]) =
      .error "peer rank outside world size" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2), .keyword `src_pe (.ident `neg_rank)]) =
      .error "invalid negative peer rank" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 4: remote shared buffers (`src_pe=peer_rank` on shared `sh_src`,
`dst_pe=peer_rank` on shared `sh_dst`) are refused fail-closed. -/
theorem neg_remote_shared :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `sh_src 0 2), .pos (slice1 `dst 0 2), .keyword `src_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `sh_dst 0 2), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative control 5: shape mismatch, dtype mismatch, overlapping local ranges (`dst_pe=-1`),
empty slice, memory-dependent index, and loaded-cell dtype mismatch are all refused fail-closed. -/
theorem neg_shape_dtype_overlap_empty_mem :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 3), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy source and destination shapes differ" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst_bf16 0 2), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy source and destination dtypes differ" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `src 1 3), .keyword `dst_pe (.neg (.integer 1))]) =
      .error "peer copy source and destination overlap" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 2 2), .pos (slice1 `dst 2 2), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "empty peer copy region" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (.index `src [.slice (some (elem1 `idx_buf 0)) (some (.integer 2))]),
       .pos (slice1 `dst 0 2), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "expected scalar peer copy indices" ∧
    PeerCopyCut.loadResult .int (fun _ => ()) [some (.of .bool Bool.true)] =
      .error "peer copy loaded cell dtype mismatch" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_pull_shared
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_two_peers
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_local_neg1
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.cursor_program_peer_copy
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.nested_branch_peer_copy
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.unroll_loop_peer_copy
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.launch_and_program_footprints_witness
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peerCopy_pair_fp32_symbolic
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.no_syncEdge_witness
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.frozen_agreement_witness
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_atomic_add_unscoped
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_extra_keywords_and_arity
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_invalid_pe
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_remote_shared
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_shape_dtype_overlap_empty_mem

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_pull_shared:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_pull_shared

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peerCopy_pair_fp32_symbolic:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peerCopy_pair_fp32_symbolic

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.no_syncEdge_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.no_syncEdge_witness

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.frozen_agreement_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.frozen_agreement_witness

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.PeerCopyCut.atomic_add_row_unscoped:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.PeerCopyCut.atomic_add_row_unscoped

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_no_syncEdge

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithPeerCopy_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithPeerCopy_frame

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Unroll.programWithPeerCopy_eq_program_of_noPeerCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Unroll.programWithPeerCopy_eq_program_of_noPeerCopy

end VeriTile.Tests.TileScaleCursorPeerCopy
