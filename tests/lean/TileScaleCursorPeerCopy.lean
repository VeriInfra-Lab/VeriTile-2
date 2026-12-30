import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.PeerCopyCut
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Concrete positive witnesses, program/launch-layer tests, metatheorem
instantiations, and negative controls for `PeerCopyCut`, `Cursor.resolveCutWithPeerCopy`,
`Cursor.programWithPeerCopy`, `Nested.programWithPeerCopy`, `Nested.threadLaunchWithPeerCopy`,
`Nested.threadLaunchAtWithPeerCopy`, `Unroll.programWithPeerCopy`, and
`Unroll.threadLaunchWithPeerCopy`:
- **Positive witnesses** (one plain load and one plain store per cell owned by thread `t`,
  16-byte `int4` chunks `j % B = t`, `cp_block` / `threadgroup_cp`):
  - Remote push `T.copy(src[0:8], dst[0:8], dst_pe=peer_rank)` with `int32` (`c = 4`) and `B = 2`:
    thread `0` copies chunk `0` (`src[0..3]` -> `dst[0..3]`), and thread `1` copies chunk `1`
    (`src[4..7]` -> `dst[4..7]`, first event `load src[4]`, never `load src[0]`).
  - Remote global-to-global pull `T.copy(src[0:8], dst[0:8], src_pe=peer_rank)` (peer global
    `src` -> local global `dst`).
  - One literal `-1` + one remote PE (both directions):
    `T.copy(src_small, dst_small, src_pe=-1, dst_pe=peer_rank)` and
    `T.copy(src_small, dst_small, src_pe=peer_rank, dst_pe=-1)` on whole 4-element aligned buffers
    (1 chunk).
  - Contiguous 2D copy `T.copy(mat_src[0:2, 0:4], mat_dst[0:2, 0:4], dst_pe=peer_rank)` (8
    contiguous elements = 2 chunks, thread `0` owns `0..3` and thread `1` owns `4..7`).
  - `Cursor.programWithPeerCopy`, `Nested.programWithPeerCopy`, `Unroll.programWithPeerCopy`, and
    `Nested.threadLaunchAtWithPeerCopy` witnesses, plus symbolic `FootprintSound`, W1 no-`SyncEdge`,
    `peerCopy_pair` (on thread `1`, chunk `1`), and frozen-program agreement instantiations.
- **Negative controls (exact error strings)**:
  - No remote PE (`LowerNormal`, `src/cuda/op/copy.cc:983,1023-1027`):
    - local global-to-shared `T.copy(src[0:8], sh_dst[0:8], dst_pe=-1)`,
    - both-`-1` `T.copy(src[0:4], dst[4:8], src_pe=-1, dst_pe=-1)`,
    - local global-to-global `T.copy(src[0:4], dst[4:8], dst_pe=-1)` and `src_pe=-1`
    all fail closed with `"peer T.copy with no remote PE lowers through LowerNormal (not modeled)"`
    and `headEmission = none` in `Cursor.programWithPeerCopy`.
  - Single-chunk copy `T.copy(src[0:4], dst[0:4], dst_pe=peer_rank)` (`int32`, `B = 2`): thread `0`
    copies `0..3`, while thread `1` fails closed with `"peer copy thread has no element"`; plus
    out-of-range thread (`t = 2`) and non-thread CTA agent.
  - Non-whole-chunk size (`src[0:2]` `.int` = 8 bytes) and unaligned start offsets (`src[2:6]`,
    `dst[2:6]`).
  - Two remote PEs `T.copy(src_small, dst_small, src_pe=p1, dst_pe=p2)` ->
    `"SIMT remote copy cannot specify both src_pe and dst_pe"`.
  - Non-contiguous 2×2 sub-tile `mat[0:2, 0:2]` of a 4×4 `int32` buffer ->
    `"SIMT remote copy requires contiguous source and destination regions"`.
  - Remote shared buffer (`src_pe=peer_rank` on `sh_src`, `dst_pe=peer_rank` on `sh_dst`) and
    local shared side on a remote copy (`src_pe=peer_rank` into `sh_dst`, `dst_pe=peer_rank` from
    `sh_src` -> TMA refusal, E-TS4).
  - `T.atomic_add` (local, remote `dst_pe`, and assignment form `old = T.atomic_add(...)`) -> W6
    unscoped refusal (and `segment.run = none` for assignment form in `Cursor.programWithPeerCopy`).
  - Extra keywords (`use_tma=True`, `disable_tma=True`, `coalesced_width=16`,
    `eviction_policy=0`), duplicate keyword, wrong arity.
  - Non-literal `-1` PE (`dst_pe=m1`, `src_pe=m1`), out-of-range PE, negative PE `-2`.
  - Shape mismatch, dtype mismatch, overlapping remote self-peer slices (`dst_pe=self_rank`,
    `src_pe=self_rank`), empty slice, memory-dependent index, and loaded-cell dtype mismatch. -/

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

/-- Rank 1 of 4 (`B = 2` threads) with 1D/2D local global and CTA shared buffers plus peer-rank
scalar bindings. -/
def frame (dtype : TileDType) : Expr.Frame :=
  { memory := .single default,
    fixed := [`peer_rank, `self_rank, `p1, `p2],
    floats := none,
    names :=
      [(SyncCut.threadsName, .integer 2),
       (MemCut.ranksName, .integer 4),
       (`peer_rank, .integer 2),
       (`self_rank, .integer 1),
       (`p1, .integer 0),
       (`p2, .integer 3),
       (`m1, .integer (-1)),
       (`oob_rank, .integer 99),
       (`neg_rank, .integer (-2)),
       (`src, global "src" [8] dtype),
       (`dst, global "dst" [8] dtype),
       (`src_small, global "src_small" [4] dtype),
       (`dst_small, global "dst_small" [4] dtype),
       (`mat_src, global "mat_src" [4, 4] dtype),
       (`mat_dst, global "mat_dst" [4, 4] dtype),
       (`dst_bf16, global "dst_bf16" [8] .bf16),
       (`sh_src, shared "sh_src" [8] dtype),
       (`sh_dst, shared "sh_dst" [8] dtype),
       (`idx_buf, global "idx_buf" [2] .int),
       (`signal_buf, global "signal_buf" [2] .int)] }

def slice1 (b : Name) (lo hi : Nat) : Value :=
  .index b [.slice (some (.integer lo)) (some (.integer hi))]

def slice2 (b : Name) (r0 r1 c0 c1 : Nat) : Value :=
  .index b [.slice (some (.integer r0)) (some (.integer r1)),
            .slice (some (.integer c0)) (some (.integer c1))]

def elem1 (b : Name) (i : Nat) : Value :=
  .index b [.atIndex (.integer i)]

def z1 : Statement := .assign (.variable `z) (.integer 1)

def syncStmt : Statement := .invoke `T.sync_threads []

def push8Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 8), .pos (slice1 `dst 0 8),
    .keyword `dst_pe (.ident `peer_rank)]

def push4Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4),
    .keyword `dst_pe (.ident `peer_rank)]

def pullGlobalStmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 8), .pos (slice1 `dst 0 8),
    .keyword `src_pe (.ident `peer_rank)]

def srcNeg1DstRemoteStmt : Statement :=
  .invoke `T.copy [.pos (.ident `src_small), .pos (.ident `dst_small),
    .keyword `src_pe (.neg (.integer 1)), .keyword `dst_pe (.ident `peer_rank)]

def srcRemoteDstNeg1Stmt : Statement :=
  .invoke `T.copy [.pos (.ident `src_small), .pos (.ident `dst_small),
    .keyword `src_pe (.ident `peer_rank), .keyword `dst_pe (.neg (.integer 1))]

def twoPeerStmt : Statement :=
  .invoke `T.copy [.pos (.ident `src_small), .pos (.ident `dst_small),
    .keyword `src_pe (.ident `p1), .keyword `dst_pe (.ident `p2)]

def localNeg1Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 4), .pos (slice1 `dst 4 8),
    .keyword `dst_pe (.neg (.integer 1))]

def localSrcNeg1Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 4), .pos (slice1 `dst 4 8),
    .keyword `src_pe (.neg (.integer 1))]

def localSharedNeg1Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 8), .pos (slice1 `sh_dst 0 8),
    .keyword `dst_pe (.neg (.integer 1))]

def bothNeg1Stmt : Statement :=
  .invoke `T.copy [.pos (slice1 `src 0 4), .pos (slice1 `dst 4 8),
    .keyword `src_pe (.neg (.integer 1)), .keyword `dst_pe (.neg (.integer 1))]

def contig2dStmt : Statement :=
  .invoke `T.copy [.pos (slice2 `mat_src 0 2 0 4), .pos (slice2 `mat_dst 0 2 0 4),
    .keyword `dst_pe (.ident `peer_rank)]

def subtile2x2Stmt : Statement :=
  .invoke `T.copy [.pos (slice2 `mat_src 0 2 0 2), .pos (slice2 `mat_dst 0 2 0 2),
    .keyword `dst_pe (.ident `peer_rank)]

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

/-- Remote push `T.copy(src[0:8], dst[0:8], dst_pe=peer_rank)` with `int32` (`c = 4`) and `B = 2`:
thread `0` owns chunk `0` (`src[0..3]` on rank 1 -> `dst[0..3]` on rank 2), then resumes at
`z = 1` with reserved bindings cleared. -/
theorem peer_copy_remote_push_t0 :
    trace 0 [[intCell 10], [], [intCell 11], [], [intCell 12], [], [intCell 13], []]
        (Cursor.start (frame .int) [push8Stmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"src"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 2⟩ .plain, .store (.of .int 12)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 3⟩ .plain, .store (.of .int 13))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Block-level 16-byte chunk ownership probe: thread `1` of `B = 2` on
`T.copy(src[0:8], dst[0:8], dst_pe=peer_rank)` (`int32`, `c = 4`) owns chunk `1` (`elements 4..7`),
so its first event is `load src[4]` followed by `store dst[4]` (never `src[0]`/`dst[0]`), then
resumes at `z = 1` with reserved bindings cleared. -/
theorem peer_copy_remote_push_t1 :
    trace 1 [[intCell 14], [], [intCell 15], [], [intCell 16], [], [intCell 17], []]
        (Cursor.start (frame .int) [push8Stmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 4⟩ .plain, .store (.of .int 14)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 5⟩ .plain, .store (.of .int 15)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 6⟩ .plain, .store (.of .int 16)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 7⟩ .plain, .store (.of .int 17))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Remote global-to-global pull `T.copy(src[0:8], dst[0:8], src_pe=peer_rank)`: thread `0` loads
remote `src[0..3]` on rank 2 and stores into local global `dst[0..3]` on rank 1, then resumes at
`syncStmt`. -/
theorem peer_copy_remote_pull_global :
    trace 0 [[intCell 20], [], [intCell 21], [], [intCell 22], [], [intCell 23], []]
        (Cursor.start (frame .int) [pullGlobalStmt, syncStmt]) =
      ([(.access .load ⟨.global 2, ⟨"src"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst"⟩, 0⟩ .plain, .store (.of .int 20)),
        (.access .load ⟨.global 2, ⟨"src"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst"⟩, 1⟩ .plain, .store (.of .int 21)),
        (.access .load ⟨.global 2, ⟨"src"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst"⟩, 2⟩ .plain, .store (.of .int 22)),
        (.access .load ⟨.global 2, ⟨"src"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst"⟩, 3⟩ .plain, .store (.of .int 23))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-- Whole-buffer copy with one literal `-1` and one remote PE:
`T.copy(src_small, dst_small, src_pe=-1, dst_pe=peer_rank)` (4 elements = 1 chunk) is admitted;
thread `0` loads local rank 1 `src_small[0..3]` and stores to remote rank 2 `dst_small[0..3]`. -/
theorem peer_copy_src_neg1_dst_remote :
    trace 0 [[intCell 30], [], [intCell 31], [], [intCell 32], [], [intCell 33], []]
        (Cursor.start (frame .int) [srcNeg1DstRemoteStmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"src_small"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst_small"⟩, 0⟩ .plain, .store (.of .int 30)),
        (.access .load ⟨.global 1, ⟨"src_small"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst_small"⟩, 1⟩ .plain, .store (.of .int 31)),
        (.access .load ⟨.global 1, ⟨"src_small"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst_small"⟩, 2⟩ .plain, .store (.of .int 32)),
        (.access .load ⟨.global 1, ⟨"src_small"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst_small"⟩, 3⟩ .plain, .store (.of .int 33))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Whole-buffer copy with remote `src_pe` and literal `dst_pe=-1`:
`T.copy(src_small, dst_small, src_pe=peer_rank, dst_pe=-1)` (4 elements = 1 chunk) is admitted;
thread `0` loads remote rank 2 `src_small[0..3]` and stores to local rank 1 `dst_small[0..3]`. -/
theorem peer_copy_src_remote_dst_neg1 :
    trace 0 [[intCell 40], [], [intCell 41], [], [intCell 42], [], [intCell 43], []]
        (Cursor.start (frame .int) [srcRemoteDstNeg1Stmt, z1]) =
      ([(.access .load ⟨.global 2, ⟨"src_small"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst_small"⟩, 0⟩ .plain, .store (.of .int 40)),
        (.access .load ⟨.global 2, ⟨"src_small"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst_small"⟩, 1⟩ .plain, .store (.of .int 41)),
        (.access .load ⟨.global 2, ⟨"src_small"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst_small"⟩, 2⟩ .plain, .store (.of .int 42)),
        (.access .load ⟨.global 2, ⟨"src_small"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"dst_small"⟩, 3⟩ .plain, .store (.of .int 43))],
       some ([z1], Bool.false)) := by
  rfl'

/-- Contiguous 2D positive control: `T.copy(mat_src[0:2, 0:4], mat_dst[0:2, 0:4], dst_pe=peer_rank)`
over 4×4 `int32` matrices (8 contiguous elements = 2 chunks) is admitted, with thread `1` copying
row 1 (`elements 4..7`). -/
theorem peer_copy_contiguous_2d :
    trace 1 [[intCell 54], [], [intCell 55], [], [intCell 56], [], [intCell 57], []]
        (Cursor.start (frame .int) [contig2dStmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"mat_src"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"mat_dst"⟩, 4⟩ .plain, .store (.of .int 54)),
        (.access .load ⟨.global 1, ⟨"mat_src"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"mat_dst"⟩, 5⟩ .plain, .store (.of .int 55)),
        (.access .load ⟨.global 1, ⟨"mat_src"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"mat_dst"⟩, 6⟩ .plain, .store (.of .int 56)),
        (.access .load ⟨.global 1, ⟨"mat_src"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"mat_dst"⟩, 7⟩ .plain, .store (.of .int 57))],
       some ([z1], Bool.false)) := by
  rfl'

/-! ## `Cursor`, `Nested`, `Unroll`, and Launch-Layer Witnesses -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Top-level peer `T.copy` resolves through `Cursor.programWithPeerCopy`, emitting `src[0]` for
thread `0` and `src[4]` for thread `1`. -/
theorem cursor_program_peer_copy :
    headEmission ((Cursor.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [push8Stmt]))
        (.single default)) =
      some (.thread cta 0 0, .access .load ⟨.global 1, ⟨"src"⟩, 0⟩ .plain, .noValue) ∧
    headEmission ((Cursor.programWithPeerCopy (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [push8Stmt]))
        (.single default)) =
      some (.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain, .noValue) := by
  exact ⟨by rfl', by rfl'⟩

/-- Branch-nested peer `T.copy` resolves through `Nested.programWithPeerCopy`. -/
theorem nested_branch_peer_copy :
    headEmission ((Nested.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [.branch (.boolean Bool.true) [pullGlobalStmt] []]))
        (.single default)) =
      some (.thread cta 0 0, .access .load ⟨.global 2, ⟨"src"⟩, 0⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-nested peer `T.copy` resolves through `Unroll.programWithPeerCopy`. -/
theorem unroll_loop_peer_copy :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [srcNeg1DstRemoteStmt]
    headEmission ((Unroll.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread cta 0 0, .access .load ⟨.global 1, ⟨"src_small"⟩, 0⟩ .plain, .noValue) := by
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

private def push8Args : List Argument :=
  [.pos (slice1 `src 0 8), .pos (slice1 `dst 0 8), .keyword `dst_pe (.ident `peer_rank)]

private def expectedSrcAddrs : List Addr :=
  (List.range 8).map fun i => ⟨.global 1, ⟨"src"⟩, i⟩

private def expectedDstAddrs : List Addr :=
  (List.range 8).map fun i => ⟨.global 2, ⟨"dst"⟩, i⟩

private theorem push8Plan_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).peerCopyDone.peerCopyPlan (.thread cta 0 1) push8Args =
      .ok ⟨expectedSrcAddrs, expectedDstAddrs, .fp32, Bool.false, 4⟩ := by
  rfl'

/-- Symbolic `Cursor.peerCopy_pair` witness on thread `1` (`B = 2`, `c = 4`, chunk `1`): for every
`fp32` carrier value `v`, thread `1`'s first owned element (`i = 4`) loads `src[4]` on rank 1 and
stores `⟨.fp32, v⟩` verbatim to `dst[4]` on rank 2 (zero rounding added), advancing to event 2. -/
theorem peerCopy_pair_fp32_symbolic (v : WithBot ℝ) :
    let body := [push8Stmt, syncStmt]
    ∃ k1, (Cursor.start (frame .fp32) body).cutAfterWithPeerCopy (ctx 1) layout (frame .fp32) =
        .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain,
          .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithPeerCopy (ctx 1) layout (p1.frame σ) =
          .ok (.emitGroup ⟨.thread cta 0 1, .access .store ⟨.global 2, ⟨"dst"⟩, 4⟩ .plain,
            .store ⟨.fp32, v⟩⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = body ∧ PeerCopyCut.stepOf p2.names = .ok 2 := by
  obtain ⟨k1, h1, h2⟩ := Cursor.peerCopy_pair (ctx := ctx 1) (layout := layout)
    (f := frame .fp32) (p := Cursor.start (frame .fp32) [push8Stmt, syncStmt])
    (ss := [syncStmt]) (args := push8Args) (cta := cta) (g := 0) (t := 1) (B := 2)
    (j := 0) (i := 4)
    (srcAddr := ⟨.global 1, ⟨"src"⟩, 4⟩) (dstAddr := ⟨.global 2, ⟨"dst"⟩, 4⟩)
    rfl rfl rfl (by decide) (by rfl') (by omega) push8Plan_fp32 (by rfl')
    (by decide) (by decide) (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.fp32, v⟩ (.float .fp32 v) rfl rfl
  refine ⟨k1, h1, p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, -, -, -, -, -, -, hnext⟩ := h4 ws
  have hlen : 0 + 1 < (PeerCopyCut.elems 2 4 expectedSrcAddrs.length 1).length := by decide
  dsimp only at hnext
  rw [if_pos hlen] at hnext
  exact ⟨p2, hp2, hnext.1, hnext.2⟩

/-- W1 no-`SyncEdge` and `CASGroup` witness for `Cursor.resolvePeerCopy`. -/
theorem no_syncEdge_witness :
    let q := Cursor.start (frame .fp32) [syncStmt] []
    ∃ k1, q.resolvePeerCopy push8Stmt (.thread cta 0 1) push8Args =
        .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain,
          .noValue⟩ [] k1) ∧
      CASGroup ⟨.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain, .noValue⟩ [] ∧
      ∀ reach p x,
        ¬ SyncEdge reach p (.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain) x ∧
        ¬ SyncEdge reach p x (.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain) := by
  let q := Cursor.start (frame .fp32) [syncStmt] []
  have hstep : q.resolvePeerCopy push8Stmt (.thread cta 0 1) push8Args =
      .ok (.emitGroup ⟨.thread cta 0 1, .access .load ⟨.global 1, ⟨"src"⟩, 4⟩ .plain, .noValue⟩ []
        (PeerCopyCut.loadResult .fp32 (q.peerCopyNext push8Stmt 1))) := by
    have hB : SyncCut.threadsOf q.names = .ok 2 := by rfl'
    have hP : q.peerCopyDone.peerCopyPlan (.thread cta 0 1) push8Args =
        .ok ⟨expectedSrcAddrs, expectedDstAddrs, .fp32, Bool.false, 4⟩ := push8Plan_fp32
    have hk : PeerCopyCut.stepOf q.names = .ok 0 := by rfl'
    simp only [Cursor.resolvePeerCopy, hB, show (1 : Nat) < 2 by omega, ↓reduceIte, hP, hk,
      bind, Except.bind, pure, Except.pure]
    exact PeerCopyCut.step_load (j := 0) (i := 4)
      (srcAddr := ⟨.global 1, ⟨"src"⟩, 4⟩) (dstAddr := ⟨.global 2, ⟨"dst"⟩, 4⟩)
      (by decide) (by decide) (by decide)
  obtain ⟨-, hcas, -, -, hno⟩ := Cursor.resolvePeerCopy_no_syncEdge hstep
  exact ⟨_, hstep, hcas, hno⟩

/-- Exact agreement with frozen `Cursor.program`, `Nested.program`, and `Unroll.program` on a
body with local `T.copy` (no `src_pe`/`dst_pe`) and `T.sync_threads`. -/
theorem frozen_agreement_witness :
    let localCopy : Statement := .invoke `T.copy [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4)]
    let p := Cursor.start (frame .int) [localCopy, syncStmt]
    (Cursor.programWithPeerCopy (ctx 0) layout).segment (.ok p) =
        (Cursor.program (ctx 0) layout).segment (.ok p) ∧
      (Nested.programWithPeerCopy (ctx 0) layout).segment (.ok p) =
        (Nested.program (ctx 0) layout).segment (.ok p) ∧
      (Unroll.programWithPeerCopy (ctx 0) layout).segment (.ok p) =
        (Unroll.program (ctx 0) layout).segment (.ok p) := by
  have hno : Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd
      [.invoke `T.copy [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4)], syncStmt] = Bool.false := by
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

/-- Negative control 0 (no remote PE / `LowerNormal`, `src/cuda/op/copy.cc:983,1023-1027`):
peer-keyword `T.copy` with neither PE remote — local global-to-shared (`dst_pe=-1`), both-`-1`
(`src_pe=-1, dst_pe=-1`), and local global-to-global (`dst_pe=-1` or `src_pe=-1`) — lowers through
`LowerNormal` rather than `LowerRemoteSIMTCopy` and is refused fail-closed with the exact
`PeerCopyCut.noRemotePeRefusal` diagnostic and `headEmission = none`. -/
theorem neg_no_remote_pe_lower_normal :
    cutOf (frame .int) localSharedNeg1Stmt =
      .error "peer T.copy with no remote PE lowers through LowerNormal (not modeled)" ∧
    headEmission ((Cursor.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [localSharedNeg1Stmt])) (.single default)) = none ∧
    cutOf (frame .int) bothNeg1Stmt =
      .error "peer T.copy with no remote PE lowers through LowerNormal (not modeled)" ∧
    headEmission ((Cursor.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [bothNeg1Stmt])) (.single default)) = none ∧
    cutOf (frame .int) localNeg1Stmt =
      .error "peer T.copy with no remote PE lowers through LowerNormal (not modeled)" ∧
    headEmission ((Cursor.programWithPeerCopy (ctx 0) layout).next
        (.ok (Cursor.start (frame .int) [localNeg1Stmt])) (.single default)) = none ∧
    cutOf (frame .int) localSrcNeg1Stmt =
      .error "peer T.copy with no remote PE lowers through LowerNormal (not modeled)" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 1 (ownership / thread bounds): on a single-chunk copy
`T.copy(src[0:4], dst[0:4], dst_pe=peer_rank)` with `int32` (`c = 4`) and `B = 2`, thread `0`
copies elements `0..3`, while thread `1` owns no chunk and is refused fail-closed with
`"peer copy thread has no element"`; out-of-range thread `t = 2` and non-thread CTA agents are
also refused. -/
theorem neg_single_chunk_empty_thread :
    trace 0 [[intCell 60], [], [intCell 61], [], [intCell 62], [], [intCell 63], []]
        (Cursor.start (frame .int) [push4Stmt, z1]) =
      ([(.access .load ⟨.global 1, ⟨"src"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 0⟩ .plain, .store (.of .int 60)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 1⟩ .plain, .store (.of .int 61)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 2⟩ .plain, .store (.of .int 62)),
        (.access .load ⟨.global 1, ⟨"src"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"dst"⟩, 3⟩ .plain, .store (.of .int 63))],
       some ([z1], Bool.false)) ∧
    cutOf (frame .int) push4Stmt (.thread cta 0 1) =
      .error "peer copy thread has no element" ∧
    cutOf (frame .int) push8Stmt (.thread cta 0 2) =
      .error "peer copy thread index out of range" ∧
    cutOf (frame .int) push8Stmt (.cta cta) =
      .error "peer copy needs a thread agent" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 2 (size & 16-byte alignment): non-whole-chunk size (`src[0:2]` `.int` = 8
bytes) and unaligned start offsets (`src[2:6]`, `dst[2:6]`) are refused fail-closed. -/
theorem neg_size_and_alignment :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 2), .pos (slice1 `dst 0 2), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy size is not a multiple of 16 bytes" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 2 6), .pos (slice1 `dst 0 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy offset is not 16-byte aligned" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 2 6), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy offset is not 16-byte aligned" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Negative control 3 (two remote sides, `copy.cc:409-410`): specifying both remote `src_pe` and
remote `dst_pe` is refused fail-closed. -/
theorem neg_two_remote_sides :
    cutOf (frame .int) twoPeerStmt =
      .error "SIMT remote copy cannot specify both src_pe and dst_pe" := by
  rfl'

/-- Negative control 4 (contiguity, `copy.cc:414-417`): a 2×2 sub-tile `mat[0:2, 0:2]` of a 4×4
`int32` buffer (4 elements = 16 bytes at aligned offset 0, with strided offsets `[0, 1, 4, 5]`) is
refused fail-closed. -/
theorem neg_noncontiguous_subtile :
    cutOf (frame .int) subtile2x2Stmt =
      .error "SIMT remote copy requires contiguous source and destination regions" := by
  rfl'

/-- Negative control 5 (remote shared & TMA, `copy.cc:238-254`, E-TS4): remote shared buffers are
refused as non-global peer addresses, and local shared buffers on a remote copy are refused because
they may lower to TMA. -/
theorem neg_remote_shared_and_tma :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `sh_src 0 4), .pos (slice1 `dst 0 4), .keyword `src_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `sh_dst 0 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer mapping requires a global address on the local rank" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `sh_dst 0 4), .keyword `src_pe (.ident `peer_rank)]) =
      .error "remote T.copy to or from shared memory may lower to TMA (E-TS4)" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `sh_src 0 4), .pos (slice1 `dst 0 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "remote T.copy to or from shared memory may lower to TMA (E-TS4)" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 6: `T.atomic_add` (local, with `dst_pe`, and assignment form
`old = T.atomic_add(...)`) is refused fail-closed with the named W6 unscoped-atomic diagnostic, and
the assignment form also fails closed (`segment.run = none`) in `Cursor.programWithPeerCopy`. -/
theorem neg_atomic_add_unscoped :
    let assignAtom : Statement :=
      .assign (.variable `old) (.call `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)])
    cutOf (frame .int) (.invoke `T.atomic_add [.pos (elem1 `dst 0), .pos (.integer 1)]) =
      .error "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add" ∧
    cutOf (frame .int) (.invoke `T.atomic_add
      [.pos (elem1 `dst 0), .pos (.integer 1), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add" ∧
    cutOf (frame .int) assignAtom =
      .error "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add" ∧
    ((Cursor.programWithPeerCopy (ctx 0) layout).segment
      (.ok (Cursor.start (frame .int) [assignAtom]))).run (.single default) = none := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 7: extra keywords (`use_tma`, `disable_tma`, `coalesced_width`,
`eviction_policy`), duplicate keywords, and wrong positional arity are refused. -/
theorem neg_extra_keywords_and_arity :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4),
       .keyword `dst_pe (.ident `peer_rank), .keyword `use_tma (.boolean Bool.true)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4),
       .keyword `dst_pe (.ident `peer_rank), .keyword `disable_tma (.boolean Bool.true)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4),
       .keyword `dst_pe (.ident `peer_rank), .keyword `coalesced_width (.integer 16)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4),
       .keyword `dst_pe (.ident `peer_rank), .keyword `eviction_policy (.integer 0)]) =
      .error "unsupported peer copy keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4),
       .keyword `dst_pe (.ident `peer_rank), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "duplicate peer copy dst_pe keyword" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy takes exactly two positional operands" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 8: non-literal `-1` PE (`dst_pe=m1`, `src_pe=m1`), out-of-range PE, and
negative PE `-2` are refused fail-closed. -/
theorem neg_invalid_pe :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4), .keyword `dst_pe (.ident `m1)]) =
      .error "non-literal peer -1" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4), .keyword `src_pe (.ident `m1)]) =
      .error "non-literal peer -1" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4), .keyword `dst_pe (.ident `oob_rank)]) =
      .error "peer rank outside world size" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 4), .keyword `src_pe (.ident `neg_rank)]) =
      .error "invalid negative peer rank" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative control 9: shape mismatch, dtype mismatch, overlapping remote self-peer ranges
(`dst_pe=self_rank`, `src_pe=self_rank`), empty slice, memory-dependent index, and loaded-cell
dtype mismatch are all refused fail-closed. -/
theorem neg_shape_dtype_overlap_empty_mem :
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst 0 8), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy source and destination shapes differ" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `dst_bf16 0 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "peer copy source and destination dtypes differ" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `src 0 4), .keyword `dst_pe (.ident `self_rank)]) =
      .error "peer copy source and destination overlap" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 0 4), .pos (slice1 `src 0 4), .keyword `src_pe (.ident `self_rank)]) =
      .error "peer copy source and destination overlap" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (slice1 `src 4 4), .pos (slice1 `dst 4 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "empty peer copy region" ∧
    cutOf (frame .int) (.invoke `T.copy
      [.pos (.index `src [.slice (some (elem1 `idx_buf 0)) (some (.integer 4))]),
       .pos (slice1 `dst 0 4), .keyword `dst_pe (.ident `peer_rank)]) =
      .error "expected scalar peer copy indices" ∧
    PeerCopyCut.loadResult .int (fun _ => ()) [some (.of .bool Bool.true)] =
      .error "peer copy loaded cell dtype mismatch" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push_t0
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push_t1
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_pull_global
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_src_neg1_dst_remote
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_src_remote_dst_neg1
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_contiguous_2d
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.cursor_program_peer_copy
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.nested_branch_peer_copy
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.unroll_loop_peer_copy
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.launch_and_program_footprints_witness
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.peerCopy_pair_fp32_symbolic
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.no_syncEdge_witness
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.frozen_agreement_witness
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_no_remote_pe_lower_normal
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_single_chunk_empty_thread
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_size_and_alignment
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_two_remote_sides
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_noncontiguous_subtile
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_remote_shared_and_tma
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_atomic_add_unscoped
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_extra_keywords_and_arity
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_invalid_pe
#axiomsClean VeriTile.Tests.TileScaleCursorPeerCopy.neg_shape_dtype_overlap_empty_mem

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push_t0:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push_t0

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push_t1:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_push_t1

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_pull_global:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_remote_pull_global

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_contiguous_2d:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorPeerCopy.peer_copy_contiguous_2d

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
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.peerCopyPlan_invariants:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.peerCopyPlan_invariants

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.peerCopyPlan_noRemotePe_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.peerCopyPlan_noRemotePe_refused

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
