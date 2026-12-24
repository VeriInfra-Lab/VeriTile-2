import bench.tilelang.deepep_v1.DL85Insertion
import VeriTile.TileLang.Scale.CursorNested
import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Ops.FillPartition

/-! # K22: the generated launch of `get_dispatch_layout_main` on the #2804 stack (#2597)

UNSIGNED. Stacked simulation work for K22, built on F5 (`T.sync_threads()` cut), F7a (sites
nested under local branches), F10/F10b (per-thread `T.fill`/`T.clear`), F12 (the DL-85
insertion) and F15 (`Nested.threadLaunchAt`, the nested walk with the per-thread library). It
changes no signed statement and no hand-model definition.

`genBody cfg` is the body the per-thread launch runs: the block thread count that the F5 cut
needs (`SyncCut.declareThreads 256`, the source constant `threads = 256`), then the kernel
statements of the F12 output `insertedBody cfg`. `genLaunch` runs it through F15's
`Nested.threadLaunchAt` with the stated clear partition `k22Plan` (threads `[0, 256)`, width 4,
DL-130).

**Proved (symbolic in the worker, the checker, the frame and the continuation):**
- `genLaunch_program`, `genBody_uniform`, `genLaunch_start`: each thread runs the nested-site
  program with the per-thread library, and the body passes the DL-120 uniformity check;
- `genBody_sites`, `genBody_noLoopSite`: the only communication sites of the body are the
  inserted barriers, one per enabled anchor, and none sits in a loop or a role;
- `genK22_dl95_splice`, `genK22_dl118_splice` (with `dl95_arm`, `dl118_arm`): at `DL:95` and
  `DL:118` the walk evaluates the CTA-uniform guard and continues with the F12 arm, which ends
  with the barrier before the reader guard;
- `genK22_one_barrier_per_cta`, `genK22_barrier_events`: no CTA passes both guards, and the F5
  events of a thread's first barrier are the hand model's DL-85 lowering at `threads = 256`;
- `genK22_clear_threadLibraryAt`, `genK22_clear_builder`, `genK22_clear_share`: the clears
  `DL:89` and `DL:120` run in the segment with the F10 builder, each thread's share of
  `[0, 256)` at width 4 (stop 1 of the first hand-back, cleared by F15);
- `genK22_expertClear_ownRow`, `genK22_rankClear_crossRow`: the expert buffer is cleared row by
  row; for every width `v ≤ 4` the rank buffer clear crosses rows;
- `genK22_rankClear_beforeBarrier`: in the `DL:118` arm the clear `DL:120` and the increment
  `DL:143` precede the DL-85 barrier with no site between them, so that barrier orders neither
  against the other thread's (blocker (2)); hence the named premise `RankClearBarrier`;
- `genBodyC_rankArm`, `genK22C_rank_barrier_events`: under that premise the clear barrier
  separates the two, the body still passes the uniformity check, and the DL-85 rank barrier
  becomes the second barrier of a rank-CTA thread, with return threshold `2 * 256` (the
  counter offset of plan §4 row 6);
- `factoryBinding_numSMs`, `factoryBinding_expertsPerRank`, `factoryBinding_of`: the caller-side
  binding `FactoryBinding` of the factory arguments `DL:1–8` to `LayoutParams` (the #2580
  admission entry; no claim about the factory, which `genK22_factory_refused` records).

**Stated, not proved:** `simAgent` (with `simAgent_inj`), `EventSim`, `OccSim` and `CurSim`,
the step-to-run simulation onto `k22Launch L rank {}` (plan §6); `GenK22Correct`, the
judgments of `k22_correct` on `genLaunchC` under `DL85CompilerBarrier` and `RankClearBarrier`;
`GenK22QuotedNotDRF`, a candidate (#1709 vocabulary) on the quoted body.

**Not covered:** the proofs of the simulation, of `GenK22Correct` and of the candidate;
`SoundLaunch`, of which `Nested.threadLaunchAt_footprints` gives only the `footprints` field,
at thread-scoped cursors (DL-135 (1)). -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg LayoutParams K22PC k22StartPC DL85CompilerBarrier)
open VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion
  (insertedBody quotedBody barrier isExpertRead isRankRead beforeList)

/-! ## 1. The generated body and launch -/

/-- The statements of `with T.Kernel(...) as bx:` in a `prim_func` body. -/
def kernelStmts : List Statement → List Statement
  | [.kernel _ _ b] => b
  | _ => []

/-- UNSIGNED. The body of the per-thread launch for configuration `cfg`. -/
def genBody (cfg : K22BarrierCfg) : List Statement :=
  SyncCut.declareThreads 256 :: kernelStmts (insertedBody cfg)

/-- UNSIGNED. The stated partition of the two shared clears `DL:89` and `DL:120` (DL-130): the
threads `[0, 256)` of the CTA and vector width 4. The body has no other shared or global fill,
clear or copy; the local clear `DL:129` stays whole. -/
def k22Plan : Ops.FillPlan := fun _ => (0, 256, 4)

/-- UNSIGNED. The generated K22 launch: F15's `Nested.threadLaunchAt`, the nested-site walk of
F7a with the per-thread library of F10b, on `genBody cfg`, with no signal words (`DL:78–154`
declares none). -/
noncomputable def genLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAt k22Plan env σ threads (genBody cfg) []

/-- Each participating thread runs the nested-site program with the per-thread library. -/
theorem genLaunch_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {cfg : K22BarrierCfg} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (genLaunch env σ threads cfg).program a.threadAgent =
      Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) :=
  Nested.threadLaunchAt_program h

theorem ok_of_toBool {b : Except String Unit} (h : b.toBool = Bool.true) : b = .ok () := by
  cases b with
  | ok u => cases u; rfl
  | error e => exact absurd h (by simp [Except.toBool])

/-- The F12 body passes F7a's uniformity check (DL-120), so no participant is refused. -/
theorem genBody_uniform (cfg : K22BarrierCfg) : Nested.uniformCheck (genBody cfg) = .ok () := by
  apply ok_of_toBool
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> decide +kernel

theorem genLaunch_start (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) :
    (genLaunch env σ threads cfg).start =
      (Scale.threadLaunchAt k22Plan env σ threads (genBody cfg) []).start :=
  Nested.threadLaunchAt_start (genBody_uniform cfg)

/-! ## 2. Sites -/

mutual
/-- A site that the F7a walk refuses: hidden in a loop, a role or a `while`, rather than
under a branch (mirrors `Nested.walkS` and `Nested.plain`). -/
def hidesInLoop (sig : List Name) : Statement → Bool
  | .branch c y n =>
    if Cursor.site sig (.branch c y n) then Bool.false else hidesInLoopL sig y || hidesInLoopL sig n
  | s => !Cursor.site sig s && Macro.anyNested (Cursor.site sig) s

def hidesInLoopL (sig : List Name) : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hidesInLoop sig s || hidesInLoopL sig ss
end

/-- The body has a site exactly when some barrier is inserted. -/
theorem genBody_sites (cfg : K22BarrierCfg) :
    Macro.anyNestedList (Cursor.site []) (genBody cfg) = (cfg.expertBarrier || cfg.rankBarrier) := by
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> decide +kernel

theorem genBody_noLoopSite (cfg : K22BarrierCfg) : hidesInLoopL [] (genBody cfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> decide +kernel

/-! ## 3. The two spliced branches -/

/-- `DL:95` and `DL:118` in the generated body. -/
def dl95 (cfg : K22BarrierCfg) : Statement := (genBody cfg)[8]?.getD .breakLoop
def dl118 (cfg : K22BarrierCfg) : Statement := (genBody cfg)[15]?.getD .breakLoop

def armOf : Statement → List Statement
  | .branch _ y _ => y
  | _ => []

def expertGuard : Value := .binary .lt (.ident `expert_begin_idx) (.ident `expert_end_idx)
def rankGuard : Value :=
  .binary .and (.binary .ge (.ident `rank_begin_idx) (.integer 0))
    (.binary .lt (.ident `rank_begin_idx) (.ident `rank_end_idx))

/-- `DL:95` is the expert guard with no else arm. With the expert barrier inserted, its arm
holds the barrier directly before the `DL:103` reader guard, and the branch is no site itself. -/
theorem dl95_arm (cfg : K22BarrierCfg) (h : cfg.expertBarrier = Bool.true) :
    dl95 cfg = .branch expertGuard (armOf (dl95 cfg)) [] ∧
      beforeList isExpertRead (armOf (dl95 cfg)) = Bool.true ∧
      Cursor.site [] (dl95 cfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases e
  · exact absurd h Bool.false_ne_true
  cases r <;> exact ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem dl118_arm (cfg : K22BarrierCfg) (h : cfg.rankBarrier = Bool.true) :
    dl118 cfg = .branch rankGuard (armOf (dl118 cfg)) [] ∧
      beforeList isRankRead (armOf (dl118 cfg)) = Bool.true ∧
      Cursor.site [] (dl118 cfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd h Bool.false_ne_true
  cases e <;> exact ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- **F7a on F12, `DL:95`.** In every frame, the walk of the generated `DL:95` evaluates the
expert guard and continues with the selected arm, then the statements after the branch. -/
theorem genK22_dl95_splice (cfg : K22BarrierCfg) (h : cfg.expertBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement)
    (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk (dl95 cfg) after K).run f = (do
      let .boolean b ← Expr.eval f expertGuard | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then armOf (dl95 cfg) else []) after K).run f) := by
  obtain ⟨hd, -, hs⟩ := dl95_arm cfg h
  rw [hd] at hs ⊢
  obtain ⟨e, r⟩ := cfg
  cases e
  · exact absurd h Bool.false_ne_true
  cases r <;> exact Nested.walkS_branch ctx [] chk hs (by decide +kernel) f

/-- **F7a on F12, `DL:118`.** -/
theorem genK22_dl118_splice (cfg : K22BarrierCfg) (h : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement)
    (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk (dl118 cfg) after K).run f = (do
      let .boolean b ← Expr.eval f rankGuard | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then armOf (dl118 cfg) else []) after K).run f) := by
  obtain ⟨hd, -, hs⟩ := dl118_arm cfg h
  rw [hd] at hs ⊢
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd h Bool.false_ne_true
  cases e <;> exact Nested.walkS_branch ctx [] chk hs (by decide +kernel) f

/-! ## 4. The barrier events -/

/-- The F5 cut at a thread's first barrier (phases 0 and 1) emits the arrival and the return
of the hand model's DL-85 lowering at `threads = 256`. -/
theorem genK22_barrier_events (c : Cta) (g tx : Nat) :
    (Primitive.TileLangSync.blockBarrier
      { issuer := .thread c 0 tx, barrier := ⟨.barrier c, "dl85_shared_sync", 0⟩, epoch := 1,
        named := [], threads := 256, warps := (256 + 31) / 32 } =
      some (.barrier (SyncCut.half c 256 0) (SyncCut.half c 256 1) Bool.false)) ∧
    SyncCut.blockEvent (.thread c g tx) 256 0 = .ok (SyncCut.half c 256 0) ∧
    SyncCut.blockEvent (.thread c g tx) 256 1 = .ok (SyncCut.half c 256 1) := by
  refine ⟨?_, SyncCut.blockEvent_eq 0 (by decide), SyncCut.blockEvent_eq 1 (by decide)⟩
  rw [Layout.k22_dl85_barrier_lower c tx 256 (by decide)]
  rfl

/-- **One barrier per CTA**, on the source arithmetic of `DL:90–93` and `DL:111–116` over the
integers (`T.ceildiv(n, d) = (n + d - 1) // d`, int32 range not modelled): no CTA passes both the
expert guard `DL:95` and the rank guard `DL:118`. So every thread issues at most one barrier, at
phases 0 and 1 (`genK22_barrier_events`), and the return threshold is `1 * 256`, as in the hand
model, although both barriers use the one block phase object. -/
theorem genK22_one_barrier_per_cta (bx numExperts : Int) (hE : 0 ≤ numExperts)
    (hexp : bx * 4 < min (bx * 4 + 4) numExperts) :
    ¬ (0 ≤ (bx - (numExperts + 4 - 1) / 4) * 8) := by
  omega

/-! ## 5. `T.clear` (`DL:89`, `DL:120`) -/

/-- **Expert buffer.** With width 4, thread `a` clears exactly row `a` of `[256, 4]`. -/
theorem genK22_expertClear_ownRow (a b : Nat) (hb : b < 4) :
    Ops.fillOwner 4 256 (Ops.flatIndex [256, 4] [a, b]) = a % 256 := by
  rw [Ops.fillOwner, Ops.flatIndex_two]
  congr 1
  omega

/-- **Rank buffer.** For every width `v ≤ 4`, the thread that clears cell `[1, 0]` of
`[256, 8]` is not thread 1, which increments that cell at `DL:143`. -/
theorem genK22_rankClear_crossRow (v : Nat) (hv : 0 < v) (hv4 : v ≤ 4) :
    Ops.fillOwner v 256 (Ops.flatIndex [256, 8] [1, 0]) ≠ 1 := by
  rw [Ops.fillOwner, Ops.flatIndex_two]
  have : v = 1 ∨ v = 2 ∨ v = 3 ∨ v = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide

/-- `DL:89`, `T.clear(tokens_per_expert_per_thread)`. -/
def dl89 : Statement := (genBody {})[3]?.getD .breakLoop

theorem dl89_eq : dl89 = .invoke `T.clear [.pos (.ident `tokens_per_expert_per_thread)] := rfl

/-- **Stop 1, cleared by F15.** In `genLaunch` the walk runs `DL:89` in the segment with the
per-thread library. -/
theorem genK22_clear_threadLibraryAt (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement) (K : Walk) :
    Nested.plain ctx [] chk dl89 after K
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
      .seq (stmtFx ctx dl89 (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) K := by
  unfold Nested.plain
  rw [if_neg (by decide +kernel), if_neg (by decide +kernel)]

/-- The per-thread library builds `T.clear` with the F10 builder on `k22Plan`. -/
theorem genK22_clear_builder (ctx : Worker) :
    Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan `T.clear =
      some (Ops.threadClearBuilder k22Plan) := rfl

/-- On a shared buffer, the clear contract is the thread's share of `[0, 256)` at width 4, the
partition of `genK22_expertClear_ownRow` and `genK22_rankClear_crossRow`. -/
theorem genK22_clear_share (a : Agent) (buffer : Expr.Region) (v : VeriTile.Triton.MemCell)
    {c : Cta} (h : buffer.base.space = .shared c) :
    Ops.threadFillFor k22Plan a buffer v = .ok (Ops.threadFillContract a buffer v 0 256 4) := by
  simp only [Ops.threadFillFor, h, k22Plan]

/-! ## 6. The factory -/

/-- **Stop 2.** The quoted reference is a kernel factory, which `ScaleArgs` does not
specialize. -/
theorem genK22_factory_refused :
    (match ScaleArgs.ofSpecializedKernel VeriTile.Bench.References.GetDispatchLayout.program 0 1 [0]
        [0, 0, 0] (fun _ => Bool.false) (support := Ops.supportConservative) with
      | .error e => e
      | .ok _ => "") = "specialize the kernel factory first" := by
  decide +kernel

/-! ## 7. Blocker (2): the rank-buffer clear `DL:120` against the increment `DL:143` -/

/-- `DL:120`, `T.clear(tokens_per_rank_per_thread)`. -/
def dl120Stmt : Statement := .invoke `T.clear [.pos (.ident `tokens_per_rank_per_thread)]

/-- `DL:143`, `tokens_per_rank_per_thread[tx, j - rank_begin_idx] += 1`. -/
def isRankRowUpdate : Statement → Bool
  | .update (.index `tokens_per_rank_per_thread _) _ _ => Bool.true
  | _ => Bool.false

/-- **Why the DL-85 barrier cannot order `DL:120` before `DL:143`.** With the rank barrier
inserted, the `DL:118` arm holds the clear at index 1, the `DL:127` loop with the increment
`DL:143` at index 6 and the barrier at index 7, and its first seven statements neither are nor
hide a site. The walk therefore runs the clear share and the increments of a thread in one
segment, before the thread's only cut: the barrier comes after both and orders neither against
the other thread's. With `genK22_rankClear_crossRow`, another thread's share clears cell
`[1, 0]` in a segment concurrent with the segment in which thread 1 increments it. -/
theorem genK22_rankClear_beforeBarrier (cfg : K22BarrierCfg) (h : cfg.rankBarrier = Bool.true) :
    (armOf (dl118 cfg))[1]? = some dl120Stmt ∧
      ((armOf (dl118 cfg))[6]?.map (Macro.anyNested isRankRowUpdate)) = some Bool.true ∧
      (armOf (dl118 cfg))[7]? = some barrier ∧
      Macro.anyNestedList (Cursor.site []) ((armOf (dl118 cfg)).take 7) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd h Bool.false_ne_true
  cases e <;> exact ⟨rfl, by decide +kernel, rfl, by decide +kernel⟩

/-! ## 8. The fallback: the named premise `rankClearBarrier`

The cross-row share (`genK22_rankClear_crossRow`) and the position of the DL-85 barrier
(`genK22_rankClear_beforeBarrier`) leave only the barrier disjunct of the hand model's
`DL85ClearOrdering` for the rank buffer. It is a named premise, as the DL-85 insertion is: a CTA
barrier directly after `DL:120`, inserted when `clearCfg.rankClearBarrier`. Nothing here proves
that TileLang inserts it (DL-85; the generated CUDA of one geometry, `gpu-results` `3c42cd52`,
has a `__syncthreads()` after each clear). The expert buffer needs no premise: its share is the
thread's own row (`genK22_expertClear_ownRow`). -/

/-- UNSIGNED named premise (tier B, an owner question on #2597): TileLang lowering inserts a CTA
barrier directly after the rank clear `DL:120`. -/
structure RankClearBarrier (clearCfg : Layout.K22ClearCfg) : Prop where
  inserted : clearCfg.rankClearBarrier = Bool.true

/-- `DL:120` itself. -/
def isDl120 : Statement → Bool
  | .invoke `T.clear [.pos (.ident `tokens_per_rank_per_thread)] => Bool.true
  | _ => Bool.false

/-- A barrier after each `DL:120` clear in the arms of a top-level branch (`DL:120` sits in the
`DL:118` arm). -/
def afterClear : Statement → Statement
  | .branch c yes no =>
    .branch c (yes.flatMap fun s => if isDl120 s then [s, barrier] else [s])
      (no.flatMap fun s => if isDl120 s then [s, barrier] else [s])
  | s => s

/-- UNSIGNED. The generated body under both premises: the F12 body with the clear barrier when
`clearCfg.rankClearBarrier`. -/
def genBodyC (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : List Statement :=
  if clearCfg.rankClearBarrier then (genBody cfg).map afterClear else genBody cfg

/-- UNSIGNED. The generated launch on `genBodyC`. -/
noncomputable def genLaunchC (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAt k22Plan env σ threads (genBodyC cfg clearCfg) []

theorem genBodyC_of_not (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : clearCfg.rankClearBarrier = Bool.false) : genBodyC cfg clearCfg = genBody cfg := by
  simp [genBodyC, h]

/-- `DL:118` in `genBodyC`. -/
def dl118C (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : Statement :=
  (genBodyC cfg clearCfg)[15]?.getD .breakLoop

/-- With the premise, the body still passes the uniformity check and hides no site in a loop,
and the `DL:118` arm puts a barrier (index 2) between the clear (index 1) and the increment
(index 7): the clear share and the increments are in different segments of every thread. -/
theorem genBodyC_rankArm (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) :
    Nested.uniformCheck (genBodyC cfg clearCfg) = .ok () ∧
      hidesInLoopL [] (genBodyC cfg clearCfg) = Bool.false ∧
      dl118C cfg clearCfg = .branch rankGuard (armOf (dl118C cfg clearCfg)) [] ∧
      (armOf (dl118C cfg clearCfg))[1]? = some dl120Stmt ∧
      (armOf (dl118C cfg clearCfg))[2]? = some barrier ∧
      Cursor.site [] barrier = Bool.true ∧
      ((armOf (dl118C cfg clearCfg))[7]?.map (Macro.anyNested isRankRowUpdate)) = some Bool.true := by
  have hc := h.inserted
  simp only [genBodyC, dl118C, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;>
    exact ⟨ok_of_toBool (by decide +kernel), by decide +kernel, rfl, rfl, rfl, by decide +kernel,
      by decide +kernel⟩

/-- **The counter offset (plan §4 row 6).** With the clear barrier, the DL-85 rank barrier is a
rank-CTA thread's second barrier: the F5 cut emits it at phases 2 and 3, on the one block phase
object, with return threshold `2 * 256`; the hand model's rank barrier waits for `1 * 256` on its
own phase `1`. -/
theorem genK22C_rank_barrier_events (c : Cta) (g tx : Nat) :
    SyncCut.blockEvent (.thread c g tx) 256 2 =
        .ok (.bump ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩) ∧
      SyncCut.blockEvent (.thread c g tx) 256 3 =
        .ok (.wait (SyncCut.phaseObject c 256) .ge (2 * 256) (.atomic .cta .acquire)) := by
  rw [SyncCut.blockEvent_eq 2 (by decide), SyncCut.blockEvent_eq 3 (by decide)]
  exact ⟨rfl, rfl⟩

/-! ## 9. The step-to-run simulation onto `k22Launch L rank {}`: statements (plan §6)

Not proved here. `simAgent` is the actor map of plan §2, `EventSim` the barrier-event map of
plan §4 row 6, `OccSim` the segment ↔ event-block correspondence and `CurSim` the cursor
correspondence at segment boundaries (plan §4 row 8). `φ` maps hand addresses to generated
ones (`Nat.pair` to row-major, plan §4 rows 1–4); `extra` holds the generated accesses with no
hand counterpart (thread-private names, the rank-CTA expert scratch, the read-only `topk_idx`). -/

/-- The hand agent of a generated thread: the warp field is renamed to 0. -/
def simAgent : Agent → Agent
  | .thread c _ tx => .thread c 0 tx
  | a => a

/-- One-to-one on generated threads, whose warp field is `tx / 32`. -/
theorem simAgent_inj {c c' : Cta} {t t' : Nat}
    (h : simAgent (.thread c (t / 32) t) = simAgent (.thread c' (t' / 32) t')) :
    c = c' ∧ t = t' := by
  simpa [simAgent] using h

/-- The hand barrier event on hand phase `j` and the generated event of phase `k` on CTA `c`,
where `off` barriers of the thread precede it. -/
def EventSim (c : Cta) (j off : Nat) (hand gen : Event) : Prop :=
  ∃ k, k / 2 = off ∧ gen = SyncCut.half c 256 k ∧
    hand = if k % 2 = 0 then .bump ⟨.phase c j, .add, 1, .atomic .cta .release⟩
      else .wait (.phase c j) .ge (1 * 256) (.atomic .cta .acquire)

/-- Step-to-run occurrence correspondence. A generated segment stands for the block `ys` of
hand occurrences of its thread: every hand store address is written by the segment under `φ`,
every hand load address is read under `φ`, and every other generated access is in `extra`. A
generated barrier event stands for one hand barrier event, or for none when it is a clear
barrier (`k / 2 < off`). -/
def OccSim (φ : Addr → Addr) (extra : Set Addr) (c : Cta) (j off : Nat) :
    Occurrence → List Occurrence → Prop
  | .segment a R W, ys =>
      (∀ y ∈ ys, ∃ e, y = .issued (simAgent a) e ∧ e.actor = simAgent a) ∧
      (∀ q, (∃ y ∈ ys, y.access q .store .plain) → φ q ∈ W) ∧
      (∀ q, (∃ y ∈ ys, y.access q .load .plain) → φ q ∈ R) ∧
      (∀ p ∈ W, p ∈ extra ∨ ∃ q, p = φ q ∧ ∃ y ∈ ys, y.access q .store .plain) ∧
      (∀ p ∈ R, p ∈ extra ∨ ∃ q, p = φ q ∧ ∃ y ∈ ys, y.access q .load .plain)
  | .issued a e, ys =>
      (ys = [] ∧ ∃ k, k / 2 < off ∧ e.event = SyncCut.half c 256 k) ∨
      ∃ e', ys = [.issued (simAgent a) e'] ∧ e'.actor = simAgent a ∧ EventSim c j off e'.event e.event
  | _, _ => False

/-- The hand PC of thread `(bx, tx)` once its block barrier has returned. -/
def afterWaitPC (L : LayoutParams) (bx tx : Nat) : K22PC :=
  if bx < L.smBegin then (if tx < L.expertCount bx then .expRedLoad 0 0 else .done)
  else (if tx < L.rankCount bx then .rankRedLoad 0 0 else .done)

/-- Cursor correspondence at segment boundaries for thread `(bx, tx)` running `body`: both at
the start; the generated thread at a clear barrier while the hand thread has not moved; both at
the same DL-85 barrier event; both past the DL-85 barrier with no site left in the generated
statements; both finished. -/
inductive CurSim (L : LayoutParams) (bx tx : Nat) (body : List Statement) (c : Cta) (j off : Nat) :
    Option (VeriTile.Dist.Cursor (Except String Cursor)) → Option (VeriTile.Dist.Cursor K22PC) → Prop
  | start (p : Cursor) (hp : p.todo = body) :
      CurSim L bx tx body c j off (some (.ready (.ok p))) (some (.ready (k22StartPC L bx tx)))
  | atClearBarrier (e : Emission) (gk : List (Option VeriTile.Triton.MemCell) → Except String Cursor)
      (k : Nat) (hk : k / 2 < off) (he : e.event = SyncCut.half c 256 k) :
      CurSim L bx tx body c j off (some (.waiting e [] gk)) (some (.ready (k22StartPC L bx tx)))
  | atBarrier (e e' : Emission) (gk : List (Option VeriTile.Triton.MemCell) → Except String Cursor)
      (hk : List (Option VeriTile.Triton.MemCell) → K22PC) (ha : e'.actor = simAgent e.actor)
      (hev : EventSim c j off e'.event e.event) :
      CurSim L bx tx body c j off (some (.waiting e [] gk)) (some (.waiting e' [] hk))
  | afterBarrier (p : Cursor) (hp : Macro.anyNestedList (Cursor.site []) p.todo = Bool.false) :
      CurSim L bx tx body c j off (some (.ready (.ok p))) (some (.ready (afterWaitPC L bx tx)))
  | finished : CurSim L bx tx body c j off none none

/-! ## 10. `genK22_correct` and the quoted negative: statements -/

/-- The hand postcondition `K22LayoutPost` read through `φ` and the value map `ψ` (`Nat` and
`bool` to `int32` and `bool` cells, plan §4 row 3). -/
def GenK22Post (L : LayoutParams) (rank : Rank) (φ : Addr → Addr)
    (ψ : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell) (σ₀ : DistState)
    (f : Config (Except String Cursor)) : Prop :=
  (∀ e : Fin L.numExperts, f.mem.cell (φ (Layout.numTokensPerExpertAddr rank e.val)) =
      ψ (.of .nat (L.specNumTokensPerExpert e))) ∧
    (∀ r : Fin L.numRanks, f.mem.cell (φ (Layout.numTokensPerRankAddr rank r.val)) =
      ψ (.of .nat (L.specNumTokensPerRank r))) ∧
    (∀ (t : Fin L.numTokens) (r : Fin L.numRanks),
      f.mem.cell (φ (Layout.isTokenInRankAddr rank t.val r.val)) =
        ψ (.of .bool (L.specIsTokenInRank t r))) ∧
    (∀ p, (∀ q, Layout.IsK22WrittenAddr L rank q → p ≠ φ q) → f.mem.cell p = σ₀.cell p ∨
      p ∈ {p | ∃ c, p.space = .shared c})

/-- UNSIGNED, stated and **not proved** (plan §6 step 3). `genK22_correct`: the judgments of
`k22_correct` on the generated launch, under `DL85CompilerBarrier cfg` and the named premise
`RankClearBarrier clearCfg`. `SoundLaunch` is left out: `Nested.threadLaunchAt_footprints`
gives the `footprints` field only at cursors whose names are scoped to the thread (DL-135 (1)),
and the other fields are not stated for this launch. -/
def GenK22Correct (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (φ : Addr → Addr)
    (ψ : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell) (σ₀ : DistState) : Prop :=
  DL85CompilerBarrier cfg → RankClearBarrier clearCfg →
    let l := genLaunchC env σ threads cfg clearCfg
    DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
      CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ ∧
      ImplementsAll l σ₀ (GenK22Post L rank φ ψ σ₀)

/-- UNSIGNED, a **candidate** statement, not proved (#1709 vocabulary): the generated launch of
the body as quoted, with neither DL-85 barrier and no clear barrier, is not DRF. The hand-model
counterparts are `neg_k22_droppedExpertBarrier_not_drf` and `neg_k22_droppedRankBarrier_not_drf`;
the generated CUDA of one geometry has the barriers (`gpu-results` `3c42cd52`). -/
def GenK22QuotedNotDRF (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (σ₀ : DistState) : Prop :=
  ¬ DRF (genLaunch env σ threads { expertBarrier := Bool.false, rankBarrier := Bool.false }) σ₀

/-- The quoted body is the F12 body with no insertion. -/
theorem genBody_quoted :
    genBody { expertBarrier := Bool.false, rankBarrier := Bool.false } =
      SyncCut.declareThreads 256 :: kernelStmts quotedBody := by
  simp only [genBody, insertedBody]
  rw [DL85Insertion.insertList_of_noAnchor (fun c => by simp [DL85Insertion.dl85Anchor])]

/-! ## 11. The #2580 admission entry: a caller-side binding of the factory (`DL:1–8`)

`ScaleArgs` refuses the factory (`genK22_factory_refused`). The admission entry is a binding the
caller states: the factory arguments `num_topk`, `num_experts`, `num_ranks` and the dynamic
`num_tokens` are the hand model's, and the constants `threads`, `experts_per_sm`,
`ranks_per_sm` (`DL:2–4`) are `L`'s. It makes no claim about the factory. -/

structure FactoryBinding (L : LayoutParams) (numTopk numExperts numRanks numTokens : Nat) : Prop where
  topk : numTopk = L.topK
  experts : numExperts = L.numExperts
  ranks : numRanks = L.numRanks
  tokens : numTokens = L.numTokens
  threads : L.threads = 256
  expertsPerSM : L.expertsPerSM = 4
  ranksPerSM : L.ranksPerSM = 8

/-- Under the binding, `num_sms` of `DL:5` is the hand model's grid. -/
theorem factoryBinding_numSMs {L : LayoutParams} {nt ne nr nk : Nat}
    (h : FactoryBinding L nt ne nr nk) : (ne + 4 - 1) / 4 + (nr + 8 - 1) / 8 = L.numSMs := by
  obtain ⟨-, rfl, rfl, -, -, h4, h8⟩ := h
  simp only [Layout.LayoutParams.numSMs, Layout.LayoutParams.smBegin, Layout.LayoutParams.rankSMs, h4, h8]

/-- Under the binding, `experts_per_rank` of `DL:6` is the hand model's. -/
theorem factoryBinding_expertsPerRank {L : LayoutParams} {nt ne nr nk : Nat}
    (h : FactoryBinding L nt ne nr nk) : ne / nr = L.expertsPerRank := by
  obtain ⟨-, rfl, rfl, -, -, -, -⟩ := h
  rfl

/-- Every `L` with the source constants has the binding. -/
theorem factoryBinding_of (L : LayoutParams) (h256 : L.threads = 256) (h4 : L.expertsPerSM = 4)
    (h8 : L.ranksPerSM = 8) : FactoryBinding L L.topK L.numExperts L.numRanks L.numTokens :=
  ⟨rfl, rfl, rfl, rfl, h256, h4, h8⟩

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
