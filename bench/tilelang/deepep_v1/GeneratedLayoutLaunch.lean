import bench.tilelang.deepep_v1.DL85Insertion
import VeriTile.TileLang.Scale.CursorNested
import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Ops.FillPartition

/-! # K22: the generated launch of `get_dispatch_layout_main` on the #2804 stack (#2597)

UNSIGNED. Stacked simulation work for K22, built on F5 (`T.sync_threads()` cut), F7a (sites
nested under local branches), F10/F10b (per-thread `T.fill`/`T.clear`) and F12 (the DL-85
insertion). It changes no signed statement and no hand-model definition.

`genBody cfg` is the body the per-thread launch runs: the block thread count that the F5 cut
needs (`SyncCut.declareThreads 256`, the source constant `threads = 256`), then the kernel
statements of the F12 output `insertedBody cfg`. `genLaunch` runs it through
`Nested.threadLaunch`, the F7a launch.

**Proved (symbolic in the worker, the checker, the frame and the continuation):**
- `genBody_sites`, `genBody_noLoopSite`: the only communication sites of the body are the
  inserted barriers, one per enabled anchor, and none sits in a loop or a role, so the F7a walk
  never takes its loop refusal on this body;
- `genK22_dl95_splice`, `genK22_dl118_splice`: at `DL:95` and `DL:118` the F7a walk evaluates the
  CTA-uniform guard and continues with the F12 arm, which ends with the barrier before the
  reader guard (`dl95_arm`, `dl118_arm`);
- `genK22_one_barrier_per_cta`: on the source arithmetic, no CTA passes both guards, so each
  thread issues at most one barrier;
- `genK22_barrier_events`: the two events the F5 cut emits at the first barrier of a thread are
  the arrival and the return of the hand model's DL-85 lowering `k22_dl85_barrier_lower` at
  `threads = 256`;
- `genK22_expertClear_ownRow`, `genK22_rankClear_crossRow`: under the F10 partition with vector
  width 4, the expert buffer `[256, 4]` (`DL:88`) is cleared row by row, each thread its own row,
  while the rank buffer `[256, 8]` (`DL:119`) is not: for every width `v ≤ 4`, cell `[1, 0]` is
  cleared by a thread other than thread 1, which later increments it (`DL:143`).

**Where the generated launch stops (recorded, not worked around):**
- `genK22_clear_libraryAt`: the F7a walk runs `T.clear` (`DL:89`, `DL:120`) with the default
  library `libraryAt`, the tile-level clear in which every thread writes every cell. The F10b
  library `threadLibraryAt` reaches only `Scale.threadLaunchAt`, whose flat cursor refuses the
  nested barriers. No launch on the stack combines the two.
- `genK22_factory_refused`: `ScaleArgs.ofSpecializedKernel` refuses the quoted reference with
  "specialize the kernel factory first" (`DL:1–8`, the factory parameters `num_topk`,
  `num_experts`, `num_ranks` and the derived `num_sms`). The thread arguments must be supplied by
  the caller.

**Not covered:** the step-to-run simulation onto `k22Launch`, and hence `genK22_correct` and the
moved negatives. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout (K22BarrierCfg)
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

/-- UNSIGNED. The generated K22 launch: F7a's nested-site program on `genBody cfg`, with no
signal words (`DL:78–154` declares none). -/
noncomputable def genLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunch env σ threads (genBody cfg) []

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

/-- **Stop 1.** The F7a walk runs `DL:89` with `stmtFx`'s default library `libraryAt`, not with
the F10b per-thread library. -/
theorem genK22_clear_libraryAt (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) :
    Nested.plain ctx [] chk dl89 after K = .seq (stmtFx ctx dl89) K := by
  unfold Nested.plain
  rw [if_neg (by decide +kernel), if_neg (by decide +kernel)]

/-! ## 6. The factory -/

/-- **Stop 2.** The quoted reference is a kernel factory, which `ScaleArgs` does not
specialize. -/
theorem genK22_factory_refused :
    (match ScaleArgs.ofSpecializedKernel VeriTile.Bench.References.GetDispatchLayout.program 0 1 [0]
        [0, 0, 0] (fun _ => Bool.false) (support := Ops.supportConservative) with
      | .error e => e
      | .ok _ => "") = "specialize the kernel factory first" := by
  decide +kernel

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
