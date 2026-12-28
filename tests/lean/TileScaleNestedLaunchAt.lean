import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References

/-! F15 (#2804) tests: the combined launch `Nested.threadLaunchAt` on K22 and K24.

**K22** (`get_dispatch_layout_main`, plan `K22.md`, TileScale `9ba8a605`). The quoted body with the
F12 inserts (one `T.sync_threads()` before `DL:103` and before `DL:147`, as in the F7a tests)
passes `uniformCheck`, so `Nested.threadLaunchAt` starts it. Each thread runs the nested-site
program with the per-thread library. Its walk runs `DL:89` `T.clear(tokens_per_expert_per_thread)`
and, inside the `DL:118` arm that the walk splices, `DL:120` `T.clear(tokens_per_rank_per_thread)`
with the thread's share of the pinned partition (plan `(0, 256, v)`, DL-130). Two threads' shares
are disjoint. The plain `Nested.threadLaunch` builds the whole-buffer `clearContract` instead.

**K24** (`cached_notify_dispatch_main`, plan `K23-K24-K27.md`). The patched body: patched 209
`tx = T.get_thread_binding()`, then the quoted `DD:201`–`DD:208`, then patched 218 to 221,
`if tx < num_ranks:` / `T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")` and
`T.sync_threads()`. It passes `uniformCheck`: the load is per-thread and the barrier is at top
level. From the cursor at patched 219, the walk of a thread with `tx < num_ranks` stops at the
`T.ld` site, and that of any other thread at the `T.sync_threads()` site.

Mutation (recorded in the PR): with `Nested.threadLaunch` in place of `Nested.threadLaunchAt` in
`k22_program`, the build fails. -/
namespace TileScaleNestedLaunchAtTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Exec
  VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell BlockState)

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def parts : Option Statement → Value × List Statement × List Statement
  | some (.branch c y n) => (c, y, n)
  | _ => (.boolean Bool.false, [], [])

private def sync : Statement := .invoke `T.sync_threads []

/-- The F12 position: before the arm's last statement (`DL:103`, `DL:147`). -/
private def insertSync (arm : List Statement) : List Statement :=
  arm.dropLast ++ sync :: arm.getLast?.toList

private def k22 := kernelBody VeriTile.Bench.References.GetDispatchLayout.program
private def dl95 := parts k22[7]?
private def dl118 := parts k22[14]?

/-- The K22 body with the two F12 inserts. -/
private def k22F12 : List Statement :=
  (k22.set 7 (.branch dl95.1 (insertSync dl95.2.1) dl95.2.2)).set 14
    (.branch dl118.1 (insertSync dl118.2.1) dl118.2.2)

/-- `DL:89` and `DL:120`. -/
private def clear89 : Statement := .invoke `T.clear [.pos (.ident `tokens_per_expert_per_thread)]
private def clear120 : Statement := .invoke `T.clear [.pos (.ident `tokens_per_rank_per_thread)]

-- The quoted sites: `DL:89` is statement 2 of the body, `DL:120` statement 1 of the `DL:118` arm.
#guard k22[2]? == some clear89
#guard dl118.2.1[1]? == some clear120

/-! ## K22: the launch -/

private def cta : Cta := ⟨0, [0]⟩
private def thread (tx : Nat) : Agent := .thread cta (tx / 32) tx

/-- Thread `tx` of a 256-thread CTA (`threads = 256`). -/
private def args (tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := cta
  grid := [1]
  threads := [256, 1, 1]
  threadCoord := [tx, 0, 0]
  support := Ops.supportConservative

private theorem args_agent (tx : Nat) : (args tx).threadAgent = thread tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, args, thread,
    warpSize]

private def threads (tx : Nat) (t : Agent) : Option ScaleArgs :=
  if t = thread tx then some (args tx) else none

private theorem threads_self (tx : Nat) : threads tx (args tx).threadAgent = some (args tx) := by
  simp [threads, args_agent]

/-- The partition parameters `(lo, n, v)` of DL-130 for both buffers: the 256 threads and the
vector width `v`. -/
private def plan (v : Nat) : FillPlan := fun _ => (0, 256, v)

/-- Thread `tx`'s per-thread library. -/
private noncomputable def lib (v tx : Nat) : Ops.Library :=
  threadLibraryAt (args tx).worker.mode (args tx).worker.support (args tx).worker.rounding (plan v)

/-- The K22 body with the F12 inserts passes the uniformity check (DL-120). -/
private def passes (b : List Statement) : Bool :=
  match Nested.uniformCheck b with | .ok _ => Bool.true | .error _ => Bool.false

private theorem k22_passes : passes k22F12 = Bool.true := by decide +kernel

theorem k22_uniform : Nested.uniformCheck k22F12 = .ok () := by
  have h := k22_passes
  unfold passes at h
  split at h
  · rename_i u hu; cases u; exact hu
  · cases h

/-- So `Nested.threadLaunchAt` starts it as `Scale.threadLaunchAt` does (no warp exchange site,
#2804 P12). -/
theorem k22_start (v : Nat) (env : Launch Unit) (σ₀ : DistState) (tx : Nat) :
    (Nested.threadLaunchAt (plan v) env σ₀ (threads tx) k22F12 []).start =
      (threadLaunchAt (plan v) env σ₀ (threads tx) k22F12 []).start :=
  Nested.threadLaunchAt_start k22_uniform (by decide +kernel) (by decide +kernel) (by decide +kernel)
    fun actor a ht => by
    unfold threads at ht
    split at ht
    · cases ht
      exact Nested.preLowerBody_id_of_no_bool (by decide +kernel) rfl (by decide +kernel) (by decide +kernel)
    · cases ht

/-- Thread `tx` runs the loop-walk program (`Unroll.program`, #2804 P5b) with its per-thread
library. -/
theorem k22_program (v : Nat) (env : Launch Unit) (σ₀ : DistState) (tx : Nat) :
    (Nested.threadLaunchAt (plan v) env σ₀ (threads tx) k22F12 []).program (thread tx) =
      Scale.Unroll.program (args tx).worker (args tx).signalRegion (lib v tx) := by
  rw [← args_agent]
  exact Nested.threadLaunchAt_program (threads_self tx)

/-- Every segment of every actor has sound footprints at scoped cursors (DL-132). -/
theorem k22_footprints (v : Nat) (env : Launch Unit) (σ₀ : DistState) (tx : Nat) (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads tx actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((Nested.threadLaunchAt (plan v) env σ₀ (threads tx) k22F12 []).program actor).segment
      pc).FootprintSound :=
  Nested.threadLaunchAt_footprints actor pc hs

/-! ## K22 `DL:89` -/

/-- `DL:88`, as the executor allocates it. -/
private def expertCounts : Expr.Region :=
  { base := ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩, axes := Expr.denseAxes [256, 4],
    dtype := .int }

/-- The cursor after `DL:88`: the rest of the F12 body, with the buffer bound. -/
private def p89 : Cursor :=
  { names := [(`tokens_per_expert_per_thread, .region expertCounts)], fixed := [], floats := none,
    todo := k22F12.drop 2 }

/-- The walk of thread `tx` from `p89` runs `DL:89` first, with its per-thread library. The body
holds the nested F12 barriers, so this is the nested walk, not `Cursor.program`'s prefix. -/
theorem dl89_walk (v tx : Nat) : ∃ W,
    Nested.walk (args tx).worker (args tx).signalRegion p89 (lib v tx) =
      .seq (LocalWord.writeback (args tx).worker none)
        (.seq (invokeFx (args tx).worker clear89 (lib v tx)) W) := ⟨_, rfl⟩

/-- At `DL:89` the per-thread library builds thread `tx`'s share, in any frame whose newest
binding is the `DL:88` buffer. -/
theorem dl89_share (v tx : Nat) (f : Expr.Frame) (rest : List (Name × Expr.Scalar))
    (hf : f.names = (`tokens_per_expert_per_thread, .region expertCounts) :: rest) :
    contractFor (args tx).worker.toContext f clear89 (args tx).worker.agent (lib v tx) =
      .ok (threadClearContract (thread tx) expertCounts 0 256 v) := by
  rw [ScaleArgs.worker_agent, args_agent]
  simp only [contractFor, hf]
  rfl

/-- Control: the default library builds the whole-buffer clear at `DL:89`. -/
theorem dl89_default (tx : Nat) (f : Expr.Frame) (rest : List (Name × Expr.Scalar))
    (hf : f.names = (`tokens_per_expert_per_thread, .region expertCounts) :: rest) :
    contractFor (args tx).worker.toContext f clear89 (args tx).worker.agent =
      .ok (clearContract (thread tx) expertCounts) := by
  rw [ScaleArgs.worker_agent, args_agent]
  simp only [contractFor, hf]
  rfl

/-! ## K22 `DL:120`, inside the `DL:118` arm -/

/-- `DL:119`, as the executor allocates it. -/
private def rankCounts : Expr.Region :=
  { base := ⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩, axes := Expr.denseAxes [256, 8],
    dtype := .int }

/-- At `DL:118` the walk evaluates the guard and continues with the F12 arm; on the taken arm it
runs `DL:119` and then `DL:120` with the per-thread library. Symbolic in the checker and the
continuation. -/
theorem dl120_walk (v tx : Nat) (chk : List Statement → Expr.Frame → Except String Unit)
    (K : Walk) : ∃ k A W,
    Nested.walkL (args tx).worker [] chk (k22F12.drop 14) [] K (lib v tx) =
        .cond (Expr.eval · dl118.1) (Expr.evalReads · dl118.1) k ∧
      k (.boolean Bool.true) = .seq A (.seq (invokeFx (args tx).worker clear120 (lib v tx)) W) :=
  ⟨_, _, _, rfl, rfl⟩

/-- At `DL:120` the per-thread library builds thread `tx`'s share. -/
theorem dl120_share (v tx : Nat) (f : Expr.Frame) (rest : List (Name × Expr.Scalar))
    (hf : f.names = (`tokens_per_rank_per_thread, .region rankCounts) :: rest) :
    contractFor (args tx).worker.toContext f clear120 (args tx).worker.agent (lib v tx) =
      .ok (threadClearContract (thread tx) rankCounts 0 256 v) := by
  rw [ScaleArgs.worker_agent, args_agent]
  simp only [contractFor, hf]
  rfl

/-! ## Each thread writes only its own share -/

/-- Two threads' `DL:89` shares are disjoint. -/
theorem dl89_disjoint (v tx tx' : Nat) (hne : tx ≠ tx') (σ τ : DistState) (p : Addr)
    (h : p ∈ (threadClearContract (thread tx) expertCounts 0 256 v).writes σ)
    (h' : p ∈ (threadClearContract (thread tx') expertCounts 0 256 v).writes τ) : False :=
  fillShare_disjoint (r := expertCounts) (addrs_nodup_dense2 rfl) hne h h'

/-- Two threads' `DL:120` shares are disjoint. -/
theorem dl120_disjoint (v tx tx' : Nat) (hne : tx ≠ tx') (σ τ : DistState) (p : Addr)
    (h : p ∈ (threadClearContract (thread tx) rankCounts 0 256 v).writes σ)
    (h' : p ∈ (threadClearContract (thread tx') rankCounts 0 256 v).writes τ) : False :=
  fillShare_disjoint (r := rankCounts) (addrs_nodup_dense2 rfl) hne h h'

/-! ## K24: the patched body -/

private def k24 := kernelBody VeriTile.Bench.References.CachedNotifyDispatch.program

/-- Patched 209. -/
private def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
/-- Patched 218. -/
private def acq : Statement :=
  .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])
/-- Patched 220. -/
private def ld220 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]), .pos (.ident `barrier_acq),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]
/-- Patched 219–220. -/
private def if219 : Statement := .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld220] []

/-- The patched K24 body. -/
private def k24P : List Statement := tid :: k24 ++ [acq, if219, sync]

-- The quoted body ends with `DD:208` `T.barrier_blocks(barrier_signal)`.
#guard k24.getLast? == some (.invoke `T.barrier_blocks [.pos (.ident `barrier_signal)])
#guard k24.length == 6

/-- The patched body passes the uniformity check: the `T.ld` under `if tx < num_ranks` is a
per-thread site, and `T.sync_threads()` is at top level. -/
theorem k24_uniform : Nested.uniformCheck k24P = .ok () := by rfl

/-- Refusal: the same body with the barrier moved under the thread branch is refused. -/
theorem k24_divergent_refused : Nested.uniformCheck
    (tid :: k24 ++ [acq, .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld220, sync] []]) =
      .error Nested.divergentRefusal := by rfl

/-- One CTA of 128 threads on rank 0 of `N`. -/
private def args24 (tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 2
  cta := cta
  grid := [1]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  support := Ops.supportConservative

private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

private def frame24 (tx n : Nat) : Expr.Frame :=
  ⟨.single default, [(`tx, .integer tx), (`num_ranks, .integer n), (`barrier_acq, .integer 0)],
    [], none⟩

private noncomputable def run219 (v tx n : Nat) :=
  ((Nested.walkL (args24 tx).worker [] okChk [if219, sync] [] (.leaf (okChk []) [])
    (threadLibraryAt (args24 tx).worker.mode (args24 tx).worker.support
      (args24 tx).worker.rounding (plan v))).run (frame24 tx n)).map Prod.snd

-- Thread 1 of 2 ranks: the walk splices patched 219 and stops at the `T.ld` site.
example (v : Nat) : run219 v 1 2 = .ok [ld220, sync] := by rfl'
-- Thread 5: the arm is skipped and the walk stops at the `T.sync_threads()` site.
example (v : Nat) : run219 v 5 2 = .ok [sync] := by rfl'

/-- The splice at patched 219, for every frame, continuation and checker, with the per-thread
library. -/
theorem k24_if219_splice (v tx : Nat) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkS (args24 tx).worker [] chk if219 after K (lib v tx)).run f = (do
      let .boolean b ← Expr.eval f (.binary .lt (.ident `tx) (.ident `num_ranks))
        | throw "expected a boolean condition"
      (Nested.walkL (args24 tx).worker [] chk (if b then [ld220] else []) after K
        (lib v tx)).run f) := by
  exact Nested.walkS_branch_lib _ [] chk (lib v tx) (by decide) (by decide) f

end TileScaleNestedLaunchAtTests

open VeriTile.TileLang in
section
#axiomsClean Exec.contractsSoundAt_of_builders
#axiomsClean Exec.invokeFx_sound_lib
#axiomsClean Exec.stmtFx_sound_lib
#axiomsClean Exec.stmtsFx_sound_lib
#axiomsClean Exec.contractsSoundAt_threadLibraryAt
#axiomsClean Scale.Cursor.effect_sound_lib
#axiomsClean Scale.Cursor.checkedEffect_sound_lib
#axiomsClean Scale.Cursor.program_sound_lib
#axiomsClean Scale.threadLaunch_sound_lib
#axiomsClean Scale.threadLaunchAt_sound
#axiomsClean Scale.Nested.walkL_rec_lib
#axiomsClean Scale.Nested.walk_sound_lib
#axiomsClean Scale.Nested.program_sound_lib
#axiomsClean Scale.Nested.threadLaunch_sound_lib
#axiomsClean Scale.Nested.threadLaunch_footprints_lib
#axiomsClean Scale.Nested.walkS_branch_lib
#axiomsClean Scale.Nested.walk_stmts_lib
#axiomsClean Scale.Nested.walk_cut_lib
#axiomsClean Scale.Nested.walk_rest_site_lib
#axiomsClean Scale.Nested.program_run_lib
#axiomsClean Scale.Nested.next_determine_lib
#axiomsClean Scale.Nested.threadLaunchAt_program
#axiomsClean Scale.Unroll.walk_sound_lib
#axiomsClean Scale.Unroll.program_sound_lib
#axiomsClean Scale.Unroll.walk_stmts
#axiomsClean Scale.Unroll.walk_cut
#axiomsClean Scale.Unroll.program_run
#axiomsClean Scale.Unroll.next_determine_lib
#axiomsClean Scale.Unroll.scopeW_sound
#axiomsClean Scale.Unroll.replay_run
#axiomsClean Scale.Unroll.cutIn_memory
#axiomsClean Scale.Unroll.unit_stop_nested
#axiomsClean Scale.Unroll.cutIn_unit
#axiomsClean Scale.Unroll.cutIn_unit_nested
#axiomsClean Scale.Unroll.exitAt_run
#axiomsClean Scale.Unroll.threadLaunchLib_footprints
#axiomsClean Scale.Unroll.anyNestedList_stop
#axiomsClean Scale.Unroll.walkL_nested
#axiomsClean Scale.Unroll.cutIn_resume
#axiomsClean Scale.Unroll.walk_eq_nested
#axiomsClean Scale.Unroll.program_eq_nested
#axiomsClean Scale.Nested.threadLaunchAt_program_nested
#axiomsClean Scale.Nested.threadLaunchAt_start
#axiomsClean Scale.Nested.threadLaunchAt_refused
#axiomsClean Scale.Nested.threadLaunchAt_sound
#axiomsClean Scale.Nested.threadLaunchAt_footprints
#axiomsClean TileScaleNestedLaunchAtTests.k22_uniform
#axiomsClean TileScaleNestedLaunchAtTests.k22_start
#axiomsClean TileScaleNestedLaunchAtTests.k22_program
#axiomsClean TileScaleNestedLaunchAtTests.k22_footprints
#axiomsClean TileScaleNestedLaunchAtTests.dl89_walk
#axiomsClean TileScaleNestedLaunchAtTests.dl89_share
#axiomsClean TileScaleNestedLaunchAtTests.dl89_default
#axiomsClean TileScaleNestedLaunchAtTests.dl120_walk
#axiomsClean TileScaleNestedLaunchAtTests.dl120_share
#axiomsClean TileScaleNestedLaunchAtTests.dl89_disjoint
#axiomsClean TileScaleNestedLaunchAtTests.dl120_disjoint
#axiomsClean TileScaleNestedLaunchAtTests.k24_uniform
#axiomsClean TileScaleNestedLaunchAtTests.k24_divergent_refused
#axiomsClean TileScaleNestedLaunchAtTests.k24_if219_splice
end
