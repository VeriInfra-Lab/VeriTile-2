import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References
import tests.lean.TileLangScaleWaitCut
import tests.lean.TileLangScaleMemCut
import tests.lean.TileLangScalePutVecCut

/-! F16 (#2804) tests: `Nested.rewrittenLaunchAt` applies the Scoped rewrite and the hoists of F1,
F2b and F3b before lowering.

- **Preservation, real body.** Patched 209 and the quoted `DD:201`–`DD:208` of K24
  (`cached_notify_dispatch_main`) lower without the rewrites (`Nested.preserved`), so their launch
  is `Nested.threadLaunchAt` on the same body (`k24Head_preserved`).
- **Real bodies outside the preserved class.** Since F17/F18 (DL-161, DL-162) the Scoped rewrite
  admits the quoted K22 body, with the 15 allocations `Program.threadBody` gives. With F14 (#2839) on
  main it admits the patched K24 body of the F15 tests (patched 218 has no immediate store), which
  fails `Nested.preserved`, as K22 does. F15's launch runs both without the rewrite (DL-160).
- **Admitted through the launch.** Cut-down launch bodies in the source form of one site, before the Scoped rewrite (the `T.alloc_var` local read by name):
  - K25 `DD:334` (the K26 `DD:603` text), in an `if` arm and in a `while` body, as at the source
    site: the rewrite binds the threshold in the arm. In the `if` arm the walk stops at the bound
    wait, whose cut is the `ge 8` system-scope acquire wait of the F2b tests. In the `while` body
    the walk stops at DL-121 until F7d;
  - K23 `DD:66` (F1): the stored value is bound in the segment, and the cut is the plain store
    of the F1 test;
  - K25 `DD:363` (the K26 `DD:632` text, F3b), in a `while` body: the cell reads are bound before
    F3b's hoisted `put_warp`; the `while` stop remains.
- **Refusals.** The same sites without the launch's rewrites are refused by the cursor (F1, F2b,
  F3b tests), and these bodies are outside the preserved class.
- **Mutation** (recorded in the PR): without `WaitCut.hoistThresholds` in `Nested.hoists`,
  `if334_walk`'s launch body check fails. -/

open private VeriTile.TileLang.Scale.lower from VeriTile.TileLang.Scale.Scoped

namespace VeriTile.Tests.TileScaleLaunchRewrite
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale


private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def scalar (x : Name) : Statement :=
  .assign (.variable x) (.call `T.alloc_var [.pos (.string "int32")])

private def int32 (x : Name) : Allocation := ⟨x, .var (.string "int32") none⟩

private def passes (b : List Statement) : Bool :=
  match Nested.uniformCheck b with | .ok _ => Bool.true | .error _ => Bool.false

private theorem uniform_of {b : List Statement} (h : passes b = Bool.true) :
    Nested.uniformCheck b = .ok () := by
  unfold passes at h
  split at h
  · rename_i u hu; cases u; exact hu
  · cases h

/-! ## Real bodies: preservation on K24 `DD:201`–`DD:208`; K22 and patched K24 -/

private def k24 := kernelBody VeriTile.Bench.References.CachedNotifyDispatch.program

/-- Patched 209 `tx = T.get_thread_binding()` and the quoted `DD:201`–`DD:208` of K24. -/
private def k24Head : List Statement := .assign (.variable `tx) (.call `T.get_thread_binding []) :: k24

/-- It has no `T.alloc_var` and no site that a hoist rewrites. -/
theorem k24Head_preserved_check : Nested.preserved k24Head = Bool.true := by decide +kernel

/-- **Preservation on a quoted body.** The launch of `k24Head` is `Nested.threadLaunchAt` on it:
the same starts, segments and events, for every `outer`. -/
theorem k24Head_preserved (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (outer : List Name) (signals : List Name) :
    Nested.rewrittenLaunchAt plan env σ threads outer k24Head signals =
      Nested.threadLaunchAt plan env σ threads k24Head signals :=
  Nested.rewrittenLaunchAt_of_preserved k24Head_preserved_check

/- The patched K24 body of the F15 tests: patched 218 declares `barrier_acq` with no immediate
store. With F14 (#2839) on main the Scoped rewrite admits it, with one allocation. -/
private def k24P : List Statement :=
  k24Head ++
    [scalar `barrier_acq,
     .branch (.binary .lt (.ident `tx) (.ident `num_ranks))
       [.invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]), .pos (.ident `barrier_acq),
         .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]] [],
     .invoke `T.sync_threads []]

#guard match Nested.launchBody [] k24P with
  | .ok (some [_], _) => Bool.true
  | _ => Bool.false
#guard !Nested.preserved k24P

private def k22 := kernelBody VeriTile.Bench.References.GetDispatchLayout.program

/- The quoted K22 body has `T.alloc_var` locals and a `T.alloc_shared` inside the `DL:118` arm.
Since F17/F18 (DL-161, DL-162) the Scoped rewrite admits it, with the 15 allocations that
`Program.threadBody` gives (DL-160). F15's `Nested.threadLaunchAt` runs this body without the
rewrite. -/
#guard match Nested.launchBody [] k22 with
  | .ok (some allocs, _) => allocs.length == 15
  | _ => Bool.false

-- Review 8038474579: the launch runs F14's store-before-read check (`firstStores`), as
-- `Program.threadBody` does, so a read of a scalar before its first store in a loop body is
-- refused (#2804 P1: outside every loop it reads the pinned 0).
#guard match Nested.launchBody [] [.loop [`i] `T.serial [.pos (.integer 2)]
    [.assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32")]), .assign (.variable `y) (.ident `x)]] with
  | .error e => e == s!"{scalarReadBeforeStore}: x"
  | .ok _ => Bool.false

/-! ## K25 `DD:334` in an arm and in a `while` body (F2b, per arm)

At `DD:334` (and `DD:603`, `DC:175`) the wait sits inside `while token_idx < token_end_idx:` and
`if T.shuffle_elect(32):`. The cut-down bodies keep that nesting. The `if` here tests a plain
boolean `c`: `T.shuffle_elect` has no evaluation on this stack (F6/F6b). -/

open VeriTile.Tests.TileLangScaleWaitCut in
private def decl334 : List Statement :=
  [scalar `cached_channel_tail_idx, .assign (.variable `cached_channel_tail_idx) (.integer 10)]

open VeriTile.Tests.TileLangScaleWaitCut in
private def arm334 (wrap : List Statement → Statement) : List Statement :=
  decl334 ++ [wrap [dd334 (.ident `cached_channel_tail_idx)]]

/-- The launch body is `.ok (allocs, code)`. -/
private def bodyIs (r : Except String (Option (List Allocation) × List Statement))
    (allocs : List Allocation) (code : List Statement) : Bool :=
  match r with
  | .ok (some l, c) => l == allocs && c == code
  | _ => Bool.false

private def ifArm (b : List Statement) : Statement := .branch (.ident `c) b []
private def whileArm (b : List Statement) : Statement :=
  .whileLoop (.binary .lt (.ident `token_idx) (.ident `token_end_idx)) b

open VeriTile.Tests.TileLangScaleWaitCut in
private def rewritten334 (wrap : List Statement → Statement) : List Statement :=
  [scalar `cached_channel_tail_idx,
    .assign (.index `cached_channel_tail_idx [.atIndex (.integer 0)]) (.integer 10),
    wrap hoisted334]

-- The launch body: the Scoped rewrite makes the local the cell, and `hoistThresholds`, applied in
-- the arm, binds the threshold there. Checked by evaluation: `Scale.lower` is well-founded, so the
-- kernel does not reduce it.
#guard bodyIs (Nested.launchBody [] (arm334 ifArm)) [int32 `cached_channel_tail_idx] (rewritten334 ifArm)
#guard bodyIs (Nested.launchBody [] (arm334 whileArm)) [int32 `cached_channel_tail_idx]
  (rewritten334 whileArm)
-- Without the per-arm application the top-level hoist leaves the wait unrewritten.
open VeriTile.Tests.TileLangScaleWaitCut in
#guard WaitCut.hoistThresholds [ifArm [dd334 (VeriTile.Tests.TileLangScaleWaitCut.cell `cached_channel_tail_idx)]] ==
  [ifArm [dd334 (VeriTile.Tests.TileLangScaleWaitCut.cell `cached_channel_tail_idx)]]

theorem if334_uniform : Nested.uniformCheck (rewritten334 ifArm) = .ok () :=
  uniform_of (by decide +kernel)

open VeriTile.Tests.TileLangScaleWaitCut in
/-- **`DD:334` in an arm, through the launch.** Given the launch body (checked above), every thread
starts at the rewritten code. -/
theorem if334_launch (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (a : ScaleArgs) (h : threads a.threadAgent = some a)
    (hb : Nested.launchBody [] (arm334 ifArm) =
      .ok (some [int32 `cached_channel_tail_idx], rewritten334 ifArm)) :
    (Nested.rewrittenLaunchAt plan env σ threads [] (arm334 ifArm) signals).start a.threadAgent =
      some ((Nested.entry (some [int32 `cached_channel_tail_idx]) a).initialCursor σ
        (rewritten334 ifArm) signals) :=
  Nested.rewrittenLaunchAt_start hb h if334_uniform (by decide +kernel) (by decide +kernel)
    (by decide +kernel)
    (Nested.preLowerBodyWith_id_of_shadowed [] (Nested.entry (some [int32 `cached_channel_tail_idx]) a)
      (by decide +kernel)
      (by
        have hnb : Nested.noBoolAnnotStmts (rewritten334 ifArm) = Bool.true := by decide +kernel
        rw [Nested.boolTensorNamesOfStmts_of_noBoolAnnot _ hnb]
        dsimp only [Nested.entry]
        decide +kernel)
      (by decide +kernel))

open VeriTile.Tests.TileLangScaleWaitCut in
private def frameIf : Expr.Frame := {rewritten with names := (`c, .boolean Bool.true) :: rewritten.names}

private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

open VeriTile.Tests.TileLangScaleWaitCut in
/-- **The walk enters the arm.** For every frame, checker, continuation and agent, the nested-site
walk at the `if` evaluates the condition and continues with the rewritten arm: the threshold
binding, a segment statement (`hoisted334_split`), then `dd334Bound`, whose cut is F2b's `ge 8`
system-scope acquire wait (`dd334_hoisted_cut`). -/
theorem if334_splice (w : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkS w signals chk (ifArm hoisted334) after K).run f = (do
      let .boolean b ← Expr.eval f (.ident `c) | throw "expected a boolean condition"
      (Nested.walkL w signals chk (if b then hoisted334 else []) after K).run f) := by
  rw [hoisted334_eq]
  exact Nested.walkS_branch w signals chk (by decide +kernel) (by decide +kernel) f

open VeriTile.Tests.TileLangScaleWaitCut in
/-- **The `while` stop.** In a `while` body the rewrite binds the threshold too, but the walk
refuses the nested site (DL-121) until F7d; no admission is claimed. -/
theorem while334_walk :
    ((Nested.walkL ctx signals okChk [whileArm hoisted334] [] (.leaf (okChk []) [])).run
      frameIf).map Prod.snd = .error Nested.loopRefusal := by
  rw [hoisted334_eq]; rfl'

/-! ## K23 `DD:66` (F1) -/

open VeriTile.Tests.TileLangScaleMemCut in
private def p66 : List Statement := [dd66]

theorem dd66_body : Nested.launchBody [] p66 = .ok (none, VeriTile.Tests.TileLangScaleMemCut.hoisted) := by
  rfl

theorem dd66_uniform : Nested.uniformCheck VeriTile.Tests.TileLangScaleMemCut.hoisted = .ok () :=
  uniform_of (by decide +kernel)

open VeriTile.Tests.TileLangScaleMemCut in
/-- **K23 `DD:66` through the launch.** The launch body is F1's hoisted store, so the cut is the
plain store of `dd66_cut`. -/
theorem dd66_launch (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (a : ScaleArgs) (h : threads a.threadAgent = some a) :
    (Nested.rewrittenLaunchAt plan env σ threads [] p66 []).start a.threadAgent =
      some ((Nested.entry none a).initialCursor σ hoisted []) :=
  Nested.rewrittenLaunchAt_start dd66_body h dd66_uniform (by decide +kernel) (by decide +kernel)
    (by decide +kernel)
    (Nested.preLowerBody_id_of_empty _ (by decide +kernel) (by decide +kernel) (by decide +kernel))

/-! ## K25 `DD:363` in a `while` body (F3b) -/

/-- A `while` whose condition reads no scalar local, so the Scoped rewrite keeps it. -/
private def whileI (b : List Statement) : Statement :=
  .whileLoop (.binary .lt (.ident `i) (.ident `n)) b

open VeriTile.Tests.TileLangScalePutVecCut in
/-- `DD:363` as written, in a `while` body: `token_idx` and `dst_slot_idx` are `T.alloc_var` locals. -/
private def p363 : List Statement :=
  [scalar `token_idx, .assign (.variable `token_idx) (.integer 1),
    scalar `dst_slot_idx, .assign (.variable `dst_slot_idx) (.integer 1),
    whileI [.invoke `T.put_warp [.pos (addr `x [.ident `token_idx, .integer 0]),
      .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank, .ident `dst_slot_idx,
        .integer 0]),
      .pos (.ident `hidden), .keyword `dst_pe (.ident `responsible_rank),
      .keyword `unroll_factor (.integer 4), vec]]]

-- The Scoped rewrite and `hoistList` give F3b's hoisted `DD:363` inside the body. The `while` stop
-- of DL-121 remains until F7d.
open VeriTile.Tests.TileLangScalePutVecCut in
#guard bodyIs (Nested.launchBody [] p363) [int32 `token_idx, int32 `dst_slot_idx]
  [scalar `token_idx, .assign (.index `token_idx PutVec.zero) (.integer 1),
    scalar `dst_slot_idx, .assign (.index `dst_slot_idx PutVec.zero) (.integer 1),
    whileI (PutVec.hoistList [dd363])]

/-! ## Refusals and controls -/

/-- `DD:334` as written is outside the preserved class (it has a `T.alloc_var`); after the Scoped
rewrite alone its threshold reads the cell, which F2b's cursor refuses (`dd334_rewritten`). -/
example : Nested.preserved (arm334 ifArm) = Bool.false := by decide +kernel

/-- `DD:66` without the hoist is outside the preserved class: F1's cursor refuses its value. -/
example : Nested.preserved p66 = Bool.false := by decide +kernel

end VeriTile.Tests.TileScaleLaunchRewrite

open VeriTile.TileLang.Scale in
section
#axiomsClean MemCut.hoistStores_id
#axiomsClean WaitCut.hoistThresholds_id
#axiomsClean PutVec.cells_nil
#axiomsClean PutVec.coords_nil
#axiomsClean PutVec.args_nil
#axiomsClean PutVec.hoistStmt_id
#axiomsClean PutVec.hoistList_id
#axiomsClean MemCut.hoistStores_keep
#axiomsClean Nested.withAllocs_entry
#axiomsClean Nested.hoists_id
#axiomsClean Nested.rewrittenLaunchAt_of_preserved
#axiomsClean Nested.rewrittenLaunchAt_program
#axiomsClean Nested.rewrittenLaunchAt_program_nested
#axiomsClean Nested.rewrittenLaunchAt_start
#axiomsClean Nested.rewrittenLaunchAt_refused
#axiomsClean Nested.rewrittenLaunchAt_footprints
#axiomsClean VeriTile.Tests.TileScaleLaunchRewrite.k24Head_preserved_check
#axiomsClean VeriTile.Tests.TileScaleLaunchRewrite.k24Head_preserved
#axiomsClean VeriTile.Tests.TileScaleLaunchRewrite.dd66_launch
#axiomsClean VeriTile.Tests.TileScaleLaunchRewrite.if334_launch
#axiomsClean VeriTile.Tests.TileScaleLaunchRewrite.if334_splice
#axiomsClean VeriTile.Tests.TileScaleLaunchRewrite.while334_walk
#axiomsClean Arm.stmt_id
#axiomsClean Arm.list_id
#axiomsClean Arm.apply_id
end
