import bench.tilelang.deepep_v1.GeneratedK24Launch
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Scale.SyncCutMeta

/-! # #2597 K24: the patched reference through `Nested.threadLaunchAt` (stacked)

UNSIGNED. Stacked on the not-yet-landed #2804 features F1, F4, F7a/b, F9, F10/F10b/F10c, F13,
F14/F14b and F15; not for landing before they land.

The generated launch is `Nested.threadLaunchAt` (F15) on the thread body that `Program.threadBody`
(F14) lowers from the quoted patched reference `References.CachedNotifyDispatchPatched` (F13):
patched line 209 `tx = T.get_thread_binding()`, the quoted `DD:201`–`DD:208`, then patched 218
(`barrier_acq = T.alloc_var("int32")`, hoisted to one allocation), 219–220
(`if tx < num_ranks: T.ld(barrier_signal[tx], barrier_acq[0], sem="acquire", scope="sys")`) and
221 (`T.sync_threads()`). One CTA of 128 threads per rank. Three launch facts precede the body:
the factory parameter `num_ranks = N` (the caller specializes the kernel factory), the block
thread count of F5 (128) and the rendezvous facts of F4 (key `0`, `128 * N` arrivals).

What is proved here, symbolically in `N`, `C`, `r < N` and `tx < 128`:
- `k24PCode` (checked by `#guard` against `Program.threadBody`), `genK24P_uniform`,
  `genK24P_program`: the lowered body, its `uniformCheck`
  (DL-120) and the per-thread nested program with the F10b library.
- `nested_next_eq_lib`: where the local prefix hides no site, the nested program's next event is
  the flat cursor's, for every library (the F15 `_lib` form of `Nested.next_eq`).
- `genK24P_tail_ld`, `genK24P_tail_skip`: after the `DD:208` return, a thread with `tx < N`
  issues the patched-220 load of its own rank's `barrier_signal[tx]`; a thread with `N ≤ tx`
  issues the patched-221 block-barrier arrival directly.
- `rendezvous_round_names` (`Cursor.rendezvous_round` with the return cursor's names) and
  `genK24P_dd208_tail`: the tail theorems chained onto `genK24P_dd208`, so their binding premises
  are discharged at the `DD:208` cursor.
- `genK24P_wb_sync` (with `eval_literal`, `wb_run`): after the load, the continuation stores the
  loaded int32 into the thread's own `barrier_acq[0]` cell, changes no binding, and then issues
  the patched-221 block-barrier arrival.
- Cells (DL-130 premise): `genK24P_clear_contract` (each `T.clear` builds thread `tx`'s share of
  the F10 partition with `(lo, n) = (0, 128)`), `genK24P_threadFillOk_iff`,
  `genK24P_mem_clearShare` (cell `[c, s]` belongs to thread `((c * N + s) / v) % 128`),
  `genK24P_clearShare_disjoint`, `genK24P_clearShare_cover`.
- SimRel arrival count: `arrivals_threshold_map` (thread arrivals reach `(k + 1) * (128 * N)`
  exactly when every CTA's projected count reaches `k`, so the hand wait `k * N` passes).
- `genK24_quoted_not_drf`: a candidate statement only (a `Prop`), not proved and not moved.

Not proved: `SoundLaunch` of the generated launch (`Nested.threadLaunchAt_footprints` holds only
at thread-scoped cursors), the step-to-run simulation onto `repairedK24Launch`, and the moved
negatives, which stay on `k24PeerProbeLaunch`. -/

namespace VeriTile.Bench.DeepEP.GeneratedK24Patched
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK24
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
open private walk_flat_lib walk_nested_lib resume_cut from VeriTile.TileLang.Scale.CursorNested
open private mem_indices_two from VeriTile.TileLang.Ops.FillPartition

/-! ## The generated body -/

/-- Patched 209. -/
def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
/-- Patched 218, after the F14 lowering (the cell is the hoisted allocation). -/
def acq : Statement :=
  .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])
/-- Patched 220, with the F14 scalar rewrite `barrier_acq` → `barrier_acq[0]`. -/
def ld220 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
    .pos (.index `barrier_acq [.atIndex (.integer 0)]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]
/-- Patched 219–220. -/
def if219 : Statement := .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld220] []
/-- Patched 221. -/
def sync221 : Statement := .invoke `T.sync_threads []

/-- The lowered patched body: patched 209, `DD:201`, the four clears, `DD:208`, patched 218–221. -/
def k24PCode : List Statement :=
  tid :: Cursor.rendezvousCall Bool.false `barrier_signal ::
    (k24Clears ++ [Cursor.rendezvousCall Bool.true `barrier_signal, acq, if219, sync221])

/-- The one hoisted allocation: `barrier_acq`, an int32 scalar with no initializer. -/
def k24PAllocs : List Allocation := [⟨`barrier_acq, .var (.string "int32") none⟩]

/- The generated thread body: `Program.threadBody` (F14) lowers the quoted patched reference to
exactly this allocation list and statement list (checked by evaluation; `Program.threadBody` uses
well-founded recursion, so the kernel does not reduce it). -/
#guard match VeriTile.Bench.References.CachedNotifyDispatchPatched.program.threadBody with
  | .ok b => b == ⟨k24PAllocs, k24PCode⟩
  | .error _ => Bool.false

/-- The factory parameter `num_ranks`, specialized by the caller. -/
def numRanksFact (N : Nat) : Statement := .assign (.variable `num_ranks) (.integer N)

/-- The launch facts (factory parameter, F5 block thread count, F4 rendezvous), then the body. -/
def genBodyP (N : Nat) : List Statement :=
  numRanksFact N :: SyncCut.declareThreads 128 ::
    (BlocksCut.declare `barrier_signal 0 (128 * N) ++ k24PCode)

/-- Thread `tx` on rank `r`, with the hoisted allocation. -/
def genArgsP (C N r tx : Nat) : ScaleArgs := {genArgs C N r tx with allocs := k24PAllocs}

theorem genArgsP_agent (C N r tx : Nat) : (genArgsP C N r tx).threadAgent = genAgent r tx :=
  genArgs_agent C N r tx

def genThreadsP (C N : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [0]⟩ _ tx => if r < N ∧ tx < 128 then some (genArgsP C N r tx) else none
  | _ => none

/-- UNSIGNED (#2597). The generated patched K24 launch: F15's nested-site program with the F10b
library and the fill plan `plan` (DL-130), no signal words. -/
noncomputable def genK24PLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAt plan env σ₀ (genThreadsP C N) (genBodyP N) []

noncomputable def genLibP (plan : Ops.FillPlan) (C N r tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (genArgsP C N r tx).worker.mode (genArgsP C N r tx).worker.support
    (genArgsP C N r tx).worker.rounding plan

/-- The body passes the uniformity check of DL-120: the `T.ld` under `if tx < num_ranks` is
per-thread and both barriers are at top level. -/
theorem genK24P_uniform (N : Nat) : Nested.uniformCheck (genBodyP N) = .ok () := by
  rfl

/-- Each thread runs the nested-site program with its per-thread library. -/
theorem genK24P_program (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {C N r tx : Nat} (hr : r < N) (htx : tx < 128) :
    (genK24PLaunch plan env σ₀ C N).program (genAgent r tx) =
      Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx) := by
  have h : genThreadsP C N (genArgsP C N r tx).threadAgent = some (genArgsP C N r tx) := by
    rw [genArgsP_agent]; simp [genThreadsP, genAgent, hr, htx]
  have := Nested.threadLaunchAt_program (plan := plan) (env := env) (σ := σ₀) (body := genBodyP N)
    (signals := []) (floats := none) h
  rw [genArgsP_agent] at this
  exact this

/-! ## The nested program agrees with the flat cursor where no site is nested -/

/-- UNSIGNED. `Nested.next_eq` for every library: where the local prefix hides no site, the next
event of the nested program is the one of `Cursor.program`. -/
theorem nested_next_eq_lib (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) (σ : DistState) :
    (Nested.program ctx layout lib).next (.ok p) σ = (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hw : (Nested.walk ctx layout p lib).run (p.frame σ) = (·, p.rest) <$>
      (do let f ← p.after ctx σ lib; let _ ← p.cutAfter ctx layout f; pure f) := by
    rw [walk_flat_lib lib h]; rfl
  show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
    (p.after ctx σ lib >>= p.cutAfter ctx layout).toOption.getD .finish
  rw [hw]
  cases hf : p.after ctx σ lib with
  | error => rfl
  | ok f =>
    show ((·, p.rest) <$> (p.cutAfter ctx layout f >>= fun _ => pure f) >>= fun fr =>
        (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
      (p.cutAfter ctx layout f).toOption.getD .finish
    cases hc : p.cutAfter ctx layout f with
    | error => rfl
    | ok e =>
      show ((Nested.resume p p.rest).cutAfter ctx layout f).toOption.getD .finish = _
      rw [resume_cut, hc]

/-! ## `rendezvous_round` with the return cursor's names -/

private theorem after_empty' {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Cursor.after, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind,
    Except.bind]

/-- UNSIGNED. `Cursor.rendezvous_round`, with the bindings of the return cursor: the round pushes
two phase bindings, `2 m + 1` and then `2 m + 2`, onto the frame's names, and changes no other. -/
theorem rendezvous_round_names {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {release : Bool} {n : Name} {view : Expr.Region} {extent stride key count m : Nat}
    {ds : List Nat} (hterm : p.terminal = none)
    (hrest : p.rest = Cursor.rendezvousCall release n :: ss)
    (hv : f.names.lookup n = some (.region view)) (hax : view.axes = [⟨extent, stride⟩])
    (hty : view.dtype = .int) (h64 : view.int64 = Bool.false)
    (hsp : view.base.space = .global ctx.agent.rankOf) (hr : ctx.agent.rankOf < extent)
    (hkey : BlocksCut.natOf f.names (BlocksCut.keyName n) "key" = .ok key)
    (hc : BlocksCut.countOf f.names n = .ok count) (hk : BlocksCut.phaseOf f.names n = .ok (2 * m))
    (hp : BlocksCut.peers ctx.agent extent = .ok ds) :
    ∃ k1, p.cutAfter ctx layout f = .ok (.emitGroup
        ⟨ctx.agent, .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode release⟩, .noValue⟩
        (if release then (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent
          else []) k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
            ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.pending = none ∧ p2.terminal = none ∧
            p2.names = (BlocksCut.phaseName n, .integer ((2 * m + 2 : Nat) : Int)) ::
              (BlocksCut.phaseName n, .integer ((2 * m + 1 : Nat) : Int)) :: f.names := by
  let s := Cursor.rendezvousCall release n
  have h1 : p.cutAfter ctx layout f =
      (Cursor.start f ss p.signals).resolveCut s ctx.agent layout := by
    simp [Cursor.cutAfter, hterm, hrest, s]
  let q := Cursor.start f ss p.signals
  have hq : q.names = f.names := rfl
  have hc0 := BlocksCut.countOf_pos hc
  have hx := Cursor.rendezvousSite_eq (q := q) (a := ctx.agent) (hq ▸ hv) hax hty h64 hsp hr
    (hq ▸ hkey) (hq ▸ hc) (hq ▸ hk) hp
  have h2m : (2 * m) % 2 = 0 := by omega
  rw [h1, Cursor.resolveCut_call, Cursor.resolveRendezvous_eq hx hc0]
  simp only [Cursor.rendezvous_half_even, h2m, decide_true, Bool.and_true]
  refine ⟨_, rfl, fun _ => ⟨q.rendezvousNext s n (2 * m), rfl, ?_, ?_, fun σ => ?_⟩⟩
  · simp [Cursor.code, Cursor.rendezvousNext, q, Cursor.start, s, Cursor.site_rendezvousCall]
  · exact after_empty' (by simp [Cursor.code, Cursor.rendezvousNext, q, Cursor.start, s,
      Cursor.site_rendezvousCall]) rfl
  · let p1 := q.rendezvousNext s n (2 * m)
    have hr1 : p1.rest = s :: ss := by
      simp [p1, Cursor.rest, Cursor.rendezvousNext, q, Cursor.start, s, Cursor.site_rendezvousCall]
    have h2 : p1.cutAfter ctx layout (p1.frame σ) =
        (Cursor.start (p1.frame σ) ss p1.signals).resolveCut s ctx.agent layout := by
      simp only [Cursor.cutAfter, hr1]
      rfl
    let q1 := Cursor.start (p1.frame σ) ss p1.signals
    obtain ⟨hv1, hkey1, hc1, hk1⟩ := Cursor.lookup_rendezvousNext q s n (2 * m)
    have hx1 := Cursor.rendezvousSite_eq (q := q1) (a := ctx.agent) (hv1.trans (hq ▸ hv)) hax hty
      h64 hsp hr (hkey1.trans (hq ▸ hkey)) (hc1.trans (hq ▸ hc)) hk1 hp
    have h2m1 : ¬ (2 * m + 1) % 2 = 0 := by omega
    rw [h2, Cursor.resolveCut_call, Cursor.resolveRendezvous_eq hx1 hc0]
    simp only [Cursor.rendezvous_half_odd, h2m1, decide_false, Bool.and_false, Bool.false_eq_true,
      if_false]
    refine ⟨_, rfl, fun _ => ⟨q1.rendezvousNext s n (2 * m + 1), rfl, ?_, rfl, rfl, rfl, ?_⟩⟩
    · simp [Cursor.rendezvousNext, q1, Cursor.start, p1, q]
    · simp only [Cursor.rendezvousNext, q1, q, p1, Cursor.start, Cursor.frame, List.cons.injEq,
        Prod.mk.injEq, Expr.Scalar.integer.injEq, true_and, and_true]
      omega

/-! ## `DD:208` on the nested program -/

/-- The patched statements after `DD:208`. -/
def k24PTail : List Statement :=
  k24Clears ++ [Cursor.rendezvousCall Bool.true `barrier_signal, acq, if219, sync221]

theorem dd208P_after_names (ctx : Worker) (lib : Ops.Library) {p2 : Cursor}
    (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (σ : DistState) {f : Expr.Frame} (hf : p2.after ctx σ lib = .ok f) : f.names = p2.names := by
  have hl : p2.localPrefix = .ok k24Clears := by
    simp only [Cursor.localPrefix, Cursor.code, ht, hsig]; rfl
  simp only [Cursor.after, Cursor.effect, hl, hpend, LocalWord.writeback, Fx.seq, Fx.ok] at hf
  exact (clears_names hf).trans rfl

theorem genWorkerP_agent (C N r tx : Nat) : (genArgsP C N r tx).worker.agent = genAgent r tx := by
  rw [ScaleArgs.worker_agent, genArgsP_agent]

/-- **`DD:208` on `Nested.threadLaunchAt`.** Once the thread's share of the four clears has run,
the nested program issues the system-scope release arrival with the DL-140 word release into
`barrier_signal[r]` of rank `tx` if `tx < N`, then the plain return at `2 * (128 * N)` arrivals,
and continues at patched 218 with no pending write-back. -/
theorem genK24P_dd208 (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat} (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgsP C N r tx).worker σ (genLibP plan C N r tx) = .ok f) :
    ∃ k1, (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx)).next (.ok p2) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩,
          .noValue⟩
        ((if tx < N then [tx] else []).map fun d =>
          ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩) k1 ∧
    ∀ vs, ∃ p3, k1 vs = .ok p3 ∧ ∀ σ1, ∃ k2,
      (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
          (genLibP plan C N r tx)).next (.ok p3) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p4, k2 ws = .ok p4 ∧ p4.todo = [acq, if219, sync221] ∧ p4.signals = [] ∧
        p4.pending = none ∧ p4.terminal = none ∧
        p4.names = (BlocksCut.phaseName `barrier_signal, .integer 4) ::
          (BlocksCut.phaseName `barrier_signal, .integer 3) :: p2.names := by
  have hag := genWorkerP_agent C N r tx
  have hfn := dd208P_after_names _ _ ht hsig hpend σ hf
  have hrest : p2.rest = Cursor.rendezvousCall Bool.true `barrier_signal :: [acq, if219, sync221] := by
    simp only [Cursor.rest, ht, hsig]; rfl
  have hcode : Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.false := by
    simp only [Cursor.code, ht, hsig]; rfl
  obtain ⟨k1, h1, hk⟩ := rendezvous_round_names (m := 1) (release := Bool.true)
    (ds := if tx < N then [tx] else []) (ctx := (genArgsP C N r tx).worker)
    (layout := (genArgsP C N r tx).signalRegion) (p := p2) (f := f) (ss := [acq, if219, sync221])
    (view := barrierView N r) (extent := N) (stride := 1) (key := 0) (count := 128 * N) hterm hrest
    (hfn ▸ hv) rfl rfl rfl (by rw [hag]; rfl) (by rw [hag]; exact hr) (hfn ▸ hkey) (hfn ▸ hc)
    (hfn ▸ hph) (by rw [hag]; rfl)
  refine ⟨k1, ?_, fun vs => ?_⟩
  · rw [nested_next_eq_lib _ _ _ hcode]
    simp only [Cursor.program, hf, bind, Except.bind, h1]
    simp [BlocksCut.Site.releases, hag, BlocksCut.arrivalMode, Except.toOption]
    all_goals first | rfl | (intro _; rfl)
  obtain ⟨p3, hp3, hc3, ha3, h2⟩ := hk vs
  refine ⟨p3, hp3, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw⟩ := h2 σ1
  have hcode3 : Macro.anyNestedList (Cursor.site p3.signals) p3.code = Bool.false := by
    rw [hc3]; rfl
  refine ⟨k2, ?_, fun ws => ?_⟩
  · rw [nested_next_eq_lib _ _ _ hcode3]
    simp only [Cursor.program, after_lib_of_code_nil hc3, ha3, bind, Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p4, hp4, ht4, hsig4, hpend4, hterm4, hn4⟩ := hw ws
  exact ⟨p4, hp4, ht4, hsig4.trans hsig, hpend4, hterm4, by rw [hn4, hfn]; rfl⟩

/-! ## Patched 219–221 on the nested program -/

/-- The cell of patched 218, as the executor allocates it for thread `tx` of rank `r`. -/
def acqView (r tx : Nat) : Expr.Region :=
  ⟨⟨.local ⟨r, [0]⟩ tx, ⟨Name.toString `barrier_acq⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩

/-- The walk of patched 218–221: allocate, evaluate `tx < num_ranks`, and stop at the `T.ld`
site or at the `T.sync_threads()` site. -/
theorem tail_walk (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (K : Walk) (lib : Ops.Library) :
    Nested.walkL ctx [] chk [acq, if219, sync221] [] K lib =
      .seq (stmtFx ctx acq lib) (.cond (Expr.eval · (.binary .lt (.ident `tx) (.ident `num_ranks)))
        (Expr.evalReads · (.binary .lt (.ident `tx) (.ident `num_ranks))) fun
          | .boolean Bool.true => .leaf (chk [ld220, sync221]) [ld220, sync221]
          | .boolean Bool.false => .leaf (chk [sync221]) [sync221]
          | _ => .fail "expected a boolean condition") := by
  rfl

theorem tail_code (p : Cursor) (ht : p.todo = [acq, if219, sync221]) (hsig : p.signals = []) :
    Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
  simp only [Cursor.code, ht, hsig]; rfl

/-- A frame with patched 218's binding. -/
def withAcq (f : Expr.Frame) (r tx : Nat) : Expr.Frame :=
  {f with names := (`barrier_acq, .region (acqView r tx)) :: f.names, fixed := `barrier_acq :: f.fixed}

/-- Patched 218 binds `barrier_acq` to the thread's own int32 cell. -/
theorem acq_run (C N r tx : Nat) (lib : Ops.Library) (f : Expr.Frame) :
    (stmtFx (genArgsP C N r tx).worker acq lib).run f =
      .ok (withAcq f r tx) := by
  simp [acq, stmtFx, genArgsP, k24PAllocs, allocFx, allocate, ScaleArgs.worker,
    ScaleArgs.execContext, Worker.tid, Exec.region, Allocation.addr, genArgs,
    ScaleArgs.linearThreadIdx, acqView, withAcq, bind, Except.bind, pure, Except.pure, AllocForm.space,
    Expr.denseAxes]

open private binary intOf from VeriTile.TileLang.DSL.Expr in
/-- Patched 219's condition is `tx < N`. -/
theorem eval_cond (f : Expr.Frame) {tx N : Nat} (h1 : f.names.lookup `tx = some (.integer tx))
    (h2 : f.names.lookup `num_ranks = some (.integer N)) :
    Expr.eval f (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean (decide (tx < N))) := by
  simp [Expr.eval, h1, h2, binary, intOf, bind, Except.bind, pure, Except.pure]

/-- The `T.ld` continuation of patched 220: the returned value `v` is assigned to `barrier_acq[0]`
in the next segment, before the rest. -/
def ldNext (q : Cursor) (v : Value) : Cursor :=
  {q with todo := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v :: q.todo}

open private scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted in
open private integer from VeriTile.TileLang.DSL.Expr in
/-- **Patched 220.** The `T.ld` cut of thread `tx < N` is one load of its own rank's
`barrier_signal[tx]`, a system-scope acquire under either memory-order pin. -/
theorem ld_cut (q : Cursor) (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {N r tx : Nat} (htx : tx < N)
    (hv : q.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (h1 : q.names.lookup `tx = some (.integer tx))
    (h3 : q.names.lookup `barrier_acq = some (.region (acqView r tx))) (ha : a = genAgent r tx) :
    ∃ k, q.resolveCut ld220 a layout = .ok (.emitGroup
        ⟨a, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire), .noValue⟩ [] k) ∧
      ∀ cell v, MemCut.loadValue cell = .ok v → k [some cell] = .ok (ldNext q v) := by
  rw [ld220, Cursor.resolveCut_ld]
  subst ha
  simp [Cursor.resolveLd, Cursor.memCell, scaleArg?, ncDefaultsOK, TileSignature.binds,
    Cursor.peArg, Expr.subscripts, Expr.eval, integer, MemCut.peer, Params.indicesNames,
    Params.valueNames, Expr.Region.select, Cursor.frame, Params.attributeBase, Agent.rankOf, htx,
    hv, h1, h3, barrierView, acqView, genAgent, bind, Except.bind, pure, Except.pure]
  generalize MemCut.sourceOf q.names = src
  cases src <;> simp [Mem.lower, MemCut.args] <;>
    exact ⟨_, rfl, fun cell v hv => by simp [hv, ldNext, bind, Except.bind, pure, Except.pure]⟩

theorem resume_cut_ld (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hterm : p.terminal = none) (hsig : p.signals = []) (f : Expr.Frame) :
    (Nested.resume p [ld220, sync221]).cutAfter ctx layout f =
      (Cursor.start f [sync221] []).resolveCut ld220 ctx.agent layout := by
  simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, hsig]
  rfl

theorem resume_rest_sync (p : Cursor) (hsig : p.signals = []) :
    (Nested.resume p [sync221]).rest = Cursor.syncThreads :: [] := by
  simp only [Cursor.rest, Nested.resume, hsig]; rfl

theorem wb_none (ctx : Worker) (f : Expr.Frame) : (LocalWord.writeback ctx none).run f = .ok f := by
  simp [LocalWord.writeback, Fx.ok]

private theorem ne1 : (`tx == `barrier_acq) = Bool.false := by decide
private theorem ne2 : (`num_ranks == `barrier_acq) = Bool.false := by decide
private theorem ne3 : (`barrier_signal == `barrier_acq) = Bool.false := by decide
private theorem ne4 : (SyncCut.threadsName == `barrier_acq) = Bool.false := by decide
private theorem ne5 : (SyncCut.phaseName == `barrier_acq) = Bool.false := by decide

/-- **Patched 219–220.** At a cursor of the post-`DD:208` continuation (patched 218–221) that
binds `tx`, `num_ranks = N` and `barrier_signal`, a thread with `tx < N` issues, as its next
event, the patched-220 load of its own rank's `barrier_signal[tx]` (DL-140 wrote that word from
rank `tx` at `DD:208`). -/
theorem genK24P_tail_ld (plan : Ops.FillPlan) (C N r tx : Nat) (htx : tx < N) (p : Cursor)
    (ht : p.todo = [acq, if219, sync221]) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none)
    (h1 : p.names.lookup `tx = some (.integer tx))
    (h2 : p.names.lookup `num_ranks = some (.integer N))
    (hv : p.names.lookup `barrier_signal = some (.region (barrierView N r))) (σ : DistState) :
    ∃ k, (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩
        (.atomic .sys .acquire), .noValue⟩ [] k ∧
      ∀ cell v, MemCut.loadValue cell = .ok v →
        k [some cell] = .ok (ldNext (Cursor.start (withAcq (p.frame σ) r tx) [sync221] []) v) := by
  have hag := genWorkerP_agent C N r tx
  obtain ⟨k, hcut, hkont⟩ := ld_cut (Cursor.start (withAcq (p.frame σ) r tx) [sync221] []) (genArgsP C N r tx).threadAgent
    (genArgsP C N r tx).signalRegion htx
    (by simp [withAcq, Cursor.start, Cursor.frame, List.lookup, ne3, hv])
    (by simp [withAcq, Cursor.start, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.start, Cursor.frame, List.lookup]) (genArgsP_agent C N r tx)
  have hc := eval_cond (withAcq (p.frame σ) r tx) (tx := tx) (N := N)
    (by simp [withAcq, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.frame, List.lookup, ne2, h2])
  have hrun : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion p
      (genLibP plan C N r tx)).run (p.frame σ) = .ok (withAcq (p.frame σ) r tx, [ld220, sync221]) := by
    rw [walk_nested_lib _ (tail_code p ht hsig)]
    rw [ht, hsig, hpend, tail_walk]
    simp only [Walk.seq, Walk.cond, Walk.leaf, wb_none, acq_run, bind, Except.bind]
    rw [hc]
    simp [htx, Nested.check, resume_cut_ld _ _ p hterm hsig, hcut]
  refine ⟨k, ?_, hkont⟩
  show ((Nested.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [hrun]
  rw [genArgsP_agent] at hcut
  simp [bind, Except.bind, resume_cut_ld _ _ p hterm hsig, genArgsP_agent, hcut, Except.toOption]

/-- **Patched 219, 221.** A thread with `N ≤ tx` skips the load: its next event is the
patched-221 block-barrier arrival (`SyncCut.half` at the even phase `2 * j`, the CTA-scope
release of the signed D8 row) on the 128-thread block barrier of its CTA. -/
theorem genK24P_tail_skip (plan : Ops.FillPlan) (C N r tx j : Nat) (htx : N ≤ tx) (p : Cursor)
    (ht : p.todo = [acq, if219, sync221]) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none)
    (h1 : p.names.lookup `tx = some (.integer tx))
    (h2 : p.names.lookup `num_ranks = some (.integer N))
    (hn : SyncCut.threadsOf p.names = .ok 128) (hk : SyncCut.phaseOf p.names = .ok (2 * j))
    (σ : DistState) :
    ∃ k, (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * j), .noValue⟩ [] k := by
  have hag := genWorkerP_agent C N r tx
  have hc := eval_cond (withAcq (p.frame σ) r tx) (tx := tx) (N := N)
    (by simp [withAcq, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.frame, List.lookup, ne2, h2])
  have hn1 : SyncCut.threadsOf (withAcq (p.frame σ) r tx).names = .ok 128 := by
    simpa [withAcq, Cursor.frame, SyncCut.threadsOf, List.lookup, ne4] using hn
  have hk1 : SyncCut.phaseOf (withAcq (p.frame σ) r tx).names = .ok (2 * j) := by
    simpa [withAcq, Cursor.frame, SyncCut.phaseOf, List.lookup, ne5] using hk
  obtain ⟨k1, h1c, -⟩ := Cursor.syncThreads_round (p := Nested.resume p [sync221]) (f := withAcq (p.frame σ) r tx)
    (ss := []) (layout := (genArgsP C N r tx).signalRegion) (ctx := (genArgsP C N r tx).worker)
    (c := ⟨r, [0]⟩) (g := tx / 32) (t := tx) (m := j) hag hterm (resume_rest_sync p hsig) hn1 hk1
  have hnot : ¬ tx < N := by omega
  have hrun : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion p
      (genLibP plan C N r tx)).run (p.frame σ) = .ok (withAcq (p.frame σ) r tx, [sync221]) := by
    rw [walk_nested_lib _ (tail_code p ht hsig)]
    rw [ht, hsig, hpend, tail_walk]
    simp only [Walk.seq, Walk.cond, Walk.leaf, wb_none, acq_run, bind, Except.bind]
    rw [hc]
    simp [hnot, Nested.check, h1c]
  refine ⟨k1, ?_⟩
  show ((Nested.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [hrun]
  simp [bind, Except.bind, h1c, Except.toOption, hag]

/-! ## `DD:208` chained to patched 219–221 -/

private theorem nb1 : (`tx == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
private theorem nb2 : (`num_ranks == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
private theorem nb3 : (`barrier_signal == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide
private theorem nb4 : (SyncCut.threadsName == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide
private theorem nb5 : (SyncCut.phaseName == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide

/-- **`DD:208`, then patched 219–221.** From a `DD:208` cursor that binds `tx`, `num_ranks = N`,
the block thread count `128` and block-barrier phase `2 j`, once the four clears have run: the
release arrival with the DL-140 word release, the return at `2 * (128 * N)`, and then, at the
return cursor, the patched-220 load of `barrier_signal[tx]` if `tx < N` (its continuation assigns
the loaded value to `barrier_acq[0]`), or else the patched-221 block-barrier arrival. The return
cursor's bindings are no longer premises: the return adds only its two phase bindings
(`rendezvous_round_names`). -/
theorem genK24P_dd208_tail (plan : Ops.FillPlan) (C r tx j : Nat) {N : Nat} (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (h1 : p2.names.lookup `tx = some (.integer tx))
    (h2 : p2.names.lookup `num_ranks = some (.integer N))
    (hn : SyncCut.threadsOf p2.names = .ok 128) (hk : SyncCut.phaseOf p2.names = .ok (2 * j))
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgsP C N r tx).worker σ (genLibP plan C N r tx) = .ok f) :
    ∃ k1, (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx)).next (.ok p2) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩,
          .noValue⟩
        ((if tx < N then [tx] else []).map fun d =>
          ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r d, .noValue⟩) k1 ∧
    ∀ vs, ∃ p3, k1 vs = .ok p3 ∧ ∀ σ1, ∃ k2,
      (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
          (genLibP plan C N r tx)).next (.ok p3) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p4, k2 ws = .ok p4 ∧ ∀ σ2,
        (tx < N → ∃ k, (Nested.program (genArgsP C N r tx).worker
            (genArgsP C N r tx).signalRegion (genLibP plan C N r tx)).next (.ok p4) σ2 =
          .emitGroup ⟨genAgent r tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩
            (.atomic .sys .acquire), .noValue⟩ [] k ∧
          ∀ cell v, MemCut.loadValue cell = .ok v →
            k [some cell] = .ok (ldNext (Cursor.start (withAcq (p4.frame σ2) r tx) [sync221] []) v)) ∧
        (N ≤ tx → ∃ k, (Nested.program (genArgsP C N r tx).worker
            (genArgsP C N r tx).signalRegion (genLibP plan C N r tx)).next (.ok p4) σ2 =
          .emitGroup ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * j), .noValue⟩ [] k) := by
  obtain ⟨k1, e1, hk1⟩ := genK24P_dd208 plan C r tx hr p2 ht hsig hpend hterm hv hkey hc hph σ f hf
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p3, hp3, h3⟩ := hk1 vs
  refine ⟨p3, hp3, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h4⟩ := h3 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p4, hp4, ht4, hsig4, hpend4, hterm4, hn4⟩ := h4 ws
  have l1 : p4.names.lookup `tx = some (.integer tx) := by rw [hn4]; simp [List.lookup, nb1, h1]
  have l2 : p4.names.lookup `num_ranks = some (.integer N) := by
    rw [hn4]; simp [List.lookup, nb2, h2]
  have l3 : p4.names.lookup `barrier_signal = some (.region (barrierView N r)) := by
    rw [hn4]; simp [List.lookup, nb3, hv]
  have l4 : SyncCut.threadsOf p4.names = .ok 128 := by
    rw [hn4]; simpa [SyncCut.threadsOf, List.lookup, nb4] using hn
  have l5 : SyncCut.phaseOf p4.names = .ok (2 * j) := by
    rw [hn4]; simpa [SyncCut.phaseOf, List.lookup, nb5] using hk
  exact ⟨p4, hp4, fun σ2 =>
    ⟨fun htx => genK24P_tail_ld plan C N r tx htx p4 ht4 hsig4 hpend4 hterm4 l1 l2 l3 σ2,
     fun htx => genK24P_tail_skip plan C N r tx j htx p4 ht4 hsig4 hpend4 hterm4 l1 l2 l4 l5 σ2⟩⟩

/-! ## Patched 220's write-back to `barrier_acq[0]`, then patched 221 -/

/-- The write-back statement of patched 220, with the loaded int32 `i`. -/
def wb220 (i : Int) : Statement :=
  .assign (.index `barrier_acq [.atIndex (.integer 0)]) (MemCut.literal i)

theorem wb220_site (signals : List Name) (i : Int) : Cursor.site signals (wb220 i) = Bool.false := by
  unfold wb220 MemCut.literal; split <;> rfl

open private int32 negate binary signed intOf from VeriTile.TileLang.DSL.Expr in
/-- The source literal of a loaded int32 evaluates to that integer. -/
theorem eval_literal (f : Expr.Frame) {i : Int} (hi : -2^31 ≤ i ∧ i < 2^31) :
    Expr.eval f (MemCut.literal i) = .ok (.integer i) := by
  unfold MemCut.literal
  split
  · rename_i h
    simp [Expr.eval, bind, Except.bind, pure, Except.pure]
    rw [if_pos (by omega), max_eq_left h]
  · rename_i h
    have h1 : (-i).toNat - 1 < 2147483648 := by omega
    have h2 : (((-i).toNat - 1 : Nat) : Int) = -i - 1 := by omega
    simp [Expr.eval, negate, int32, binary, signed, intOf, bind, Except.bind, pure, Except.pure, h1,
      h2]
    rw [if_pos ⟨by omega, by omega⟩]
    simp only
    rw [if_neg (by decide), if_pos ⟨by omega, by omega⟩]
    simp only [Except.ok.injEq, Expr.Scalar.integer.injEq]
    omega

open private assign lookupView integer from VeriTile.TileLang.DSL.Expr in
/-- The write-back stores one cell, the thread's own `barrier_acq[0]`, and changes no binding. -/
theorem wb_run (ctx : Worker) (lib : Ops.Library) (g : Expr.Frame) {r tx : Nat} {i : Int}
    (hi : -2^31 ≤ i ∧ i < 2^31) (h : g.names.lookup `barrier_acq = some (.region (acqView r tx))) :
    ∃ c, (stmtFx ctx (wb220 i) lib).run g =
      .ok {g with memory := g.memory.putCell (acqView r tx).base c} := by
  simp [wb220, stmtFx, stepFx, Expr.step, eval_literal g hi, assign, lookupView, h,
    Expr.subscripts, Expr.eval, integer, acqView, Expr.Region.select, bind, Except.bind, pure,
    Except.pure]

/-- **Patched 220's write-back, then patched 221.** At the continuation of the patched-220 load
(`ldNext`) with the loaded int32 `i`, the segment stores into the thread's own `barrier_acq[0]`
cell and changes no binding, and the next event is the patched-221 block-barrier arrival
(`SyncCut.half` at the even phase `2 j`) on the 128-thread barrier of the thread's CTA. -/
theorem genK24P_wb_sync (plan : Ops.FillPlan) (C N r tx j : Nat) (g : Expr.Frame) {i : Int}
    (hi : -2^31 ≤ i ∧ i < 2^31)
    (h3 : g.names.lookup `barrier_acq = some (.region (acqView r tx)))
    (hn : SyncCut.threadsOf g.names = .ok 128) (hk : SyncCut.phaseOf g.names = .ok (2 * j))
    (σ : DistState) :
    (∃ c, (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).after (genArgsP C N r tx).worker
        σ (genLibP plan C N r tx) =
      .ok {(ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).frame σ with
        memory := σ.putCell (acqView r tx).base c}) ∧
    ∃ k, (Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx)).next (.ok (ldNext (Cursor.start g [sync221] []) (MemCut.literal i))) σ =
      .emitGroup ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * j), .noValue⟩ [] k := by
  have hag := genWorkerP_agent C N r tx
  have hsync : Cursor.site [] sync221 = Bool.true := rfl
  have hcode : (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).code = [wb220 i] := by
    simp only [Cursor.code, ldNext, Cursor.start]
    rw [show Statement.assign _ (MemCut.literal i) = wb220 i from rfl]
    simp [List.takeWhile, wb220_site, hsync]
  have hrest : (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).rest =
      Cursor.syncThreads :: [] := by
    simp only [Cursor.rest, ldNext, Cursor.start]
    rw [show Statement.assign _ (MemCut.literal i) = wb220 i from rfl]
    simp [List.dropWhile, wb220_site, hsync]; rfl
  have hnest0 : Macro.anyNestedList (Cursor.site []) [wb220 i] = Bool.false := by
    show (Macro.anyNested (Cursor.site []) (wb220 i) || Bool.false) = Bool.false
    rw [show Macro.anyNested (Cursor.site []) (wb220 i) = Cursor.site [] (wb220 i) from rfl,
      wb220_site]
    rfl
  have hnest : Macro.anyNestedList (Cursor.site (ldNext (Cursor.start g [sync221] [])
      (MemCut.literal i)).signals) (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).code =
        Bool.false := by
    rw [hcode]; exact hnest0
  obtain ⟨c, hc⟩ := wb_run (genArgsP C N r tx).worker (genLibP plan C N r tx)
    ((ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).frame σ) hi
    (by simpa [ldNext, Cursor.start, Cursor.frame] using h3)
  have hafter : (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).after
      (genArgsP C N r tx).worker σ (genLibP plan C N r tx) =
      .ok {(ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).frame σ with
        memory := σ.putCell (acqView r tx).base c} := by
    have hl : (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).localPrefix = .ok [wb220 i] := by
      simp only [Cursor.localPrefix, hcode]
      rw [show (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).signals = [] from rfl,
        hnest0]
      rfl
    simp only [ldNext, Cursor.start, Cursor.frame] at hc
    simp only [Cursor.after, Cursor.effect, hl]
    simp [ldNext, Cursor.start, Cursor.frame, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind,
      Except.bind, hc]
  refine ⟨⟨c, hafter⟩, ?_⟩
  obtain ⟨k1, h1c, -⟩ := Cursor.syncThreads_round
    (p := ldNext (Cursor.start g [sync221] []) (MemCut.literal i))
    (f := {(ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).frame σ with
      memory := σ.putCell (acqView r tx).base c})
    (ss := []) (layout := (genArgsP C N r tx).signalRegion) (ctx := (genArgsP C N r tx).worker)
    (c := ⟨r, [0]⟩) (g := tx / 32) (t := tx) (m := j) hag rfl hrest
    (by simpa [ldNext, Cursor.start, Cursor.frame] using hn)
    (by simpa [ldNext, Cursor.start, Cursor.frame] using hk)
  refine ⟨k1, ?_⟩
  rw [nested_next_eq_lib _ _ _ hnest]
  simp [Cursor.program, hafter, bind, Except.bind, h1c, Except.toOption, hag]

/-! ## The acquire leg that stands for the hand model's acquire exit -/

/-- The word that thread `r` of rank `t` releases at `DD:208` (DL-140, `r < N`) is
`barrier_signal[t]` on rank `r`, the word that thread `t` of rank `r` loads at patched 220. -/
theorem genK24P_word_addr (N r t : Nat) :
    BlocksCut.wordOn (barrierView N t).base 1 t r = ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  simp [BlocksCut.wordOn, barrierView]

/-- **The acquire leg (DL-140).** The `DD:208` word release of thread `r` on rank `t` and the
patched-220 system-scope acquire load of thread `t` on rank `r` form a `SyncEdge` on
`barrier_signal[t]` of rank `r`. The generated `DD:208` return itself is plain
(`genK24_dd208_exit_eq_unrepaired`); this edge, then the patched-221 CTA barrier, is what the
hand model's acquire exit (`repairedNotifyVariant`) stands for. -/
theorem genK24P_word_edge (reach : ShmemReach) (N r t : Nat) :
    SyncEdge reach ⟨.global r, ⟨"barrier_signal"⟩, t⟩
      (genAgent t r, BlocksCut.wordRelease (barrierView N t).base 1 t r)
      (genAgent r t, .access .load ⟨.global r, ⟨"barrier_signal"⟩, t⟩ (.atomic .sys .acquire)) := by
  have h := Cursor.wordRelease_syncEdge reach (barrierView N t).base 1 t r (genAgent t r)
    (genAgent r t)
  rwa [genK24P_word_addr] at h

/-! ## Cells each thread clears (DL-130) -/

/-- The plan of the four control tensors: the 128 threads of the CTA from `0`, width `v`. -/
def plan128 (v : Nat) : Ops.FillPlan := fun _ => (0, 128, v)

/-- The zero of an int32 control tensor. -/
def zeroCell (C N r : Nat) (region : String) : VeriTile.Triton.MemCell :=
  VeriTile.Triton.MemCell.of (ctrlView C N r region).dtype
    (VeriTile.Triton.BlockState.defaultCarrier (ctrlView C N r region).dtype)

/-- At `DD:203`–`DD:206` the per-thread library builds thread `tx`'s share of the clear, in any
frame that binds the control tensor. -/
theorem genK24P_clear_contract (v C N r tx : Nat) {region : String}
    (hreg : region ∈ ["channel_start_offset", "channel_end_offset", "channel_head_idx",
      "channel_tail_idx"]) (f : Expr.Frame) (rest : List (Name × Expr.Scalar))
    (hf : f.names = (Name.mkSimple region, .region (ctrlView C N r region)) :: rest) :
    contractFor (genArgsP C N r tx).worker.toContext f (clearCall (Name.mkSimple region))
        (genArgsP C N r tx).worker.agent (genLibP (plan128 v) C N r tx) =
      .ok (Ops.threadClearContract (genAgent r tx) (ctrlView C N r region) 0 128 v) := by
  rw [ScaleArgs.worker_agent, genArgsP_agent]
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hreg
  rcases hreg with rfl | rfl | rfl | rfl <;> (simp only [contractFor, hf]; rfl)

/-- The DL-130 premise `ThreadFillOk` of thread `tx < 128` on a control tensor is the A5.5
`FillOk`: the tensor is global and the thread lies in `[0, 128)`. -/
theorem genK24P_threadFillOk_iff {tx : Nat} (htx : tx < 128) (C N r : Nat) (region : String) :
    Ops.ThreadFillOk (genAgent r tx) (ctrlView C N r region) (zeroCell C N r region) 0 128 ↔
      Ops.FillOk (genAgent r tx) (ctrlView C N r region) (zeroCell C N r region) := by
  simp [Ops.ThreadFillOk, Ops.partitionSpace, Ops.agentThread?, genAgent, ctrlView, htx]

/-- Thread `tx` clears cell `[c, s]` of a `[C, N]` control tensor exactly when
`((c * N + s) / v) % 128 = tx` (the F10 owner at 128 threads). At channel `0` these are the hand
model's cells `[0, s]` with `(s / v) % 128 = tx`. -/
theorem genK24P_mem_clearShare {v C N r tx : Nat} (region : String) {p : Addr} :
    p ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx ↔
      ∃ c < C, ∃ s < N, (c * N + s) / v % 128 = tx ∧ (ctrlView C N r region).addrAt [c, s] = p := by
  have hext : (ctrlView C N r region).extents = [C, N] := by
    simp [Expr.Region.extents, ctrlView, Expr.denseAxes]
  rw [Ops.mem_fillShare, hext]
  constructor
  · rintro ⟨o, ho, ht, rfl⟩
    obtain ⟨c, s, rfl, hc, hs⟩ := mem_indices_two.1 ho
    exact ⟨c, hc, s, hs, by simpa [Ops.fillOwner, Ops.flatIndex] using ht, rfl⟩
  · rintro ⟨c, hc, s, hs, ht, rfl⟩
    exact ⟨[c, s], mem_indices_two.2 ⟨c, s, rfl, hc, hs⟩,
      by simpa [Ops.fillOwner, Ops.flatIndex] using ht, rfl⟩

/-- Two threads clear no common cell. -/
theorem genK24P_clearShare_disjoint {v C N r tx tx' : Nat} (region : String) (hne : tx ≠ tx')
    {p : Addr} (h : p ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx)
    (h' : p ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx') : False :=
  Ops.fillShare_disjoint (Ops.addrs_nodup_dense2 rfl) hne h h'

/-- The 128 shares cover the tensor: every cell is cleared by some thread `tx < 128`. -/
theorem genK24P_clearShare_cover (v C N r : Nat) (region : String) {p : Addr}
    (hp : p ∈ (ctrlView C N r region).cells) :
    ∃ tx < 128, p ∈ Ops.fillShare (ctrlView C N r region) 0 128 v tx := by
  obtain ⟨t, -, ht, hm⟩ := Ops.fillShare_cover v (by decide : 0 < 128) hp
  exact ⟨t, by simpa using ht, hm⟩

/-! ## The store map onto the hand model's `zeroCtrl` stores -/

/-- The control tensor of the hand model's slot `slot` (`ctrlAddr`). -/
def slotRegion : Fin 4 → String
  | ⟨0, _⟩ => "channel_start_offset"
  | ⟨1, _⟩ => "channel_end_offset"
  | ⟨2, _⟩ => "channel_head_idx"
  | ⟨3, _⟩ => "channel_tail_idx"

/-- Cell `[c, s]` of a control tensor is at offset `c * N + s`; at channel `0` it is the hand
model's word `ctrlAddr s r slot`. -/
theorem genK24P_ctrl_addrAt (C N r c s : Nat) (slot : Fin 4) :
    (ctrlView C N r (slotRegion slot)).addrAt [c, s] = ⟨.global r, ⟨slotRegion slot⟩, c * N + s⟩ := by
  simp [ctrlView, Expr.Region.addrAt, Expr.denseAxes, Expr.offsetOf]

theorem genK24P_ctrl_addr (C N r s : Nat) (slot : Fin 4) :
    (ctrlView C N r (slotRegion slot)).addrAt [0, s] = ctrlAddr s r slot := by
  rw [genK24P_ctrl_addrAt]
  fin_cases slot <;> simp [slotRegion, ctrlAddr, startOff, endOff, headAddr, tailAddr]

/-- **The store map.** For `0 < C`, the hand model's store of `ctrlAddr s r slot` (the
`zeroCtrl s slot` step of rank `r` in `k24Next`) is a cell that generated thread `(s / v) % 128`
of rank `r` clears at `DD:203`–`DD:206` under the width-`v` plan (cell `[0, s]`). -/
theorem genK24P_hand_store_owner {v C N r s : Nat} (hC : 0 < C) (hs : s < N) (slot : Fin 4) :
    ctrlAddr s r slot ∈ Ops.fillShare (ctrlView C N r (slotRegion slot)) 0 128 v (s / v % 128) :=
  (genK24P_mem_clearShare _).2 ⟨0, hC, s, hs, by simp, genK24P_ctrl_addr C N r s slot⟩

/-- **The extra cells.** For `1 < C` the generated clears also zero cell `[1, 0]` of each control
tensor, which is no hand control word: the hand model has one channel. So the hand frame theorem
`repairedK24_frame` (every cell outside `IsChannelCtrlAddr` is unchanged) transfers only at
`C = 1`; the `ImplementsAll` postconditions name no control-tensor cell outside channel `0`. -/
theorem genK24P_extra_cell {C N r : Nat} (hC : 1 < C) (hN : 0 < N) (slot : Fin 4) :
    (ctrlView C N r (slotRegion slot)).addrAt [1, 0] ∈ (ctrlView C N r (slotRegion slot)).cells ∧
      ¬ IsChannelCtrlAddr N ((ctrlView C N r (slotRegion slot)).addrAt [1, 0]) := by
  refine ⟨?_, ?_⟩
  · have hext : (ctrlView C N r (slotRegion slot)).extents = [C, N] := by
      simp [Expr.Region.extents, ctrlView, Expr.denseAxes]
    rw [Expr.mem_cells]
    simp only [Expr.Region.addrs, hext]
    exact List.mem_map.2 ⟨[1, 0], mem_indices_two.2 ⟨1, 0, rfl, hC, hN⟩, rfl⟩
  · rintro ⟨s, d, sl, h⟩
    rw [genK24P_ctrl_addrAt] at h
    have ho := congrArg Addr.offset h
    fin_cases sl <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr] at ho <;> omega

/-! ## The many-to-one SimRel: the arrival count -/

/-- UNSIGNED. The threshold map of the many-to-one relation (thread → CTA). Let `g r t` count the
arrivals of thread `t` of rank `r` on the shared rendezvous key, each at most `k + 1` (the `DD:201`
round plus `k` rounds of `DD:208`), and let CTA `r` count `h r` hand arrivals, each at most `k`,
with `h r = k` exactly when all `T` threads of rank `r` arrived `k + 1` times. Then the generated
wait at `(k + 1) * (T * N)` passes exactly when the hand wait at `k * N` passes. -/
theorem arrivals_threshold_map {N T k : Nat} (hT : 0 < T) (g : Fin N → Fin T → Nat)
    (h : Fin N → Nat) (hg : ∀ r t, g r t ≤ k + 1) (hh : ∀ r, h r ≤ k)
    (hrel : ∀ r, h r = k ↔ ∀ t, g r t = k + 1) :
    (k + 1) * (T * N) ≤ ∑ r, ∑ t, g r t ↔ k * N ≤ ∑ r, h r := by
  have hgs : ∑ r, ∑ t, g r t ≤ ∑ _r : Fin N, ∑ _t : Fin T, (k + 1) :=
    Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun t _ => hg r t
  have hhs : ∑ r, h r ≤ ∑ _r : Fin N, k := Finset.sum_le_sum fun r _ => hh r
  have eg : ∑ _r : Fin N, ∑ _t : Fin T, (k + 1) = (k + 1) * (T * N) := by
    simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]; ring
  have eh : ∑ _r : Fin N, k = k * N := by simp [Finset.sum_const, Finset.card_univ]; ring
  have hall : (k + 1) * (T * N) ≤ ∑ r, ∑ t, g r t ↔ ∀ r t, g r t = k + 1 := by
    rw [← eg]
    constructor
    · intro hle r t
      have heq := le_antisymm hgs hle
      have h1 := (Finset.sum_eq_sum_iff_of_le fun r _ =>
        Finset.sum_le_sum fun t _ => hg r t).1 heq r (Finset.mem_univ _)
      exact (Finset.sum_eq_sum_iff_of_le fun t _ => hg r t).1 h1 t (Finset.mem_univ _)
    · intro hall
      exact le_of_eq (Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun t _ =>
        (hall r t).symm)
  have hallh : k * N ≤ ∑ r, h r ↔ ∀ r, h r = k := by
    rw [← eh]
    constructor
    · intro hle r
      exact (Finset.sum_eq_sum_iff_of_le fun r _ => hh r).1 (le_antisymm hhs hle) r
        (Finset.mem_univ _)
    · intro hall
      exact le_of_eq (Finset.sum_congr rfl fun r _ => (hall r).symm)
  rw [hall, hallh]
  exact ⟨fun H r => (hrel r).2 (H r), fun H r => (hrel r).1 (H r)⟩

/-- The K24 instance at 128 threads: the `DD:208` return of the generated launch
(`2 * (128 * N)`) and the hand `barrierWait` (`1 * N`, `k24Next`) pass together. -/
theorem genK24_dd208_threshold {N : Nat} (g : Fin N → Fin 128 → Nat) (h : Fin N → Nat)
    (hg : ∀ r t, g r t ≤ 2) (hh : ∀ r, h r ≤ 1) (hrel : ∀ r, h r = 1 ↔ ∀ t, g r t = 2) :
    2 * (128 * N) ≤ ∑ r, ∑ t, g r t ↔ 1 * N ≤ ∑ r, h r :=
  arrivals_threshold_map (k := 1) (by decide) g h hg hh hrel

/-! ## The quoted (unpatched) launch: a candidate only -/

/-- CANDIDATE, NOT PROVED (#2597 decision 8025226893, item 3). On the unpatched quoted reference
the generated launch is not data-race free for some initial state, `N ≥ 2` and some plan. This
is a `Prop`, stated for review only; the proved negatives stay on `k24PeerProbeLaunch`
(`neg_k24_droppedExitAcquire_not_drf`), since the generated launch has no probe agent. -/
def genK24_quoted_not_drf : Prop :=
  ∀ N, 2 ≤ N → ∀ σ₀ : DistState, ∃ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (C : Nat),
    ¬ DRF (genK24Launch plan env σ₀ C N) σ₀

/-! ## Axiom audit -/

#axiomsClean genArgsP_agent
#axiomsClean genK24P_uniform
#axiomsClean genK24P_program
#axiomsClean nested_next_eq_lib
#axiomsClean dd208P_after_names
#axiomsClean genWorkerP_agent
#axiomsClean genK24P_dd208
#axiomsClean tail_walk
#axiomsClean tail_code
#axiomsClean acq_run
#axiomsClean eval_cond
#axiomsClean ld_cut
#axiomsClean resume_cut_ld
#axiomsClean resume_rest_sync
#axiomsClean wb_none
#axiomsClean genK24P_tail_ld
#axiomsClean genK24P_tail_skip
#axiomsClean rendezvous_round_names
#axiomsClean genK24P_dd208_tail
#axiomsClean wb220_site
#axiomsClean eval_literal
#axiomsClean wb_run
#axiomsClean genK24P_wb_sync
#axiomsClean genK24P_word_addr
#axiomsClean genK24P_word_edge
#axiomsClean genK24P_ctrl_addrAt
#axiomsClean genK24P_ctrl_addr
#axiomsClean genK24P_hand_store_owner
#axiomsClean genK24P_extra_cell
#axiomsClean genK24P_clear_contract
#axiomsClean genK24P_threadFillOk_iff
#axiomsClean genK24P_mem_clearShare
#axiomsClean genK24P_clearShare_disjoint
#axiomsClean genK24P_clearShare_cover
#axiomsClean arrivals_threshold_map
#axiomsClean genK24_dd208_threshold
#print axioms genK24P_program
#print axioms arrivals_threshold_map
#print axioms genK24P_dd208
#print axioms genK24P_tail_ld
#print axioms genK24P_tail_skip
#print axioms rendezvous_round_names
#print axioms genK24P_dd208_tail
#print axioms wb220_site
#print axioms eval_literal
#print axioms wb_run
#print axioms genK24P_wb_sync
#print axioms genK24P_word_addr
#print axioms genK24P_word_edge
#print axioms genK24P_ctrl_addrAt
#print axioms genK24P_ctrl_addr
#print axioms genK24P_hand_store_owner
#print axioms genK24P_extra_cell

end VeriTile.Bench.DeepEP.GeneratedK24Patched
