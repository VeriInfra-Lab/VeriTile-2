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
- `genK24P_wb_sync` (with `eval_literal`, `wb_run`) and `genK24P_ld_finish`: after the load, the
  continuation stores the loaded int32 into the thread's own `barrier_acq[0]` cell, changes no
  binding, and then runs patched 221.
- `sync_rest`, `SyncFinish`: patched 221 is the arrival at phase `2 j`, the return at `2 j + 1`,
  and then a cursor with no statement left whose next step is the finish; `genK24P_tail_skip`,
  `genK24P_wb_sync` and `Dd208Tail` (the conclusion of `genK24P_dd208_tail`) end there.
- `genK24P_start` (with `genArgsP_valid`), `genK24P_declare_after`, `genK24P_dd201`: on
  `genK24PLaunch` every thread starts at the body with patched 209 lowered to `tx = <index>`, runs
  the launch facts, and issues `DD:201` (arrival, return), reaching a `DD:208` cursor with every
  cursor premise of `genK24P_dd208_tail`. `genK24P_thread_run` chains them: the whole thread run
  from the launch start to the finish, with only the clears' run (the DL-130 fill) as a premise.
- Round 12 (scoped names): `scoped_frame0`, `scoped_frame1P`, `scoped_cons_int`, `scoped_acq`
  (every buffer a cursor of the thread binds is visible to it). `genK24P_dd201` now also states
  that its `DD:201` return cursor's local prefix runs as the identity and that the `DD:208`
  cursor's names are scoped; `Dd208Tail` (with the new premise `hs` of `genK24P_dd208_tail`) and
  `genK24P_dd208` state the same for the `DD:208` return cursor and the patched-218 cursor; and
  `SyncRest` for the patched-221 return cursor.
- Frame, step 3 (#2597 decision 8031042237, item 2): `hand_reads_no_extra` (no event of the hand
  launch reads an extra cell, at any program state) and `gen_reads_no_extra` (none of the events
  `genK24P_thread_run` lists does). `genK24P_word_outside_frame` is the obstacle to transferring
  `repairedK24_frame` modulo the extra cells: the `DD:208` word release writes `barrier_signal`
  cells, which are neither hand control words nor extra cells, at every `C`.
- Cells (DL-130 premise): `genK24P_clear_contract` (each `T.clear` builds thread `tx`'s share of
  the F10 partition with `(lo, n) = (0, 128)`), `genK24P_threadFillOk_iff`,
  `genK24P_mem_clearShare` (cell `[c, s]` belongs to thread `((c * N + s) / v) % 128`),
  `genK24P_clearShare_disjoint`, `genK24P_clearShare_cover`.
- SimRel arrival count: `arrivals_threshold_map` (thread arrivals reach `(k + 1) * (128 * N)`
  exactly when every CTA's projected count reaches `k`, so the hand wait `k * N` passes).
- `genK24_quoted_not_drf`: a candidate statement only (a `Prop`), not proved and not moved.

Not proved: `SoundLaunch` of the generated launch (`Nested.threadLaunchAt_footprints` holds only
at thread-scoped cursors), the step-to-run simulation onto `repairedK24Launch` (so no reachability
statement over runs of the generated launch, and no transferred frame, `Completes`, `ImplementsAll`
or DRF), and the moved negatives, which stay on `k24PeerProbeLaunch`. -/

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

/-- The participating threads: 128 per rank `r < N`, each under its own warp index `tx / 32`
(any other warp index would start a blocked thread that never finishes). -/
def genThreadsP (C N : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [0]⟩ w tx => if r < N ∧ tx < 128 ∧ w = tx / 32 then some (genArgsP C N r tx) else none
  | _ => none

/-- UNSIGNED (#2597). The generated patched K24 launch: F15's nested-site program with the F10b
library and the fill plan `plan` (DL-130), no signal words. -/
noncomputable def genK24PLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAt plan env σ₀ (genThreadsP C N) (genBodyP N) []

/-- UNSIGNED (round 23, after #2946). **The nested-walk launch**: the generated launch as it was
before #2946, that is `Nested.threadLaunch` (the F7a/F7b nested-site walk, `Nested.program`) with
the same threads, body, per-thread library and fill plan. Since #2946 the generated launch
`genK24PLaunch` runs the loop-walk program `Unroll.program`; the two agree at every cursor at which
no loop hides a site (`genK24P_N_agree`). The proofs of this module and of `GeneratedK24Sim` are
stated on this launch; `genK24P_run_N` moves runs of the generated launch onto it. -/
noncomputable def genK24NLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (C N : Nat) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunch env σ₀ (genThreadsP C N) (genBodyP N) [] none fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan

noncomputable def genLibP (plan : Ops.FillPlan) (C N r tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (genArgsP C N r tx).worker.mode (genArgsP C N r tx).worker.support
    (genArgsP C N r tx).worker.rounding plan

/-- The nested program of thread `tx` on rank `r` with its per-thread library. -/
noncomputable abbrev progP (plan : Ops.FillPlan) (C N r tx : Nat) : AgentProgram (Except String Cursor) :=
  Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion (genLibP plan C N r tx)

/-- The body passes the uniformity check of DL-120: the `T.ld` under `if tx < num_ranks` is
per-thread and both barriers are at top level. -/
theorem genK24P_uniform (N : Nat) : Nested.uniformCheck (genBodyP N) = .ok () := by
  rfl

/-- Each thread runs the nested-site program with its per-thread library. -/
theorem genK24P_program (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {C N r tx : Nat} (hr : r < N) (htx : tx < 128) :
    (genK24NLaunch plan env σ₀ C N).program (genAgent r tx) =
      Nested.program (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion
        (genLibP plan C N r tx) := by
  have h : genThreadsP C N (genArgsP C N r tx).threadAgent = some (genArgsP C N r tx) := by
    rw [genArgsP_agent]; simp [genThreadsP, genAgent, hr, htx]
  rw [← genArgsP_agent C N r tx]
  simp only [genK24NLaunch, Nested.threadLaunch, h, if_true]
  rfl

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

/-- UNSIGNED. The words bindings `j, …, 1` of a round's first `j` word releases (#2804 F21),
newest first. -/
def wordsPre (n : Name) : Nat → List (Name × Expr.Scalar)
  | 0 => []
  | j + 1 => (BlocksCut.wordsName n, .integer ((j + 1 : Nat) : Int)) :: wordsPre n j

/-- UNSIGNED. A words binding hides no other name. -/
theorem lookup_wordsPre {n x : Name} (hx : (x == BlocksCut.wordsName n) = Bool.false) (j : Nat)
    (l : List (Name × Expr.Scalar)) : (wordsPre n j ++ l).lookup x = l.lookup x := by
  induction j with
  | zero => rfl
  | succ j ih => simp only [wordsPre, List.cons_append, List.lookup, hx, ih]

/-- UNSIGNED (restated for #2804 F21). `Cursor.rendezvous_round`, with the bindings of the
return cursor: the round pushes the words binding `j + 1` of each word release `j`, then the
arrival's phase `2 m + 1` and words `0`, then the return's phase `2 m + 2` and words `0`, onto
the frame's names, and changes no other. -/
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
    (hw : BlocksCut.wordsOf f.names n = 0) (hp : BlocksCut.peers ctx.agent extent = .ok ds) :
    Cursor.Chain ctx layout (if release then
        (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent else [])
      (p.cutAfter ctx layout f) fun res => ∃ k1, res = .ok (.emitGroup
        ⟨ctx.agent, .bump ⟨BlocksCut.counter key, .add, 1, BlocksCut.arrivalMode release⟩, .noValue⟩
        [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
            ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.pending = none ∧ p2.terminal = none ∧
            p2.names = (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
              (BlocksCut.phaseName n, .integer ((2 * m + 2 : Nat) : Int)) ::
              (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
              (BlocksCut.phaseName n, .integer ((2 * m + 1 : Nat) : Int)) ::
              (wordsPre n (if release then ds.length else 0) ++ f.names) := by
  let s := Cursor.rendezvousCall release n
  let L := if release then
    (BlocksCut.Site.mk view extent stride key count (2 * m) ds).releases ctx.agent else []
  have hLl : L.length = if release then ds.length else 0 := by
    cases release <;> simp [L, BlocksCut.Site.releases]
  have hc0 := BlocksCut.countOf_pos hc
  have h2m : (2 * m) % 2 = 0 := by omega
  have hnext : ∀ j, (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease
      ctx.agent release j = L[j]? := by
    intro j
    cases release
    · simp [BlocksCut.Site.nextRelease, L]
    · simp [BlocksCut.Site.nextRelease, h2m, L]
  have hmid : ∀ d j (g : Expr.Frame), L.length - j = d → j ≤ L.length →
      g.names = wordsPre n j ++ f.names →
      g.names.lookup n = some (.region view) →
      BlocksCut.natOf g.names (BlocksCut.keyName n) "key" = .ok key →
      BlocksCut.countOf g.names n = .ok count → BlocksCut.phaseOf g.names n = .ok (2 * m) →
      BlocksCut.wordsOf g.names n = j →
      Cursor.Chain ctx layout (L.drop j)
        ((Cursor.start g ss p.signals).resolveRendezvous s ctx.agent release n)
        fun res => ∃ k1, res = .ok (.emitGroup ⟨ctx.agent, .bump ⟨BlocksCut.counter key, .add, 1,
            BlocksCut.arrivalMode release⟩, .noValue⟩ [] k1) ∧
          ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
            ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
                ⟨ctx.agent, .wait (BlocksCut.counter key) .ge ((m + 1) * count) .plain, .noValue⟩
                [] k2) ∧
              ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
                p2.pending = none ∧ p2.terminal = none ∧
                p2.names = (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
                  (BlocksCut.phaseName n, .integer ((2 * m + 2 : Nat) : Int)) ::
                  (BlocksCut.wordsName n, .integer ((0 : Nat) : Int)) ::
                  (BlocksCut.phaseName n, .integer ((2 * m + 1 : Nat) : Int)) ::
                  (wordsPre n L.length ++ f.names) := by
    intro d
    induction d with
    | zero =>
      intro j g hd hj hg hv1 hkey1 hc1 hk1 hw1
      have hjl : j = L.length := by omega
      subst hjl
      rw [List.drop_length]
      let q := Cursor.start g ss p.signals
      have hx := Cursor.rendezvousSite_eq (q := q) (a := ctx.agent) hv1 hax hty h64 hsp hr hkey1
        hc1 hk1 hp
      have hw0 : (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease ctx.agent
          release (BlocksCut.wordsOf q.names n) = none := by
        show _ = none
        rw [show BlocksCut.wordsOf q.names n = L.length from hw1, hnext,
          List.getElem?_eq_none (Nat.le_refl _)]
      show ∃ k1, q.resolveRendezvous s ctx.agent release n = _ ∧ _
      rw [Cursor.resolveRendezvous_eq hx hc0 hw0, Cursor.rendezvous_half_even]
      refine ⟨_, rfl, fun _ => ⟨(q.rendezvousNext s n (2 * m)).withWords n 0, rfl, ?_, ?_,
        fun σ => ?_⟩⟩
      · simp [Cursor.code, Cursor.withWords, Cursor.rendezvousNext, q, Cursor.start, s,
          Cursor.site_rendezvousCall]
      · exact after_empty' (by simp [Cursor.code, Cursor.withWords, Cursor.rendezvousNext, q,
          Cursor.start, s, Cursor.site_rendezvousCall]) rfl
      · let p1 := (q.rendezvousNext s n (2 * m)).withWords n 0
        have hr1 : p1.rest = s :: ss := by
          simp [p1, Cursor.rest, Cursor.withWords, Cursor.rendezvousNext, q, Cursor.start, s,
            Cursor.site_rendezvousCall]
        have h2 : p1.cutAfter ctx layout (p1.frame σ) =
            (Cursor.start (p1.frame σ) ss p1.signals).resolveCut s ctx.agent layout := by
          simp only [Cursor.cutAfter, hr1]
          rfl
        let q1 := Cursor.start (p1.frame σ) ss p1.signals
        obtain ⟨hv2, hkey2, hc2, hk2, -⟩ :=
          Cursor.lookup_withWords (q.rendezvousNext s n (2 * m)) n 0
        obtain ⟨hv3, hkey3, hc3, hk3⟩ := Cursor.lookup_rendezvousNext q s n (2 * m)
        have hx1 := Cursor.rendezvousSite_eq (q := q1) (a := ctx.agent) (hv2.trans (hv3.trans hv1))
          hax hty h64 hsp hr (hkey2.trans (hkey3.trans hkey1)) (hc2.trans (hc3.trans hc1))
          (hk2.trans hk3) hp
        have h2m1 : ¬ (2 * m + 1) % 2 = 0 := by omega
        have hw1' : (BlocksCut.Site.mk view extent stride key count (2 * m + 1) ds).nextRelease
            ctx.agent release (BlocksCut.wordsOf q1.names n) = none := by
          simp [BlocksCut.Site.nextRelease]
        rw [h2, Cursor.resolveCut_call, Cursor.resolveRendezvous_eq hx1 hc0 hw1',
          Cursor.rendezvous_half_odd]
        refine ⟨_, rfl, fun _ => ⟨(q1.rendezvousNext s n (2 * m + 1)).withWords n 0, rfl, ?_, rfl,
          rfl, rfl, ?_⟩⟩
        · simp only [Cursor.withWords, Cursor.rendezvousNext, if_neg h2m1]; rfl
        · simp only [Cursor.withWords, Cursor.rendezvousNext, q1, q, p1, Cursor.start,
            Cursor.frame, hg, List.cons.injEq, Prod.mk.injEq, Expr.Scalar.integer.injEq, true_and,
            and_true] <;> first | omega | (refine ⟨?_, ?_⟩ <;> omega)
    | succ d ih =>
      intro j g hd hj hg hv1 hkey1 hc1 hk1 hw1
      have hjl : j < L.length := by omega
      rw [List.drop_eq_getElem_cons hjl]
      let q := Cursor.start g ss p.signals
      have hx := Cursor.rendezvousSite_eq (q := q) (a := ctx.agent) hv1 hax hty h64 hsp hr hkey1
        hc1 hk1 hp
      have hws : (BlocksCut.Site.mk view extent stride key count (2 * m) ds).nextRelease ctx.agent
          release (BlocksCut.wordsOf q.names n) = some L[j] := by
        show _ = _
        rw [show BlocksCut.wordsOf q.names n = j from hw1, hnext, List.getElem?_eq_getElem hjl]
      refine ⟨_, Cursor.resolveRendezvous_word hx hws, fun _ =>
        ⟨q.wordNext s n (BlocksCut.wordsOf q.names n), rfl, ?_, ?_, fun σ => ?_⟩⟩
      · simp [Cursor.code, Cursor.wordNext, Cursor.withWords, q, Cursor.start, s,
          Cursor.site_rendezvousCall]
      · exact after_empty' (by simp [Cursor.code, Cursor.wordNext, Cursor.withWords, q,
          Cursor.start, s, Cursor.site_rendezvousCall]) rfl
      · let p' := q.wordNext s n (BlocksCut.wordsOf q.names n)
        have hr1 : p'.rest = s :: ss := by
          simp [p', Cursor.rest, Cursor.wordNext, Cursor.withWords, q, Cursor.start, s,
            Cursor.site_rendezvousCall]
        have h2 : p'.cutAfter ctx layout (p'.frame σ) =
            (Cursor.start (p'.frame σ) ss p.signals).resolveRendezvous s ctx.agent release n := by
          simp only [Cursor.cutAfter, hr1]
          exact Cursor.resolveCut_call _ _ _ _ _
        rw [h2]
        obtain ⟨hv2, hkey2, hc2, hk2, hw2⟩ :=
          Cursor.lookup_withWords q n (BlocksCut.wordsOf q.names n + 1)
        have hwj : BlocksCut.wordsOf q.names n = j := hw1
        have hg' : (p'.frame σ).names = wordsPre n (j + 1) ++ f.names := by
          show (BlocksCut.wordsName n, Expr.Scalar.integer ((BlocksCut.wordsOf q.names n + 1 : Nat) : Int))
            :: g.names = _
          rw [hwj, hg]; rfl
        exact ih (j + 1) (p'.frame σ) (by omega) (by omega) hg' (hv2.trans hv1)
          (hkey2.trans hkey1) (hc2.trans hc1) (hk2.trans hk1) (hw2.trans (by rw [hwj]))
  have h1 : p.cutAfter ctx layout f =
      (Cursor.start f ss p.signals).resolveRendezvous s ctx.agent release n := by
    simp only [Cursor.cutAfter, hterm, hrest]
    exact Cursor.resolveCut_call _ _ _ _ _
  rw [h1]
  have h := hmid L.length 0 f (Nat.sub_zero _) (Nat.zero_le _) rfl hv hkey hc hk hw
  rw [List.drop_zero, hLl] at h
  exact h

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

/-- UNSIGNED (#2804 F21). The word release of `DD:208` as a group of its own, if `tx < N`,
followed by an empty segment, and then `F` at the cursor after it; if `N ≤ tx`, `F` at `p2`. -/
def RelThen (plan : Ops.FillPlan) (C N r tx : Nat) (F : Cursor → DistState → Prop) (p2 : Cursor)
    (σ : DistState) : Prop :=
  (tx < N → ∃ k0, (progP plan C N r tx).next (.ok p2) σ =
      .emitGroup ⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r tx, .noValue⟩
        [] k0 ∧
    ∀ vs, ∃ p', k0 vs = .ok p' ∧ p'.code = [] ∧
      (∀ σ, p'.after (genArgsP C N r tx).worker σ = .ok (p'.frame σ)) ∧ ∀ σ', F p' σ') ∧
  (N ≤ tx → F p2 σ)

theorem RelThen.mono {plan : Ops.FillPlan} {C N r tx : Nat} {F G : Cursor → DistState → Prop}
    (hFG : ∀ q σ, F q σ → G q σ) {p2 : Cursor} {σ : DistState} (h : RelThen plan C N r tx F p2 σ) :
    RelThen plan C N r tx G p2 σ :=
  ⟨fun hlt => by
    obtain ⟨k0, h0, hk⟩ := h.1 hlt
    exact ⟨k0, h0, fun vs => by
      obtain ⟨p', h1, h2, h3, h4⟩ := hk vs
      exact ⟨p', h1, h2, h3, fun σ' => hFG _ _ (h4 σ')⟩⟩,
   fun hle => hFG _ _ (h.2 hle)⟩

/-- UNSIGNED (#2804 F21). The `DD:208` arrival alone, an empty segment, the plain return at
`2 * (128 * N)` arrivals, and `P` at the return cursor. -/
def ArrRound (plan : Ops.FillPlan) (C N r tx : Nat) (P : Cursor → Prop) (q : Cursor)
    (σ : DistState) : Prop :=
  ∃ k1, (progP plan C N r tx).next (.ok q) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .atomic .sys .release⟩,
        .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p3, k1 vs = .ok p3 ∧ p3.code = [] ∧
      (∀ σ, p3.after (genArgsP C N r tx).worker σ = .ok (p3.frame σ)) ∧ ∀ σ1, ∃ k2,
      (progP plan C N r tx).next (.ok p3) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain,
          .noValue⟩ [] k2 ∧
      ∀ ws, ∃ p4, k2 ws = .ok p4 ∧ P p4

theorem ArrRound.mono {plan : Ops.FillPlan} {C N r tx : Nat} {P Q : Cursor → Prop}
    (hPQ : ∀ q, P q → Q q) {q : Cursor} {σ : DistState} (h : ArrRound plan C N r tx P q σ) :
    ArrRound plan C N r tx Q q σ := by
  obtain ⟨k1, h1, hk⟩ := h
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p3, h2, h3, h4, h5⟩ := hk vs
  refine ⟨p3, h2, h3, h4, fun σ1 => ?_⟩
  obtain ⟨k2, h6, h7⟩ := h5 σ1
  exact ⟨k2, h6, fun ws => by obtain ⟨p4, h8, h9⟩ := h7 ws; exact ⟨p4, h8, hPQ _ h9⟩⟩

/-- **`DD:208` on `Nested.threadLaunchAt`** (restated for #2804 F21). Once the thread's share
of the four clears has run, the nested program issues the DL-140 word release into
`barrier_signal[r]` of rank `tx` as a group of its own if `tx < N`, then the system-scope
release arrival alone, then the plain return at `2 * (128 * N)` arrivals, and continues at
patched 218 with no pending write-back; the return cursor adds the words and phase bindings of
the round. -/
theorem genK24P_dd208 (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat} (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (hw : BlocksCut.wordsOf p2.names `barrier_signal = 0)
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgsP C N r tx).worker σ (genLibP plan C N r tx) = .ok f) :
    RelThen plan C N r tx (ArrRound plan C N r tx fun p4 =>
      p4.todo = [acq, if219, sync221] ∧ p4.signals = [] ∧ p4.pending = none ∧
        p4.terminal = none ∧
        p4.names = (BlocksCut.wordsName `barrier_signal, .integer 0) ::
          (BlocksCut.phaseName `barrier_signal, .integer 4) ::
          (BlocksCut.wordsName `barrier_signal, .integer 0) ::
          (BlocksCut.phaseName `barrier_signal, .integer 3) ::
          (wordsPre `barrier_signal (if tx < N then 1 else 0) ++ p2.names)) p2 σ := by
  have hag := genWorkerP_agent C N r tx
  have hfn := dd208P_after_names _ _ ht hsig hpend σ hf
  have hrest : p2.rest = Cursor.rendezvousCall Bool.true `barrier_signal :: [acq, if219, sync221] := by
    simp only [Cursor.rest, ht, hsig]; rfl
  have hcode : Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.false := by
    simp only [Cursor.code, ht, hsig]; rfl
  have hk := rendezvous_round_names (m := 1) (release := Bool.true)
    (ds := if tx < N then [tx] else []) (ctx := (genArgsP C N r tx).worker)
    (layout := (genArgsP C N r tx).signalRegion) (p := p2) (f := f) (ss := [acq, if219, sync221])
    (view := barrierView N r) (extent := N) (stride := 1) (key := 0) (count := 128 * N) hterm hrest
    (hfn ▸ hv) rfl rfl rfl (by rw [hag]; rfl) (by rw [hag]; exact hr) (hfn ▸ hkey) (hfn ▸ hc)
    (hfn ▸ hph) (hfn ▸ hw) (by rw [hag]; rfl)
  have hL : ∀ x : List Emission, (if Bool.true = Bool.true then x else []) = x := fun _ => rfl
  have hR : (BlocksCut.Site.mk (barrierView N r) N 1 0 (128 * N) (2 * 1)
        (if tx < N then [tx] else [])).releases (genArgsP C N r tx).worker.agent =
      (if tx < N then [(⟨genAgent r tx, BlocksCut.wordRelease (barrierView N r).base 1 r tx,
        .noValue⟩ : Emission)] else []) := by
    simp only [BlocksCut.Site.releases, hag]; split <;> rfl
  rw [hL, hR] at hk
  -- The arrival, the return, and the return cursor, from any cursor whose next step is the cut.
  have hk' := Cursor.Chain.mono (G := fun res => ∀ (q : Cursor) σ1,
      (progP plan C N r tx).next (.ok q) σ1 = res.toOption.getD .finish →
      ArrRound plan C N r tx (fun p4 =>
        p4.todo = [acq, if219, sync221] ∧ p4.signals = [] ∧ p4.pending = none ∧
          p4.terminal = none ∧
          p4.names = (BlocksCut.wordsName `barrier_signal, .integer 0) ::
            (BlocksCut.phaseName `barrier_signal, .integer 4) ::
            (BlocksCut.wordsName `barrier_signal, .integer 0) ::
            (BlocksCut.phaseName `barrier_signal, .integer 3) ::
            (wordsPre `barrier_signal (if tx < N then 1 else 0) ++ p2.names)) q σ1)
    (fun res hres q σ1 hq => by
      obtain ⟨k1, h1, hk1⟩ := hres
      refine ⟨k1, by rw [hq, h1, hag]; rfl, fun vs => ?_⟩
      obtain ⟨p3, hp3, hc3, ha3, h2⟩ := hk1 vs
      refine ⟨p3, hp3, hc3, ha3, fun σ2 => ?_⟩
      obtain ⟨k2, hk2, hw2⟩ := h2 σ2
      have hcode3 : Macro.anyNestedList (Cursor.site p3.signals) p3.code = Bool.false := by
        rw [hc3]; rfl
      refine ⟨k2, ?_, fun ws => ?_⟩
      · unfold progP
        rw [nested_next_eq_lib _ _ _ hcode3]
        simp only [Cursor.program, after_lib_of_code_nil hc3, ha3, bind, Except.bind, hk2, hag]
        simp [Except.toOption]
      obtain ⟨p4, hp4, ht4, hsig4, hpend4, hterm4, hn4⟩ := hw2 ws
      refine ⟨p4, hp4, ht4, hsig4.trans hsig, hpend4, hterm4, ?_⟩
      rw [hn4, hfn]
      by_cases h : tx < N <;> simp [h]) hk
  have hnx : (progP plan C N r tx).next (.ok p2) σ =
      (p2.cutAfter (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion f).toOption.getD
        .finish := by
    unfold progP
    rw [nested_next_eq_lib _ _ _ hcode]
    simp only [Cursor.program, hf, bind, Except.bind]
  refine ⟨fun hlt => ?_, fun hle => ?_⟩
  · rw [if_pos hlt] at hk'
    obtain ⟨k0, h0, hk0⟩ := hk'
    refine ⟨k0, by rw [hnx, h0]; rfl, fun vs => ?_⟩
    obtain ⟨p', h1, h2, h3, h4⟩ := hk0 vs
    refine ⟨p', h1, h2, h3, fun σ' => h4 σ' p' σ' ?_⟩
    have hc' : Macro.anyNestedList (Cursor.site p'.signals) p'.code = Bool.false := by
      rw [h2]; rfl
    unfold progP
    rw [nested_next_eq_lib _ _ _ hc']
    simp only [Cursor.program, after_lib_of_code_nil h2, h3, bind, Except.bind]
  · rw [if_neg (by omega)] at hk'
    exact hk' p2 σ hnx

/-! ## Patched 219–221 on the nested program -/

/-- The cell of patched 218, as the executor allocates it for thread `tx` of rank `r` (since #2804 P18
the executor labels allocations with `toString (escape := false)`). -/
def acqView (r tx : Nat) : Expr.Region :=
  ⟨⟨.local ⟨r, [0]⟩ tx, ⟨Name.toString `barrier_acq (escape := Bool.false)⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩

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

/-! ### Scoped names (UNSIGNED, round 12): every buffer a cursor of the thread binds is visible to it -/

/-- UNSIGNED. The launch frame binds only global tensors. -/
theorem scoped_frame0 (C N r tx : Nat) (σ : DistState) :
    Expr.Scoped (genAgent r tx) (frame0 C N r σ).names := by
  intro n reg h
  simp only [frame0, tensors, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
    or_false, Prod.mk.injEq, reduceCtorEq, and_false, false_or, Expr.Scalar.region.injEq] at h
  rcases h with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
    exact ViewName.visible_global _ _ _ _

/-- UNSIGNED. A scalar binding keeps the names scoped. -/
theorem scoped_cons_int {a : Agent} {names : List (Name × Expr.Scalar)} (n : Name) (k : Int)
    (h : Expr.Scoped a names) : Expr.Scoped a ((n, .integer k) :: names) := by
  intro m reg hm
  rcases List.mem_cons.mp hm with hm | hm
  · cases hm
  · exact h m reg hm

/-- UNSIGNED. Patched 218's binding keeps the names scoped: `barrier_acq` is the thread's own
local cell. -/
theorem scoped_acq {r tx : Nat} {names : List (Name × Expr.Scalar)}
    (h : Expr.Scoped (genAgent r tx) names) :
    Expr.Scoped (genAgent r tx) ((`barrier_acq, .region (acqView r tx)) :: names) := by
  intro m reg hm
  rcases List.mem_cons.mp hm with hm | hm
  · cases hm
    rw [ViewName.visible_iff_accessible]
    simp [acqView, Accessible, genAgent]
  · exact h m reg hm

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
      (∀ cell v, MemCut.loadValue cell = .ok v → k [some cell] = .ok (ldNext q v)) ∧
      ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e := by
  rw [ld220, Cursor.resolveCut_ld]
  subst ha
  simp [Cursor.resolveLd, Cursor.memCell, scaleArg?, ncDefaultsOK, TileSignature.binds,
    Cursor.peArg, Expr.subscripts, Expr.eval, integer, MemCut.peer, Params.indicesNames,
    Params.valueNames, Expr.Region.select, Cursor.frame, Params.attributeBase, Agent.rankOf, htx,
    hv, h1, h3, barrierView, acqView, genAgent, bind, Except.bind, pure, Except.pure]
  generalize MemCut.sourceOf q.names = src
  cases src <;> simp [Mem.lower, MemCut.args] <;>
    exact ⟨_, rfl, fun cell v hv => by simp [hv, ldNext, bind, Except.bind, pure, Except.pure],
      fun cell e he => by simp [he, bind, Except.bind]⟩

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

/-! ## Patched 221's return and the thread's finish -/

/-- After the patched-221 arrival (continuation `k1`): the return half at the odd phase
`2 j + 1`, and then a cursor with no statement left whose next step is the finish. -/
def SyncRest (plan : Ops.FillPlan) (C N r tx j : Nat)
    (k1 : List (Option MemCell) → Except String Cursor) : Prop :=
  ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧
      (∀ σ, p1.after (genArgsP C N r tx).worker σ = .ok (p1.frame σ)) ∧ ∀ σ1, ∃ k2, (progP plan C N r tx).next (.ok p1) σ1 =
      .emitGroup ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * j + 1), .noValue⟩ [] k2 ∧
    ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
      ∀ σ2, (progP plan C N r tx).next (.ok p2) σ2 = .finish

/-- Patched 221 (arrival at `2 j`, return at `2 j + 1` on the 128-thread barrier of the
thread's CTA), then the thread's finish. -/
def SyncFinish (plan : Ops.FillPlan) (C N r tx j : Nat) (q : Cursor) (σ : DistState) : Prop :=
  ∃ k1, (progP plan C N r tx).next (.ok q) σ =
      .emitGroup ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * j), .noValue⟩ [] k1 ∧
    SyncRest plan C N r tx j k1

/-- **Patched 221 and the finish.** A cursor whose remaining sites are exactly patched 221 cuts
at the arrival; its continuation returns at the odd phase and then finishes. -/
theorem sync_rest (plan : Ops.FillPlan) (C N r tx j : Nat) {q : Cursor} {f : Expr.Frame}
    (hterm : q.terminal = none) (hrest : q.rest = Cursor.syncThreads :: [])
    (hn : SyncCut.threadsOf f.names = .ok 128) (hk : SyncCut.phaseOf f.names = .ok (2 * j)) :
    ∃ k1, q.cutAfter (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion f =
        .ok (.emitGroup ⟨genAgent r tx, SyncCut.half ⟨r, [0]⟩ 128 (2 * j), .noValue⟩ [] k1) ∧
      SyncRest plan C N r tx j k1 := by
  have hag := genWorkerP_agent C N r tx
  obtain ⟨k1, h1c, hk1⟩ := Cursor.syncThreads_round (ss := [])
    (layout := (genArgsP C N r tx).signalRegion) (c := ⟨r, [0]⟩) (g := tx / 32) (t := tx) (m := j)
    hag hterm hrest hn hk
  rw [hag] at h1c
  refine ⟨k1, h1c, fun vs => ?_⟩
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := hk1 vs
  refine ⟨p1, hp1, hc1, ha1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw⟩ := h2 σ1
  have hn1 : Macro.anyNestedList (Cursor.site p1.signals) p1.code = Bool.false := by rw [hc1]; rfl
  refine ⟨k2, ?_, fun ws => ?_⟩
  · unfold progP
    rw [nested_next_eq_lib _ _ _ hn1]
    simp only [Cursor.program, after_lib_of_code_nil hc1, ha1, bind, Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p2, hp2, ht2, -, -, -, hpend2, hterm2, -, -⟩ := hw ws
  have hc2 : p2.code = [] := by simp [Cursor.code, ht2]
  have hr2 : p2.rest = [] := by simp [Cursor.rest, ht2]
  refine ⟨p2, hp2, ht2, hpend2, hterm2, fun σ2 => ?_⟩
  have hn2 : Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.false := by rw [hc2]; rfl
  unfold progP
  rw [nested_next_eq_lib _ _ _ hn2]
  simp [Cursor.program, after_lib_of_code_nil hc2, after_empty' hc2 hpend2, Cursor.cutAfter,
    hterm2, hr2, bind, Except.bind, Except.toOption]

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
      (∀ cell v, MemCut.loadValue cell = .ok v →
        k [some cell] = .ok (ldNext (Cursor.start (withAcq (p.frame σ) r tx) [sync221] []) v)) ∧
      ∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e := by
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
release of the signed D8 row) on the 128-thread block barrier of its CTA; then the return and the
finish (`SyncFinish`). -/
theorem genK24P_tail_skip (plan : Ops.FillPlan) (C N r tx j : Nat) (htx : N ≤ tx) (p : Cursor)
    (ht : p.todo = [acq, if219, sync221]) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none)
    (h1 : p.names.lookup `tx = some (.integer tx))
    (h2 : p.names.lookup `num_ranks = some (.integer N))
    (hn : SyncCut.threadsOf p.names = .ok 128) (hk : SyncCut.phaseOf p.names = .ok (2 * j))
    (σ : DistState) : SyncFinish plan C N r tx j p σ := by
  have hag := genWorkerP_agent C N r tx
  have hc := eval_cond (withAcq (p.frame σ) r tx) (tx := tx) (N := N)
    (by simp [withAcq, Cursor.frame, List.lookup, ne1, h1])
    (by simp [withAcq, Cursor.frame, List.lookup, ne2, h2])
  have hn1 : SyncCut.threadsOf (withAcq (p.frame σ) r tx).names = .ok 128 := by
    simpa [withAcq, Cursor.frame, SyncCut.threadsOf, List.lookup, ne4] using hn
  have hk1 : SyncCut.phaseOf (withAcq (p.frame σ) r tx).names = .ok (2 * j) := by
    simpa [withAcq, Cursor.frame, SyncCut.phaseOf, List.lookup, ne5] using hk
  obtain ⟨k1, h1c, hs⟩ := sync_rest plan C N r tx j (q := Nested.resume p [sync221])
    (f := withAcq (p.frame σ) r tx) hterm (resume_rest_sync p hsig) hn1 hk1
  have hnot : ¬ tx < N := by omega
  have hrun : (Nested.walk (genArgsP C N r tx).worker (genArgsP C N r tx).signalRegion p
      (genLibP plan C N r tx)).run (p.frame σ) = .ok (withAcq (p.frame σ) r tx, [sync221]) := by
    rw [walk_nested_lib _ (tail_code p ht hsig)]
    rw [ht, hsig, hpend, tail_walk]
    simp only [Walk.seq, Walk.cond, Walk.leaf, wb_none, acq_run, bind, Except.bind]
    rw [hc]
    simp [hnot, Nested.check, h1c]
  refine ⟨k1, ?_, hs⟩
  show ((Nested.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [hrun]
  simp [bind, Except.bind, h1c, Except.toOption]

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
(`SyncCut.half` at the even phase `2 j`) on the 128-thread barrier of the thread's CTA, then the
return and the finish (`SyncFinish`). -/
theorem genK24P_wb_sync (plan : Ops.FillPlan) (C N r tx j : Nat) (g : Expr.Frame) {i : Int}
    (hi : -2^31 ≤ i ∧ i < 2^31)
    (h3 : g.names.lookup `barrier_acq = some (.region (acqView r tx)))
    (hn : SyncCut.threadsOf g.names = .ok 128) (hk : SyncCut.phaseOf g.names = .ok (2 * j))
    (σ : DistState) :
    (∃ c, (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).after (genArgsP C N r tx).worker
        σ (genLibP plan C N r tx) =
      .ok {(ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).frame σ with
        memory := σ.putCell (acqView r tx).base c}) ∧
    SyncFinish plan C N r tx j (ldNext (Cursor.start g [sync221] []) (MemCut.literal i)) σ := by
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
  obtain ⟨k1, h1c, hs⟩ := sync_rest plan C N r tx j
    (q := ldNext (Cursor.start g [sync221] []) (MemCut.literal i))
    (f := {(ldNext (Cursor.start g [sync221] []) (MemCut.literal i)).frame σ with
      memory := σ.putCell (acqView r tx).base c}) rfl hrest
    (by simpa [ldNext, Cursor.start, Cursor.frame] using hn)
    (by simpa [ldNext, Cursor.start, Cursor.frame] using hk)
  refine ⟨k1, ?_, hs⟩
  unfold progP
  rw [nested_next_eq_lib _ _ _ hnest]
  simp [Cursor.program, hafter, bind, Except.bind, h1c, Except.toOption]

/-- A load result is the source literal of an int32: an `.int` cell in range, or (#2804 F1c) a
counting-view `.nat` cell below `2^32` read back as the int32 of its 32 bits. -/
theorem loadValue_int32 {cell : VeriTile.Triton.MemCell} {v : Value}
    (h : MemCut.loadValue cell = .ok v) : ∃ i : Int, (-2^31 ≤ i ∧ i < 2^31) ∧ v = MemCut.literal i := by
  unfold MemCut.loadValue at h
  repeat' split at h
  all_goals first
    | (cases h; exact ⟨_, ‹_›, rfl⟩)
    | (cases h; exact ⟨_, ⟨le_trans (by norm_num) (BitVec.le_toInt _),
        lt_of_lt_of_le BitVec.toInt_lt (by norm_num)⟩, rfl⟩)
    | cases h

/-- **Patched 220 to the finish.** At the continuation of a patched-220 load whose cell holds an
int32 (`MemCut.loadValue`), the segment stores the thread's own `barrier_acq[0]` and changes no
binding, then patched 221 and the finish. -/
theorem genK24P_ld_finish (plan : Ops.FillPlan) (C N r tx j : Nat) (q : Cursor) (σ : DistState)
    (hn : SyncCut.threadsOf q.names = .ok 128) (hk : SyncCut.phaseOf q.names = .ok (2 * j))
    (cell : VeriTile.Triton.MemCell) {v : Value} (hv : MemCut.loadValue cell = .ok v)
    (σ' : DistState) :
    (∃ c, (ldNext (Cursor.start (withAcq (q.frame σ) r tx) [sync221] []) v).after
        (genArgsP C N r tx).worker σ' (genLibP plan C N r tx) =
      .ok {(ldNext (Cursor.start (withAcq (q.frame σ) r tx) [sync221] []) v).frame σ' with
        memory := σ'.putCell (acqView r tx).base c}) ∧
    SyncFinish plan C N r tx j (ldNext (Cursor.start (withAcq (q.frame σ) r tx) [sync221] []) v) σ' := by
  obtain ⟨i, hi, rfl⟩ := loadValue_int32 hv
  exact genK24P_wb_sync plan C N r tx j _ hi (by simp [withAcq, Cursor.frame])
    (by simpa [withAcq, Cursor.frame, SyncCut.threadsOf, List.lookup, ne4] using hn)
    (by simpa [withAcq, Cursor.frame, SyncCut.phaseOf, List.lookup, ne5] using hk) σ'

/-! ## `DD:208` chained to patched 219–221 -/

private theorem nb1 : (`tx == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
private theorem nb2 : (`num_ranks == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
private theorem nb3 : (`barrier_signal == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide
private theorem nb4 : (SyncCut.threadsName == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide
private theorem nb5 : (SyncCut.phaseName == BlocksCut.phaseName `barrier_signal) = Bool.false := by
  decide

private theorem nw1 : (`tx == BlocksCut.wordsName `barrier_signal) = Bool.false := by decide
private theorem nw2 : (`num_ranks == BlocksCut.wordsName `barrier_signal) = Bool.false := by decide
private theorem nw3 : (`barrier_signal == BlocksCut.wordsName `barrier_signal) = Bool.false := by
  decide
private theorem nw4 : (SyncCut.threadsName == BlocksCut.wordsName `barrier_signal) = Bool.false := by
  decide
private theorem nw5 : (SyncCut.phaseName == BlocksCut.wordsName `barrier_signal) = Bool.false := by
  decide

private theorem nwc : (BlocksCut.countName `barrier_signal == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwk : (BlocksCut.keyName `barrier_signal == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr1 : (Name.mkSimple "channel_start_offset" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr2 : (Name.mkSimple "channel_end_offset" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr3 : (Name.mkSimple "channel_head_idx" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide
private theorem nwr4 : (Name.mkSimple "channel_tail_idx" == BlocksCut.wordsName `barrier_signal) =
    Bool.false := by decide

/-- UNSIGNED. Words bindings keep the names scoped. -/
theorem scoped_wordsPre {a : Agent} {l : List (Name × Expr.Scalar)} (n : Name) (j : Nat)
    (h : Expr.Scoped a l) : Expr.Scoped a (wordsPre n j ++ l) := by
  induction j with
  | zero => exact h
  | succ j ih => exact scoped_cons_int _ _ ih

/-- At the `DD:208` return cursor: either the patched-220 load (`tx < N`), its write-back and
patched 221, or patched 221 directly (`N ≤ tx`); each ends in the thread's finish. -/
def TailP (plan : Ops.FillPlan) (C N r tx j : Nat) (p4 : Cursor) : Prop :=
  p4.todo = [acq, if219, sync221] ∧ p4.signals = [] ∧
    p4.pending = none ∧ Expr.Scoped (genAgent r tx) p4.names ∧ ∀ σ2,
    (tx < N → ∃ k, (progP plan C N r tx).next (.ok p4) σ2 =
        .emitGroup ⟨genAgent r tx, .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩
          (.atomic .sys .acquire), .noValue⟩ [] k ∧
      (∀ cell v, MemCut.loadValue cell = .ok v →
        k [some cell] = .ok (ldNext (Cursor.start (withAcq (p4.frame σ2) r tx) [sync221] []) v) ∧
        ∀ σ3, SyncFinish plan C N r tx j
          (ldNext (Cursor.start (withAcq (p4.frame σ2) r tx) [sync221] []) v) σ3) ∧
      (∀ cell e, MemCut.loadValue cell = .error e → k [some cell] = .error e)) ∧
    (N ≤ tx → SyncFinish plan C N r tx j p4 σ2)

/-- From a `DD:208` cursor, once the four clears have run (`after` gives the frame `f`)
(restated for #2804 F21): the DL-140 word release alone if `tx < N` (`RelThen`), the release
arrival alone and the return at `2 * (128 * N)` (`ArrRound`), then `TailP` at the return
cursor. -/
def Dd208Tail (plan : Ops.FillPlan) (C N r tx j : Nat) (p2 : Cursor) (σ : DistState) : Prop :=
  RelThen plan C N r tx (ArrRound plan C N r tx (TailP plan C N r tx j)) p2 σ

/-- **`DD:208`, then patched 219–221** (restated for #2804 F21). From a `DD:208` cursor that
binds `tx`, `num_ranks = N`, the block thread count `128`, block-barrier phase `2 j` and no
word release of the round yet, once the four clears have run: the DL-140 word release alone if
`tx < N`, the release arrival alone, the return at `2 * (128 * N)`, and then, at the return
cursor, the patched-220 load of `barrier_signal[tx]` if `tx < N` (its continuation assigns the
loaded value to `barrier_acq[0]`), or else the patched-221 block-barrier arrival, and in both
cases patched 221's return and the finish. The return cursor's bindings are no longer premises:
the round adds only its words and phase bindings (`rendezvous_round_names`). -/
theorem genK24P_dd208_tail (plan : Ops.FillPlan) (C r tx j : Nat) {N : Nat} (hr : r < N)
    (p2 : Cursor) (ht : p2.todo = k24PTail) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hterm : p2.terminal = none)
    (hv : p2.names.lookup `barrier_signal = some (.region (barrierView N r)))
    (hkey : BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N))
    (hph : BlocksCut.phaseOf p2.names `barrier_signal = .ok 2)
    (hw : BlocksCut.wordsOf p2.names `barrier_signal = 0)
    (h1 : p2.names.lookup `tx = some (.integer tx))
    (h2 : p2.names.lookup `num_ranks = some (.integer N))
    (hn : SyncCut.threadsOf p2.names = .ok 128) (hk : SyncCut.phaseOf p2.names = .ok (2 * j))
    (σ : DistState) (f : Expr.Frame)
    (hf : p2.after (genArgsP C N r tx).worker σ (genLibP plan C N r tx) = .ok f)
    (hs : Expr.Scoped (genAgent r tx) p2.names) :
    Dd208Tail plan C N r tx j p2 σ := by
  refine RelThen.mono (fun q σ1 h => ArrRound.mono (fun p4 hp => ?_) h)
    (genK24P_dd208 plan C r tx hr p2 ht hsig hpend hterm hv hkey hc hph hw σ f hf)
  obtain ⟨ht4, hsig4, hpend4, hterm4, hn4⟩ := hp
  have l1 : p4.names.lookup `tx = some (.integer tx) := by
    rw [hn4]; simp [List.lookup, nb1, nw1, lookup_wordsPre nw1, h1]
  have l2 : p4.names.lookup `num_ranks = some (.integer N) := by
    rw [hn4]; simp [List.lookup, nb2, nw2, lookup_wordsPre nw2, h2]
  have l3 : p4.names.lookup `barrier_signal = some (.region (barrierView N r)) := by
    rw [hn4]; simp [List.lookup, nb3, nw3, lookup_wordsPre nw3, hv]
  have l4 : SyncCut.threadsOf p4.names = .ok 128 := by
    rw [hn4]; simpa [SyncCut.threadsOf, List.lookup, nb4, nw4, lookup_wordsPre nw4] using hn
  have l5 : SyncCut.phaseOf p4.names = .ok (2 * j) := by
    rw [hn4]; simpa [SyncCut.phaseOf, List.lookup, nb5, nw5, lookup_wordsPre nw5] using hk
  refine ⟨ht4, hsig4, hpend4, by
      rw [hn4]
      exact scoped_cons_int _ _ (scoped_cons_int _ _ (scoped_cons_int _ _ (scoped_cons_int _ _
        (scoped_wordsPre _ _ hs)))),
    fun σ2 => ⟨fun htx => ?_,
    fun htx => genK24P_tail_skip plan C N r tx j htx p4 ht4 hsig4 hpend4 hterm4 l1 l2 l4 l5 σ2⟩⟩
  obtain ⟨k, e, hk', herr⟩ := genK24P_tail_ld plan C N r tx htx p4 ht4 hsig4 hpend4 hterm4 l1 l2 l3 σ2
  exact ⟨k, e, fun cell v hv => ⟨hk' cell v hv,
    fun σ3 => (genK24P_ld_finish plan C N r tx j p4 σ2 l4 l5 cell hv σ3).2⟩, herr⟩

/-! ## The patched start and `DD:201` on `genK24NLaunch` -/

/-! Name facts for the lookups of the start frame: the launch-fact names, the source names and
the tensor names are pairwise distinct. -/
@[local simp] private theorem sn1 : ((`unused_pid : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn2 : ((`unused_pid : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn3 : ((`unused_pid : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn4 : ((`unused_pid : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn5 : ((`unused_pid : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn6 : ((`unused_pid : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn7 : ((`unused_pid : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn8 : ((`unused_pid : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn9 : ((`unused_pid : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn10 : ((`unused_pid : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn11 : ((`unused_pid : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn12 : ((`unused_pid : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn13 : ((`unused_pid : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn14 : ((`barrier_signal : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn15 : ((`barrier_signal : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn16 : ((`barrier_signal : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn17 : ((`barrier_signal : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn18 : ((`barrier_signal : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn19 : ((`barrier_signal : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn20 : ((`barrier_signal : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn21 : ((`barrier_signal : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn22 : ((`barrier_signal : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn23 : ((`barrier_signal : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn24 : ((`barrier_signal : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn25 : ((`barrier_signal : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn26 : ((`barrier_signal : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn27 : ((`channel_start_offset : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn28 : ((`channel_start_offset : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn29 : ((`channel_start_offset : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn30 : ((`channel_start_offset : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn31 : ((`channel_start_offset : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn32 : ((`channel_start_offset : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn33 : ((`channel_start_offset : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn34 : ((`channel_start_offset : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn35 : ((`channel_start_offset : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn36 : ((`channel_start_offset : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn37 : ((`channel_start_offset : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn38 : ((`channel_start_offset : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn39 : ((`channel_start_offset : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn40 : ((`channel_end_offset : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn41 : ((`channel_end_offset : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn42 : ((`channel_end_offset : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn43 : ((`channel_end_offset : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn44 : ((`channel_end_offset : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn45 : ((`channel_end_offset : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn46 : ((`channel_end_offset : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn47 : ((`channel_end_offset : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn48 : ((`channel_end_offset : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn49 : ((`channel_end_offset : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn50 : ((`channel_end_offset : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn51 : ((`channel_end_offset : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn52 : ((`channel_end_offset : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn53 : ((`channel_head_idx : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn54 : ((`channel_head_idx : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn55 : ((`channel_head_idx : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn56 : ((`channel_head_idx : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn57 : ((`channel_head_idx : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn58 : ((`channel_head_idx : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn59 : ((`channel_head_idx : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn60 : ((`channel_head_idx : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn61 : ((`channel_head_idx : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn62 : ((`channel_head_idx : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn63 : ((`channel_head_idx : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn64 : ((`channel_head_idx : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn65 : ((`channel_head_idx : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn66 : ((`channel_tail_idx : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn67 : ((`channel_tail_idx : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn68 : ((`channel_tail_idx : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn69 : ((`channel_tail_idx : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn70 : ((`channel_tail_idx : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn71 : ((`channel_tail_idx : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn72 : ((`channel_tail_idx : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn73 : ((`channel_tail_idx : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn74 : ((`channel_tail_idx : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn75 : ((`channel_tail_idx : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn76 : ((`channel_tail_idx : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn77 : ((`channel_tail_idx : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn78 : ((`channel_tail_idx : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn79 : ((`num_ranks : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn80 : ((`num_ranks : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn81 : ((`num_ranks : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn82 : ((`num_ranks : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn83 : ((`num_ranks : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn84 : ((`num_ranks : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn85 : ((`num_ranks : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn86 : ((`num_ranks : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn87 : ((`num_ranks : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn88 : ((`num_ranks : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn89 : ((`num_ranks : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn90 : ((`num_ranks : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn91 : ((`num_ranks : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn92 : ((SyncCut.threadsName : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn93 : ((SyncCut.threadsName : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn94 : ((SyncCut.threadsName : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn95 : ((SyncCut.threadsName : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn96 : ((SyncCut.threadsName : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn97 : ((SyncCut.threadsName : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn98 : ((SyncCut.threadsName : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn99 : ((SyncCut.threadsName : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn100 : ((SyncCut.threadsName : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn101 : ((SyncCut.threadsName : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn102 : ((SyncCut.threadsName : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn103 : ((SyncCut.threadsName : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn104 : ((SyncCut.threadsName : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn105 : ((BlocksCut.keyName `barrier_signal : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn106 : ((BlocksCut.keyName `barrier_signal : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn107 : ((BlocksCut.keyName `barrier_signal : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn108 : ((BlocksCut.keyName `barrier_signal : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn109 : ((BlocksCut.keyName `barrier_signal : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn110 : ((BlocksCut.keyName `barrier_signal : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn111 : ((BlocksCut.keyName `barrier_signal : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn112 : ((BlocksCut.keyName `barrier_signal : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn113 : ((BlocksCut.keyName `barrier_signal : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn114 : ((BlocksCut.keyName `barrier_signal : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn115 : ((BlocksCut.keyName `barrier_signal : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn116 : ((BlocksCut.keyName `barrier_signal : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn117 : ((BlocksCut.keyName `barrier_signal : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn118 : ((BlocksCut.countName `barrier_signal : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn119 : ((BlocksCut.countName `barrier_signal : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn120 : ((BlocksCut.countName `barrier_signal : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn121 : ((BlocksCut.countName `barrier_signal : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn122 : ((BlocksCut.countName `barrier_signal : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn123 : ((BlocksCut.countName `barrier_signal : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn124 : ((BlocksCut.countName `barrier_signal : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn125 : ((BlocksCut.countName `barrier_signal : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn126 : ((BlocksCut.countName `barrier_signal : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn127 : ((BlocksCut.countName `barrier_signal : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn128 : ((BlocksCut.countName `barrier_signal : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn129 : ((BlocksCut.countName `barrier_signal : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn130 : ((BlocksCut.countName `barrier_signal : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn131 : ((`tx : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn132 : ((`tx : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn133 : ((`tx : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn134 : ((`tx : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn135 : ((`tx : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn136 : ((`tx : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn137 : ((`tx : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn138 : ((`tx : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn139 : ((`tx : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn140 : ((`tx : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn141 : ((`tx : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn142 : ((`tx : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn143 : ((`tx : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn144 : ((BlocksCut.phaseName `barrier_signal : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn145 : ((BlocksCut.phaseName `barrier_signal : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn146 : ((BlocksCut.phaseName `barrier_signal : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn147 : ((BlocksCut.phaseName `barrier_signal : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn148 : ((BlocksCut.phaseName `barrier_signal : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn149 : ((BlocksCut.phaseName `barrier_signal : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn150 : ((BlocksCut.phaseName `barrier_signal : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn151 : ((BlocksCut.phaseName `barrier_signal : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn152 : ((BlocksCut.phaseName `barrier_signal : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn153 : ((BlocksCut.phaseName `barrier_signal : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn154 : ((BlocksCut.phaseName `barrier_signal : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn155 : ((BlocksCut.phaseName `barrier_signal : Name) == SyncCut.phaseName) = Bool.false := by decide
@[local simp] private theorem sn156 : ((BlocksCut.phaseName `barrier_signal : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn157 : ((SyncCut.phaseName : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn158 : ((SyncCut.phaseName : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn159 : ((SyncCut.phaseName : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn160 : ((SyncCut.phaseName : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn161 : ((SyncCut.phaseName : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn162 : ((SyncCut.phaseName : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn163 : ((SyncCut.phaseName : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn164 : ((SyncCut.phaseName : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn165 : ((SyncCut.phaseName : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn166 : ((SyncCut.phaseName : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn167 : ((SyncCut.phaseName : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn168 : ((SyncCut.phaseName : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn169 : ((SyncCut.phaseName : Name) == `barrier_acq) = Bool.false := by decide
@[local simp] private theorem sn170 : ((`barrier_acq : Name) == `unused_pid) = Bool.false := by decide
@[local simp] private theorem sn171 : ((`barrier_acq : Name) == `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn172 : ((`barrier_acq : Name) == `channel_start_offset) = Bool.false := by decide
@[local simp] private theorem sn173 : ((`barrier_acq : Name) == `channel_end_offset) = Bool.false := by decide
@[local simp] private theorem sn174 : ((`barrier_acq : Name) == `channel_head_idx) = Bool.false := by decide
@[local simp] private theorem sn175 : ((`barrier_acq : Name) == `channel_tail_idx) = Bool.false := by decide
@[local simp] private theorem sn176 : ((`barrier_acq : Name) == `num_ranks) = Bool.false := by decide
@[local simp] private theorem sn177 : ((`barrier_acq : Name) == SyncCut.threadsName) = Bool.false := by decide
@[local simp] private theorem sn178 : ((`barrier_acq : Name) == BlocksCut.keyName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn179 : ((`barrier_acq : Name) == BlocksCut.countName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn180 : ((`barrier_acq : Name) == `tx) = Bool.false := by decide
@[local simp] private theorem sn181 : ((`barrier_acq : Name) == BlocksCut.phaseName `barrier_signal) = Bool.false := by decide
@[local simp] private theorem sn182 : ((`barrier_acq : Name) == SyncCut.phaseName) = Bool.false := by decide


/-- Patched 209 after `lowerScaleQueries`: thread `tx` binds its own index. -/
def tidL (tx : Nat) : Statement := .assign (.variable `tx) (.integer tx)

/-- The start body of thread `tx`: `genBodyP` with patched 209 lowered. -/
def genBodyLP (N tx : Nat) : List Statement :=
  numRanksFact N :: SyncCut.declareThreads 128 :: (BlocksCut.declare `barrier_signal 0 (128 * N) ++
    tidL tx :: Cursor.rendezvousCall Bool.false `barrier_signal :: k24PTail)

/-- The hoisted allocation leaves the launch arguments valid. -/
theorem genArgsP_valid {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) :
    (genArgsP C N r tx).valid = Bool.true :=
  genArgs_valid hr hN htx

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- **The patched start.** Every thread starts on the launch frame of its rank and the body with
patched 209 lowered to `tx = <its index>`. -/
theorem genK24P_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128)
    (hσ : σ₀.numRanks = N) :
    (genK24NLaunch plan env σ₀ C N).start (genAgent r tx) =
      some (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) := by
  have ha := (genArgsP_agent C N r tx).symm
  simp only [genK24NLaunch, Nested.threadLaunch, genK24P_uniform N]
  simp only [Scale.threadLaunchAt, threadLaunch, genThreadsP, genAgent, hr, htx, and_self,
    true_and, if_true, Option.map_some, Option.some.injEq]
  split
  swap
  · rename_i h; exact absurd ha h
  have hv := genArgsP_valid (C := C) hr hN htx
  have h32 : tx < int32Limit := by unfold int32Limit; omega
  simp only [ScaleArgs.initialCursor, ScaleArgs.toExecFrame, hv]
  simp only [Bool.not_true, Bool.false_eq_true, if_false, genArgsP, genArgs, hσ, bne_self_eq_false]
  simp [genBodyP, genBodyLP, k24PCode, k24PTail, tid, tidL, acq, if219, ld220, sync221, numRanksFact,
    SyncCut.declareThreads, k24Clears, clearCall, Cursor.rendezvousCall, BlocksCut.declare,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesArgs,
    lowerScaleQueriesIndices, evalQueryNat, isScaleScalarQuery,
    checkedNat, h32, bind, Except.bind, pure, Except.pure, frame0, htx]

/-- The frame after the launch facts and patched 209. -/
def frame1P (C N r tx : Nat) (σ : DistState) : Expr.Frame :=
  {frame0 C N r σ with
    names := (`tx, .integer (tx : Int)) ::
      (BlocksCut.countName `barrier_signal, .integer ((128 * N : Nat) : Int)) ::
      (BlocksCut.keyName `barrier_signal, .integer ((0 : Nat) : Int)) ::
      (SyncCut.threadsName, .integer ((128 : Nat) : Int)) ::
      (`num_ranks, .integer (N : Int)) :: (frame0 C N r σ).names}

/-- UNSIGNED. The frame after the launch facts binds only global tensors. -/
theorem scoped_frame1P (C N r tx : Nat) (σ : DistState) :
    Expr.Scoped (genAgent r tx) (frame1P C N r tx σ).names := by
  exact scoped_cons_int _ _ <| scoped_cons_int _ _ <| scoped_cons_int _ _ <| scoped_cons_int _ _ <|
    scoped_cons_int _ _ (scoped_frame0 C N r tx σ)

open private assign from VeriTile.TileLang.DSL.Expr in
/-- The local prefix of the start cursor runs as five scalar bindings. -/
theorem genK24P_declare_after (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat} (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) (σ σ' : DistState) :
    (Cursor.start (frame0 C N r σ') (genBodyLP N tx) []).after (genArgsP C N r tx).worker σ
        (genLibP plan C N r tx) = .ok (frame1P C N r tx σ) := by
  have hl : (Cursor.start (frame0 C N r σ') (genBodyLP N tx) []).localPrefix =
      .ok (numRanksFact N :: SyncCut.declareThreads 128 ::
        (BlocksCut.declare `barrier_signal 0 (128 * N) ++ [tidL tx])) := rfl
  have hc' : 128 * N < 2147483648 := by omega
  have hN' : N < 2147483648 := by omega
  have ht' : tx < 2147483648 := by omega
  simp only [Cursor.after, Cursor.effect, hl]
  simp +decide [Cursor.start, LocalWord.writeback, BlocksCut.declare,
    numRanksFact, SyncCut.declareThreads, tidL, Exec.stmtsFx, Exec.stmtFx, Exec.stepFx, Fx.seq,
    Fx.ok, Expr.step, Expr.eval, assign, Cursor.frame, frame0, frame1P, tensors, bind, Except.bind,
    pure, Except.pure, List.lookup, hc', hN', ht']

/-- **`DD:201` from the patched start.** After the launch facts and patched 209, every thread
issues the plain arrival on the rendezvous counter of key `0` and the plain return at `128 * N`
arrivals (no hand counterpart: the hand model stutters here), and continues at the four clears and
`DD:208` with every cursor premise of `genK24P_dd208_tail` (`j = 0`). -/
theorem genK24P_dd201 (plan : Ops.FillPlan) (C r tx : Nat) {N : Nat} (hr : r < N) (htx : tx < 128)
    (hcount : 128 * N < 2 ^ 31) (σ σ' : DistState) :
    ∃ k1, (progP plan C N r tx).next (.ok (Cursor.start (frame0 C N r σ') (genBodyLP N tx) [])) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧
      (∀ σ, p1.after (genArgsP C N r tx).worker σ = .ok (p1.frame σ)) ∧ ∀ σ1, ∃ k2, (progP plan C N r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩
          [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = k24PTail ∧ p2.signals = [] ∧ p2.pending = none ∧
        p2.terminal = none ∧
        p2.names.lookup `barrier_signal = some (.region (barrierView N r)) ∧
        BlocksCut.natOf p2.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0 ∧
        BlocksCut.countOf p2.names `barrier_signal = .ok (128 * N) ∧
        BlocksCut.phaseOf p2.names `barrier_signal = .ok 2 ∧
        BlocksCut.wordsOf p2.names `barrier_signal = 0 ∧
        p2.names.lookup `tx = some (.integer tx) ∧ p2.names.lookup `num_ranks = some (.integer N) ∧
        SyncCut.threadsOf p2.names = .ok 128 ∧ SyncCut.phaseOf p2.names = .ok (2 * 0) ∧
        (∀ region ∈ ["channel_start_offset", "channel_end_offset", "channel_head_idx",
          "channel_tail_idx"],
          p2.names.lookup (Name.mkSimple region) = some (.region (ctrlView C N r region))) ∧
        Expr.Scoped (genAgent r tx) p2.names := by
  have hN0 : 0 < N := by omega
  have hag := genWorkerP_agent C N r tx
  have hf1 := genK24P_declare_after plan C r tx htx hcount σ σ'
  have h128 : ((128 : Int) * N).toNat = 128 * N := by omega
  obtain ⟨k1, h1, hk⟩ := rendezvous_round_names (m := 0) (release := Bool.false)
    (ds := if tx < N then [tx] else []) (ctx := (genArgsP C N r tx).worker)
    (layout := (genArgsP C N r tx).signalRegion)
    (p := Cursor.start (frame0 C N r σ') (genBodyLP N tx) [])
    (f := frame1P C N r tx σ) (ss := k24PTail) (view := barrierView N r) (extent := N)
    (stride := 1) (key := 0) (count := 128 * N) rfl rfl
    (by simp +decide [frame1P, frame0, tensors, List.lookup]) rfl rfl rfl
    (by rw [hag]; rfl) (by rw [hag]; exact hr)
    (by simp +decide [BlocksCut.natOf, frame1P, List.lookup])
    (by simp +decide [BlocksCut.countOf, BlocksCut.natOf, frame1P, hN0, h128,
      List.lookup, bind, Except.bind, pure, Except.pure])
    (by simp +decide [BlocksCut.phaseOf, frame1P, frame0, tensors,
      List.lookup])
    (by unfold BlocksCut.wordsOf; first | rfl | decide)
    (by rw [hag]; rfl)
  have hcode : Macro.anyNestedList (Cursor.site [])
      (Cursor.start (frame0 C N r σ') (genBodyLP N tx) []).code = Bool.false := rfl
  refine ⟨k1, ?_, fun vs => ?_⟩
  · unfold progP
    rw [nested_next_eq_lib _ _ _ hcode]
    simp only [Cursor.program, hf1, bind, Except.bind, h1, hag]
    simp [Except.toOption, BlocksCut.arrivalMode]
  obtain ⟨p1, hp1, hc1, ha1, h2⟩ := hk vs
  refine ⟨p1, hp1, hc1, ha1, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hw⟩ := h2 σ1
  have hn1 : Macro.anyNestedList (Cursor.site p1.signals) p1.code = Bool.false := by rw [hc1]; rfl
  refine ⟨k2, ?_, fun ws => ?_⟩
  · unfold progP
    rw [nested_next_eq_lib _ _ _ hn1]
    simp only [Cursor.program, after_lib_of_code_nil hc1, ha1, bind, Except.bind, hk2, hag]
    simp [Except.toOption]
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hn⟩ := hw ws
  refine ⟨p2, hp2, ht, hsig, hpend, hterm, ?_⟩
  rw [hn]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    scoped_cons_int _ _ (scoped_cons_int _ _ (scoped_cons_int _ _ (scoped_cons_int _ _
      (scoped_frame1P C N r tx σ))))⟩
  all_goals simp +decide [frame1P, frame0, tensors, List.lookup, BlocksCut.natOf, wordsPre, nw1, nw2,
    nw3, nwc, nwk, nwr1, nwr2, nwr3, nwr4,
    BlocksCut.countOf, BlocksCut.phaseOf, BlocksCut.wordsOf, SyncCut.threadsOf, SyncCut.phaseOf,
    hN0, h128, bind,
    Except.bind, pure, Except.pure]

/-- **The thread from the launch start to its finish.** On `genK24NLaunch`, thread `tx < 128` of
rank `r < N` starts at the lowered body, issues `DD:201` (arrival, return), and from the return
cursor, once the four clears have run, runs `Dd208Tail` at block-barrier phase `0`: `DD:208`,
patched 219–221, and the finish. Only the clears' run (`after = .ok f`, the DL-130 fill premise)
stays a premise. -/
theorem genK24P_thread_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {C N r tx : Nat} (hr : r < N) (hN : N < int32Limit) (htx : tx < 128) (hσ : σ₀.numRanks = N)
    (hcount : 128 * N < 2 ^ 31) :
    (genK24NLaunch plan env σ₀ C N).start (genAgent r tx) =
        some (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) ∧
    (genK24NLaunch plan env σ₀ C N).program (genAgent r tx) = progP plan C N r tx ∧
    ∀ σ, ∃ k1, (progP plan C N r tx).next (.ok (Cursor.start (frame0 C N r σ₀) (genBodyLP N tx) [])) σ =
      .emitGroup ⟨genAgent r tx, .bump ⟨BlocksCut.counter 0, .add, 1, .plain⟩, .noValue⟩ [] k1 ∧
    ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ1, ∃ k2, (progP plan C N r tx).next (.ok p1) σ1 =
        .emitGroup ⟨genAgent r tx, .wait (BlocksCut.counter 0) .ge (128 * N) .plain, .noValue⟩
          [] k2 ∧
      ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ ∀ σ2 f,
        p2.after (genArgsP C N r tx).worker σ2 (genLibP plan C N r tx) = .ok f →
        Dd208Tail plan C N r tx 0 p2 σ2 := by
  refine ⟨genK24P_start plan env hr hN htx hσ, genK24P_program plan env σ₀ hr htx, fun σ => ?_⟩
  obtain ⟨k1, e1, h1⟩ := genK24P_dd201 plan C r tx hr htx hcount σ σ₀
  refine ⟨k1, e1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 vs
  refine ⟨p1, hp1, fun σ1 => ?_⟩
  obtain ⟨k2, e2, h3⟩ := h2 σ1
  refine ⟨k2, e2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht, hsig, hpend, hterm, hv, hkey, hc, hph, hw, l1, l2, l3, l4, -, hsc⟩ := h3 ws
  exact ⟨p2, hp2, fun σ2 f hf =>
    genK24P_dd208_tail plan C r tx 0 hr p2 ht hsig hpend hterm hv hkey hc hph hw l1 l2 l3 l4 σ2 f hf
      hsc⟩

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

/-! ## The extra cells are read by no event; the frame obstacle -/

/-- Event `e` reads cell `p` (an access whose kind reads, `Event.accesses`). -/
def ReadsCell (e : Event) (p : Addr) : Prop :=
  ∃ kind mode, (kind, p, mode) ∈ e.accesses ∧ kind.reads = Bool.true

/-- The extra cells of `genK24P_extra_cell`: cell `[c, s]` with `1 ≤ c` of a control tensor, which
the generated clears zero and the hand model does not have. -/
def ExtraCell (C N : Nat) (p : Addr) : Prop :=
  ∃ r slot c s, 1 ≤ c ∧ c < C ∧ s < N ∧ p = (ctrlView C N r (slotRegion slot)).addrAt [c, s]

theorem extraCell_eq {C N : Nat} {p : Addr} (hp : ExtraCell C N p) :
    ∃ r slot, p.space = .global r ∧ p.region = ⟨slotRegion slot⟩ ∧ N ≤ p.offset := by
  obtain ⟨r, slot, c, s, hc, -, -, rfl⟩ := hp
  rw [genK24P_ctrl_addrAt]
  exact ⟨r, slot, rfl, rfl, by simp only; nlinarith⟩

/-- **The hand side.** No event of the hand K24 launch, at any program state of any agent and
in any state, reads an extra cell: the hand stores (`zeroCtrl`) do not read, the barrier is a
rendezvous counter, and the peer probe (absent from `repairedK24Launch`'s reachable states)
reads `startOff`, at an offset below `N`. -/
theorem hand_reads_no_extra {C N : Nat} (a : Agent) (pc : K24PC) (σ : DistState) {h : Emission}
    {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → K24PC}
    (hnx : ((repairedK24Launch N repairedNotifyVariant).program a).next pc σ = .emitGroup h t k)
    {p : Addr} (hp : ExtraCell C N p) : ∀ e ∈ h :: t, ¬ ReadsCell e.event p := by
  obtain ⟨-, -, -, -, hoff⟩ := extraCell_eq hp
  simp only [k24Launch] at hnx
  cases hr : notifyRank? N a with
  | none => simp [hr] at hnx
  | some r =>
    simp only [hr] at hnx
    cases pc with
    | done => simp [k24Next] at hnx
    | zeroCtrl s slot =>
      simp only [k24Next] at hnx; cases hnx
      simp only [ReadsCell, Event.accesses, List.mem_cons, List.not_mem_nil,
        or_false, forall_eq]
      rintro ⟨kind, mode, hm, hrd⟩
      simp only [Prod.mk.injEq] at hm
      obtain ⟨rfl, -, -⟩ := hm
      exact absurd hrd (by decide)
    | barrierArrive =>
      simp only [k24Next] at hnx; cases hnx
      simp [ReadsCell, Event.accesses, Bump.accesses, notifyBarrierCounter]
    | barrierWait =>
      simp only [k24Next] at hnx; cases hnx
      simp [ReadsCell, Event.accesses, notifyBarrierCounter]
    | peerProbe =>
      simp only [k24Next] at hnx; cases hnx
      intro e he ⟨kind, mode, hm, _⟩
      simp only [List.mem_singleton] at he
      subst he
      simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨-, rfl, -⟩ := hm
      have := r.isLt
      simp [startOff] at hoff
      omega

/-- The events `genK24P_thread_run` lists for one generated thread: the rendezvous arrivals and
returns of `DD:201` and `DD:208`, the DL-140 word releases, the patched-220 load and the
patched-221 halves. -/
def GenK24PEvent (N : Nat) (e : Event) : Prop :=
  (∃ m, e = .bump ⟨BlocksCut.counter 0, .add, 1, m⟩) ∨
  (∃ n, e = .wait (BlocksCut.counter 0) .ge n .plain) ∨
  (∃ r d, e = BlocksCut.wordRelease (barrierView N r).base 1 r d) ∨
  (∃ r tx, e = .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire)) ∨
  (∃ c k, e = SyncCut.half c 128 k)

/-- **The generated side.** None of the generated thread's events reads (or touches) an extra
cell: they act on the rendezvous counter, on `barrier_signal` words and on the block-barrier
phase object. The clears that zero the extra cells are segment code, not events. -/
theorem gen_reads_no_extra {C N : Nat} {e : Event} (he : GenK24PEvent N e) {p : Addr}
    (hp : ExtraCell C N p) : ¬ ReadsCell e p := by
  obtain ⟨-, slot, -, hreg, -⟩ := extraCell_eq hp
  rintro ⟨kind, mode, hm, -⟩
  rcases he with ⟨m, rfl⟩ | ⟨n, rfl⟩ | ⟨r, d, rfl⟩ | ⟨r, tx, rfl⟩ | ⟨c, k, rfl⟩
  · simp [Event.accesses, Bump.accesses, BlocksCut.counter] at hm
  · simp [Event.accesses, BlocksCut.counter] at hm
  · simp only [BlocksCut.wordRelease, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    fin_cases slot <;> simp [slotRegion, BlocksCut.wordOn, barrierView] at hreg
  · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    fin_cases slot <;> simp [slotRegion] at hreg
  · unfold SyncCut.half at hm
    split at hm <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject] at hm

/-- **The obstacle to the frame modulo the extra cells.** At `DD:208` thread `t` of rank `r`
releases (DL-140) the word `barrier_signal[r]` of rank `t` with an adding bump, which writes that
memory cell (the bump of a word counter stores `old + 1`, `Dist.Exec`). The cell is neither a hand
control word nor an extra cell, so `repairedK24_frame`, which keeps every cell outside
`IsChannelCtrlAddr` unchanged, does not transfer modulo the extra cells, at any `C` (also
`C = 1`). Patched 220's write-back also writes `barrier_acq[0]` (`wb_run`), a thread-local
cell of the same kind. -/
theorem genK24P_word_outside_frame (C N r t : Nat) :
    (∃ kind mode, (kind, (⟨.global t, ⟨"barrier_signal"⟩, r⟩ : Addr), mode) ∈
        (BlocksCut.wordRelease (barrierView N r).base 1 r t).accesses ∧ kind.writes = Bool.true) ∧
      ¬ IsChannelCtrlAddr N ⟨.global t, ⟨"barrier_signal"⟩, r⟩ ∧
      ¬ ExtraCell C N ⟨.global t, ⟨"barrier_signal"⟩, r⟩ := by
  refine ⟨?_, ?_, ?_⟩
  · simp [BlocksCut.wordRelease, Event.accesses, Bump.accesses, BlocksCut.wordOn, barrierView]
    decide
  · rintro ⟨s, d, sl, h⟩
    fin_cases sl <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr] at h
  · intro hp
    obtain ⟨-, slot, -, hreg, -⟩ := extraCell_eq hp
    fin_cases slot <;> simp [slotRegion] at hreg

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
#axiomsClean lookup_wordsPre
#axiomsClean RelThen.mono
#axiomsClean ArrRound.mono
#axiomsClean scoped_wordsPre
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
#print axioms lookup_wordsPre
#print axioms RelThen.mono
#print axioms ArrRound.mono
#print axioms scoped_wordsPre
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
#axiomsClean sync_rest
#axiomsClean loadValue_int32
#axiomsClean genK24P_ld_finish
#axiomsClean genArgsP_valid
#axiomsClean genK24P_start
#axiomsClean genK24P_declare_after
#axiomsClean genK24P_dd201
#axiomsClean genK24P_thread_run
#print axioms sync_rest
#print axioms loadValue_int32
#print axioms genK24P_ld_finish
#print axioms genArgsP_valid
#print axioms genK24P_start
#print axioms genK24P_declare_after
#print axioms genK24P_dd201
#print axioms genK24P_thread_run
#axiomsClean extraCell_eq
#axiomsClean hand_reads_no_extra
#axiomsClean gen_reads_no_extra
#axiomsClean genK24P_word_outside_frame
#print axioms extraCell_eq
#print axioms hand_reads_no_extra
#print axioms gen_reads_no_extra
#print axioms genK24P_word_outside_frame

#axiomsClean scoped_frame0
#axiomsClean scoped_cons_int
#axiomsClean scoped_acq
#axiomsClean scoped_frame1P
#print axioms scoped_frame0
#print axioms scoped_cons_int
#print axioms scoped_acq
#print axioms scoped_frame1P

end VeriTile.Bench.DeepEP.GeneratedK24Patched
