import VeriTile.TileLang
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.Dist.Judgment
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatch

/-! #2804 F4. The `T.sync_blocks` / `T.barrier_blocks` cut arm of the TileScale cursor on
DeepEP sites.

- **Positive, K24 `DD:201` and `DD:208`.** The body of `cached_notify_dispatch_main` at
  TileScale `9ba8a605`, as quoted in `References.CachedNotifyDispatch`. On rank 1 of 4, the
  CTA cursor cuts at `DD:201` `T.sync_blocks(barrier_signal)` with an empty prefix, issues
  the plain arrival on `.rendezvous 2` and returns at threshold 4, then continues with the
  four clears and `DD:208`. At `DD:208` `T.barrier_blocks(barrier_signal)`, from phase 2, it
  issues the system-scope release arrival alone, then the four word releases into
  `barrier_signal[1]` of ranks 0 to 3 (DL-140), each as its own group (#2804 F21), and returns
  at threshold 8: the key is shared, so the hand threshold `1 * N` becomes `2 * N`.
- **#2804 F21, groups.** Every group of the arm on the K24 sites is a `CASGroup`
  (`k24_groups_casGroup`); the F4 shape, the arrival with the four words in one group, is not
  (`f4_shape_not_casGroup`); a genuine CAS pair of the signed `atomic_cas` row on a
  `barrier_signal` word stays one group and is a `CASGroup` (`cas_pair_one_group`).
- **K23 thresholds.** `DD:61`, `DD:70`, `DD:99` return at `N`, `2 N`, `3 N`.
- **Thread agent.** Thread 2 of the same CTA arrives alone, then releases into
  `barrier_signal[1]` of rank 2 only, in a group of its own.
- **Word edge.** The patched K24 load `T.ld(barrier_signal[tx], barrier_acq, sem="acquire",
  scope="sys")` (patched 220) of thread 1 on rank 2 has a `SyncEdge` from that release.
- **Refusals.** An unbound tensor, a cursor without the launch key, and a warp-group agent
  are refused. -/

namespace VeriTile.Tests.TileLangScaleBlocksCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

def k24Body : List Statement :=
  match VeriTile.Bench.References.CachedNotifyDispatch.program.definition with
  | .factory _ _ ⟨_, _, [.kernel _ _ body]⟩ _ => body
  | _ => []

/-- `DD:201` heads the body and `DD:208` ends it. -/
theorem k24Body_shape :
    k24Body.head? = some (Cursor.rendezvousCall Bool.false `barrier_signal) ∧
      k24Body.getLast? = some (Cursor.rendezvousCall Bool.true `barrier_signal) ∧
      k24Body.length = 6 := by
  refine ⟨rfl, rfl, rfl⟩

private def cta : Cta := ⟨1, [0]⟩

/-- A CTA worker on rank 1. -/
def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    none⟩

/-- Thread 2 of the same CTA. -/
def threadCtx : Worker := {ctx with thread := some (0, 2)}

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

/-- `barrier_signal: T.Tensor((num_ranks,), "int32")` on rank 1, with `num_ranks = 4`. -/
def barrier : Expr.Region := ⟨⟨.global 1, "barrier_signal", 0⟩, [⟨4, 1⟩], .int, Bool.false⟩

/-- The launch binds the tensor, key 0 and 4 arrivals per epoch (one CTA per rank). -/
def names (phase : Nat) : List (Name × Expr.Scalar) :=
  [(BlocksCut.phaseName `barrier_signal, .integer phase), (`barrier_signal, .region barrier),
   (BlocksCut.keyName `barrier_signal, .integer 0), (BlocksCut.countName `barrier_signal, .integer 4)]

def input (phase : Nat) : Expr.Frame :=
  { memory := .single default, names := names phase, fixed := [], floats := none }

/-- **K24 `DD:201`.** The plain arrival, an empty segment, the return at 4, then the clears and
`DD:208`. -/
theorem dd201_round :
    ∃ k1, (Cursor.start (input 0) k24Body).cutAfter ctx layout (input 0) = .ok (.emitGroup
        ⟨.cta cta, .bump ⟨.rendezvous 2, .add, 1, .plain⟩, .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
          ⟨.cta cta, .wait (.rendezvous 2) .ge 4 .plain, .noValue⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = k24Body.tail ∧
          BlocksCut.phaseOf p2.names `barrier_signal = .ok 2 := by
  obtain ⟨k1, h1, hk⟩ := Cursor.rendezvous_round (m := 0) (release := Bool.false) (ds := [0, 1, 2, 3])
    (ctx := ctx) (layout := layout) (p := Cursor.start (input 0) k24Body) (f := input 0)
    (ss := k24Body.tail) rfl rfl rfl rfl rfl rfl rfl (by decide) rfl rfl rfl rfl
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := hk vs
  refine ⟨p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, hw⟩ := h2 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht, -, -, -, -, -, -, -, -, hph⟩ := hw ws
  exact ⟨p2, hp2, ht, hph⟩

/-- The four word releases of rank 1 at `DD:208`. -/
def dd208Words : List Emission :=
  [0, 1, 2, 3].map fun d => ⟨.cta cta, .bump ⟨.word ⟨.global d, "barrier_signal", 1⟩, .add, 1,
    .atomic .sys .release⟩, .noValue⟩

/-- **K24 `DD:208`, shared key.** After `DD:201` (phase 2), the clears are the local prefix;
the cut issues the release arrival alone, then each of the four word releases as its own group
(#2804 F21), then returns at `2 * 4`. -/
theorem dd208_round :
    ∃ k1, (Cursor.start (input 2) k24Body.tail).cutAfter ctx layout (input 2) = .ok (.emitGroup
        ⟨.cta cta, .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩, .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ Cursor.Singles ctx layout dd208Words p1 fun p' =>
        ∀ σ, ∃ k2, p'.cutAfter ctx layout (p'.frame σ) = .ok (.emitGroup
          ⟨.cta cta, .wait (.rendezvous 2) .ge 8 .plain, .noValue⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = [] := by
  obtain ⟨k1, h1, hk⟩ := Cursor.rendezvous_round (m := 1) (release := Bool.true) (ds := [0, 1, 2, 3])
    (ctx := ctx) (layout := layout) (p := Cursor.start (input 2) k24Body.tail) (f := input 2)
    (ss := []) rfl rfl rfl rfl rfl rfl rfl (by decide) rfl rfl rfl rfl
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := hk vs
  refine ⟨p1, hp1, Cursor.Singles.mono (fun p' hp' σ => ?_) h2⟩
  obtain ⟨k2, hk2, hw⟩ := hp' σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht, -⟩ := hw ws
  exact ⟨p2, hp2, ht⟩

/-- **#2804 F21, K24.** Every group the arm emits at the K24 sites `DD:201` and `DD:208`, for
every cursor, agent and phase, is a `CASGroup`. -/
theorem k24_groups_casGroup (q : Cursor) (a : Agent) (release : Bool) {hd : Emission}
    {t : List Emission} {k} (h : q.resolveCut (Cursor.rendezvousCall release `barrier_signal) a
      layout = .ok (.emitGroup hd t k)) : CASGroup hd t :=
  .inl ((Cursor.resolveCut_rendezvous_singleton q a release _ layout).1 h)

/-- **Negative (F4 shape).** The arrival with the four word releases as one group, the shape of
the F4 arm, is not a `CASGroup`. -/
theorem f4_shape_not_casGroup :
    ¬ CASGroup ⟨.cta cta, .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩, .noValue⟩
      dd208Words := by
  rintro (h | ⟨_, _, _, _, _, _, _, he, -⟩)
  · cases h
  · injection he with _ he
    cases he

/-- Word `barrier_signal[1]` of rank 2. -/
def word : Addr := ⟨.global 2, "barrier_signal", 1⟩

/-- **A genuine CAS pair stays one group.** The signed `atomic_cas` row on word
`barrier_signal[1]` of rank 2, at every order, is one two-event group, and it is a
`CASGroup`. -/
theorem cas_pair_one_group (order : MemOrder) :
    ∃ head e, Primitive.Rows.LanguageExtra.atomic_cas.instantiate
        {BlocksCut.args (.cta cta) word 0 4 0 with cuda := .atomic .sys order, casReplacement := some 1} =
        some (.group head [e]) ∧
      CASGroup ⟨.cta cta, head, .noValue⟩ [⟨.cta cta, e, .noValue⟩] := by
  cases order <;> exact ⟨_, _, rfl, Or.inr ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl⟩⟩

/-- The clears of `DD:203`–`DD:206` are local code of the `DD:208` cursor. -/
theorem dd208_prefix : (Cursor.start (input 2) k24Body.tail).code = k24Body.tail.dropLast := by
  rfl

/-- **K23 `DD:61`, `DD:70`, `DD:99`.** One `T.sync_blocks` and two `T.barrier_blocks` on
`barrier_signal`, key 0: returns at `N`, `2 N`, `3 N`. -/
theorem k23_thresholds (N : Nat) :
    BlocksCut.half Bool.false 0 N 1 = .wait (.rendezvous 2) .ge N .plain ∧
      BlocksCut.half Bool.true 0 N 3 = .wait (.rendezvous 2) .ge (2 * N) .plain ∧
      BlocksCut.half Bool.true 0 N 5 = .wait (.rendezvous 2) .ge (3 * N) .plain := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [BlocksCut.half, BlocksCut.counter]

/-- **Thread agent.** Thread 2 arrives alone, then releases into `barrier_signal[1]` of rank 2
only, in a group of its own. -/
theorem thread_arrival :
    let q := Cursor.start (input 2) k24Body.tail
    let s := Cursor.rendezvousCall Bool.true `barrier_signal
    let q1 := (q.rendezvousNext s `barrier_signal 2).withWords `barrier_signal 0
    q.resolveRendezvous s (.thread cta 0 2) Bool.true `barrier_signal =
        .ok (.emitGroup ⟨.thread cta 0 2, .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩,
          .noValue⟩ [] fun _ => .ok q1) ∧
      q1.resolveRendezvous s (.thread cta 0 2) Bool.true `barrier_signal =
        .ok (.emitGroup ⟨.thread cta 0 2, .bump ⟨.word ⟨.global 2, "barrier_signal", 1⟩, .add, 1,
          .atomic .sys .release⟩, .noValue⟩ [] fun _ => .ok (q1.wordNext s `barrier_signal 0)) := by
  refine ⟨?_, ?_⟩
  · rw [Cursor.resolveRendezvous_eq (Cursor.rendezvousSite_eq (ds := [2]) rfl rfl rfl rfl rfl
      (by decide) rfl rfl rfl rfl) (by decide) (by decide)]
    rfl
  · rw [Cursor.resolveRendezvous_word (Cursor.rendezvousSite_eq (ds := [2]) rfl rfl rfl rfl rfl
      (by decide) rfl rfl rfl rfl) rfl]
    rfl

theorem threadCtx_agent : threadCtx.agent = .thread cta 0 2 := rfl

/-- **Word edge.** The patched acquire load of thread 1 on rank 2 (patched 220) reads the word
that rank 1 released into. -/
theorem patched220_syncEdge (reach : ShmemReach) (a : Agent) :
    SyncEdge reach ⟨.global 2, "barrier_signal", 1⟩
      (a, .bump ⟨.word ⟨.global 2, "barrier_signal", 1⟩, .add, 1, .atomic .sys .release⟩)
      (.thread ⟨2, [0]⟩ 0 1, .access .load ⟨.global 2, "barrier_signal", 1⟩ (.atomic .sys .acquire)) :=
  Cursor.wordRelease_syncEdge reach ⟨.global 1, "barrier_signal", 0⟩ 1 1 2 a _

/-- Refused: the tensor is not bound. -/
theorem unbound :
    (Cursor.start (input 0) k24Body).resolveRendezvous (Cursor.rendezvousCall Bool.false `other)
      (.cta cta) Bool.false `other = .error "unbound rendezvous barrier" :=
  Cursor.resolveRendezvous_unbound rfl

/-- Refused: the launch bound no key. -/
theorem noKey :
    (Cursor.start { input 0 with names := [(`barrier_signal, .region barrier)] } k24Body).resolveRendezvous
      (Cursor.rendezvousCall Bool.true `barrier_signal) (.cta cta) Bool.true `barrier_signal =
      .error "block rendezvous needs the launch key" :=
  Cursor.resolveRendezvous_noKey rfl rfl rfl rfl rfl (by decide) rfl

/-- Refused: a warp-group agent. -/
theorem group_refused :
    (Cursor.start (input 0) k24Body).resolveRendezvous (Cursor.rendezvousCall Bool.true
      `barrier_signal) (.group cta 0) Bool.true `barrier_signal =
      .error "block rendezvous needs a CTA or thread agent" :=
  Cursor.resolveRendezvous_other (a := .group cta 0) (key := 0) (count := 4) (k := 0)
    ⟨fun _ h => Agent.noConfusion h, fun _ _ _ h => Agent.noConfusion h⟩ rfl rfl rfl rfl rfl
    (by decide) rfl rfl rfl

#axiomsClean dd201_round
#axiomsClean dd208_round
#axiomsClean k23_thresholds
#axiomsClean thread_arrival
#axiomsClean k24_groups_casGroup
#axiomsClean f4_shape_not_casGroup
#axiomsClean cas_pair_one_group
#axiomsClean patched220_syncEdge
#axiomsClean unbound
#axiomsClean noKey
#axiomsClean group_refused
#axiomsClean VeriTile.TileLang.Scale.BlocksCut.roundEvent_eq
#axiomsClean VeriTile.TileLang.Scale.BlocksCut.countOf_pos
#axiomsClean VeriTile.TileLang.Scale.BlocksCut.peers_other
#axiomsClean Cursor.site_rendezvousCall
#axiomsClean Cursor.resolveCut_call
#axiomsClean Cursor.resolveCut_callKeyword
#axiomsClean Cursor.rendezvousSite_eq
#axiomsClean Cursor.rendezvousSite_spec
#axiomsClean Cursor.resolveRendezvous_eq
#axiomsClean Cursor.resolveRendezvous_spec
#axiomsClean Cursor.resolveRendezvous_word
#axiomsClean Cursor.resolveRendezvous_singleton
#axiomsClean Cursor.resolveCut_rendezvous_singleton
#axiomsClean Cursor.nextRelease_mem
#axiomsClean Cursor.lookup_withWords
#axiomsClean Cursor.withWords_readFree
#axiomsClean Cursor.wordNext_readFree
#axiomsClean Cursor.Singles.mono
#axiomsClean VeriTile.TileLang.Scale.BlocksCut.wordsOf_cons
#axiomsClean Cursor.releases_spec
#axiomsClean Cursor.resolveRendezvous_unbound
#axiomsClean Cursor.resolveRendezvous_noKey
#axiomsClean Cursor.resolveRendezvous_other
#axiomsClean Cursor.half_counter
#axiomsClean Cursor.rendezvous_half_odd
#axiomsClean Cursor.rendezvous_half_even
#axiomsClean Cursor.wordRelease_syncEdge
#axiomsClean Cursor.lookup_rendezvousNext
#axiomsClean Cursor.rendezvousNext_keeps
#axiomsClean Cursor.rendezvousNext_readFree
#axiomsClean Cursor.rendezvous_round
#axiomsClean Cursor.peers_lt

end VeriTile.Tests.TileLangScaleBlocksCut
