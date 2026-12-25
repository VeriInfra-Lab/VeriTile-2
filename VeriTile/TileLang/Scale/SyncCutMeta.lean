import VeriTile.TileLang.Scale.CursorMeta

/-! UNSIGNED (#2804 F5). The cursor metatheorems for the `T.sync_threads()` cut arm
of `Cursor.resolveCut`. They extend the four results of `CursorMeta.lean` to the
new arm as new statements; no existing statement changes.

- **Admission** (`resolveCut_syncThreads`, `resolveCut_namedSync`): the plain call is
  resolved by `resolveBlockBarrier`. The named call `T.sync_threads(id, n)` is refused
  by name (DL-110).
- **ValidWork** (`resolveBlockBarrier_spec`): a successful barrier cut is issued by a
  thread, emits one group with one member, and that member is event `k` of the
  signed D8 row `TileLangSync.blockBarrier` (`SyncCut.blockEvent_eq`), where `k` is
  the thread's barrier phase. The continuation accepts every result list.
- **WorkRuns** (`syncThreads_round`): from an even phase `2 m`, the cut is the arrival;
  after it, an empty segment changes nothing and the same statement is cut again as
  the return with threshold `(m + 1) * threads`; after that, the cursor continues with
  the statements after the call, the phase is `2 m + 2` and the thread count is kept.
- **ReadFree** (`barrierNext_readFree`): every continuation of a read-free cursor is
  read-free.
- **Refusals** (`resolveBlockBarrier_nonThread`, `resolveBlockBarrier_noThreads`): a
  CTA, warp-group or rank agent, and a cursor without the thread count, are refused. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

/-- `T.sync_threads()` without operands. -/
def syncThreads : Statement := .invoke `T.sync_threads []

theorem site_syncThreads (signals : List Name) (args : List Argument) :
    site signals (.invoke `T.sync_threads args) = Bool.true := by
  simp [site, Elab.isSyncCall, syncSignature?]

@[simp] theorem site_syncThreads' (signals : List Name) : site signals syncThreads = Bool.true :=
  site_syncThreads signals []

/-! ## Admission -/

theorem resolveCut_syncThreads (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCut syncThreads a layout = q.resolveBlockBarrier syncThreads a := by
  simp [resolveCut, syncThreads]

/-- DL-110: the named form is refused by name. -/
theorem resolveCut_namedSync (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (x : Argument) (xs : List Argument) :
    q.resolveCut (.invoke `T.sync_threads (x :: xs)) a layout =
      .error "named sync_threads has no signed reading" := by
  simp [resolveCut]

/-! ## ValidWork -/

theorem resolveBlockBarrier_thread {q : Cursor} {s : Statement} {c : Cta} {g t threads k : Nat}
    (hn : SyncCut.threadsOf q.names = .ok threads) (hk : SyncCut.phaseOf q.names = .ok k) :
    q.resolveBlockBarrier s (.thread c g t) =
      .ok (.emitGroup ⟨.thread c g t, SyncCut.half c threads k, .noValue⟩ []
        fun _ => .ok (q.barrierNext s k)) := by
  simp [resolveBlockBarrier, hn, hk, SyncCut.blockEvent_eq k (SyncCut.threadsOf_pos hn),
    bind, Except.bind, pure, Except.pure]

/-- **ValidWork, block barrier.** A successful cut is issued by a thread and emits one
member, event `k` of the signed D8 row for this thread's phase `k`. -/
theorem resolveBlockBarrier_spec {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (h : q.resolveBlockBarrier s a = .ok n) :
    ∃ c g t threads k, a = .thread c g t ∧ 0 < threads ∧
      SyncCut.threadsOf q.names = .ok threads ∧ SyncCut.phaseOf q.names = .ok k ∧
      n = .emitGroup ⟨a, SyncCut.half c threads k, .noValue⟩ [] fun _ => .ok (q.barrierNext s k) := by
  cases hn : SyncCut.threadsOf q.names with
  | error e => simp [resolveBlockBarrier, hn, bind, Except.bind] at h
  | ok threads =>
    cases hk : SyncCut.phaseOf q.names with
    | error e => simp [resolveBlockBarrier, hn, hk, bind, Except.bind] at h
    | ok k =>
      cases a with
      | thread c g t =>
        rw [resolveBlockBarrier_thread hn hk] at h
        cases h
        exact ⟨c, g, t, threads, k, rfl, SyncCut.threadsOf_pos hn, rfl, rfl, rfl⟩
      | _ =>
        simp [resolveBlockBarrier, hn, hk, SyncCut.blockEvent_nonThread, bind, Except.bind] at h

theorem resolveBlockBarrier_nonThread {q : Cursor} {s : Statement} {a : Agent} {threads k : Nat}
    (ha : ∀ c g t, a ≠ .thread c g t) (hn : SyncCut.threadsOf q.names = .ok threads)
    (hk : SyncCut.phaseOf q.names = .ok k) :
    q.resolveBlockBarrier s a = .error "sync_threads needs a thread agent" := by
  simp [resolveBlockBarrier, hn, hk, SyncCut.blockEvent_nonThread ha, bind, Except.bind]

theorem resolveBlockBarrier_noThreads {q : Cursor} {s : Statement} {a : Agent} {e : String}
    (hn : SyncCut.threadsOf q.names = .error e) : q.resolveBlockBarrier s a = .error e := by
  simp [resolveBlockBarrier, hn, bind, Except.bind]

theorem half_even (c : Cta) (threads m : Nat) :
    SyncCut.half c threads (2 * m) =
      .bump ⟨SyncCut.phaseObject c threads, .add, 1, .atomic .cta .release⟩ := by
  simp [SyncCut.half]

theorem half_odd (c : Cta) (threads m : Nat) :
    SyncCut.half c threads (2 * m + 1) =
      .wait (SyncCut.phaseObject c threads) .ge ((m + 1) * threads) (.atomic .cta .acquire) := by
  simp only [SyncCut.half]
  rw [if_neg (by omega), show (2 * m + 1) / 2 = m by omega]

/-! ## The continuation -/

theorem barrierNext_keeps (q : Cursor) (s : Statement) (k : Nat) :
    (q.barrierNext s k).signals = q.signals ∧ (q.barrierNext s k).fixed = q.fixed ∧
      (q.barrierNext s k).floats = q.floats ∧ (q.barrierNext s k).pending = q.pending ∧
      (q.barrierNext s k).terminal = q.terminal ∧
      (q.barrierNext s k).names = (SyncCut.phaseName, .integer (k + 1)) :: q.names ∧
      (q.barrierNext s k).todo = if k % 2 = 0 then s :: q.todo else q.todo :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩


theorem phaseOf_cons (names : List (Name × Expr.Scalar)) (k : Nat) :
    SyncCut.phaseOf ((SyncCut.phaseName, .integer (k + 1)) :: names) = .ok (k + 1) := by
  simp [SyncCut.phaseOf, List.lookup]
  omega

theorem threadsOf_cons (names : List (Name × Expr.Scalar)) (v : Expr.Scalar) :
    SyncCut.threadsOf ((SyncCut.phaseName, v) :: names) = SyncCut.threadsOf names := by
  have : (SyncCut.threadsName == SyncCut.phaseName) = Bool.false := by decide
  simp only [SyncCut.threadsOf, List.lookup, this]

/-- **ReadFree, block barrier.** The continuation runs the same statement again or the
rest, so it is read-free when the site and the rest are. -/
theorem barrierNext_readFree {ctx : Context} {q : Cursor} {s : Statement} (k : Nat)
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) : (q.barrierNext s k).ReadFree ctx := by
  unfold ReadFree
  rw [(barrierNext_keeps q s k).2.2.2.2.2.2, (barrierNext_keeps q s k).1]
  split
  · exact hrf
  · exact hrf.tail

/-! ## WorkRuns: one barrier round -/

private theorem after_empty {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

/-- **WorkRuns, block barrier.** At a `T.sync_threads()` cut from the even phase `2 m`,
the cursor issues the arrival. Its continuation has an empty segment that changes
nothing, then issues the return with threshold `(m + 1) * threads`, and then continues
with the statements after the call at phase `2 m + 2`, with the same signals, fixed
names, floating semantics and thread count. -/
theorem syncThreads_round {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {c : Cta} {g t threads m : Nat} (hag : ctx.agent = .thread c g t) (hterm : p.terminal = none)
    (hrest : p.rest = syncThreads :: ss) (hn : SyncCut.threadsOf f.names = .ok threads)
    (hk : SyncCut.phaseOf f.names = .ok (2 * m)) :
    ∃ k1, p.cutAfter ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m), .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m + 1), .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = ss ∧ p2.signals = p.signals ∧
            p2.fixed = f.fixed ∧ p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok (2 * m + 2) ∧ SyncCut.threadsOf p2.names = .ok threads := by
  have h1 : p.cutAfter ctx layout f = (start f ss p.signals).resolveCut syncThreads ctx.agent layout := by
    simp [cutAfter, hterm, hrest]
  let q := start f ss p.signals
  have hq : q.names = f.names := rfl
  rw [h1, resolveCut_syncThreads, hag, resolveBlockBarrier_thread (q := q) (hq ▸ hn) (hq ▸ hk), ← hag]
  refine ⟨_, rfl, fun _ => ⟨q.barrierNext syncThreads (2 * m), rfl, ?_, ?_, fun σ => ?_⟩⟩
  · simp [code, barrierNext, q, start]
  · exact after_empty (by simp [code, barrierNext, q, start]) rfl
  · let p1 := q.barrierNext syncThreads (2 * m)
    have hr1 : p1.rest = syncThreads :: ss := by
      simp [p1, rest, barrierNext, q, start]
    have h2 : p1.cutAfter ctx layout (p1.frame σ) =
        (start (p1.frame σ) ss p1.signals).resolveCut syncThreads ctx.agent layout := by
      simp only [cutAfter, hr1]
      rfl
    let q1 := start (p1.frame σ) ss p1.signals
    have hn1 : SyncCut.threadsOf q1.names = .ok threads := by
      change SyncCut.threadsOf ((SyncCut.phaseName, _) :: f.names) = _
      rw [threadsOf_cons, hn]
    have hk1 : SyncCut.phaseOf q1.names = .ok (2 * m + 1) := phaseOf_cons f.names (2 * m)
    rw [h2, resolveCut_syncThreads, hag, resolveBlockBarrier_thread hn1 hk1, ← hag]
    refine ⟨_, rfl, fun _ => ⟨q1.barrierNext syncThreads (2 * m + 1), rfl, ?_, rfl, rfl, rfl, rfl,
      rfl, ?_, ?_⟩⟩
    · simp [barrierNext, q1, start, p1, q]
    · exact phaseOf_cons _ (2 * m + 1)
    · change SyncCut.threadsOf ((SyncCut.phaseName, _) :: q1.names) = _
      rw [threadsOf_cons, hn1]

end Cursor
end VeriTile.TileLang.Scale
