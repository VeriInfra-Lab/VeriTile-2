import VeriTile.TileLang.Scale.BlockTransferProgram
import VeriTile.TileLang.Scale.GetBlockCutMeta
import VeriTile.TileLang.Scale.PutBlockCutMeta
import VeriTile.Dist.Event.Access
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Metatheorems for the strictly additive combined block-transfer layer
(`BlockTransferProgram.lean`), leaving `Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`,
`NestedLaunchAt.lean`, `ResolverProgram.lean`, `PutBlockCut.lean`, `PutBlockCutMeta.lean`,
`GetBlockCut.lean`, `GetBlockCutMeta.lean`, and every frozen definition untouched.

- **W1 No-SyncEdge** (`PutBlockCut.step_no_syncEdge`, `Cursor.resolvePutBlock_no_syncEdge`,
  `Cursor.resolveCutWithBlockTransfer_putBlock_no_syncEdge`,
  `Cursor.resolveCutWithBlockTransfer_getBlock_no_syncEdge`,
  `Cursor.resolveCutWithBlockTransfer_blockTransfer_no_syncEdge`): neither `T.put_block` nor
  `T.get_block` events emitted by `resolveCutWithBlockTransfer` ever form a `SyncEdge`.
- **Step/pair & mixed sequential transitions** (`Cursor.putBlock_pair_withBlockTransfer`,
  `Cursor.getBlock_pair_withBlockTransfer`, `Cursor.putBlock_then_getBlock_pair`,
  `Cursor.getBlock_then_putBlock_pair`): exact load+store pairs for both primitives and
  end-to-end cursor handoff from `T.put_block` into `T.get_block` and from `T.get_block` into
  `T.put_block` on the same cursor.
- **FootprintSound, run, frame, determinism, and launch footprints** across `Cursor`, `Nested`,
  and `Unroll` (`Cursor.programWithBlockTransfer_sound_lib`, `Cursor.programWithBlockTransfer_run`,
  `Cursor.programWithBlockTransfer_frame`, `Nested.walkWithBlockTransfer_sound_lib`,
  `Nested.programWithBlockTransfer_sound_lib`, `Nested.nextWithBlockTransfer_determine_lib`,
  `Nested.threadLaunchWithBlockTransfer_footprints_lib`, `Unroll.walkWithBlockTransfer_sound_lib`,
  `Unroll.programWithBlockTransfer_sound_lib`, `Unroll.nextWithBlockTransfer_determine_lib`,
  `Unroll.threadLaunchWithBlockTransfer_footprints`,
  `Unroll.threadLaunchLibWithBlockTransfer_footprints`,
  `Nested.threadLaunchAtWithBlockTransfer_footprints`).
- **Agreement theorems**:
  1. Agreement with `GetBlockCut` at `Cursor` and `Nested` when the program contains no
     `T.put_block`, and at `Unroll` (`Unroll.cutInWithBlockTransfer_eq_getBlock`,
     `Unroll.programWithBlockTransfer_eq_getBlock`) when additionally no loop encloses a block
     transfer (`hnoLoop`; with a multi-step `T.get_block` inside a `T.serial` loop, the layers can
     differ because `exitAtWithBlockTransfer` widens DL-123 for `PutCut.reserved` progress names).
  2. Agreement with `PutBlockCut` at `Cursor` and `Nested` when the program contains no
     `T.get_block`, and at `Unroll` (`Unroll.cutInWithBlockTransfer_eq_putBlock`,
     `Unroll.programWithBlockTransfer_eq_putBlock`) when additionally no loop encloses a block
     transfer (`hnoLoop`).
  3. Agreement with frozen `Cursor.program`, `Nested.program`, and `Unroll.program` when the
     program contains neither `T.put_block` nor `T.get_block`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

/-! ## Part 1: W1 No-SyncEdge for `T.put_block` and `T.get_block` -/

private theorem plain_load_no_syncEdge_bt (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .load q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .load q .plain) := by
  constructor
  · intro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  · exact not_syncEdge_of_plain (c := .word q) (.inr (by simp [Event.acquireOf?, AccessKind.reads]))

private theorem plain_store_no_syncEdge_bt (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .store q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .store q .plain) := by
  constructor
  · exact not_syncEdge_of_plain (c := .word q) (.inl (by simp [Event.releaseOf?, AccessKind.writes]))
  · intro ⟨_, _, _, _, ha, _⟩
    simp [Event.acquireOf?, AccessKind.reads] at ha

namespace PutBlockCut

/-- **W1 No-SyncEdge.** Every event emitted by `PutBlockCut.step` is a plain load or plain store
and can never be the source or target of any `SyncEdge`. -/
theorem step_no_syncEdge {α : Type} {a a' : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String α}
    (h : step a P es k value again done = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨i, -, ⟨-, heq⟩ | ⟨-, _, _, -, -, heq⟩⟩ := step_spec h
  · cases heq
    exact ⟨rfl, rfl, fun reach p x => plain_load_no_syncEdge_bt reach p _ a x⟩
  · cases heq
    exact ⟨rfl, rfl, fun reach p x => plain_store_no_syncEdge_bt reach p _ a x⟩

end PutBlockCut

namespace Cursor

/-- **W1 No-SyncEdge, `resolvePutBlock`.** Every event emitted by `resolvePutBlock` is plain
and never forms a `SyncEdge`. -/
theorem resolvePutBlock_no_syncEdge {q : Cursor} {s : Statement} {a a' : Agent} {args : List Argument}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolvePutBlock s a args = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolvePutBlock_spec h
  exact PutBlockCut.step_no_syncEdge hs

/-- **W1 No-SyncEdge, `resolveCutWithBlockTransfer` on `T.put_block`.** -/
theorem resolveCutWithBlockTransfer_putBlock_no_syncEdge {q : Cursor} {a a' : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolveCutWithBlockTransfer (.invoke `T.put_block args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) :=
  resolvePutBlock_no_syncEdge h

/-- **W1 No-SyncEdge, `resolveCutWithBlockTransfer` on `T.get_block`.** -/
theorem resolveCutWithBlockTransfer_getBlock_no_syncEdge {q : Cursor} {a a' : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolveCutWithBlockTransfer (.invoke `T.get_block args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) :=
  resolveGetBlock_no_syncEdge h

/-- **W1 No-SyncEdge, combined.** Neither `T.put_block` nor `T.get_block` cuts resolved through
`resolveCutWithBlockTransfer` ever grant a `SyncEdge`. -/
theorem resolveCutWithBlockTransfer_blockTransfer_no_syncEdge {q : Cursor} {s : Statement}
    {a a' : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (hbt : (isPutBlock s || isGetBlock s) = Bool.true)
    (h : q.resolveCutWithBlockTransfer s a layout = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  cases s with
  | invoke fn args =>
    by_cases hp : fn = `T.put_block
    · subst hp; exact resolveCutWithBlockTransfer_putBlock_no_syncEdge h
    · by_cases hg : fn = `T.get_block
      · subst hg; exact resolveCutWithBlockTransfer_getBlock_no_syncEdge h
      · simp [isPutBlock, isGetBlock, hp, hg] at hbt
  | _ => simp [isPutBlock, isGetBlock] at hbt

/-! ## Part 2: Step/Pair and Mixed Sequential Transition Lemmas -/

private theorem afterWithBlockTransfer_empty {ctx : Worker} {p : Cursor}
    (hc : p.codeWithBlockTransfer = []) (hp : p.pending = none) (σ : DistState) :
    p.afterWithBlockTransfer ctx σ = .ok (p.frame σ) := by
  have hl : p.prefixWithBlockTransfer = .ok [] := by
    simp [prefixWithBlockTransfer, hc, Macro.anyNestedList]
  simp [afterWithBlockTransfer, effectWithBlockTransfer, hl, hp, LocalWord.writeback, Fx.seq,
    Fx.ok, stmtsFx, bind, Except.bind]

private theorem lookup_clear_ne_bt {names : List (Name × Expr.Scalar)} {k : Name}
    (hk : PutCut.reserved k = Bool.false) :
    (PutCut.clear names).lookup k = names.lookup k := by
  induction names with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨n, v⟩ := x
    by_cases hkn : k == n
    · have heq : k = n := beq_iff_eq.mp hkn
      subst heq
      simp [PutCut.clear, hk, List.lookup]
    · simp only [PutCut.clear, List.filter_cons]
      split <;> simp only [List.lookup, hkn] <;> exact ih

private theorem threadsOf_bind_bt (k : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PutCut.bind k v (PutCut.clear names)) = SyncCut.threadsOf names := by
  have h1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
  have h2 : (SyncCut.threadsName == PutCut.valueName) = Bool.false := by decide
  have hres : PutCut.reserved SyncCut.threadsName = Bool.false := by decide
  unfold SyncCut.threadsOf
  cases v with
  | none => simp [PutCut.bind, List.lookup, h1, lookup_clear_ne_bt hres]
  | some w => simp [PutCut.bind, List.lookup, h1, h2, lookup_clear_ne_bt hres]

private theorem threadsOf_clear_bt (names : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PutCut.clear names) = SyncCut.threadsOf names := by
  have hres : PutCut.reserved SyncCut.threadsName = Bool.false := by decide
  unfold SyncCut.threadsOf
  rw [lookup_clear_ne_bt hres]

private theorem stepOf_clear_bt (names : List (Name × Expr.Scalar)) :
    PutCut.stepOf (PutCut.clear names) = .ok 0 := by
  have hlu : (PutCut.clear names).lookup PutCut.stepName = none := by
    rw [List.lookup_eq_none_iff]
    intro x hx
    simp only [PutCut.clear, List.mem_filter, bne_iff_ne, ne_eq] at hx ⊢
    intro heq
    have hres : PutCut.reserved PutCut.stepName = Bool.true := by decide
    have hx' := hx.2
    rw [← heq, hres] at hx'
    cases hx'
  simp [PutCut.stepOf, hlu]

/-- **WorkRuns, `put_block` under `cutAfterWithBlockTransfer`.** -/
theorem putBlock_pair_withBlockTransfer {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t B j c i : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.restWithBlockTransfer = .invoke `T.put_block args :: ss)
    (hB : SyncCut.threadsOf f.names = .ok B) (ht : t < B)
    (hP : (start f ss p.signals).putDone.putBlockPlan ctx.agent args = .ok (P, c))
    (hk : PutCut.stepOf f.names = .ok (2 * j))
    (hi : (PutBlockCut.elems B c P.size t)[j]? = some i) :
    ∃ k1, p.cutAfterWithBlockTransfer ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧
        p1.codeWithBlockTransfer = [] ∧
        (∀ σ, p1.afterWithBlockTransfer ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithBlockTransfer ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if j + 1 < (PutBlockCut.elems B c P.size t).length then
              p2.todo = .invoke `T.put_block args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.put_block args
  let q := start f ss p.signals
  have h1 : p.cutAfterWithBlockTransfer ctx layout f = q.resolvePutBlock s ctx.agent args := by
    simp [cutAfterWithBlockTransfer, hterm, hrest, resolveCutWithBlockTransfer_putBlock, q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hB' : SyncCut.threadsOf q.names = .ok B := hB
  have hP' : q.putDone.putBlockPlan ctx.agent args = .ok (P, c) := hP
  have hload : q.resolvePutBlock s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolvePutBlock, hB', ht, ↓reduceIte, hP', hk', bind, Except.bind, pure, Except.pure,
      PutBlockCut.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hcv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hcv]
  · simp [codeWithBlockTransfer, putNext, q, s, siteWithBlockTransfer_putBlock]
  · exact afterWithBlockTransfer_empty
      (by simp [codeWithBlockTransfer, putNext, q, s, siteWithBlockTransfer_putBlock]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfterWithBlockTransfer ctx layout (p1.frame σ) =
        q1.resolvePutBlock s ctx.agent args := by
      have hr1 : p1.restWithBlockTransfer = s :: ss := by
        simp [p1, restWithBlockTransfer, putNext, q, s, start, siteWithBlockTransfer_putBlock]
      simp only [cutAfterWithBlockTransfer, hr1]
      exact resolveCutWithBlockTransfer_putBlock _ _ _ _
    have hB1 : SyncCut.threadsOf q1.names = .ok B := by
      change SyncCut.threadsOf (PutCut.bind (2 * j + 1) (some v) (PutCut.clear f.names)) = .ok B
      rw [threadsOf_bind_bt]
      exact hB
    have hP1 : q1.putDone.putBlockPlan ctx.agent args = .ok (P, c) := by
      rw [← hP]
      apply putBlockPlan_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolvePutBlock s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
          .store cell⟩ [] fun _ => .ok (if j + 1 < (PutBlockCut.elems B c P.size t).length then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolvePutBlock, hB1, ht, ↓reduceIte, hP1, hk1, hv1, bind, Except.bind, pure,
        Except.pure, PutBlockCut.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl,
        PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

/-- **WorkRuns, `get_block` under `cutAfterWithBlockTransfer`.** -/
theorem getBlock_pair_withBlockTransfer {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t B j c i : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.restWithBlockTransfer = .invoke `T.get_block args :: ss)
    (hB : SyncCut.threadsOf f.names = .ok B) (ht : t < B)
    (hP : (start f ss p.signals).putDone.getBlockPlan ctx.agent args = .ok (P, c))
    (hk : PutCut.stepOf f.names = .ok (2 * j))
    (hi : (GetBlockCut.elems B c P.size t)[j]? = some i) :
    ∃ k1, p.cutAfterWithBlockTransfer ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧
        p1.codeWithBlockTransfer = [] ∧
        (∀ σ, p1.afterWithBlockTransfer ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithBlockTransfer ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if j + 1 < (GetBlockCut.elems B c P.size t).length then
              p2.todo = .invoke `T.get_block args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.get_block args
  let q := start f ss p.signals
  have h1 : p.cutAfterWithBlockTransfer ctx layout f = q.resolveGetBlock s ctx.agent args := by
    simp [cutAfterWithBlockTransfer, hterm, hrest, resolveCutWithBlockTransfer_getBlock, q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hB' : SyncCut.threadsOf q.names = .ok B := hB
  have hP' : q.putDone.getBlockPlan ctx.agent args = .ok (P, c) := hP
  have hload : q.resolveGetBlock s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolveGetBlock, hB', ht, ↓reduceIte, hP', hk', bind, Except.bind, pure, Except.pure,
      GetBlockCut.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hcv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hcv]
  · simp [codeWithBlockTransfer, putNext, q, s, siteWithBlockTransfer_getBlock]
  · exact afterWithBlockTransfer_empty
      (by simp [codeWithBlockTransfer, putNext, q, s, siteWithBlockTransfer_getBlock]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfterWithBlockTransfer ctx layout (p1.frame σ) =
        q1.resolveGetBlock s ctx.agent args := by
      have hr1 : p1.restWithBlockTransfer = s :: ss := by
        simp [p1, restWithBlockTransfer, putNext, q, s, start, siteWithBlockTransfer_getBlock]
      simp only [cutAfterWithBlockTransfer, hr1]
      exact resolveCutWithBlockTransfer_getBlock _ _ _ _
    have hB1 : SyncCut.threadsOf q1.names = .ok B := by
      change SyncCut.threadsOf (PutCut.bind (2 * j + 1) (some v) (PutCut.clear f.names)) = .ok B
      rw [threadsOf_bind_bt]
      exact hB
    have hP1 : q1.putDone.getBlockPlan ctx.agent args = .ok (P, c) := by
      rw [← hP]
      apply getBlockPlan_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolveGetBlock s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
          .store cell⟩ [] fun _ => .ok (if j + 1 < (GetBlockCut.elems B c P.size t).length then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolveGetBlock, hB1, ht, ↓reduceIte, hP1, hk1, hv1, bind, Except.bind, pure,
        Except.pure, GetBlockCut.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl,
        PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

/-- **Sequential mixed `put_block` → `get_block` pair.** When a thread completes its final
element `i₁` of `T.put_block` and the next statement is `T.get_block`, the continuation cursor
has an empty local prefix and immediately executes the first element `i₂` (plain load + plain
store) of `T.get_block` through `cutAfterWithBlockTransfer`. -/
theorem putBlock_then_getBlock_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {tail : List Statement}
    {putArgs getArgs : List Argument} {cta : Cta} {g t B j₁ c₁ i₁ c₂ i₂ : Nat}
    {P₁ P₂ : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.restWithBlockTransfer =
      .invoke `T.put_block putArgs :: .invoke `T.get_block getArgs :: tail)
    (hB : SyncCut.threadsOf f.names = .ok B) (ht : t < B)
    (hP₁ : (start f (.invoke `T.get_block getArgs :: tail) p.signals).putDone.putBlockPlan
      ctx.agent putArgs = .ok (P₁, c₁))
    (hk₁ : PutCut.stepOf f.names = .ok (2 * j₁))
    (hi₁ : (PutBlockCut.elems B c₁ P₁.size t)[j₁]? = some i₁)
    (hlast₁ : ¬ (j₁ + 1 < (PutBlockCut.elems B c₁ P₁.size t).length))
    (hP₂ : (start f tail p.signals).putDone.getBlockPlan ctx.agent getArgs = .ok (P₂, c₂))
    (hi₂ : (GetBlockCut.elems B c₂ P₂.size t)[0]? = some i₂) :
    ∃ k1, p.cutAfterWithBlockTransfer ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P₁.src i₁) .plain, .noValue⟩ [] k1) ∧
      ∀ cell₁ v₁, PutCut.toScalar cell₁ = some v₁ → ∃ p1, k1 [some cell₁] = .ok p1 ∧
        ∀ σ₁, ∃ k2, p1.cutAfterWithBlockTransfer ctx layout (p1.frame σ₁) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P₁.dst i₁) .plain,
              .store cell₁⟩ [] k2) ∧
          ∀ ws₁, ∃ p2, k2 ws₁ = .ok p2 ∧ p2.codeWithBlockTransfer = [] ∧
            (∀ σ₂, p2.afterWithBlockTransfer ctx σ₂ = .ok (p2.frame σ₂)) ∧
            ∀ σ₂, ∃ k3, p2.cutAfterWithBlockTransfer ctx layout (p2.frame σ₂) =
                .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P₂.src i₂) .plain,
                  .noValue⟩ [] k3) ∧
              ∀ cell₂ v₂, PutCut.toScalar cell₂ = some v₂ → ∃ p3, k3 [some cell₂] = .ok p3 ∧
                ∀ σ₃, ∃ k4, p3.cutAfterWithBlockTransfer ctx layout (p3.frame σ₃) =
                  .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P₂.dst i₂) .plain,
                    .store cell₂⟩ [] k4) := by
  obtain ⟨k1, hk1, h1⟩ := putBlock_pair_withBlockTransfer hag hterm hrest hB ht hP₁ hk₁ hi₁
  refine ⟨k1, hk1, fun cell₁ v₁ hv₁ => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 cell₁ v₁ hv₁
  refine ⟨p1, hp1, fun σ₁ => ?_⟩
  obtain ⟨k2, hk2, h3⟩ := h2 σ₁
  refine ⟨k2, hk2, fun ws₁ => ?_⟩
  obtain ⟨p2, hp2, hsig2, hfix2, hflt2, hpend2, hterm2, -, hnext2⟩ := h3 ws₁
  rw [if_neg hlast₁] at hnext2
  obtain ⟨htodo2, hnames2⟩ := hnext2
  have hcode2 : p2.codeWithBlockTransfer = [] := by
    simp [codeWithBlockTransfer, htodo2, siteWithBlockTransfer_getBlock]
  have hrest2 : p2.restWithBlockTransfer = .invoke `T.get_block getArgs :: tail := by
    simp [restWithBlockTransfer, htodo2, siteWithBlockTransfer_getBlock]
  refine ⟨p2, hp2, hcode2, afterWithBlockTransfer_empty hcode2 hpend2, fun σ₂ => ?_⟩
  have hB2 : SyncCut.threadsOf (p2.frame σ₂).names = .ok B := by
    change SyncCut.threadsOf p2.names = .ok B
    rw [hnames2, threadsOf_clear_bt]
    exact hB
  have hP2' : (start (p2.frame σ₂) tail p2.signals).putDone.getBlockPlan ctx.agent getArgs =
      .ok (P₂, c₂) := by
    rw [← hP₂]
    apply getBlockPlan_congr
    · simp [start, frame, putDone, hnames2, PutCut.clear_clear]
    · exact hfix2
    · exact hflt2
  have hk2' : PutCut.stepOf (p2.frame σ₂).names = .ok (2 * 0) := by
    change PutCut.stepOf p2.names = .ok 0
    rw [hnames2]
    exact stepOf_clear_bt f.names
  obtain ⟨k3, hk3, h4⟩ := getBlock_pair_withBlockTransfer hag hterm2 hrest2 hB2 ht hP2' hk2' hi₂
  refine ⟨k3, hk3, fun cell₂ v₂ hv₂ => ?_⟩
  obtain ⟨p3, hp3, -, -, h5⟩ := h4 cell₂ v₂ hv₂
  refine ⟨p3, hp3, fun σ₃ => ?_⟩
  obtain ⟨k4, hk4, -⟩ := h5 σ₃
  exact ⟨k4, hk4⟩

/-- **Sequential mixed `get_block` → `put_block` pair.** Symmetric to `putBlock_then_getBlock_pair`:
completing the final element `i₁` of `T.get_block` transitions immediately into the first element
`i₂` (plain load + plain store) of a following `T.put_block` on the same cursor. -/
theorem getBlock_then_putBlock_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {tail : List Statement}
    {getArgs putArgs : List Argument} {cta : Cta} {g t B j₁ c₁ i₁ c₂ i₂ : Nat}
    {P₁ P₂ : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.restWithBlockTransfer =
      .invoke `T.get_block getArgs :: .invoke `T.put_block putArgs :: tail)
    (hB : SyncCut.threadsOf f.names = .ok B) (ht : t < B)
    (hP₁ : (start f (.invoke `T.put_block putArgs :: tail) p.signals).putDone.getBlockPlan
      ctx.agent getArgs = .ok (P₁, c₁))
    (hk₁ : PutCut.stepOf f.names = .ok (2 * j₁))
    (hi₁ : (GetBlockCut.elems B c₁ P₁.size t)[j₁]? = some i₁)
    (hlast₁ : ¬ (j₁ + 1 < (GetBlockCut.elems B c₁ P₁.size t).length))
    (hP₂ : (start f tail p.signals).putDone.putBlockPlan ctx.agent putArgs = .ok (P₂, c₂))
    (hi₂ : (PutBlockCut.elems B c₂ P₂.size t)[0]? = some i₂) :
    ∃ k1, p.cutAfterWithBlockTransfer ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P₁.src i₁) .plain, .noValue⟩ [] k1) ∧
      ∀ cell₁ v₁, PutCut.toScalar cell₁ = some v₁ → ∃ p1, k1 [some cell₁] = .ok p1 ∧
        ∀ σ₁, ∃ k2, p1.cutAfterWithBlockTransfer ctx layout (p1.frame σ₁) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P₁.dst i₁) .plain,
              .store cell₁⟩ [] k2) ∧
          ∀ ws₁, ∃ p2, k2 ws₁ = .ok p2 ∧ p2.codeWithBlockTransfer = [] ∧
            (∀ σ₂, p2.afterWithBlockTransfer ctx σ₂ = .ok (p2.frame σ₂)) ∧
            ∀ σ₂, ∃ k3, p2.cutAfterWithBlockTransfer ctx layout (p2.frame σ₂) =
                .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P₂.src i₂) .plain,
                  .noValue⟩ [] k3) ∧
              ∀ cell₂ v₂, PutCut.toScalar cell₂ = some v₂ → ∃ p3, k3 [some cell₂] = .ok p3 ∧
                ∀ σ₃, ∃ k4, p3.cutAfterWithBlockTransfer ctx layout (p3.frame σ₃) =
                  .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P₂.dst i₂) .plain,
                    .store cell₂⟩ [] k4) := by
  obtain ⟨k1, hk1, h1⟩ := getBlock_pair_withBlockTransfer hag hterm hrest hB ht hP₁ hk₁ hi₁
  refine ⟨k1, hk1, fun cell₁ v₁ hv₁ => ?_⟩
  obtain ⟨p1, hp1, -, -, h2⟩ := h1 cell₁ v₁ hv₁
  refine ⟨p1, hp1, fun σ₁ => ?_⟩
  obtain ⟨k2, hk2, h3⟩ := h2 σ₁
  refine ⟨k2, hk2, fun ws₁ => ?_⟩
  obtain ⟨p2, hp2, hsig2, hfix2, hflt2, hpend2, hterm2, -, hnext2⟩ := h3 ws₁
  rw [if_neg hlast₁] at hnext2
  obtain ⟨htodo2, hnames2⟩ := hnext2
  have hcode2 : p2.codeWithBlockTransfer = [] := by
    simp [codeWithBlockTransfer, htodo2, siteWithBlockTransfer_putBlock]
  have hrest2 : p2.restWithBlockTransfer = .invoke `T.put_block putArgs :: tail := by
    simp [restWithBlockTransfer, htodo2, siteWithBlockTransfer_putBlock]
  refine ⟨p2, hp2, hcode2, afterWithBlockTransfer_empty hcode2 hpend2, fun σ₂ => ?_⟩
  have hB2 : SyncCut.threadsOf (p2.frame σ₂).names = .ok B := by
    change SyncCut.threadsOf p2.names = .ok B
    rw [hnames2, threadsOf_clear_bt]
    exact hB
  have hP2' : (start (p2.frame σ₂) tail p2.signals).putDone.putBlockPlan ctx.agent putArgs =
      .ok (P₂, c₂) := by
    rw [← hP₂]
    apply putBlockPlan_congr
    · simp [start, frame, putDone, hnames2, PutCut.clear_clear]
    · exact hfix2
    · exact hflt2
  have hk2' : PutCut.stepOf (p2.frame σ₂).names = .ok (2 * 0) := by
    change PutCut.stepOf p2.names = .ok 0
    rw [hnames2]
    exact stepOf_clear_bt f.names
  obtain ⟨k3, hk3, h4⟩ := putBlock_pair_withBlockTransfer hag hterm2 hrest2 hB2 ht hP2' hk2' hi₂
  refine ⟨k3, hk3, fun cell₂ v₂ hv₂ => ?_⟩
  obtain ⟨p3, hp3, -, -, h5⟩ := h4 cell₂ v₂ hv₂
  refine ⟨p3, hp3, fun σ₃ => ?_⟩
  obtain ⟨k4, hk4, -⟩ := h5 σ₃
  exact ⟨k4, hk4⟩

/-! ## Part 3: `Cursor` Soundness, Run, and Frame Metatheorems -/

/-- **SoundAt, `effectWithBlockTransfer`.** -/
theorem effectWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor) :
    (p.effectWithBlockTransfer ctx lib).Sound ctx := by
  unfold effectWithBlockTransfer
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- **SoundAt, `checkedEffectWithBlockTransfer`.** -/
theorem checkedEffectWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffectWithBlockTransfer ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effectWithBlockTransfer_sound_lib hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- **FootprintSound, `Cursor.programWithBlockTransfer`.** -/
theorem programWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithBlockTransfer ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithBlockTransfer]
  | ok p => exact (p.checkedEffectWithBlockTransfer_sound_lib hk ha layout).segment _ (hs p rfl)

/-- **Run, `Cursor.programWithBlockTransfer`.** -/
theorem programWithBlockTransfer_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithBlockTransfer ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (p.effectWithBlockTransfer ctx lib).run (p.frame σ) = .ok f ∧
      f.memory = τ ∧
      p.cutAfterWithBlockTransfer ctx layout f =
        .ok ((programWithBlockTransfer ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffectWithBlockTransfer ctx layout lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hc : (p.checkedEffectWithBlockTransfer ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show p.cutAfterWithBlockTransfer ctx layout x = Except.ok
        (((p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>=
          p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish)
      rw [hx]
      show p.cutAfterWithBlockTransfer ctx layout x =
        Except.ok ((p.cutAfterWithBlockTransfer ctx layout x).toOption.getD .finish)
      rw [he]; rfl

/-- **Frame, `Cursor.programWithBlockTransfer`.** -/
theorem programWithBlockTransfer_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithBlockTransfer ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn
      (((programWithBlockTransfer ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((programWithBlockTransfer ctx layout lib).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (∃ τ', ((programWithBlockTransfer ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
      DistState.AgreesOn
        (((programWithBlockTransfer ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
      DistState.SameLocal ctx.agent τ τ') ∧
    (programWithBlockTransfer ctx layout lib).next (.ok p) σ' =
      (programWithBlockTransfer ctx layout lib).next (.ok p) σ := by
  have hsound := programWithBlockTransfer_sound_lib hk ha layout (.ok p)
    (fun _ h => by cases h; exact hs)
  have heff := p.checkedEffectWithBlockTransfer_sound_lib hk ha layout
  obtain ⟨p', f, hp', hf, hmem, hcut⟩ := programWithBlockTransfer_run hrun
  cases hp'
  have hchk : (p.checkedEffectWithBlockTransfer ctx layout lib).run (p.frame σ) = .ok f := by
    show (p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (p.cutAfterWithBlockTransfer ctx layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet⟩ := heff.determine (p.frame σ) σ' hag hl
  obtain ⟨υ, hυ, hagree, hloc⟩ := hdet f hchk
  have hrun' : ((programWithBlockTransfer ctx layout lib).segment (.ok p)).run σ' = some υ := by
    change ((p.checkedEffectWithBlockTransfer ctx layout lib).run (p.frame σ')).toOption.map
      (·.memory) = some υ
    have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
    rw [hfr] at hυ
    rw [hυ]; rfl
  refine ⟨fun addr haddr => hsound.frame σ τ hrun addr haddr,
    ⟨υ, hrun', by rw [← hmem]; exact hagree, by rw [← hmem]; exact hloc⟩, ?_⟩
  have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  show (((p.effectWithBlockTransfer ctx lib).run (p.frame σ') >>=
      p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish) =
    (((p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>=
      p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish)
  rw [hx', hf]
  rfl

end Cursor

/-! ## Part 4: `Nested` and `Unroll` Soundness, Determinism, and Launch Footprints -/

private theorem fx_ext_bt {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem walk_ext_bt {A B : Walk} (hr : ∀ f, A.run f = B.run f)
    (h₁ : ∀ f, A.reads f = B.reads f) (h₂ : ∀ f, A.writes f = B.writes f) : A = B := by
  cases A; cases B; congr <;> funext f
  · exact hr f
  · exact h₁ f
  · exact h₂ f

private theorem walk_cond_congr_bt {α : Type} {g : Expr.Frame → Except String α}
    {G : Expr.Frame → Set Addr} {k₁ k₂ : α → Walk}
    (h : ∀ f x, g f = .ok x → k₁ x = k₂ x) :
    Walk.cond g G k₁ = Walk.cond g G k₂ := by
  apply walk_ext_bt <;> intro f
  · simp only [Walk.cond]; cases hg : g f with
    | error _ => rfl
    | ok x => simp only [Bind.bind, Except.bind, h f x hg]
  · simp only [Walk.cond, Fx.cond]; cases hg : g f with
    | error _ => rfl
    | ok x => simp only [h f x hg]
  · simp only [Walk.cond, Fx.cond]; cases hg : g f with
    | error _ => rfl
    | ok x => simp only [h f x hg]

private theorem dropWhile_head_bt {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_bt h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem restWithBlockTransfer_head {p : Cursor} {s : Statement} {ss : List Statement}
    (h : p.restWithBlockTransfer = s :: ss) :
    Cursor.siteWithBlockTransfer p.signals s = Bool.true := by
  have := dropWhile_head_bt (P := fun s => !Cursor.siteWithBlockTransfer p.signals s) h
  simpa using this

private theorem resume_restWithBlockTransfer (p : Cursor) :
    (Nested.resume p p.restWithBlockTransfer).restWithBlockTransfer = p.restWithBlockTransfer := by
  cases h : p.restWithBlockTransfer with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.siteWithBlockTransfer p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [restWithBlockTransfer_head h])

private theorem leaf_ok_bt {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_bt {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem checkedWithBlockTransfer_ok {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWithBlockTransfer ctx layout lib).run f = .ok g) :
    (p.effectWithBlockTransfer ctx lib).run f = .ok g ∧
      ∃ e, p.cutAfterWithBlockTransfer ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

namespace Nested

private theorem checkWithBlockTransfer_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithBlockTransfer ctx layout p r { f with memory := σ } =
      checkWithBlockTransfer ctx layout p r f := rfl

private theorem flatWithBlockTransfer_fx_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flatWithBlockTransfer ctx layout p lib).fx = p.checkedEffectWithBlockTransfer ctx layout lib :=
  fx_ext_bt (fun f => by
    simp only [Walk.fx, flatWithBlockTransfer]
    cases (p.checkedEffectWithBlockTransfer ctx layout lib).run f <;> rfl) rfl rfl

private theorem walkWithBlockTransfer_nested_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer =
      Bool.true) :
    walkWithBlockTransfer ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) p.todo []
        (.leaf (checkWithBlockTransfer ctx layout p []) []) lib) := by
  unfold walkWithBlockTransfer; exact if_pos h

private theorem walkWithBlockTransfer_flat_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer =
      Bool.false) :
    walkWithBlockTransfer ctx layout p lib = flatWithBlockTransfer ctx layout p lib := by
  unfold walkWithBlockTransfer; exact if_neg (by rw [h]; decide)

private theorem resume_cutWithBlockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.restWithBlockTransfer).cutAfterWithBlockTransfer ctx layout f =
      p.cutAfterWithBlockTransfer ctx layout f := by
  unfold Cursor.cutAfterWithBlockTransfer
  rw [resume_restWithBlockTransfer]
  rfl

private theorem walkLWithBlockTransfer_rec_lib (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.siteWithBlockTransfer signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithBlockTransfer ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithBlockTransfer ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkLWithBlockTransfer ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithBlockTransfer ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithBlockTransfer ctx signals chk s (ss ++ after)
      (walkLWithBlockTransfer ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithBlockTransfer]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after)
            (walkLWithBlockTransfer ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl _ _ hss
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl _ _ hss
        · exact step _ _ _ hss
    all_goals
      simp only [walkSWithBlockTransfer, plainWithBlockTransfer]
      split
      · exact leaf _ _ ‹_›
      · split
        · exact fail _ _
        · exact step _ _ _ hss

theorem walkWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithBlockTransfer ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer
  · rw [walkWithBlockTransfer_flat_lib lib hb]
    have hs := p.checkedEffectWithBlockTransfer_sound_lib hk ha layout
    refine ⟨by rw [flatWithBlockTransfer_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithBlockTransfer) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithBlockTransfer) <$>
      (p.checkedEffectWithBlockTransfer ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithBlockTransfer_nested_lib lib hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithBlockTransfer_rec_lib ctx p.signals (checkWithBlockTransfer ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithBlockTransfer_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (checkWithBlockTransfer_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithBlockTransfer ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithBlockTransfer]
  | ok p => exact (walkWithBlockTransfer_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

theorem walkWithBlockTransfer_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithBlockTransfer ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWithBlockTransfer ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.siteWithBlockTransfer p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer
  · rw [walkWithBlockTransfer_flat_lib lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithBlockTransfer) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithBlockTransfer_ok hrun
    exact ⟨⟨e, by rw [resume_cutWithBlockTransfer]; exact he⟩,
      fun s ss h => restWithBlockTransfer_head h⟩
  · rw [walkWithBlockTransfer_nested_lib lib hb] at h
    have key := walkLWithBlockTransfer_rec_lib ctx p.signals (checkWithBlockTransfer ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWithBlockTransfer ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.siteWithBlockTransfer p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_bt h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_bt hv h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWithBlockTransfer ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_bt h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithBlockTransfer_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithBlockTransfer ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWithBlockTransfer ctx layout f =
        .ok ((programWithBlockTransfer ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithBlockTransfer ctx layout p lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hw : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithBlockTransfer_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWithBlockTransfer ctx layout f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithBlockTransfer_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithBlockTransfer ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithBlockTransfer ctx layout lib).next (.ok p) τ =
      (programWithBlockTransfer ctx layout lib).next (.ok p) σ := by
  have hs := walkWithBlockTransfer_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithBlockTransfer ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithBlockTransfer ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithBlockTransfer ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish =
    ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

theorem threadLaunchWithBlockTransfer_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor} (h : threads a.threadAgent = some a)
    (hk : ContractsSoundAt a.worker (lib a)) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithBlockTransfer env σ threads body signals floats lib).program
      a.threadAgent).segment pc).FootprintSound := by
  simp only [threadLaunchWithBlockTransfer, h, if_true]
  exact programWithBlockTransfer_sound_lib hk ha a.signalRegion pc hs

theorem threadLaunchWithBlockTransfer_footprints_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithBlockTransfer env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithBlockTransfer]
  cases h : threads actor with
  | none => constructor <;> simp [blockedBlockTransfer]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithBlockTransfer_sound_lib (hk a h) (thread_allocsScoped _ _ _)
        a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedBlockTransfer]

end Nested

namespace Unroll

private theorem sizeOf_append_right_bt' {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem siteWithBlockTransfer_not_replayable {signals : List Name} {t : Statement}
    (ht : Cursor.siteWithBlockTransfer signals t = Bool.true) : replayable t = Bool.false := by
  cases t
  case assign dst v =>
    cases dst
    case «variable» id =>
      cases v
      case call callee args =>
        unfold replayable
        split
        · rename_i id' he
          cases he
          simp [Cursor.siteWithBlockTransfer, Cursor.site] at ht
        · rename_i id' v' _ he
          cases he
          rfl
        · rfl
      all_goals simp [Cursor.siteWithBlockTransfer, Cursor.site] at ht
    all_goals simp [replayable]
  all_goals simp [replayable]

private theorem unitWithBlockTransfer_not_replayable {signals : List Name} {t : Statement}
    (ht : (unitHeadWithBlockTransfer? signals t).isSome = Bool.true) : replayable t = Bool.false := by
  cases t
  case loop => rfl
  all_goals simp [unitHeadWithBlockTransfer?] at ht

private theorem split_replay_bt {t : Statement} (ht : replayable t = Bool.false) :
    ∀ (Rb S : List Statement), Rb.all replayable = Bool.true →
      (Rb ++ t :: S).dropWhile replayable = t :: S ∧ (Rb ++ t :: S).takeWhile replayable = Rb
  | [], S, _ => by simp [ht]
  | s :: ss, S, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := split_replay_bt ht ss S h.2
    simp [h.1, h1, h2]

private theorem unitWithBlockTransfer_stop {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : Cursor.siteWithBlockTransfer signals t = Bool.true)
    (hr : (Macro.rebinds t).isEmpty = Bool.true) :
    unitHeadWithBlockTransfer? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_bt (siteWithBlockTransfer_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithBlockTransfer?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hr, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

private theorem unitWithBlockTransfer_stop_nested {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : (unitHeadWithBlockTransfer? signals t).isSome = Bool.true) :
    unitHeadWithBlockTransfer? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_bt (unitWithBlockTransfer_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithBlockTransfer?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

theorem cutInWithBlockTransfer_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWithBlockTransfer ctx layout p { f with memory := σ } =
      cutInWithBlockTransfer ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithBlockTransfer, cutInWithBlockTransfer]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHeadWithBlockTransfer? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithBlockTransfer_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hR (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHeadWithBlockTransfer? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_bt' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]; rfl

theorem cutInWithBlockTransfer_rest (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithBlockTransfer ctx layout (Nested.resume p p.restWithBlockTransfer) f =
      p.cutAfterWithBlockTransfer ctx layout f := by
  have hc : (Nested.resume p p.restWithBlockTransfer).cutAfterWithBlockTransfer ctx layout f =
      p.cutAfterWithBlockTransfer ctx layout f := by
    unfold Cursor.cutAfterWithBlockTransfer; rw [resume_restWithBlockTransfer]; rfl
  rw [cutInWithBlockTransfer]
  split
  · rename_i s ss _ hs
    have hs' : p.restWithBlockTransfer = s :: ss := hs
    have hu : unitHeadWithBlockTransfer? (Nested.resume p p.restWithBlockTransfer).signals s = none :=
      unitHeadWithBlockTransfer_site (restWithBlockTransfer_head ((resume_restWithBlockTransfer p).trans hs'))
    rw [hu]; exact hc
  · exact hc

private theorem checkWithBlockTransfer_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithBlockTransfer ctx layout p r { f with memory := σ } =
      checkWithBlockTransfer ctx layout p r f := by
  unfold checkWithBlockTransfer; rw [cutInWithBlockTransfer_memory]

private theorem walkWithBlockTransfer_nested {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer =
      Bool.true) :
    walkWithBlockTransfer ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) p.todo []
        (.leaf (checkWithBlockTransfer ctx layout p []) []) lib) := by
  unfold walkWithBlockTransfer; exact if_pos h

private theorem walkWithBlockTransfer_flat {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer =
      Bool.false) :
    walkWithBlockTransfer ctx layout p lib = Nested.flatWithBlockTransfer ctx layout p lib := by
  unfold walkWithBlockTransfer; exact if_neg (by rw [h]; decide)

private theorem dynKWithBlockTransfer_sound {c : Worker} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : K.Sound c) (hB : Wb.Sound c) :
    ∀ vs, (dynKWithBlockTransfer ctx signals chk i B Wb after K vs).Sound c
  | [] => hK
  | v :: vs => scopeW_sound hB (fun g r => by
      cases r with
      | nil => exact dynKWithBlockTransfer_sound hchk hK hB vs
      | cons t S =>
        simp only [iterContWithBlockTransfer]
        split
        · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStop_memory ctx i v h g σ _⟩)
            fun _ => Walk.leaf_sound (hchk _) _
        · exact Walk.fail_sound _ _)
      (fun g τ r => by cases r <;> rfl)

private theorem walkLWithBlockTransfer_rec (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stopWithBlockTransfer signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithBlockTransfer ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithBlockTransfer ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (dyn : ∀ s after K l i B,
      dynamicCellsWithBlockTransfer? (threadScalarCells ctx.allocs) signals s = some (l, i, B) →
      P K after →
      P (walkLWithBlockTransfer ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynKWithBlockTransfer ctx signals chk i B
          (walkLWithBlockTransfer ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (empty : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkLWithBlockTransfer ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithBlockTransfer ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithBlockTransfer ctx signals chk s (ss ++ after)
      (walkLWithBlockTransfer ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithBlockTransfer]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after)
            (walkLWithBlockTransfer ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl _ _ hss
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl _ _ hss
        · exact step _ _ _ hss
    case loop bs it args body =>
      simp only [walkSWithBlockTransfer, plainWithBlockTransfer]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCellsWithBlockTransfer? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r rs =>
                  cases rs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hB : P (walkLWithBlockTransfer ctx signals chk B' [] (.leaf (chk []) []) lib)
              (B' ++ []) :=
            ih (sizeOf B')
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              B' rfl [] _ empty
          rw [List.append_nil] at hB
          exact dyn _ _ _ l' i' B' hdyn hss hB
        · split
          · exact fail _ _
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithBlockTransfer, plainWithBlockTransfer]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          simp [dynamicCellsWithBlockTransfer?] at hdyn
        · split
          · exact fail _ _
          · exact step _ _ _ hss

theorem walkWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithBlockTransfer ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer
  · rw [walkWithBlockTransfer_flat hb]
    have hs := p.checkedEffectWithBlockTransfer_sound_lib hk ha layout
    refine ⟨by
      have hfx : (Nested.flatWithBlockTransfer ctx layout p lib).fx =
          p.checkedEffectWithBlockTransfer ctx layout lib :=
        fx_ext_bt (fun f => by
          simp only [Walk.fx, Nested.flatWithBlockTransfer]
          cases (p.checkedEffectWithBlockTransfer ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithBlockTransfer) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithBlockTransfer) <$>
      (p.checkedEffectWithBlockTransfer ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithBlockTransfer_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithBlockTransfer_rec ctx p.signals (checkWithBlockTransfer ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithBlockTransfer_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynKWithBlockTransfer_sound (fun r f σ => checkWithBlockTransfer_memory ctx layout p r f σ)
          hK hB))
      (Walk.leaf_sound (checkWithBlockTransfer_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (checkWithBlockTransfer_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithBlockTransfer_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithBlockTransfer ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithBlockTransfer]
  | ok p => exact (walkWithBlockTransfer_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

private theorem dynKWithBlockTransfer_cut {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutInWithBlockTransfer ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithBlockTransfer p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynKWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) i B Wb after K
        vs).run f = .ok (g, r) →
      (∃ e, cutInWithBlockTransfer ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithBlockTransfer p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWithBlockTransfer_cut hK vs (fun w hw => hv w (by simp [hw]))
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterContWithBlockTransfer] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_bt h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStop_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stopWithBlockTransfer, unitWithBlockTransfer_stop (hv v (by simp)) hR hts hre]
        · simp [stopWithBlockTransfer, unitWithBlockTransfer_stop_nested (hv v (by simp)) hR htn]
      · cases h

theorem walkWithBlockTransfer_cut {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithBlockTransfer ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutInWithBlockTransfer ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stopWithBlockTransfer p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals) p.codeWithBlockTransfer
  · rw [walkWithBlockTransfer_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithBlockTransfer) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithBlockTransfer_ok hrun
    exact ⟨⟨e, by rw [cutInWithBlockTransfer_rest]; exact he⟩,
      fun s ss h => by simp [stopWithBlockTransfer, restWithBlockTransfer_head h]⟩
  · rw [walkWithBlockTransfer_nested hb] at h
    have key := walkLWithBlockTransfer_rec ctx p.signals (checkWithBlockTransfer ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutInWithBlockTransfer ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stopWithBlockTransfer p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_bt h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_bt hv h
        rw [hb] at h; exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynKWithBlockTransfer_cut hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_bt h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (checkWithBlockTransfer ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_bt h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithBlockTransfer_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithBlockTransfer ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWithBlockTransfer ctx layout (Nested.resume p r) f =
        .ok ((programWithBlockTransfer ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithBlockTransfer ctx layout p lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hw : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithBlockTransfer_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok
        ((cutInWithBlockTransfer ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithBlockTransfer_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithBlockTransfer ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithBlockTransfer ctx layout lib).next (.ok p) τ =
      (programWithBlockTransfer ctx layout lib).next (.ok p) σ := by
  have hs := walkWithBlockTransfer_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithBlockTransfer ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithBlockTransfer ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithBlockTransfer ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWithBlockTransfer ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD
      .finish =
    (cutInWithBlockTransfer ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWithBlockTransfer_memory]

theorem threadLaunchLibWithBlockTransfer_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLibWithBlockTransfer env σ threads body signals floats lib).program a.threadAgent =
      programWithBlockTransfer a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLibWithBlockTransfer, h, if_true]

theorem threadLaunchLibWithBlockTransfer_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWithBlockTransfer env σ threads body signals floats lib).program
      actor).segment pc).FootprintSound := by
  simp only [threadLaunchLibWithBlockTransfer]
  cases h : threads actor with
  | none => constructor <;> simp [blockedBlockTransfer]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithBlockTransfer_sound_lib (hk a h) (thread_allocsScoped _ _ _)
        a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedBlockTransfer]

theorem threadLaunchWithBlockTransfer_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithBlockTransfer env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithBlockTransfer]
  cases h : threads actor with
  | none => constructor <;> simp [blockedBlockTransfer]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithBlockTransfer_sound_lib (contractsSoundAt_libraryAt a.worker)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedBlockTransfer]

end Unroll

namespace Nested

theorem threadLaunchAtWithBlockTransfer_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithBlockTransfer plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithBlockTransfer a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLibWithBlockTransfer_program (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) h

theorem threadLaunchAtWithBlockTransfer_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithBlockTransfer plan env σ threads body signals floats).program
      actor).segment pc).FootprintSound :=
  Unroll.threadLaunchLibWithBlockTransfer_footprints (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

end Nested

/-! ## Part 5: Agreement Theorems (`GetBlockCut`, `PutBlockCut`, and Frozen `Cursor`/`Nested`/`Unroll`) -/

private theorem anyNestedList_append {P : Statement → Bool} :
    ∀ xs ys : List Statement,
      Macro.anyNestedList P (xs ++ ys) = (Macro.anyNestedList P xs || Macro.anyNestedList P ys)
  | [], ys => by simp [Macro.anyNestedList]
  | s :: xs, ys => by
    simp [Macro.anyNestedList, anyNestedList_append xs ys, Bool.or_assoc]

private theorem anyNestedList_takeWhile_false {P Q : Statement → Bool} :
    ∀ l : List Statement, Macro.anyNestedList P l = Bool.false →
      Macro.anyNestedList P (l.takeWhile Q) = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    cases hq : Q s
    · simp [List.takeWhile, hq, Macro.anyNestedList]
    · simp [List.takeWhile, hq, Macro.anyNestedList, h.1, anyNestedList_takeWhile_false ss h.2]

private theorem anyNestedList_dropWhile_false {P Q : Statement → Bool} :
    ∀ l : List Statement, Macro.anyNestedList P l = Bool.false →
      Macro.anyNestedList P (l.dropWhile Q) = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    cases hq : Q s
    · simp [List.dropWhile, hq, Macro.anyNestedList, h.1, h.2]
    · simp [List.dropWhile, hq, anyNestedList_dropWhile_false ss h.2]

private theorem anyNested_self_false {P : Statement → Bool} {s : Statement}
    (h : Macro.anyNested P s = Bool.false) : P s = Bool.false := by
  cases s <;> simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  all_goals first | exact h | exact h.1 | exact h.1.1

private theorem anyNested_congr {P Q : Statement → Bool} (h : ∀ s, P s = Q s) :
    ∀ s, Macro.anyNested P s = Macro.anyNested Q s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  have ihL : ∀ l : List Statement, sizeOf l < n → Macro.anyNestedList P l = Macro.anyNestedList Q l := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons x xs ihl =>
      intro hlt
      simp only [Macro.anyNestedList]
      have hx : sizeOf x < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      have hxs : sizeOf xs < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      rw [ih _ hx x rfl, ihl hxs]
  cases s with
  | branch c a b =>
    simp only [Macro.anyNested, h]
    have ha : sizeOf a < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    have hb : sizeOf b < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    rw [ihL a ha, ihL b hb]
  | loop bs it args body =>
    simp only [Macro.anyNested, h]
    rw [ihL body (by subst hn; simp only [Statement.loop.sizeOf_spec]; omega)]
  | kernel g bs body =>
    simp only [Macro.anyNested, h]
    rw [ihL body (by subst hn; simp only [Statement.kernel.sizeOf_spec]; omega)]
  | role r body =>
    simp only [Macro.anyNested, h]
    rw [ihL body (by subst hn; simp only [Statement.role.sizeOf_spec]; omega)]
  | whileLoop c body =>
    simp only [Macro.anyNested, h]
    rw [ihL body (by subst hn; simp only [Statement.whileLoop.sizeOf_spec]; omega)]
  | _ => exact h _

private theorem anyNestedList_congr {P Q : Statement → Bool} (h : ∀ s, P s = Q s) :
    ∀ l, Macro.anyNestedList P l = Macro.anyNestedList Q l
  | [] => rfl
  | s :: ss => by simp only [Macro.anyNestedList, anyNested_congr h s, anyNestedList_congr h ss]

private theorem anyNested_congr_of_no {R P Q : Statement → Bool}
    (h : ∀ s, R s = Bool.false → P s = Q s) :
    ∀ s, Macro.anyNested R s = Bool.false → Macro.anyNested P s = Macro.anyNested Q s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  have ihL : ∀ l : List Statement, sizeOf l < n → Macro.anyNestedList R l = Bool.false →
      Macro.anyNestedList P l = Macro.anyNestedList Q l := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons x xs ihl =>
      intro hlt hR
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hR ⊢
      have hx : sizeOf x < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      have hxs : sizeOf xs < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      rw [ih _ hx x rfl hR.1, ihl hxs hR.2]
  intro hR
  cases s with
  | branch c a b =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hR ⊢
    have ha : sizeOf a < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    have hb : sizeOf b < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    rw [h _ hR.1.1, ihL a ha hR.1.2, ihL b hb hR.2]
  | loop bs it args body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hR ⊢
    rw [h _ hR.1, ihL body (by subst hn; simp only [Statement.loop.sizeOf_spec]; omega) hR.2]
  | kernel g bs body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hR ⊢
    rw [h _ hR.1, ihL body (by subst hn; simp only [Statement.kernel.sizeOf_spec]; omega) hR.2]
  | role r body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hR ⊢
    rw [h _ hR.1, ihL body (by subst hn; simp only [Statement.role.sizeOf_spec]; omega) hR.2]
  | whileLoop c body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hR ⊢
    rw [h _ hR.1, ihL body (by subst hn; simp only [Statement.whileLoop.sizeOf_spec]; omega) hR.2]
  | _ => exact h _ hR

private theorem anyNestedList_congr_of_no {R P Q : Statement → Bool}
    (h : ∀ s, R s = Bool.false → P s = Q s) :
    ∀ l, Macro.anyNestedList R l = Bool.false →
      Macro.anyNestedList P l = Macro.anyNestedList Q l
  | [], _ => rfl
  | s :: ss, hR => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hR ⊢
    rw [anyNested_congr_of_no h s hR.1, anyNestedList_congr_of_no h ss hR.2]

private theorem replayable_no_putBlock {s : Statement} (h : Unroll.replayable s = Bool.true) :
    Macro.anyNested Cursor.isPutBlock s = Bool.false := by
  cases s with
  | assign dst v => rfl
  | _ => simp [Unroll.replayable] at h

private theorem replayable_no_getBlock {s : Statement} (h : Unroll.replayable s = Bool.true) :
    Macro.anyNested Cursor.isGetBlock s = Bool.false := by
  cases s with
  | assign dst v => rfl
  | _ => simp [Unroll.replayable] at h

private theorem anyNested_or_false {P Q : Statement → Bool} :
    ∀ s, Macro.anyNested P s = Bool.false → Macro.anyNested Q s = Bool.false →
      Macro.anyNested (fun u => P u || Q u) s = Bool.false := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  have ihL : ∀ l : List Statement, sizeOf l < n →
      Macro.anyNestedList P l = Bool.false → Macro.anyNestedList Q l = Bool.false →
      Macro.anyNestedList (fun u => P u || Q u) l = Bool.false := by
    intro l
    induction l with
    | nil => intro _ _ _; rfl
    | cons x xs ihl =>
      intro hlt hP hQ
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hP hQ ⊢
      have hx : sizeOf x < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      have hxs : sizeOf xs < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      exact ⟨ih _ hx x rfl hP.1 hQ.1, ihl hxs hP.2 hQ.2⟩
  intro hP hQ
  cases s with
  | branch c a b =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hP hQ ⊢
    have ha : sizeOf a < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    have hb : sizeOf b < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    exact ⟨⟨⟨hP.1.1, hQ.1.1⟩, ihL a ha hP.1.2 hQ.1.2⟩, ihL b hb hP.2 hQ.2⟩
  | loop bs it args body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hP hQ ⊢
    exact ⟨⟨hP.1, hQ.1⟩,
      ihL body (by subst hn; simp only [Statement.loop.sizeOf_spec]; omega) hP.2 hQ.2⟩
  | kernel g bs body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hP hQ ⊢
    exact ⟨⟨hP.1, hQ.1⟩,
      ihL body (by subst hn; simp only [Statement.kernel.sizeOf_spec]; omega) hP.2 hQ.2⟩
  | role r body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hP hQ ⊢
    exact ⟨⟨hP.1, hQ.1⟩,
      ihL body (by subst hn; simp only [Statement.role.sizeOf_spec]; omega) hP.2 hQ.2⟩
  | whileLoop c body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hP hQ ⊢
    exact ⟨⟨hP.1, hQ.1⟩,
      ihL body (by subst hn; simp only [Statement.whileLoop.sizeOf_spec]; omega) hP.2 hQ.2⟩
  | _ => simp [Macro.anyNested] at hP hQ ⊢; exact ⟨hP, hQ⟩

private theorem anyNestedList_or_false {P Q : Statement → Bool} :
    ∀ l, Macro.anyNestedList P l = Bool.false → Macro.anyNestedList Q l = Bool.false →
      Macro.anyNestedList (fun u => P u || Q u) l = Bool.false
  | [], _, _ => rfl
  | s :: ss, hP, hQ => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hP hQ ⊢
    exact ⟨anyNested_or_false s hP.1 hQ.1, anyNestedList_or_false ss hP.2 hQ.2⟩

private theorem no_hasLoopBT_of_no_isBT :
    ∀ s, Macro.anyNested (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) s = Bool.false →
      Macro.anyNested Unroll.hasLoopBlockTransfer s = Bool.false := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  have ihL : ∀ l : List Statement, sizeOf l < n →
      Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) l = Bool.false →
      Macro.anyNestedList Unroll.hasLoopBlockTransfer l = Bool.false := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons x xs ihl =>
      intro hlt hno
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno ⊢
      have hx : sizeOf x < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      have hxs : sizeOf xs < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      exact ⟨ih _ hx x rfl hno.1, ihl hxs hno.2⟩
  intro hno
  cases s with
  | branch c a b =>
    simp only [Macro.anyNested, Unroll.hasLoopBlockTransfer, Bool.or_eq_false_iff] at hno ⊢
    have ha : sizeOf a < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    have hb : sizeOf b < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    exact ⟨⟨trivial, ihL a ha hno.1.2⟩, ihL b hb hno.2⟩
  | loop bs it args body =>
    simp only [Macro.anyNested, Unroll.hasLoopBlockTransfer, Bool.or_eq_false_iff] at hno ⊢
    exact ⟨hno.2, ihL body (by subst hn; simp only [Statement.loop.sizeOf_spec]; omega) hno.2⟩
  | kernel g bs body =>
    simp only [Macro.anyNested, Unroll.hasLoopBlockTransfer, Bool.or_eq_false_iff] at hno ⊢
    exact ⟨trivial, ihL body (by subst hn; simp only [Statement.kernel.sizeOf_spec]; omega) hno.2⟩
  | role r body =>
    simp only [Macro.anyNested, Unroll.hasLoopBlockTransfer, Bool.or_eq_false_iff] at hno ⊢
    exact ⟨trivial, ihL body (by subst hn; simp only [Statement.role.sizeOf_spec]; omega) hno.2⟩
  | whileLoop c body =>
    simp only [Macro.anyNested, Unroll.hasLoopBlockTransfer, Bool.or_eq_false_iff] at hno ⊢
    exact ⟨trivial, ihL body (by subst hn; simp only [Statement.whileLoop.sizeOf_spec]; omega) hno.2⟩
  | _ => rfl

private theorem noList_hasLoopBT_of_no_isBT :
    ∀ l, Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) l = Bool.false →
      Macro.anyNestedList Unroll.hasLoopBlockTransfer l = Bool.false
  | [], _ => rfl
  | s :: ss, hno => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno ⊢
    exact ⟨no_hasLoopBT_of_no_isBT s hno.1, noList_hasLoopBT_of_no_isBT ss hno.2⟩

private theorem replayable_no_isBT {s : Statement} (h : Unroll.replayable s = Bool.true) :
    Macro.anyNested (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) s = Bool.false :=
  anyNested_or_false s (replayable_no_putBlock h) (replayable_no_getBlock h)

private theorem units_no_hasLoopBT {i : Name} {B : List Statement}
    (hB : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) B = Bool.false) :
    ∀ vs : List Nat, Macro.anyNestedList Unroll.hasLoopBlockTransfer (Unroll.units i B vs) = Bool.false
  | [] => rfl
  | v :: vs => by
    simp only [Unroll.units, List.map_cons, Macro.anyNestedList, Bool.or_eq_false_iff]
    refine ⟨?_, units_no_hasLoopBT hB vs⟩
    show (Unroll.hasLoopBlockTransfer (Unroll.unit i v B) ||
      Macro.anyNestedList Unroll.hasLoopBlockTransfer B) = Bool.false
    simp [Unroll.unit, Unroll.hasLoopBlockTransfer, hB, noList_hasLoopBT_of_no_isBT B hB]

private theorem replayable_all_no {P : Statement → Bool}
    (hP : ∀ s, Unroll.replayable s = Bool.true → Macro.anyNested P s = Bool.false) :
    ∀ Rb : List Statement, Rb.all Unroll.replayable = Bool.true →
      Macro.anyNestedList P Rb = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp [Macro.anyNestedList, hP s h.1, replayable_all_no hP ss h.2]

private theorem units_no {P : Statement → Bool}
    (hloop : ∀ i v B, P (Unroll.unit i v B) = Bool.false) {i : Name} {B : List Statement}
    (hB : Macro.anyNestedList P B = Bool.false) :
    ∀ vs : List Nat, Macro.anyNestedList P (Unroll.units i B vs) = Bool.false
  | [] => rfl
  | v :: vs => by
    simp only [Unroll.units, List.map_cons, Macro.anyNestedList, Bool.or_eq_false_iff]
    refine ⟨?_, units_no hloop hB vs⟩
    show (P (Unroll.unit i v B) || Macro.anyNestedList P B) = Bool.false
    simp [hloop i v B, hB]

private theorem scopeW_congr_bt {i : Name} {v : Nat} {W₁ W₂ : Walk}
    {κ₁ κ₂ : Expr.Frame → List Statement → Walk} (hW : W₁ = W₂)
    (hκ : ∀ f g r, W₁.run (Unroll.enter f i v) = .ok (g, r) → κ₁ g r = κ₂ g r) :
    Unroll.scopeW i v W₁ κ₁ = Unroll.scopeW i v W₂ κ₂ := by
  subst hW
  apply walk_ext_bt <;> intro f
  · simp only [Unroll.scopeW]; cases hw : W₁.run (Unroll.enter f i v) with
    | error _ => rfl
    | ok gr => simp only [Bind.bind, Except.bind, hκ f gr.1 gr.2 hw]
  · simp only [Unroll.scopeW]; cases hw : W₁.run (Unroll.enter f i v) with
    | error _ => rfl
    | ok gr => simp only [hκ f gr.1 gr.2 hw]
  · simp only [Unroll.scopeW]; cases hw : W₁.run (Unroll.enter f i v) with
    | error _ => rfl
    | ok gr => simp only [hκ f gr.1 gr.2 hw]

private theorem dynKWithBlockTransfer_preserves_no {P : Statement → Bool}
    (hR : ∀ s, Unroll.replayable s = Bool.true → Macro.anyNested P s = Bool.false)
    (hloop : ∀ i v B, P (Unroll.unit i v B) = Bool.false)
    {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hB : Macro.anyNestedList P B = Bool.false)
    (hafter : Macro.anyNestedList P after = Bool.false)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → Macro.anyNestedList P r = Bool.false)
    (hK : ∀ f g r, K.run f = .ok (g, r) → Macro.anyNestedList P r = Bool.false) :
    ∀ vs f g r,
      (Unroll.dynKWithBlockTransfer ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      Macro.anyNestedList P r = Bool.false
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    have hno₁ := hWb _ _ _ hr₁
    cases r₁ with
    | nil =>
      exact dynKWithBlockTransfer_preserves_no hR hloop hB hafter hWb hK vs
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [Unroll.iterContWithBlockTransfer] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨-, -, rfl⟩ := leaf_ok_bt h
        obtain ⟨Rb, g', rfl, hRb, -⟩ := Unroll.scopeStop_spec hB'
        simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
        refine ⟨?_, by rw [anyNestedList_append, units_no hloop hB vs, hafter]; rfl⟩
        show (P (Unroll.unit i v (Rb ++ t :: S)) || Macro.anyNestedList P (Rb ++ t :: S)) = Bool.false
        rw [hloop, anyNestedList_append, replayable_all_no hR Rb hRb, hno₁]
        rfl
      · cases h

private theorem walkLWithBlockTransfer_preserves_no {P : Statement → Bool}
    (hR : ∀ s, Unroll.replayable s = Bool.true → Macro.anyNested P s = Bool.false)
    (hloop : ∀ i v B, P (Unroll.unit i v B) = Bool.false)
    (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K,
      Macro.anyNestedList P l = Bool.false →
      Macro.anyNestedList P after = Bool.false →
      (∀ f g r, K.run f = .ok (g, r) → Macro.anyNestedList P r = Bool.false) →
      ∀ f g r, (Unroll.walkLWithBlockTransfer ctx signals chk l after K lib).run f = .ok (g, r) →
        Macro.anyNestedList P r = Bool.false := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
    have hss_a : Macro.anyNestedList P (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hl.2, ha]; rfl
    have hssK : ∀ f' g' r',
        (Unroll.walkLWithBlockTransfer ctx signals chk ss after K lib).run f' = .ok (g', r') →
        Macro.anyNestedList P r' = Bool.false :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha hK
    simp only [Unroll.walkLWithBlockTransfer] at hrun
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
      simp only [Unroll.walkSWithBlockTransfer] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrun
        simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a]
      · split at hrun
        · obtain ⟨b, -, hb⟩ := cond_ok_bt (fun v hv => by
            cases v with
            | boolean b => exact absurd rfl (hv b)
            | _ => rfl) hrun
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hl.1.2 hss_a hssK f g r hb
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hl.1.1.2 hss_a hssK f g r hb
        · obtain ⟨g₁, -, h⟩ := Expr.bind_ok hrun
          exact hssK g₁ g r h
    case loop bs it args body =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
      simp only [Unroll.walkSWithBlockTransfer, Unroll.plainWithBlockTransfer] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrun
        simp [Macro.anyNestedList, Macro.anyNested, hl.1.1, hl.1.2, hss_a]
      · split at hrun
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold Unroll.dynamicCellsWithBlockTransfer? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons rg rgs =>
                  cases rgs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWb : ∀ f' g' r',
              (Unroll.walkLWithBlockTransfer ctx signals chk B' [] (.leaf (chk []) []) lib).run f' =
                .ok (g', r') → Macro.anyNestedList P r' = Bool.false :=
            ih (sizeOf B')
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              B' rfl [] _ hl.1.2 rfl (fun _ _ _ hl' => by
                obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          obtain ⟨vs, -, hvs⟩ := Expr.bind_ok hrun
          exact dynKWithBlockTransfer_preserves_no hR hloop hl.1.2 hss_a hWb hssK vs f g r hvs
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok hrun
            exact hssK g₁ g r h
    all_goals
      simp only [Unroll.walkSWithBlockTransfer, Unroll.plainWithBlockTransfer] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrun
        simp [Macro.anyNestedList, hl.1, hss_a]
      · split at hrun
        · rename_i l' i' B' hdyn
          simp [Unroll.dynamicCellsWithBlockTransfer?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok hrun
            exact hssK g₁ g r h

private theorem dynKWithBlockTransfer_preserves_noLoopBT
    {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hB : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) B = Bool.false)
    (hafter : Macro.anyNestedList Unroll.hasLoopBlockTransfer after = Bool.false)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) →
      Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) r = Bool.false)
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      Macro.anyNestedList Unroll.hasLoopBlockTransfer r = Bool.false) :
    ∀ vs f g r,
      (Unroll.dynKWithBlockTransfer ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      Macro.anyNestedList Unroll.hasLoopBlockTransfer r = Bool.false
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    have hno₁ := hWb _ _ _ hr₁
    cases r₁ with
    | nil =>
      exact dynKWithBlockTransfer_preserves_noLoopBT hB hafter hWb hK vs
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [Unroll.iterContWithBlockTransfer] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨-, -, rfl⟩ := leaf_ok_bt h
        obtain ⟨Rb, g', rfl, hRb, -⟩ := Unroll.scopeStop_spec hB'
        have hbody : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u)
            (Rb ++ t :: S) = Bool.false := by
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_isBT) Rb hRb, hno₁]
          rfl
        simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
        refine ⟨?_, by rw [anyNestedList_append, units_no_hasLoopBT hB vs, hafter]; rfl⟩
        show (Unroll.hasLoopBlockTransfer (Unroll.unit i v (Rb ++ t :: S)) ||
          Macro.anyNestedList Unroll.hasLoopBlockTransfer (Rb ++ t :: S)) = Bool.false
        simp [Unroll.unit, Unroll.hasLoopBlockTransfer, hbody,
          noList_hasLoopBT_of_no_isBT _ hbody]
      · cases h

private theorem walkLWithBlockTransfer_preserves_noLoopBT
    (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K,
      Macro.anyNestedList Unroll.hasLoopBlockTransfer l = Bool.false →
      Macro.anyNestedList Unroll.hasLoopBlockTransfer after = Bool.false →
      (∀ f g r, K.run f = .ok (g, r) →
        Macro.anyNestedList Unroll.hasLoopBlockTransfer r = Bool.false) →
      ∀ f g r, (Unroll.walkLWithBlockTransfer ctx signals chk l after K lib).run f = .ok (g, r) →
        Macro.anyNestedList Unroll.hasLoopBlockTransfer r = Bool.false := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
    have hss_a : Macro.anyNestedList Unroll.hasLoopBlockTransfer (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hl.2, ha]; rfl
    have hssK := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K hl.2 ha hK
    simp only [Unroll.walkLWithBlockTransfer] at hrun
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
      simp only [Unroll.walkSWithBlockTransfer] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrun
        simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a]
      · split at hrun
        · obtain ⟨b, -, hb⟩ := cond_ok_bt (fun v hv => by
            cases v with
            | boolean b => exact absurd rfl (hv b)
            | _ => rfl) hrun
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hl.1.2 hss_a hssK f g r hb
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hl.1.1.2 hss_a hssK f g r hb
        · obtain ⟨g₁, -, h⟩ := Expr.bind_ok hrun
          exact hssK g₁ g r h
    case loop bs it args body =>
      simp only [Macro.anyNested, Unroll.hasLoopBlockTransfer, Bool.or_eq_false_iff] at hl
      simp only [Unroll.walkSWithBlockTransfer, Unroll.plainWithBlockTransfer] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrun
        simp [Macro.anyNestedList, Macro.anyNested, Unroll.hasLoopBlockTransfer, hl.1.1, hl.1.2, hss_a]
      · split at hrun
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold Unroll.dynamicCellsWithBlockTransfer? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons rg rgs =>
                  cases rgs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWb : ∀ f' g' r',
              (Unroll.walkLWithBlockTransfer ctx signals chk B' [] (.leaf (chk []) []) lib).run f' =
                .ok (g', r') →
              Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) r' =
                Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_isBT)
              (fun _ _ _ => rfl) ctx signals chk lib B' [] _ hl.1.1 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          obtain ⟨vs, -, hvs⟩ := Expr.bind_ok hrun
          exact dynKWithBlockTransfer_preserves_noLoopBT hl.1.1 hss_a hWb hssK vs f g r hvs
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok hrun
            exact hssK g₁ g r h
    all_goals
      simp only [Unroll.walkSWithBlockTransfer, Unroll.plainWithBlockTransfer] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrun
        simp [Macro.anyNestedList, hl.1, hss_a]
      · split at hrun
        · rename_i l' i' B' hdyn
          simp [Unroll.dynamicCellsWithBlockTransfer?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok hrun
            exact hssK g₁ g r h

/-! ### 5A. Agreement with `GetBlockCut` (when no `T.put_block`) -/

namespace Cursor

theorem codeWithBlockTransfer_eq_getBlock (p : Cursor) :
    p.codeWithBlockTransfer = p.codeWithGetBlock := by
  unfold codeWithBlockTransfer codeWithGetBlock
  congr 1; funext s
  rw [siteWithBlockTransfer_eq_siteWithGetBlock]

theorem restWithBlockTransfer_eq_getBlock (p : Cursor) :
    p.restWithBlockTransfer = p.restWithGetBlock := by
  unfold restWithBlockTransfer restWithGetBlock
  congr 1; funext s
  rw [siteWithBlockTransfer_eq_siteWithGetBlock]

theorem prefixWithBlockTransfer_eq_getBlock (p : Cursor) :
    p.prefixWithBlockTransfer = p.localPrefixWithGetBlock := by
  unfold prefixWithBlockTransfer localPrefixWithGetBlock
  rw [codeWithBlockTransfer_eq_getBlock,
    anyNestedList_congr (siteWithBlockTransfer_eq_siteWithGetBlock p.signals)]

theorem effectWithBlockTransfer_eq_getBlock (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    p.effectWithBlockTransfer ctx lib = p.effectWithGetBlock ctx lib := by
  unfold effectWithBlockTransfer effectWithGetBlock
  rw [prefixWithBlockTransfer_eq_getBlock]
  rfl

/-- On any statement other than `T.put_block`, `resolveCutWithBlockTransfer` agrees with
`resolveCutWithGetBlock`. -/
theorem resolveCutWithBlockTransfer_eq_getBlock (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : isPutBlock s = Bool.false) :
    q.resolveCutWithBlockTransfer s a layout = q.resolveCutWithGetBlock s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hp : fn = `T.put_block
    · subst hp; simp [isPutBlock] at h
    · by_cases hg : fn = `T.get_block
      · subst hg; rfl
      · simp [resolveCutWithBlockTransfer, resolveCutWithGetBlock, hp, hg]
  | _ => rfl

/-- When `p.todo` contains no `T.put_block`, `cutAfterWithBlockTransfer` agrees with
`cutAfterWithGetBlock`. -/
theorem cutAfterWithBlockTransfer_eq_getBlock (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (hno : Macro.anyNestedList isPutBlock p.todo = Bool.false) :
    p.cutAfterWithBlockTransfer ctx layout f = p.cutAfterWithGetBlock ctx layout f := by
  unfold cutAfterWithBlockTransfer cutAfterWithGetBlock
  rw [restWithBlockTransfer_eq_getBlock]
  cases p.terminal with
  | some _ => cases p.restWithGetBlock <;> rfl
  | none =>
    cases hr : p.restWithGetBlock with
    | nil => rfl
    | cons s ss =>
      have hrest : Macro.anyNestedList isPutBlock (s :: ss) = Bool.false := by
        rw [← hr]; exact anyNestedList_dropWhile_false p.todo hno
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hrest
      exact resolveCutWithBlockTransfer_eq_getBlock _ s _ _ (anyNested_self_false hrest.1)

/-- When `p.todo` contains no `T.put_block`, `Cursor.programWithBlockTransfer` agrees with
`Cursor.programWithGetBlock` on `.ok p`. -/
theorem programWithBlockTransfer_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : Macro.anyNestedList isPutBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (programWithGetBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (programWithGetBlock ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfterWithGetBlock ctx layout :=
    funext fun f => cutAfterWithBlockTransfer_eq_getBlock ctx p layout f hno
  constructor
  · show (p.checkedEffectWithBlockTransfer ctx layout lib).segment ctx _ =
      (p.checkedEffectWithGetBlock ctx layout lib).segment ctx _
    simp only [checkedEffectWithBlockTransfer, checkedEffectWithGetBlock,
      effectWithBlockTransfer_eq_getBlock ctx p lib, hcut]
  · intro σ
    show (((p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>=
        p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish) =
      (((p.effectWithGetBlock ctx lib).run (p.frame σ) >>=
        p.cutAfterWithGetBlock ctx layout).toOption.getD .finish)
    rw [effectWithBlockTransfer_eq_getBlock ctx p lib, hcut]

end Cursor

namespace Nested

private theorem walkLWithBlockTransfer_eq_getBlock (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂,
      Macro.anyNestedList Cursor.isPutBlock l = Bool.false →
      Macro.anyNestedList Cursor.isPutBlock after = Bool.false →
      K₁ = K₂ →
      walkLWithBlockTransfer ctx signals chk₁ l after K₁ lib =
        walkLWithGetBlock ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  subst hK
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
    have hss_a : Macro.anyNestedList Cursor.isPutBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hl.2, ha]; rfl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K₁ K₁ hl.2 ha rfl
    simp only [walkLWithBlockTransfer, walkLWithGetBlock]
    rw [hss]
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
      simp only [walkSWithBlockTransfer, walkSWithGetBlock,
        Cursor.siteWithBlockTransfer_eq_siteWithGetBlock,
        anyNestedList_congr (Cursor.siteWithBlockTransfer_eq_siteWithGetBlock signals)]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after)) (by
          simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a])]
      · split
        · congr 1; funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hl.1.2 hss_a rfl
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hl.1.1.2 hss_a rfl
          | _ => rfl
        · rfl
    all_goals
      simp only [walkSWithBlockTransfer, walkSWithGetBlock,
        plainWithBlockTransfer, plainWithGetBlock,
        Cursor.siteWithBlockTransfer_eq_siteWithGetBlock,
        anyNested_congr (Cursor.siteWithBlockTransfer_eq_siteWithGetBlock signals)]
      split
      · rw [hchk (_ :: (ss ++ after)) (by simp [Macro.anyNestedList, hl.1, hss_a])]
      · rfl

theorem walkWithBlockTransfer_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false) :
    walkWithBlockTransfer ctx layout p lib = walkWithGetBlock ctx layout p lib := by
  unfold walkWithBlockTransfer walkWithGetBlock
  rw [Cursor.codeWithBlockTransfer_eq_getBlock,
    anyNestedList_congr (Cursor.siteWithBlockTransfer_eq_siteWithGetBlock p.signals)]
  split
  · have hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
        checkWithBlockTransfer ctx layout p r = checkWithGetBlock ctx layout p r := by
      intro r hr; funext f
      simp only [checkWithBlockTransfer, checkWithGetBlock]
      rw [Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx (resume p r) layout f hr]
    rw [hchk [] rfl]
    congr 1
    exact walkLWithBlockTransfer_eq_getBlock ctx p.signals _ _ lib hchk p.todo [] _ _ hno rfl rfl
  · unfold flatWithBlockTransfer flatWithGetBlock
    have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfterWithGetBlock ctx layout :=
      funext fun f => Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx p layout f hno
    simp only [Cursor.restWithBlockTransfer_eq_getBlock, Cursor.checkedEffectWithBlockTransfer,
      Cursor.checkedEffectWithGetBlock, Cursor.effectWithBlockTransfer_eq_getBlock ctx p lib, hcut]

theorem programWithBlockTransfer_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (programWithGetBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (programWithGetBlock ctx layout lib).next (.ok p) σ := by
  have hw := walkWithBlockTransfer_eq_getBlock ctx layout p lib hno
  constructor
  · show (walkWithBlockTransfer ctx layout p lib).fx.segment ctx _ =
      (walkWithGetBlock ctx layout p lib).fx.segment ctx _
    rw [hw]
  · intro σ
    show ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish =
      ((walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithGetBlock ctx layout fr.1).toOption.getD .finish
    cases hrun : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error e => rw [← hw, hrun]; rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hrun' : (walkWithGetBlock ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
        rw [← hw]; exact hrun
      rw [hrun']
      have hr : Macro.anyNestedList Cursor.isPutBlock r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat_lib lib hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hno
        · rw [walkWithBlockTransfer_nested_lib lib hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          have hpres : ∀ l after K,
              Macro.anyNestedList Cursor.isPutBlock l = Bool.false →
              Macro.anyNestedList Cursor.isPutBlock after = Bool.false →
              (∀ f' g' r', K.run f' = .ok (g', r') →
                Macro.anyNestedList Cursor.isPutBlock r' = Bool.false) →
              ∀ f' g' r',
                (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) l
                  after K lib).run f' = .ok (g', r') →
                Macro.anyNestedList Cursor.isPutBlock r' = Bool.false := by
            intro l
            induction hn' : sizeOf l using Nat.strong_induction_on generalizing l with
            | _ n ih =>
            intro after K hl ha hK f' g' r' hrw
            cases l with
            | nil => exact hK f' g' r' hrw
            | cons s ss =>
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
              have hss_a : Macro.anyNestedList Cursor.isPutBlock (ss ++ after) = Bool.false := by
                rw [anyNestedList_append, hl.2, ha]; rfl
              have hssK := ih (sizeOf ss)
                (by subst hn'; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha hK
              simp only [walkLWithBlockTransfer] at hrw
              cases s
              case branch c yes no =>
                simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
                simp only [walkSWithBlockTransfer] at hrw
                split at hrw
                · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrw
                  simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a]
                · split at hrw
                  · obtain ⟨b, -, hb'⟩ := cond_ok_bt (fun v hv => by
                      cases v with
                      | boolean b => exact absurd rfl (hv b)
                      | _ => rfl) hrw
                    cases b
                    · exact ih (sizeOf no)
                        (by subst hn'; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                        no rfl (ss ++ after) _ hl.1.2 hss_a hssK f' g' r' hb'
                    · exact ih (sizeOf yes)
                        (by subst hn'; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                        yes rfl (ss ++ after) _ hl.1.1.2 hss_a hssK f' g' r' hb'
                  · obtain ⟨g₂, -, h₂⟩ := Expr.bind_ok hrw
                    exact hssK g₂ g' r' h₂
              all_goals
                simp only [walkSWithBlockTransfer, plainWithBlockTransfer] at hrw
                split at hrw
                · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrw
                  simp [Macro.anyNestedList, hl.1, hss_a]
                · split at hrw
                  · cases hrw
                  · obtain ⟨g₂, -, h₂⟩ := Expr.bind_ok hrw
                    exact hssK g₂ g' r' h₂
          exact hpres p.todo [] _ hno rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      show ((resume p r).cutAfterWithBlockTransfer ctx layout f).toOption.getD .finish =
        ((resume p r).cutAfterWithGetBlock ctx layout f).toOption.getD .finish
      rw [Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx (resume p r) layout f hr]

end Nested

namespace Unroll

theorem unitHeadWithBlockTransfer_eq_getBlock (signals : List Name) (s : Statement) :
    unitHeadWithBlockTransfer? signals s = unitHeadWithGetBlock? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithBlockTransfer?
  split
  · rename_i i v w body
    rw [unitHeadWithGetBlock?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hmem : t ∈ body := by
        have h1 : t ∈ body.dropWhile replayable := by rw [hdrop]; simp
        rw [← List.takeWhile_append_dropWhile (p := replayable) (l := body)]
        exact List.mem_append_right _ h1
      have hlt : sizeOf t < n := by
        have hlt' := List.sizeOf_lt_of_mem hmem
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [Cursor.siteWithBlockTransfer_eq_siteWithGetBlock, ih _ hlt t rfl]
  · rename_i hne
    unfold unitHeadWithGetBlock?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

theorem stopWithBlockTransfer_eq_getBlock (signals : List Name) (s : Statement) :
    stopWithBlockTransfer signals s = stopWithGetBlock signals s := by
  simp only [stopWithBlockTransfer, stopWithGetBlock,
    Cursor.siteWithBlockTransfer_eq_siteWithGetBlock, unitHeadWithBlockTransfer_eq_getBlock]

theorem dynamicCellsWithBlockTransfer_eq_getBlock (cells signals : List Name) (s : Statement) :
    dynamicCellsWithBlockTransfer? cells signals s = dynamicCellsWithGetBlock? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithBlockTransfer?, dynamicCellsWithGetBlock?,
      anyNestedList_congr (stopWithBlockTransfer_eq_getBlock signals)]
    rfl
  | _ => rfl

theorem cutInWithBlockTransfer_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (hno : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoLoop : Macro.anyNestedList hasLoopBlockTransfer p.todo = Bool.false) :
    cutInWithBlockTransfer ctx layout p f = cutInWithGetBlock ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithBlockTransfer, cutInWithGetBlock]
  cases hterm : p.terminal with
  | some _ => exact Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx p layout f hno
  | none =>
    cases htodo : p.todo with
    | nil => exact Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx p layout f hno
    | cons s ss =>
      dsimp only
      rw [unitHeadWithBlockTransfer_eq_getBlock]
      cases hu : unitHeadWithGetBlock? p.signals s with
      | none => exact Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx p layout f hno
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithGetBlock_spec hu
        rw [htodo] at hno hnoLoop
        simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno hnoLoop
        have hloopS : hasLoopBlockTransfer s = Bool.false := anyNested_self_false hnoLoop.1
        have hbody : Macro.anyNestedList Cursor.isPutBlock (Rb ++ t :: S) = Bool.false := by
          have hs' := hno.1
          rw [hspec.1] at hs'
          simp only [unit, Macro.anyNested, Bool.or_eq_false_iff] at hs'
          exact hs'.2
        have hbodyL : Macro.anyNestedList hasLoopBlockTransfer (Rb ++ t :: S) = Bool.false := by
          have hs' := hnoLoop.1
          rw [hspec.1] at hs'
          simp only [unit, Macro.anyNested, Bool.or_eq_false_iff] at hs'
          exact hs'.2
        rw [anyNestedList_append, Bool.or_eq_false_iff] at hbody hbodyL
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            rw [hloopS]
            simp only [Bool.false_eq_true, ↓reduceIte]
            rw [unitHeadWithBlockTransfer_eq_getBlock]
            by_cases ht : (unitHeadWithGetBlock? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_bt' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g hbody.2 hbodyL.2 rfl]
              cases cutInWithGetBlock ctx layout (Cursor.start g (t :: S) p.signals) g with
              | error _ => rfl
              | ok nxt => cases nxt <;> rfl
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              have htno : Cursor.isPutBlock t = Bool.false := by
                simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hbody
                exact anyNested_self_false hbody.2.1
              rw [Cursor.resolveCutWithBlockTransfer_eq_getBlock _ t _ _ htno]
              cases (Cursor.start g S p.signals).resolveCutWithGetBlock t ctx.agent layout with
              | error _ => rfl
              | ok nxt => cases nxt <;> rfl

private theorem dynKWithBlockTransfer_eq_getBlock (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer r = Bool.false → chk₁ r = chk₂ r)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : Macro.anyNestedList Cursor.isPutBlock B = Bool.false)
    (hBbt : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) B = Bool.false)
    (ha : Macro.anyNestedList Cursor.isPutBlock after = Bool.false)
    (haL : Macro.anyNestedList hasLoopBlockTransfer after = Bool.false)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → Macro.anyNestedList Cursor.isPutBlock r = Bool.false)
    (hWbbt : ∀ f g r, Wb.run f = .ok (g, r) →
      Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) r = Bool.false) :
    ∀ vs,
      dynKWithBlockTransfer ctx signals chk₁ i B Wb after K vs =
        dynKWithGetBlock ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    simp only [dynKWithBlockTransfer, dynKWithGetBlock]
    refine scopeW_congr_bt rfl fun f g r hr => ?_
    have hno := hWb _ g r hr
    have hnobt := hWbbt _ g r hr
    cases r with
    | nil =>
      exact dynKWithBlockTransfer_eq_getBlock ctx signals chk₁ chk₂ hchk i B Wb after K
        hB hBbt ha haL hWb hWbbt vs
    | cons t S =>
      simp only [iterContWithBlockTransfer, iterContWithGetBlock,
        Cursor.siteWithBlockTransfer_eq_siteWithGetBlock, unitHeadWithBlockTransfer_eq_getBlock]
      split
      · refine walk_cond_congr_bt fun h B' hB' => ?_
        obtain ⟨Rb, g', rfl, hRb, -⟩ := scopeStop_spec hB'
        have hno' : Macro.anyNestedList Cursor.isPutBlock
            (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) = Bool.false := by
          simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
          refine ⟨?_, by rw [anyNestedList_append, units_no (fun _ _ _ => rfl) hB vs, ha]; rfl⟩
          show (Cursor.isPutBlock (unit i v (Rb ++ t :: S)) ||
            Macro.anyNestedList Cursor.isPutBlock (Rb ++ t :: S)) = Bool.false
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_putBlock) Rb hRb, hno]
          rfl
        have hbodybt : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u)
            (Rb ++ t :: S) = Bool.false := by
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_isBT) Rb hRb, hnobt]
          rfl
        have hnoL' : Macro.anyNestedList hasLoopBlockTransfer
            (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) = Bool.false := by
          simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
          refine ⟨?_, by rw [anyNestedList_append, units_no_hasLoopBT hBbt vs, haL]; rfl⟩
          show (hasLoopBlockTransfer (unit i v (Rb ++ t :: S)) ||
            Macro.anyNestedList hasLoopBlockTransfer (Rb ++ t :: S)) = Bool.false
          simp [unit, hasLoopBlockTransfer, hbodybt, noList_hasLoopBT_of_no_isBT _ hbodybt]
        rw [hchk _ hno' hnoL']
      · rfl

private theorem walkLWithBlockTransfer_eq_getBlock (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂,
      Macro.anyNestedList Cursor.isPutBlock l = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer l = Bool.false →
      Macro.anyNestedList Cursor.isPutBlock after = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer after = Bool.false →
      K₁ = K₂ →
      walkLWithBlockTransfer ctx signals chk₁ l after K₁ lib =
        walkLWithGetBlock ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl hlL ha haL hK
  subst hK
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl hlL
    have hss_a : Macro.anyNestedList Cursor.isPutBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hl.2, ha]; rfl
    have hss_aL : Macro.anyNestedList hasLoopBlockTransfer (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hlL.2, haL]; rfl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K₁ K₁ hl.2 hlL.2 ha haL rfl
    simp only [walkLWithBlockTransfer, walkLWithGetBlock]
    rw [hss]
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl hlL
      simp only [walkSWithBlockTransfer, walkSWithGetBlock,
        stopWithBlockTransfer_eq_getBlock,
        anyNestedList_congr (stopWithBlockTransfer_eq_getBlock signals)]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a])
          (by simp [Macro.anyNestedList, Macro.anyNested, hlL.1.1.1, hlL.1.1.2, hlL.1.2, hss_aL])]
      · split
        · congr 1; funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hl.1.2 hlL.1.2 hss_a hss_aL rfl
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hl.1.1.2 hlL.1.1.2 hss_a hss_aL rfl
          | _ => rfl
        · rfl
    case loop bs it args body =>
      simp only [Macro.anyNested, hasLoopBlockTransfer, Bool.or_eq_false_iff] at hl hlL
      simp only [walkSWithBlockTransfer, walkSWithGetBlock,
        plainWithBlockTransfer, plainWithGetBlock,
        stopWithBlockTransfer_eq_getBlock, dynamicCellsWithBlockTransfer_eq_getBlock,
        anyNested_congr (stopWithBlockTransfer_eq_getBlock signals)]
      split
      · rw [hchk (.loop bs it args body :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hl.1.1, hl.1.2, hss_a])
          (by simp [Macro.anyNestedList, Macro.anyNested, hasLoopBlockTransfer, hlL.1.1, hlL.1.2, hss_aL])]
      · cases hdyn : dynamicCellsWithGetBlock? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some x =>
          obtain ⟨l', i', B'⟩ := x
          dsimp only
          have hBeq : B' = body := by
            unfold dynamicCellsWithGetBlock? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons rg rgs =>
                  cases rgs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWb_eq := ih (sizeOf B')
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            B' rfl [] (.leaf (chk₁ []) []) (.leaf (chk₂ []) []) hl.1.2 hlL.1.2 rfl rfl
            (by rw [hchk [] rfl rfl])
          have hWb_pres : ∀ f' g' r',
              (walkLWithBlockTransfer ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib).run f' =
                .ok (g', r') → Macro.anyNestedList Cursor.isPutBlock r' = Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_putBlock)
              (fun _ _ _ => rfl) ctx signals chk₁ lib B' [] _ hl.1.2 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          have hWb_bt : ∀ f' g' r',
              (walkLWithBlockTransfer ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib).run f' =
                .ok (g', r') →
              Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) r' =
                Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_isBT)
              (fun _ _ _ => rfl) ctx signals chk₁ lib B' [] _ hlL.1.1 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          rw [← hWb_eq]
          congr 1; funext vs
          exact dynKWithBlockTransfer_eq_getBlock ctx signals chk₁ chk₂ hchk i' B' _ (ss ++ after) _
            hl.1.2 hlL.1.1 hss_a hss_aL hWb_pres hWb_bt vs
    all_goals
      simp only [walkSWithBlockTransfer, walkSWithGetBlock,
        plainWithBlockTransfer, plainWithGetBlock,
        stopWithBlockTransfer_eq_getBlock, dynamicCellsWithBlockTransfer_eq_getBlock,
        anyNested_congr (stopWithBlockTransfer_eq_getBlock signals)]
      split
      · rw [hchk (_ :: (ss ++ after))
          (by simp [Macro.anyNestedList, hl.1, hss_a])
          (by simp [Macro.anyNestedList, hlL.1, hss_aL])]
      · simp [dynamicCellsWithGetBlock?]

theorem walkWithBlockTransfer_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoLoop : Macro.anyNestedList hasLoopBlockTransfer p.todo = Bool.false) :
    walkWithBlockTransfer ctx layout p lib = walkWithGetBlock ctx layout p lib := by
  unfold walkWithBlockTransfer walkWithGetBlock
  rw [Cursor.codeWithBlockTransfer_eq_getBlock,
    anyNestedList_congr (Cursor.siteWithBlockTransfer_eq_siteWithGetBlock p.signals)]
  split
  · have hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
        Macro.anyNestedList hasLoopBlockTransfer r = Bool.false →
        checkWithBlockTransfer ctx layout p r = checkWithGetBlock ctx layout p r := by
      intro r hr hrL; funext f
      simp only [checkWithBlockTransfer, checkWithGetBlock]
      rw [cutInWithBlockTransfer_eq_getBlock ctx layout (Nested.resume p r) f hr hrL]
    rw [hchk [] rfl rfl]
    congr 1
    exact walkLWithBlockTransfer_eq_getBlock ctx p.signals _ _ lib hchk p.todo [] _ _
      hno hnoLoop rfl rfl rfl
  · unfold Nested.flatWithBlockTransfer Nested.flatWithGetBlock
    have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfterWithGetBlock ctx layout :=
      funext fun f => Cursor.cutAfterWithBlockTransfer_eq_getBlock ctx p layout f hno
    simp only [Cursor.restWithBlockTransfer_eq_getBlock, Cursor.checkedEffectWithBlockTransfer,
      Cursor.checkedEffectWithGetBlock, Cursor.effectWithBlockTransfer_eq_getBlock ctx p lib, hcut]

theorem programWithBlockTransfer_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (hno : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoLoop : Macro.anyNestedList hasLoopBlockTransfer p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (programWithGetBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (programWithGetBlock ctx layout lib).next (.ok p) σ := by
  have hw := walkWithBlockTransfer_eq_getBlock ctx layout p lib hno hnoLoop
  constructor
  · show (walkWithBlockTransfer ctx layout p lib).fx.segment ctx _ =
      (walkWithGetBlock ctx layout p lib).fx.segment ctx _
    rw [hw]
  · intro σ
    show ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((walkWithGetBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithGetBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    cases hrun : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hw, hrun]; rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hrun' : (walkWithGetBlock ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
        rw [← hw]; exact hrun
      rw [hrun']
      have hr : Macro.anyNestedList Cursor.isPutBlock r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hno
        · rw [walkWithBlockTransfer_nested hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_putBlock)
            (fun _ _ _ => rfl) ctx p.signals (checkWithBlockTransfer ctx layout p) lib
            p.todo [] _ hno rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      have hrL : Macro.anyNestedList hasLoopBlockTransfer r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hnoLoop
        · rw [walkWithBlockTransfer_nested hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkLWithBlockTransfer_preserves_noLoopBT ctx p.signals
            (checkWithBlockTransfer ctx layout p) lib p.todo [] _ hnoLoop rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      show (cutInWithBlockTransfer ctx layout (Nested.resume p r) f).toOption.getD .finish =
        (cutInWithGetBlock ctx layout (Nested.resume p r) f).toOption.getD .finish
      rw [cutInWithBlockTransfer_eq_getBlock ctx layout (Nested.resume p r) f hr hrL]

end Unroll

/-! ### 5B. Agreement with `PutBlockCut` (when no `T.get_block`) -/

private theorem takeWhile_congr_of_no {R P Q : Statement → Bool}
    (h : ∀ s, R s = Bool.false → P s = Q s) :
    ∀ l, Macro.anyNestedList R l = Bool.false → l.takeWhile P = l.takeWhile Q
  | [], _ => rfl
  | s :: ss, hR => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hR
    have hs := h s (anyNested_self_false hR.1)
    simp only [List.takeWhile, hs]
    cases Q s
    · rfl
    · simp [takeWhile_congr_of_no h ss hR.2]

private theorem dropWhile_congr_of_no {R P Q : Statement → Bool}
    (h : ∀ s, R s = Bool.false → P s = Q s) :
    ∀ l, Macro.anyNestedList R l = Bool.false → l.dropWhile P = l.dropWhile Q
  | [], _ => rfl
  | s :: ss, hR => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hR
    have hs := h s (anyNested_self_false hR.1)
    simp only [List.dropWhile, hs]
    cases Q s
    · rfl
    · exact dropWhile_congr_of_no h ss hR.2

namespace Cursor

theorem siteWithBlockTransfer_eq_site_of_noGetBlock (signals : List Name) (s : Statement)
    (h : isGetBlock s = Bool.false) :
    siteWithBlockTransfer signals s = site signals s := by
  cases s with
  | invoke fn args =>
    by_cases hp : fn = `T.put_block
    · subst hp; exact (site_putBlock signals args).symm
    · by_cases hg : fn = `T.get_block
      · subst hg; simp [isGetBlock] at h
      · simp [siteWithBlockTransfer, hp, hg]
  | _ => rfl

theorem resolveCutWithBlockTransfer_eq_putBlock (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : isGetBlock s = Bool.false) :
    q.resolveCutWithBlockTransfer s a layout = q.resolveCutWithPutBlock s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hp : fn = `T.put_block
    · subst hp; rfl
    · by_cases hg : fn = `T.get_block
      · subst hg; simp [isGetBlock] at h
      · simp [resolveCutWithBlockTransfer, resolveCutWithPutBlock, hp, hg]
  | _ => rfl

theorem codeWithBlockTransfer_eq_code (p : Cursor)
    (hno : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    p.codeWithBlockTransfer = p.code :=
  takeWhile_congr_of_no
    (fun s hs => congrArg (!·) (siteWithBlockTransfer_eq_site_of_noGetBlock p.signals s hs))
    p.todo hno

theorem restWithBlockTransfer_eq_rest (p : Cursor)
    (hno : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    p.restWithBlockTransfer = p.rest :=
  dropWhile_congr_of_no
    (fun s hs => congrArg (!·) (siteWithBlockTransfer_eq_site_of_noGetBlock p.signals s hs))
    p.todo hno

theorem prefixWithBlockTransfer_eq_localPrefix (p : Cursor)
    (hno : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    p.prefixWithBlockTransfer = p.localPrefix := by
  unfold prefixWithBlockTransfer localPrefix
  rw [codeWithBlockTransfer_eq_code p hno]
  have hcode : Macro.anyNestedList isGetBlock p.code = Bool.false :=
    anyNestedList_takeWhile_false p.todo hno
  rw [anyNestedList_congr_of_no (siteWithBlockTransfer_eq_site_of_noGetBlock p.signals) _ hcode]

theorem effectWithBlockTransfer_eq_effect (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    p.effectWithBlockTransfer ctx lib = p.effect ctx lib := by
  unfold effectWithBlockTransfer effect
  rw [prefixWithBlockTransfer_eq_localPrefix p hno]
  rfl

theorem cutAfterWithBlockTransfer_eq_putBlock (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (hno : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    p.cutAfterWithBlockTransfer ctx layout f = p.cutAfterWithPutBlock ctx layout f := by
  unfold cutAfterWithBlockTransfer cutAfterWithPutBlock cutAfterWith
  rw [restWithBlockTransfer_eq_rest p hno]
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      have hrest : Macro.anyNestedList isGetBlock (s :: ss) = Bool.false := by
        rw [← hr]; exact anyNestedList_dropWhile_false p.todo hno
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hrest
      exact resolveCutWithBlockTransfer_eq_putBlock _ s _ _ (anyNested_self_false hrest.1)

/-- When `p.todo` contains no `T.get_block`, `Cursor.programWithBlockTransfer` agrees with
`Cursor.programWithPutBlock` on `.ok p`. -/
theorem programWithBlockTransfer_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (programWithPutBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (programWithPutBlock ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfterWithPutBlock ctx layout :=
    funext fun f => cutAfterWithBlockTransfer_eq_putBlock ctx p layout f hno
  constructor
  · show (p.checkedEffectWithBlockTransfer ctx layout lib).segment ctx _ =
      (p.checkedEffectWithPutBlock ctx layout lib).segment ctx _
    simp only [checkedEffectWithBlockTransfer, checkedEffectWithPutBlock, checkedEffectWith,
      effectWithBlockTransfer_eq_effect ctx p lib hno]
    rw [← show p.cutAfterWithPutBlock ctx layout =
      p.cutAfterWith resolveCutWithPutBlock ctx layout from rfl, hcut]
  · intro σ
    show (((p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>=
        p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish) =
      (((p.effect ctx lib).run (p.frame σ) >>=
        p.cutAfterWithPutBlock ctx layout).toOption.getD .finish)
    rw [effectWithBlockTransfer_eq_effect ctx p lib hno, hcut]

end Cursor

namespace Nested

private theorem walkLWithBlockTransfer_eq_walkL (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isGetBlock r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂,
      Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock after = Bool.false →
      K₁ = K₂ →
      walkLWithBlockTransfer ctx signals chk₁ l after K₁ lib =
        walkL ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  subst hK
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
    have hss_a : Macro.anyNestedList Cursor.isGetBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hl.2, ha]; rfl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K₁ K₁ hl.2 ha rfl
    simp only [walkLWithBlockTransfer, walkL]
    rw [hss]
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
      simp only [walkSWithBlockTransfer, walkS,
        Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals _ hl.1.1.1,
        anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals) _ hl.1.1.2,
        anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals) _ hl.1.2]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after)) (by
          simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a])]
      · split
        · congr 1; funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hl.1.2 hss_a rfl
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hl.1.1.2 hss_a rfl
          | _ => rfl
        · rfl
    all_goals
      have hs0 := anyNested_self_false hl.1
      simp only [walkSWithBlockTransfer, walkS, plainWithBlockTransfer, plain,
        Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals _ hs0,
        anyNested_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals) _ hl.1]
      split
      · rw [hchk (_ :: (ss ++ after)) (by simp [Macro.anyNestedList, hl.1, hss_a])]
      · rfl

theorem walkWithBlockTransfer_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    walkWithBlockTransfer ctx layout p lib = walkWithPutBlock ctx layout p lib := by
  unfold walkWithBlockTransfer walkWithPutBlock walkWith
  rw [Cursor.codeWithBlockTransfer_eq_code p hno]
  have hcode : Macro.anyNestedList Cursor.isGetBlock p.code = Bool.false :=
    anyNestedList_takeWhile_false p.todo hno
  rw [anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock p.signals) _ hcode]
  split
  · have hchk : ∀ r, Macro.anyNestedList Cursor.isGetBlock r = Bool.false →
        checkWithBlockTransfer ctx layout p r =
          checkWith Cursor.resolveCutWithPutBlock ctx layout p r := by
      intro r hr; funext f
      simp only [checkWithBlockTransfer, checkWith]
      rw [Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx (resume p r) layout f hr]
    rw [hchk [] rfl]
    congr 1
    exact walkLWithBlockTransfer_eq_walkL ctx p.signals _ _ lib hchk p.todo [] _ _ hno rfl rfl
  · unfold flatWithBlockTransfer flatWith
    have hcut : p.cutAfterWithBlockTransfer ctx layout =
        p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout :=
      funext fun f => Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx p layout f hno
    simp only [Cursor.restWithBlockTransfer_eq_rest p hno, Cursor.checkedEffectWithBlockTransfer,
      Cursor.checkedEffectWith, Cursor.effectWithBlockTransfer_eq_effect ctx p lib hno, hcut]

theorem programWithBlockTransfer_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hno : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (programWithPutBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (programWithPutBlock ctx layout lib).next (.ok p) σ := by
  have hw := walkWithBlockTransfer_eq_putBlock ctx layout p lib hno
  constructor
  · show (walkWithBlockTransfer ctx layout p lib).fx.segment ctx _ =
      (walkWithPutBlock ctx layout p lib).fx.segment ctx _
    rw [hw]
  · intro σ
    show ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish =
      ((walkWithPutBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithPutBlock ctx layout fr.1).toOption.getD .finish
    cases hrun : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hw, hrun]; rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hrun' : (walkWithPutBlock ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
        rw [← hw]; exact hrun
      rw [hrun']
      have hr : Macro.anyNestedList Cursor.isGetBlock r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat_lib lib hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hno
        · rw [walkWithBlockTransfer_nested_lib lib hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          have hpres : ∀ l after K,
              Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
              Macro.anyNestedList Cursor.isGetBlock after = Bool.false →
              (∀ f' g' r', K.run f' = .ok (g', r') →
                Macro.anyNestedList Cursor.isGetBlock r' = Bool.false) →
              ∀ f' g' r',
                (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) l
                  after K lib).run f' = .ok (g', r') →
                Macro.anyNestedList Cursor.isGetBlock r' = Bool.false := by
            intro l
            induction hn' : sizeOf l using Nat.strong_induction_on generalizing l with
            | _ n ih =>
            intro after K hl ha hK f' g' r' hrw
            cases l with
            | nil => exact hK f' g' r' hrw
            | cons s ss =>
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
              have hss_a : Macro.anyNestedList Cursor.isGetBlock (ss ++ after) = Bool.false := by
                rw [anyNestedList_append, hl.2, ha]; rfl
              have hssK := ih (sizeOf ss)
                (by subst hn'; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha hK
              simp only [walkLWithBlockTransfer] at hrw
              cases s
              case branch c yes no =>
                simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
                simp only [walkSWithBlockTransfer] at hrw
                split at hrw
                · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrw
                  simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a]
                · split at hrw
                  · obtain ⟨b, -, hb'⟩ := cond_ok_bt (fun v hv => by
                      cases v with
                      | boolean b => exact absurd rfl (hv b)
                      | _ => rfl) hrw
                    cases b
                    · exact ih (sizeOf no)
                        (by subst hn'; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                        no rfl (ss ++ after) _ hl.1.2 hss_a hssK f' g' r' hb'
                    · exact ih (sizeOf yes)
                        (by subst hn'; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                        yes rfl (ss ++ after) _ hl.1.1.2 hss_a hssK f' g' r' hb'
                  · obtain ⟨g₂, -, h₂⟩ := Expr.bind_ok hrw
                    exact hssK g₂ g' r' h₂
              all_goals
                simp only [walkSWithBlockTransfer, plainWithBlockTransfer] at hrw
                split at hrw
                · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrw
                  simp [Macro.anyNestedList, hl.1, hss_a]
                · split at hrw
                  · cases hrw
                  · obtain ⟨g₂, -, h₂⟩ := Expr.bind_ok hrw
                    exact hssK g₂ g' r' h₂
          exact hpres p.todo [] _ hno rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      show ((resume p r).cutAfterWithBlockTransfer ctx layout f).toOption.getD .finish =
        ((resume p r).cutAfterWithPutBlock ctx layout f).toOption.getD .finish
      rw [Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx (resume p r) layout f hr]

end Nested

namespace Unroll

theorem unitHeadWithBlockTransfer_eq_unitHead (signals : List Name) (s : Statement)
    (hno : Macro.anyNested Cursor.isGetBlock s = Bool.false) :
    unitHeadWithBlockTransfer? signals s = unitHead? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithBlockTransfer?
  split
  · rename_i i v w body
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno
    rw [unitHead?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hmem : t ∈ body := by
        have h1 : t ∈ body.dropWhile replayable := by rw [hdrop]; simp
        rw [← List.takeWhile_append_dropWhile (p := replayable) (l := body)]
        exact List.mem_append_right _ h1
      have hlt : sizeOf t < n := by
        have hlt' := List.sizeOf_lt_of_mem hmem
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      have hdrop_no : Macro.anyNestedList Cursor.isGetBlock (t :: S) = Bool.false := by
        rw [← hdrop]; exact anyNestedList_dropWhile_false body hno.2
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hdrop_no
      rw [Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals t
            (anyNested_self_false hdrop_no.1),
        ih _ hlt t hdrop_no.1 rfl]
  · rename_i hne
    unfold unitHead?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

theorem stopWithBlockTransfer_eq_stop (signals : List Name) (s : Statement)
    (hno : Macro.anyNested Cursor.isGetBlock s = Bool.false) :
    stopWithBlockTransfer signals s = stop signals s := by
  simp only [stopWithBlockTransfer, stop,
    Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals s (anyNested_self_false hno),
    unitHeadWithBlockTransfer_eq_unitHead signals s hno]

private theorem anyNested_stop_eq_of_noGetBlock (signals : List Name) :
    ∀ s, Macro.anyNested Cursor.isGetBlock s = Bool.false →
      Macro.anyNested (stopWithBlockTransfer signals) s = Macro.anyNested (stop signals) s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  have ihL : ∀ l : List Statement, sizeOf l < n →
      Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
      Macro.anyNestedList (stopWithBlockTransfer signals) l = Macro.anyNestedList (stop signals) l := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons x xs ihl =>
      intro hlt hno
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno ⊢
      have hx : sizeOf x < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      have hxs : sizeOf xs < n := by simp only [List.cons.sizeOf_spec] at hlt; omega
      rw [ih _ hx x rfl hno.1, ihl hxs hno.2]
  intro hno
  have hst := stopWithBlockTransfer_eq_stop signals s hno
  cases s with
  | branch c a b =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno ⊢
    have ha : sizeOf a < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    have hb : sizeOf b < n := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
    rw [hst, ihL a ha hno.1.2, ihL b hb hno.2]
  | loop bs it args body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno ⊢
    rw [hst, ihL body (by subst hn; simp only [Statement.loop.sizeOf_spec]; omega) hno.2]
  | kernel g bs body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno ⊢
    rw [hst, ihL body (by subst hn; simp only [Statement.kernel.sizeOf_spec]; omega) hno.2]
  | role r body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno ⊢
    rw [hst, ihL body (by subst hn; simp only [Statement.role.sizeOf_spec]; omega) hno.2]
  | whileLoop c body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno ⊢
    rw [hst, ihL body (by subst hn; simp only [Statement.whileLoop.sizeOf_spec]; omega) hno.2]
  | _ => exact hst

private theorem anyNestedList_stop_eq_of_noGetBlock (signals : List Name) :
    ∀ l, Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
      Macro.anyNestedList (stopWithBlockTransfer signals) l = Macro.anyNestedList (stop signals) l
  | [], _ => rfl
  | s :: ss, hno => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno ⊢
    rw [anyNested_stop_eq_of_noGetBlock signals s hno.1,
      anyNestedList_stop_eq_of_noGetBlock signals ss hno.2]

theorem dynamicCellsWithBlockTransfer_eq_dynamicCells (cells signals : List Name) (s : Statement)
    (hno : Macro.anyNested Cursor.isGetBlock s = Bool.false) :
    dynamicCellsWithBlockTransfer? cells signals s = dynamicCells? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hno
    simp only [dynamicCellsWithBlockTransfer?, dynamicCells?,
      anyNestedList_stop_eq_of_noGetBlock signals body hno.2]
    rfl
  | _ => rfl

theorem cutInWithBlockTransfer_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (hno : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false)
    (hnoLoop : Macro.anyNestedList hasLoopBlockTransfer p.todo = Bool.false) :
    cutInWithBlockTransfer ctx layout p f = cutInWithPutBlock ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithBlockTransfer, cutInWithPutBlock, cutInWith]
  cases hterm : p.terminal with
  | some _ => exact Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx p layout f hno
  | none =>
    cases htodo : p.todo with
    | nil => exact Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx p layout f hno
    | cons s ss =>
      dsimp only
      rw [htodo] at hno hnoLoop
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno hnoLoop
      rw [unitHeadWithBlockTransfer_eq_unitHead p.signals s hno.1]
      cases hu : unitHead? p.signals s with
      | none =>
        exact Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx p layout f (by
          rw [htodo]; simp [Macro.anyNestedList, hno.1, hno.2])
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hloopS : hasLoopBlockTransfer s = Bool.false := anyNested_self_false hnoLoop.1
        have hbody : Macro.anyNestedList Cursor.isGetBlock (Rb ++ t :: S) = Bool.false := by
          have hs' := hno.1
          rw [hspec.1] at hs'
          simp only [unit, Macro.anyNested, Bool.or_eq_false_iff] at hs'
          exact hs'.2
        have hbodyL : Macro.anyNestedList hasLoopBlockTransfer (Rb ++ t :: S) = Bool.false := by
          have hs' := hnoLoop.1
          rw [hspec.1] at hs'
          simp only [unit, Macro.anyNested, Bool.or_eq_false_iff] at hs'
          exact hs'.2
        rw [anyNestedList_append, Bool.or_eq_false_iff] at hbody hbodyL
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            rw [hloopS]
            simp only [Bool.false_eq_true, ↓reduceIte]
            have htno : Macro.anyNested Cursor.isGetBlock t = Bool.false := by
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hbody
              exact hbody.2.1
            rw [unitHeadWithBlockTransfer_eq_unitHead p.signals t htno]
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_bt' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hrec := ih _ hlt (Cursor.start g (t :: S) p.signals) g hbody.2 hbodyL.2 rfl
              unfold cutInWithPutBlock at hrec
              rw [hrec]
              cases cutInWith Cursor.resolveCutWithPutBlock ctx layout
                  (Cursor.start g (t :: S) p.signals) g with
              | error _ => rfl
              | ok nxt => cases nxt <;> rfl
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              rw [Cursor.resolveCutWithBlockTransfer_eq_putBlock _ t _ _ (anyNested_self_false htno)]
              cases (Cursor.start g S p.signals).resolveCutWithPutBlock t ctx.agent layout with
              | error _ => rfl
              | ok nxt => cases nxt <;> rfl

private theorem dynKWithBlockTransfer_eq_dynK (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isGetBlock r = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer r = Bool.false → chk₁ r = chk₂ r)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : Macro.anyNestedList Cursor.isGetBlock B = Bool.false)
    (hBbt : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) B = Bool.false)
    (ha : Macro.anyNestedList Cursor.isGetBlock after = Bool.false)
    (haL : Macro.anyNestedList hasLoopBlockTransfer after = Bool.false)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → Macro.anyNestedList Cursor.isGetBlock r = Bool.false)
    (hWbbt : ∀ f g r, Wb.run f = .ok (g, r) →
      Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) r = Bool.false) :
    ∀ vs,
      dynKWithBlockTransfer ctx signals chk₁ i B Wb after K vs =
        dynK ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    simp only [dynKWithBlockTransfer, dynK]
    refine scopeW_congr_bt rfl fun f g r hr => ?_
    have hno := hWb _ g r hr
    have hnobt := hWbbt _ g r hr
    cases r with
    | nil =>
      exact dynKWithBlockTransfer_eq_dynK ctx signals chk₁ chk₂ hchk i B Wb after K
        hB hBbt ha haL hWb hWbbt vs
    | cons t S =>
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hno
      simp only [iterContWithBlockTransfer, iterCont,
        Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals t (anyNested_self_false hno.1),
        unitHeadWithBlockTransfer_eq_unitHead signals t hno.1]
      split
      · refine walk_cond_congr_bt fun h B' hB' => ?_
        obtain ⟨Rb, g', rfl, hRb, -⟩ := scopeStop_spec hB'
        have hno' : Macro.anyNestedList Cursor.isGetBlock
            (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) = Bool.false := by
          simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
          refine ⟨?_, by rw [anyNestedList_append, units_no (fun _ _ _ => rfl) hB vs, ha]; rfl⟩
          show (Cursor.isGetBlock (unit i v (Rb ++ t :: S)) ||
            Macro.anyNestedList Cursor.isGetBlock (Rb ++ t :: S)) = Bool.false
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_getBlock) Rb hRb]
          simp [unit, Cursor.isGetBlock, Macro.anyNestedList, hno.1, hno.2]
        have hbodybt : Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u)
            (Rb ++ t :: S) = Bool.false := by
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_isBT) Rb hRb, hnobt]
          rfl
        have hnoL' : Macro.anyNestedList hasLoopBlockTransfer
            (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) = Bool.false := by
          simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
          refine ⟨?_, by rw [anyNestedList_append, units_no_hasLoopBT hBbt vs, haL]; rfl⟩
          show (hasLoopBlockTransfer (unit i v (Rb ++ t :: S)) ||
            Macro.anyNestedList hasLoopBlockTransfer (Rb ++ t :: S)) = Bool.false
          simp [unit, hasLoopBlockTransfer, hbodybt, noList_hasLoopBT_of_no_isBT _ hbodybt]
        rw [hchk _ hno' hnoL']
      · rfl

private theorem walkLWithBlockTransfer_eq_walkL (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isGetBlock r = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂,
      Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer l = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock after = Bool.false →
      Macro.anyNestedList hasLoopBlockTransfer after = Bool.false →
      K₁ = K₂ →
      walkLWithBlockTransfer ctx signals chk₁ l after K₁ lib =
        walkL ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl hlL ha haL hK
  subst hK
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl hlL
    have hss_a : Macro.anyNestedList Cursor.isGetBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hl.2, ha]; rfl
    have hss_aL : Macro.anyNestedList hasLoopBlockTransfer (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hlL.2, haL]; rfl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K₁ K₁ hl.2 hlL.2 ha haL rfl
    simp only [walkLWithBlockTransfer, walkL]
    rw [hss]
    cases s
    case branch c yes no =>
      have hbr_no : Macro.anyNested Cursor.isGetBlock (.branch c yes no) = Bool.false := hl.1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl hlL
      simp only [walkSWithBlockTransfer, walkS,
        stopWithBlockTransfer_eq_stop signals _ hbr_no,
        anyNestedList_stop_eq_of_noGetBlock signals yes hl.1.1.2,
        anyNestedList_stop_eq_of_noGetBlock signals no hl.1.2]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a])
          (by simp [Macro.anyNestedList, Macro.anyNested, hlL.1.1.1, hlL.1.1.2, hlL.1.2, hss_aL])]
      · split
        · congr 1; funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hl.1.2 hlL.1.2 hss_a hss_aL rfl
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hl.1.1.2 hlL.1.1.2 hss_a hss_aL rfl
          | _ => rfl
        · rfl
    case loop bs it args body =>
      have hlp_no : Macro.anyNested Cursor.isGetBlock (.loop bs it args body) = Bool.false := hl.1
      simp only [Macro.anyNested, hasLoopBlockTransfer, Bool.or_eq_false_iff] at hl hlL
      simp only [walkSWithBlockTransfer, walkS, plainWithBlockTransfer, plain,
        stopWithBlockTransfer_eq_stop signals _ hlp_no,
        dynamicCellsWithBlockTransfer_eq_dynamicCells _ signals _ hlp_no,
        anyNested_stop_eq_of_noGetBlock signals _ hlp_no]
      split
      · rw [hchk (.loop bs it args body :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hl.1.1, hl.1.2, hss_a])
          (by simp [Macro.anyNestedList, Macro.anyNested, hasLoopBlockTransfer, hlL.1.1, hlL.1.2, hss_aL])]
      · cases hdyn : dynamicCells? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some x =>
          obtain ⟨l', i', B'⟩ := x
          dsimp only
          have hBeq : B' = body := by
            unfold dynamicCells? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons rg rgs =>
                  cases rgs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWb_eq := ih (sizeOf B')
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            B' rfl [] (.leaf (chk₁ []) []) (.leaf (chk₂ []) []) hl.1.2 hlL.1.2 rfl rfl
            (by rw [hchk [] rfl rfl])
          have hWb_pres : ∀ f' g' r',
              (walkLWithBlockTransfer ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib).run f' =
                .ok (g', r') → Macro.anyNestedList Cursor.isGetBlock r' = Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_getBlock)
              (fun _ _ _ => rfl) ctx signals chk₁ lib B' [] _ hl.1.2 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          have hWb_bt : ∀ f' g' r',
              (walkLWithBlockTransfer ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib).run f' =
                .ok (g', r') →
              Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) r' =
                Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_isBT)
              (fun _ _ _ => rfl) ctx signals chk₁ lib B' [] _ hlL.1.1 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          rw [← hWb_eq]
          congr 1; funext vs
          exact dynKWithBlockTransfer_eq_dynK ctx signals chk₁ chk₂ hchk i' B' _ (ss ++ after) _
            hl.1.2 hlL.1.1 hss_a hss_aL hWb_pres hWb_bt vs
    all_goals
      simp only [walkSWithBlockTransfer, walkS, plainWithBlockTransfer, plain,
        stopWithBlockTransfer_eq_stop signals _ hl.1,
        dynamicCellsWithBlockTransfer_eq_dynamicCells _ signals _ hl.1,
        anyNested_stop_eq_of_noGetBlock signals _ hl.1]
      split
      · rw [hchk (_ :: (ss ++ after))
          (by simp [Macro.anyNestedList, hl.1, hss_a])
          (by simp [Macro.anyNestedList, hlL.1, hss_aL])]
      · simp [dynamicCells?]

theorem walkWithBlockTransfer_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hno : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false)
    (hnoLoop : Macro.anyNestedList hasLoopBlockTransfer p.todo = Bool.false) :
    walkWithBlockTransfer ctx layout p lib = walkWithPutBlock ctx layout p lib := by
  unfold walkWithBlockTransfer walkWithPutBlock walkWith
  rw [Cursor.codeWithBlockTransfer_eq_code p hno]
  have hcode : Macro.anyNestedList Cursor.isGetBlock p.code = Bool.false :=
    anyNestedList_takeWhile_false p.todo hno
  rw [anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock p.signals) _ hcode]
  split
  · have hchk : ∀ r, Macro.anyNestedList Cursor.isGetBlock r = Bool.false →
        Macro.anyNestedList hasLoopBlockTransfer r = Bool.false →
        checkWithBlockTransfer ctx layout p r =
          checkWith Cursor.resolveCutWithPutBlock ctx layout p r := by
      intro r hr hrL; funext f
      simp only [checkWithBlockTransfer, checkWith]
      rw [cutInWithBlockTransfer_eq_putBlock ctx layout (Nested.resume p r) f hr hrL]
    rw [hchk [] rfl rfl]
    congr 1
    exact walkLWithBlockTransfer_eq_walkL ctx p.signals _ _ lib hchk p.todo [] _ _
      hno hnoLoop rfl rfl rfl
  · unfold Nested.flatWithBlockTransfer Nested.flatWith
    have hcut : p.cutAfterWithBlockTransfer ctx layout =
        p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout :=
      funext fun f => Cursor.cutAfterWithBlockTransfer_eq_putBlock ctx p layout f hno
    simp only [Cursor.restWithBlockTransfer_eq_rest p hno, Cursor.checkedEffectWithBlockTransfer,
      Cursor.checkedEffectWith, Cursor.effectWithBlockTransfer_eq_effect ctx p lib hno, hcut]

theorem programWithBlockTransfer_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (hno : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false)
    (hnoLoop : Macro.anyNestedList hasLoopBlockTransfer p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (programWithPutBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (programWithPutBlock ctx layout lib).next (.ok p) σ := by
  have hw := walkWithBlockTransfer_eq_putBlock ctx layout p lib hno hnoLoop
  constructor
  · show (walkWithBlockTransfer ctx layout p lib).fx.segment ctx _ =
      (walkWithPutBlock ctx layout p lib).fx.segment ctx _
    rw [hw]
  · intro σ
    show ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((walkWithPutBlock ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithPutBlock ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    cases hrun : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hw, hrun]; rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hrun' : (walkWithPutBlock ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
        rw [← hw]; exact hrun
      rw [hrun']
      have hr : Macro.anyNestedList Cursor.isGetBlock r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hno
        · rw [walkWithBlockTransfer_nested hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_getBlock)
            (fun _ _ _ => rfl) ctx p.signals (checkWithBlockTransfer ctx layout p) lib
            p.todo [] _ hno rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      have hrL : Macro.anyNestedList hasLoopBlockTransfer r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hnoLoop
        · rw [walkWithBlockTransfer_nested hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkLWithBlockTransfer_preserves_noLoopBT ctx p.signals
            (checkWithBlockTransfer ctx layout p) lib p.todo [] _ hnoLoop rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      show (cutInWithBlockTransfer ctx layout (Nested.resume p r) f).toOption.getD .finish =
        (cutInWithPutBlock ctx layout (Nested.resume p r) f).toOption.getD .finish
      rw [cutInWithBlockTransfer_eq_putBlock ctx layout (Nested.resume p r) f hr hrL]

end Unroll

/-! ### 5C. Agreement with Frozen `Cursor.program`, `Nested.program`, and `Unroll.program`
(when neither `T.put_block` nor `T.get_block` occurs) -/

namespace Cursor

theorem cutAfterWithBlockTransfer_eq_cutAfter (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (hnoPut : Macro.anyNestedList isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    p.cutAfterWithBlockTransfer ctx layout f = p.cutAfter ctx layout f := by
  unfold cutAfterWithBlockTransfer cutAfter
  rw [restWithBlockTransfer_eq_rest p hnoGet]
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      have hp : Macro.anyNestedList isPutBlock (s :: ss) = Bool.false := by
        rw [← hr]; exact anyNestedList_dropWhile_false p.todo hnoPut
      have hg : Macro.anyNestedList isGetBlock (s :: ss) = Bool.false := by
        rw [← hr]; exact anyNestedList_dropWhile_false p.todo hnoGet
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hp hg
      have hsp := anyNested_self_false hp.1
      have hsg := anyNested_self_false hg.1
      exact resolveCutWithBlockTransfer_other _ s _ _
        (fun args h => by subst h; simp [isPutBlock] at hsp)
        (fun args h => by subst h; simp [isGetBlock] at hsg)

/-- When `p.todo` contains neither `T.put_block` nor `T.get_block`,
`Cursor.programWithBlockTransfer` agrees with frozen `Cursor.program` on `.ok p`. -/
theorem programWithBlockTransfer_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (hnoPut : Macro.anyNestedList isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList isGetBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (Cursor.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfter ctx layout :=
    funext fun f => cutAfterWithBlockTransfer_eq_cutAfter ctx p layout f hnoPut hnoGet
  constructor
  · show (p.checkedEffectWithBlockTransfer ctx layout lib).segment ctx _ =
      (p.checkedEffect ctx layout lib).segment ctx _
    simp only [checkedEffectWithBlockTransfer, checkedEffect,
      effectWithBlockTransfer_eq_effect ctx p lib hnoGet, hcut]
  · intro σ
    show (((p.effectWithBlockTransfer ctx lib).run (p.frame σ) >>=
        p.cutAfterWithBlockTransfer ctx layout).toOption.getD .finish) =
      (((p.after ctx σ lib) >>= p.cutAfter ctx layout).toOption.getD .finish)
    rw [effectWithBlockTransfer_eq_effect ctx p lib hnoGet, hcut]; rfl

end Cursor

namespace Nested

private theorem walkLWithBlockTransfer_eq_walkL_both (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂,
      Macro.anyNestedList Cursor.isPutBlock l = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
      Macro.anyNestedList Cursor.isPutBlock after = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock after = Bool.false →
      K₁ = K₂ →
      walkLWithBlockTransfer ctx signals chk₁ l after K₁ lib =
        walkL ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hlp hlg hap hag hK
  subst hK
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hlp hlg
    have hss_p : Macro.anyNestedList Cursor.isPutBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hlp.2, hap]; rfl
    have hss_g : Macro.anyNestedList Cursor.isGetBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hlg.2, hag]; rfl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K₁ K₁ hlp.2 hlg.2 hap hag rfl
    simp only [walkLWithBlockTransfer, walkL]
    rw [hss]
    cases s
    case branch c yes no =>
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hlp hlg
      simp only [walkSWithBlockTransfer, walkS,
        Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals _ hlg.1.1.1,
        anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals) _ hlg.1.1.2,
        anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals) _ hlg.1.2]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hlp.1.1.1, hlp.1.1.2, hlp.1.2, hss_p])
          (by simp [Macro.anyNestedList, Macro.anyNested, hlg.1.1.1, hlg.1.1.2, hlg.1.2, hss_g])]
      · split
        · congr 1; funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hlp.1.2 hlg.1.2 hss_p hss_g rfl
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hlp.1.1.2 hlg.1.1.2 hss_p hss_g rfl
          | _ => rfl
        · rfl
    all_goals
      have hs0 := anyNested_self_false hlg.1
      simp only [walkSWithBlockTransfer, walkS, plainWithBlockTransfer, plain,
        Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals _ hs0,
        anyNested_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals) _ hlg.1]
      split
      · rw [hchk (_ :: (ss ++ after))
          (by simp [Macro.anyNestedList, hlp.1, hss_p])
          (by simp [Macro.anyNestedList, hlg.1, hss_g])]
      · rfl

theorem walkWithBlockTransfer_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hnoPut : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    walkWithBlockTransfer ctx layout p lib = Nested.walk ctx layout p lib := by
  unfold walkWithBlockTransfer Nested.walk
  rw [Cursor.codeWithBlockTransfer_eq_code p hnoGet]
  have hcode : Macro.anyNestedList Cursor.isGetBlock p.code = Bool.false :=
    anyNestedList_takeWhile_false p.todo hnoGet
  rw [anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock p.signals) _ hcode]
  split
  · have hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
        Macro.anyNestedList Cursor.isGetBlock r = Bool.false →
        checkWithBlockTransfer ctx layout p r = Nested.check ctx layout p r := by
      intro r hrp hrg; funext f
      simp only [checkWithBlockTransfer, Nested.check]
      rw [Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx (resume p r) layout f hrp hrg]
    rw [hchk [] rfl rfl]
    congr 1
    exact walkLWithBlockTransfer_eq_walkL_both ctx p.signals _ _ lib hchk p.todo [] _ _
      hnoPut hnoGet rfl rfl rfl
  · unfold flatWithBlockTransfer Nested.flat
    have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfter ctx layout :=
      funext fun f => Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx p layout f hnoPut hnoGet
    simp only [Cursor.restWithBlockTransfer_eq_rest p hnoGet, Cursor.checkedEffectWithBlockTransfer,
      Cursor.checkedEffect, Cursor.effectWithBlockTransfer_eq_effect ctx p lib hnoGet, hcut]

/-- When `p.todo` contains neither `T.put_block` nor `T.get_block`,
`Nested.programWithBlockTransfer` agrees with frozen `Nested.program` on `.ok p`. -/
theorem programWithBlockTransfer_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (hnoPut : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (Nested.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (Nested.program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithBlockTransfer_eq_walk ctx layout p lib hnoPut hnoGet
  constructor
  · show (walkWithBlockTransfer ctx layout p lib).fx.segment ctx _ =
      (Nested.walk ctx layout p lib).fx.segment ctx _
    rw [hw]
  · intro σ
    show ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithBlockTransfer ctx layout fr.1).toOption.getD .finish =
      ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    cases hrun : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hw, hrun]; rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hrun' : (Nested.walk ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
        rw [← hw]; exact hrun
      rw [hrun']
      have hpres : ∀ P : Statement → Bool, Macro.anyNestedList P p.todo = Bool.false →
          Macro.anyNestedList P r = Bool.false := by
        intro P hP
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat_lib lib hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hP
        · rw [walkWithBlockTransfer_nested_lib lib hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          have hloop : ∀ l after K,
              Macro.anyNestedList P l = Bool.false →
              Macro.anyNestedList P after = Bool.false →
              (∀ f' g' r', K.run f' = .ok (g', r') → Macro.anyNestedList P r' = Bool.false) →
              ∀ f' g' r',
                (walkLWithBlockTransfer ctx p.signals (checkWithBlockTransfer ctx layout p) l
                  after K lib).run f' = .ok (g', r') →
                Macro.anyNestedList P r' = Bool.false := by
            intro l
            induction hn' : sizeOf l using Nat.strong_induction_on generalizing l with
            | _ n ih =>
            intro after K hl ha hK f' g' r' hrw
            cases l with
            | nil => exact hK f' g' r' hrw
            | cons s ss =>
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
              have hss_a : Macro.anyNestedList P (ss ++ after) = Bool.false := by
                rw [anyNestedList_append, hl.2, ha]; rfl
              have hssK := ih (sizeOf ss)
                (by subst hn'; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2 ha hK
              simp only [walkLWithBlockTransfer] at hrw
              cases s
              case branch c yes no =>
                simp only [Macro.anyNested, Bool.or_eq_false_iff] at hl
                simp only [walkSWithBlockTransfer] at hrw
                split at hrw
                · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrw
                  simp [Macro.anyNestedList, Macro.anyNested, hl.1.1.1, hl.1.1.2, hl.1.2, hss_a]
                · split at hrw
                  · obtain ⟨b, -, hb'⟩ := cond_ok_bt (fun v hv => by
                      cases v with
                      | boolean b => exact absurd rfl (hv b)
                      | _ => rfl) hrw
                    cases b
                    · exact ih (sizeOf no)
                        (by subst hn'; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                        no rfl (ss ++ after) _ hl.1.2 hss_a hssK f' g' r' hb'
                    · exact ih (sizeOf yes)
                        (by subst hn'; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                        yes rfl (ss ++ after) _ hl.1.1.2 hss_a hssK f' g' r' hb'
                  · obtain ⟨g₂, -, h₂⟩ := Expr.bind_ok hrw
                    exact hssK g₂ g' r' h₂
              all_goals
                simp only [walkSWithBlockTransfer, plainWithBlockTransfer] at hrw
                split at hrw
                · obtain ⟨-, -, rfl⟩ := leaf_ok_bt hrw
                  simp [Macro.anyNestedList, hl.1, hss_a]
                · split at hrw
                  · cases hrw
                  · obtain ⟨g₂, -, h₂⟩ := Expr.bind_ok hrw
                    exact hssK g₂ g' r' h₂
          exact hloop p.todo [] _ hP rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      show ((resume p r).cutAfterWithBlockTransfer ctx layout f).toOption.getD .finish =
        ((resume p r).cutAfter ctx layout f).toOption.getD .finish
      rw [Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx (resume p r) layout f
        (hpres Cursor.isPutBlock hnoPut) (hpres Cursor.isGetBlock hnoGet)]

end Nested

namespace Unroll

theorem cutInWithBlockTransfer_eq_cutIn (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (hnoPut : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    cutInWithBlockTransfer ctx layout p f = Unroll.cutIn ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithBlockTransfer, Unroll.cutIn]
  cases hterm : p.terminal with
  | some _ => exact Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx p layout f hnoPut hnoGet
  | none =>
    cases htodo : p.todo with
    | nil => exact Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx p layout f hnoPut hnoGet
    | cons s ss =>
      dsimp only
      rw [htodo] at hnoPut hnoGet
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hnoPut hnoGet
      rw [unitHeadWithBlockTransfer_eq_unitHead p.signals s hnoGet.1]
      cases hu : unitHead? p.signals s with
      | none =>
        exact Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx p layout f
          (by rw [htodo]; simp [Macro.anyNestedList, hnoPut.1, hnoPut.2])
          (by rw [htodo]; simp [Macro.anyNestedList, hnoGet.1, hnoGet.2])
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hbp : Macro.anyNestedList Cursor.isPutBlock (Rb ++ t :: S) = Bool.false := by
          have hs' := hnoPut.1
          rw [hspec.1] at hs'
          simp only [unit, Macro.anyNested, Bool.or_eq_false_iff] at hs'
          exact hs'.2
        have hbg : Macro.anyNestedList Cursor.isGetBlock (Rb ++ t :: S) = Bool.false := by
          have hs' := hnoGet.1
          rw [hspec.1] at hs'
          simp only [unit, Macro.anyNested, Bool.or_eq_false_iff] at hs'
          exact hs'.2
        rw [anyNestedList_append, Bool.or_eq_false_iff] at hbp hbg
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            have hloopS : hasLoopBlockTransfer s = Bool.false := by
              have hbtS := anyNested_or_false s hnoPut.1 hnoGet.1
              exact anyNested_self_false (no_hasLoopBT_of_no_isBT s hbtS)
            rw [hloopS]
            simp only [Bool.false_eq_true, ↓reduceIte]
            have htg : Macro.anyNested Cursor.isGetBlock t = Bool.false := by
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hbg
              exact hbg.2.1
            have htp : Macro.anyNested Cursor.isPutBlock t = Bool.false := by
              simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hbp
              exact hbp.2.1
            rw [unitHeadWithBlockTransfer_eq_unitHead p.signals t htg]
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_bt' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g hbp.2 hbg.2 rfl]
              cases Unroll.cutIn ctx layout (Cursor.start g (t :: S) p.signals) g with
              | error _ => rfl
              | ok nxt => cases nxt <;> rfl
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              have hsp := anyNested_self_false htp
              have hsg := anyNested_self_false htg
              rw [Cursor.resolveCutWithBlockTransfer_other _ t _ _
                (fun args h => by subst h; simp [Cursor.isPutBlock] at hsp)
                (fun args h => by subst h; simp [Cursor.isGetBlock] at hsg)]
              cases (Cursor.start g S p.signals).resolveCut t ctx.agent layout with
              | error _ => rfl
              | ok nxt => cases nxt <;> rfl

private theorem dynKWithBlockTransfer_eq_dynK_both (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock r = Bool.false → chk₁ r = chk₂ r)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hBp : Macro.anyNestedList Cursor.isPutBlock B = Bool.false)
    (hBg : Macro.anyNestedList Cursor.isGetBlock B = Bool.false)
    (hap : Macro.anyNestedList Cursor.isPutBlock after = Bool.false)
    (hag : Macro.anyNestedList Cursor.isGetBlock after = Bool.false)
    (hWbp : ∀ f g r, Wb.run f = .ok (g, r) → Macro.anyNestedList Cursor.isPutBlock r = Bool.false)
    (hWbg : ∀ f g r, Wb.run f = .ok (g, r) → Macro.anyNestedList Cursor.isGetBlock r = Bool.false) :
    ∀ vs,
      dynKWithBlockTransfer ctx signals chk₁ i B Wb after K vs =
        dynK ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    simp only [dynKWithBlockTransfer, dynK]
    refine scopeW_congr_bt rfl fun f g r hr => ?_
    have hnop := hWbp _ g r hr
    have hnog := hWbg _ g r hr
    cases r with
    | nil =>
      exact dynKWithBlockTransfer_eq_dynK_both ctx signals chk₁ chk₂ hchk i B Wb after K
        hBp hBg hap hag hWbp hWbg vs
    | cons t S =>
      simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hnop hnog
      simp only [iterContWithBlockTransfer, iterCont,
        Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock signals t (anyNested_self_false hnog.1),
        unitHeadWithBlockTransfer_eq_unitHead signals t hnog.1]
      split
      · refine walk_cond_congr_bt fun h B' hB' => ?_
        obtain ⟨Rb, g', rfl, hRb, -⟩ := scopeStop_spec hB'
        have hnop' : Macro.anyNestedList Cursor.isPutBlock
            (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) = Bool.false := by
          simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
          refine ⟨?_, by rw [anyNestedList_append, units_no (fun _ _ _ => rfl) hBp vs, hap]; rfl⟩
          show (Cursor.isPutBlock (unit i v (Rb ++ t :: S)) ||
            Macro.anyNestedList Cursor.isPutBlock (Rb ++ t :: S)) = Bool.false
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_putBlock) Rb hRb]
          simp [unit, Cursor.isPutBlock, Macro.anyNestedList, hnop.1, hnop.2]
        have hnog' : Macro.anyNestedList Cursor.isGetBlock
            (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) = Bool.false := by
          simp only [Macro.anyNestedList, Bool.or_eq_false_iff]
          refine ⟨?_, by rw [anyNestedList_append, units_no (fun _ _ _ => rfl) hBg vs, hag]; rfl⟩
          show (Cursor.isGetBlock (unit i v (Rb ++ t :: S)) ||
            Macro.anyNestedList Cursor.isGetBlock (Rb ++ t :: S)) = Bool.false
          rw [anyNestedList_append, replayable_all_no (fun _ => replayable_no_getBlock) Rb hRb]
          simp [unit, Cursor.isGetBlock, Macro.anyNestedList, hnog.1, hnog.2]
        rw [hchk _ hnop' hnog']
      · rfl

private theorem walkLWithBlockTransfer_eq_walkL_both (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock r = Bool.false → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂,
      Macro.anyNestedList Cursor.isPutBlock l = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock l = Bool.false →
      Macro.anyNestedList Cursor.isPutBlock after = Bool.false →
      Macro.anyNestedList Cursor.isGetBlock after = Bool.false →
      K₁ = K₂ →
      walkLWithBlockTransfer ctx signals chk₁ l after K₁ lib =
        walkL ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hlp hlg hap hag hK
  subst hK
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hlp hlg
    have hss_p : Macro.anyNestedList Cursor.isPutBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hlp.2, hap]; rfl
    have hss_g : Macro.anyNestedList Cursor.isGetBlock (ss ++ after) = Bool.false := by
      rw [anyNestedList_append, hlg.2, hag]; rfl
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega)
      ss rfl after K₁ K₁ hlp.2 hlg.2 hap hag rfl
    simp only [walkLWithBlockTransfer, walkL]
    rw [hss]
    cases s
    case branch c yes no =>
      have hbr_g : Macro.anyNested Cursor.isGetBlock (.branch c yes no) = Bool.false := hlg.1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hlp hlg
      simp only [walkSWithBlockTransfer, walkS,
        stopWithBlockTransfer_eq_stop signals _ hbr_g,
        anyNestedList_stop_eq_of_noGetBlock signals yes hlg.1.1.2,
        anyNestedList_stop_eq_of_noGetBlock signals no hlg.1.2]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hlp.1.1.1, hlp.1.1.2, hlp.1.2, hss_p])
          (by simp [Macro.anyNestedList, Macro.anyNested, hlg.1.1.1, hlg.1.1.2, hlg.1.2, hss_g])]
      · split
        · congr 1; funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hlp.1.2 hlg.1.2 hss_p hss_g rfl
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hlp.1.1.2 hlg.1.1.2 hss_p hss_g rfl
          | _ => rfl
        · rfl
    case loop bs it args body =>
      have hlp_g : Macro.anyNested Cursor.isGetBlock (.loop bs it args body) = Bool.false := hlg.1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hlp hlg
      simp only [walkSWithBlockTransfer, walkS, plainWithBlockTransfer, plain,
        stopWithBlockTransfer_eq_stop signals _ hlp_g,
        dynamicCellsWithBlockTransfer_eq_dynamicCells _ signals _ hlp_g,
        anyNested_stop_eq_of_noGetBlock signals _ hlp_g]
      split
      · rw [hchk (.loop bs it args body :: (ss ++ after))
          (by simp [Macro.anyNestedList, Macro.anyNested, hlp.1.1, hlp.1.2, hss_p])
          (by simp [Macro.anyNestedList, Macro.anyNested, hlg.1.1, hlg.1.2, hss_g])]
      · cases hdyn : dynamicCells? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some x =>
          obtain ⟨l', i', B'⟩ := x
          dsimp only
          have hBeq : B' = body := by
            unfold dynamicCells? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons rg rgs =>
                  cases rgs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWb_eq := ih (sizeOf B')
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            B' rfl [] (.leaf (chk₁ []) []) (.leaf (chk₂ []) []) hlp.1.2 hlg.1.2 rfl rfl
            (by rw [hchk [] rfl rfl])
          have hWbp : ∀ f' g' r',
              (walkLWithBlockTransfer ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib).run f' =
                .ok (g', r') → Macro.anyNestedList Cursor.isPutBlock r' = Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_putBlock)
              (fun _ _ _ => rfl) ctx signals chk₁ lib B' [] _ hlp.1.2 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          have hWbg : ∀ f' g' r',
              (walkLWithBlockTransfer ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib).run f' =
                .ok (g', r') → Macro.anyNestedList Cursor.isGetBlock r' = Bool.false :=
            walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_getBlock)
              (fun _ _ _ => rfl) ctx signals chk₁ lib B' [] _ hlg.1.2 rfl
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl)
          rw [← hWb_eq]
          congr 1; funext vs
          exact dynKWithBlockTransfer_eq_dynK_both ctx signals chk₁ chk₂ hchk i' B' _ (ss ++ after) _
            hlp.1.2 hlg.1.2 hss_p hss_g hWbp hWbg vs
    all_goals
      simp only [walkSWithBlockTransfer, walkS, plainWithBlockTransfer, plain,
        stopWithBlockTransfer_eq_stop signals _ hlg.1,
        dynamicCellsWithBlockTransfer_eq_dynamicCells _ signals _ hlg.1,
        anyNested_stop_eq_of_noGetBlock signals _ hlg.1]
      split
      · rw [hchk (_ :: (ss ++ after))
          (by simp [Macro.anyNestedList, hlp.1, hss_p])
          (by simp [Macro.anyNestedList, hlg.1, hss_g])]
      · simp [dynamicCells?]

theorem walkWithBlockTransfer_eq_walk (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    (hnoPut : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    walkWithBlockTransfer ctx layout p lib = Unroll.walk ctx layout p lib := by
  unfold walkWithBlockTransfer Unroll.walk
  rw [Cursor.codeWithBlockTransfer_eq_code p hnoGet]
  have hcode : Macro.anyNestedList Cursor.isGetBlock p.code = Bool.false :=
    anyNestedList_takeWhile_false p.todo hnoGet
  rw [anyNestedList_congr_of_no (Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock p.signals) _ hcode]
  split
  · have hchk : ∀ r, Macro.anyNestedList Cursor.isPutBlock r = Bool.false →
        Macro.anyNestedList Cursor.isGetBlock r = Bool.false →
        checkWithBlockTransfer ctx layout p r = Unroll.check ctx layout p r := by
      intro r hrp hrg; funext f
      simp only [checkWithBlockTransfer, Unroll.check]
      rw [cutInWithBlockTransfer_eq_cutIn ctx layout (Nested.resume p r) f hrp hrg]
    rw [hchk [] rfl rfl]
    congr 1
    exact walkLWithBlockTransfer_eq_walkL_both ctx p.signals _ _ lib hchk p.todo [] _ _
      hnoPut hnoGet rfl rfl rfl
  · unfold Nested.flatWithBlockTransfer Nested.flat
    have hcut : p.cutAfterWithBlockTransfer ctx layout = p.cutAfter ctx layout :=
      funext fun f => Cursor.cutAfterWithBlockTransfer_eq_cutAfter ctx p layout f hnoPut hnoGet
    simp only [Cursor.restWithBlockTransfer_eq_rest p hnoGet, Cursor.checkedEffectWithBlockTransfer,
      Cursor.checkedEffect, Cursor.effectWithBlockTransfer_eq_effect ctx p lib hnoGet, hcut]

/-- When `p.todo` contains neither `T.put_block` nor `T.get_block`,
`Unroll.programWithBlockTransfer` agrees with frozen `Unroll.program` on `.ok p`. -/
theorem programWithBlockTransfer_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (hnoPut : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false) :
    (programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (Unroll.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (Unroll.program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithBlockTransfer_eq_walk ctx layout p lib hnoPut hnoGet
  constructor
  · show (walkWithBlockTransfer ctx layout p lib).fx.segment ctx _ =
      (Unroll.walk ctx layout p lib).fx.segment ctx _
    rw [hw]
  · intro σ
    show ((walkWithBlockTransfer ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithBlockTransfer ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    cases hrun : (walkWithBlockTransfer ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hw, hrun]; rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hrun' : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok (f, r) := by
        rw [← hw]; exact hrun
      rw [hrun']
      have hrp : Macro.anyNestedList Cursor.isPutBlock r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hnoPut
        · rw [walkWithBlockTransfer_nested hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_putBlock)
            (fun _ _ _ => rfl) ctx p.signals (checkWithBlockTransfer ctx layout p) lib
            p.todo [] _ hnoPut rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      have hrg : Macro.anyNestedList Cursor.isGetBlock r = Bool.false := by
        cases hb : Macro.anyNestedList (Cursor.siteWithBlockTransfer p.signals)
            p.codeWithBlockTransfer
        · rw [walkWithBlockTransfer_flat hb] at hrun
          obtain ⟨g₀, _, hpair⟩ := Walk.map_ok hrun
          have hr_eq : p.restWithBlockTransfer = r := (Prod.mk.inj hpair).2
          rw [← hr_eq]
          exact anyNestedList_dropWhile_false p.todo hnoGet
        · rw [walkWithBlockTransfer_nested hb] at hrun
          obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkLWithBlockTransfer_preserves_no (fun _ => replayable_no_getBlock)
            (fun _ _ _ => rfl) ctx p.signals (checkWithBlockTransfer ctx layout p) lib
            p.todo [] _ hnoGet rfl
            (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_bt hl'; rfl) g₁ f r hrun
      show (cutInWithBlockTransfer ctx layout (Nested.resume p r) f).toOption.getD .finish =
        (Unroll.cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish
      rw [cutInWithBlockTransfer_eq_cutIn ctx layout (Nested.resume p r) f hrp hrg]

end Unroll

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithBlockTransfer_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithBlockTransfer_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithBlockTransfer_eq_siteWithGetBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithBlockTransfer_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithBlockTransfer_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithBlockTransfer_spec
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithBlockTransfer_site
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.step_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutBlock_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_putBlock_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_getBlock_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_blockTransfer_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlock_pair_withBlockTransfer
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlock_pair_withBlockTransfer
#axiomsClean VeriTile.TileLang.Scale.Cursor.putBlock_then_getBlock_pair
#axiomsClean VeriTile.TileLang.Scale.Cursor.getBlock_then_putBlock_pair
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithBlockTransfer_run
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithBlockTransfer_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithBlockTransfer_cut_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithBlockTransfer_run_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithBlockTransfer_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithBlockTransfer_footprints_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithBlockTransfer_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithBlockTransfer_rest
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithBlockTransfer_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithBlockTransfer_cut
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithBlockTransfer_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.nextWithBlockTransfer_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithBlockTransfer_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithBlockTransfer_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchWithBlockTransfer_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithBlockTransfer_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithBlockTransfer_footprints
#axiomsClean VeriTile.TileLang.Scale.Cursor.codeWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.restWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.prefixWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.stopWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.dynamicCellsWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithBlockTransfer_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithBlockTransfer_eq_site_of_noGetBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.codeWithBlockTransfer_eq_code
#axiomsClean VeriTile.TileLang.Scale.Cursor.restWithBlockTransfer_eq_rest
#axiomsClean VeriTile.TileLang.Scale.Cursor.prefixWithBlockTransfer_eq_localPrefix
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithBlockTransfer_eq_effect
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithBlockTransfer_eq_unitHead
#axiomsClean VeriTile.TileLang.Scale.Unroll.stopWithBlockTransfer_eq_stop
#axiomsClean VeriTile.TileLang.Scale.Unroll.dynamicCellsWithBlockTransfer_eq_dynamicCells
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithBlockTransfer_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithBlockTransfer_eq_cutAfter
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithBlockTransfer_eq_program
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithBlockTransfer_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithBlockTransfer_eq_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithBlockTransfer_eq_cutIn
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithBlockTransfer_eq_walk
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithBlockTransfer_eq_program

end VeriTile.TileLang.Scale
