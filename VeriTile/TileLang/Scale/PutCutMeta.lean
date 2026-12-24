import VeriTile.TileLang.Scale.CursorMeta

/-! UNSIGNED (#2804 F3). The cursor metatheorems for the `T.put_warp` cut arm of
`Cursor.resolveCut`. They extend the results of `CursorMeta.lean` to the new arm as new
statements; no existing statement changes.

- **Admission** (`resolveCut_putWarp`): the call without the literal vectorize flag is
  resolved by `resolvePutWarp` (with it, by `resolvePutWarpVec`, F3b).
- **Plan** (`putPlan_disjoint`, `putPlan_size`, `putPlan_vectorized`, `putPlan_congr`): an
  admitted call has a literal size and disjoint source and destination ranges; the vectorized
  copy is refused; the plan depends on the bindings, fixed names and floating semantics only.
- **ValidWork** (`resolvePutWarp_spec`, `PutCut.step_spec`): a successful cut is issued by a
  thread `t` and emits one member: the plain load of source element `i` or the plain store of
  destination element `i`, where `i = t % 32 + 32 * (k / 2)` for the thread's event count
  `k`, with `i` below the size. The load's continuation needs exactly one returned cell.
- **WorkRuns** (`putWarp_pair`): from event `2 j`, the cut is the load of element
  `i = t % 32 + 32 * j`; for every returned cell, the continuation has an empty segment and
  its cut is the store of exactly that cell to destination element `i`; after it, the same
  call continues at event `2 j + 2` if `i + 32` is below the size, and otherwise the statements
  after the call resume with the reserved bindings dropped. With `PutCut.lane_elem_iff`, the
  elements of thread `t` are those `i < size` with `i % 32 = t % 32`, as in `cp_warp`.
- **KeepsSignals** and **ReadFree** (`resolvePutWarp_keeps`, `resolvePutWarp_readFree`). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

namespace Cursor

open private scaleArg? from VeriTile.TileLang.DSL.Accepted

theorem site_putWarp (signals : List Name) (args : List Argument) :
    site signals (.invoke `T.put_warp args) = Bool.true := by
  simp [site]

/-! ## Admission -/

/-- Without the literal `enable_aggressive_vectorize=True` (F3b, `resolveCut_putWarpVec`). -/
theorem resolveCut_putWarp (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument)
    (hv : PutVec.vectorized (scaleArg? args `enable_aggressive_vectorize 5) = Bool.false) :
    q.resolveCut (.invoke `T.put_warp args) a layout =
      q.resolvePutWarp (.invoke `T.put_warp args) a args := by
  simp [resolveCut, hv]

/-! ## The plan -/

theorem putPlan_congr {q q' : Cursor} (a : Agent) (args : List Argument) (hn : q.names = q'.names)
    (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) : q.putPlan a args = q'.putPlan a args := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- The vectorized copy (`enable_aggressive_vectorize=True`) is refused (DL-113). -/
theorem putPlan_vectorized {q : Cursor} {a : Agent} {args : List Argument}
    (hb : TileSignature.binds ⟨[`src, `dst, `size, `dst_pe, `unroll_factor,
      `enable_aggressive_vectorize], 3, 6⟩ args = Bool.true)
    (hv : scaleArg? args `enable_aggressive_vectorize 5 = some (.boolean Bool.true)) :
    q.putPlan a args = .error "vectorized put_warp is not modelled (DL-113)" := by
  simp [putPlan, hb, hv, bind, Except.bind, pure, Except.pure]

/-- An admitted call does not pass the literal `enable_aggressive_vectorize=True`. -/
theorem putPlan_scalar {q : Cursor} {a : Agent} {args : List Argument} {P : PutCut.Plan}
    (h : q.putPlan a args = .ok P) :
    PutVec.vectorized (scaleArg? args `enable_aggressive_vectorize 5) = Bool.false := by
  unfold PutVec.vectorized
  split
  · next hv =>
    exfalso
    by_cases hb : TileSignature.binds ⟨[`src, `dst, `size, `dst_pe, `unroll_factor,
        `enable_aggressive_vectorize], 3, 6⟩ args = Bool.true
    · rw [putPlan_vectorized hb hv] at h; cases h
    · simp [putPlan, hb, bind, Except.bind, pure, Except.pure] at h
  · rfl

/-- An admitted call has a literal size and disjoint source and destination ranges. -/
theorem putPlan_spec {q : Cursor} {a : Agent} {args : List Argument} {P : PutCut.Plan}
    (h : q.putPlan a args = .ok P) :
    scaleArg? args `size 2 = some (.integer P.size) ∧ PutCut.disjoint P.src P.dst P.size = Bool.true := by
  unfold putPlan at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    cases h
    exact ⟨‹_›, ‹_›⟩

theorem putPlan_disjoint {q : Cursor} {a : Agent} {args : List Argument} {P : PutCut.Plan}
    (h : q.putPlan a args = .ok P) {i j : Nat} (hi : i < P.size) (hj : j < P.size) :
    PutCut.shift P.src i ≠ PutCut.shift P.dst j :=
  PutCut.disjoint_ne (putPlan_spec h).2 hi hj

/-! ## ValidWork -/

/-- One event of `PutCut.step`. -/
theorem _root_.VeriTile.TileLang.Scale.PutCut.step_spec {α : Type} {a : Agent} {P : PutCut.Plan}
    {lane k : Nat} {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : PutCut.step a P lane k value again done = .ok n) :
    lane + 32 * (k / 2) < P.size ∧
      ((k % 2 = 0 ∧ n = .emitGroup ⟨a, .access .load (PutCut.shift P.src (lane + 32 * (k / 2))) .plain,
          .noValue⟩ [] (PutCut.loadResult (again (k + 1)))) ∨
       (k % 2 = 1 ∧ ∃ v c, value = some v ∧ PutCut.ofScalar v = some c ∧
          n = .emitGroup ⟨a, .access .store (PutCut.shift P.dst (lane + 32 * (k / 2))) .plain, .store c⟩ []
            fun _ => .ok (if lane + 32 * (k / 2) + 32 < P.size then again (k + 1) none else done))) := by
  unfold PutCut.step at h
  by_cases hi : lane + 32 * (k / 2) < P.size
  · refine ⟨hi, ?_⟩
    by_cases hk : k % 2 = 0
    · simp [hi, hk, PutCut.row_args] at h
      exact .inl ⟨hk, by cases h; rfl⟩
    · refine .inr ⟨by omega, ?_⟩
      cases hv : value with
      | none => simp [hi, hk, hv, PutCut.row_args] at h
      | some v =>
        cases hc : PutCut.ofScalar v with
        | none => simp [hi, hk, hv, hc, PutCut.row_args] at h
        | some c =>
          simp [hi, hk, hv, hc, PutCut.row_args] at h
          exact ⟨v, c, rfl, hc, by cases h; rfl⟩
  · simp [hi] at h
    cases h

/-- **ValidWork, put_warp.** A successful cut is issued by a thread `t` at event `k` of its
pairs and is one step of `PutCut.step` on the call's plan, for lane `t % 32`. -/
theorem resolvePutWarp_spec {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutWarp s a args = .ok n) :
    ∃ c g t P k, a = .thread c g t ∧ q.putDone.putPlan a args = .ok P ∧
      PutCut.stepOf q.names = .ok k ∧
      PutCut.step a P (t % 32) k (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone = .ok n := by
  unfold resolvePutWarp at h
  split at h
  · rename_i c g t
    simp only [bind, Except.bind] at h
    split at h
    · cases h
    · split at h
      · cases h
      · exact ⟨c, g, t, _, _, rfl, ‹_›, ‹_›, h⟩
  · cases h

theorem resolvePutWarp_nonThread {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (ha : ∀ c g t, a ≠ .thread c g t) :
    q.resolvePutWarp s a args = .error "put_warp needs a thread agent" := by
  cases a with
  | thread c g t => exact absurd rfl (ha c g t)
  | _ => rfl

/-- The load's continuation needs exactly one returned cell. -/
theorem loadResult_error {α : Type} (again : Option Expr.Scalar → α) :
    ∀ vs, (∀ c, vs ≠ [some c]) → ∃ msg, PutCut.loadResult again vs = .error msg
  | [some c], h => absurd rfl (h c)
  | [], _ => ⟨_, rfl⟩
  | none :: _, _ => ⟨_, rfl⟩
  | some _ :: _ :: _, _ => ⟨_, rfl⟩

private theorem step_conts {α : Type} {a : Agent} {P : PutCut.Plan} {lane k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : PutCut.step a P lane k value again done = .ok n) :
    Conts (fun x => (∃ k v, x = again k v) ∨ x = done) n := by
  obtain ⟨-, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := PutCut.step_spec h
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact .inl ⟨_, _, rfl⟩
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    split
    · exact .inl ⟨_, _, rfl⟩
    · exact .inr rfl

/-! ## KeepsSignals and ReadFree -/

theorem resolvePutWarp_keeps {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutWarp s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ PutCut.clear q'.names = PutCut.clear q.names) n := by
  obtain ⟨_, _, _, _, _, _, _, _, hs⟩ := resolvePutWarp_spec h
  have hc := step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
  intro vs x hx
  rcases hc vs x hx with ⟨k, v, rfl⟩ | rfl
  · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putNext, PutCut.clear_bind, PutCut.clear_clear]⟩
  · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putDone, PutCut.clear_clear]⟩

/-- **ReadFree, put_warp.** Every continuation runs the same call again or the rest. -/
theorem resolvePutWarp_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolvePutWarp s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, _, _, _, _, _, hs⟩ := resolvePutWarp_spec h
  have hc := step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
  intro vs x hx
  rcases hc vs x hx with ⟨k, v, rfl⟩ | rfl
  · exact hrf
  · exact hrf.tail

/-! ## WorkRuns: one pair -/

private theorem after_empty {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

/-- **WorkRuns, put_warp.** At a `T.put_warp` cut of thread `t` at event `2 j`, with element
`i = t % 32 + 32 * j` below the size, the cursor issues the plain load of source element `i`.
For every returned cell of a supported dtype, the continuation has an empty segment, and its cut
is the plain store of exactly that cell to destination element `i`. After the store the cursor
keeps the signals, fixed names and floating semantics, and the bindings without the reserved
ones; it is at the same call with event `2 j + 2` if `i + 32` is below the size, and otherwise
at the statements after the call with the reserved bindings dropped. -/
theorem putWarp_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {c : Cta} {g t j : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread c g t) (hterm : p.terminal = none)
    (hrest : p.rest = .invoke `T.put_warp args :: ss)
    (hP : (start f ss p.signals).putDone.putPlan ctx.agent args = .ok P)
    (hk : PutCut.stepOf f.names = .ok (2 * j)) (hi : t % 32 + 32 * j < P.size) :
    ∃ k1, p.cutAfter ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src (t % 32 + 32 * j)) .plain,
          .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧ p1.code = [] ∧
        (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst (t % 32 + 32 * j)) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if t % 32 + 32 * j + 32 < P.size then
              p2.todo = .invoke `T.put_warp args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.put_warp args
  let q := start f ss p.signals
  have h1 : p.cutAfter ctx layout f = q.resolvePutWarp s ctx.agent args := by
    simp [cutAfter, hterm, hrest, resolveCut_putWarp _ _ _ _ (putPlan_scalar hP), q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hP' : q.putDone.putPlan ctx.agent args = .ok P := hP
  have hload : q.resolvePutWarp s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src (t % 32 + 32 * j)) .plain, .noValue⟩ []
        (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolvePutWarp, hP', hk', bind, Except.bind, PutCut.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hv]
  · simp [code, putNext, q, s, site_putWarp]
  · exact after_empty (by simp [code, putNext, q, s, site_putWarp]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfter ctx layout (p1.frame σ) = q1.resolvePutWarp s ctx.agent args := by
      have hr1 : p1.rest = s :: ss := by simp [p1, rest, putNext, q, s, start, site_putWarp]
      simp only [cutAfter, hr1]
      exact resolveCut_putWarp _ _ _ _ (putPlan_scalar hP)
    have hP1 : q1.putDone.putPlan ctx.agent args = .ok P := by
      rw [← hP]
      apply putPlan_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hv
    have hst : q1.resolvePutWarp s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst (t % 32 + 32 * j)) .plain,
          .store cell⟩ [] fun _ => .ok (if t % 32 + 32 * j + 32 < P.size then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolvePutWarp, hP1, hk1, hv1, bind, Except.bind, PutCut.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

end Cursor
end VeriTile.TileLang.Scale
