import VeriTile.TileLang.Scale.PutCutMeta

/-! UNSIGNED (#2804 F3b). The cursor metatheorems for the vectorized `T.put_warp` arm
`Cursor.resolvePutWarpVec` and for the cell-index hoisting `PutVec.hoistList`, as new
statements; the F3 statements of `PutCutMeta.lean` keep their content, and `resolveCut_putWarp`
gains the premise that the call is not vectorized.

- **Admission** (`resolveCut_putWarpVec`): the call with the literal vectorize flag is resolved
  by `resolvePutWarpVec`.
- **Plan** (`putPlanVec_spec`, `putPlanVec_disjoint`, `putPlanVec_congr`): an admitted call has
  a chunk length `c > 0`, a size that is a whole number of chunks, chunk-aligned start offsets
  and disjoint ranges; the plan depends on the bindings, fixed names and floating semantics only.
- **ValidWork** (`resolvePutWarpVec_spec`): a successful cut is issued by a thread `t` and is one
  `PutVec.step` on the plan, for lane `t % 32`; its two events are the signed row's.
- **WorkRuns** (`putWarpVec_pair`): from event `2 j`, the load of source element
  `i = PutVec.elem c (t % 32) j`, then for every returned cell the store of exactly that cell to
  destination element `i`; then the same call at event `2 j + 2` while the lane has a next
  element, and otherwise the rest with the reserved bindings dropped. With
  `PutVec.lane_elem_iff`, the elements of thread `t` are those `i < size` whose chunk `i / c` is on
  lane `t % 32`, as in `cp_warp_impl<N_int4>`.
- **KeepsSignals** (`resolvePutWarpVec_keeps`).
- **Cell indices** (`hoist_binds`): the hoisted assignment binds `cellName x` to the value the
  cell read `x[0]` returns in the thread's frame. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

namespace Cursor

open private scaleArg? from VeriTile.TileLang.DSL.Accepted

theorem resolveCut_putWarpVec (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument)
    (hv : PutVec.vectorized (scaleArg? args `enable_aggressive_vectorize 5) = Bool.true) :
    q.resolveCut (.invoke `T.put_warp args) a layout =
      q.resolvePutWarpVec (.invoke `T.put_warp args) a args := by
  simp [resolveCut, hv]

theorem putPlanVec_congr {q q' : Cursor} (a : Agent) (args : List Argument) (hn : q.names = q'.names)
    (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) : q.putPlanVec a args = q'.putPlanVec a args := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- An admitted vectorized call: chunks of `c > 0` elements, a whole number of them, chunk-aligned
start offsets, and disjoint ranges. -/
theorem putPlanVec_spec {q : Cursor} {a : Agent} {args : List Argument} {P : PutCut.Plan} {c : Nat}
    (h : q.putPlanVec a args = .ok (P, c)) :
    0 < c ∧ P.size % c = 0 ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
      PutCut.disjoint P.src P.dst P.size = Bool.true := by
  unfold putPlanVec at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    cases h
    rename_i hch hn hal
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    exact ⟨PutVec.chunk_pos hch, hn, hal.1, hal.2, ‹_›⟩

theorem putPlanVec_disjoint {q : Cursor} {a : Agent} {args : List Argument} {P : PutCut.Plan}
    {c : Nat} (h : q.putPlanVec a args = .ok (P, c)) {i j : Nat} (hi : i < P.size) (hj : j < P.size) :
    PutCut.shift P.src i ≠ PutCut.shift P.dst j :=
  PutCut.disjoint_ne (putPlanVec_spec h).2.2.2.2 hi hj

/-- **ValidWork, vectorized put_warp.** -/
theorem resolvePutWarpVec_spec {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutWarpVec s a args = .ok n) :
    ∃ cta g t P c k, a = .thread cta g t ∧ q.putDone.putPlanVec a args = .ok (P, c) ∧
      PutCut.stepOf q.names = .ok k ∧
      PutVec.step a P c (t % 32) k (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone = .ok n := by
  unfold resolvePutWarpVec at h
  split at h
  · rename_i cta g t
    simp only [bind, Except.bind] at h
    split at h
    · cases h
    · split at h
      · cases h
      · exact ⟨cta, g, t, _, _, _, rfl, ‹_›, ‹_›, h⟩
  · cases h

private theorem after_empty {ctx : Worker} {p : Cursor} (hc : p.code = []) (hp : p.pending = none)
    (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

/-- **WorkRuns, vectorized put_warp.** At a vectorized `T.put_warp` cut of thread `t` at event
`2 j`, with element `i = PutVec.elem c (t % 32) j` below the size, the cursor issues the plain
load of source element `i`; for every returned cell of a supported dtype, the continuation has an
empty segment and its cut is the plain store of exactly that cell to destination element `i`;
after it the cursor is at the same call with event `2 j + 2` if the lane's next element is below
the size, and otherwise at the statements after the call with the reserved bindings dropped. -/
theorem putWarpVec_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t j c : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.rest = .invoke `T.put_warp args :: ss)
    (hv : PutVec.vectorized (scaleArg? args `enable_aggressive_vectorize 5) = Bool.true)
    (hP : (start f ss p.signals).putDone.putPlanVec ctx.agent args = .ok (P, c))
    (hk : PutCut.stepOf f.names = .ok (2 * j)) (hi : PutVec.elem c (t % 32) j < P.size) :
    ∃ k1, p.cutAfter ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src (PutVec.elem c (t % 32) j)) .plain,
          .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧ p1.code = [] ∧
        (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst (PutVec.elem c (t % 32) j)) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if PutVec.elem c (t % 32) (j + 1) < P.size then
              p2.todo = .invoke `T.put_warp args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.put_warp args
  let q := start f ss p.signals
  have h1 : p.cutAfter ctx layout f = q.resolvePutWarpVec s ctx.agent args := by
    simp [cutAfter, hterm, hrest, resolveCut_putWarpVec _ _ _ _ hv, q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hP' : q.putDone.putPlanVec ctx.agent args = .ok (P, c) := hP
  have hload : q.resolvePutWarpVec s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src (PutVec.elem c (t % 32) j)) .plain,
        .noValue⟩ [] (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolvePutWarpVec, hP', hk', bind, Except.bind, PutVec.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hcv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hcv]
  · simp [code, putNext, q, s, site_putWarp]
  · exact after_empty (by simp [code, putNext, q, s, site_putWarp]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfter ctx layout (p1.frame σ) = q1.resolvePutWarpVec s ctx.agent args := by
      have hr1 : p1.rest = s :: ss := by simp [p1, rest, putNext, q, s, start, site_putWarp]
      simp only [cutAfter, hr1]
      exact resolveCut_putWarpVec _ _ _ _ hv
    have hP1 : q1.putDone.putPlanVec ctx.agent args = .ok (P, c) := by
      rw [← hP]
      apply putPlanVec_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolvePutWarpVec s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst (PutVec.elem c (t % 32) j)) .plain,
          .store cell⟩ [] fun _ => .ok (if PutVec.elem c (t % 32) (j + 1) < P.size then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolvePutWarpVec, hP1, hk1, hv1, bind, Except.bind, PutVec.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

/-- **KeepsSignals, vectorized put_warp.** -/
theorem resolvePutWarpVec_keeps {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutWarpVec s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ PutCut.clear q'.names = PutCut.clear q.names) n := by
  obtain ⟨_, _, t, P, c, k, -, -, -, hs⟩ := resolvePutWarpVec_spec h
  unfold PutVec.step at hs
  simp only [bind, Except.bind, pure, Except.pure] at hs
  repeat' (split at hs)
  all_goals first | (cases hs; done) | skip
  all_goals cases hs
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact ⟨⟨rfl, rfl, rfl⟩, by simp [putNext, PutCut.clear_bind, PutCut.clear_clear]⟩
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    exact ⟨⟨rfl, rfl, rfl⟩, by simp [putNext, PutCut.clear_bind, PutCut.clear_clear]⟩
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    exact ⟨⟨rfl, rfl, rfl⟩, by simp [putDone, PutCut.clear_clear]⟩

end Cursor

/-! ## Cell indices -/

open private assign from VeriTile.TileLang.DSL.Expr in
/-- **Cell index.** In the thread's frame, the hoisted assignment `cellName x = x[0]` binds
`cellName x` to the int32 value `i` that the read of `x[0]` returns, and changes nothing else:
the put's index is the value stored in the thread's own cell. -/
theorem PutVec.hoist_binds {f : Expr.Frame} {x : Name} {i : Int}
    (hv : Expr.eval f (.index x PutVec.zero) = .ok (.integer i)) (hfix : PutVec.cellName x ∉ f.fixed)
    (hold : ∀ w, f.names.lookup (PutVec.cellName x) = some w → ∃ j, w = .integer j) :
    Expr.step f (.assign (.variable (PutVec.cellName x)) (.index x PutVec.zero)) =
      .ok {f with names := (PutVec.cellName x, .integer i) :: f.names} := by
  simp only [Expr.step, hv, bind, Except.bind]
  unfold assign
  simp only [hfix, if_false, bind, Except.bind, pure, Except.pure]
  cases hl : f.names.lookup (PutVec.cellName x) with
  | none => rfl
  | some w =>
    obtain ⟨j, rfl⟩ := hold w hl
    rfl

end VeriTile.TileLang.Scale
