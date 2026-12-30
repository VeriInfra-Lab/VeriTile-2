import bench.tilelang.deepep_v1.GeneratedK23Rest

/-! # #2597 K23, round 87: no CTA `bx ≥ 1` event bumps a rendezvous counter, and the `DD:70` order
without `hdisc`

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition.

The round 30–33 post-store theorems take `hdisc`, the roster discipline of the whole trace. Their
proof uses it only through `k23_order70_3`, at the rendezvous counter `BlocksCut.counter 0` of the
`DD:61`/`DD:70` barriers, and only for CTA 0 agents. This module runs `k23_order70_3` on the CTA 0
entries of the trace instead (`genK23_order70F`). There the discipline is the proved CTA 0 roster
chain (`genK23_cta0_rosters_range` with `genK23_restCol` and `genK23_restColG`). The held-wait
premise moves from the whole trace to the CTA 0 entries because no CTA `bx ≥ 1` entry writes a
rendezvous counter (`genK23_noRdv_trace`), so the value of `BlocksCut.counter 0` is the same on both
(`k23_value_filter`).

**No CTA `bx ≥ 1` event bumps a rendezvous counter.** `NCB5` is `NCB4` with `k23BQ`: no statement,
at any depth, is a call other than `T.sync_threads` (so no `T.sync_blocks`, `T.barrier_blocks`,
`T.wait_*` or `T.put_warp`). The `NCB4` chain is copied for it (`nc5_*`, `*_colc5`); the `bx ≥ 1`
arm `bxRestW tx` satisfies it (`bxRestW_colc5`), and every program state a CTA `bx ≥ 1` thread
reaches after its start step has `NCB5` code (`genK23_reach_colc5`, `genK23_restStart5`). At an
`NCB5` site the cut emits either the signal-guard load of a branch or the `T.sync_threads` event on
the CTA phase object, and neither bumps a rendezvous counter (`resolveCut_noRdv`, `cutIn_noRdv`).
So every group a CTA `bx ≥ 1` thread waits to fire is `NoRdvE` (`genK23_restNoRdv`), and with no
delivered transfer in the history (`genK23_noDelivered`) so is every CTA `bx ≥ 1` trace entry.

The `DD:111` exchange is not an event: the channel loop holds no site (`chanLoopW_plain`), so it is
a segment step. The `DD:114` `T.sync_threads` events are on `SyncCut.phaseObject ⟨r, [bx]⟩ 128`.

Not proved here: `RosterDiscipline` of the whole trace (the `bx ≥ 1` phase-object discipline,
`K23BxRestRoster`); the post-store theorems no longer need it.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The `NCB5` chain (the round 85 `NCB4` chain with `k23BQ`) -/

/-- Round 87. `s` itself is a call other than `T.sync_threads`. None occurs in the `bx ≥ 1` arm
`bxRestW`. -/
def k23BQ : Statement → Bool
  | .invoke `T.sync_threads _ => Bool.false
  | .invoke _ _ => Bool.true
  | _ => Bool.false

/-- Round 87. The statement predicate of `NCB5`: `k23CQ4`, or `k23BQ`. -/
def k23CQ5 (s : Statement) : Bool := k23CQ4 s || k23BQ s

def NCB5 (l : List Statement) : Prop := Macro.anyNestedList k23CQ5 l = Bool.false

theorem nc5_nil : NCB5 [] := rfl

theorem nc5_cons {s : Statement} {l : List Statement} :
    NCB5 (s :: l) ↔ Macro.anyNested k23CQ5 s = Bool.false ∧ NCB5 l := by
  simp only [NCB5, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nc5_tail {s : Statement} {l : List Statement} (h : NCB5 (s :: l)) : NCB5 l := (nc5_cons.1 h).2

theorem nc5_append : ∀ {l m : List Statement}, NCB5 (l ++ m) ↔ NCB5 l ∧ NCB5 m
  | [], m => by simp [nc5_nil]
  | s :: ss, m => by
    rw [List.cons_append, nc5_cons, nc5_cons, nc5_append]
    exact and_assoc.symm

theorem nc5_head {s : Statement} (h : Macro.anyNested k23CQ5 s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false ∧ k23CallQ s = Bool.false ∧ k23RQ s = Bool.false ∧
      k23BQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ5, k23CQ4, k23CQ3, k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact ⟨h1.1.1.1.1.1, h1.1.1.1.1.2, h1.1.1.1.2, h1.1.1.2, h1.2⟩

theorem nc5_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ5 (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ5 B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ5, k23CQ4, k23BQ, k23CQ3, k23SQ, k23CQ, k23CallQ, k23ColQ, k23RQ]

theorem nc5_units {i : Name} {B : List Statement} (hB : NCB5 B) : ∀ vs, NCB5 (Unroll.units i B vs)
  | [] => nc5_nil
  | v :: vs => show NCB5 (Unroll.unit i v B :: Unroll.units i B vs) from
      nc5_cons.2 ⟨by rw [nc5_unit]; exact hB, nc5_units hB vs⟩

theorem nc5_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB5 l
  | [], _ => nc5_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nc5_cons.2 ⟨?_, nc5_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, k23CQ5, k23CQ4, k23BQ, k23CQ3, k23SQ, Place.storeName, Value.callNames, k23CQ, k23ColQ, k23CallQ, k23RQ, Statement.namesCut]

theorem nc5_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ5 s = Bool.false) : NCB5 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem nc5_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ5 (.branch c yes no) = Bool.false) : NCB5 yes ∧ NCB5 no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem nc5_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB5 l → NCB5 (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact nc5_dropWhile p (nc5_tail h)
    · exact h


theorem resolveSt_colc5 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB5 q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc5 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB5 q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine nc5_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ5, k23CQ4, k23BQ, k23CQ3, k23SQ, Place.storeName, Value.callNames, k23CQ, k23CallQ, k23ColQ, k23RQ, hd]

theorem resolveWait_colc5 {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB5 q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc5 {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB5 (s :: q.todo)) (tl : NCB5 q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB5 (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc5 {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB5 (s :: q.todo)) (tl : NCB5 q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB5 (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc5 {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB5 (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nc5_cons.1 hN
  refine nc5_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nc5_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB5 body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nc5_nil
    · simpa using nc5_append.2 ⟨hb, nc5_cons.2 ⟨h1, nc5_nil⟩⟩

theorem resolveCut_colc5 {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB5 (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  have tl := nc5_tail hN
  have hs := (nc5_head (nc5_cons.1 hN).1).1
  have hq := (nc5_head (nc5_cons.1 hN).1).2.1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc5 hN hg
    | with_reducible exact resolveSt_colc5 tl h
    | exact resolveLd_colc5 (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc5 tl h
    | with_reducible exact resolveBlockBarrier_colc5 hN tl h
    | with_reducible exact resolveRendezvous_colc5 hN tl h
    | cases h

theorem cutAfter_colc5 {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB5 p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc5 ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc5_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nc5_nil) (Cursor.emitActions_todo _ ops)


def WalkColc5 (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB5 r

theorem dynK_colc5 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc5 K)
    (hB : WalkColc5 Wb) (hBc : NCB5 B) (hA : NCB5 after) :
    ∀ vs, WalkColc5 (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc5 hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nc5_cons.2 ⟨?_, nc5_append.2 ⟨nc5_units hBc vs, hA⟩⟩
        rw [nc5_unit]
        exact nc5_append.2 ⟨nc5_replayable hR, h0⟩
      · cases hk

theorem leaf_colc5 (chk : Expr.Frame → Except String Unit) (r : List Statement) (hr : NCB5 r) :
    WalkColc5 (Walk.leaf chk r) := fun f g r' h => by
  obtain ⟨-, -, he⟩ := Walk.map_ok h
  cases he
  exact hr

/-- Round 87. `walk_colc5` for a list walk (`Unroll.walkL`), with any signals and check. -/
theorem walkL_colc5 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk), (NCB5 after → WalkColc5 K) → NCB5 (l ++ after) →
      WalkColc5 (Unroll.walkL ctx signals chk l after K lib) := by
  intro l after K hK hN
  refine Unroll.walkL_rec ctx signals chk lib
    (fun W l => NCB5 l → WalkColc5 W)
    (fun s after _ hN' => leaf_colc5 _ _ hN')
    (fun e _ _ f0 _ _ h => by cases h)
    (fun s _ K hK hN' f0 g r h => by
      obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
      exact hK (nc5_tail hN') f1 g r h1)
    (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
    (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
    (fun _ => leaf_colc5 _ _ nc5_nil)
    l after K hK hN
  · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb] at hk
      obtain ⟨h1, h2⟩ := nc5_cons.1 hN'
      obtain ⟨hy, hn⟩ := nc5_branch h1
      refine hP b (nc5_append.2 ⟨?_, h2⟩) f0 g r hk
      cases b
      · simpa using hn
      · simpa using hy
    · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
      cases hk
  · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
    obtain ⟨h1, h2⟩ := nc5_cons.1 hN'
    have hBc := nc5_dynamic hd h1
    exact dynK_colc5 (hK h2) (hB hBc) hBc h2 vs f0 g r hk

theorem walk_colc5 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB5 p.todo) : WalkColc5 (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    exact walkL_colc5 p.todo [] _ (fun _ => leaf_colc5 _ _ nc5_nil) (by simpa using hN) f0 g r h1
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nc5_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc5 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB5 p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB5 q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nc5_cons.1 hN
      rw [nc5_unit] at h1
      have hs : NCB5 (t :: S) := (nc5_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCB5 q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_colc5 (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nc5_cons.2 ⟨by rw [nc5_unit]; exact nc5_append.2 ⟨nc5_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc5 hN h
  · exact cutAfter_colc5 hN h


/-! ## `NCB5` at the reachable program states of the CTAs `bx ≥ 1` -/

/-- Round 87. The `bx ≥ 1` arm has `NCB5` code. -/
theorem bxRestW_colc5 (tx : Nat) : NCB5 (bxRestW tx) := by
  unfold NCB5
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

/-- Round 87. One program step from a cursor whose walk rest is `NCB5` has `NCB5`
continuations (`cutIn_colc5`). -/
theorem genK23_next_colc5W (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → NCB5 fr.2) :
    Cursor.Conts (fun q => NCB5 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_colc5 (hw fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

theorem genK23_next_colc5 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB5 p.todo) :
    Cursor.Conts (fun q => NCB5 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) :=
  genK23_next_colc5W plan N E C T r bx tx σ fun fr hr => walk_colc5 _ p hi (p.frame σ) fr.1 fr.2 hr

def K23CurColc5 : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB5 p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB5 p.todo

/-- Round 87. **The start step of the CTAs `bx ≥ 1`** (named): every program state that the first
step of a CTA `bx ≥ 1` start cursor reaches has `NCB5` code. -/
def K23RestStart5 (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx p σ c, 1 ≤ bx → l.start (genAgent r bx tx) = some (.ok p) →
    ((l.program (genAgent r bx tx)).next (.ok p) σ).cursor = some c → K23CurColc5 c

/-- CANDIDATE (round 87). **`NCB5` at every reachable program state of a CTA `bx ≥ 1`** but its
start cursor, given the start step (`K23RestStart5`). -/
theorem genK23_reach_colc5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hst : K23RestStart5 (genK23Launch plan env σ₀ N E C A T))
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (h1 : 1 ≤ bx)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    (∃ p, c = .ready (.ok p) ∧ (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) ∨
      K23CurColc5 c := by
  induction h with
  | @start pc h =>
    cases pc with
    | error e => exact .inr fun p hp => by cases hp
    | ok p => exact .inl ⟨p, rfl, h⟩
  | @next pc σ c hpc hc ih =>
    refine .inr ?_
    rcases ih with ⟨p, hp, hs⟩ | ih
    · cases hp
      exact hst r bx tx p σ c h1 hs hc
    · rw [genK23_program plan env σ₀ hr hbx htx] at hc
      cases pc with
      | error e =>
        change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
        cases hc
      | ok p =>
        have hg := genK23_next_colc5 plan N E C T r bx tx σ (ih p rfl)
        revert hc hg
        generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
          (genLib plan N E C T r bx tx)).next (.ok p) σ = n
        intro hc hg
        cases n with
        | finish => cases hc
        | emitGroup h t k =>
          cases hc
          exact hg
  | fire _ _ ih =>
    refine .inr fun p hp => ?_
    rcases ih with ⟨p', hp', -⟩ | ih
    · cases hp'
    · exact ih _ _ hp


section
variable {ctx : Worker} {lib : Ops.Library}

/-- Round 87. `startB_rest` for `NCB5`: the start walk of a CTA `bx ≥ 1` leaves `NCB5` code. -/
theorem startB_rest5 (layout : Addr → Option Frontend.SignalRegion.Reading) (fr : Expr.Frame)
    (N E C A T r bx tx : Nat) (hbx : bx ≠ 0) {f g : Expr.Frame} {rest : List Statement}
    (hf : f.names.lookup `bx = some (.integer bx))
    (h : (Unroll.walk ctx layout (Cursor.start fr (k23StartTodo N E C A T r tx) []) lib).run f =
      .ok (g, rest)) : NCB5 rest := by
  unfold Unroll.walk at h
  split at h
  · obtain ⟨f0, h0, h⟩ := Expr.bind_ok h
    cases h0
    change (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).run _ = _ at h
    rw [k23Pre_eq, walkL_appendU] at h
    obtain ⟨f1, h1, h2⟩ := walkL_plain_run _ _ _ _ _ (k23Pre_plain N E C A T r tx) h
    have hp1 : Pinned [(`bx, .integer bx)] f1 :=
      stmtsFx_pinKeep (k23PreS N E C A T r tx)
        (npb_noPinBind (fun x hx => by simp at hx; simp [hx]) (k23PreS_npb N E C A T r tx)) _ f1
        (fun n v hm => by simp at hm; obtain ⟨rfl, rfl⟩ := hm; exact hf) h1
    have hbx1 : f1.names.lookup `bx = some (.integer bx) := hp1 `bx _ (by simp)
    rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl] at h2
    simp only [Unroll.walkL, Unroll.walkS] at h2
    have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
    rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)] at h2
    obtain ⟨v, hv, hk⟩ := Expr.bind_ok h2
    beta_reduce at hv
    rw [eval_bx0_false hbx hbx1] at hv
    cases hv
    exact walkL_colc5 (bxRestW tx) _ _ (fun _ => leaf_colc5 _ _ nc5_nil)
      (by simpa using bxRestW_colc5 tx) _ _ _ hk
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

end

/-- CANDIDATE (round 87). **`K23RestStart5` holds for the generated launch** (`startB_rest5`). -/
theorem genK23_restStart5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestStart5 (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx p σ c h1 hs hc
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some hs
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  rw [genK23_program plan env σ₀ hr hbx htx] at hc
  have hg := genK23_next_colc5W plan N E C T r' bx tx (p := p) σ (fun fr hw => by
    obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
    have hfr := toExecFrame_eq hf
    subst hfr
    exact startB_rest5 _ _ N E C A T r' bx tx (by omega) (by rfl) hw)
  revert hc hg
  generalize (Unroll.program (genArgs N E C T r' bx tx).worker (genArgs N E C T r' bx tx).signalRegion
    (genLib plan N E C T r' bx tx)).next (.ok p) σ = n
  intro hc hg
  cases n with
  | finish => cases hc
  | emitGroup h t k =>
    cases hc
    exact hg

/-! ## No rendezvous bump at an `NCB5` site -/

/-- Round 87. An event writes no rendezvous counter. -/
def NoRdvE (e : Event) : Prop := ∀ b, e.bump? = some b → ∀ i, b.counter ≠ .rendezvous i

/-- Round 87. The `T.sync_threads` events are on the CTA phase object. -/
theorem noRdv_half (c : Cta) (threads k : Nat) : NoRdvE (SyncCut.half c threads k) := by
  intro b hb i
  unfold SyncCut.half at hb
  split at hb
  · simp only [Event.bump?, Option.some.injEq] at hb
    subst hb
    simp [SyncCut.phaseObject]
  · simp [Event.bump?] at hb

/-- CANDIDATE (round 87). **A cut at an `NCB5` site bumps no rendezvous counter**: it is a
branch's signal-guard load or the `T.sync_threads` event on the CTA phase object. -/
theorem resolveCut_noRdv {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hs : Macro.anyNested k23CQ5 s = Bool.false) (h : q.resolveCut s a layout = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, NoRdvE y.event := by
  obtain ⟨hn, -, -, hrq, hbq⟩ := nc5_head hs
  have guard : ∀ {p reading mode}, q.guardCut s a p reading mode = .ok (.emitGroup x xs k) →
      ∀ y ∈ x :: xs, NoRdvE y.event := by
    intro p reading mode hg
    obtain ⟨-, c, yes, no, -, he⟩ := Cursor.guardCut_eq hg
    obtain ⟨kg, he', -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
      (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
    rw [he'] at he
    simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    intro y hy b hb
    simp only [List.mem_singleton] at hy
    subst hy
    simp [Event.bump?] at hb
  have bb : q.resolveBlockBarrier s a = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, NoRdvE y.event := by
    intro hb
    obtain ⟨c, -, -, threads, k', -, -, -, -, he⟩ := Cursor.resolveBlockBarrier_spec hb
    simp only [Next.emitGroup.injEq] at he
    obtain ⟨rfl, rfl, -⟩ := he
    intro y hy
    simp only [List.mem_singleton] at hy
    subst hy
    exact noRdv_half c threads k'
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hn; done)
    | (simp [k23RQ] at hrq; done)
    | (simp [k23BQ] at hbq; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guard hg
    | exact bb h
    | cases h

theorem cutAfter_noRdv {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCB5 p.todo) (h : p.cutAfter ctx layout f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, NoRdvE y.event := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
  · rename_i s ss _ hr
    refine resolveCut_noRdv ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc5_append.1 hN).2
    rw [hr] at h2
    exact (nc5_cons.1 h2).1
  · cases h
  · rename_i R hR _
    rw [hT] at hR
    cases hR

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 87). **`cutIn` at `NCB5` code bumps no rendezvous counter**, at a cursor with
no terminal (`cutIn_membersCol`'s induction). -/
theorem cutIn_noRdv {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCB5 p.todo) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, NoRdvE y.event := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f x xs k with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hN' := hN
      rw [hp] at hN'
      obtain ⟨h1, -⟩ := nc5_cons.1 hN'
      rw [nc5_unit] at h1
      have hs : NCB5 (t :: S) := (nc5_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, e⟩ := Walk.map_ok h
          cases n0 with
          | finish => cases e
          | emitGroup e0 es k0 =>
            cases e
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hs h0 rfl
            · exact resolveCut_noRdv (q := Cursor.start g S p.signals) (nc5_cons.1 hs).1 h0
        · cases h
    · exact cutAfter_noRdv hT hN h
  · exact cutAfter_noRdv hT hN h

/-- CANDIDATE (round 87). **One program step's group bumps no rendezvous counter**, at a cursor
with no terminal whose walk leaves `NCB5` code. -/
theorem genK23_next_noRdv (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hT : p.terminal = none)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → NCB5 fr.2)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (genLib plan N E C T r bx tx)).next (.ok p) σ = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, NoRdvE y.event := by
  change (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at h
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr =>
    rw [hr] at h
    change (Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => rw [hcut] at h; cases h
    | ok n =>
      rw [hcut] at h
      cases h
      exact cutIn_noRdv (p := Nested.resume p fr.2) hT (hw fr hr) hcut

/-- Round 87. **No group of a CTA `bx ≥ 1` thread bumps a rendezvous counter** (named). -/
def K23RestNoRdv (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx h t k, 1 ≤ bx → PCReach l (genAgent r bx tx) (.waiting h t k) → ∀ x ∈ h :: t, NoRdvE x.event

/-- CANDIDATE (round 87). **`K23RestNoRdv` holds for the generated launch**: at the start the walk
takes the `bx ≠ 0` arm and leaves `NCB5` code (`startB_rest5`); later cursors have `NCB5` code
(`genK23_reach_colc5`, `genK23_restStart5`); no reachable cursor has a terminal
(`genK23_reach_tn`). -/
theorem genK23_restNoRdv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestNoRdv (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx h t k h1 hw x hx
  obtain ⟨pc0, hs0⟩ := pcReach_started hw
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some hs0
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  cases hw with
  | @next pc σ _ hpc hc =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some _ at hc
      cases hc
    | ok p =>
      generalize hn : (Unroll.program (genArgs N E C T r' bx tx).worker (genArgs N E C T r' bx tx).signalRegion
        (genLib plan N E C T r' bx tx)).next (.ok p) σ = n at hc
      cases n with
      | finish => cases hc
      | emitGroup h' t' k' =>
        cases hc
        refine genK23_next_noRdv plan N E C T r' bx tx σ
          (genK23_reach_tn plan env σ₀ hN hr hbx htx hpc p rfl) (fun fr hwr => ?_) hn x hx
        rcases genK23_reach_colc5 plan env σ₀ (genK23_restStart5 plan env σ₀ hN) hr hbx htx h1 hpc with
          ⟨p', hp', hs⟩ | h5
        · cases hp'
          obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
          have hfr := toExecFrame_eq hf
          subst hfr
          exact startB_rest5 _ _ N E C A T r' bx tx (by omega) rfl hwr
        · exact walk_colc5 _ p (h5 p rfl) _ _ _ hwr

/-! ## From the groups to the trace -/

/-- CANDIDATE (round 87). **No delivered occurrence**: no group initiates a transfer
(`genK23_grpNT`), so no transfer is pending and no delivery step fires. -/
theorem genK23_noDelivered (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ o ∈ f.history, ∀ a t v, o ≠ .delivered a t v := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f →
      RunReach (genK23Launch plan env σ₀ N E C A T) s → s.pending = [] →
      (∀ o ∈ s.history, ∀ a t v, o ≠ .delivered a t v) → ∀ o ∈ f.history, ∀ a t v, o ≠ .delivered a t v := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      intro hR h0 hd
      refine ih (runReach_step hR st) ?_ ?_
      · cases st with
        | segment => exact h0
        | fire atPC _ events =>
          exact (k23_fireGroup_pending events fun x hx =>
            (genK23_grpNT plan env σ₀ hN _ _ _ _ (hR.1 _ _ atPC) x hx).2).trans h0
        | deliver outstanding => rw [h0] at outstanding; simp at outstanding
      · cases st with
        | segment =>
          intro o ho a t v
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hd o ho a t v
          · simp
        | fire atPC _ events =>
          rw [fireGroup_history events]
          intro o ho a t v
          simp only [List.mem_append, List.mem_map] at ho
          rcases ho with ho | ⟨y, -, rfl⟩
          · exact hd o ho a t v
          · simp
        | deliver outstanding => rw [h0] at outstanding; simp at outstanding
  exact H run (runReach_initial _ σ) rfl (by simp [Launch.initial])

/-- CANDIDATE (round 87). **No CTA `bx ≥ 1` trace entry bumps a rendezvous counter**, in every run
(`genK23_restNoRdv`, `genK23_noDelivered`). -/
theorem genK23_noRdv_trace (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ∀ y ∈ f.trace, cta0Agent y.1 = Bool.false → NoRdvE y.2 := by
  intro y hy hc
  have hy' : y ∈ f.history.filterMap Occurrence.event? := hy
  obtain ⟨o, ho, hoy⟩ := List.mem_filterMap.1 hy'
  cases o with
  | segment => simp [Occurrence.event?] at hoy
  | delivered a t v => exact absurd rfl (genK23_noDelivered plan env σ₀ hN run _ ho a t v)
  | issued a x =>
    simp only [Occurrence.event?, Option.some.injEq] at hoy
    subst hoy
    obtain ⟨h, t, k, hw, hx⟩ := (run_reach run).2 _ ho
    have hact := genK23_ownActor_all plan env σ₀ N E C A T a h t k hw x hx
    obtain ⟨pc0, hs0⟩ := pcReach_started hw
    obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs0
    have h1 : 1 ≤ bx := by
      rcases Nat.eq_zero_or_pos bx with rfl | h
      · simp only [hact] at hc
        simp [genAgent, cta0Agent] at hc
      · exact h
    exact genK23_restNoRdv plan env σ₀ hN r bx tx h t k h1 hw x hx

/-! ## The `DD:70` order on the CTA 0 entries -/

/-- Round 87. Entries outside `p` that do not write `c` leave the value of `c` unchanged. -/
theorem k23_value_filter {init : Counter → Nat} {c : Counter} {p : Agent × Event → Bool} :
    ∀ {tr : Trace}, (∀ x ∈ tr, p x = Bool.false → ∀ b, x.2.bump? = some b → b.counter ≠ c) →
      Counter.value init (tr.filter p) c = Counter.value init tr c := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil => intro _; rfl
  | append_singleton tr x ih =>
    intro h
    have hv : ∀ l : Trace, Counter.value init (l ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value init l c) b.amount
          else Counter.value init l c
        | none => Counter.value init l c := fun l => by
      unfold Counter.value; rw [List.foldl_append]; rfl
    have ih' := ih (fun y hy => h y (by simp [hy]))
    rw [List.filter_append]
    cases hp : p x
    · rw [List.filter_cons, if_neg (by simp [hp]), List.filter_nil, List.append_nil, hv, ih']
      cases hb : x.2.bump? with
      | none => rfl
      | some b => exact (if_neg (h x (by simp) hp b hb)).symm
    · rw [List.filter_cons, if_pos hp, List.filter_nil, hv, hv, ih']

/-- Round 87. An entry of a filtered list splits the list at a prefix with the same filter. -/
theorem k23_filter_split {α : Type} {p : α → Bool} {x : α} :
    ∀ {l pre' post' : List α}, l.filter p = pre' ++ x :: post' →
      ∃ pre post, l = pre ++ x :: post ∧ pre.filter p = pre'
  | [], pre', post', h => by simp at h
  | a :: l, pre', post', h => by
    by_cases ha : p a = Bool.true
    · rw [List.filter_cons, if_pos ha] at h
      cases pre' with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at h
        obtain ⟨rfl, -⟩ := h
        exact ⟨[], l, rfl, rfl⟩
      | cons b pre'' =>
        simp only [List.cons_append, List.cons.injEq] at h
        obtain ⟨rfl, h⟩ := h
        obtain ⟨pre, post, rfl, hf⟩ := k23_filter_split h
        exact ⟨a :: pre, post, rfl, by rw [List.filter_cons, if_pos ha, hf]⟩
    · rw [List.filter_cons, if_neg ha] at h
      obtain ⟨pre, post, rfl, hf⟩ := k23_filter_split h
      exact ⟨a :: pre, post, rfl, by rw [List.filter_cons, if_neg ha, hf]⟩

/-- CANDIDATE (round 87). **The `DD:70` rendezvous order for the generated launch, with no
`hdisc`.** As `genK23_order70H`, with the roster discipline of the whole trace replaced by the
proved CTA 0 roster chain: `k23_order70_3` runs on the CTA 0 entries of the trace, whose discipline
is `genK23_cta0_rosters_range` (with `genK23_restCol` and `genK23_restColG`), and whose held waits on
`BlocksCut.counter 0` are the run's (`Run.waits_held`), because no CTA `bx ≥ 1` entry writes that
counter (`genK23_noRdv_trace`, `k23_value_filter`). In every run from the int32 range, the `DD:70`
return of thread `(r, tx)` of CTA 0 comes after every rank's `DD:66` and `DD:68` stores and `DD:70`
word release. -/
theorem genK23_order70F (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre := by
  have disc := genK23_cta0_rosters_range plan env σ₀ hS hP hNE hro hR (genK23_restCol _ _ _ hN)
    (genK23_restColG _ _ _ hN) run
  have trX : f.trace.filter (fun y => cta0Agent y.1) = pre.filter (fun y => cta0Agent y.1) ++
      (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post.filter (fun y => cta0Agent y.1) := by
    rw [tr, List.filter_append, List.filter_cons_of_pos (by rfl)]
  have hheld : ∀ pre' a cmp n m post', f.trace.filter (fun y => cta0Agent y.1) =
      pre' ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post' →
      cmp.holds (Counter.value (genK23Launch plan env σ₀ N E C A T).initialCount pre' (BlocksCut.counter 0)) n := by
    intro pre' a cmp n m post' e
    obtain ⟨pre0, post0, e0, hf⟩ := k23_filter_split e
    have held := Run.waits_held run e0 (by intro p h; simp [BlocksCut.counter] at h)
    rw [← hf, k23_value_filter]
    · exact held
    · intro y hy hc b hb
      have hyt : y ∈ f.trace := by rw [e0]; exact List.mem_append_left _ hy
      exact genK23_noRdv_trace plan env σ₀ hN run y hyt hc b hb _
  have hown : ∀ j t, j < N → t < 128 →
      ownOf (genAgent j 0 t) (f.trace.filter fun y => cta0Agent y.1) <+: k23Own3 N E j t ∨
        k23Own3 N E j t <+: ownOf (genAgent j 0 t) (f.trace.filter fun y => cta0Agent y.1) := by
    intro j t hj ht
    have e : ownOf (genAgent j 0 t) (f.trace.filter fun y => cta0Agent y.1) = ownOf (genAgent j 0 t) f.trace := by
      simp only [ownOf, List.filter_filter]
      congr 1
      funext y
      by_cases hy : y.1 = genAgent j 0 t
      · simp [hy, genAgent, cta0Agent]
      · simp [hy]
    rw [e]
    exact genK23_cta0_link3H plan env σ₀ hS hj ht hNE
      (fun _ _ hc _ _ y _ _ => genK23_segPre12_run plan env σ₀
        (by have := hS.2.1; unfold int32Limit; omega) (fun _ _ hr'' _ => k23NTIn_of_range hR hr'') hj ht hc y) run
  intro j t hj ht y hy
  exact (List.mem_filter.1 (k23_order70_3 hro disc hheld hown hr trX j t hj ht y hy)).1

#axiomsClean nc5_head
#axiomsClean nc5_unit
#axiomsClean nc5_replayable
#axiomsClean resolveCut_colc5
#axiomsClean cutIn_colc5
#axiomsClean bxRestW_colc5
#axiomsClean genK23_reach_colc5
#axiomsClean startB_rest5
#axiomsClean genK23_restStart5
#axiomsClean noRdv_half
#axiomsClean resolveCut_noRdv
#axiomsClean cutAfter_noRdv
#axiomsClean cutIn_noRdv
#axiomsClean genK23_next_noRdv
#axiomsClean genK23_restNoRdv
#axiomsClean genK23_noDelivered
#axiomsClean genK23_noRdv_trace
#axiomsClean k23_value_filter
#axiomsClean k23_filter_split
#axiomsClean genK23_order70F
#print axioms genK23_restNoRdv
#print axioms genK23_noRdv_trace
#print axioms genK23_order70F

end VeriTile.Bench.DeepEP.GeneratedK23
