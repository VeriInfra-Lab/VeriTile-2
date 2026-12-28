import bench.tilelang.deepep_v1.GeneratedK23Launch

/-! # #2597 K23, rounds 34 and 85: the CTAs `bx ≥ 1` and the column cells

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition. Split from `GeneratedK23Launch` because that module is close to the 10 min
build guard. Round 85 ports the round-34 draft to main's front end and proves its two start
obligations, so `K23RestCol` holds for the generated launch (`genK23_restCol`).

**Main's semantics for `bx ≥ 1`.** On main a CTA `bx ≥ 1` thread is no longer stopped at
`DD:110` (`dd110P_step`): its start walk runs the prefix, takes the `bx ≠ 0` arm `bxRestW tx`
(`startB_walkPin`, `startB_rest`, with `eval_bx0_false`), and walks it under main's rules. The
channel loop (`DD:100`–`DD:112`) holds no site, so main's walk of the arm runs the `dst_rank`
assignment and the whole channel loop as plain steps and stops at the `DD:113` block barrier
(`walkL_bxRestW`, `walkS_chanLoopW`): the walk reaches `DD:110` and runs past it, and the promoted
`DD:110` is an int32 addition (`dd110P_step`). Not proved here: that the `stmtFx` of the channel
loop succeeds (its `Expr.step` run), which `dd110P_step` covers only per step.

**The code invariant `NCB3`.** `k23RQ` flags every store into a column buffer (the `DD:75` update
included) and every `T.st`, `T.ld` and `T.copy` call. `NCB3` is `NCB2` with `k23RQ`, at any depth.
The `bx ≥ 1` arm `bxRestW tx` satisfies it (`bxRestW_colc3`, by `decide`); the start code does
not, because it holds the `bx == 0` arm. One program step keeps it (`genK23_next_colc3`). So every
program state that a CTA `bx ≥ 1` thread reaches is its start cursor or has `NCB3` code
(`genK23_reach_colc3`), given the start step of that thread (`K23RestStart3`).

**`K23RestCol`.** At a reachable ready cursor other than the start, a segment write into a column
cell would be an indexed store of the code into a column buffer (`genK23_ready_cellsC`), and
`NCB3` code has none (`nc3_colStore`). So `K23RestCol` follows from the two start obligations
`K23RestStart3` and `K23RestStartCol` (`genK23_restCol_of`). Round 85 proves both from the start
walk of a `bx ≥ 1` thread: the walk takes the `bx ≠ 0` arm, so its rest is `NCB3`
(`startB_rest`, `genK23_restStart3`) and its segment writes no column cell (`startB_walkPin`,
`genK23_startB_notCol`).

**`K23RestColG`.** `NCB4` adds `k23SQ` to `NCB3`: no statement has a column buffer among its own
store names, so `NCB4` code has no column store name at all (`nc4_storeNames`). A `bx ≥ 1` thread's
walks keep `ColOK` and leave `NCB4` code, so every member of a group it waits to fire writes only
cells outside the column regions (`cutIn_membersCol`, `genK23_restColG`). With `genK23_restCol`,
the two premises `hrest` and `hrestG` of the round 30–33 theorems hold for the generated launch;
`hdisc` remains.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The `NCB3` chain (the round 28 `NCB2` chain with `k23RQ`) -/

/-- Round 34. `s` itself is any store into a column buffer (the `DD:75` update included), or a
`T.st`, `T.ld` or `T.copy` call. None occurs in the `bx ≥ 1` arm `bxRestW`. -/
def k23RQ : Statement → Bool
  | .update (.index m _) _ _ => isCol m
  | .invoke `T.st _ => Bool.true
  | .invoke `T.ld _ => Bool.true
  | .invoke `T.copy _ => Bool.true
  | _ => Bool.false

/-- Round 34. The statement predicate of `NCB3`: `k23CQ2`, or `k23RQ`. -/
def k23CQ3 (s : Statement) : Bool := k23CQ s || k23CallQ s || k23RQ s

def NCB3 (l : List Statement) : Prop := Macro.anyNestedList k23CQ3 l = Bool.false

theorem nc3_nil : NCB3 [] := rfl

theorem nc3_cons {s : Statement} {l : List Statement} :
    NCB3 (s :: l) ↔ Macro.anyNested k23CQ3 s = Bool.false ∧ NCB3 l := by
  simp only [NCB3, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nc3_tail {s : Statement} {l : List Statement} (h : NCB3 (s :: l)) : NCB3 l := (nc3_cons.1 h).2

theorem nc3_append : ∀ {l m : List Statement}, NCB3 (l ++ m) ↔ NCB3 l ∧ NCB3 m
  | [], m => by simp [nc3_nil]
  | s :: ss, m => by
    rw [List.cons_append, nc3_cons, nc3_cons, nc3_append]
    exact and_assoc.symm

theorem nc3_head {s : Statement} (h : Macro.anyNested k23CQ3 s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false ∧ k23CallQ s = Bool.false ∧ k23RQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ3, k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact ⟨h1.1.1.1, h1.1.1.2, h1.1.2, h1.2⟩

theorem nc3_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ3 (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ3 B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ3, k23CQ, k23CallQ, k23ColQ, k23RQ]

theorem nc3_units {i : Name} {B : List Statement} (hB : NCB3 B) : ∀ vs, NCB3 (Unroll.units i B vs)
  | [] => nc3_nil
  | v :: vs => show NCB3 (Unroll.unit i v B :: Unroll.units i B vs) from
      nc3_cons.2 ⟨by rw [nc3_unit]; exact hB, nc3_units hB vs⟩

theorem nc3_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB3 l
  | [], _ => nc3_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nc3_cons.2 ⟨?_, nc3_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, k23CQ3, k23CQ, k23ColQ, k23CallQ, k23RQ, Statement.namesCut]

theorem nc3_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ3 s = Bool.false) : NCB3 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem nc3_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ3 (.branch c yes no) = Bool.false) : NCB3 yes ∧ NCB3 no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem nc3_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB3 l → NCB3 (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact nc3_dropWhile p (nc3_tail h)
    · exact h


theorem resolveSt_colc3 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB3 q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc3 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB3 q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine nc3_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ3, k23CQ, k23CallQ, k23ColQ, k23RQ, hd]

theorem resolveWait_colc3 {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB3 q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc3 {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB3 (s :: q.todo)) (tl : NCB3 q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB3 (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc3 {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB3 (s :: q.todo)) (tl : NCB3 q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB3 (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc3 {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB3 (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nc3_cons.1 hN
  refine nc3_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nc3_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB3 body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nc3_nil
    · simpa using nc3_append.2 ⟨hb, nc3_cons.2 ⟨h1, nc3_nil⟩⟩

theorem resolveCut_colc3 {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB3 (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  have tl := nc3_tail hN
  have hs := (nc3_head (nc3_cons.1 hN).1).1
  have hq := (nc3_head (nc3_cons.1 hN).1).2.1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc3 hN hg
    | with_reducible exact resolveSt_colc3 tl h
    | exact resolveLd_colc3 (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc3 tl h
    | with_reducible exact resolveBlockBarrier_colc3 hN tl h
    | with_reducible exact resolveRendezvous_colc3 hN tl h
    | cases h

theorem cutAfter_colc3 {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB3 p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc3 ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc3_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nc3_nil) (Cursor.emitActions_todo _ ops)


def WalkColc3 (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB3 r

theorem dynK_colc3 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc3 K)
    (hB : WalkColc3 Wb) (hBc : NCB3 B) (hA : NCB3 after) :
    ∀ vs, WalkColc3 (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc3 hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nc3_cons.2 ⟨?_, nc3_append.2 ⟨nc3_units hBc vs, hA⟩⟩
        rw [nc3_unit]
        exact nc3_append.2 ⟨nc3_replayable hR, h0⟩
      · cases hk

theorem leaf_colc3 (chk : Expr.Frame → Except String Unit) (r : List Statement) (hr : NCB3 r) :
    WalkColc3 (Walk.leaf chk r) := fun f g r' h => by
  obtain ⟨-, -, he⟩ := Walk.map_ok h
  cases he
  exact hr

/-- Round 85. `walk_colc3` for a list walk (`Unroll.walkL`), with any signals and check. -/
theorem walkL_colc3 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk), (NCB3 after → WalkColc3 K) → NCB3 (l ++ after) →
      WalkColc3 (Unroll.walkL ctx signals chk l after K lib) := by
  intro l after K hK hN
  refine Unroll.walkL_rec ctx signals chk lib
    (fun W l => NCB3 l → WalkColc3 W)
    (fun s after _ hN' => leaf_colc3 _ _ hN')
    (fun e _ _ f0 _ _ h => by cases h)
    (fun s _ K hK hN' f0 g r h => by
      obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
      exact hK (nc3_tail hN') f1 g r h1)
    (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
    (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
    (fun _ => leaf_colc3 _ _ nc3_nil)
    l after K hK hN
  · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb] at hk
      obtain ⟨h1, h2⟩ := nc3_cons.1 hN'
      obtain ⟨hy, hn⟩ := nc3_branch h1
      refine hP b (nc3_append.2 ⟨?_, h2⟩) f0 g r hk
      cases b
      · simpa using hn
      · simpa using hy
    · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
      cases hk
  · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
    obtain ⟨h1, h2⟩ := nc3_cons.1 hN'
    have hBc := nc3_dynamic hd h1
    exact dynK_colc3 (hK h2) (hB hBc) hBc h2 vs f0 g r hk

theorem walk_colc3 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB3 p.todo) : WalkColc3 (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    exact walkL_colc3 p.todo [] _ (fun _ => leaf_colc3 _ _ nc3_nil) (by simpa using hN) f0 g r h1
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nc3_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc3 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB3 p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB3 q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nc3_cons.1 hN
      rw [nc3_unit] at h1
      have hs : NCB3 (t :: S) := (nc3_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCB3 q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_colc3 (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nc3_cons.2 ⟨by rw [nc3_unit]; exact nc3_append.2 ⟨nc3_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc3 hN h
  · exact cutAfter_colc3 hN h


/-! ## `NCB3` at the reachable program states of the CTAs `bx ≥ 1` -/

/-- Round 34. The `bx ≥ 1` arm has `NCB3` code. -/
theorem bxRestW_colc3 (tx : Nat) : NCB3 (bxRestW tx) := by
  unfold NCB3
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

/-- Round 85. One program step from a cursor whose walk rest is `NCB3` has `NCB3`
continuations (`cutIn_colc3`). -/
theorem genK23_next_colc3W (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → NCB3 fr.2) :
    Cursor.Conts (fun q => NCB3 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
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
      have hn := cutIn_colc3 (hw fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

theorem genK23_next_colc3 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB3 p.todo) :
    Cursor.Conts (fun q => NCB3 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) :=
  genK23_next_colc3W plan N E C T r bx tx σ fun fr hr => walk_colc3 _ p hi (p.frame σ) fr.1 fr.2 hr

def K23CurColc3 : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB3 p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB3 p.todo

/-- Round 34. **The start step of the CTAs `bx ≥ 1`** (named): every program state that the first
step of a CTA `bx ≥ 1` start cursor reaches has `NCB3` code. -/
def K23RestStart3 (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx p σ c, 1 ≤ bx → l.start (genAgent r bx tx) = some (.ok p) →
    ((l.program (genAgent r bx tx)).next (.ok p) σ).cursor = some c → K23CurColc3 c

/-- CANDIDATE (round 34). **`NCB3` at every reachable program state of a CTA `bx ≥ 1`** but its
start cursor, given the start step (`K23RestStart3`). -/
theorem genK23_reach_colc3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hst : K23RestStart3 (genK23Launch plan env σ₀ N E C A T))
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (h1 : 1 ≤ bx)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    (∃ p, c = .ready (.ok p) ∧ (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) ∨
      K23CurColc3 c := by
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
        have hg := genK23_next_colc3 plan N E C T r bx tx σ (ih p rfl)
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

/-- Round 34. `NCB3` code stores into no column buffer, at any depth. -/
theorem nc3_colStore {l : List Statement} (h : NCB3 l) {n : Name} {cs : List Index}
    (hs : StoreAt (Statement.subsL l) n cs) : isCol n = Bool.false := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · have := anyNestedList_subsL l h _ hx
    simp only [k23CQ3, k23CQ, k23ColQ, Statement.namesCut, Bool.or_eq_false_iff] at this
    simpa using this.1.1.2
  · have := anyNestedList_subsL l h _ hx
    simp only [k23CQ3, k23RQ, Bool.or_eq_false_iff] at this
    exact this.2

/-- CANDIDATE (round 34). **A reachable segment of a CTA `bx ≥ 1` that is not its start writes no
column cell**, given the start step (`K23RestStart3`): the column-region cells of a segment are
indexed stores of the code into a column buffer (`genK23_ready_cellsC`), and `NCB3` code has none.
The call writes are those of `genK23_ready_colOnly`. -/
theorem genK23_rest_notCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hst : K23RestStart3 (genK23Launch plan env σ₀ N E C A T))
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (h1 : 1 ≤ bx) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      NotCol q := by
  intro q hq
  have h3 : NCB3 p.todo := by
    rcases genK23_reach_colc3 plan env σ₀ hst hr hbx htx h1 hreach with ⟨p', hp', hs⟩ | h
    · cases hp'; exact absurd hs hns
    · exact h p rfl
  by_contra hnc
  rcases genK23_ready_cellsC plan env σ₀ hN hr hbx htx hreach hns σ q hq with
    h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact hnc (.inl h1)
  · exact hnc (indexCell_store notCol_baseClosed
      (colOK_storeHome hf.2 (L := [n]) (by simp [nc3_colStore h3 hs])) (by simp) hc)
  · obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact hnc (notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn))
    · have hq2 := nc2_call (genK23_reach_colc2 plan env σ₀ hN hr hbx htx hreach p rfl) hin
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        obtain ⟨hct, hdst⟩ := copy91_call hcall
        obtain ⟨d, ⟨w, n', r₀, hw', hn', hm', e1, e2⟩, d1, d2⟩ := hcopy hct
        rw [hdst] at hw'
        cases hw'
        simp only [Value.headName?, Option.some.injEq] at hn'
        subst hn'
        exact hnc (notCol_baseClosed _ _ (d1.trans e1) (d2.trans e2)
          (hf.2 _ r₀ hm' (by simp [isCol])))
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl

/-- CANDIDATE (round 34). **`K23RestCol` from the start of the CTAs `bx ≥ 1`**: the start step
(`K23RestStart3`) and the start segment (`K23RestStartCol`). -/
theorem genK23_restCol_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) (hst : K23RestStart3 (genK23Launch plan env σ₀ N E C A T))
    (hst0 : K23RestStartCol (genK23Launch plan env σ₀ N E C A T)) :
    K23RestCol (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx pc h1 hreach σ q hq
  obtain ⟨pc0, hs0⟩ := pcReach_started hreach
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some hs0
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  cases pc with
  | error e =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hq
    simp [Unroll.program] at hq
  | ok p =>
    by_cases hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx) = some (.ok p)
    · exact hst0 r' bx tx p h1 hs σ q hq
    · exact genK23_rest_notCol plan env σ₀ hN hst hr hbx htx h1 hreach hs σ q hq

/-! ## Round 85: the start walk of a CTA `bx ≥ 1` under main's semantics -/

/-- Round 85. The pins of the start walk of a CTA `bx ≥ 1`: `bx` and the two column buffers. -/
def k23PB (N E r bx : Nat) : List (Name × Expr.Scalar) := (`bx, .integer bx) :: k23Pb N E r

theorem bxRestW_npb (tx : Nat) :
    NPB [`bx, `per_rank_buffer, `per_expert_buffer] (bxRestW tx) := by
  unfold NPB
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

theorem bxRestW_noColStore (tx : Nat) : noColStore (Statement.subsL (bxRestW tx)) = Bool.true := by
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

theorem bxRestW_nc2 (tx : Nat) : NCB2 (bxRestW tx) := by
  unfold NCB2
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

theorem bxRestW_noCopy (tx : Nat) : noCopy (Statement.subsL (bxRestW tx)) = Bool.true := by
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

theorem mem_subsL_append : ∀ {l m : List Statement} {t : Statement},
    t ∈ Statement.subsL (l ++ m) ↔ t ∈ Statement.subsL l ∨ t ∈ Statement.subsL m
  | [], m, t => by simp [Statement.subsL]
  | s :: ss, m, t => by
    simp only [List.cons_append, Statement.subsL, List.mem_append, mem_subsL_append (l := ss)]
    tauto

open private binary from VeriTile.TileLang.DSL.Expr in
/-- Round 85. On a frame that binds `bx` to `bx ≠ 0`, the condition `bx == 0` of the `bx`
branch evaluates to `false`. -/
theorem eval_bx0_false {f : Expr.Frame} {bx : Nat} (hbx : bx ≠ 0)
    (h : f.names.lookup `bx = some (.integer bx)) :
    Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.false) := by
  have e : Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) =
      binary f.floats .eq (.integer (bx : Int)) (.integer 0) := by
    simp [Expr.eval, h]
  have e2 : ∀ (fl : Option Expr.Floats) (a : Int),
      binary fl .eq (.integer a) (.integer 0) = .ok (.boolean (a == 0)) := fun _ _ => rfl
  rw [e, e2]
  have : ((bx : Int) == 0) = Bool.false := by simpa using hbx
  rw [this]

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

/-- Round 85. `walk_pinColW` for a list walk whose statements are all in `L`. -/
theorem walkL_pinColL (hA : NoPinBind P L) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (l after : List Statement) (K : Walk)
    (hK : (∀ t ∈ Statement.subsL after, t ∈ L) →
      WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) K)
    (hL : ∀ t ∈ Statement.subsL (l ++ after), t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L)
      (Unroll.walkL ctx signals chk l after K lib) := by
  refine walkL_recS ctx signals chk lib
    (fun W l => (∀ t ∈ Statement.subsL l, t ∈ L) →
      WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
    (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
    (fun e _ _ => WalkPin.fail e)
    (fun s after _ _ hK hL => WalkPin.seq
        (stmtFx_pinCol hA s fun t h => hL t (by simp [Statement.subsL, h]))
        (hK fun t h => hL t (by simp [Statement.subsL, h])))
    (fun c yes no after K k _ hb hv hP hL => ?_)
    (fun s after K l i B _ hd hK hB hL =>
      WalkPin.cond fun f vs _ hvs =>
        WalkPin.mono (dynK_pinCol (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
            (Unroll.dynamicCells_binder hd))
          (hK fun t h => hL t (by simp [Statement.subsL, h]))
          (hB fun t h => hL t (by simp [Statement.subsL, Unroll.dynamicCells_subs hd t h])) vs)
          (fun _ h => h.1) (fun _ h => h))
    (fun _ => WalkPin.leaf (fun _ h => h) _ _) l after K hK hL
  refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'
    rw [hb]
    refine hP b fun t ht => hL t ?_
    rcases mem_subsL_append.1 ht with ht | ht
    · simp only [Statement.subsL, Statement.subs, List.mem_append, List.mem_cons]
      cases b <;> simp_all
    · simp only [Statement.subsL, List.mem_append]; exact .inr ht
  · rw [hv v fun b h => hv' ⟨b, h⟩]
    exact WalkPin.fail _

/-- CANDIDATE (round 85). **The walk of a CTA `bx ≥ 1` start cursor** keeps `PinCol (k23PB …)` and
writes only cells of `CellOfC` over the start prefix and the `bx ≠ 0` arm `bxRestW tx`: the walk
runs the prefix, takes the `bx ≠ 0` arm (`eval_bx0_false`) and walks it under main's rules. -/
theorem startB_walkPin (layout : Addr → Option Frontend.SignalRegion.Reading) (fr : Expr.Frame)
    (N E C A T r bx tx : Nat) (hbx : bx ≠ 0) :
    WalkPin (PinCol (k23PB N E r bx)) (PinCol (k23PB N E r bx))
      (· ∈ CellOfC ctx lib (k23PB N E r bx)
        (Statement.subsL (k23PreS N E C A T r tx) ++ Statement.subsL (bxRestW tx)))
      (Unroll.walk ctx layout (Cursor.start fr (k23StartTodo N E C A T r tx) []) lib) := by
  have hP : ∀ x ∈ k23PB N E r bx, x.1 ∈ [`bx, `per_rank_buffer, `per_expert_buffer] :=
    fun x hx => by simp [k23PB, k23Pb] at hx; rcases hx with rfl | rfl | rfl <;> simp
  have hA : NoPinBind (k23PB N E r bx)
      (Statement.subsL (k23PreS N E C A T r tx) ++ Statement.subsL (bxRestW tx)) := by
    intro s hs
    rcases List.mem_append.1 hs with hs | hs
    · exact npb_noPinBind hP (k23PreS_npb N E C A T r tx) s hs
    · exact npb_noPinBind hP (bxRestW_npb tx) s hs
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    show WalkPin _ _ _ (Unroll.walkL ctx [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ lib)
    rw [k23Pre_eq, walkL_appendU]
    refine walkL_plain_pinW _ _ _ (k23Pre_plain N E C A T r tx)
      (fun s hs => stmtFx_pinCol hA s fun t ht => List.mem_append_left _ (mem_subsL_of hs ht)) ?_
    show WalkPin _ _ _ (Unroll.walkS ctx [] _ (k23BrW tx) ([] ++ []) (Unroll.walkL ctx [] _ [] [] _ lib) lib)
    rw [show k23BrW tx = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) (bxRestW tx) from rfl]
    simp only [Unroll.walkS]
    have hb0 : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
    rw [if_neg (by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]), if_pos (by rw [hb0]; rfl)]
    refine WalkPin.cond fun f v hf hv => ?_
    have hbx' : f.names.lookup `bx = some (.integer bx) := hf.1 `bx _ (by simp [k23PB])
    rw [eval_bx0_false hbx hbx'] at hv
    cases hv
    refine WalkPin.mono (walkL_pinColL hA [] _ (bxRestW tx) ([] ++ []) _
      (fun _ => by simp only [Unroll.walkL]; exact WalkPin.leaf (fun _ h => h) _ _) ?_)
      (fun _ h => h.1) (fun _ h => h)
    intro t ht
    simp only [List.append_nil] at ht
    exact List.mem_append_right _ ht
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

/-- CANDIDATE (round 85). **The start walk of a CTA `bx ≥ 1` leaves `NCB3` code**: on a frame that
binds `bx` to `bx ≠ 0`, the walk runs the prefix, takes the `bx ≠ 0` arm, and its rest is a rest of
the walk of `bxRestW tx`, which is `NCB3` (`walkL_colc3`, `bxRestW_colc3`). -/
theorem startB_rest (layout : Addr → Option Frontend.SignalRegion.Reading) (fr : Expr.Frame)
    (N E C A T r bx tx : Nat) (hbx : bx ≠ 0) {f g : Expr.Frame} {rest : List Statement}
    (hf : f.names.lookup `bx = some (.integer bx))
    (h : (Unroll.walk ctx layout (Cursor.start fr (k23StartTodo N E C A T r tx) []) lib).run f =
      .ok (g, rest)) : NCB3 rest := by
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
    exact walkL_colc3 (bxRestW tx) _ _ (fun _ => leaf_colc3 _ _ nc3_nil)
      (by simpa using bxRestW_colc3 tx) _ _ _ hk
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

end

/-- Round 85. The promoted lane loop is a plain top statement: no stop, no hidden site. -/
theorem lane110P_plain : plainTop [] lane110P = Bool.true := by
  have h1 : Unroll.stop [] lane110P = Bool.false := by
    simp [Unroll.stop, Unroll.unitHead?, lane110P, Cursor.site]
  have h2 : Macro.anyNested (Unroll.stop []) lane110P = Bool.false := by
    rw [Unroll.anyNested_stop]; decide +kernel
  unfold plainTop
  rw [h1, h2]
  rfl

/-- CANDIDATE (round 85, Step 1 part). **The walk runs the lane loop `DD:109`–`DD:110` as one plain
step**: wherever main's walk meets `lane110P`, it neither stops nor refuses there; it runs the
whole loop with `stmtFx`, whose `DD:110` step is the int32 addition of `dd110P_step`. -/
theorem walkS_lane110P {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {lib : Ops.Library} (after : List Statement) (K : Walk) :
    Unroll.walkS ctx [] chk lane110P after K lib = .seq (stmtFx ctx lane110P lib) K := by
  have h := lane110P_plain
  unfold lane110P at h ⊢
  simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true'] at h
  simp only [Unroll.walkS, Unroll.plain, h.1.1, dynamicCells_none_of h.1.2, h.1.2,
    Bool.false_eq_true, if_false]

/-- Round 85. The channel loop `DD:100`–`DD:112` of thread `tx` is a plain top statement: its body
holds no site (the `DD:111` exchange reads the thread's own exchange cell), so main's walk does
not unroll it. -/
theorem chanLoopW_plain (tx : Nat) : plainTop [] (chanLoopW tx) = Bool.true := by
  have h1 : Unroll.stop [] (chanLoopW tx) = Bool.false := by
    simp [Unroll.stop, Unroll.unitHead?, chanLoopW, chanLoopWv, Cursor.site]
  have h2 : Macro.anyNested (Unroll.stop []) (chanLoopW tx) = Bool.false := by
    rw [Unroll.anyNested_stop, show chanLoopW tx = chanLoopWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
    generalize WarpOps.elected 32 0 tx = b
    cases b <;> decide +kernel
  unfold plainTop
  rw [h1, h2]
  rfl

/-- CANDIDATE (round 85, Step 1). **Main's walk runs the whole channel loop as one plain step**:
wherever it meets `chanLoopW tx`, it runs `DD:100`–`DD:112`, the lane loop with `DD:110`
included, with one `stmtFx`, and neither stops nor refuses there. -/
theorem walkS_chanLoopW {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {lib : Ops.Library} (tx : Nat) (after : List Statement) (K : Walk) :
    Unroll.walkS ctx [] chk (chanLoopW tx) after K lib = .seq (stmtFx ctx (chanLoopW tx) lib) K := by
  have h := chanLoopW_plain tx
  simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true'] at h
  rw [show chanLoopW tx = chanLoopWv (.boolean (WarpOps.elected 32 0 tx)) from rfl] at h ⊢
  unfold chanLoopWv at h ⊢
  simp only [Unroll.walkS, Unroll.plain, h.1.1, dynamicCells_none_of h.1.2, h.1.2,
    Bool.false_eq_true, if_false]

/-- CANDIDATE (round 85, Step 1). **The walk of the `bx ≠ 0` arm**: main's walk of `bxRestW tx` runs
the `dst_rank` assignment, then the whole channel loop (`walkS_chanLoopW`, the lane loop with
`DD:110` included) as plain steps, and stops at the `DD:113` block barrier. With `startB_walkPin`,
which shows that a `bx ≥ 1` start walk takes this arm, the walk of such a thread reaches `DD:110`
and runs past it. -/
theorem walkL_bxRestW {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {lib : Ops.Library} (tx : Nat) (after : List Statement) (K : Walk) :
    Unroll.walkL ctx [] chk (bxRestW tx) after K lib =
      .seq (stmtFx ctx (.assign (.variable `dst_rank) (.binary .sub (.ident `bx) (.integer 1))) lib)
        (.seq (stmtFx ctx (chanLoopW tx) lib)
          (.leaf (chk (sync :: (bxRestW tx).drop 3 ++ after)) (sync :: (bxRestW tx).drop 3 ++ after))) := by
  have h0 : plainTop [] (.assign (.variable `dst_rank) (.binary .sub (.ident `bx) (.integer 1))) = Bool.true :=
    plainTop_of_C (by decide +kernel)
  simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true'] at h0
  have hs : Unroll.stop [] sync = Bool.true := by
    unfold Unroll.stop
    rw [Bool.or_eq_true]
    exact .inl (by decide +kernel)
  show Unroll.walkS ctx [] chk _ _ (Unroll.walkL ctx [] chk (chanLoopW tx :: sync :: (bxRestW tx).drop 3) after K lib) lib = _
  simp only [Unroll.walkS, Unroll.plain, h0.1.1, dynamicCells_none_of h0.1.2, h0.1.2, Bool.false_eq_true, if_false]
  simp only [Unroll.walkL]
  rw [walkS_chanLoopW]
  rw [show sync = .invoke `T.sync_threads [] from rfl] at hs ⊢
  simp only [Unroll.walkS, Unroll.plain, hs, if_true]
  rfl

/-- CANDIDATE (round 85). **`K23RestStart3` holds for the generated launch**: the first step of a
CTA `bx ≥ 1` start cursor reaches only program states with `NCB3` code (`startB_rest`,
`genK23_next_colc3W`). -/
theorem genK23_restStart3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestStart3 (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx p σ c h1 hs hc
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some hs
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  rw [genK23_program plan env σ₀ hr hbx htx] at hc
  have hg := genK23_next_colc3W plan N E C T r' bx tx (p := p) σ (fun fr hw => by
    obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
    have hfr := toExecFrame_eq hf
    subst hfr
    exact startB_rest _ _ N E C A T r' bx tx (by omega) (by rfl) hw)
  revert hc hg
  generalize (Unroll.program (genArgs N E C T r' bx tx).worker (genArgs N E C T r' bx tx).signalRegion
    (genLib plan N E C T r' bx tx)).next (.ok p) σ = n
  intro hc hg
  cases n with
  | finish => cases hc
  | emitGroup h t k =>
    cases hc
    exact hg

/-- CANDIDATE (round 85). **`K23RestStartCol` holds for the generated launch**: the start segment
of a CTA `bx ≥ 1` writes no column cell. The walk takes the `bx ≠ 0` arm (`startB_walkPin`);
neither the prefix nor `bxRestW tx` stores into a column buffer, their calls have no column operand
and no `T.copy`, and the start frame satisfies `ColOK`. -/
theorem genK23_startB_notCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestStartCol (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx p h1 h σ
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some h
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  have hc0 := genK23_start_colOKc plan env σ₀ hN hr hbx htx h
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  rw [genK23_program plan env σ₀ hr hbx htx]
  intro q hq
  have hcell := (startB_walkPin (ctx := (genArgs N E C T r' bx tx).worker) (lib := genLib plan N E C T r' bx tx)
    (genArgs N E C T r' bx tx).signalRegion (wFrame r' bx tx fr0) N E C A T r' bx tx (by omega)).writes
    { (Cursor.start (wFrame r' bx tx fr0) (k23StartTodo N E C A T r' tx) []).frame (.single default) with memory := σ }
    ⟨by
      have hfr := toExecFrame_eq hf
      subst hfr
      intro n v hm
      simp only [k23PB, k23Pb, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl, hc0⟩ q hq
  have hnc : noColStore (Statement.subsL (k23PreS N E C A T r' tx) ++ Statement.subsL (bxRestW tx)) = Bool.true := by
    simp only [noColStore, List.all_append, Bool.and_eq_true]
    exact ⟨k23PreS_noColStore N E C A T r' tx, bxRestW_noColStore tx⟩
  rcases hcell with h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact .inl h1
  · exact indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n])
      (by simp [noColStore_storeAt hnc hs])) (by simp) hc
  · obtain ⟨m, call, hcall, hcopy, key, v, n, r'', hm, hn, hr'', e1, e2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact notCol_baseClosed _ _ e1 e2 (hf.2 n r'' hr'' hcn)
    · exfalso
      have hq2 : k23CallQ (.invoke c args) = Bool.false := by
        rcases List.mem_append.1 hin with hin | hin
        · exact nc2_call (k23PreS_nc2 N E C A T r' tx) hin
        · exact nc2_call (bxRestW_nc2 tx) hin
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        have hcp : noCopy (Statement.subsL (k23PreS N E C A T r' tx) ++ Statement.subsL (bxRestW tx)) = Bool.true := by
          have e : noCopy (Statement.subsL (k23PreS N E C A T r' tx)) =
              noCopy (Statement.subsL (k23PreS 0 0 0 0 0 0 0)) := rfl
          simp only [noCopy, List.all_append, Bool.and_eq_true]
          refine ⟨?_, bxRestW_noCopy tx⟩
          have e0 : noCopy (Statement.subsL (k23PreS 0 0 0 0 0 0 0)) = Bool.true := by decide +kernel
          exact e.trans e0
        have := List.all_eq_true.1 hcp _ hin
        simp at this
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl

/-- CANDIDATE (round 85). **`K23RestCol` holds for the generated launch**: no reachable segment of
a CTA `bx ≥ 1` writes a column cell. `genK23_restCol_of` with the two start obligations, now
proved (`genK23_restStart3`, `genK23_startB_notCol`). -/
theorem genK23_restCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestCol (genK23Launch plan env σ₀ N E C A T) :=
  genK23_restCol_of plan env σ₀ hN (genK23_restStart3 plan env σ₀ hN) (genK23_startB_notCol plan env σ₀ hN)

/-! ## Round 85: the groups of the CTAs `bx ≥ 1` (`K23RestColG`)

`NCB4` is `NCB3` with `k23SQ`: no statement, at any depth, has a column buffer among its own store
names (`Statement.storeNames` of a leaf statement). The `NCB3` chain is copied with `k23SQ` added;
`NCB4` code has no column store name at all (`nc4_storeNames`), so the members of every cut of a
`bx ≥ 1` thread write only cells outside the column regions (`cutIn_membersCol`, the round-24
`cutIn_membersNT` with `NotCol`). -/

/-- Round 85. `s` itself has a column buffer among its own store names. -/
def k23SQ : Statement → Bool
  | .assign dst x => (dst.storeName ++ x.callNames).any isCol
  | .update dst _ _ => dst.storeName.any isCol
  | .invoke _ args => (argHeadNames args).any isCol
  | _ => Bool.false

/-- Round 85. The statement predicate of `NCB4`: `k23CQ3`, or `k23SQ`. -/
def k23CQ4 (s : Statement) : Bool := k23CQ3 s || k23SQ s

def NCB4 (l : List Statement) : Prop := Macro.anyNestedList k23CQ4 l = Bool.false

theorem nc4_nil : NCB4 [] := rfl

theorem nc4_cons {s : Statement} {l : List Statement} :
    NCB4 (s :: l) ↔ Macro.anyNested k23CQ4 s = Bool.false ∧ NCB4 l := by
  simp only [NCB4, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nc4_tail {s : Statement} {l : List Statement} (h : NCB4 (s :: l)) : NCB4 l := (nc4_cons.1 h).2

theorem nc4_append : ∀ {l m : List Statement}, NCB4 (l ++ m) ↔ NCB4 l ∧ NCB4 m
  | [], m => by simp [nc4_nil]
  | s :: ss, m => by
    rw [List.cons_append, nc4_cons, nc4_cons, nc4_append]
    exact and_assoc.symm

theorem nc4_head {s : Statement} (h : Macro.anyNested k23CQ4 s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false ∧ k23CallQ s = Bool.false ∧ k23RQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ4, k23CQ3, k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact ⟨h1.1.1.1.1, h1.1.1.1.2, h1.1.1.2, h1.1.2⟩

theorem nc4_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ4 (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ4 B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ4, k23CQ3, k23SQ, k23CQ, k23CallQ, k23ColQ, k23RQ]

theorem nc4_units {i : Name} {B : List Statement} (hB : NCB4 B) : ∀ vs, NCB4 (Unroll.units i B vs)
  | [] => nc4_nil
  | v :: vs => show NCB4 (Unroll.unit i v B :: Unroll.units i B vs) from
      nc4_cons.2 ⟨by rw [nc4_unit]; exact hB, nc4_units hB vs⟩

theorem nc4_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB4 l
  | [], _ => nc4_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nc4_cons.2 ⟨?_, nc4_replayable h.2⟩
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; rfl)
      | simp [Macro.anyNested, k23CQ4, k23CQ3, k23SQ, Place.storeName, Value.callNames, k23CQ, k23ColQ, k23CallQ, k23RQ, Statement.namesCut]

theorem nc4_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ4 s = Bool.false) : NCB4 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem nc4_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ4 (.branch c yes no) = Bool.false) : NCB4 yes ∧ NCB4 no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem nc4_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB4 l → NCB4 (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact nc4_dropWhile p (nc4_tail h)
    · exact h


theorem resolveSt_colc4 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB4 q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc4 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB4 q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine nc4_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ4, k23CQ3, k23SQ, Place.storeName, Value.callNames, k23CQ, k23CallQ, k23ColQ, k23RQ, hd]

theorem resolveWait_colc4 {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB4 q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc4 {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB4 (s :: q.todo)) (tl : NCB4 q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB4 (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc4 {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB4 (s :: q.todo)) (tl : NCB4 q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB4 (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc4 {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB4 (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nc4_cons.1 hN
  refine nc4_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nc4_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB4 body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nc4_nil
    · simpa using nc4_append.2 ⟨hb, nc4_cons.2 ⟨h1, nc4_nil⟩⟩

theorem resolveCut_colc4 {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB4 (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  have tl := nc4_tail hN
  have hs := (nc4_head (nc4_cons.1 hN).1).1
  have hq := (nc4_head (nc4_cons.1 hN).1).2.1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc4 hN hg
    | with_reducible exact resolveSt_colc4 tl h
    | exact resolveLd_colc4 (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc4 tl h
    | with_reducible exact resolveBlockBarrier_colc4 hN tl h
    | with_reducible exact resolveRendezvous_colc4 hN tl h
    | cases h

theorem cutAfter_colc4 {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB4 p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc4 ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc4_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nc4_nil) (Cursor.emitActions_todo _ ops)


def WalkColc4 (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB4 r

theorem dynK_colc4 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc4 K)
    (hB : WalkColc4 Wb) (hBc : NCB4 B) (hA : NCB4 after) :
    ∀ vs, WalkColc4 (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc4 hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nc4_cons.2 ⟨?_, nc4_append.2 ⟨nc4_units hBc vs, hA⟩⟩
        rw [nc4_unit]
        exact nc4_append.2 ⟨nc4_replayable hR, h0⟩
      · cases hk

theorem leaf_colc4 (chk : Expr.Frame → Except String Unit) (r : List Statement) (hr : NCB4 r) :
    WalkColc4 (Walk.leaf chk r) := fun f g r' h => by
  obtain ⟨-, -, he⟩ := Walk.map_ok h
  cases he
  exact hr

/-- Round 85. `walk_colc4` for a list walk (`Unroll.walkL`), with any signals and check. -/
theorem walkL_colc4 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk), (NCB4 after → WalkColc4 K) → NCB4 (l ++ after) →
      WalkColc4 (Unroll.walkL ctx signals chk l after K lib) := by
  intro l after K hK hN
  refine Unroll.walkL_rec ctx signals chk lib
    (fun W l => NCB4 l → WalkColc4 W)
    (fun s after _ hN' => leaf_colc4 _ _ hN')
    (fun e _ _ f0 _ _ h => by cases h)
    (fun s _ K hK hN' f0 g r h => by
      obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
      exact hK (nc4_tail hN') f1 g r h1)
    (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
    (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
    (fun _ => leaf_colc4 _ _ nc4_nil)
    l after K hK hN
  · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb] at hk
      obtain ⟨h1, h2⟩ := nc4_cons.1 hN'
      obtain ⟨hy, hn⟩ := nc4_branch h1
      refine hP b (nc4_append.2 ⟨?_, h2⟩) f0 g r hk
      cases b
      · simpa using hn
      · simpa using hy
    · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
      cases hk
  · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
    obtain ⟨h1, h2⟩ := nc4_cons.1 hN'
    have hBc := nc4_dynamic hd h1
    exact dynK_colc4 (hK h2) (hB hBc) hBc h2 vs f0 g r hk

theorem walk_colc4 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB4 p.todo) : WalkColc4 (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    exact walkL_colc4 p.todo [] _ (fun _ => leaf_colc4 _ _ nc4_nil) (by simpa using hN) f0 g r h1
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nc4_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc4 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB4 p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB4 q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nc4_cons.1 hN
      rw [nc4_unit] at h1
      have hs : NCB4 (t :: S) := (nc4_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCB4 q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_colc4 (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nc4_cons.2 ⟨by rw [nc4_unit]; exact nc4_append.2 ⟨nc4_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc4 hN h
  · exact cutAfter_colc4 hN h


/-! ## `NCB4` at the reachable program states of the CTAs `bx ≥ 1` -/

/-- Round 34. The `bx ≥ 1` arm has `NCB4` code. -/
theorem bxRestW_colc4 (tx : Nat) : NCB4 (bxRestW tx) := by
  unfold NCB4
  rw [show bxRestW tx = bxRestWv (.boolean (WarpOps.elected 32 0 tx)) from rfl]
  generalize WarpOps.elected 32 0 tx = b
  cases b <;> decide +kernel

/-- Round 85. One program step from a cursor whose walk rest is `NCB4` has `NCB4`
continuations (`cutIn_colc4`). -/
theorem genK23_next_colc4W (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → NCB4 fr.2) :
    Cursor.Conts (fun q => NCB4 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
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
      have hn := cutIn_colc4 (hw fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

theorem genK23_next_colc4 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB4 p.todo) :
    Cursor.Conts (fun q => NCB4 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) :=
  genK23_next_colc4W plan N E C T r bx tx σ fun fr hr => walk_colc4 _ p hi (p.frame σ) fr.1 fr.2 hr

def K23CurColc4 : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB4 p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB4 p.todo

/-- Round 34. **The start step of the CTAs `bx ≥ 1`** (named): every program state that the first
step of a CTA `bx ≥ 1` start cursor reaches has `NCB4` code. -/
def K23RestStart4 (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx p σ c, 1 ≤ bx → l.start (genAgent r bx tx) = some (.ok p) →
    ((l.program (genAgent r bx tx)).next (.ok p) σ).cursor = some c → K23CurColc4 c

/-- CANDIDATE (round 34). **`NCB4` at every reachable program state of a CTA `bx ≥ 1`** but its
start cursor, given the start step (`K23RestStart4`). -/
theorem genK23_reach_colc4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hst : K23RestStart4 (genK23Launch plan env σ₀ N E C A T))
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) (h1 : 1 ≤ bx)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    (∃ p, c = .ready (.ok p) ∧ (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) ∨
      K23CurColc4 c := by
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
        have hg := genK23_next_colc4 plan N E C T r bx tx σ (ih p rfl)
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


mutual
/-- Round 85. `NCB4` code has no column buffer among its store names, at any depth. -/
theorem nc4_storeNamesS : ∀ (s : Statement), Macro.anyNested k23CQ4 s = Bool.false →
    ∀ n ∈ s.storeNames, isCol n = Bool.false
  | .branch c yes no, h, n, hn => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.storeNames, List.mem_append] at hn
    rcases hn with hn | hn
    · exact nc4_storeNames yes h.1.2 n hn
    · exact nc4_storeNames no h.2 n hn
  | .loop _ _ _ body, h, n, hn => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact nc4_storeNames body h.2 n (by simpa only [Statement.storeNames] using hn)
  | .kernel _ _ body, h, n, hn => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact nc4_storeNames body h.2 n (by simpa only [Statement.storeNames] using hn)
  | .role _ body, h, n, hn => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact nc4_storeNames body h.2 n (by simpa only [Statement.storeNames] using hn)
  | .whileLoop _ body, h, n, hn => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact nc4_storeNames body h.2 n (by simpa only [Statement.storeNames] using hn)
  | .assign dst x, h, n, hn => by
    have h1 := anyNested_false_self h
    simp only [k23CQ4, k23SQ, Bool.or_eq_false_iff, List.any_eq_false] at h1
    simpa using h1.2 n (by simpa only [Statement.storeNames] using hn)
  | .update dst _ _, h, n, hn => by
    have h1 := anyNested_false_self h
    simp only [k23CQ4, k23SQ, Bool.or_eq_false_iff, List.any_eq_false] at h1
    simpa using h1.2 n (by simpa only [Statement.storeNames] using hn)
  | .invoke _ args, h, n, hn => by
    have h1 := anyNested_false_self h
    simp only [k23CQ4, k23SQ, Bool.or_eq_false_iff, List.any_eq_false] at h1
    simpa using h1.2 n (by simpa only [Statement.storeNames] using hn)
  | .annotate .., _, n, hn | .ret _, _, n, hn | .assertStatic .., _, n, hn
  | .breakLoop, _, n, hn | .continueLoop, _, n, hn => by simp [Statement.storeNames] at hn

theorem nc4_storeNames : ∀ (l : List Statement), NCB4 l → ∀ n ∈ Statement.storeNamesL l, isCol n = Bool.false
  | [], _, n, hn => by simp [Statement.storeNamesL] at hn
  | s :: ss, h, n, hn => by
    obtain ⟨h1, h2⟩ := nc4_cons.1 h
    simp only [Statement.storeNamesL, List.mem_append] at hn
    rcases hn with hn | hn
    · exact nc4_storeNamesS s h1 n hn
    · exact nc4_storeNames ss h2 n hn
end

theorem k23_writeHome_notCol {names : List (Name × Expr.Scalar)} {M L : List Name}
    (hs : StoreHome L NotCol names) (hM : M ⊆ L) {c : Addr} (h : WriteHome names M c) : NotCol c := by
  obtain ⟨m, hm, r, hr, hreg, hsp⟩ := h
  rcases hs m r hr (hM hm) with h1 | h1
  · rcases hsp with e | ⟨g, d, e1, -⟩
    · exact .inl fun q hq => h1 q (e.symm.trans hq)
    · exact absurd e1 (h1 g)
  · exact .inr (hreg ▸ h1)

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 24). **The members of one cut of the walk** write only cells outside the
global `num_tokens_*` cells and initiate nothing, at a cursor with no terminal whose code stores
only to names of `L`, in a frame where those names are bound outside the `num_tokens_*` cells.
The site is a `namesCut` site (`NCL`). -/
theorem cutIn_membersCol {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {L : List Name} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCL p.todo) (hL : Statement.storeNamesL p.todo ⊆ L)
    (hs : StoreHome L NotCol f.names) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome NotCol y := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f x xs k with
  | _ kk ih =>
  have cA : p.cutAfter ctx layout f = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, MemberHome NotCol y := by
    intro h
    refine Cursor.cutAfter_members (W := NotCol) (fun s ss hr => ⟨?_, fun c hc => ?_⟩)
      (fun R ops hR => by rw [hT] at hR; cases hR) h
    · rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact nc_head (ncl_cons.1 h2).1
    · refine k23_writeHome_notCol hs (fun m hm => hL ?_) hc
      rw [Cursor.todo_split, Statement.storeNamesL_append, hr]
      simp only [Statement.storeNamesL, List.mem_append]
      exact .inr (.inl hm)
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hN' := hN
      rw [hp] at hN'
      obtain ⟨h1, -⟩ := ncl_cons.1 hN'
      rw [ncl_unit] at h1
      have hst : NCL (t :: S) := (ncl_append.1 h1).2
      have htL : t.storeNames ⊆ L := fun m hm => hL (by
        rw [hp]
        simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
          Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append]
        exact .inl (.inl hm))
      split at h
      · cases h
      · split at h
        · rename_i g hg
          have hsg : StoreHome L NotCol g.names :=
            (stmtsFx_stores notCol_baseClosed notCol_local ctx
              (libraryAt_contractsStore notCol_baseClosed ctx _ _ _) Rb
              (by rw [Unroll.storeNamesL_replayable hR]; exact List.nil_subset _)).keeps _ _
              (fun n r hn hm => by
                change (n, Expr.Scalar.region r) ∈ (i, Expr.Scalar.integer v) :: f.names at hn
                rcases List.mem_cons.1 hn with e | hn
                · cases e
                · exact hs n r hn hm) hg
          obtain ⟨n0, h0, e⟩ := Walk.map_ok h
          cases n0 with
          | finish => cases e
          | emitGroup e0 es k0 =>
            cases e
            split at h0
            · have hSL : Statement.storeNamesL (t :: S) ⊆ L := fun m hm => hL (by
                rw [hp]
                simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
                  Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append] at hm ⊢
                exact .inl hm)
              exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) rfl hst hSL hsg h0 rfl
            exact fun y hy => (Cursor.resolveCut_members (nc_head (ncl_cons.1 hst).1) h0 y hy).imp_left
              fun h1 c hc => k23_writeHome_notCol hsg htL (h1 c hc)
        · cases h
    · exact cA h
  · exact cA h

section
variable {ctx : Worker} {lib : Ops.Library}

/-- Round 85. `startB_rest` for `NCB4`: the start walk of a CTA `bx ≥ 1` leaves `NCB4` code. -/
theorem startB_rest4 (layout : Addr → Option Frontend.SignalRegion.Reading) (fr : Expr.Frame)
    (N E C A T r bx tx : Nat) (hbx : bx ≠ 0) {f g : Expr.Frame} {rest : List Statement}
    (hf : f.names.lookup `bx = some (.integer bx))
    (h : (Unroll.walk ctx layout (Cursor.start fr (k23StartTodo N E C A T r tx) []) lib).run f =
      .ok (g, rest)) : NCB4 rest := by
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
    exact walkL_colc4 (bxRestW tx) _ _ (fun _ => leaf_colc4 _ _ nc4_nil)
      (by simpa using bxRestW_colc4 tx) _ _ _ hk
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

/-- Round 85. A walk keeps the alias invariant `ColOK` (`walk_pinColW` with no pins). -/
theorem walk_colOKW (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hc : ColOK p.names) {σ : DistState} {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) : ColOK fr.1.names :=
  ((walk_pinColW (ctx := ctx) (lib := lib) (P := []) (L := Statement.subsL p.code)
    (fun _ _ _ _ _ hv => by cases hv) layout p (fun _ h => h)).keeps (p.frame σ) fr.1
    ⟨(fun _ _ h => nomatch h), hc⟩ (by show Prod.fst <$> _ = _; rw [hr]; rfl)).2

end

/-- CANDIDATE (round 85). **`K23RestStart4` holds for the generated launch** (`startB_rest4`). -/
theorem genK23_restStart4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestStart4 (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx p σ c h1 hs hc
  obtain ⟨r, bx', tx', hr, hbx, htx, he⟩ := genK23_start_some hs
  obtain ⟨e1, e2, e3⟩ := genAgent_inj he
  subst e1 e2 e3
  rw [genK23_program plan env σ₀ hr hbx htx] at hc
  have hg := genK23_next_colc4W plan N E C T r' bx tx (p := p) σ (fun fr hw => by
    obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
    have hfr := toExecFrame_eq hf
    subst hfr
    exact startB_rest4 _ _ N E C A T r' bx tx (by omega) (by rfl) hw)
  revert hc hg
  generalize (Unroll.program (genArgs N E C T r' bx tx).worker (genArgs N E C T r' bx tx).signalRegion
    (genLib plan N E C T r' bx tx)).next (.ok p) σ = n
  intro hc hg
  cases n with
  | finish => cases hc
  | emitGroup h t k =>
    cases hc
    exact hg

/-- CANDIDATE (round 85). **The members of one program step's group** write only cells outside the
column regions and initiate nothing, at a cursor with `NCL` and no terminal whose walk keeps
`ColOK` and leaves `NCB4` code. -/
theorem genK23_next_membersCol (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hc : NCL p.todo) (hT : p.terminal = none)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → ColOK fr.1.names ∧ NCB4 fr.2)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (genLib plan N E C T r bx tx)).next (.ok p) σ = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, MemberHome NotCol y := by
  change (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at h
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr =>
    rw [hr] at h
    change (Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
    obtain ⟨hco, h4⟩ := hw fr hr
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => rw [hcut] at h; cases h
    | ok n =>
      rw [hcut] at h
      cases h
      exact cutIn_membersCol (p := Nested.resume p fr.2) (L := Statement.storeNamesL fr.2) hT
        (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr) (fun _ h => h)
        (colOK_storeHome hco (nc4_storeNames _ h4)) hcut

/-- CANDIDATE (round 85). **`K23RestColG` holds for the generated launch**: no member of a group
that a CTA `bx ≥ 1` thread waits to fire writes a column cell. At the start the walk takes the
`bx ≠ 0` arm (`startB_walkPin`, `startB_rest4`); later cursors have `NCB4` code
(`genK23_reach_colc4`, `genK23_restStart4`), and walks keep `ColOK` (`walk_colOK`). -/
theorem genK23_restColG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23RestColG (genK23Launch plan env σ₀ N E C A T) := by
  intro r' bx tx h t k h1 hw x hx q hq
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
        refine (genK23_next_membersCol plan N E C T r' bx tx σ
          (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
          (genK23_reach_tn plan env σ₀ hN hr hbx htx hpc p rfl) (fun fr hwr => ?_) hn x hx).1 q hq
        rcases genK23_reach_colc4 plan env σ₀ (genK23_restStart4 plan env σ₀ hN) hr hbx htx h1 hpc with
          ⟨p', hp', hs⟩ | h4
        · cases hp'
          have hc0 := genK23_start_colOKc plan env σ₀ hN hr hbx htx hs
          obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
          refine ⟨((startB_walkPin (ctx := (genArgs N E C T r' bx tx).worker) (lib := genLib plan N E C T r' bx tx)
            (genArgs N E C T r' bx tx).signalRegion (wFrame r' bx tx fr0) N E C A T r' bx tx (by omega)).keeps
            ((Cursor.start (wFrame r' bx tx fr0) (k23StartTodo N E C A T r' tx) []).frame σ) fr.1 ⟨?_, hc0⟩
            (by show Prod.fst <$> _ = _; exact (congrArg (fun x => Prod.fst <$> x) hwr).trans rfl)).2,
            startB_rest4 _ _ N E C A T r' bx tx (by omega) ?_ hwr⟩
          · have hfr := toExecFrame_eq hf
            subst hfr
            intro n v hm
            simp only [k23PB, k23Pb, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
            rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl
          · have hfr := toExecFrame_eq hf
            subst hfr
            rfl
        · exact ⟨walk_colOKW _ p (genK23_reach_colOK plan env σ₀ hN hr hbx htx hpc p rfl) hwr,
            walk_colc4 _ p (h4 p rfl) _ _ _ hwr⟩

#axiomsClean bxRestW_colc3
#axiomsClean genK23_next_colc3
#axiomsClean genK23_reach_colc3
#axiomsClean nc3_colStore
#axiomsClean genK23_rest_notCol
#axiomsClean genK23_restCol_of
#axiomsClean eval_bx0_false
#axiomsClean walkS_lane110P
#axiomsClean walkS_chanLoopW
#axiomsClean walkL_bxRestW
#axiomsClean walkL_pinColL
#axiomsClean startB_walkPin
#axiomsClean startB_rest
#axiomsClean genK23_restStart3
#axiomsClean genK23_startB_notCol
#axiomsClean genK23_restCol
#axiomsClean nc4_storeNames
#axiomsClean cutIn_membersCol
#axiomsClean genK23_restStart4
#axiomsClean genK23_restColG
#print axioms genK23_restCol
#print axioms genK23_restColG

end VeriTile.Bench.DeepEP.GeneratedK23
