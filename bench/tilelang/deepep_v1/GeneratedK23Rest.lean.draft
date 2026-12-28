import bench.tilelang.deepep_v1.GeneratedK23Launch

/-! # #2597 K23, round 34: the CTAs `bx ≥ 1` and the column cells

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition. Split from `GeneratedK23Launch` because that module is close to the 10 min
build guard.

**The code invariant `NCB3`.** `k23RQ` flags every store into a column buffer (the `DD:75` update
included) and every `T.st`, `T.ld` and `T.copy` call. `NCB3` is `NCB2` with `k23RQ`, at any depth.
The `bx ≥ 1` arm `bxRestW` satisfies it (`bxRestW_colc3`, by `decide`); the start code does not,
because it holds the `bx == 0` arm. One program step keeps it (`genK23_next_colc3`, the round 28
`NCB2` chain with `k23RQ` added). So every program state that a CTA `bx ≥ 1` thread reaches is
its start cursor or has `NCB3` code (`genK23_reach_colc3`), given the start step of that thread
(`K23RestStart3`).

**`K23RestCol` from the start of the CTAs `bx ≥ 1`.** At a reachable ready cursor other than the
start, a segment write into a column cell would be an indexed store of the code into a column
buffer (`genK23_ready_cellsC`), and `NCB3` code has none (`nc3_colStore`). So `K23RestCol` follows
from the two start obligations `K23RestStart3` and `K23RestStartCol` (`genK23_restCol_of`).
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
    have h1 := h.1
    unfold Unroll.replayable at h1
    split at h1 <;> first | rfl | cases h1

theorem nc3_dynamic {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamic? signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ3 s = Bool.false) : NCB3 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamic?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamic?] at h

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

theorem walk_colc3 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB3 p.todo) : WalkColc3 (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCB3 r → WalkColc3 (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkColc3 (Walk.leaf chk []) := fun chk => leafR chk [] nc3_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCB3 l → WalkColc3 W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (nc3_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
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
          have hc := resolveCut_colc3 (q := Cursor.start g S p.signals) hs h0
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
theorem bxRestW_colc3 : NCB3 bxRestW := by
  unfold NCB3
  decide +kernel

theorem genK23_next_colc3 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB3 p.todo) :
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
      have hn := cutIn_colc3 (walk_colc3 _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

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
  obtain ⟨rfl, rfl, rfl⟩ : r' = r ∧ bx = bx' ∧ tx = tx' := by
    simp [genAgent] at he; omega
  cases pc with
  | error e =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hq
    simp [Unroll.program] at hq
  | ok p =>
    by_cases hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx) = some (.ok p)
    · exact hst0 r' bx tx p h1 hs σ q hq
    · exact genK23_rest_notCol plan env σ₀ hN hst hr hbx htx h1 hreach hs σ q hq

#axiomsClean bxRestW_colc3
#axiomsClean genK23_next_colc3
#axiomsClean genK23_reach_colc3
#axiomsClean nc3_colStore
#axiomsClean genK23_rest_notCol
#axiomsClean genK23_restCol_of
#print axioms genK23_restCol_of

end VeriTile.Bench.DeepEP.GeneratedK23
