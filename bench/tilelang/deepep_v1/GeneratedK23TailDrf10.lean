import bench.tilelang.deepep_v1.GeneratedK23TailDrf9

/-! # #2597 K23, round 99 B: `K23OwnOK` along every run; the seven-premise DRF twins

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports round 98 B
(`GeneratedK23TailDrf9`).

**The code invariant `NCB99`.** A copy of the round-28 `NCB2` chain (`GeneratedK23LaunchP3`) with
the statement predicate `bad99`: a statement is bad if its cut is not `namesCut`, if it is plain
(`k23PlainS`), no site under the empty signal list, and stores itself outside `k23S1` or loads
itself outside `k23N1` (`okS99`), or if it is a `T.ld` whose destination `dn[cs]` would give a bad
continuation `dn[cs] = literal` (`ldOK99`). The K23-specific steps:
- a unit iteration `Unroll.unit i v B` has a literal header, so no own names (`nc99_unit`);
- a replayable statement binds a scalar and has no store or load names (`nc99_replayable`);
- the `T.ld` continuation `dn[cs] = literal` has the own names of `dn[cs] = 0` (`resolveLd_nc99`).

**The start.** `NCB99` is false on the start code: `occ0` stores `#warp_occurrence`, and the
`else` arm of the `DD:58` branch (the `bx ≥ 1` channel code) names `num_channels`, `cnt` and
`channel_prefix_matrix`. So the invariant is path-sensitive at the first step only:
`genK23_start_walk0` shows that a CTA 0 start walk that succeeds leaves exactly `bx0 Bool.true`
(the prefix keeps `bx = 0`, so the branch takes its `then` arm, which starts with the site
`DD:61`), and `bx0_nc99` checks `NCB99 (bx0 Bool.true)` by `decide`; its `T.ld` (in `ldAcq`, at
both places) has the destination `barrier_acq[0]`, with `barrier_acq ∈ k23S1`.

`genK23_reach_nc99`: at every reachable state of a CTA 0 thread, every ready cursor other than the
start, and every continuation of a waiting group, satisfies `NCB99`. `genK23_ownOK99`: `K23OwnOK`
from the size bound alone (a statement that is no site under the cursor's signals is no site
under `[]`, `site_nil99`). `genK23_noRace_allP`, `genK23_noRace_segAllP`: the DRF twins with only
the seven premises of `genK23_noRace_segR`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The statement predicate -/

/-- Round 99. The own names of `t` lie in `NS` (stores) and `NR` (loads), as a test. -/
def nmOK99 (NS NR : List Name) (t : Statement) : Bool :=
  (ownS98 t).all NS.contains && (ownR98 t).all NR.contains

/-- Round 99. `t` is not plain, or a site under `[]`, or its own names are in `k23S1`/`k23N1`. -/
def okS99 (t : Statement) : Bool := !k23PlainS t || Cursor.site [] t || nmOK99 k23S1 k23N1 t

open private scaleArg? from VeriTile.TileLang.DSL.Accepted in
/-- Round 99. A `T.ld` whose destination `dn[cs]` gives an `okS99` assignment `dn[cs] = 0`. -/
def ldOK99 : Statement → Bool
  | .invoke `T.ld args =>
    match scaleArg? args `value 1 with
    | some (.index dn cs) => okS99 (.assign (.index dn cs) (.integer 0))
    | _ => Bool.true
  | _ => Bool.true

/-- Round 99. The statement predicate of `NCB99`. -/
def bad99 (t : Statement) : Bool := !t.namesCut || !okS99 t || !ldOK99 t

def NCB99 (l : List Statement) : Prop := Macro.anyNestedList bad99 l = Bool.false

theorem nc99_nil : NCB99 [] := rfl

theorem nc99_cons {s : Statement} {l : List Statement} :
    NCB99 (s :: l) ↔ Macro.anyNested bad99 s = Bool.false ∧ NCB99 l := by
  simp only [NCB99, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nc99_tail {s : Statement} {l : List Statement} (h : NCB99 (s :: l)) : NCB99 l := (nc99_cons.1 h).2

theorem nc99_append : ∀ {l m : List Statement}, NCB99 (l ++ m) ↔ NCB99 l ∧ NCB99 m
  | [], m => by simp [nc99_nil]
  | s :: ss, m => by
    rw [List.cons_append, nc99_cons, nc99_cons, nc99_append]
    exact and_assoc.symm

theorem nc99_head {s : Statement} (h : Macro.anyNested bad99 s = Bool.false) :
    s.namesCut = Bool.true ∧ okS99 s = Bool.true ∧ ldOK99 s = Bool.true := by
  have h1 := anyNested_false_self h
  simp only [bad99, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact ⟨h1.1.1, h1.1.2, h1.2⟩

theorem nc99_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested bad99 (Unroll.unit i v B) = Macro.anyNestedList bad99 B := by
  have hR : ownR98 (Unroll.unit i v B) = [] := by
    show loopRdN (Unroll.unit i v B) = []
    simp [loopRdN, loopForm_unit, loopValues, rdNV]
  have hS : ownS98 (Unroll.unit i v B) = [] := rfl
  have hn : nmOK99 k23S1 k23N1 (Unroll.unit i v B) = Bool.true := by simp [nmOK99, hR, hS]
  have e : bad99 (Unroll.unit i v B) = Bool.false := by
    simp only [bad99, okS99, hn, Bool.or_true, Bool.not_true, Bool.or_false]
    simp [Unroll.unit, Statement.namesCut, ldOK99]
  simp only [Unroll.unit, Macro.anyNested] at e ⊢
  rw [e, Bool.false_or]

theorem nc99_units {i : Name} {B : List Statement} (hB : NCB99 B) : ∀ vs, NCB99 (Unroll.units i B vs)
  | [] => nc99_nil
  | v :: vs => show NCB99 (Unroll.unit i v B :: Unroll.units i B vs) from
      nc99_cons.2 ⟨by rw [nc99_unit]; exact hB, nc99_units hB vs⟩

theorem nc99_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB99 l
  | [], _ => nc99_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nc99_cons.2 ⟨?_, nc99_replayable h.2⟩
    have hs := Unroll.replayable_storeNames h.1
    have hr := replayable_rdNS h.1
    obtain ⟨n, v, rfl, hv⟩ := replayable_shape h.1
    have hS : ownS98 (.assign (.variable n) v) = [] := hs
    have hR : ownR98 (.assign (.variable n) v) = [] := hr
    have hok : okS99 (.assign (.variable n) v) = Bool.true := by
      simp [okS99, nmOK99, hS, hR]
    cases v <;> first
      | (obtain ⟨rfl, rfl⟩ := hv _ _ rfl; simp [Macro.anyNested, bad99, hok, ldOK99, Statement.namesCut])
      | simp [Macro.anyNested, bad99, hok, ldOK99, Statement.namesCut]

theorem nc99_dynamic {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B))
    (hs : Macro.anyNested bad99 s = Bool.false) : NCB99 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamicCells?] at h

theorem nc99_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested bad99 (.branch c yes no) = Bool.false) : NCB99 yes ∧ NCB99 no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

/-! ## The continuations of the cuts -/

theorem resolveSt_nc99 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB99 q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

/-- Round 99. The `T.ld` continuation `dn[cs] = literal` is not bad when `dn[cs] = 0` is `okS99`:
the two assignments have the same own names. -/
theorem resolveLd_nc99 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hl : ldOK99 (.invoke `T.ld args) = Bool.true) (tl : NCB99 q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hlv, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hlv
  refine nc99_cons.2 ⟨?_, tl⟩
  have h0 : okS99 (.assign (.index dn cs) (.integer 0)) = Bool.true := by
    simpa only [ldOK99, hv] using hl
  have e : okS99 (.assign (.index dn cs) (MemCut.literal i)) = okS99 (.assign (.index dn cs) (.integer 0)) := by
    unfold MemCut.literal; split <;> rfl
  have hb : bad99 (.assign (.index dn cs) (MemCut.literal i)) = Bool.false := by
    have hn : (Statement.assign (.index dn cs) (MemCut.literal i)).namesCut = Bool.true := by
      unfold MemCut.literal; split <;> rfl
    simp [bad99, hn, e, h0, ldOK99]
  simpa [Macro.anyNested] using hb

theorem resolveWait_nc99 {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB99 q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_nc99 {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB99 (s :: q.todo)) (tl : NCB99 q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB99 (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_nc99 {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB99 (s :: q.todo)) (tl : NCB99 q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB99 (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_nc99 {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB99 (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nc99_cons.1 hN
  refine nc99_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nc99_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB99 body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nc99_nil
    · simpa using nc99_append.2 ⟨hb, nc99_cons.2 ⟨h1, nc99_nil⟩⟩

theorem resolveCut_nc99 {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB99 (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  have tl := nc99_tail hN
  have hs := (nc99_head (nc99_cons.1 hN).1).1
  have hq := (nc99_head (nc99_cons.1 hN).1).2.2
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_nc99 hN hg
    | with_reducible exact resolveSt_nc99 tl h
    | exact resolveLd_nc99 hq tl h
    | with_reducible exact resolveWait_nc99 tl h
    | with_reducible exact resolveBlockBarrier_nc99 hN tl h
    | with_reducible exact resolveRendezvous_nc99 hN tl h
    | cases h

theorem cutAfter_nc99 {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB99 p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_nc99 ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc99_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nc99_nil) (Cursor.emitActions_todo _ ops)

/-! ## The walk and the cut -/

def WalkNC99 (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB99 r

theorem dynK_nc99 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkNC99 K)
    (hB : WalkNC99 Wb) (hBc : NCB99 B) (hA : NCB99 after) :
    ∀ vs, WalkNC99 (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_nc99 hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nc99_cons.2 ⟨?_, nc99_append.2 ⟨nc99_units hBc vs, hA⟩⟩
        rw [nc99_unit]
        exact nc99_append.2 ⟨nc99_replayable hR, h0⟩
      · cases hk

theorem walk_nc99 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB99 p.todo) : WalkNC99 (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCB99 r → WalkNC99 (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkNC99 (Walk.leaf chk []) := fun chk => leafR chk [] nc99_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCB99 l → WalkNC99 W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (nc99_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := nc99_cons.1 hN'
        obtain ⟨hy, hn⟩ := nc99_branch h1
        refine hP b (nc99_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := nc99_cons.1 hN'
      have hBc := nc99_dynamic hd h1
      exact dynK_nc99 (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nc99_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_nc99 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB99 p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB99 q'.todo) n := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ kk ih =>
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nc99_cons.1 hN
      rw [nc99_unit] at h1
      have hs : NCB99 (t :: S) := (nc99_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => NCB99 q'.todo) n0 := by
            split at h0
            · exact ih _ (by show sizeOf (t :: S) < kk; rw [← hsz, hp]; exact cutIn_nested_lt) hs h0 rfl
            · exact resolveCut_nc99 (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nc99_cons.2 ⟨by rw [nc99_unit]; exact nc99_append.2 ⟨nc99_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_nc99 hN h
  · exact cutAfter_nc99 hN h

/-! ## Along every run -/

/-- Round 99. The CTA 0 code after the `bx` branch satisfies `NCB99` (evaluation by `decide`; the
`T.ld` destination is `barrier_acq[0]`). -/
theorem bx0_nc99 : NCB99 (bx0 Bool.true) := by
  unfold NCB99
  decide +kernel

/-- Round 99. The start prefix binds no `bx`. -/
theorem k23Pre_npbBx (N E C A T r tx : Nat) :
    NPB [`bx] (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))) := by
  have e : Macro.anyNestedList (pinQ [`bx]) (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))) =
      Macro.anyNestedList (pinQ [`bx]) (k23F1 0 0 0 0 0 ++ ([rankL 0] ++ (k23F2 0 ++ ([tidL 0] ++ [lanes])))) := rfl
  unfold NPB
  rw [e]
  decide +kernel

open private binary intOf from VeriTile.TileLang.DSL.Expr in
/-- Round 99. The `DD:58` condition `bx == 0` in a frame binding `bx` to `0`. -/
theorem bx_eq0_eval {f : Expr.Frame} (h : f.names.lookup `bx = some (.integer 0)) :
    Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.true) := by
  rw [Expr.eval, eval_ident h]
  all_goals try (intro h; cases h)
  simp [Expr.eval, binary, intOf, bind, Except.bind, pure, Except.pure]

/-- CANDIDATE (round 99). **The start walk of a CTA 0 thread ends at `DD:61`**: if the walk of the
start cursor succeeds, its rest is the CTA 0 code `bx0 Bool.true`. The prefix keeps `bx = 0`
(`k23Pre_npbBx`), so the `DD:58` branch takes its `then` arm, which starts with the site `DD:61`. -/
theorem genK23_start_walk0 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) (σ : DistState)
    {fr : Expr.Frame × List Statement}
    (hw : (Unroll.walk (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion p
      (genLib plan N E C T r 0 tx)).run (p.frame σ) = .ok fr) : fr.2 = bx0 Bool.true := by
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (Nat.succ_pos N) htx h
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk at hw
  split at hw
  · obtain ⟨f0, h0, hw⟩ := Expr.bind_ok hw
    have hb : Pinned [(`bx, .integer 0)] f0 := by
      cases h0
      intro n v hm
      simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      obtain ⟨rfl, rfl⟩ := hm
      rfl
    change (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW tx]) [] _ _).run _ = _ at hw
    rw [k23Pre_eq, walkL_appendU] at hw
    obtain ⟨f1, h1, h2⟩ := walkL_plain_run _ _ _ _ _ (k23Pre_plain N E C A T r tx) hw
    have hp1 : Pinned [(`bx, .integer 0)] f1 :=
      stmtsFx_pinKeep _ (npb_noPinBind (Ns := [`bx]) (fun x hx => by simp at hx; simp [hx])
        (k23Pre_npbBx N E C A T r tx)) f0 f1 hb h1
    have hc := bx_eq0_eval (hp1 `bx _ (List.mem_singleton.2 rfl))
    simp only [Unroll.walkL, List.append_nil] at h2
    change (Unroll.walkS _ [] _ (.branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true)
      (bxRestWv (.boolean (WarpOps.elected 32 0 tx)))) [] _ _).run f1 = _ at h2
    have hA : Macro.anyNestedList (Unroll.stop []) (bx0 Bool.true) = Bool.true := by decide +kernel
    have hs0 : ∀ y n, Unroll.stop [] (.branch (.binary .eq (.ident `bx) (.integer 0)) y n) = Bool.false :=
      fun _ _ => by simp [Unroll.stop, Cursor.site, Unroll.unitHead?]
    rw [Unroll.walkS, if_neg (by rw [hs0]; decide), if_pos (by rw [hA]; rfl)] at h2
    simp only [Walk.cond] at h2
    obtain ⟨v, hv, h2⟩ := Expr.bind_ok h2
    rw [hc] at hv
    cases hv
    change (Unroll.walkS _ [] _ dd61 ((bx0 Bool.true).tail ++ []) _ _).run f1 = _ at h2
    rw [show dd61 = Cursor.rendezvousCall Bool.false `barrier_signal from rfl, Cursor.rendezvousCall,
      Unroll.walkS, Unroll.plain, if_pos (by decide +kernel)] at h2
    obtain ⟨-, -, he⟩ := Walk.map_ok h2
    cases he
    rfl
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

/-- Round 99. One program step keeps `NCB99` when the walk's rest satisfies it. -/
theorem genK23_next_nc99 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState)
    (hi : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → NCB99 fr.2) :
    Cursor.Conts (fun q => NCB99 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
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
      have hn := cutIn_nc99 (hi fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

/-- Round 99. At a program state: a ready cursor is the start cursor or satisfies `NCB99`; every
continuation of a waiting group satisfies `NCB99`. -/
def K23CurNC99 (l : Dist.Launch (Except String Cursor)) (a : Agent) :
    VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → l.start a = some (.ok p) ∨ NCB99 p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB99 p.todo

/-- CANDIDATE (round 99). **The code invariant along every run of CTA 0**: at every reachable
state of every thread of CTA 0, a ready cursor other than the start cursor, and every continuation
of a waiting group, has remaining code satisfying `NCB99`. No premise but the size bound. -/
theorem genK23_reach_nc99 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) c) :
    K23CurNC99 (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) c := by
  induction h with
  | start h => intro p hp; subst hp; exact .inl h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_nc99 plan N E C T r 0 tx σ (p := p) (by
        rcases ih p rfl with hs | hi
        · intro fr hw
          rw [genK23_start_walk0 plan env σ₀ hN hr htx hs σ hw]
          exact bx0_nc99
        · exact fun fr hw => walk_nc99 _ p hi (p.frame σ) fr.1 fr.2 hw)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
        (genLib plan N E C T r 0 tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => .inr (ih _ _ hp)

/-! ## `K23OwnOK` and the twins -/

/-- Round 99. A statement that is no site under some signal list is no site under `[]`. -/
theorem site_nil99 {sg : List Name} {t : Statement} (h : Cursor.site sg t = Bool.false) :
    Cursor.site [] t = Bool.false := by
  revert h; unfold Cursor.site; split <;> simp_all

/-- CANDIDATE (round 99). **`K23OwnOK` from the size bound**: every plain, non-site statement of
the remaining code of a reachable CTA 0 cursor other than the start stores itself only through `k23S1`
and loads itself only through `k23N1`, from `genK23_reach_nc99`. -/
theorem genK23_ownOK99 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23OwnOK N (genK23Launch plan env σ₀ N E C A T) := by
  intro r tx p hr htx hreach hns t ht hpl hs
  have hi := (genK23_reach_nc99 plan env σ₀ hN hr htx hreach p rfl).resolve_left hns
  have hb := anyNestedList_subsL _ hi t ht
  have hok : okS99 t = Bool.true := by
    simp only [bad99, Bool.or_eq_false_iff, Bool.not_eq_false'] at hb
    exact hb.1.2
  simp only [okS99, hpl, site_nil99 hs, Bool.not_true, Bool.false_or, nmOK99, Bool.and_eq_true,
    List.all_eq_true] at hok
  exact ⟨fun x hx => List.contains_iff_mem.1 (hok.1 x hx), fun x hx => List.contains_iff_mem.1 (hok.2 x hx)⟩

section TwinsP
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 99). **DRF of every segment pair under the seven premises of
`genK23_noRace_segR`**: `genK23_noRace_allO` with `K23OwnOK` from `genK23_ownOK99`. -/
theorem genK23_noRace_allP {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_allO plan env σ₀ hN hS hP hNE hro hR run hlink (genK23_ownOK99 plan env σ₀ hN)
    hr hbx ht hr' hbx' ht' hij hoi hsi hoj hsj

/-- CANDIDATE (round 99). `genK23_noRace_segAllO` with `K23OwnOK` from `genK23_ownOK99`: the seven
premises of `genK23_noRace_segR` only. -/
theorem genK23_noRace_segAllP {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j :=
  genK23_noRace_segAllO plan env σ₀ hN hS hP hNE hro hR run hlink (genK23_ownOK99 plan env σ₀ hN)
    hij hoi hoj

end TwinsP

/-! ## Axiom checks -/

#axiomsClean nc99_nil
#axiomsClean nc99_cons
#axiomsClean nc99_tail
#axiomsClean nc99_append
#axiomsClean nc99_head
#axiomsClean nc99_unit
#axiomsClean nc99_units
#axiomsClean nc99_replayable
#axiomsClean nc99_dynamic
#axiomsClean nc99_branch
#axiomsClean resolveSt_nc99
#axiomsClean resolveLd_nc99
#axiomsClean resolveWait_nc99
#axiomsClean resolveBlockBarrier_nc99
#axiomsClean resolveRendezvous_nc99
#axiomsClean guardCut_nc99
#axiomsClean resolveCut_nc99
#axiomsClean cutAfter_nc99
#axiomsClean dynK_nc99
#axiomsClean walk_nc99
#axiomsClean cutIn_nc99
#axiomsClean bx0_nc99
#axiomsClean k23Pre_npbBx
#axiomsClean bx_eq0_eval
#axiomsClean genK23_start_walk0
#axiomsClean genK23_next_nc99
#axiomsClean genK23_reach_nc99
#axiomsClean site_nil99
#axiomsClean genK23_ownOK99
#axiomsClean genK23_noRace_allP
#axiomsClean genK23_noRace_segAllP
#print axioms genK23_noRace_allP

end VeriTile.Bench.DeepEP.GeneratedK23
