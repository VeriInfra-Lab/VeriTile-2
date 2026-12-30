import bench.tilelang.deepep_v1.GeneratedK27Clear

/-! # #2597 K27 round 10: the scan threads touch no barrier counter (`K27ScanQuiet`)

UNSIGNED, CANDIDATE. No ledger row, signed statement or frozen definition changes.

Round 9 left `GeneratedK27Clear.K27ScanQuiet` as a named premise: in every run of
`genK27Launch`, a trace entry whose actor is not a CTA-0 thread neither writes nor waits on a
barrier counter. This module proves it, for every `N`, `C`, `M`, fill plan and environment, under
the start's convergence check `K27Check` and the launch shape.

The argument is a code-shape invariant over the cursors of `Unroll.program`, in the style of
`UnrollScopedReach.CurGood`:
- `Quiet q`: the cursor has no signal names and no terminal actions, and no statement of its
  code, nested ones included, is a site other than `T.ld` or `T.st` (`NoBad`). So no
  rendezvous (`T.sync_blocks`, `T.barrier_blocks`) or block barrier (`T.sync_threads`) site is
  left.
- `walkL_quiet`, `walk_quiet`: a walk from such code stops only at code of the same shape
  (dropped head statements, branch arms, loop iterations `Unroll.unit` with replayable
  bindings).
- `cutIn_quiet`, `next_quiet`: the cut there is a `T.ld` or `T.st`, so the step issues one plain
  access (`ScanE`) and every continuation is `Quiet`.
- `scan_start_walk`, `scan_start_next`: the start cursor of a scan thread (CTA `b ≠ 0`) is not
  `Quiet` (its code still holds the clear arm), but its walk runs the launch facts and `DC:31`,
  `DC:35` selects the scan arm, and the walk goes on in `k27ScanE`, which is `NoBad` (`#guard`
  and `decide`).
- `scan_reach`: every program state a scan thread reaches is its start, a `Quiet` ready cursor,
  or a waiting plain access with `Quiet` continuations.
- `genK27_scanQuiet`: `K27ScanQuiet` for `genK27Launch`, over runs: a scan thread's trace
  entries are plain accesses, it initiates no transfer, so every pending transfer and every
  delivered completion is a CTA-0 thread's.

`genK27_rosters_scan` is `GeneratedK27Clear.genK27_rosters_quiet` with the premise discharged.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK27ScanQuiet
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.GeneratedK27Wrap
open VeriTile.Bench.DeepEP.ReachWrap VeriTile.Bench.DeepEP.GeneratedK27Clear
open VeriTile.Bench.DeepEP.GeneratedK27Start (name_beq)

/-! ## The code shape -/

/-- The sites a scan thread may cut at: `T.ld` and `T.st`. -/
def ldst : Statement → Bool
  | .invoke n _ => n == `T.ld || n == `T.st
  | _ => Bool.false

/-- A site other than `T.ld` and `T.st` (with no signal names). -/
def bad (s : Statement) : Bool := Cursor.site [] s && !ldst s

/-- No statement of `l`, nested ones included, is a `bad` site. -/
def NoBad (l : List Statement) : Prop := Macro.anyNestedList bad l = Bool.false

/-- **The code-shape invariant.** No signal names, no terminal actions, and no `bad` site left
in the code: in particular no rendezvous or block-barrier site. -/
structure Quiet (q : Cursor) : Prop where
  signals : q.signals = []
  terminal : q.terminal = none
  todo : NoBad q.todo

/-- A plain memory access: the only event a scan thread issues. -/
def ScanE (e : Event) : Prop := ∃ k p m, e = .access k p m

/-- Every group a next step issues is a singleton plain access whose continuations are `Quiet`. -/
def GoodQ (n : Next (Except String Cursor)) : Prop :=
  ∀ h t k, n = .emitGroup h t k → t = [] ∧ ScanE h.event ∧ ∀ vs q, k vs = .ok q → Quiet q

theorem goodQ_finish : GoodQ .finish := by
  intro h t k he; cases he

theorem noBad_nil : NoBad [] := rfl

theorem noBad_cons {s : Statement} {l : List Statement} :
    NoBad (s :: l) ↔ Macro.anyNested bad s = Bool.false ∧ NoBad l := by
  simp [NoBad, Macro.anyNestedList]

theorem noBad_append {l m : List Statement} : NoBad (l ++ m) ↔ NoBad l ∧ NoBad m := by
  induction l with
  | nil => simp [noBad_nil]
  | cons s l ih => simp only [List.cons_append, noBad_cons, ih, and_assoc]

theorem noBad_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NoBad l →
    NoBad (l.dropWhile p)
  | [], h => h
  | s :: l, h => by
    rw [List.dropWhile_cons]
    split
    · exact noBad_dropWhile p (noBad_cons.1 h).2
    · exact h

theorem anyNested_self {s : Statement} (h : Macro.anyNested bad s = Bool.false) :
    bad s = Bool.false := by
  unfold Macro.anyNested at h
  split at h <;> simp_all [Bool.or_eq_false_iff]

theorem noBad_arm {c : Value} {yes no after : List Statement}
    (h : NoBad (.branch c yes no :: after)) (b : Bool) :
    NoBad ((if b then yes else no) ++ after) := by
  obtain ⟨h1, h2⟩ := noBad_cons.1 h
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h1
  refine noBad_append.2 ⟨?_, h2⟩
  cases b
  · exact h1.2
  · exact h1.1.2

theorem noBad_loop_body {bs : List Name} {it : Name} {args : List Argument} {B : List Statement}
    (h : Macro.anyNested bad (.loop bs it args B) = Bool.false) : NoBad B := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact h.2

theorem noBad_unit (i : Name) (v : Nat) {B : List Statement} (h : NoBad B) :
    Macro.anyNested bad (Unroll.unit i v B) = Bool.false := by
  simp only [Unroll.unit, Macro.anyNested, Bool.or_eq_false_iff]
  exact ⟨rfl, h⟩

theorem noBad_units (i : Name) {B : List Statement} (h : NoBad B) :
    ∀ vs : List Nat, NoBad (Unroll.units i B vs)
  | [] => rfl
  | v :: vs => noBad_cons.2 ⟨noBad_unit i v h, noBad_units i h vs⟩

theorem replayable_noBad : ∀ {Rb : List Statement}, Rb.all Unroll.replayable = Bool.true → NoBad Rb
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine noBad_cons.2 ⟨?_, replayable_noBad h.2⟩
    have hs := h.1
    unfold Unroll.replayable at hs
    split at hs <;> first | rfl | cases hs

/-- A site that is not `bad` is a `T.ld` or `T.st`. -/
theorem ldst_of {s : Statement} (hs : Cursor.site [] s = Bool.true)
    (hb : Macro.anyNested bad s = Bool.false) : ldst s = Bool.true := by
  have := anyNested_self hb
  unfold bad at this
  rw [hs] at this
  cases h : ldst s
  · rw [h] at this; simp at this
  · rfl

/-- The scan arm (after the F14 rewrite) has no `bad` site. -/
theorem k27ScanW_noBad : NoBad k27ScanW := by
  unfold NoBad; decide

#guard Macro.anyNestedList bad k27ScanW == Bool.false
#guard Macro.anyNestedList bad k27Clear == Bool.true

/-- Round 14 (#2974): the scan arm after `ThreadReturn.elim` has no `bad` site either. -/
theorem k27ScanE_noBad : NoBad k27ScanE := by
  unfold NoBad k27ScanE; decide

/-! ## The cut of a `T.ld` or `T.st` -/

theorem ld_quiet {q : Cursor} {a : Agent} {args : List Argument} (hq : Quiet q) :
    ∀ n, q.resolveLd a args = .ok n → GoodQ n := by
  intro n hn
  unfold Cursor.resolveLd at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; intro h t k he; cases he; refine ⟨rfl, ?_, fun vs q' hq' => ?_⟩)
  all_goals first
    | (obtain ⟨m, hm⟩ := Cursor.lower_ld ‹_›; exact ⟨_, _, _, hm⟩)
    | skip
  all_goals
    dsimp only at hq'
    repeat' (first | (cases hq'; done) | split at hq')
  all_goals
    cases hq'
    obtain ⟨i, -, rfl⟩ := loadValue_int32 ‹_›
    refine ⟨hq.signals, hq.terminal, noBad_cons.2 ⟨?_, hq.todo⟩⟩
    unfold MemCut.literal
    split <;> rfl

theorem st_quiet {q : Cursor} {a : Agent} {args : List Argument} (hq : Quiet q) :
    ∀ n, q.resolveSt a args = .ok n → GoodQ n := by
  intro n hn
  unfold Cursor.resolveSt at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; intro h t k he; cases he; refine ⟨rfl, ?_, fun vs q' hq' => ?_⟩)
  all_goals first
    | (obtain ⟨m, hm⟩ := Cursor.lower_st ‹_›; exact ⟨_, _, _, hm⟩)
    | (cases hq'; exact hq)

theorem cut_quiet {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} (hq : Quiet q) (hl : ldst s = Bool.true) :
    ∀ n, q.resolveCut s a layout = .ok n → GoodQ n := by
  cases s
  case invoke n args =>
    simp only [ldst, Bool.or_eq_true, beq_iff_eq] at hl
    rcases hl with rfl | rfl
    · rw [Cursor.resolveCut_ld]; exact ld_quiet hq
    · rw [Cursor.resolveCut_st]; exact st_quiet hq
  all_goals simp [ldst] at hl

theorem cutAfter_quiet {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} (hp : Quiet p) :
    ∀ n, p.cutAfter ctx layout f = .ok n → GoodQ n := by
  intro n hn
  unfold Cursor.cutAfter at hn
  cases hr : p.rest with
  | nil => rw [hp.terminal, hr] at hn; cases hn; exact goodQ_finish
  | cons s ss =>
    rw [hp.terminal, hr] at hn
    have hs := Cursor.rest_head hr
    rw [hp.signals] at hs
    have hnb : NoBad (s :: ss) := by rw [← hr]; exact noBad_dropWhile _ hp.todo
    exact cut_quiet (q := Cursor.start f ss p.signals) ⟨hp.signals, rfl, (noBad_cons.1 hnb).2⟩
      (ldst_of hs (noBad_cons.1 hnb).1) n hn

/-- What `unitHead?` gives is a site. -/
theorem unitHead_t_site {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : Unroll.unitHead? signals s = some (i, v, Rb, t, S)) : Cursor.site signals t = Bool.true := by
  unfold Unroll.unitHead? at h
  split at h
  · split at h
    · split at h
      · rename_i hc
        cases h
        simp only [Bool.and_eq_true] at hc
        exact hc.1.2
      · cases h
    · cases h
  · cases h

/-- UNSIGNED. **The cut of a stop of the loop walk on `Quiet` code** issues a singleton plain
access with `Quiet` continuations. -/
theorem cutIn_quiet {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} (hp : Quiet p) :
    ∀ n, Unroll.cutIn ctx layout p f = .ok n → GoodQ n := by
  intro n hn
  unfold Unroll.cutIn at hn
  split at hn
  · rename_i s ss _ htodo
    split at hn
    · rename_i i v Rb t S hu
      obtain ⟨hs, hR, -⟩ := Unroll.unitHead_spec hu
      have hts := unitHead_t_site hu
      rw [hp.signals] at hts
      have h0 : NoBad (s :: ss) := htodo ▸ hp.todo
      obtain ⟨h1, hss⟩ := noBad_cons.1 h0
      rw [hs] at h1
      have hB : NoBad (Rb ++ t :: S) := noBad_loop_body h1
      obtain ⟨-, hTS⟩ := noBad_append.1 hB
      obtain ⟨ht, hS⟩ := noBad_cons.1 hTS
      split at hn
      · cases hn
      · split at hn
        · rename_i g hg
          revert hn
          cases hr : (Cursor.start g S p.signals).resolveCut t ctx.agent layout with
          | error e => intro hn; cases hn
          | ok m =>
            intro hn
            cases hn
            cases m with
            | finish => exact goodQ_finish
            | emitGroup h t' k =>
              obtain ⟨e1, e2, e3⟩ :=
                cut_quiet (q := Cursor.start g S p.signals) ⟨hp.signals, rfl, hS⟩ (ldst_of hts ht) _ hr
                  h t' k rfl
              intro h' t'' k' he
              cases he
              refine ⟨e1, e2, fun vs q hq => ?_⟩
              change k vs >>= _ = _ at hq
              cases hkv : k vs with
              | error e => rw [hkv] at hq; cases hq
              | ok c =>
                rw [hkv] at hq
                have hc := e3 vs c hkv
                have hq' : Unroll.exitAt f g i v Rb ss c = .ok q := hq
                unfold Unroll.exitAt at hq'
                split at hq'
                · cases hq'
                  refine ⟨hc.signals, hc.terminal, noBad_cons.2 ⟨noBad_unit i v ?_, hss⟩⟩
                  exact noBad_append.2 ⟨replayable_noBad hR, hc.todo⟩
                · cases hq'
        · cases hn
    · exact cutAfter_quiet hp n hn
  · exact cutAfter_quiet hp n hn

/-! ## The walk -/

theorem leaf_run {chk : Expr.Frame → Except String Unit} {l r : List Statement} {f g : Expr.Frame}
    (h : (Walk.leaf chk l).run f = .ok (g, r)) : r = l := by
  obtain ⟨u, -, hg⟩ := Walk.map_ok h
  have hg' : (f, l) = (g, r) := hg
  exact (Prod.mk.inj hg').2.symm

/-- The iterations of an evaluated-header loop stop only at `NoBad` code. -/
theorem dynK_quiet {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) → NoBad r)
    (hW : ∀ f g r, Wb.run f = .ok (g, r) → NoBad r) (hB : NoBad B) (ha : NoBad after) :
    ∀ vs f g r, (Unroll.dynK ctx [] chk i B Wb after K vs).run f = .ok (g, r) → NoBad r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, h₁, h⟩ := Expr.bind_ok h
    have hr₁ := hW _ _ _ h₁
    cases r₁ with
    | nil => exact dynK_quiet hK hW hB ha vs { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [Unroll.iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        rw [leaf_run h]
        obtain ⟨Rb, g', rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        exact noBad_cons.2 ⟨noBad_unit i v (noBad_append.2 ⟨replayable_noBad hR, hr₁⟩),
          noBad_append.2 ⟨noBad_units i hB vs, ha⟩⟩
      · cases h

/-- UNSIGNED. **The loop walk of `NoBad` code stops only at `NoBad` code** (no signal names). -/
theorem walkL_quiet (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) :
    ∀ l after K, (∀ f g r, K.run f = .ok (g, r) → NoBad r) → NoBad (l ++ after) →
      ∀ f g r, (Unroll.walkL ctx [] chk l after K lib).run f = .ok (g, r) → NoBad r := by
  intro l after K hK hl
  have key := Unroll.walkL_rec ctx [] chk lib
    (fun W l => NoBad l → ∀ f g r, W.run f = .ok (g, r) → NoBad r)
    (fun s after _ hnb f g r h => by rw [leaf_run h]; exact hnb)
    (fun _ _ _ _ _ _ h => by cases h)
    (fun s after K hK hnb f g r h => by
      obtain ⟨f₁, -, h⟩ := Expr.bind_ok h
      exact hK (noBad_cons.1 hnb).2 f₁ g r h)
    (fun c yes no after K k hb hv hP hnb f g r h => by
      simp only [Walk.cond] at h
      obtain ⟨v, -, h⟩ := Expr.bind_ok h
      by_cases hbool : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hbool
        rw [hb] at h
        exact hP b (noBad_arm hnb b) f g r h
      · rw [hv v fun b e => hbool ⟨b, e⟩] at h
        cases h)
    (fun s after K l' i B hd hK' hB' hnb f g r h => by
      obtain ⟨bs, it, args, rfl, -⟩ := Unroll.dynamic_shape hd
      obtain ⟨h1, ha⟩ := noBad_cons.1 hnb
      have hB := noBad_loop_body h1
      simp only [Walk.cond] at h
      obtain ⟨vs, -, h⟩ := Expr.bind_ok h
      exact dynK_quiet (hK' ha) (hB' hB) hB ha vs f g r h)
    (fun _ f g r h => by rw [leaf_run h]; exact noBad_nil)
    l after K (fun _ => hK)
  exact key hl

/-- UNSIGNED. **The walk of a `Quiet` cursor stops only at `NoBad` code.** -/
theorem walk_quiet {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} (hp : Quiet p) {f g : Expr.Frame} {r : List Statement}
    (h : (Unroll.walk ctx layout p lib).run f = .ok (g, r)) : NoBad r := by
  unfold Unroll.walk at h
  split at h
  · obtain ⟨f₁, -, h⟩ := Expr.bind_ok h
    rw [hp.signals] at h
    exact walkL_quiet ctx _ lib p.todo [] _ (fun _ _ _ h => by rw [leaf_run h]; exact noBad_nil)
      (by simpa using hp.todo) f₁ g r h
  · obtain ⟨g₀, -, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    rw [← (Prod.mk.inj hg').2]
    exact noBad_dropWhile _ hp.todo

/-- UNSIGNED. **One step of the loop-walk program from a `Quiet` cursor** issues a singleton
plain access whose continuations are `Quiet`. -/
theorem next_quiet {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} (hp : Quiet p) (σ : DistState) :
    GoodQ ((Unroll.program ctx layout lib).next (.ok p) σ) := by
  show GoodQ (((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk ctx layout p lib).run (p.frame σ) with
  | error e => exact goodQ_finish
  | ok fr =>
    obtain ⟨f, r⟩ := fr
    show GoodQ ((Unroll.cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish)
    cases hc : Unroll.cutIn ctx layout (Nested.resume p r) f with
    | error e => exact goodQ_finish
    | ok n => exact cutIn_quiet (p := Nested.resume p r) ⟨hp.signals, hp.terminal, walk_quiet hp hr⟩ n hc


/-! ## The start of a scan thread -/

/-- The start cursor of thread `tx` of CTA `b` on rank `r`. -/
abbrev P0 (N C M r b tx : Nat) (σ : DistState) : Cursor :=
  Cursor.start (frameW N C M r b tx σ) (genBodyW N C M tx) []

open private assign binary intOf lookupView integer narrow from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED. **The start walk of a scan thread** (CTA `b ≠ 0`): the counter start, the launch
facts and `DC:31` run, `DC:35` selects the scan arm, and the walk goes on in `k27ScanE`. -/
theorem scan_start_walk (plan : Ops.FillPlan) {N C M r b tx : Nat} (hr : r < N) (hb : b ≠ 0)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (hb2 : b < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    ∃ f, (Unroll.walk (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
      (P0 N C M r b tx σ') (genLib plan N C M r b tx)).run ((P0 N C M r b tx σ').frame σ) =
      (Unroll.walkL (genArgs N C M r b tx).worker []
        (Unroll.check (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
          (P0 N C M r b tx σ')) k27ScanE []
        (.leaf (Unroll.check (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
          (P0 N C M r b tx σ') []) []) (genLib plan N C M r b tx)).run f := by
  have hT : threadsOf N < 2 ^ 31 := by unfold threadsOf; omega
  have hN' : N < 2147483648 := by omega
  have hC' : C < 2147483648 := by omega
  have hM' : M < 2147483648 := by omega
  have ht' : tx < 2147483648 := by omega
  have hb' : b < 2147483648 := by omega
  have hT' : threadsOf N < 2147483648 := by omega
  have hc' : threadsOf N * N < 2147483648 := by omega
  have hbi : (b : Int) ≠ 0 := by exact_mod_cast hb
  have hbq : ((b : Int) == 0) = Bool.false := by simp [hb]
  have hpos : 0 < threadsOf N * N := Nat.mul_pos (by unfold threadsOf; omega) (by omega)
  have h1 : (0 : Int) ≤ (threadsOf N : Int) * (N : Int) := by positivity
  have h2 : ((threadsOf N : Int) * (N : Int)).toNat = threadsOf N * N := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  unfold Unroll.walk
  rw [if_pos (by rfl)]
  generalize Unroll.check (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
    (P0 N C M r b tx σ') = chk
  simp only [P0, Cursor.start, genBodyW, occ0, fact, SyncCut.declareThreads, BlocksCut.declare, tidL,
    List.cons_append, List.nil_append, Unroll.walkL, Unroll.walkS, Unroll.plain, k27Clear,
    Cursor.rendezvousCall]
  simp +decide only [Unroll.stop, Unroll.unitHead?, Unroll.dynamic?, Cursor.site, Macro.anyNested,
    Macro.anyNestedList, if_false, if_true, Bool.false_eq_true, Bool.or_false, Bool.or_true, Bool.true_or]
  simp +decide [Walk.seq, Walk.cond, LocalWord.writeback, Exec.stmtFx, Exec.stepFx, Fx.seq, Fx.ok,
    Expr.step, Expr.eval, assign, lookupView, integer, narrow, Expr.subscripts, Expr.Region.select,
    Expr.denseAxes, WarpShuffle.occurrenceName, WarpShuffle.exchangeName, Cursor.frame, frameW, bindW,
    WarpShuffle.bindings, frame0, tensors, bind, Except.bind, pure,
    Except.pure, List.lookup, bx0, hN', hC', hM', ht', hT', hc', hb', hbi, hbq, name_beq,
    BlocksCut.countName, BlocksCut.keyName, SyncCut.threadsName, binary, intOf,
    barrierView, hpos, h1, h2]

/-- UNSIGNED. **The first step of a scan thread** issues a singleton plain access whose
continuations are `Quiet`. -/
theorem scan_start_next (plan : Ops.FillPlan) {N C M r b tx : Nat} (hr : r < N) (hb : b ≠ 0)
    (hcount : threadsOf N * N < 2 ^ 31) (hN : 32 * N < 2 ^ 31) (hC : C < 2 ^ 31)
    (hM : M < 2 ^ 31) (hb2 : b < 2 ^ 31) (htx : tx < 2 ^ 31) (σ σ' : DistState) :
    GoodQ ((Unroll.program (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
      (genLib plan N C M r b tx)).next (.ok (P0 N C M r b tx σ')) σ) := by
  show GoodQ (((Unroll.walk (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
      (P0 N C M r b tx σ') (genLib plan N C M r b tx)).run ((P0 N C M r b tx σ').frame σ) >>= fun fr =>
      Unroll.cutIn (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
        (Nested.resume (P0 N C M r b tx σ') fr.2) fr.1).toOption.getD .finish)
  obtain ⟨f, hf⟩ := scan_start_walk plan hr hb hcount hN hC hM hb2 htx σ σ'
  rw [hf]
  cases hw : (Unroll.walkL (genArgs N C M r b tx).worker []
        (Unroll.check (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
          (P0 N C M r b tx σ')) k27ScanE []
        (.leaf (Unroll.check (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
          (P0 N C M r b tx σ') []) []) (genLib plan N C M r b tx)).run f with
  | error e => exact goodQ_finish
  | ok fr =>
    obtain ⟨g, r'⟩ := fr
    have hq : NoBad r' := walkL_quiet _ _ _ k27ScanE [] _
      (fun _ _ _ h => by rw [leaf_run h]; exact noBad_nil) (by simpa using k27ScanE_noBad) f g r' hw
    show GoodQ ((Unroll.cutIn (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
        (Nested.resume (P0 N C M r b tx σ') r') g).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
        (Nested.resume (P0 N C M r b tx σ') r') g with
    | error e => exact goodQ_finish
    | ok n => exact cutIn_quiet (p := Nested.resume (P0 N C M r b tx σ') r') ⟨rfl, rfl, hq⟩ n hc

/-! ## Reachable states of a scan thread -/

/-- The invariant of a reachable program state of a scan thread with start cursor `p0`. -/
def CurQ (p0 : Cursor) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ q, pc = .ok q → Quiet q ∨ q = p0
  | .waiting h t k => t = [] ∧ ScanE h.event ∧ ∀ vs q, k vs = .ok q → Quiet q

/-- UNSIGNED, CANDIDATE. **Every program state a scan thread reaches** (CTA `b ≠ 0`) is its
start, a `Quiet` ready cursor, or a waiting singleton plain access with `Quiet` continuations. -/
theorem scan_reach (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M r b tx : Nat} (hck : K27Check N C M) (hr : r < N) (hb0 : b ≠ 0) (hb : b ≤ C)
    (htx : tx < threadsOf N) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK27Launch plan env σ₀ N C M) (genAgent r b tx) c) :
    CurQ (P0 N C M r b tx σ₀) c := by
  have hprog := genK27_program plan env σ₀ (M := M) hr hb htx
  have hN' : 32 * N < 2 ^ 31 := hN
  have hC' : C < 2 ^ 31 := by unfold int32Limit at hC; omega
  have hb2 : b < 2 ^ 31 := by unfold int32Limit at hC; omega
  have htx2 : tx < 2 ^ 31 := by unfold threadsOf at htx; unfold int32Limit at hN; omega
  induction h with
  | start h =>
    rw [genK27_start plan env hck hr hN hC hb htx hσ] at h
    cases h
    intro q hq
    cases hq
    exact .inr rfl
  | @next pc σ c _ hc ih =>
    rw [hprog] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg : GoodQ ((Unroll.program (genArgs N C M r b tx).worker
          (genArgs N C M r b tx).signalRegion (genLib plan N C M r b tx)).next (.ok p) σ) := by
        rcases ih p rfl with hq | rfl
        · exact next_quiet hq σ
        · exact scan_start_next plan hr hb0 hcount hN' hC' hM hb2 htx2 σ σ₀
      revert hc hg
      generalize (Unroll.program (genArgs N C M r b tx).worker (genArgs N C M r b tx).signalRegion
        (genLib plan N C M r b tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg h t k rfl
  | fire _ _ ih => exact fun q hq => .inl (ih.2.2 _ _ hq)

/-! ## Runs -/

/-- No barrier-counter write and no barrier-counter wait. -/
def QuietY (e : Event) : Prop :=
  (∀ b, e.bump? = some b → ¬ b.counter.IsBarrier) ∧ ∀ c cmp n m, e = .wait c cmp n m → ¬ c.IsBarrier

theorem scanE_quiet {e : Event} (h : ScanE e) : QuietY e := by
  obtain ⟨k, p, m, rfl⟩ := h
  exact ⟨fun b hb => by simp [Event.bump?] at hb, fun c cmp n m h => by cases h⟩

/-- A waiting state of a started thread outside CTA 0 holds a singleton plain access. -/
theorem scan_wait (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState} {N C M : Nat}
    (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31) {a : Agent}
    {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hre : PCReach (genK27Launch plan env σ₀ N C M) a (.waiting h t k)) (ha : ¬ Cta0 N a) :
    t = [] ∧ ScanE h.event := by
  obtain ⟨pc, hs⟩ := pcReach_started hre
  obtain ⟨r, b, tx, hr, hb, htx, rfl⟩ := genK27_start_some hs
  have hb0 : b ≠ 0 := by rintro rfl; exact ha ⟨r, tx, hr, htx, rfl⟩
  obtain ⟨h1, h2, -⟩ := scan_reach plan env hck hr hb0 hb htx hN hC hσ hcount hM hre
  exact ⟨h1, h2⟩

/-- The run invariant: run reachability, every pending transfer is a CTA-0 thread's, and every
trace entry of another actor is quiet. -/
def SQ (N : Nat) (l : Launch (Except String Cursor)) (s : Config (Except String Cursor)) : Prop :=
  RunReach l s ∧ (∀ o ∈ s.pending, Cta0 N o.owner) ∧ ∀ y ∈ s.trace, ¬ Cta0 N y.1 → QuietY y.2

/-- UNSIGNED, CANDIDATE. **One step keeps `SQ`.** -/
theorem sq_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState} {N C M : Nat}
    (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    {s t : Config (Except String Cursor)} {c : Choice}
    (hs : SQ N (genK27Launch plan env σ₀ N C M) s) (st : step (genK27Launch plan env σ₀ N C M) s c t) :
    SQ N (genK27Launch plan env σ₀ N C M) t := by
  have hR := runReach_step hs.1 st
  obtain ⟨hR0, hpend, hq⟩ := hs
  cases st with
  | segment atPC code owner access success =>
    rename_i a pc seg mem
    have htr : (s.history ++ [Occurrence.segment a (seg.reads s.mem)
        (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    refine ⟨hR, hpend, fun y hy hy0 => hq y ?_ hy0⟩
    have hy' : y ∈ (s.history ++ [Occurrence.segment a (seg.reads s.mem)
        (seg.writes s.mem)]).filterMap Occurrence.event? := hy
    rwa [htr] at hy'
  | fire atPC owned events =>
    rename_i a h t' k final values
    have htr : final.trace = s.trace ++ (h :: t').map fun x => (x.actor, x.event) := by
      simp [Machine.trace, VeriTile.Bench.DeepEP.ReachWrap.fireGroup_history events,
        List.filterMap_map, Occurrence.event?]
    have hre := hR0.1 _ _ atPC
    obtain ⟨pc0, hs0⟩ := pcReach_started hre
    obtain ⟨rb, bb, tb, -, -, -, rfl⟩ := genK27_start_some hs0
    have hact : ∀ x ∈ h :: t', x.actor = genAgent rb bb tb := fun x hx => owned x hx
    refine ⟨hR, fun o ho => ?_, fun y hy hy0 => ?_⟩
    · rcases fireGroup_pending_from events o ho with h0 | ⟨x, hx, hxo, hxe⟩
      · exact hpend o h0
      · by_cases ha : Cta0 N (genAgent rb bb tb)
        · rw [← hxo, hact x hx]; exact ha
        · obtain ⟨rfl, ⟨_, _, _, e⟩⟩ := scan_wait plan env hck hN hC hσ hcount hM hre ha
          rw [List.mem_singleton] at hx
          subst hx
          rw [e] at hxe
          cases hxe
    · have hy' : y ∈ final.trace := hy
      rw [htr, List.mem_append] at hy'
      rcases hy' with hy' | hy'
      · exact hq y hy' hy0
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy'
        have ha : ¬ Cta0 N (genAgent rb bb tb) := by rw [← hact x hx]; exact hy0
        obtain ⟨rfl, e⟩ := scan_wait plan env hck hN hC hσ hcount hM hre ha
        rw [List.mem_singleton] at hx
        subst hx
        exact scanE_quiet e
  | deliver outstanding bound counter ordered disjointSignal access free =>
    rename_i pre post o b old
    have ho : Cta0 N o.owner := hpend o (by rw [outstanding]; simp)
    refine ⟨hR, fun o' ho' => hpend o' (by rw [outstanding]; simp at ho' ⊢; tauto),
      fun y hy hy0 => ?_⟩
    have hy' : y ∈ (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap
        Occurrence.event? := hy
    simp only [List.filterMap_append, List.mem_append] at hy'
    rcases hy' with hy' | hy'
    · exact hq y hy' hy0
    · simp [Occurrence.event?] at hy'
      subst hy'
      exact absurd ho hy0

/-- UNSIGNED, CANDIDATE (round 10). **`K27ScanQuiet` holds for `genK27Launch`**: in every run, a
trace entry whose actor is not a CTA-0 thread neither writes nor waits on a barrier counter, for
every fill plan, under the start's convergence check `K27Check` and the launch shape. This
discharges the round-9 named premise. -/
theorem genK27_scanQuiet (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31) :
    K27ScanQuiet N (genK27Launch plan env σ₀ N C M) := by
  intro σ sched f run
  suffices ∀ s, SQ N (genK27Launch plan env σ₀ N C M) s → ∀ {sched f},
      Run (genK27Launch plan env σ₀ N C M) s sched f → SQ N (genK27Launch plan env σ₀ N C M) f from
    (this _ ⟨runReach_initial _ σ, fun o ho => by simp [Launch.initial] at ho,
      fun y hy => by simp [Launch.initial, Machine.trace] at hy⟩ run).2.2
  intro s hs sched f run
  induction run with
  | nil => exact hs
  | cons st _ ih => exact ih (sq_step plan env hck hN hC hσ hcount hM hs st)

/-- UNSIGNED, CANDIDATE (round 10). **`rosters` of `genK27Launch` with `K27ScanQuiet`
discharged**: `GeneratedK27Clear.genK27_rosters_quiet` with `genK27_scanQuiet`. The premises
left are `K27Check`, the candidate premises `K27Roster` and `K27CounterInit`, and the launch
shape. -/
theorem genK27_rosters_scan (plan : Ops.FillPlan) (env : Dist.Launch Unit) {σ₀ : DistState}
    {N C M : Nat} (hck : K27Check N C M) (hN : 32 * N < int32Limit) (hC : C + 1 < int32Limit)
    (hσ : σ₀.numRanks = N) (hcount : threadsOf N * N < 2 ^ 31) (hM : M < 2 ^ 31)
    (hro : K27Roster N (genK27Launch plan env σ₀ N C M))
    (hinit : K27CounterInit (genK27Launch plan env σ₀ N C M)) :
    ∀ σ sched f, Run (genK27Launch plan env σ₀ N C M)
      ((genK27Launch plan env σ₀ N C M).initial σ) sched f →
      RosterDiscipline (genK27Launch plan env σ₀ N C M) f.trace :=
  genK27_rosters_quiet plan env hck hN hC hσ hcount hM hro hinit
    (genK27_scanQuiet plan env hck hN hC hσ hcount hM)

#axiomsClean k27ScanW_noBad
#axiomsClean k27ScanE_noBad
#axiomsClean cutIn_quiet
#axiomsClean walkL_quiet
#axiomsClean walk_quiet
#axiomsClean next_quiet
#axiomsClean scan_start_walk
#axiomsClean scan_start_next
#axiomsClean scan_reach
#axiomsClean sq_step
#axiomsClean genK27_scanQuiet
#axiomsClean genK27_rosters_scan
#print axioms scan_start_walk
#print axioms scan_reach
#print axioms genK27_scanQuiet
#print axioms genK27_rosters_scan

end VeriTile.Bench.DeepEP.GeneratedK27ScanQuiet
