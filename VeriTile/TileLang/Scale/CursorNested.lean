import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.TileLang.Scale.ThreadLaunch
import VeriTile.TileLang.Scale.SoundAt

/-! UNSIGNED (#2804 F7a/F7b). Communication sites nested in local branches.

`Cursor.localPrefix` refuses a local prefix with a site nested in local control flow,
even on an untaken path. This module adds a separate cursor program that admits such
sites under a branch. It leaves `Cursor` and its theorems unchanged.

The walk runs the local statements of one agent in order. At a branch whose arms hide a
site, it evaluates the condition in the current frame, which the footprint reads, and
continues with the taken arm followed by the statements after the branch. This is the
executor's own branch semantics (`stmtFx`), so the arm runs in the enclosing scope. The
walk stops at the first site that is not nested, and the unchanged `Cursor.cutAfter`
resolves that site. A site nested in a loop or a role is still refused, with its own
message. Per thread, a branch on a grid binder (`if bx == 0`, F7a) and a branch on the
thread index (`if tx < n`, F7b) are the same case: each thread evaluates its own
condition. A CTA-collective site (a barrier or grid synchronization) is admitted only under
CTA-uniform control flow: `threadLaunch` refuses a body that fails the syntactic
`uniformCheck` with `communication site under a thread-divergent branch` (DL-120).

- `program_sound`: every segment has sound footprints.
- `segment_eq`, `next_eq`: where `localPrefix` succeeds, the program is `Cursor.program`.
- `walk_stmts`: a walk that stops before `r` in frame `g` has the sequential meaning of
  the source: running the whole stream equals running `r` from `g`.
- `walk_rest_site`: the walk stops only at a site, and `program_run` resolves it.
- `next_determine`: the next event depends only on the read footprint and local state. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- A footprinted local run that also returns the unexecuted source statements. -/
structure Walk where
  run : Expr.Frame → Except String (Expr.Frame × List Statement)
  reads : Expr.Frame → Set Addr
  writes : Expr.Frame → Set Addr

namespace Walk

/-- The frame part of a walk. -/
def fx (W : Walk) : Fx := ⟨fun f => Prod.fst <$> W.run f, W.reads, W.writes⟩

/-- The frame part is sound, and the returned statements depend only on the read
footprint and the agent-local state. -/
structure Sound (c : Worker) (W : Walk) : Prop where
  fx : W.fx.Sound c
  rest : ∀ f σ, DistState.AgreesOn (W.reads f) f.memory σ →
    DistState.SameLocal c.agent f.memory σ → ∀ g r, W.run f = .ok (g, r) →
      ∃ g', W.run { f with memory := σ } = .ok (g', r)

/-- Stop before `r` once `chk` accepts the frame. -/
def leaf (chk : Expr.Frame → Except String Unit) (r : List Statement) : Walk where
  run f := (fun _ => (f, r)) <$> chk f
  reads := (Fx.cond chk (fun _ => ∅) fun _ => Fx.ok).reads
  writes := (Fx.cond chk (fun _ => ∅) fun _ => Fx.ok).writes

def fail (e : String) : Walk := ⟨fun _ => .error e, fun _ => ∅, fun _ => ∅⟩

/-- Run `A`, then walk on. -/
def seq (A : Fx) (W : Walk) : Walk where
  run f := A.run f >>= W.run
  reads := (Fx.seq A W.fx).reads
  writes := (Fx.seq A W.fx).writes

/-- Compute a value from the frame, reading `G`, then walk on with `k`. -/
def cond {α : Type} (g : Expr.Frame → Except String α) (G : Expr.Frame → Set Addr)
    (k : α → Walk) : Walk where
  run f := g f >>= fun x => (k x).run f
  reads := (Fx.cond g G fun x => (k x).fx).reads
  writes := (Fx.cond g G fun x => (k x).fx).writes

private theorem fx_ext {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B
  cases h₁; cases h₂
  congr
  funext f
  exact hr f

theorem leaf_fx (chk : Expr.Frame → Except String Unit) (r : List Statement) :
    (leaf chk r).fx = Fx.cond chk (fun _ => ∅) fun _ => Fx.ok :=
  fx_ext (fun f => by simp only [fx, leaf, Fx.cond, Fx.ok]; cases chk f <;> rfl) rfl rfl

theorem fail_fx (e : String) : (fail e).fx = Fx.fail e := fx_ext (fun _ => rfl) rfl rfl

theorem seq_fx (A : Fx) (W : Walk) : (seq A W).fx = Fx.seq A W.fx :=
  fx_ext (fun f => by simp only [fx, seq, Fx.seq]; cases A.run f <;> rfl) rfl rfl

theorem cond_fx {α : Type} (g : Expr.Frame → Except String α) (G : Expr.Frame → Set Addr)
    (k : α → Walk) : (cond g G k).fx = Fx.cond g G fun x => (k x).fx :=
  fx_ext (fun f => by simp only [fx, cond, Fx.cond]; cases g f <;> rfl) rfl rfl

/-- A mapped result came from a result. -/
theorem map_ok {α β : Type} {g : α → β} {x : Except String α} {b : β}
    (h : g <$> x = .ok b) : ∃ a, x = .ok a ∧ g a = b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, by cases h; rfl⟩

theorem leaf_sound {c : Worker} {chk : Expr.Frame → Except String Unit}
    (h : ∀ f σ, chk { f with memory := σ } = chk f) (r : List Statement) :
    (leaf chk r).Sound c where
  fx := by
    rw [leaf_fx]
    exact Fx.cond_sound (fun f σ _ => ⟨rfl, h f σ⟩) fun _ _ => Fx.ok_sound c
  rest f σ _ _ g r' hr := by
    obtain ⟨u, hu, hg⟩ := map_ok hr
    have hg' : (f, r) = (g, r') := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    refine ⟨{ f with memory := σ }, ?_⟩
    show (fun _ => ({ f with memory := σ }, r)) <$> chk { f with memory := σ } = _
    rw [h f σ, hu]
    rfl

theorem fail_sound (c : Worker) (e : String) : (fail e).Sound c where
  fx := by rw [fail_fx]; exact Fx.fail_sound c e
  rest _ _ _ _ _ _ hr := by cases hr

theorem seq_sound {c : Worker} {A : Fx} {W : Walk} (hA : A.Sound c) (hW : W.Sound c) :
    (seq A W).Sound c where
  fx := by rw [seq_fx]; exact Fx.seq_sound hA hW.fx
  rest f σ hag hsl g r hr := by
    obtain ⟨g₁, hg₁, hr⟩ := Expr.bind_ok hr
    obtain ⟨-, hwa, hruna⟩ := hA.determine f σ (fun p hp => hag p (Or.inl hp)) hsl
    obtain ⟨τ₁, hτ₁, hw₁, hsl₁⟩ := hruna g₁ hg₁
    have hag₂ : DistState.AgreesOn (W.reads g₁) g₁.memory τ₁ := by
      intro p hp
      by_cases hpw : p ∈ A.writes f
      · exact hw₁ p hpw
      · have e1 := hA.frame f g₁ hg₁ p hpw
        have e2 := hA.frame { f with memory := σ } { g₁ with memory := τ₁ } hτ₁ p
          (by rw [hwa]; exact hpw)
        simp only at e2
        rw [e1, e2]
        exact hag p (Or.inr (by simp only [hg₁]; exact hp))
    obtain ⟨g', hg'⟩ := hW.rest g₁ τ₁ hag₂ hsl₁ g r hr
    exact ⟨g', by simp only [seq, hτ₁, bind, Except.bind]; exact hg'⟩

theorem cond_sound {c : Worker} {α : Type} {g : Expr.Frame → Except String α}
    {G : Expr.Frame → Set Addr} {k : α → Walk}
    (hg : ∀ f σ, DistState.AgreesOn (G f) f.memory σ →
      G { f with memory := σ } = G f ∧ g { f with memory := σ } = g f)
    (hk : ∀ x, (k x).Sound c) : (cond g G k).Sound c where
  fx := by rw [cond_fx]; exact Fx.cond_sound hg fun x _ => (hk x).fx
  rest f σ hag hsl h r hr := by
    obtain ⟨x, hx, hr⟩ := Expr.bind_ok hr
    obtain ⟨-, hgσ⟩ := hg f σ fun p hp => hag p (Or.inl hp)
    obtain ⟨h', hh'⟩ := (hk x).rest f σ
      (fun p hp => hag p (Or.inr (by simp only [hx]; exact hp))) hsl h r hr
    exact ⟨h', by simp only [cond, hgσ, hx, bind, Except.bind]; exact hh'⟩

end Walk

namespace Nested

/-- The refusal for a site the walk cannot reach: one inside a loop or a role. -/
def loopRefusal : String := "nested communication site inside a local loop or role"

section
variable (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)

/-- A statement other than a branch: a site stops the walk, a hidden site is refused,
and anything else runs in the segment. The library defaults to `libraryAt` (F15, #2804). -/
noncomputable def plain (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Cursor.site signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (Cursor.site signals) s then .fail loopRefusal
  else .seq (stmtFx ctx s lib) K

mutual
/-- Walk one statement followed by `after`; `K` walks `after`. A branch that hides a
site is spliced: the walk continues with the selected arm, then `after`. -/
noncomputable def walkS : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if Cursor.site signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if Macro.anyNestedList (Cursor.site signals) yes ||
        Macro.anyNestedList (Cursor.site signals) no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkL yes after K lib
        | .boolean Bool.false => walkL no after K lib
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plain ctx signals chk s after K lib

/-- Walk `l` followed by `after`; `K` walks `after`. -/
noncomputable def walkL : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib => walkS s (ss ++ after) (walkL ss after K lib) lib
end

/-- A spliced branch continues with the arm its condition selects. -/
theorem walkS_branch {c : Value} {yes no after : List Statement} {K : Walk}
    (hs : Cursor.site signals (.branch c yes no) = Bool.false)
    (hn : (Macro.anyNestedList (Cursor.site signals) yes ||
      Macro.anyNestedList (Cursor.site signals) no) = Bool.true) (f : Expr.Frame) :
    (walkS ctx signals chk (.branch c yes no) after K).run f = (do
      let .boolean b ← Expr.eval f c | throw "expected a boolean condition"
      (walkL ctx signals chk (if b then yes else no) after K).run f) := by
  rw [walkS, if_neg (by rw [hs]; decide), if_pos hn]
  simp only [Walk.cond]
  cases Expr.eval f c with
  | error => rfl
  | ok v =>
    cases v with
    | boolean b => cases b <;> rfl
    | _ => rfl

/-- UNSIGNED (F15, #2804). `walkS_branch` for the library `lib`. -/
theorem walkS_branch_lib {c : Value} {yes no after : List Statement} {K : Walk}
    (lib : Ops.Library) (hs : Cursor.site signals (.branch c yes no) = Bool.false)
    (hn : (Macro.anyNestedList (Cursor.site signals) yes ||
      Macro.anyNestedList (Cursor.site signals) no) = Bool.true) (f : Expr.Frame) :
    (walkS ctx signals chk (.branch c yes no) after K lib).run f = (do
      let .boolean b ← Expr.eval f c | throw "expected a boolean condition"
      (walkL ctx signals chk (if b then yes else no) after K lib).run f) := by
  rw [walkS, if_neg (by rw [hs]; decide), if_pos hn]
  simp only [Walk.cond]
  cases Expr.eval f c with
  | error => rfl
  | ok v =>
    cases v with
    | boolean b => cases b <;> rfl
    | _ => rfl

/-- One induction for every walk property: `P W l` says that `W` walks `l`. -/
theorem walkL_rec (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.site signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkL ctx signals chk (if b then yes else no) after K) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkL ctx signals chk (if b then yes else no) after K)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkL ctx signals chk l after K) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkL ctx signals chk ss after K) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkS ctx signals chk s (ss ++ after) (walkL ctx signals chk ss after K))
      (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkS]
      split
      · exact leaf _ _ (by assumption)
      split
      · refine branch c yes no _ _ _ (fun b => by cases b <;> rfl)
          (fun v hv => ?_) (fun b => ?_)
        · cases v with
          | boolean b => exact absurd rfl (hv b)
          | _ => rfl
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
      · exact step _ _ _ hss
    all_goals
      simp only [walkS, plain]
      split
      · exact leaf _ _ (by assumption)
      split
      · exact fail _ _
      · exact step _ _ _ hss

end

/-- The cursor that resumes at `r`. Its pending result has been written back. -/
def resume (p : Cursor) (r : List Statement) : Cursor := { p with todo := r, pending := none }

/-- Resolving a cut reads no memory. -/
theorem cutAfter_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfter ctx layout { f with memory := σ } = p.cutAfter ctx layout f := rfl

/-- A stop succeeds only if the unchanged resolver accepts its site, so a refused site
fails the segment instead of finishing. -/
noncomputable def check (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfter ctx layout f

/-- The cursor's own segment, with its unexecuted statements, when no site is nested. -/
noncomputable def flat (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.rest) <$> (p.checkedEffect ctx layout lib).run f,
    (p.checkedEffect ctx layout lib).reads, (p.checkedEffect ctx layout lib).writes⟩

/-- The walk of a cursor: the pending write-back, then the source statements. A prefix
without a nested site keeps the cursor's own segment. The library defaults to `libraryAt`
(F15, #2804). -/
noncomputable def walk (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) []) lib)
  else flat ctx layout p lib

/-- One program per agent. A blocked PC never finishes. The library defaults to `libraryAt`
(F15, #2804). -/
noncomputable def program (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish

/-! ## Soundness -/

private theorem flat_fx (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) : (flat ctx layout p).fx = p.checkedEffect ctx layout :=
  Walk.fx_ext (fun f => by
    simp only [Walk.fx, flat]
    cases (p.checkedEffect ctx layout).run f <;> rfl) rfl rfl

private theorem walk_nested {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true) :
    walk ctx layout p = .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) [])) := by
  unfold walk
  exact if_pos h

private theorem walk_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walk ctx layout p = flat ctx layout p := by
  unfold walk
  exact if_neg (by rw [h]; decide)

private theorem check_memory (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    check ctx layout p r { f with memory := σ } = check ctx layout p r f := rfl

/-- A successful checked segment is a successful local prefix whose cut resolves. -/
private theorem checked_ok {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} (h : (p.checkedEffect ctx layout).run f = .ok g) :
    (p.effect ctx).run f = .ok g ∧ ∃ e, p.cutAfter ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

theorem walk_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walk ctx layout p).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb]
    have hs := p.checkedEffect_sound ha layout
    refine ⟨by rw [flat_fx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$> (p.checkedEffect ctx layout).run { f with memory := σ } = _
    rw [hτ]
    rfl
  · rw [walk_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkL_rec ctx p.signals (check ctx layout p) (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (check_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound ctx (contractsSound ctx) ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (check_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem program_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (walk_sound ha layout p).fx.segment _ (hs p rfl)

/-! ## Soundness for a library argument (F15, #2804) -/

/-- UNSIGNED (F15). `walkL_rec` for the library `lib`. -/
theorem walkL_rec_lib (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.site signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkL ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkL ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkL ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkL ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkS ctx signals chk s (ss ++ after) (walkL ctx signals chk ss after K lib) lib)
      (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkS]
      split
      · exact leaf _ _ (by assumption)
      split
      · refine branch c yes no _ _ _ (fun b => by cases b <;> rfl)
          (fun v hv => ?_) (fun b => ?_)
        · cases v with
          | boolean b => exact absurd rfl (hv b)
          | _ => rfl
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
      · exact step _ _ _ hss
    all_goals
      simp only [walkS, plain]
      split
      · exact leaf _ _ (by assumption)
      split
      · exact fail _ _
      · exact step _ _ _ hss

private theorem flat_fx_lib (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flat ctx layout p lib).fx = p.checkedEffect ctx layout lib :=
  Walk.fx_ext (fun f => by
    simp only [Walk.fx, flat]
    cases (p.checkedEffect ctx layout lib).run f <;> rfl) rfl rfl

private theorem walk_nested_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true) :
    walk ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (check ctx layout p) p.todo [] (.leaf (check ctx layout p []) [])
        lib) := by
  unfold walk
  exact if_pos h

private theorem walk_flat_lib {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walk ctx layout p lib = flat ctx layout p lib := by
  unfold walk
  exact if_neg (by rw [h]; decide)

/-- UNSIGNED (F15, #2804). `walk_sound` for a library whose contracts are sound. -/
theorem walk_sound_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walk ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat_lib lib hb]
    have hs := p.checkedEffect_sound_lib hk ha layout
    refine ⟨by rw [flat_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$> (p.checkedEffect ctx layout lib).run { f with memory := σ } = _
    rw [hτ]
    rfl
  · rw [walk_nested_lib lib hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkL_rec_lib ctx p.signals (check ctx layout p) lib (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (check_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (check_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

/-- UNSIGNED (F15, #2804). `program_sound` for a library whose contracts are sound. -/
theorem program_sound_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (walk_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

/-! ## Agreement with `Cursor.program` -/

private theorem resume_rest (p : Cursor) : (resume p p.rest).rest = p.rest := by
  cases h : p.rest with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])

private theorem resume_cut (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) :
    (resume p p.rest).cutAfter ctx layout f = p.cutAfter ctx layout f := by
  unfold Cursor.cutAfter
  rw [resume_rest]
  rfl

/-- Where the local prefix hides no site, the segment is the one of `Cursor.program`. -/
theorem segment_eq (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    (program ctx layout).segment (.ok p) = (Cursor.program ctx layout).segment (.ok p) := by
  show (walk ctx layout p).fx.segment ctx (p.frame (.single default)) =
    (p.checkedEffect ctx layout).segment ctx (p.frame (.single default))
  rw [walk_flat h, flat_fx]

/-- Where the local prefix hides no site, the next event is the one of `Cursor.program`. -/
theorem next_eq (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false)
    (σ : DistState) :
    (program ctx layout).next (.ok p) σ = (Cursor.program ctx layout).next (.ok p) σ := by
  have hw : (walk ctx layout p).run (p.frame σ) = (·, p.rest) <$>
      (do let f ← p.after ctx σ; let _ ← p.cutAfter ctx layout f; pure f) := by
    rw [walk_flat h]
    exact congrArg (fun x => (·, p.rest) <$> x) (Cursor.checked_run ctx p layout σ)
  show ((walk ctx layout p).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
    (p.after ctx σ >>= p.cutAfter ctx layout).toOption.getD .finish
  rw [hw]
  cases hf : p.after ctx σ with
  | error => rfl
  | ok f =>
    show ((·, p.rest) <$> (p.cutAfter ctx layout f >>= fun _ => pure f) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
      (p.cutAfter ctx layout f).toOption.getD .finish
    cases hc : p.cutAfter ctx layout f with
    | error => rfl
    | ok e =>
      show ((resume p p.rest).cutAfter ctx layout f).toOption.getD .finish = _
      rw [resume_cut, hc]

/-! ## Meaning of a walk -/

private theorem stmtsFx_append (ctx : Worker) (l m : List Statement) (f : Expr.Frame) :
    (stmtsFx ctx (l ++ m)).run f = (stmtsFx ctx l).run f >>= (stmtsFx ctx m).run := by
  induction l generalizing f with
  | nil => rfl
  | cons s l ih =>
    show (stmtFx ctx s).run f >>= (stmtsFx ctx (l ++ m)).run =
      ((stmtFx ctx s).run f >>= (stmtsFx ctx l).run) >>= (stmtsFx ctx m).run
    cases (stmtFx ctx s).run f with
    | error => rfl
    | ok g => exact ih g

/-- The leaf of a walk returns its frame and its statements. -/
private theorem leaf_ok {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

/-- A spliced branch has only boolean continuations. -/
private theorem cond_ok {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'
    exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h
    cases h

/-- A walk that stops before `r` in frame `g` has the sequential meaning of the source:
the footprinted executor's run of the whole stream is its run of `r` from `g`. -/
theorem walk_stmts {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (hp : p.pending = none) {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, r)) :
    (stmtsFx ctx p.todo).run f = (stmtsFx ctx r).run g := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
    subst h2
    obtain ⟨hx, -⟩ := checked_ok hrun
    have he : p.effect ctx = Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx p.code) := by
      simp [Cursor.effect, Cursor.localPrefix, hb]
    rw [he, hp] at hx
    have hx' : (stmtsFx ctx p.code).run f = .ok g₀ := hx
    rw [Cursor.todo_split, stmtsFx_append, hx', h1]
    rfl
  · rw [walk_nested hb] at h
    have key := walkL_rec ctx p.signals (check ctx layout p)
      (fun W l => ∀ f g r, W.run f = .ok (g, r) → (stmtsFx ctx l).run f = (stmtsFx ctx r).run g)
      (fun s after _ f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
      (fun _ _ _ _ _ h => by cases h)
      (fun s after K hK f g r h => by
        obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
        show (stmtFx ctx s).run f >>= (stmtsFx ctx after).run = _
        rw [hg₁]
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, hv₁, h⟩ := cond_ok hv h
        rw [hb] at h
        rw [← hP b f g r h, stmtsFx_append]
        show (stmtFx ctx (.branch c yes no)).run f >>= (stmtsFx ctx after).run = _
        simp only [stmtFx, Fx.cond, hv₁, bind, Except.bind]
        cases b <;> rfl)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
    obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
    rw [hp] at hg₁
    have hf : g₁ = f := by cases hg₁; rfl
    rw [hf] at h
    simpa only [List.append_nil] using key f g r h

/-- In a CTA context the same holds for the executor `execStmts`. -/
theorem walk_exec {ctx : Context} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (hp : p.pending = none) {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, r)) :
    execStmts ctx f p.todo = execStmts ctx g r := by
  rw [← stmtsFx_run, ← stmtsFx_run]
  exact walk_stmts hp h

/-- A walk stops only before a site whose cut resolves, or at the end of the stream with
a resolved finish. -/
theorem walk_cut {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfter ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checked_ok hrun
    exact ⟨⟨e, by rw [resume_cut]; exact he⟩, fun s ss h => Cursor.rest_head h⟩
  · rw [walk_nested hb] at h
    have key := walkL_rec ctx p.signals (check ctx layout p)
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfter ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok hv h
        rw [hb] at h
        exact hP b f g r h)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

/-- A walk stops only before a site, or at the end of the stream. -/
theorem walk_rest_site {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement}
    (h : (walk ctx layout p).run f = .ok (g, s :: ss)) : Cursor.site p.signals s = Bool.true :=
  (walk_cut h).2 s ss rfl

/-! ## The next event -/

/-- The only executable next event is the cut resolved after the walk, in the frame and
before the statements that the walk returned. -/
theorem program_run {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((program ctx layout).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walk ctx layout p).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      (resume p r).cutAfter ctx layout f = .ok ((program ctx layout).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walk ctx layout p).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walk ctx layout p).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walk_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walk ctx layout p).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfter ctx layout f).toOption.getD .finish)
      rw [he]
      rfl

/-- In states that agree on the read footprint and give the agent the same local state,
a successful walk returns the same statements and the next event is the same. -/
theorem next_determine {ctx : Worker} (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walk ctx layout p).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walk ctx layout p).run (p.frame σ) = .ok (f, r)) :
    (program ctx layout).next (.ok p) τ = (program ctx layout).next (.ok p) σ := by
  have hs := walk_sound ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walk ctx layout p).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walk ctx layout p).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walk ctx layout p).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
    ((walk ctx layout p).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  rfl

/-! ## The meaning of a walk and the next event, for a library argument (F15, #2804) -/

private theorem stmtsFx_append_lib (ctx : Worker) (lib : Ops.Library) (l m : List Statement)
    (f : Expr.Frame) :
    (stmtsFx ctx (l ++ m) lib).run f = (stmtsFx ctx l lib).run f >>= (stmtsFx ctx m lib).run := by
  induction l generalizing f with
  | nil => rfl
  | cons s l ih =>
    show (stmtFx ctx s lib).run f >>= (stmtsFx ctx (l ++ m) lib).run =
      ((stmtFx ctx s lib).run f >>= (stmtsFx ctx l lib).run) >>= (stmtsFx ctx m lib).run
    cases (stmtFx ctx s lib).run f with
    | error => rfl
    | ok g => exact ih g

private theorem checked_ok_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} (h : (p.checkedEffect ctx layout lib).run f = .ok g) :
    (p.effect ctx lib).run f = .ok g ∧ ∃ e, p.cutAfter ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

/-- UNSIGNED (F15, #2804). `walk_stmts` for the library `lib`. -/
theorem walk_stmts_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} (hp : p.pending = none) {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p lib).run f = .ok (g, r)) :
    (stmtsFx ctx p.todo lib).run f = (stmtsFx ctx r lib).run g := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat_lib lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
    subst h2
    obtain ⟨hx, -⟩ := checked_ok_lib hrun
    have he : p.effect ctx lib =
        Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx p.code lib) := by
      simp [Cursor.effect, Cursor.localPrefix, hb]
    rw [he, hp] at hx
    have hx' : (stmtsFx ctx p.code lib).run f = .ok g₀ := hx
    rw [Cursor.todo_split, stmtsFx_append_lib, hx', h1]
    rfl
  · rw [walk_nested_lib lib hb] at h
    have key := walkL_rec_lib ctx p.signals (check ctx layout p) lib
      (fun W l => ∀ f g r, W.run f = .ok (g, r) →
        (stmtsFx ctx l lib).run f = (stmtsFx ctx r lib).run g)
      (fun s after _ f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
      (fun _ _ _ _ _ h => by cases h)
      (fun s after K hK f g r h => by
        obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
        show (stmtFx ctx s lib).run f >>= (stmtsFx ctx after lib).run = _
        rw [hg₁]
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, hv₁, h⟩ := cond_ok hv h
        rw [hb] at h
        rw [← hP b f g r h, stmtsFx_append_lib]
        show (stmtFx ctx (.branch c yes no) lib).run f >>= (stmtsFx ctx after lib).run = _
        simp only [stmtFx, Fx.cond, hv₁, bind, Except.bind]
        cases b <;> rfl)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨-, rfl, rfl⟩ := leaf_ok h
        rfl)
    obtain ⟨g₁, hg₁, h⟩ := Expr.bind_ok h
    rw [hp] at hg₁
    have hf : g₁ = f := by cases hg₁; rfl
    rw [hf] at h
    simpa only [List.append_nil] using key f g r h

/-- UNSIGNED (F15, #2804). `walk_cut` for the library `lib`. -/
theorem walk_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walk ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfter ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walk_flat_lib lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checked_ok_lib hrun
    exact ⟨⟨e, by rw [resume_cut]; exact he⟩, fun s ss h => Cursor.rest_head h⟩
  · rw [walk_nested_lib lib hb] at h
    have key := walkL_rec_lib ctx p.signals (check ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfter ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok hv h
        rw [hb] at h
        exact hP b f g r h)
      p.todo [] (.leaf (check ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

/-- UNSIGNED (F15, #2804). `walk_rest_site` for the library `lib`. -/
theorem walk_rest_site_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement}
    (h : (walk ctx layout p lib).run f = .ok (g, s :: ss)) : Cursor.site p.signals s = Bool.true :=
  (walk_cut_lib h).2 s ss rfl

/-- UNSIGNED (F15, #2804). `program_run` for the library `lib`. -/
theorem program_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((program ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walk ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
      (resume p r).cutAfter ctx layout f = .ok ((program ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walk ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walk ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walk_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfter ctx layout f).toOption.getD .finish)
      rw [he]
      rfl

/-- UNSIGNED (F15, #2804). `next_determine` for the library `lib`. -/
theorem next_determine_lib {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walk ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walk ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (program ctx layout lib).next (.ok p) τ = (program ctx layout lib).next (.ok p) σ := by
  have hs := walk_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walk ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walk ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walk ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
    ((walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  rfl

/-! ## CTA uniformity of collective sites (DL-120) -/

/-- The refusal for a CTA-collective site under control flow that may differ between the
threads of a CTA. -/
def divergentRefusal : String := "communication site under a thread-divergent branch"

/-- A CTA-wide collective site: plain `T.sync_threads()` and the grid barriers. A named
barrier `T.sync_threads(id, n)` and a warp barrier synchronise only their group, so they are
not checked here; a cut arm for them needs uniformity within its group. -/
def collective : Statement → Bool
  | .invoke `T.sync_threads [] => Bool.true
  | .invoke n _ => [`T.barrier_blocks, `T.sync_blocks].contains n
  | _ => Bool.false

/-- Calls whose result depends only on their arguments, plus CTA-uniform rank/world-size queries
(`T.get_rank`, `T.get_num_ranks`; #2774 Q6). Thread-varying queries such as `T.get_thread_binding`
are excluded. -/
def pureCalls : List Name :=
  [`T.min, `T.max, `T.ceildiv, `T.truncdiv, `T.if_then_else, `T.get_rank, `T.get_num_ranks]

mutual
/-- A value is uniform over a CTA if it reads no memory, calls only `pureCalls` and names
only uniform names. -/
def uniformV (u : List Name) : Value → Bool
  | .ident n => u.contains n
  | .integer _ | .decimal _ | .string _ | .boolean _ => Bool.true
  | .tuple xs | .list xs => uniformVs u xs
  | .neg x | .not x => uniformV u x
  | .binary _ x y => uniformV u x && uniformV u y
  | .conditional a b c => uniformV u a && uniformV u b && uniformV u c
  | .call c args => pureCalls.contains c && uniformAs u args
  | _ => Bool.false
def uniformVs (u : List Name) : List Value → Bool
  | [] => Bool.true
  | x :: xs => uniformV u x && uniformVs u xs
def uniformAs (u : List Name) : List Argument → Bool
  | [] => Bool.true
  | .pos v :: as | .keyword _ v :: as => uniformV u v && uniformAs u as
end

/-- `T.get_rank()` is CTA-uniform (#2774 Q6). -/
theorem uniformV_get_rank (u : List Name) : uniformV u (.call `T.get_rank []) = Bool.true := rfl

/-- `T.get_num_ranks()` is CTA-uniform (#2774 Q6). -/
theorem uniformV_get_num_ranks (u : List Name) :
    uniformV u (.call `T.get_num_ranks []) = Bool.true := rfl

/-- `T.get_thread_binding` is never CTA-uniform (#2774 Q6). -/
theorem uniformV_get_thread_binding (u : List Name) (args : List Argument) :
    uniformV u (.call `T.get_thread_binding args) = Bool.false := rfl

private def drop (u ns : List Name) : List Name := u.filter fun n => !ns.contains n

mutual
/-- Check one statement in a context that is CTA-uniform when `uni` holds, with uniform
names `u`, and return the uniform names after it. A name assigned in a divergent context or
from a non-uniform value is not uniform. A loop or role forgets every name its body writes. -/
def checkS (u : List Name) (uni : Bool) : Statement → Except String (List Name)
  | s@(.invoke ..) => if collective s && !uni then .error divergentRefusal else .ok u
  | .assign (.variable n) v => .ok (if uni && uniformV u v then n :: u else drop u [n])
  | .assign (.unpack ns) v => .ok (if uni && uniformV u v then ns ++ u else drop u ns)
  | .update (.variable n) _ v => .ok (if uni && uniformV u v then u else drop u [n])
  | .annotate n _ _ => .ok (drop u [n])
  | .branch c yes no => do
    let a ← checkL u (uni && uniformV u c) yes
    let b ← checkL u (uni && uniformV u c) no
    return a.filter b.contains
  | .loop bs _ args body => do
    let w := bs ++ Params.writtenList body
    let _ ← checkL ((if uniformAs (drop u w) args then bs else []) ++ drop u w)
      (uni && uniformAs (drop u w) args) body
    return drop u w
  | .whileLoop c body => do
    let w := Params.writtenList body
    let _ ← checkL (drop u w) (uni && uniformV (drop u w) c) body
    return drop u w
  | .role _ body => do
    let w := Params.writtenList body
    let _ ← checkL (drop u w) Bool.false body
    return drop u w
  | _ => .ok u
def checkL (u : List Name) (uni : Bool) : List Statement → Except String (List Name)
  | [] => .ok u
  | s :: ss => do checkL (← checkS u uni s) uni ss
end

/-- The static check of a kernel body, before thread lowering. Names the body never writes
(grid binders, parameters, launch constants) start uniform; the thread binding and every
name derived from it or from memory do not. -/
def uniformCheck (body : List Statement) : Except String Unit := do
  let _ ← checkL (drop (Macro.stmtsRefs body) (Params.writtenList body)) Bool.true body

/-! ## Thread launch -/

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- `Scale.threadLaunch` with the nested-site program. A body that fails `uniformCheck`
gives every participant a refused start; otherwise the start states are unchanged. Each
thread's library defaults to `libraryAt` (F15, #2804). -/
noncomputable def threadLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Scale.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then program a.worker a.signalRegion (lib a)
        else blocked actor
      | none => blocked actor
    start := fun actor => match uniformCheck body with
      | .ok _ => (Scale.threadLaunch env σ threads body signals floats).start actor
      | .error e => (threads actor).map fun _ => .error e }

theorem threadLaunch_start {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : uniformCheck body = .ok ()) :
    (threadLaunch env σ threads body signals floats).start =
      (Scale.threadLaunch env σ threads body signals floats).start := by
  funext actor
  simp only [threadLaunch, h]

/-- A divergent collective site refuses the launch: no participant starts. -/
theorem threadLaunch_refused {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : uniformCheck body = .error e) (actor : Agent) :
    (threadLaunch env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp only [threadLaunch, h]

theorem threadLaunch_sound {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunch env σ threads body signals floats).program a.threadAgent).segment pc).FootprintSound := by
  simp only [threadLaunch, h, if_true]
  exact program_sound ha a.signalRegion pc hs

/-- UNSIGNED (F15, #2804). `threadLaunch_sound` for a per-thread library `lib` whose contracts
are sound for the thread. -/
theorem threadLaunch_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    (ha : AllocsScoped a.worker) (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunch env σ threads body signals floats lib).program a.threadAgent).segment
      pc).FootprintSound := by
  simp only [threadLaunch, h, if_true]
  exact program_sound_lib hk ha a.signalRegion pc hs

/-- UNSIGNED (F15, #2804). The `footprints` field of `SoundLaunch` for every actor of the launch,
for a per-thread library whose contracts are sound, at cursors whose names are scoped. A blocked
actor has the empty segment. No allocation premise is needed: a thread sees its own allocations. -/
theorem threadLaunch_footprints_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunch env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunch]
  cases h : threads actor with
  | none => constructor <;> simp [blocked]
  | some a =>
    simp only
    split
    · rename_i he
      subst he
      exact program_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blocked]

end Nested
end VeriTile.TileLang.Scale
