import VeriTile.TileLang.Scale.Cursor

/-! UNSIGNED (#2596). Step 2.6 of the 2.0 b note: the four metatheorems of the TileScale
cursor of step 2.4, the counterparts of `Cursor.prepare_frame`, `prepare_workRuns`,
`prepare_validWork` and `prepare_readFree` of the TritonDist cursor.

Every statement quantifies over all contexts, cursors, statements and states. They use the
step 2.4 interface: `next` (segment, then the unevaluated site), `guardCut` and `atomCut`.
The statements take a CTA `Context`, coerced to a `Worker` without a thread, so a segment
has no pending thread result; thread workers are not covered. Restating the four results for
the step 2.5 instance `Cursor.program` (`cutAfter`, `checkedEffect`) is a follow-up.

- **Frame** (`next_frame`): a step changes no cell outside its write footprint, and in a
  state that agrees on the read footprint and the local state it computes the same
  footprints, the same post-segment frame up to the written cells, and the same cut.
- **WorkRuns** (`next_workRuns`, `guardCut_branch_workRuns`, `guardCut_while_unfold`,
  `atomCut_workRuns`): the segment runs the source prefix with `execStmts`, the cut is the
  next source statement, and each cut continuation is the sequential meaning of its site.
- **ValidWork** (`guardCut_validWork`, `atomCut_validWork`, `next_validWork`): every
  emitted group has one member, issued by the given agent, accessing only the resolved
  word, and its continuation accepts only a single result; continuations keep the
  declared signals and lexical bindings.
- **ReadFree** (`next_readFree`, `guardCut_readFree`, `atomCut_readFree`): if no local
  statement of the cursor reads memory, its segment has an empty read footprint, its step
  depends only on the agent-local state, and every continuation is again read-free. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

/-! ## Shared facts -/

/-- A cursor started from a frame shows that frame's lexical part over any memory. -/
theorem frame_start (f : Expr.Frame) (code : List Statement) (signals : List Name)
    (σ : DistState) : (start f code signals).frame σ = { f with memory := σ } := rfl

/-- The source statements of a cursor are its local prefix followed by the rest. -/
theorem todo_split (p : Cursor) : p.todo = p.code ++ p.rest :=
  (List.takeWhile_append_dropWhile ..).symm

/-- No statement of the local prefix is a communication site. -/
private theorem takeWhile_mem {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α}, s ∈ l.takeWhile P → P s = Bool.true
  | [], _, h => by simp at h
  | x :: xs, s, h => by
    by_cases hx : P x
    · rw [List.takeWhile_cons_of_pos hx] at h
      rcases List.mem_cons.mp h with rfl | h
      · exact hx
      · exact takeWhile_mem h
    · rw [List.takeWhile_cons_of_neg hx] at h
      simp at h

theorem code_local (p : Cursor) : ∀ s ∈ p.code, site p.signals s = Bool.false := by
  intro s hs
  have := takeWhile_mem (P := fun s => !site p.signals s) hs
  simpa using this

private theorem dropWhile_head {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

/-- The first statement after the local prefix is a communication site. -/
theorem rest_head {p : Cursor} {s : Statement} {ss : List Statement} (h : p.rest = s :: ss) :
    site p.signals s = Bool.true := by
  have := dropWhile_head (P := fun s => !site p.signals s) h
  simpa using this

/-- The cursor effect: a refused nested site, or the pending writeback and then the prefix. -/
private theorem effect_eq (ctx : Worker) (p : Cursor) : p.effect ctx =
    if Macro.anyNestedList (site p.signals) p.code then
      Fx.fail "nested communication site inside local control flow"
    else Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx p.code) := by
  unfold effect localPrefix
  by_cases h : Macro.anyNestedList (site p.signals) p.code = Bool.true <;> simp [h]

/-- A CTA has no thread-private result cell to write back. -/
private theorem writeback_cta (ctx : Context) (w : Option LocalWord) :
    LocalWord.writeback ctx w = match w with
      | none => Fx.ok
      | some _ => Fx.fail "atomic result needs a thread" := by
  cases w <;> rfl

/-- In a CTA context a successful segment is the executor's run of the local prefix. -/
theorem after_cta {ctx : Context} {p : Cursor} {σ : DistState} {f : Expr.Frame}
    (h : p.after ctx σ = .ok f) : execStmts ctx (p.frame σ) p.code = .ok f := by
  unfold after at h
  rw [effect_eq] at h
  split at h
  · simp [Fx.fail] at h
  · rw [writeback_cta] at h
    cases hw : p.pending with
    | none =>
      simp only [hw, Fx.seq, Fx.ok, bind, Except.bind] at h
      rwa [stmtsFx_run] at h
    | some _ => simp [hw, Fx.seq, Fx.fail, bind, Except.bind] at h

/-- A successful step is the post-segment frame and the split of `rest`. -/
theorem next_ok {ctx : Context} {p : Cursor} {σ : DistState} {r : Option (Statement × Cursor)}
    (h : p.next ctx σ = .ok r) :
    ∃ f, p.after ctx σ = .ok f ∧
      r = (match p.rest with | [] => none | s :: ss => some (s, start f ss p.signals)) := by
  unfold next at h
  cases hf : p.after ctx σ with
  | error e => simp [hf, bind, Except.bind] at h
  | ok f =>
    refine ⟨f, rfl, ?_⟩
    simp only [hf, bind, Except.bind] at h
    cases hr : p.rest with
    | nil => simp only [hr, pure, Except.pure, Except.ok.injEq] at h; exact h.symm
    | cons s ss => simp only [hr, pure, Except.pure, Except.ok.injEq] at h; exact h.symm

/-- The continuations of an emitted group, or none after `finish`. -/
def Conts {α : Type} (P : α → Prop) : Next (Except String α) → Prop
  | .finish => True
  | .emitGroup _ _ k => ∀ vs x, k vs = .ok x → P x

/-! ### The two cut constructors -/

open private result from VeriTile.TileLang.Scale.CursorEvent
open private parseScope access from VeriTile.TileLang.Scale.Mem

private theorem result_single {α : Type} {g : VeriTile.Triton.MemCell → Except String α} :
    ∀ {vs : List (Option VeriTile.Triton.MemCell)} {x : α}, result g vs = .ok x →
      ∃ cell, vs = [some cell] ∧ g cell = .ok x
  | [some cell], _, h => ⟨cell, rfl, h⟩
  | [], _, h => by cases h
  | none :: _, _, h => by cases h
  | some _ :: _ :: _, _, h => by cases h

private theorem result_error {α : Type} (g : VeriTile.Triton.MemCell → Except String α) :
    ∀ vs, (∀ c, vs ≠ [some c]) → ∃ msg, result g vs = .error msg
  | [some c], h => absurd rfl (h c)
  | [], _ => ⟨_, rfl⟩
  | none :: _, _ => ⟨_, rfl⟩
  | some _ :: _ :: _, _ => ⟨_, rfl⟩

/-- The atomic row of the TileScale pin updates exactly the one cell it is given. -/
private theorem lower_atomAdd {a : Agent} {p dst : Addr} {scope sem : String} {mode : Dist.Mode}
    (h : Mem.lower .tileScale71e7145 .atomAdd scope sem
      { issuer := a, cells := [p], src := [], dst := [], word := p } =
        some (.lanes [[.access .update dst mode]])) : dst = p := by
  unfold Mem.lower at h
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨sc, -, ⟨row, cuda⟩, hacc, h⟩ := h
  have hrc : ∃ order, row = Primitive.Rows.TileScale.atom_add ∧ cuda = .atomic sc order := by
    unfold access at hacc
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def] at hacc
    obtain ⟨-, -, hm⟩ := hacc
    split at hm <;> first | (cases hm; exact ⟨_, rfl, rfl⟩) | cases hm
  obtain ⟨order, rfl, rfl⟩ := hrc
  have : (Primitive.Rows.TileScale.atom_add).instantiate
      { issuer := a, cells := [p], src := [], dst := [], word := p, cuda := .atomic sc order } =
        some (.lanes [[.access .update p (.atomic sc order)]]) := rfl
  rw [this] at h
  simp only [Option.some.injEq, Primitive.Instance.lanes.injEq, List.cons.injEq,
    Event.access.injEq, and_true] at h
  exact h.2.1.symm

/-- `CursorEvent.atomAdd` emits one update of `p` by `a`; its continuation needs exactly one
result, and succeeds only through `k`. -/
theorem atomAdd_shape {α : Type} {a : Agent} {p : Addr} {scope sem : String}
    {delta : BitVec 32} {k : BitVec 32 → Except String α} {n : Next (Except String α)}
    (h : CursorEvent.atomAdd a p scope sem delta k = some n) :
    ∃ m kg, n = .emitGroup ⟨a, .access .update p m, .update (CursorEvent.addWord delta)⟩ [] kg ∧
      (∀ vs x, kg vs = .ok x → ∃ w, k w = .ok x) ∧
      ∀ vs, (∀ c, vs ≠ [some c]) → ∃ msg, kg vs = .error msg := by
  unfold CursorEvent.atomAdd at h
  split at h
  · rename_i dst mode hl
    obtain rfl := lower_atomAdd hl
    simp only [pure, Option.some.injEq] at h
    subst h
    refine ⟨mode, _, rfl, fun vs x hx => ?_, result_error _⟩
    obtain ⟨cell, -, hx⟩ := result_single hx
    simp only [bind, Except.bind] at hx
    split at hx
    · split at hx
      · exact ⟨_, hx⟩
      · cases hx
    · cases hx
  · cases h

/-- `CursorEvent.signalGuard` emits one load of `p` by `a` in `mode`; its continuation needs
exactly one result, and succeeds only through `k`. -/
theorem signalGuard_shape {α : Type} (a : Agent) (p : Addr) (mode : Dist.Mode)
    (test : VeriTile.Triton.MemCell → Except String Bool) (k : Bool → Except String α) :
    ∃ kg, CursorEvent.signalGuard a p mode test k = .emitGroup ⟨a, .access .load p mode, .noValue⟩ [] kg ∧
      (∀ vs x, kg vs = .ok x → ∃ b, k b = .ok x) ∧
      ∀ vs, (∀ c, vs ≠ [some c]) → ∃ msg, kg vs = .error msg := by
  refine ⟨_, rfl, fun vs x hx => ?_, result_error _⟩
  obtain ⟨cell, -, hx⟩ := result_single hx
  simp only [bind, Except.bind] at hx
  split at hx
  · cases hx
  · exact ⟨_, hx⟩

/-- A guard cut is at a declared site, and is the signal guard of a branch's arms or of
a counter loop's unfolding. -/
theorem guardCut_eq {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (h : q.guardCut s a p reading mode = .ok n) :
    site q.signals s = Bool.true ∧ ∃ c yes no,
      ((∃ y n', s = .branch c y n' ∧ yes = y ∧ no = n') ∨
        (∃ body, s = .whileLoop c body ∧ yes = body ++ [s] ∧ no = [])) ∧
      n = CursorEvent.signalGuard a p mode (q.guardValue p reading c)
        (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo}) := by
  unfold guardCut at h
  by_cases hs : site q.signals s = Bool.true
  · refine ⟨hs, ?_⟩
    simp only [hs, bind, Except.bind, pure, Except.pure] at h
    rw [if_pos trivial] at h
    split at h
    · rename_i c yes no
      simp only [Except.ok.injEq] at h
      exact ⟨c, yes, no, Or.inl ⟨yes, no, rfl, rfl, rfl⟩, h.symm⟩
    · rename_i c body
      split at h
      · split at h
        · split at h
          · cases h
          · simp only [Except.ok.injEq] at h
            exact ⟨_, _, _, Or.inr ⟨body, rfl, rfl, rfl⟩, h.symm⟩
        · cases h
      · cases h
    · cases h
  · simp [hs] at h
    cases h

/-! ## Frame -/

/-- **Frame.** For every context with scoped allocations, every cursor and every pair of
states that agree on the segment's read footprint and on the CTA's local state: the
segment changes no cell outside its write footprint; both states give the same footprints;
the second run succeeds with the same lexical frame, agreeing on the written cells and the
local state; and the step returns the same cut and continuation. -/
theorem next_frame {ctx : Context} {p : Cursor} (ha : AllocsScoped ctx) {σ τ : DistState}
    {f : Expr.Frame} (h : p.after ctx σ = .ok f)
    (hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal (.cta ctx.cta) σ τ) :
    (∀ q, q ∉ (p.segment ctx).writes σ → f.memory.cell q = σ.cell q) ∧
    (p.segment ctx).reads τ = (p.segment ctx).reads σ ∧
    (p.segment ctx).writes τ = (p.segment ctx).writes σ ∧
    (∃ υ, p.after ctx τ = .ok { f with memory := υ } ∧
      DistState.AgreesOn ((p.segment ctx).writes σ) f.memory υ ∧
      DistState.SameLocal (.cta ctx.cta) f.memory υ) ∧
    p.next ctx τ = p.next ctx σ := by
  have hs := p.effect_sound ha
  obtain ⟨hr, hw, -⟩ := hs.determine (p.frame σ) τ hag hl
  exact ⟨fun q hq => hs.frame (p.frame σ) f h q hq, hr, hw, after_determine ha hag hl h,
    next_determine ha hag hl h⟩

/-! ## WorkRuns -/

/-- Sequential composition of the executor. -/
theorem execStmts_append (ctx : Context) :
    ∀ (xs ys : List Statement) (f : Expr.Frame),
      execStmts ctx f (xs ++ ys) = (do execStmts ctx (← execStmts ctx f xs) ys)
  | [], ys, f => by simp only [List.nil_append, execStmts_nil, bind, Except.bind]
  | x :: xs, ys, f => by
    rw [List.cons_append, execStmts_cons, execStmts_cons]
    cases execStmt ctx f x with
    | error e => rfl
    | ok g =>
      simp only [bind, Except.bind]
      exact execStmts_append ctx xs ys g

private theorem execStmt_branch' (ctx : Context) (f : Expr.Frame) (cond : Value)
    (yes no : List Statement) :
    execStmt ctx f (.branch cond yes no) = (do
      let .boolean b ← Expr.eval f cond | throw "expected a boolean condition"
      if b then execStmts ctx f yes else execStmts ctx f no) := by
  unfold execStmt
  rw [Runtime.runStmt]
  rfl

/-- **WorkRuns, one step.** A successful step runs exactly the local prefix of the source
with the executor. If it ends the stream, that prefix is the whole source. Otherwise the
source is the prefix, then the cut site, then the continuation's statements; the
continuation keeps the signals and shows the post-segment frame; and the sequential run of
the whole source is the sequential run of the site and the continuation from that frame. -/
theorem next_workRuns {ctx : Context} {p : Cursor} {σ : DistState}
    {r : Option (Statement × Cursor)} (h : p.next ctx σ = .ok r) :
    ∃ f, p.after ctx σ = .ok f ∧ execStmts ctx (p.frame σ) p.code = .ok f ∧
      (∀ s ∈ p.code, site p.signals s = Bool.false) ∧
      match r with
      | none => p.rest = [] ∧ execStmts ctx (p.frame σ) p.todo = .ok f
      | some (s, q) => p.todo = p.code ++ s :: q.todo ∧ site p.signals s = Bool.true ∧
          q.signals = p.signals ∧ (∀ τ, q.frame τ = { f with memory := τ }) ∧
          execStmts ctx (p.frame σ) p.todo = execStmts ctx f (s :: q.todo) := by
  obtain ⟨f, hf, hr⟩ := next_ok h
  have hc : execStmts ctx (p.frame σ) p.code = .ok f := after_cta hf
  refine ⟨f, hf, hc, code_local p, ?_⟩
  have hsplit := todo_split p
  have hrun : execStmts ctx (p.frame σ) p.todo = execStmts ctx f p.rest := by
    rw [hsplit, execStmts_append, hc]; rfl
  cases hrest : p.rest with
  | nil =>
    rw [hrest] at hr
    subst hr
    refine ⟨rfl, ?_⟩
    rw [hrun, hrest, execStmts_nil]
  | cons s ss =>
    rw [hrest] at hr
    subst hr
    exact ⟨by rw [hsplit, hrest]; rfl, rest_head hrest, rfl, fun _ => rfl, by rw [hrun, hrest]; rfl⟩

/-- **WorkRuns, branch guard.** After the emitted load returns a word that is the current
content of the guard cell, the continuation is the selected arm followed by the rest, has
the same lexical frame, and runs sequentially as the branch statement followed by the rest. -/
theorem guardCut_branch_workRuns {ctx : Context} {q : Cursor} {c : Value}
    {yes no : List Statement} {a : Agent} {p : Addr} {reading : Frontend.SignalRegion.Reading}
    {mode : Dist.Mode} {n : Next (Except String Cursor)}
    (h : q.guardCut (.branch c yes no) a p reading mode = .ok n) {σ : DistState} {b : Bool}
    {old : VeriTile.Triton.MemCell}
    (hread : reading.toStorage "guard" old = .ok (σ.cell p))
    (hone : Expr.evalReads (q.frame σ) c = {p})
    (heval : Expr.eval (q.frame σ) c = .ok (.boolean b)) :
    ∃ e k, n = .emitGroup e [] k ∧ ∃ q', k [some old] = .ok q' ∧
      q'.todo = (if b then yes else no) ++ q.todo ∧ q'.signals = q.signals ∧
      (∀ τ, q'.frame τ = q.frame τ) ∧
      execStmts ctx (q'.frame σ) q'.todo = execStmts ctx (q.frame σ) (.branch c yes no :: q.todo) := by
  have hg := guardValue_of_eval q p reading c old σ b hread hone heval
  unfold guardCut at h
  by_cases hs : site q.signals (.branch c yes no) = Bool.true
  · simp only [hs, bind, Except.bind, pure, Except.pure] at h
    rw [if_pos trivial, Except.ok.injEq] at h
    subst h
    refine ⟨_, _, rfl, {q with todo := (if b then yes else no) ++ q.todo}, ?_, rfl, rfl,
      fun _ => rfl, ?_⟩
    · show (q.guardValue p reading c old >>= _) = _
      rw [hg]; rfl
    · show execStmts ctx (q.frame σ) _ = _
      rw [execStmts_cons, execStmt_branch', heval, execStmts_append]
      cases b <;> rfl
  · simp [hs] at h
    cases h

/-- **WorkRuns, while guard.** A signal-guarded counter loop cuts as the branch that runs
the body and then the loop again, or skips it: the unfolding of `while`. -/
theorem guardCut_while_unfold {q : Cursor} {c : Value} {body : List Statement} {a : Agent}
    {p : Addr} {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)}
    (h : q.guardCut (.whileLoop c body) a p reading mode = .ok n) :
    q.guardCut (.branch c (body ++ [.whileLoop c body]) []) a p reading mode = .ok n := by
  unfold guardCut at h ⊢
  have hsite : site q.signals (.branch c (body ++ [.whileLoop c body]) []) =
      site q.signals (.whileLoop c body) := rfl
  by_cases hs : site q.signals (.whileLoop c body) = Bool.true
  · simp only [hsite, hs, bind, Except.bind, pure, Except.pure] at h ⊢
    rw [if_pos trivial] at h ⊢
    split at h
    · split at h
      · split at h
        · cases h
        · exact h
      · cases h
    · cases h
  · simp [hs] at h
    cases h

/-- **WorkRuns, atomic update.** The statement form discards the result and continues with
the same cursor. The binding form continues in the frame of the source assignment of the
returned word, over every memory, with the same statements and signals. -/
theorem atomCut_workRuns {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {scope sem : String} {delta : BitVec 32} {n : Next (Except String Cursor)}
    (h : q.atomCut s a p scope sem delta = some n) :
    ∃ e k, n = .emitGroup e [] k ∧ ∀ vs q', k vs = .ok q' →
      q'.todo = q.todo ∧ q'.signals = q.signals ∧
      ((∃ args, s = .invoke `T.atom_add args) ∧ q' = q ∨
       ∃ x args v, s = .assign (.variable x) (.call `T.atom_add args) ∧
         q'.fixed = q.fixed ∧ q'.floats = q.floats ∧
         ∀ τ, Expr.step (q.frame τ) (.assign (.variable x) (.integer v)) = .ok (q'.frame τ)) := by
  unfold atomCut at h
  split at h
  · rename_i args
    obtain ⟨m, kg, rfl, hk, -⟩ := atomAdd_shape h
    refine ⟨_, kg, rfl, fun vs q' hq => ?_⟩
    obtain ⟨w, hw⟩ := hk vs q' hq
    cases hw
    exact ⟨rfl, rfl, Or.inl ⟨⟨args, rfl⟩, rfl⟩⟩
  · rename_i x args
    obtain ⟨m, kg, rfl, hk, -⟩ := atomAdd_shape h
    refine ⟨_, kg, rfl, fun vs q' hq => ?_⟩
    obtain ⟨w, hw⟩ := hk vs q' hq
    simp only [bind, Except.bind, pure, Except.pure] at hw
    split at hw
    · split at hw
      · cases hw
      · rename_i f hf
        cases hw
        obtain ⟨-, -, hc⟩ := Expr.step_congr (q.frame (.single default)) (.single default)
          (.assign (.variable x) (.integer w.toNat))
          (fun _ hp => by simp [Expr.stepReads, Expr.evalReads] at hp)
        obtain ⟨ns, wr, rfl, -, hws, -⟩ := hc f hf
        refine ⟨rfl, rfl, Or.inr ⟨x, args, w.toNat, rfl, rfl, rfl, fun τ => ?_⟩⟩
        obtain ⟨-, -, hc'⟩ := Expr.step_congr (q.frame (.single default)) τ
          (.assign (.variable x) (.integer w.toNat))
          (fun _ hp => by simp [Expr.stepReads, Expr.evalReads] at hp)
        obtain ⟨ns', wr', he, hτ, hws', -⟩ := hc' _ hf
        cases wr' with
        | none =>
          change Expr.step { (q.frame (.single default)) with memory := τ } _ = _
          rw [hτ]
          cases wr with
          | none =>
            simp only [Expr.applyWrite, Expr.Frame.mk.injEq] at he
            rw [← he.2.1]
            rfl
          | some pc =>
            have : pc.1 ∈ Expr.writeSet (some pc) := by simp [Expr.writeSet]
            rw [← hws] at this
            simp [Expr.stepWrites] at this
        | some pc =>
          have : pc.1 ∈ Expr.writeSet (some pc) := by simp [Expr.writeSet]
          rw [← hws'] at this
          simp [Expr.stepWrites] at this
    · cases hw
  · cases h

/-! ## ValidWork -/

/-- One member, issued by `a`, accessing only the word `p`; the continuation accepts only a
single returned cell. -/
def CutValid {α : Type} (a : Agent) (p : Addr) : Next (Except String α) → Prop
  | .finish => False
  | .emitGroup e t k => t = [] ∧ e.actor = a ∧ (∃ kind m, e.event = .access kind p m) ∧
      ∀ vs, (∀ c, vs ≠ [some c]) → ∃ msg, k vs = .error msg

/-- The continuation keeps the declared signals and every lexical component except,
for a bound result, the bindings. -/
def KeepsSignals (q q' : Cursor) : Prop := q'.signals = q.signals ∧ q'.fixed = q.fixed ∧
  q'.floats = q.floats

/-- **ValidWork, step.** The step cuts only at a site, and the continuation keeps the
declared signals. -/
theorem next_validWork {ctx : Context} {p : Cursor} {σ : DistState} {s : Statement}
    {q : Cursor} (h : p.next ctx σ = .ok (some (s, q))) :
    site p.signals s = Bool.true ∧ q.signals = p.signals := by
  obtain ⟨f, -, -, -, hr⟩ := next_workRuns h
  exact ⟨hr.2.1, hr.2.2.1⟩

/-- **ValidWork, guard.** A guard cut is only at a declared site; it emits one load of the
resolved word in the given mode by the given agent; its continuation needs exactly one
result and keeps the signals and lexical frame. -/
theorem guardCut_validWork {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (h : q.guardCut s a p reading mode = .ok n) :
    site q.signals s = Bool.true ∧ CutValid a p n ∧
      (∃ k, n = .emitGroup ⟨a, .access .load p mode, .noValue⟩ [] k) ∧
      Conts (fun q' => KeepsSignals q q' ∧ q'.names = q.names) n := by
  obtain ⟨hs, c, yes, no, -, rfl⟩ := guardCut_eq h
  obtain ⟨kg, he, hk, herr⟩ := signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  refine ⟨hs, ⟨rfl, rfl, ⟨_, _, rfl⟩, herr⟩, ⟨kg, rfl⟩, fun vs x hx => ?_⟩
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  exact ⟨⟨rfl, rfl, rfl⟩, rfl⟩

/-- **ValidWork, atomic update.** An atomic cut emits one update of the resolved word by the
given agent; its continuation needs exactly one result and keeps the signals. -/
theorem atomCut_validWork {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {scope sem : String} {delta : BitVec 32} {n : Next (Except String Cursor)}
    (h : q.atomCut s a p scope sem delta = some n) :
    CutValid a p n ∧ (∃ m k f, n = .emitGroup ⟨a, .access .update p m, .update f⟩ [] k) ∧
      Conts (KeepsSignals q) n := by
  have hw := atomCut_workRuns h
  unfold atomCut at h
  split at h
  all_goals first
    | cases h
    | (obtain ⟨m, kg, rfl, -, herr⟩ := atomAdd_shape h
       obtain ⟨e, k, he, hk⟩ := hw
       cases he
       refine ⟨⟨rfl, rfl, ⟨_, _, rfl⟩, herr⟩, ⟨m, kg, _, rfl⟩, fun vs x hx => ?_⟩
       obtain ⟨-, hsig, hl⟩ := hk vs x hx
       refine ⟨hsig, ?_⟩
       rcases hl with ⟨-, rfl⟩ | ⟨-, -, -, -, hf, hfl, -⟩
       · exact ⟨rfl, rfl⟩
       · exact ⟨hf, hfl⟩)

/-! ## ReadFree -/

/-- Statements whose local parts read no memory cell in any frame. A site contributes no
segment read; a guarded site requires its arms or body to be read-free, since the cut
continues with them. -/
inductive ReadFreeCode (ctx : Context) (signals : List Name) : List Statement → Prop
  | nil : ReadFreeCode ctx signals []
  | stmt {s : Statement} {ss : List Statement} (hs : site signals s = Bool.false)
      (hr : ∀ f, (stmtFx ctx s).reads f = ∅) (t : ReadFreeCode ctx signals ss) :
      ReadFreeCode ctx signals (s :: ss)
  | branch {c : Value} {yes no ss : List Statement}
      (hs : site signals (.branch c yes no) = Bool.true) (hy : ReadFreeCode ctx signals yes)
      (hn : ReadFreeCode ctx signals no) (t : ReadFreeCode ctx signals ss) :
      ReadFreeCode ctx signals (.branch c yes no :: ss)
  | whileLoop {c : Value} {body ss : List Statement}
      (hs : site signals (.whileLoop c body) = Bool.true) (hb : ReadFreeCode ctx signals body)
      (t : ReadFreeCode ctx signals ss) : ReadFreeCode ctx signals (.whileLoop c body :: ss)
  | cut {s : Statement} {ss : List Statement} (hs : site signals s = Bool.true)
      (hb : ∀ c yes no, s ≠ .branch c yes no) (hw : ∀ c body, s ≠ .whileLoop c body)
      (t : ReadFreeCode ctx signals ss) : ReadFreeCode ctx signals (s :: ss)

/-- A cursor whose statements are read-free under its declared signals. -/
def ReadFree (ctx : Context) (p : Cursor) : Prop := ReadFreeCode ctx p.signals p.todo

theorem ReadFreeCode.tail {ctx : Context} {signals : List Name} {s : Statement}
    {ss : List Statement} (h : ReadFreeCode ctx signals (s :: ss)) : ReadFreeCode ctx signals ss := by
  cases h <;> assumption

theorem ReadFreeCode.append {ctx : Context} {signals : List Name} :
    ∀ {xs ys : List Statement}, ReadFreeCode ctx signals xs → ReadFreeCode ctx signals ys →
      ReadFreeCode ctx signals (xs ++ ys)
  | [], _, _, hy => hy
  | _ :: _, _, hx, hy => by
    cases hx with
    | stmt hs hr t => exact .stmt hs hr (t.append hy)
    | branch hs h1 h2 t => exact .branch hs h1 h2 (t.append hy)
    | whileLoop hs hb t => exact .whileLoop hs hb (t.append hy)
    | cut hs hb hw t => exact .cut hs hb hw (t.append hy)

private theorem readFree_split {ctx : Context} {signals : List Name} :
    ∀ {xs ys : List Statement}, (∀ s ∈ xs, site signals s = Bool.false) →
      ReadFreeCode ctx signals (xs ++ ys) →
      (∀ s ∈ xs, ∀ f, (stmtFx ctx s).reads f = ∅) ∧ ReadFreeCode ctx signals ys
  | [], _, _, h => ⟨by simp, h⟩
  | x :: xs, ys, hl, h => by
    have hx := hl x (by simp)
    have rest := fun s hs => hl s (List.mem_cons_of_mem x hs)
    cases h with
    | stmt hs hr t =>
      obtain ⟨h1, h2⟩ := readFree_split rest t
      refine ⟨fun s hs => ?_, h2⟩
      rcases List.mem_cons.mp hs with rfl | hs
      · exact hr
      · exact h1 s hs
    | branch hs => simp [hs] at hx
    | whileLoop hs => simp [hs] at hx
    | cut hs => simp [hs] at hx

theorem stmtsFx_reads_empty (ctx : Context) :
    ∀ (ss : List Statement), (∀ s ∈ ss, ∀ f, (stmtFx ctx s).reads f = ∅) →
      ∀ f, (stmtsFx ctx ss).reads f = ∅
  | [], _, _ => rfl
  | s :: ss, h, f => by
    have ih := stmtsFx_reads_empty ctx ss (fun t ht => h t (List.mem_cons_of_mem s ht))
    simp only [stmtsFx, Fx.seq, h s List.mem_cons_self f, Set.empty_union]
    split <;> simp [ih]

/-- **ReadFree.** A read-free cursor's segment reads no cell. Its step is the same in every
state with the same local state of the CTA, whatever the memory holds, and the post-segment
frame differs only in memory. The site of a further cut, with the continuation's statements,
is again read-free. -/
theorem next_readFree {ctx : Context} {p : Cursor} (ha : AllocsScoped ctx)
    (hrf : p.ReadFree ctx) :
    (∀ σ, (p.segment ctx).reads σ = ∅) ∧
    (∀ {σ τ : DistState} {f : Expr.Frame}, DistState.SameLocal (.cta ctx.cta) σ τ →
      p.after ctx σ = .ok f →
      p.next ctx τ = p.next ctx σ ∧ ∃ υ, p.after ctx τ = .ok { f with memory := υ }) ∧
    (∀ {σ : DistState} {s : Statement} {q : Cursor}, p.next ctx σ = .ok (some (s, q)) →
      ReadFreeCode ctx q.signals (s :: q.todo)) := by
  have hsplit : ReadFreeCode ctx p.signals (p.code ++ p.rest) := by
    rw [← todo_split]; exact hrf
  obtain ⟨hcode, hrest⟩ := readFree_split (code_local p) hsplit
  have hreads : ∀ σ, (p.segment ctx).reads σ = ∅ := fun σ => by
    show (p.effect ctx).reads (p.frame σ) = ∅
    rw [effect_eq]
    split
    · rfl
    · have hw : ∀ g, (LocalWord.writeback ctx p.pending).reads g = ∅ := fun g => by
        rw [writeback_cta]; cases p.pending <;> rfl
      simp only [Fx.seq, hw, Set.empty_union]
      split
      · exact stmtsFx_reads_empty ctx p.code hcode _
      · rfl
  refine ⟨hreads, fun {σ τ f} hl h => ?_, fun {σ s q} h => ?_⟩
  · have hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ := by
      rw [hreads]; intro _ hp; simp at hp
    obtain ⟨υ, hυ, -⟩ := after_determine ha hag hl h
    exact ⟨next_determine ha hag hl h, υ, hυ⟩
  · obtain ⟨f, -, hr⟩ := next_ok h
    cases hrr : p.rest with
    | nil => simp [hrr] at hr
    | cons s' ss =>
      simp only [hrr, Option.some.injEq, Prod.mk.injEq] at hr
      obtain ⟨rfl, rfl⟩ := hr
      rw [hrr] at hrest
      exact hrest

/-- **ReadFree, guard.** Every continuation of a guard cut on a read-free site and rest is
read-free. -/
theorem guardCut_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hrf : ReadFreeCode ctx q.signals (s :: q.todo))
    (h : q.guardCut s a p reading mode = .ok n) : Conts (ReadFree ctx) n := by
  obtain ⟨hsite, c, yes, no, hform, rfl⟩ := guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  have hrest := hrf.tail
  have harms : ReadFreeCode ctx q.signals yes ∧ ReadFreeCode ctx q.signals no := by
    rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
    · cases hrf with
      | stmt hs => rw [hs] at hsite; cases hsite
      | branch _ hy hn => exact ⟨hy, hn⟩
      | cut _ hb => exact absurd rfl (hb _ _ _)
    · cases hrf with
      | stmt hs => rw [hs] at hsite; cases hsite
      | whileLoop hs hb => exact ⟨hb.append (.whileLoop hs hb .nil), .nil⟩
      | cut _ _ hw => exact absurd rfl (hw _ _)
  show ReadFreeCode ctx q.signals ((if b then yes else no) ++ q.todo)
  cases b
  · exact harms.2.append hrest
  · exact harms.1.append hrest

/-- **ReadFree, atomic update.** Every continuation of an atomic cut of a read-free cursor
is read-free. -/
theorem atomCut_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {scope sem : String} {delta : BitVec 32} {n : Next (Except String Cursor)}
    (hrf : q.ReadFree ctx) (h : q.atomCut s a p scope sem delta = some n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨e, k, rfl, hw⟩ := atomCut_workRuns h
  intro vs q' hq
  obtain ⟨htodo, hsig, -⟩ := hw vs q' hq
  unfold ReadFree
  rw [htodo, hsig]
  exact hrf

end Cursor
end VeriTile.TileLang.Scale
