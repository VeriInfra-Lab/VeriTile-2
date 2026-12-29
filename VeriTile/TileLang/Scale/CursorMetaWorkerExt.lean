import VeriTile.TileLang.Scale.CursorMetaWorker
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Scale.WaitCutMeta
import VeriTile.TileLang.Scale.PutCutMeta
import VeriTile.TileLang.Scale.PutVecCutMeta
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Additive extension of `VeriTile/TileLang/Scale/CursorMetaWorker.lean`
completing the deferred step-2.5 `Cursor.resolveCut` / `Cursor.cutAfter` metatheorems for
arbitrary `Worker` and `Ops.Library`:

- **WorkRuns (indexed `T.atom_add`):** `Cursor.resolveAtom_indexed_workRuns` and
  `Cursor.resolveAtom_indexed_validWorkW` cover the thread-worker indexed `T.atom_add` arm of
  `Cursor.resolveCut`, establishing the emitted atomic update, `CutValid`, `pending = some ⟨slot, old⟩`
  targeting the thread's own local space, and exact `LocalWord.writeback` behavior on the next segment.
- **ValidWork (`resolveCut` & `cutAfter`):** `Cursor.EmitWellFormed`, `Cursor.resolveCut_validWork`,
  `Cursor.cutAfter_validWork`, `Cursor.program_validWork_emit`, and `Nested.program_validWork_emit`
  cover every arm of `Cursor.resolveCut` (`resolveAtom`, `resolveGuard`, `resolveSt`, `resolveLd`,
  `resolveWait`, `resolvePutWarp`, `resolvePutWarpVec`, `resolveBlockBarrier`, `resolveRendezvous`)
  plus terminal action tails (`emitActions`).
- **ReadFree (continuation preservation):** `Cursor.resolveCut_readFree`, `Cursor.cutAfter_readFree`,
  `Cursor.program_readFree_cont`, `Nested.ReadFreeBranchCodeW`, `Nested.ReadFreeBranchW`,
  `Nested.resolveCut_readFreeBranch`, and `Nested.program_readFree_cont` strengthen `program_readFree`
  for both `Cursor.program` and `Nested.program` to preserve read-freedom on every continuation cursor.

No existing theorem, frozen definition, or signed statement is modified. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Cursor

/-! ## Shared helper predicates & lemmas -/

/-- UNSIGNED (#2596). Every emitted group from a step-2.5 cut has one member issued by `a`. -/
def EmitWellFormed {α : Type} (a : Agent) : Next (Except String α) → Prop
  | .finish => True
  | .emitGroup e t _ => t = [] ∧ e.actor = a

/-- Any `CutValid` emission is `EmitWellFormed`. -/
theorem CutValid.toEmitWellFormed {α : Type} {a : Agent} {p : Addr} {n : Next (Except String α)}
    (h : CutValid a p n) : EmitWellFormed a n := by
  cases n with
  | finish => cases h
  | emitGroup e t k => exact ⟨h.1, h.2.1⟩

private theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-- Every `emitActions a ops` event is `EmitWellFormed a`. -/
theorem emitActions_emitWellFormed (a : Agent) (ops : List Action) :
    EmitWellFormed a (emitActions a ops) := by
  cases ops with
  | nil => trivial
  | cons op tail =>
    cases op with
    | copy p q => exact ⟨rfl, rfl⟩
    | issue e v => exact ⟨rfl, rfl⟩

/-- Every continuation of `emitActions a ops` has an empty `todo` list. -/
theorem emitActions_conts_todo_nil (a : Agent) (ops : List Action) :
    Conts (fun q' => q'.todo = []) (emitActions a ops) := by
  cases ops with
  | nil => trivial
  | cons op tail =>
    cases op with
    | copy p q =>
      intro vs x hx
      match vs, hx with
      | [some v], hx =>
        cases hx
        rfl
    | issue e v =>
      intro vs x hx
      cases hx
      rfl

/-! ## 1. WorkRuns: thread-worker indexed `T.atom_add` -/

private theorem worker_agent_thread {ctx : Worker} {c : Cta} {g t : Nat}
    (h : ctx.agent = .thread c g t) : ctx.cta = c ∧ ctx.thread = some (g, t) := by
  unfold Worker.agent at h
  cases ht : ctx.thread with
  | none => rw [ht] at h; cases h
  | some gt =>
    obtain ⟨g', t'⟩ := gt
    rw [ht] at h
    cases h
    exact ⟨rfl, rfl⟩

private theorem writeback_local_eq {ctx : Worker} {c : Cta} {g t : Nat} {slot : Addr}
    {old : BitVec 32} (ha : ctx.agent = .thread c g t) (hsp : slot.space = .local c t)
    (f : Expr.Frame) :
    (LocalWord.writeback ctx (some ⟨slot, old⟩)).run f =
      .ok { f with memory := f.memory.putCell slot (.of .nat old.toNat) } := by
  obtain ⟨hcta, hth⟩ := worker_agent_thread ha
  subst hcta
  simp only [LocalWord.writeback, hth, if_pos hsp]
  rfl

private theorem resolveAtom_indexed_tail {q : Cursor} {n : Name} {cs : List Index} {rhs : Value}
    {a : Agent} {r : Expr.Region} {value : Value} {scope sem : String}
    {res : Next (Except String Cursor)}
    (h0 : (do
      unless (Params.valueNames value).isEmpty do throw "expected a scalar atom_add value"
      let .integer delta ← Expr.eval (q.frame (.single default)) value
        | throw "expected an integer atom_add value"
      if let .assign (.unpack _) _ := Statement.assign (.index n cs) rhs then
        throw "atom_add cannot unpack its result"
      let word := BitVec.ofInt 32 delta
      if let .assign (.index nm cs') _ := Statement.assign (.index n cs) rhs then
        let .thread c _ t := a | throw "atomic result needs a thread"
        unless !cs'.isEmpty && (Params.indicesNames cs').isEmpty do
          throw "expected scalar result indices"
        let some (.region dst) := q.names.lookup nm | throw "unbound atomic result buffer"
        let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) cs')
        unless slot.axes.isEmpty && slot.dtype == VeriTile.Triton.TileDType.nat &&
            slot.base.space == Space.local c t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd a r.base scope sem word (fun old =>
            .ok {q with pending := some ⟨slot.base, old⟩})
          | throw "unsupported atom_add order or scope"
        return cut
      let some cut := q.atomCut (Statement.assign (.index n cs) rhs) a r.base scope sem word
        | throw "unsupported atom_add order, scope or destination"
      return cut) = .ok res) :
    ∃ c g t m f k slot,
      a = .thread c g t ∧ slot.space = .local c t ∧
      res = .emitGroup ⟨a, .access .update r.base m, .update f⟩ [] k ∧
      CutValid a r.base res ∧
      ∀ vs q', k vs = .ok q' →
        q'.todo = q.todo ∧ q'.signals = q.signals ∧
        q'.names = q.names ∧ q'.fixed = q.fixed ∧ q'.floats = q.floats ∧
        ∃ old : BitVec 32, q'.pending = some ⟨slot, old⟩ ∧
          ∀ (ctx : Worker) (σ : DistState), ctx.agent = a →
            (LocalWord.writeback ctx q'.pending).run (q'.frame σ) =
              .ok { q'.frame σ with memory := σ.putCell slot (.of .nat old.toNat) } := by
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h0
  split at h0; swap; · cases h0
  obtain ⟨val, -, h0⟩ := bind_ok h0
  cases val with
  | integer delta =>
    dsimp only at h0
    cases a with
    | cta _ | rank _ | group _ => cases h0
    | thread c g t =>
      dsimp only at h0
      split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      obtain ⟨subs, -, h0⟩ := bind_ok h0
      obtain ⟨slot, -, h0⟩ := bind_ok h0
      split at h0; swap; · cases h0
      rename_i hslot
      have hsp : slot.base.space = .local c t := by
        simp only [Bool.and_eq_true, beq_iff_eq] at hslot
        exact hslot.2
      split at h0
      · rename_i cut hcut
        cases h0
        obtain ⟨m, kg, rfl, hk, herr⟩ := atomAdd_shape hcut
        refine ⟨c, g, t, m, CursorEvent.addWord (BitVec.ofInt 32 delta), kg, slot.base,
          rfl, hsp, rfl, ⟨rfl, rfl, ⟨_, _, rfl⟩, herr⟩, fun vs q' hq => ?_⟩
        obtain ⟨old, hold⟩ := hk vs q' hq
        cases hold
        exact ⟨rfl, rfl, rfl, rfl, rfl, old, rfl, fun ctx σ ha =>
          writeback_local_eq ha hsp ({ q with pending := some ⟨slot.base, old⟩ }.frame σ)⟩
      · cases h0
  | _ => cases h0

open private resolveAtom from VeriTile.TileLang.Scale.Cursor in
private theorem resolveAtom_indexed_aux {q : Cursor} {n : Name} {cs : List Index} {rhs : Value}
    {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {res : Next (Except String Cursor)}
    (h : resolveAtom q (.assign (.index n cs) rhs) a args layout = .ok res) :
    ∃ c g t p m f k slot,
      a = .thread c g t ∧ slot.space = .local c t ∧
      res = .emitGroup ⟨a, .access .update p m, .update f⟩ [] k ∧
      CutValid a p res ∧
      ∀ vs q', k vs = .ok q' →
        q'.todo = q.todo ∧ q'.signals = q.signals ∧
        q'.names = q.names ∧ q'.fixed = q.fixed ∧ q'.floats = q.floats ∧
        ∃ old : BitVec 32, q'.pending = some ⟨slot, old⟩ ∧
          ∀ (ctx : Worker) (σ : DistState), ctx.agent = a →
            (LocalWord.writeback ctx q'.pending).run (q'.frame σ) =
              .ok { q'.frame σ with memory := σ.putCell slot (.of .nat old.toNat) } := by
  unfold resolveAtom at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨r, -, h⟩ := bind_ok h
  split at h; · cases h
  split at h
  · split at h
    · obtain ⟨c, g, t, m, f, k, slot, ha, hsp, hres, hcv, hk⟩ :=
        resolveAtom_indexed_tail (rhs := rhs) h
      exact ⟨c, g, t, r.base, m, f, k, slot, ha, hsp, hres, hcv, hk⟩
    · cases h
  · split at h
    · obtain ⟨c, g, t, m, f, k, slot, ha, hsp, hres, hcv, hk⟩ :=
        resolveAtom_indexed_tail (rhs := rhs) h
      exact ⟨c, g, t, r.base, m, f, k, slot, ha, hsp, hres, hcv, hk⟩
    · cases h

/-- UNSIGNED (#2596). **WorkRuns (thread-worker indexed `T.atom_add`).** An indexed
`T.atom_add` cut resolved through `Cursor.resolveCut` emits one update, issued by the thread,
that satisfies `CutValid a p` for some word `p`. Every successful continuation keeps the
lexical components and signals, and sets `pending` to some word `old` destined for a
thread-private uint32 cell, whose `LocalWord.writeback` writes `.of .nat old.toNat`. The
statement does not pin `p` to the target word, `f` to `addWord delta`, the mode to the scope
and order, or `old` to the returned cell. `atomIdx_resolveCut_produces_pending` pins all four
for one concrete statement. -/
theorem resolveAtom_indexed_workRuns {q : Cursor} {n : Name} {cs : List Index}
    {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {res : Next (Except String Cursor)}
    (h : q.resolveCut (.assign (.index n cs) (.call `T.atom_add args)) a layout = .ok res) :
    ∃ c g t p m f k slot,
      a = .thread c g t ∧ slot.space = .local c t ∧
      res = .emitGroup ⟨a, .access .update p m, .update f⟩ [] k ∧
      CutValid a p res ∧
      ∀ vs q', k vs = .ok q' →
        q'.todo = q.todo ∧ q'.signals = q.signals ∧
        q'.names = q.names ∧ q'.fixed = q.fixed ∧ q'.floats = q.floats ∧
        ∃ old : BitVec 32, q'.pending = some ⟨slot, old⟩ ∧
          ∀ (ctx : Worker) (σ : DistState), ctx.agent = a →
            (LocalWord.writeback ctx q'.pending).run (q'.frame σ) =
              .ok { q'.frame σ with memory := σ.putCell slot (.of .nat old.toNat) } :=
  resolveAtom_indexed_aux (rhs := .call `T.atom_add args) h

/-- UNSIGNED (#2596). Unqualified `atom_add` counterpart of `resolveAtom_indexed_workRuns`
(with the same existential-witness scope: `p`, `f`, the mode, and `old` are not pinned by
this statement; `atomIdx_resolveCut_produces_pending` pins all four for one concrete statement). -/
theorem resolveCut_atomAdd_indexed_workRuns {q : Cursor} {n : Name} {cs : List Index}
    {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {res : Next (Except String Cursor)}
    (h : q.resolveCut (.assign (.index n cs) (.call `atom_add args)) a layout = .ok res) :
    ∃ c g t p m f k slot,
      a = .thread c g t ∧ slot.space = .local c t ∧
      res = .emitGroup ⟨a, .access .update p m, .update f⟩ [] k ∧
      CutValid a p res ∧
      ∀ vs q', k vs = .ok q' →
        q'.todo = q.todo ∧ q'.signals = q.signals ∧
        q'.names = q.names ∧ q'.fixed = q.fixed ∧ q'.floats = q.floats ∧
        ∃ old : BitVec 32, q'.pending = some ⟨slot, old⟩ ∧
          ∀ (ctx : Worker) (σ : DistState), ctx.agent = a →
            (LocalWord.writeback ctx q'.pending).run (q'.frame σ) =
              .ok { q'.frame σ with memory := σ.putCell slot (.of .nat old.toNat) } :=
  resolveAtom_indexed_aux (rhs := .call `atom_add args) h

/-- UNSIGNED (#2596). Every continuation of a successful indexed `T.atom_add` cut has valid
local work (`ValidWorkW ctx`) whenever the remaining cursor prefix hides no nested site. -/
theorem resolveAtom_indexed_validWorkW {ctx : Worker} {q : Cursor} {n : Name} {cs : List Index}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {res : Next (Except String Cursor)}
    (hnest : Macro.anyNestedList (site q.signals) q.code = Bool.false)
    (h : q.resolveCut (.assign (.index n cs) (.call `T.atom_add args)) ctx.agent layout = .ok res) :
    Conts (ValidWorkW ctx) res := by
  obtain ⟨c, g, t, _, _, _, k, slot, ha, hsp, rfl, -, hk⟩ := resolveAtom_indexed_workRuns h
  obtain ⟨hcta, hth⟩ := worker_agent_thread ha
  intro vs q' hq
  obtain ⟨htodo, hsig, -, -, -, old, hpend, -⟩ := hk vs q' hq
  have hcode : q'.code = q.code := by simp only [code, htodo, hsig]
  refine ⟨?_, code_local q', fun x hx => ?_, fun s ss hr => rest_head hr⟩
  · rw [hsig, hcode]; exact hnest
  · rw [hpend] at hx
    cases hx
    exact ⟨g, t, hth, hcta ▸ hsp⟩

/-! ## 2. ValidWork: `resolveCut_validWork` and `cutAfter_validWork` -/

private theorem resolveAtom_validWork_tail {q : Cursor} {s : Statement} {a : Agent}
    {r : Expr.Region} {value : Value} {scope sem : String} {n : Next (Except String Cursor)}
    (h0 : (do
      unless (Params.valueNames value).isEmpty do throw "expected a scalar atom_add value"
      let .integer delta ← Expr.eval (q.frame (.single default)) value
        | throw "expected an integer atom_add value"
      if let .assign (.unpack _) _ := s then throw "atom_add cannot unpack its result"
      let word := BitVec.ofInt 32 delta
      if let .assign (.index nm cs) _ := s then
        let .thread c _ t := a | throw "atomic result needs a thread"
        unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do
          throw "expected scalar result indices"
        let some (.region dst) := q.names.lookup nm | throw "unbound atomic result buffer"
        let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) cs)
        unless slot.axes.isEmpty && slot.dtype == VeriTile.Triton.TileDType.nat &&
            slot.base.space == Space.local c t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd a r.base scope sem word (fun old =>
            .ok {q with pending := some ⟨slot.base, old⟩})
          | throw "unsupported atom_add order or scope"
        return cut
      let some cut := q.atomCut s a r.base scope sem word
        | throw "unsupported atom_add order, scope or destination"
      return cut) = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h0
  split at h0; swap; · cases h0
  obtain ⟨val, -, h0⟩ := bind_ok h0
  cases val with
  | integer delta =>
    dsimp only at h0
    split at h0; · cases h0
    split at h0
    · split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      obtain ⟨subs, -, h0⟩ := bind_ok h0
      obtain ⟨slot, -, h0⟩ := bind_ok h0
      split at h0; swap; · cases h0
      split at h0
      · rename_i cut hcut
        cases h0
        obtain ⟨m, kg, rfl, hk, -⟩ := atomAdd_shape hcut
        refine ⟨⟨rfl, rfl⟩, fun vs x hx => ?_⟩
        obtain ⟨old, hold⟩ := hk vs x hx
        cases hold
        exact ⟨rfl, rfl, rfl⟩
      · cases h0
    · split at h0
      · rename_i cut hcut
        cases h0
        have hv := atomCut_validWork hcut
        exact ⟨hv.1.toEmitWellFormed, hv.2.2⟩
      · cases h0
  | _ => cases h0

open private resolveAtom from VeriTile.TileLang.Scale.Cursor in
private theorem resolveAtom_validWork {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (h : resolveAtom q s a args layout = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  unfold resolveAtom at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨r, -, h⟩ := bind_ok h
  split at h; · cases h
  split at h
  · split at h
    · exact resolveAtom_validWork_tail h
    · cases h
  · split at h
    · exact resolveAtom_validWork_tail h
    · cases h

open private resolveGuard from VeriTile.TileLang.Scale.Cursor in
private theorem resolveGuard_to_guardCut {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {cond : Value}
    {n : Next (Except String Cursor)} (h : resolveGuard q s a layout cond = .ok n) :
    ∃ p reading, q.guardCut s a p reading .plain = .ok n := by
  unfold resolveGuard at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h
  · split at h; swap; · cases h
    obtain ⟨r, -, h⟩ := bind_ok h
    split at h; · cases h
    split at h
    · split at h
      · exact ⟨r.base, .int64, h⟩
      · cases h
    · split at h
      · exact ⟨r.base, .int32, h⟩
      · cases h
  · split at h; swap; · cases h
    obtain ⟨r, -, h⟩ := bind_ok h
    split at h; · cases h
    split at h
    · split at h
      · exact ⟨r.base, .int64, h⟩
      · cases h
    · split at h
      · exact ⟨r.base, .int32, h⟩
      · cases h
  · cases h

open private resolveGuard from VeriTile.TileLang.Scale.Cursor in
private theorem resolveGuard_validWork {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {cond : Value}
    {n : Next (Except String Cursor)} (h : resolveGuard q s a layout cond = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  obtain ⟨_, _, hg⟩ := resolveGuard_to_guardCut h
  have hv := guardCut_validWork hg
  exact ⟨hv.2.1.toEmitWellFormed, conts_mono (fun _ hq => hq.1) hv.2.2.2⟩

private theorem resolveSt_validWork {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveSt a args = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, rfl⟩ := resolveSt_spec h
  exact ⟨⟨rfl, rfl⟩, fun _ _ hx => by cases hx; exact ⟨rfl, rfl, rfl⟩⟩

private theorem resolveLd_validWork_emit {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveLd a args = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  obtain ⟨p, hcv⟩ := resolveLd_validWork h
  exact ⟨hcv.toEmitWellFormed, conts_mono (fun _ hq => hq.1) (resolveLd_keeps h)⟩

private theorem resolveWait_validWork {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (h : q.resolveWait a rel args layout = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := resolveWait_spec h
  exact ⟨⟨rfl, rfl⟩, fun _ _ hx => by cases hx; exact ⟨rfl, rfl, rfl⟩⟩

private theorem resolvePutWarp_validWork {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (h : q.resolvePutWarp s a args = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  refine ⟨?_, conts_mono (fun _ hq => hq.1) (resolvePutWarp_keeps h)⟩
  obtain ⟨_, _, _, _, _, -, -, -, hstep⟩ := resolvePutWarp_spec h
  obtain ⟨-, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := PutCut.step_spec hstep <;> exact ⟨rfl, rfl⟩

private theorem putVec_step_emitWellFormed {α : Type} {a : Agent} {P : PutCut.Plan}
    {c lane k : Nat} {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α}
    {done : α} {n : Next (Except String α)}
    (h : PutVec.step a P c lane k value again done = .ok n) : EmitWellFormed a n := by
  unfold PutVec.step at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  rw [PutCut.row_args] at h
  dsimp only at h
  split at h
  · cases h; exact ⟨rfl, rfl⟩
  · cases hv : value with
    | none => rw [hv] at h; cases h
    | some v =>
      rw [hv] at h; dsimp only at h
      cases hx : PutCut.ofScalar v with
      | none => rw [hx] at h; cases h
      | some x => rw [hx] at h; cases h; exact ⟨rfl, rfl⟩

private theorem resolvePutWarpVec_validWork {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (h : q.resolvePutWarpVec s a args = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  refine ⟨?_, conts_mono (fun _ hq => hq.1) (resolvePutWarpVec_keeps h)⟩
  obtain ⟨_, _, _, _, _, _, -, -, -, hstep⟩ := resolvePutWarpVec_spec h
  exact putVec_step_emitWellFormed hstep

private theorem resolveBlockBarrier_validWork {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (h : q.resolveBlockBarrier s a = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  obtain ⟨_, _, _, _, _, -, -, -, -, rfl⟩ := resolveBlockBarrier_spec h
  exact ⟨⟨rfl, rfl⟩, fun _ _ hx => by cases hx; exact ⟨rfl, rfl, rfl⟩⟩

private theorem resolveRendezvous_validWork {q : Cursor} {s : Statement} {a : Agent}
    {release : Bool} {nm : Name} {n : Next (Except String Cursor)}
    (h : q.resolveRendezvous s a release nm = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  obtain ⟨x, hsite, -, ⟨m, hm, rfl⟩ | ⟨-, rfl⟩⟩ := resolveRendezvous_spec h
  · have hmem : m ∈ x.releases a := nextRelease_mem hm
    obtain ⟨d, -, rfl⟩ := List.mem_map.1 hmem
    exact ⟨⟨rfl, rfl⟩, fun _ _ hx => by cases hx; exact ⟨rfl, rfl, rfl⟩⟩
  · exact ⟨⟨rfl, rfl⟩, fun _ _ hx => by cases hx; exact ⟨rfl, rfl, rfl⟩⟩

/-- UNSIGNED (#2596). **ValidWork (`resolveCut`).** Every admitted cut arm of
`Cursor.resolveCut` emits a singleton group issued by `a` (`EmitWellFormed a n`), and every
continuation keeps the declared signals, fixed names, and floating semantics (`KeepsSignals q`). -/
theorem resolveCut_validWork {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)}
    (h : q.resolveCut s a layout = .ok n) :
    EmitWellFormed a n ∧ Conts (KeepsSignals q) n := by
  unfold resolveCut at h
  split at h
  · exact resolveAtom_validWork h
  · exact resolveAtom_validWork h
  · exact resolveAtom_validWork h
  · exact resolveGuard_validWork h
  · exact resolveGuard_validWork h
  · exact resolveSt_validWork h
  · exact resolveLd_validWork_emit h
  · exact resolveWait_validWork h
  · exact resolveWait_validWork h
  · exact resolveWait_validWork h
  · exact resolveWait_validWork h
  · exact resolveWait_validWork h
  · exact resolveWait_validWork h
  · split at h
    · exact resolvePutWarpVec_validWork h
    · exact resolvePutWarp_validWork h
  · exact resolveBlockBarrier_validWork h
  · cases h
  · cases h
  · exact resolveRendezvous_validWork h
  · exact resolveRendezvous_validWork h
  · exact resolveRendezvous_validWork h
  · exact resolveRendezvous_validWork h
  · cases h

/-- UNSIGNED (#2596). **ValidWork (`cutAfter`).** Both source-resolved cuts (`p.terminal = none`)
and terminal action tails (`p.terminal = some resolve`) satisfy `EmitWellFormed ctx.agent`;
for `p.terminal = none`, an empty rest yields `.finish` and a non-empty rest cuts only at a
declared site whose continuations satisfy `KeepsSignals`. -/
theorem cutAfter_validWork {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    {n : Next (Except String Cursor)}
    (h : p.cutAfter ctx layout f = .ok n) :
    EmitWellFormed ctx.agent n ∧
    (p.terminal = none →
      (p.rest = [] → n = .finish) ∧
      (∀ s ss, p.rest = s :: ss →
        site p.signals s = Bool.true ∧
        Conts (KeepsSignals (start f ss p.signals)) n)) := by
  unfold cutAfter at h
  cases ht : p.terminal with
  | none =>
    rw [ht] at h
    cases hr : p.rest with
    | nil =>
      rw [hr] at h
      cases h
      exact ⟨trivial, fun _ => ⟨fun _ => rfl, fun _ _ h' => by cases h'⟩⟩
    | cons s ss =>
      rw [hr] at h
      obtain ⟨he, hk⟩ := resolveCut_validWork h
      refine ⟨he, fun _ => ⟨(fun h' => by cases h'), fun s' ss' h' => ?_⟩⟩
      cases h'
      exact ⟨rest_head hr, hk⟩
  | some resolve =>
    rw [ht] at h
    cases hr : p.rest with
    | cons s ss => rw [hr] at h; cases h
    | nil =>
      rw [hr] at h
      obtain ⟨ops, -, hk⟩ := bind_ok h
      cases hk
      exact ⟨emitActions_emitWellFormed ctx.agent ops, fun h' => by cases h'⟩

/-- UNSIGNED (#2596). **ValidWork (`Cursor.program` + `EmitWellFormed`).** Combines
`Cursor.program_validWork` with `cutAfter_validWork` to give `EmitWellFormed w.agent` and
`KeepsSignals` on the emitted next event of `Cursor.program`. -/
theorem program_validWork_emit {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ : DistState}
    (hrun : ((Cursor.program w layout lib).segment (.ok p)).run σ = some τ) :
    ValidWorkW w p ∧
      EmitWellFormed w.agent ((Cursor.program w layout lib).next (.ok p) σ) ∧
      ∃ f, p.after w σ lib = .ok f ∧ f.memory = τ ∧
        Expr.Scoped w.agent f.names ∧ Within w σ τ ∧
        p.cutAfter w layout f = .ok ((Cursor.program w layout lib).next (.ok p) σ) ∧
        (p.terminal = none →
          (p.rest = [] → (Cursor.program w layout lib).next (.ok p) σ = .finish) ∧
          (∀ s ss, p.rest = s :: ss →
            site p.signals s = Bool.true ∧
            Conts (KeepsSignals (start f ss p.signals))
              ((Cursor.program w layout lib).next (.ok p) σ))) ∧
        Conts (fun q' => Expr.Scoped w.agent q'.names)
          ((Cursor.program w layout lib).next (.ok p) σ) := by
  obtain ⟨hv, f, haf, hmem, hsc, hwi, hcut, -, hcont⟩ :=
    Cursor.program_validWork hk ha hs hrun
  obtain ⟨hemit, hterm⟩ := cutAfter_validWork hcut
  exact ⟨hv, hemit, f, haf, hmem, hsc, hwi, hcut, hterm, hcont⟩

/-! ## 3. ReadFree: `resolveCut_readFree`, `cutAfter_readFree`, and `program_readFree_cont` -/

/-- The assignment of a load result is not a site and reads no cell, for any `Worker` and
`Ops.Library`. -/
theorem loadAssign_readFreeW {w : Worker} {lib : Ops.Library} {signals : List Name}
    {dn : Name} {cs : List Index} {i : Int} (hcs : Params.indicesNames cs = [])
    {ss : List Statement} (hrf : ReadFreeCodeW w lib signals ss) :
    ReadFreeCodeW w lib signals (.assign (.index dn cs) (MemCut.literal i) :: ss) := by
  refine .stmt ?_ (fun f => ?_) hrf
  · unfold MemCut.literal; split <;> rfl
  · have hs : stmtFx w (.assign (.index dn cs) (MemCut.literal i)) lib =
        stepFx (.assign (.index dn cs) (MemCut.literal i)) := by
      unfold MemCut.literal; split <;> rfl
    rw [hs]
    simp only [stepFx, Expr.stepReads, evalReads_nil f _ (literal_names i), indexReads_nil f cs hcs,
      Set.union_empty]

private theorem resolveAtom_readFree_tail {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {r : Expr.Region} {value : Value} {scope sem : String}
    {n : Next (Except String Cursor)}
    (h0 : (do
      unless (Params.valueNames value).isEmpty do throw "expected a scalar atom_add value"
      let .integer delta ← Expr.eval (q.frame (.single default)) value
        | throw "expected an integer atom_add value"
      if let .assign (.unpack _) _ := s then throw "atom_add cannot unpack its result"
      let word := BitVec.ofInt 32 delta
      if let .assign (.index nm cs) _ := s then
        let .thread c _ t := a | throw "atomic result needs a thread"
        unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do
          throw "expected scalar result indices"
        let some (.region dst) := q.names.lookup nm | throw "unbound atomic result buffer"
        let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) cs)
        unless slot.axes.isEmpty && slot.dtype == VeriTile.Triton.TileDType.nat &&
            slot.base.space == Space.local c t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd a r.base scope sem word (fun old =>
            .ok {q with pending := some ⟨slot.base, old⟩})
          | throw "unsupported atom_add order or scope"
        return cut
      let some cut := q.atomCut s a r.base scope sem word
        | throw "unsupported atom_add order, scope or destination"
      return cut) = .ok n) :
    ReadFreeCodeW w lib q.signals (s :: q.todo) → Conts (ReadFreeW w lib) n := by
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h0
  split at h0; swap; · cases h0
  obtain ⟨val, -, h0⟩ := bind_ok h0
  cases val with
  | integer delta =>
    dsimp only at h0
    split at h0; · cases h0
    split at h0
    · split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      obtain ⟨subs, -, h0⟩ := bind_ok h0
      obtain ⟨slot, -, h0⟩ := bind_ok h0
      split at h0; swap; · cases h0
      split at h0
      · rename_i cut hcut
        cases h0
        intro hrf
        obtain ⟨_, kg, rfl, hk, -⟩ := atomAdd_shape hcut
        intro vs x hx
        obtain ⟨old, hold⟩ := hk vs x hx
        cases hold
        exact hrf.tail
      · cases h0
    · split at h0
      · rename_i cut hcut
        cases h0
        intro hrf
        exact atomCut_readFreeW hrf.tail hcut
      · cases h0
  | _ => cases h0

open private resolveAtom from VeriTile.TileLang.Scale.Cursor in
private theorem resolveAtom_readFree {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : resolveAtom q s a args layout = .ok n) :
    Conts (ReadFreeW w lib) n := by
  unfold resolveAtom at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨r, -, h⟩ := bind_ok h
  split at h; · cases h
  split at h
  · split at h
    · exact resolveAtom_readFree_tail h hrf
    · cases h
  · split at h
    · exact resolveAtom_readFree_tail h hrf
    · cases h

open private resolveGuard from VeriTile.TileLang.Scale.Cursor in
private theorem resolveGuard_readFree {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {cond : Value} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : resolveGuard q s a layout cond = .ok n) :
    Conts (ReadFreeW w lib) n := by
  obtain ⟨_, _, hg⟩ := resolveGuard_to_guardCut h
  exact guardCut_readFreeW hrf hg

private theorem resolveSt_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo)) (h : q.resolveSt a args = .ok n) :
    Conts (ReadFreeW w lib) n :=
  conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (resolveSt_keeps h)

private theorem resolveLd_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo)) (h : q.resolveLd a args = .ok n) :
    Conts (ReadFreeW w lib) n := by
  obtain ⟨-, -, -, -, -, dn, cs, slot, k, -, -, -, -, hslot, -, rfl, hk, -⟩ := resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hv, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := loadValue_literal hv
  exact loadAssign_readFreeW (memCell_indices hslot) hrf.tail

private theorem resolveWait_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.resolveWait a rel args layout = .ok n) :
    Conts (ReadFreeW w lib) n :=
  conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (resolveWait_keeps h)

private theorem putCut_step_conts {α : Type} {a : Agent} {P : PutCut.Plan} {lane k : Nat}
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
    cases hx
    split
    · exact .inl ⟨_, _, rfl⟩
    · exact .inr rfl

private theorem putVec_step_conts {α : Type} {a : Agent} {P : PutCut.Plan} {c lane k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : PutVec.step a P c lane k value again done = .ok n) :
    Conts (fun x => (∃ k v, x = again k v) ∨ x = done) n := by
  unfold PutVec.step at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  rw [PutCut.row_args] at h
  dsimp only at h
  split at h
  · cases h
    intro vs x hx
    match vs, hx with
    | [some cell], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact .inl ⟨_, _, rfl⟩
      · cases hx
  · cases hv : value with
    | none => rw [hv] at h; cases h
    | some v =>
      rw [hv] at h; dsimp only at h
      cases hx : PutCut.ofScalar v with
      | none => rw [hx] at h; cases h
      | some cell =>
        rw [hx] at h; cases h
        intro vs x hx
        cases hx
        split
        · exact .inl ⟨_, _, rfl⟩
        · exact .inr rfl

private theorem resolvePutWarp_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.resolvePutWarp s a args = .ok n) :
    Conts (ReadFreeW w lib) n := by
  obtain ⟨_, _, _, _, _, -, -, -, hs⟩ := resolvePutWarp_spec h
  refine conts_mono (fun x hx => ?_) (putCut_step_conts hs)
  rcases hx with ⟨k, v, rfl⟩ | rfl
  · exact hrf
  · exact hrf.tail

private theorem resolvePutWarpVec_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.resolvePutWarpVec s a args = .ok n) :
    Conts (ReadFreeW w lib) n := by
  obtain ⟨_, _, _, _, _, _, -, -, -, hs⟩ := resolvePutWarpVec_spec h
  refine conts_mono (fun x hx => ?_) (putVec_step_conts hs)
  rcases hx with ⟨k, v, rfl⟩ | rfl
  · exact hrf
  · exact hrf.tail

private theorem resolveBlockBarrier_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.resolveBlockBarrier s a = .ok n) :
    Conts (ReadFreeW w lib) n := by
  obtain ⟨_, _, _, _, k, -, -, -, -, rfl⟩ := resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  unfold ReadFreeW barrierNext
  dsimp only
  split
  · exact hrf
  · exact hrf.tail

private theorem resolveRendezvous_readFreeW {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {release : Bool} {nm : Name} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.resolveRendezvous s a release nm = .ok n) :
    Conts (ReadFreeW w lib) n := by
  obtain ⟨x, -, -, ⟨m, -, rfl⟩ | ⟨-, rfl⟩⟩ := resolveRendezvous_spec h
  · intro vs q' hq
    cases hq
    exact hrf
  · intro vs q' hq
    cases hq
    unfold ReadFreeW withWords rendezvousNext
    dsimp only
    split
    · exact hrf
    · exact hrf.tail

/-- UNSIGNED (#2596). **ReadFree (`resolveCut`, Worker + library).** Every continuation of an
admitted `Cursor.resolveCut` arm on a read-free site and rest is again `ReadFreeW w lib`. -/
theorem resolveCut_readFree {w : Worker} {lib : Ops.Library} {q : Cursor} {s : Statement}
    {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)}
    (hrf : ReadFreeCodeW w lib q.signals (s :: q.todo))
    (h : q.resolveCut s a layout = .ok n) :
    Conts (ReadFreeW w lib) n := by
  unfold resolveCut at h
  split at h
  · exact resolveAtom_readFree hrf h
  · exact resolveAtom_readFree hrf h
  · exact resolveAtom_readFree hrf h
  · exact resolveGuard_readFree hrf h
  · exact resolveGuard_readFree hrf h
  · exact resolveSt_readFreeW hrf h
  · exact resolveLd_readFreeW hrf h
  · exact resolveWait_readFreeW hrf h
  · exact resolveWait_readFreeW hrf h
  · exact resolveWait_readFreeW hrf h
  · exact resolveWait_readFreeW hrf h
  · exact resolveWait_readFreeW hrf h
  · exact resolveWait_readFreeW hrf h
  · split at h
    · exact resolvePutWarpVec_readFreeW hrf h
    · exact resolvePutWarp_readFreeW hrf h
  · exact resolveBlockBarrier_readFreeW hrf h
  · cases h
  · cases h
  · exact resolveRendezvous_readFreeW hrf h
  · exact resolveRendezvous_readFreeW hrf h
  · exact resolveRendezvous_readFreeW hrf h
  · exact resolveRendezvous_readFreeW hrf h
  · cases h

private theorem readFreeCodeW_split_rest {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, (∀ s ∈ xs, site signals s = Bool.false) →
      ReadFreeCodeW w lib signals (xs ++ ys) → ReadFreeCodeW w lib signals ys
  | [], _, _, h => h
  | x :: xs, ys, hl, h => by
    have hx := hl x List.mem_cons_self
    have rest := fun s hs => hl s (List.mem_cons_of_mem x hs)
    cases h with
    | stmt _ _ t => exact readFreeCodeW_split_rest rest t
    | branch hs => simp [hs] at hx
    | whileLoop hs => simp [hs] at hx
    | cut hs => simp [hs] at hx

/-- UNSIGNED (#2596). **ReadFree (`cutAfter`, Worker + library).** Every continuation of a
successful `cutAfter` on a `ReadFreeW w lib` cursor is again `ReadFreeW w lib` (covering both
source-resolved cuts and terminal action tails). -/
theorem cutAfter_readFree {w : Worker} {lib : Ops.Library} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    {n : Next (Except String Cursor)} (hrf : ReadFreeW w lib p)
    (h : p.cutAfter w layout f = .ok n) :
    Conts (ReadFreeW w lib) n := by
  have hrest : ReadFreeCodeW w lib p.signals p.rest := by
    have hsplit : ReadFreeCodeW w lib p.signals (p.code ++ p.rest) := by
      rw [← todo_split]; exact hrf
    exact readFreeCodeW_split_rest (code_local p) hsplit
  unfold cutAfter at h
  cases ht : p.terminal with
  | none =>
    rw [ht] at h
    cases hr : p.rest with
    | nil =>
      rw [hr] at h
      cases h
      trivial
    | cons s ss =>
      rw [hr] at h hrest
      exact resolveCut_readFree (q := start f ss p.signals) hrest h
  | some resolve =>
    rw [ht] at h
    cases hr : p.rest with
    | cons s ss => rw [hr] at h; cases h
    | nil =>
      rw [hr] at h
      obtain ⟨ops, -, hk⟩ := bind_ok h
      cases hk
      exact conts_mono (fun q' hq => by unfold ReadFreeW; rw [hq]; exact .nil)
        (emitActions_conts_todo_nil w.agent ops)

/-- UNSIGNED (#2596). **ReadFree (`Cursor.program`, with continuation preservation).**
Strengthens `Cursor.program_readFree` with the third conjunct: every continuation cursor of
`(Cursor.program w layout lib).next (.ok p) σ` is again `ReadFreeW w lib`. -/
theorem program_readFree_cont {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hrf : ReadFreeW w lib p) :
    (∀ σ, ((Cursor.program w layout lib).segment (.ok p)).reads σ = ∅) ∧
    (∀ {σ τ σ' : DistState}, DistState.SameLocal w.agent σ τ →
      ((Cursor.program w layout lib).segment (.ok p)).run σ = some σ' →
      (Cursor.program w layout lib).next (.ok p) τ =
        (Cursor.program w layout lib).next (.ok p) σ ∧
      ∃ τ', ((Cursor.program w layout lib).segment (.ok p)).run τ = some τ' ∧
        DistState.AgreesOn (((Cursor.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
        DistState.SameLocal w.agent σ' τ') ∧
    (∀ σ, Conts (ReadFreeW w lib) ((Cursor.program w layout lib).next (.ok p) σ)) := by
  have hbase := Cursor.program_readFree hk ha (layout := layout) hrf
  refine ⟨hbase.1, hbase.2, fun σ => ?_⟩
  dsimp only [Cursor.program, Bind.bind, Except.bind]
  cases haf : p.after w σ lib with
  | error _ => simp only [Except.toOption, Option.getD]; trivial
  | ok f =>
    cases hcut : p.cutAfter w layout f with
    | error _ => simp only [hcut, Except.toOption, Option.getD]; trivial
    | ok n =>
      simp only [hcut, Except.toOption, Option.getD]
      exact cutAfter_readFree hrf hcut

end Cursor

/-! ## 4. `Nested.program`: `ValidWork` emission & `ReadFree` continuation preservation -/

namespace Nested

/-- UNSIGNED (#2596). **ValidWork (`Nested.program` + `EmitWellFormed`).** Combines
`Nested.program_validWork` with `Cursor.cutAfter_validWork` to establish `EmitWellFormed w.agent`
on the emitted next event of `Nested.program`. -/
theorem program_validWork_emit {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hs : Expr.Scoped w.agent p.names) {σ τ : DistState}
    (hrun : ((Nested.program w layout lib).segment (.ok p)).run σ = some τ) :
    (∀ x, p.pending = some x → ∃ g t, w.thread = some (g, t) ∧ x.dst.space = .local w.cta t) ∧
      Cursor.EmitWellFormed w.agent ((Nested.program w layout lib).next (.ok p) σ) ∧
      ∃ f r, (Nested.walk w layout p lib).run (p.frame σ) = .ok (f, r) ∧ f.memory = τ ∧
        Expr.Scoped w.agent f.names ∧ Within w σ τ ∧
        (Nested.resume p r).cutAfter w layout f =
          .ok ((Nested.program w layout lib).next (.ok p) σ) ∧
        (∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) ∧
        Cursor.Conts (fun q' => Expr.Scoped w.agent q'.names)
          ((Nested.program w layout lib).next (.ok p) σ) := by
  obtain ⟨hpend, f, r, hwalk, hmem, hsc, hwi, hcut, hsite, hcont⟩ :=
    Nested.program_validWork hk ha hs hrun
  exact ⟨hpend, (Cursor.cutAfter_validWork hcut).1, f, r, hwalk, hmem, hsc, hwi, hcut, hsite, hcont⟩

/-- UNSIGNED (#2596). Spliced-branch read-free statements closed under all `Cursor.resolveCut`
arms (including signal-guarded `branch` and `whileLoop` cuts). Strengthens
`NestedReadFreeCodeW` by requiring read-free arms/bodies on signal-guarded branches and loops. -/
inductive ReadFreeBranchCodeW (w : Worker) (lib : Ops.Library) (signals : List Name) :
    List Statement → Prop
  | nil : ReadFreeBranchCodeW w lib signals []
  | stmt {s : Statement} {ss : List Statement} (hs : Cursor.site signals s = Bool.false)
      (hnb : (match s with
        | .branch _ yes no =>
          Macro.anyNestedList (Cursor.site signals) yes ||
            Macro.anyNestedList (Cursor.site signals) no
        | _ => Bool.false) = Bool.false)
      (hr : ∀ f, (stmtFx w s lib).reads f = ∅) (t : ReadFreeBranchCodeW w lib signals ss) :
      ReadFreeBranchCodeW w lib signals (s :: ss)
  | localBranch {c : Value} {yes no ss : List Statement}
      (hs : Cursor.site signals (.branch c yes no) = Bool.false)
      (hc : ∀ f, Expr.evalReads f c = ∅)
      (hr : ∀ f, (stmtFx w (.branch c yes no) lib).reads f = ∅)
      (hy : ReadFreeBranchCodeW w lib signals yes)
      (hn : ReadFreeBranchCodeW w lib signals no)
      (t : ReadFreeBranchCodeW w lib signals ss) :
      ReadFreeBranchCodeW w lib signals (.branch c yes no :: ss)
  | branchSite {c : Value} {yes no ss : List Statement}
      (hs : Cursor.site signals (.branch c yes no) = Bool.true)
      (hy : ReadFreeBranchCodeW w lib signals yes)
      (hn : ReadFreeBranchCodeW w lib signals no)
      (t : ReadFreeBranchCodeW w lib signals ss) :
      ReadFreeBranchCodeW w lib signals (.branch c yes no :: ss)
  | whileSite {c : Value} {body ss : List Statement}
      (hs : Cursor.site signals (.whileLoop c body) = Bool.true)
      (hb : ReadFreeBranchCodeW w lib signals body)
      (t : ReadFreeBranchCodeW w lib signals ss) :
      ReadFreeBranchCodeW w lib signals (.whileLoop c body :: ss)
  | cut {s : Statement} {ss : List Statement} (hs : Cursor.site signals s = Bool.true)
      (hb : ∀ c yes no, s ≠ .branch c yes no) (hw : ∀ c body, s ≠ .whileLoop c body)
      (t : ReadFreeBranchCodeW w lib signals ss) :
      ReadFreeBranchCodeW w lib signals (s :: ss)

/-- UNSIGNED (#2596). A cursor whose statements satisfy `ReadFreeBranchCodeW`. -/
def ReadFreeBranchW (w : Worker) (lib : Ops.Library) (p : Cursor) : Prop :=
  ReadFreeBranchCodeW w lib p.signals p.todo

theorem ReadFreeBranchCodeW.tail {w : Worker} {lib : Ops.Library} {signals : List Name}
    {s : Statement} {ss : List Statement} (h : ReadFreeBranchCodeW w lib signals (s :: ss)) :
    ReadFreeBranchCodeW w lib signals ss := by
  cases h <;> assumption

theorem ReadFreeBranchCodeW.append {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, ReadFreeBranchCodeW w lib signals xs →
      ReadFreeBranchCodeW w lib signals ys → ReadFreeBranchCodeW w lib signals (xs ++ ys)
  | [], _, _, hy => hy
  | _ :: _, _, hx, hy => by
    cases hx with
    | stmt hs hnb hr t => exact .stmt hs hnb hr (t.append hy)
    | localBranch hs hc hr h1 h2 t => exact .localBranch hs hc hr h1 h2 (t.append hy)
    | branchSite hs h1 h2 t => exact .branchSite hs h1 h2 (t.append hy)
    | whileSite hs hb t => exact .whileSite hs hb (t.append hy)
    | cut hs hb hw t => exact .cut hs hb hw (t.append hy)

/-- Every `ReadFreeBranchCodeW` statement list satisfies `NestedReadFreeCodeW`. -/
theorem ReadFreeBranchCodeW.toNestedReadFreeCodeW {w : Worker} {lib : Ops.Library}
    {signals : List Name} {ss : List Statement} (h : ReadFreeBranchCodeW w lib signals ss) :
    NestedReadFreeCodeW w lib signals ss := by
  induction h with
  | nil => exact .nil
  | stmt hs hnb hr _ ih => exact .stmt hs hnb hr ih
  | localBranch hs hc hr _ _ _ ihy ihn iht => exact .localBranch hs hc hr ihy ihn iht
  | branchSite hs _ _ _ _ _ iht => exact .site hs iht
  | whileSite hs _ _ _ iht => exact .site hs iht
  | cut hs _ _ _ ih => exact .site hs ih

/-- Every `ReadFreeBranchW` cursor satisfies `NestedReadFreeW`. -/
theorem ReadFreeBranchW.toNestedReadFreeW {w : Worker} {lib : Ops.Library} {p : Cursor}
    (h : ReadFreeBranchW w lib p) : NestedReadFreeW w lib p :=
  h.toNestedReadFreeCodeW

private theorem readFreeBranch_split_rest {w : Worker} {lib : Ops.Library} {signals : List Name} :
    ∀ {xs ys : List Statement}, (∀ s ∈ xs, Cursor.site signals s = Bool.false) →
      ReadFreeBranchCodeW w lib signals (xs ++ ys) → ReadFreeBranchCodeW w lib signals ys
  | [], _, _, h => h
  | x :: xs, ys, hl, h => by
    have hx := hl x List.mem_cons_self
    have rest := fun s hs => hl s (List.mem_cons_of_mem x hs)
    cases h with
    | stmt _ _ _ t => exact readFreeBranch_split_rest rest t
    | localBranch _ _ _ _ _ t => exact readFreeBranch_split_rest rest t
    | branchSite hs => simp [hs] at hx
    | whileSite hs => simp [hs] at hx
    | cut hs => simp [hs] at hx

private theorem guardCut_readFreeBranch {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {p : Addr} {reading : Frontend.SignalRegion.Reading}
    {mode : Dist.Mode} {n : Next (Except String Cursor)}
    (hrf : ReadFreeBranchCodeW w lib q.signals (s :: q.todo))
    (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (ReadFreeBranchW w lib) n := by
  obtain ⟨hsite, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok { q with todo := (if b then yes else no) ++ q.todo })
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  have hrest := hrf.tail
  have harms : ReadFreeBranchCodeW w lib q.signals yes ∧ ReadFreeBranchCodeW w lib q.signals no := by
    rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
    · cases hrf with
      | stmt hs => rw [hs] at hsite; cases hsite
      | localBranch hs => rw [hs] at hsite; cases hsite
      | branchSite _ hy hn => exact ⟨hy, hn⟩
      | cut _ hb => exact absurd rfl (hb _ _ _)
    · cases hrf with
      | stmt hs => rw [hs] at hsite; cases hsite
      | whileSite hs hb => exact ⟨hb.append (.whileSite hs hb .nil), .nil⟩
      | cut _ _ hw => exact absurd rfl (hw _ _)
  show ReadFreeBranchCodeW w lib q.signals ((if b then yes else no) ++ q.todo)
  cases b
  · exact harms.2.append hrest
  · exact harms.1.append hrest

private theorem atomCut_readFreeBranch {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {p : Addr} {scope sem : String} {delta : BitVec 32}
    {n : Next (Except String Cursor)} (hrf : ReadFreeBranchW w lib q)
    (h : q.atomCut s a p scope sem delta = some n) :
    Cursor.Conts (ReadFreeBranchW w lib) n := by
  obtain ⟨e, k, rfl, hw⟩ := Cursor.atomCut_workRuns h
  intro vs q' hq
  obtain ⟨htodo, hsig, -⟩ := hw vs q' hq
  unfold ReadFreeBranchW
  rw [htodo, hsig]
  exact hrf

private theorem loadAssign_readFreeBranch {w : Worker} {lib : Ops.Library} {signals : List Name}
    {dn : Name} {cs : List Index} {i : Int} (hcs : Params.indicesNames cs = [])
    {ss : List Statement} (hrf : ReadFreeBranchCodeW w lib signals ss) :
    ReadFreeBranchCodeW w lib signals (.assign (.index dn cs) (MemCut.literal i) :: ss) := by
  refine .stmt ?_ rfl (fun f => ?_) hrf
  · unfold MemCut.literal; split <;> rfl
  · have hs : stmtFx w (.assign (.index dn cs) (MemCut.literal i)) lib =
        stepFx (.assign (.index dn cs) (MemCut.literal i)) := by
      unfold MemCut.literal; split <;> rfl
    rw [hs]
    simp only [stepFx, Expr.stepReads, Cursor.evalReads_nil f _ (Cursor.literal_names i),
      Cursor.indexReads_nil f cs hcs, Set.union_empty]

private theorem resolveAtom_readFreeBranch_tail {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {r : Expr.Region} {value : Value} {scope sem : String}
    {n : Next (Except String Cursor)}
    (h0 : (do
      unless (Params.valueNames value).isEmpty do throw "expected a scalar atom_add value"
      let .integer delta ← Expr.eval (q.frame (.single default)) value
        | throw "expected an integer atom_add value"
      if let .assign (.unpack _) _ := s then throw "atom_add cannot unpack its result"
      let word := BitVec.ofInt 32 delta
      if let .assign (.index nm cs) _ := s then
        let .thread c _ t := a | throw "atomic result needs a thread"
        unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do
          throw "expected scalar result indices"
        let some (.region dst) := q.names.lookup nm | throw "unbound atomic result buffer"
        let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) cs)
        unless slot.axes.isEmpty && slot.dtype == VeriTile.Triton.TileDType.nat &&
            slot.base.space == Space.local c t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd a r.base scope sem word (fun old =>
            .ok {q with pending := some ⟨slot.base, old⟩})
          | throw "unsupported atom_add order or scope"
        return cut
      let some cut := q.atomCut s a r.base scope sem word
        | throw "unsupported atom_add order, scope or destination"
      return cut) = .ok n) :
    ReadFreeBranchCodeW w lib q.signals (s :: q.todo) → Cursor.Conts (ReadFreeBranchW w lib) n := by
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h0
  split at h0; swap; · cases h0
  obtain ⟨val, -, h0⟩ := Cursor.bind_ok h0
  cases val with
  | integer delta =>
    dsimp only at h0
    split at h0; · cases h0
    split at h0
    · split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      obtain ⟨subs, -, h0⟩ := Cursor.bind_ok h0
      obtain ⟨slot, -, h0⟩ := Cursor.bind_ok h0
      split at h0; swap; · cases h0
      split at h0
      · rename_i cut hcut
        cases h0
        intro hrf
        obtain ⟨_, kg, rfl, hk, -⟩ := Cursor.atomAdd_shape hcut
        intro vs x hx
        obtain ⟨old, hold⟩ := hk vs x hx
        cases hold
        exact hrf.tail
      · cases h0
    · split at h0
      · rename_i cut hcut
        cases h0
        intro hrf
        exact atomCut_readFreeBranch hrf.tail hcut
      · cases h0
  | _ => cases h0

open private resolveAtom from VeriTile.TileLang.Scale.Cursor in
private theorem resolveAtom_readFreeBranch {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hrf : ReadFreeBranchCodeW w lib q.signals (s :: q.todo))
    (h : resolveAtom q s a args layout = .ok n) :
    Cursor.Conts (ReadFreeBranchW w lib) n := by
  unfold resolveAtom at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨r, -, h⟩ := Cursor.bind_ok h
  split at h; · cases h
  split at h
  · split at h
    · exact resolveAtom_readFreeBranch_tail h hrf
    · cases h
  · split at h
    · exact resolveAtom_readFreeBranch_tail h hrf
    · cases h

open private resolveGuard from VeriTile.TileLang.Scale.Cursor in
private theorem resolveGuard_readFreeBranch {w : Worker} {lib : Ops.Library} {q : Cursor}
    {s : Statement} {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {cond : Value} {n : Next (Except String Cursor)}
    (hrf : ReadFreeBranchCodeW w lib q.signals (s :: q.todo))
    (h : resolveGuard q s a layout cond = .ok n) :
    Cursor.Conts (ReadFreeBranchW w lib) n := by
  obtain ⟨_, _, hg⟩ := Cursor.resolveGuard_to_guardCut h
  exact guardCut_readFreeBranch hrf hg

/-- UNSIGNED (#2596). **ReadFree (`resolveCut` on `ReadFreeBranchCodeW`).** Every admitted
`Cursor.resolveCut` arm preserves `ReadFreeBranchW w lib` on every continuation cursor. -/
theorem resolveCut_readFreeBranch {w : Worker} {lib : Ops.Library} {q : Cursor} {s : Statement}
    {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)}
    (hrf : ReadFreeBranchCodeW w lib q.signals (s :: q.todo))
    (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (ReadFreeBranchW w lib) n := by
  unfold Cursor.resolveCut at h
  split at h
  · exact resolveAtom_readFreeBranch hrf h
  · exact resolveAtom_readFreeBranch hrf h
  · exact resolveAtom_readFreeBranch hrf h
  · exact resolveGuard_readFreeBranch hrf h
  · exact resolveGuard_readFreeBranch hrf h
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveSt_keeps h)
  · obtain ⟨-, -, -, -, -, dn, cs, slot, k, -, -, -, -, hslot, -, rfl, hk, -⟩ :=
      Cursor.resolveLd_spec h
    intro vs x hx
    obtain ⟨cell, v, -, hv, rfl⟩ := hk vs x hx
    obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hv
    exact loadAssign_readFreeBranch (Cursor.memCell_indices hslot) hrf.tail
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveWait_keeps h)
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveWait_keeps h)
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveWait_keeps h)
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveWait_keeps h)
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveWait_keeps h)
  · exact Cursor.conts_mono (fun _ hq => by rw [hq]; exact hrf.tail) (Cursor.resolveWait_keeps h)
  · split at h
    · obtain ⟨_, _, _, _, _, _, -, -, -, hs⟩ := Cursor.resolvePutWarpVec_spec h
      refine Cursor.conts_mono (fun x hx => ?_) (Cursor.putVec_step_conts hs)
      rcases hx with ⟨k, v, rfl⟩ | rfl
      · exact hrf
      · exact hrf.tail
    · obtain ⟨_, _, _, _, _, -, -, -, hs⟩ := Cursor.resolvePutWarp_spec h
      refine Cursor.conts_mono (fun x hx => ?_) (Cursor.putCut_step_conts hs)
      rcases hx with ⟨k, v, rfl⟩ | rfl
      · exact hrf
      · exact hrf.tail
  · obtain ⟨_, _, _, _, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
    intro vs x hx
    cases hx
    unfold ReadFreeBranchW Cursor.barrierNext
    dsimp only
    split
    · exact hrf
    · exact hrf.tail
  · cases h
  · cases h
  · obtain ⟨x, -, -, ⟨m, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
    · intro vs q' hq; cases hq; exact hrf
    · intro vs q' hq; cases hq; unfold ReadFreeBranchW Cursor.withWords Cursor.rendezvousNext
      dsimp only; split
      · exact hrf
      · exact hrf.tail
  · obtain ⟨x, -, -, ⟨m, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
    · intro vs q' hq; cases hq; exact hrf
    · intro vs q' hq; cases hq; unfold ReadFreeBranchW Cursor.withWords Cursor.rendezvousNext
      dsimp only; split
      · exact hrf
      · exact hrf.tail
  · obtain ⟨x, -, -, ⟨m, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
    · intro vs q' hq; cases hq; exact hrf
    · intro vs q' hq; cases hq; unfold ReadFreeBranchW Cursor.withWords Cursor.rendezvousNext
      dsimp only; split
      · exact hrf
      · exact hrf.tail
  · obtain ⟨x, -, -, ⟨m, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
    · intro vs q' hq; cases hq; exact hrf
    · intro vs q' hq; cases hq; unfold ReadFreeBranchW Cursor.withWords Cursor.rendezvousNext
      dsimp only; split
      · exact hrf
      · exact hrf.tail
  · cases h

private theorem walkL_readFreeBranch {w : Worker} {lib : Ops.Library} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} :
    ∀ (l after : List Statement) (K : Walk),
      ReadFreeBranchCodeW w lib signals l →
      ReadFreeBranchCodeW w lib signals after →
      (∀ f g r, K.run f = .ok (g, r) → ReadFreeBranchCodeW w lib signals r) →
      ∀ f g r, (walkL w signals chk l after K lib).run f = .ok (g, r) →
        ReadFreeBranchCodeW w lib signals r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    have hst : ReadFreeBranchCodeW w lib signals ss := hl.tail
    have hss : ∀ f' g' r', (walkL w signals chk ss after K lib).run f' = .ok (g', r') →
        ReadFreeBranchCodeW w lib signals r' :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
        hst hafter hK
    have hrun' : (walkS w signals chk s (ss ++ after)
        (walkL w signals chk ss after K lib) lib).run f = .ok (g, r) := hrun
    cases hl with
    | @stmt s _ hs hnb _ _ =>
      cases s
      case branch c yes no =>
        simp only [walkS, hs, hnb, Bool.false_eq_true, ↓reduceIte, Walk.seq] at hrun'
        obtain ⟨g₁, -, hrun'⟩ := Expr.bind_ok hrun'
        exact hss g₁ g r hrun'
      all_goals
        simp only [walkS, plain, hs, Bool.false_eq_true, ↓reduceIte] at hrun'
        split at hrun'
        · cases hrun'
        · obtain ⟨g₁, -, hrun'⟩ := Expr.bind_ok hrun'
          exact hss g₁ g r hrun'
    | @localBranch c yes no _ hs _ _ hy hno _ =>
      simp only [walkS, hs, Bool.false_eq_true, ↓reduceIte] at hrun'
      split at hrun'
      · obtain ⟨v, -, hrun'⟩ := Expr.bind_ok hrun'
        cases v with
        | boolean b =>
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hno (hst.append hafter) hss f g r hrun'
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hy (hst.append hafter) hss f g r hrun'
        | _ => cases hrun'
      · obtain ⟨g₁, -, hrun'⟩ := Expr.bind_ok hrun'
        exact hss g₁ g r hrun'
    | @branchSite c yes no _ hs hy hno ht =>
      simp only [walkS, hs, ↓reduceIte, Walk.leaf] at hrun'
      obtain ⟨-, -, hpair⟩ := Walk.map_ok hrun'
      have hpair' : (f, Statement.branch c yes no :: (ss ++ after)) = (g, r) := hpair
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair'
      exact .branchSite hs hy hno (ht.append hafter)
    | @whileSite c body _ hs hb ht =>
      simp only [walkS, plain, hs, ↓reduceIte, Walk.leaf] at hrun'
      obtain ⟨-, -, hpair⟩ := Walk.map_ok hrun'
      have hpair' : (f, Statement.whileLoop c body :: (ss ++ after)) = (g, r) := hpair
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair'
      exact .whileSite hs hb (ht.append hafter)
    | @cut s _ hs hb hw ht =>
      cases s
      case branch c yes no => exact absurd rfl (hb c yes no)
      case whileLoop c body => exact absurd rfl (hw c body)
      all_goals
        simp only [walkS, plain, hs, ↓reduceIte, Walk.leaf] at hrun'
        obtain ⟨-, -, hpair⟩ := Walk.map_ok hrun'
        have hpair' : (f, _ :: (ss ++ after)) = (g, r) := hpair
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair'
        exact .cut hs hb hw (ht.append hafter)

private theorem walk_readFreeBranch {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hrf : ReadFreeBranchW w lib p) {f g : Expr.Frame} {r : List Statement}
    (hwalk : (Nested.walk w layout p lib).run f = .ok (g, r)) :
    ReadFreeBranchCodeW w lib p.signals r := by
  unfold Nested.walk at hwalk
  split at hwalk
  · obtain ⟨g₁, -, hwalk⟩ := Expr.bind_ok hwalk
    refine walkL_readFreeBranch p.todo [] _ hrf .nil (fun f' g' r' hl => ?_) g₁ g r hwalk
    obtain ⟨-, -, hpair⟩ := Walk.map_ok hl
    have hpair' : (f', []) = (g', r') := hpair
    obtain ⟨-, rfl⟩ := Prod.mk.inj hpair'
    exact .nil
  · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hwalk
    have hpair' : (g₀, p.rest) = (g, r) := hpair
    obtain ⟨-, rfl⟩ := Prod.mk.inj hpair'
    have hsplit : ReadFreeBranchCodeW w lib p.signals (p.code ++ p.rest) := by
      rw [← Cursor.todo_split]; exact hrf
    exact readFreeBranch_split_rest (Cursor.code_local p) hsplit

private theorem resume_cutAfter_readFreeBranch {w : Worker} {lib : Ops.Library} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {r : List Statement}
    {n : Next (Except String Cursor)} (hrf : ReadFreeBranchCodeW w lib p.signals r)
    (hsite : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true)
    (hcut : (Nested.resume p r).cutAfter w layout f = .ok n) :
    Cursor.Conts (ReadFreeBranchW w lib) n := by
  have hrest : (Nested.resume p r).rest = r := by
    cases r with
    | nil => rfl
    | cons s ss =>
      show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
      exact List.dropWhile_cons_of_neg (by simp [hsite s ss rfl])
  unfold Cursor.cutAfter at hcut
  rw [hrest] at hcut
  cases ht : (Nested.resume p r).terminal with
  | none =>
    rw [ht] at hcut
    cases r with
    | nil =>
      cases hcut
      trivial
    | cons s ss =>
      exact resolveCut_readFreeBranch (q := Cursor.start f ss p.signals) hrf hcut
  | some resolve =>
    rw [ht] at hcut
    cases r with
    | cons s ss => cases hcut
    | nil =>
      obtain ⟨ops, -, hk⟩ := Cursor.bind_ok hcut
      cases hk
      exact Cursor.conts_mono (fun q' hq => by unfold ReadFreeBranchW; rw [hq]; exact .nil)
        (Cursor.emitActions_conts_todo_nil w.agent ops)

/-- UNSIGNED (#2596). **ReadFree (`Nested.program`, with continuation preservation).**
Under the stronger premise `ReadFreeBranchW w lib p` (which implies `NestedReadFreeW`),
restates `Nested.program_readFree` and adds that every continuation cursor satisfies
`ReadFreeBranchW w lib`, and hence `NestedReadFreeW w lib`. -/
theorem program_readFree_cont {w : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    (hk : ContractsSoundAt w lib) (ha : AllocsScoped w) {p : Cursor}
    (hrf : ReadFreeBranchW w lib p) :
    (∀ σ, ((Nested.program w layout lib).segment (.ok p)).reads σ = ∅) ∧
    (∀ {σ τ σ' : DistState}, DistState.SameLocal w.agent σ τ →
      ((Nested.program w layout lib).segment (.ok p)).run σ = some σ' →
      (Nested.program w layout lib).next (.ok p) τ =
        (Nested.program w layout lib).next (.ok p) σ ∧
      ∃ τ', ((Nested.program w layout lib).segment (.ok p)).run τ = some τ' ∧
        DistState.AgreesOn (((Nested.program w layout lib).segment (.ok p)).writes σ) σ' τ' ∧
        DistState.SameLocal w.agent σ' τ') ∧
    (∀ σ, Cursor.Conts (ReadFreeBranchW w lib) ((Nested.program w layout lib).next (.ok p) σ)) ∧
    (∀ σ, Cursor.Conts (NestedReadFreeW w lib) ((Nested.program w layout lib).next (.ok p) σ)) := by
  have hbase := Nested.program_readFree hk ha (layout := layout) hrf.toNestedReadFreeW
  have hcont : ∀ σ, Cursor.Conts (ReadFreeBranchW w lib)
      ((Nested.program w layout lib).next (.ok p) σ) := fun σ => by
    dsimp only [Nested.program, Bind.bind, Except.bind]
    cases hw : (Nested.walk w layout p lib).run (p.frame σ) with
    | error _ => simp only [Except.toOption, Option.getD]; trivial
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      cases hcut : (Nested.resume p r).cutAfter w layout f with
      | error _ => simp only [hcut, Except.toOption, Option.getD]; trivial
      | ok n =>
        simp only [hcut, Except.toOption, Option.getD]
        exact resume_cutAfter_readFreeBranch (walk_readFreeBranch hrf hw)
          (Nested.walk_cut_lib hw).2 hcut
  exact ⟨hbase.1, hbase.2, hcont,
    fun σ => Cursor.conts_mono (fun _ hq => hq.toNestedReadFreeW) (hcont σ)⟩

end Nested

/-! ## Axiom cleanliness audit for every public theorem -/

#axiomsClean VeriTile.TileLang.Scale.Cursor.CutValid.toEmitWellFormed
#axiomsClean VeriTile.TileLang.Scale.Cursor.emitActions_emitWellFormed
#axiomsClean VeriTile.TileLang.Scale.Cursor.emitActions_conts_todo_nil
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveAtom_indexed_workRuns
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_atomAdd_indexed_workRuns
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveAtom_indexed_validWorkW
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_validWork
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfter_validWork
#axiomsClean VeriTile.TileLang.Scale.Cursor.program_validWork_emit
#axiomsClean VeriTile.TileLang.Scale.Cursor.loadAssign_readFreeW
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfter_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.program_readFree_cont
#axiomsClean VeriTile.TileLang.Scale.Nested.program_validWork_emit
#axiomsClean VeriTile.TileLang.Scale.Nested.ReadFreeBranchCodeW.tail
#axiomsClean VeriTile.TileLang.Scale.Nested.ReadFreeBranchCodeW.append
#axiomsClean VeriTile.TileLang.Scale.Nested.ReadFreeBranchCodeW.toNestedReadFreeCodeW
#axiomsClean VeriTile.TileLang.Scale.Nested.ReadFreeBranchW.toNestedReadFreeW
#axiomsClean VeriTile.TileLang.Scale.Nested.resolveCut_readFreeBranch
#axiomsClean VeriTile.TileLang.Scale.Nested.program_readFree_cont

end VeriTile.TileLang.Scale
