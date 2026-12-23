import VeriTile.TileLang.Exec.SegmentSeq
import VeriTile.Dist.Frontend.SignalRegion
import VeriTile.TileLang.Scale.CursorEvent
import VeriTile.TileLang.DSL.Elab

/-! UNSIGNED (#2637). CTA cursor for a specialized TileScale statement stream.
A cut retains the source site for lowering, not an event inferred from its name.
The caller supplies the current memory on every visit. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Only the lexical part of a frame crosses a communication site. -/
structure Cursor where
  names : List (Name × Expr.Scalar)
  fixed : List Name
  floats : Option Expr.Floats
  todo : List Statement
  signals : List Name := []

namespace Cursor

def start (f : Expr.Frame) (code : List Statement) (signals : List Name := []) : Cursor :=
  ⟨f.names, f.fixed, f.floats, code, signals⟩

def frame (p : Cursor) (σ : DistState) : Expr.Frame :=
  ⟨σ, p.names, p.fixed, p.floats⟩

/-- Classify the cut only. Admission and argument checking belong to the
primitive's lowerer. A local copy without a peer stays in the segment. -/
def site (signals : List Name) : Statement → Bool
  | .branch cond .. | .whileLoop cond _ => (Params.valueRefs cond).any signals.contains
  | .assign _ (.call `T.atom_add _) => Bool.true
  | .invoke `T.copy args => args.any fun
      | .keyword n _ => n == `src_pe || n == `dst_pe
      | _ => Bool.false
  | s@(.invoke n _) => Elab.isSyncCall s ||
      [`T.ld, `T.st, `T.atom_add, `T.atomic_add, `T.put_block, `T.put_warp,
       `T.wait_eq, `T.wait_ne, `T.wait_ge, `T.wait_le, `T.wait_gt, `T.wait_lt,
       `T.multimem_ld_reduce, `T.multimem_st, `T.barrier_blocks, `T.sync_blocks].contains n
  | _ => Bool.false

def code (p : Cursor) := p.todo.takeWhile fun s => !site p.signals s

def rest (p : Cursor) := p.todo.dropWhile fun s => !site p.signals s

/-- The initial memory of the template is ignored by `ofTileStmts`. -/
noncomputable def segment (ctx : Context) (p : Cursor) : Segment :=
  Segment.ofTileStmts ctx (p.frame (.single default)) p.code

theorem segment_sound {ctx : Context} {p : Cursor} (ha : AllocsScoped ctx)
    (hs : Expr.Scoped (.cta ctx.cta) p.names) : (p.segment ctx).FootprintSound :=
  Segment.ofTileStmts_footprintSound ctx _ _ (contractsSound ctx) ha hs

/-- Recover the full post-segment frame from the *pre*-segment state. A
failure is distinct from reaching the end of a successful source stream. -/
noncomputable def after (ctx : Context) (p : Cursor) (σ : DistState) : Except String Expr.Frame :=
  execStmts ctx (p.frame σ) p.code

theorem after_memory (ctx : Context) (p : Cursor) (σ : DistState) :
    (p.segment ctx).run σ = (p.after ctx σ).toOption.map (·.memory) := rfl

/-- The continuation sees identical scalar bindings, regions, fixed names and
floating semantics when the segment's input reads and agent-local state agree. -/
theorem after_determine {ctx : Context} {p : Cursor} (ha : AllocsScoped ctx)
    {σ τ : DistState} (hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal (.cta ctx.cta) σ τ) {f : Expr.Frame}
    (h : p.after ctx σ = .ok f) :
    ∃ υ, p.after ctx τ = .ok {f with memory := υ} ∧
      DistState.AgreesOn ((p.segment ctx).writes σ) f.memory υ ∧
      DistState.SameLocal (.cta ctx.cta) f.memory υ := by
  have hs := stmtsFx_sound ctx (contractsSound ctx) ha p.code
  unfold after at h ⊢
  rw [← stmtsFx_run] at h ⊢
  exact (hs.determine (p.frame σ) τ hag hl).2.2 f h

/-- The head of `rest` is the unevaluated communication site. The tail starts
in the recovered lexical environment. Lowering and scheduling are separate. -/
noncomputable def next (ctx : Context) (p : Cursor) (σ : DistState) :
    Except String (Option (Statement × Cursor)) := do
  let f ← p.after ctx σ
  match p.rest with
  | [] => return none
  | s :: ss => return some (s, start f ss p.signals)

theorem next_determine {ctx : Context} {p : Cursor} (ha : AllocsScoped ctx)
    {σ τ : DistState} (hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal (.cta ctx.cta) σ τ) {f : Expr.Frame}
    (h : p.after ctx σ = .ok f) : p.next ctx τ = p.next ctx σ := by
  obtain ⟨υ, hυ, -⟩ := after_determine ha hag hl h
  simp only [next, h, hυ, bind, Except.bind]
  cases p.rest <;> rfl

/-- Resolve a projected signed flag in a temporary frame containing only the
event's result. Even for an indirect subscript, accept only an expression
whose complete read footprint is the single resolved address. -/
noncomputable def guardValue (q : Cursor) (p : Addr) (reading : Frontend.SignalRegion.Reading)
    (cond : Value) (old : VeriTile.Triton.MemCell) : Except String Bool := by
  classical
  exact do
    let cell ← reading.toStorage "guard" old
    let f := q.frame ((DistState.single default).putCell p cell)
    unless Expr.evalReads f cond = {p} do throw "guard must read exactly one signal word"
    let .boolean b ← Expr.eval f cond | throw "expected a boolean guard"
    return b

/-- Reconstructing a one-word guard from the reported load is exact on
any typed memory in which that word has the returned storage value. -/
theorem guardValue_of_eval (q : Cursor) (p : Addr) (reading : Frontend.SignalRegion.Reading)
    (cond : Value) (old : VeriTile.Triton.MemCell) (σ : DistState) (b : Bool)
    (hread : reading.toStorage "guard" old = .ok (σ.cell p))
    (hone : Expr.evalReads (q.frame σ) cond = {p})
    (heval : Expr.eval (q.frame σ) cond = .ok (.boolean b)) :
    q.guardValue p reading cond old = .ok b := by
  let τ := (DistState.single default).putCell p (σ.cell p)
  have hag : DistState.AgreesOn (Expr.evalReads (q.frame σ) cond) σ τ := by
    rw [hone]
    intro x hx
    obtain rfl : x = p := hx
    simp [τ]
  obtain ⟨hv, hr⟩ := Expr.eval_congr (q.frame σ) τ cond hag
  have hv' : Expr.eval (q.frame τ) cond = .ok (.boolean b) := hv.trans heval
  have hr' : Expr.evalReads (q.frame τ) cond = {p} := hr.trans hone
  simp only [guardValue, hread, bind, Except.bind, ← show τ =
    (DistState.single default).putCell p (σ.cell p) from rfl, hr', if_true, pure, Except.pure, hv']

/-- A resolved signal guard consumes one load. A successful loop iteration
returns to the same source guard, so the next test has a new load. Only a
unit-increment scalar counter against an indexed signal bound is admitted. -/
noncomputable def guardCut (q : Cursor) (s : Statement) (a : Agent) (p : Addr)
    (reading : Frontend.SignalRegion.Reading) (mode : Dist.Mode) :
    Except String (Next (Except String Cursor)) := do
  unless site q.signals s do throw "undeclared signal guard"
  let (cond, yes, no) ← match s with
    | .branch cond yes no => pure (cond, yes, no)
    | .whileLoop cond body => do
      let .binary .lt (.ident i) (.index n _) := cond | throw "expected a counter signal guard"
      unless q.signals.contains n do throw "expected a signal bound"
      let _ ← counterShape (.binary .lt (.ident i) (.integer 0)) body
      pure (cond, body ++ [s], [])
    | _ => throw "expected a signal guard"
  return CursorEvent.signalGuard a p mode (q.guardValue p reading cond) fun b =>
    .ok {q with todo := (if b then yes else no) ++ q.todo}

/-- A statement discards the old word. A scalar binding gets the actual
old word in the supported int32 range. The event layer retains all 32 bits.
Indexed return destinations need a separate store and are refused here. -/
noncomputable def atomCut (q : Cursor) (s : Statement) (a : Agent) (p : Addr)
    (scope sem : String) (delta : BitVec 32) :
    Option (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.atom_add _ => CursorEvent.atomAdd a p scope sem delta fun _ => .ok q
  | .assign (.variable n) (.call `T.atom_add _) =>
    CursorEvent.atomAdd a p scope sem delta fun old => do
      unless old.toNat < 2^31 do throw "atom_add result outside signed int32"
      let f ← Expr.step (q.frame (.single default)) (.assign (.variable n) (.integer old.toNat))
      return start f q.todo q.signals
  | _ => none

end Cursor
end VeriTile.TileLang.Scale
