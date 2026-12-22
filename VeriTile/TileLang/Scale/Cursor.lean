import VeriTile.TileLang.Exec.SegmentSeq
import VeriTile.Dist.Frontend.SignalRegion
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

namespace Cursor

def start (f : Expr.Frame) (code : List Statement) : Cursor :=
  ⟨f.names, f.fixed, f.floats, code⟩

def frame (p : Cursor) (σ : DistState) : Expr.Frame :=
  ⟨σ, p.names, p.fixed, p.floats⟩

/-- Classify the cut only. Admission and argument checking belong to the
primitive's lowerer. A local copy without a peer stays in the segment. -/
def site : Statement → Bool
  | .assign _ (.call `T.atom_add _) => true
  | .invoke `T.copy args => args.any fun
      | .keyword n _ => n == `src_pe || n == `dst_pe
      | _ => false
  | s@(.invoke n _) => Elab.isSyncCall s ||
      [`T.ld, `T.st, `T.atom_add, `T.atomic_add, `T.put_block, `T.put_warp,
       `T.wait_eq, `T.wait_ne, `T.wait_ge, `T.wait_le, `T.wait_gt, `T.wait_lt,
       `T.multimem_ld_reduce, `T.multimem_st, `T.barrier_blocks, `T.sync_blocks].contains n
  | _ => false

def code (p : Cursor) := p.todo.takeWhile fun s => !site s

def rest (p : Cursor) := p.todo.dropWhile fun s => !site s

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
  | s :: ss => return some (s, start f ss)

theorem next_determine {ctx : Context} {p : Cursor} (ha : AllocsScoped ctx)
    {σ τ : DistState} (hag : DistState.AgreesOn ((p.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal (.cta ctx.cta) σ τ) {f : Expr.Frame}
    (h : p.after ctx σ = .ok f) : p.next ctx τ = p.next ctx σ := by
  obtain ⟨υ, hυ, -⟩ := after_determine ha hag hl h
  simp only [next, h, hυ, bind, Except.bind]
  cases p.rest <;> rfl

end Cursor
end VeriTile.TileLang.Scale
