import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.tilelang.moe.all_to_all_single_2d.Kernels

/-! UNSIGNED (#2596). Witnesses of the step 2.6 Cursor metatheorems
(`VeriTile/TileLang/Scale/CursorMeta.lean`) on the verbatim D1 send quotation
`sendProgram`: every hypothesis of `next_readFree` and `next_workRuns` holds
for the cursor started on the last two statements of its per-target loop body, the CTA
barrier `T.sync_threads()` and the thread-0 flag store `if tx == 0: T.st(sync_flags[rank], …)`.

The CTA cursor cuts at the barrier. Its next segment, the flag-store branch, is refused for
every `tx`: the nested `T.st` is a communication site inside local control flow, which
`Cursor.localPrefix` refuses (the DL-89 boundary). So `next_frame` has no D1 witness here.

The guard and atomic cuts are applied to hand-written statements over D1's `sync_flags`
region, because the quotation itself polls with `T.wait_eq`, not with a source guard. -/

namespace VeriTile.Bench.TileScaleAllToAllSingle2D.CursorMetaWitness
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleAllToAllSingle2D (sendProgram)

/-- The body of the per-target loop `for tgt_rank in T.serial(bx, world_size, NUM_SM)`. -/
def targetBody : List Statement :=
  match sendProgram.definition with
  | .factory _ _ ⟨_, _, [.kernel _ _ [_, _, _, .loop _ _ _ body]]⟩ _ => body
  | _ => []

/-- Its last two statements: the CTA barrier and the thread-0 flag store. -/
def barrierAndStore : List Statement := targetBody.drop 5

def barrier : Statement := .invoke `T.sync_threads []

def flagStore : Statement :=
  .branch (.binary .eq (.ident `tx) (.integer 0))
    [.invoke `T.st [.pos (.index `sync_flags [.atIndex (.ident `rank)]), .pos (.integer 1),
      .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
      .keyword `dst_pe (.ident `tgt_rank)]] []

theorem barrierAndStore_eq : barrierAndStore = [barrier, flagStore] := by rfl

private def cta : Cta := ⟨0, [0]⟩

def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }

theorem allocsScoped : AllocsScoped ctx := by simp [AllocsScoped, ctx]

private def flag : Addr := ⟨.global 0, ⟨"sync_flags"⟩, 0⟩

/-- Thread 1 of rank 0, sending to rank 1. -/
private def input : Expr.Frame :=
  { memory := .single default,
    names := [(`tx, .integer 1), (`rank, .integer 0), (`tgt_rank, .integer 1), (`i, .integer 0),
      (`sync_flags, .region ⟨flag, Expr.denseAxes [2], .int, Bool.false⟩)],
    fixed := [`sync_flags], floats := none }

def signals : List Name := [`sync_flags]

/-- The cursor at the barrier of the D1 send loop body. -/
def pc : Cursor := Cursor.start input barrierAndStore signals

/-- The continuation after the barrier: the flag-store branch. -/
def afterBarrier : Cursor := Cursor.start input [flagStore] signals

/-! ## ReadFree -/

private theorem flagStore_reads (f : Expr.Frame) : (stmtFx ctx flagStore).reads f = ∅ := by
  obtain ⟨e, he⟩ : ∃ e, contractFor ctx f (.invoke `T.st
      [.pos (.index `sync_flags [.atIndex (.ident `rank)]), .pos (.integer 1),
       .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
       .keyword `dst_pe (.ident `tgt_rank)]) (Worker.agent ctx) = .error e := ⟨_, by rfl'⟩
  simp only [flagStore, stmtFx, Fx.cond, Expr.evalReads, Set.union_empty, Set.empty_union]
  split
  · rename_i x _
    cases x with
    | boolean b =>
      cases b
      · simp [stmtsFx, Fx.ok]
      · simp only [if_true, stmtsFx, Fx.seq, stmtFx, invokeFx, he, Set.empty_union]
        split <;> rfl
    | _ => simp [Fx.fail]
  · rfl

/-- The D1 barrier-and-store cursor is read-free. -/
theorem pc_readFree : pc.ReadFree ctx := by
  rw [Cursor.ReadFree, show pc.todo = [barrier, flagStore] from barrierAndStore_eq]
  refine .cut (by rfl') (fun _ _ _ h => by cases h) (fun _ _ h => by cases h)
    (.stmt (by rfl') flagStore_reads .nil)

/-- **ReadFree on D1.** The barrier cut and the flag-store segment are the same in every state
with the same local state of the CTA, whatever the memory holds. -/
theorem pc_next_local {σ τ : DistState} (hl : DistState.SameLocal (.cta ctx.cta) σ τ) :
    pc.next ctx τ = pc.next ctx σ :=
  ((Cursor.next_readFree allocsScoped pc_readFree).2.1 hl (f := pc.frame σ) (by rfl')).1

/-! ## WorkRuns and Frame -/

theorem pc_next (σ : DistState) :
    pc.next ctx σ = .ok (some (barrier, afterBarrier)) := by rfl'

/-- **WorkRuns on D1.** The cut is the barrier, with an empty local prefix; the continuation
is the flag store; and the source run is the run of the barrier and the store. -/
theorem pc_workRuns (σ : DistState) :
    pc.code = [] ∧ pc.todo = pc.code ++ barrier :: afterBarrier.todo ∧
      Cursor.site pc.signals barrier = Bool.true := by
  obtain ⟨f, -, -, -, h1, h2, -⟩ := Cursor.next_workRuns (pc_next σ)
  exact ⟨by rfl', h1, h2⟩

/-- CANDIDATE restatement: the flag-store segment is refused, since its `T.st` is a
communication site nested inside local control flow. -/
theorem afterBarrier_after (σ : DistState) :
    afterBarrier.after ctx σ = .error "nested communication site inside local control flow" := by
  rfl'

/-- **Refusal is state-independent on D1.** The flag-store step is refused the same way in every
state, so `hag` and `hl` are not used. This is not an instance of `next_frame`: D1 has no
`next_frame` witness while the generic Cursor refuses nested sites (DL-89). -/
theorem afterBarrier_frame {σ τ : DistState}
    (hag : DistState.AgreesOn ((afterBarrier.segment ctx).reads σ) σ τ)
    (hl : DistState.SameLocal (.cta ctx.cta) σ τ) :
    afterBarrier.next ctx τ = afterBarrier.next ctx σ :=
  by unfold Cursor.next; rw [afterBarrier_after, afterBarrier_after]

/-! ## ValidWork, on hand-written cuts over D1's flag region -/

private def poll : Statement :=
  .whileLoop (.binary .lt (.ident `i) (.index `sync_flags [.atIndex (.ident `rank)]))
    [.update (.variable `i) .add (.integer 1)]

private def bump : Statement :=
  .invoke `T.atom_add [.pos (.index `sync_flags [.atIndex (.ident `rank)]), .pos (.integer 1)]

private def a : Agent := .cta cta

theorem poll_cut : ∃ n, afterBarrier.guardCut poll a flag .int32 .plain = .ok n := ⟨_, by rfl'⟩

theorem bump_cut : ∃ n, afterBarrier.atomCut bump a flag "gpu" "release" 1 = some n := ⟨_, by rfl'⟩

/-- **ValidWork on D1's flag.** The poll emits one load of the flag by the CTA, and every
continuation keeps the declared signals. -/
theorem poll_valid : ∃ n k, afterBarrier.guardCut poll a flag .int32 .plain = .ok n ∧
    n = .emitGroup ⟨a, .access .load flag .plain, .noValue⟩ [] k ∧
    Cursor.Conts (fun q => q.signals = signals) n := by
  obtain ⟨n, h⟩ := poll_cut
  obtain ⟨-, -, ⟨k, rfl⟩, hc⟩ := Cursor.guardCut_validWork h
  exact ⟨_, k, h, rfl, fun vs x hx => (hc vs x hx).1.1⟩

/-- The atomic bump emits one update of the flag by the CTA. -/
theorem bump_valid : ∃ n, afterBarrier.atomCut bump a flag "gpu" "release" 1 = some n ∧
    Cursor.CutValid a flag n := by
  obtain ⟨n, h⟩ := bump_cut
  exact ⟨n, h, (Cursor.atomCut_validWork h).1⟩

end VeriTile.Bench.TileScaleAllToAllSingle2D.CursorMetaWitness
