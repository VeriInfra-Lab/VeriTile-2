import VeriTile.TileLang.Scale.WriteFootprint
import VeriTile.Meta.StatementAudit

/-! #2804 P17 (for K23, #2597). The name-level write footprint on a small program.

Two global buffers of rank `0` are in scope: `out`, which the body stores to, and `counts`,
which it only reads. `storeNamesL` computes `[out]`, so the bound `StoreCells` contains the
written cell and no `counts` cell (`counts_not_storeCells`): the bound is tight on the global
cells. With the per-thread library, no segment at that cursor writes a `counts` cell, for every
thread, fill plan, layout and state (`counts_frame`), with no premise left. `AccessibleAt`
cannot separate the two: both are own-rank global cells.

Negative cases: a builder that writes a buffer none of its operands names is not
`BuilderStores`; a call's source operand counts as a store name (the documented shortcut); a
load event writes no cell.

P17b: every continuation of the program's cut at the cursor stores only to `out`
(`cursor_next_todo`, from `Unroll.program_next_todo`); the name half's coverage is computed.
That cursor has no cut site, so `cursor_next_todo2` repeats it at a cursor that starts with a
`T.sync_threads()` cut.

P17c: with `out` pinned, no segment at the cursor writes a `counts` cell, for every library
(`counts_cells`, from `Unroll.program_segment_cells`).

#3001 review F1: a pin is a lookup, not a fixed name. At `cursorT`, `tx` is bound by an
assignment before the segment (as K23's `tidL` binds it) and is not fixed, yet it is pinned
(`tx_pinned`), so every global write of the segment is the cell `out[tx]` at a frame where `tx`
is `1` (`tx_cells`). Controls: the old premise, which needed every pinned name fixed, is false
there (the review's probe A, `tx_not_fixed`); code that rebinds `tx` is not `NoPinBind`.

P17d: a real `T.barrier_blocks(bar)` cut of thread `1` on rank `0`, with a global base, is its
first word release, on rank `1` (`release_eq`). The dispatch lemma gives its member a home
write and no initiation (`release_members`); every member of every group of that site writes
only `bar` cells (`release_bar`). Control: the written word is not in the base's own space, so
the peer disjunct of `WriteHome` is needed (`release_peer`); `T.atom_add` and `T.put_warp`
are outside the dispatch (`namesCut`). -/

namespace TileScaleWriteFootprintTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-- A dense int32 global tensor of rank `0`. -/
def view (region : String) : Expr.Region :=
  { base := ⟨.global 0, ⟨region⟩, 0⟩, axes := Expr.denseAxes [4], dtype := .int }

/-- `out` is stored to, `counts` only read. -/
def names : List (Name × Expr.Scalar) :=
  [(`out, .region (view "out")), (`counts, .region (view "counts"))]

/-- `out[0] = counts[0]`. -/
def body : List Statement :=
  [.assign (.index `out [.atIndex (.integer 0)]) (.index `counts [.atIndex (.integer 0)])]

/-- The store names are computed: only `out`. -/
example : Statement.storeNamesL body = [`out] := rfl

/-- The written cell is in the bound. -/
example : (view "out").base ∈ Unroll.StoreCells names (Statement.storeNamesL body) :=
  .inl ⟨`out, by decide, view "out", by simp [names], rfl, rfl⟩

/-- Tight: no `counts` cell is in the bound. -/
theorem counts_not_storeCells (o : Nat) :
    (⟨.global 0, ⟨"counts"⟩, o⟩ : Addr) ∉ Unroll.StoreCells names (Statement.storeNamesL body) := by
  rintro (⟨n, hn, r, hm, -, hr⟩ | h)
  · have hb : Statement.storeNamesL body = [`out] := rfl
    have hn' : n = `out := by rw [hb] at hn; simpa using hn
    subst hn'
    simp only [names, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq, List.not_mem_nil,
      or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨h, -⟩
    · simp [view] at hr
    · exact absurd h (by decide)
  · exact h 0 rfl

/-- The cursor with these names and this body. -/
def cursor : Cursor := { names := names, fixed := [], floats := none, todo := body }

/-- (1) with no premise: no segment of any thread at `cursor`, with the per-thread library,
writes a `counts` cell, in every state. -/
theorem counts_frame (ctx : Worker) (mode : VeriTile.TileLang.Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ : DistState) (o : Nat) :
    (⟨.global 0, ⟨"counts"⟩, o⟩ : Addr) ∉
      ((Unroll.program ctx layout (Ops.threadLibraryAt mode support R plan)).segment
        (.ok cursor)).writes σ :=
  fun h => counts_not_storeCells o
    (Unroll.program_segment_writes_thread ctx mode support R plan layout cursor σ _ h)

/-! Negative cases. -/

/-- A builder that writes a `counts` cell whatever its operands is not `BuilderStores` for a
bound that excludes `counts`: the property is not vacuous. -/
noncomputable def strayWriter : Ops.Builder := fun a _ _ =>
  .ok (Ops.writeContract a True ∅ {(view "counts").base} fun f p => f p)

example (a : Agent) (σ : DistState) :
    ¬ BuilderStores (fun p => p.region ≠ ⟨"counts"⟩) a strayWriter := fun h =>
  h [] default _ (fun _ _ _ _ _ _ hm => by simp at hm) rfl σ _ rfl rfl

/-- The shortcut: a call's source operand is a store name too. -/
example : Statement.storeNames (.invoke `T.copy [.pos (.ident `src), .pos (.ident `dst)]) =
    [`src, `dst] := rfl

/-- A store writes its cell; a load writes none. -/
example (p : Addr) (m : VeriTile.Dist.Mode) : (Event.access .store p m).writeCells = {p} := rfl
example (p : Addr) (m : VeriTile.Dist.Mode) : (Event.access .load p m).writeCells = ∅ := rfl

/-! P17b: continuations. -/

/-- Every continuation of the program's cut at `cursor` stores only to `out`. -/
theorem cursor_next_todo (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) (σ : DistState) :
    Cursor.Conts (fun q' => Statement.storeNamesL q'.todo ⊆ [`out])
      ((Unroll.program ctx layout lib).next (.ok cursor) σ) :=
  Unroll.program_next_todo cursor σ

/-- The name half covers the rendezvous and barrier calls, and not `T.put_warp`. -/
example : (Statement.invoke `T.barrier_blocks [.pos (.ident `bar)]).namesCut = Bool.true := rfl
example : (Statement.invoke `T.sync_threads []).namesCut = Bool.true := rfl
example : (Statement.invoke `T.put_warp []).namesCut = Bool.false := rfl

/-- A phase binding binds no buffer. -/
example (k : Int) : RegionsIn names ((`phase, .integer k) :: names) := RegionsIn.cons_integer _ _

/-! Review follow-up F2 (#2985 delta review): a cursor whose code starts with a cut, so the
continuations of `cursor_next_todo2` come from a real `T.sync_threads()` cut. -/

/-- `T.sync_threads(); out[0] = counts[0]`. -/
def cursorCut : Cursor :=
  { names := names, fixed := [], floats := none, todo := .invoke `T.sync_threads [] :: body }

example : Cursor.site [] (.invoke `T.sync_threads []) = Bool.true := rfl

theorem cursor_next_todo2 (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) (σ : DistState) :
    Cursor.Conts (fun q' => Statement.storeNamesL q'.todo ⊆ [`out])
      ((Unroll.program ctx layout lib).next (.ok cursorCut) σ) :=
  Unroll.program_next_todo cursorCut σ

/-! P17c: cell-level writes. The same body at a cursor whose fixed names include `out`. With
`out` pinned, no segment writes a `counts` cell, for every library, layout and state: the
body has no call, and its one store selects a cell of `out`. -/

def pins : List (Name × Expr.Scalar) := [(`out, .region (view "out"))]

def cursorC : Cursor := { names := names, fixed := [`out, `counts], floats := none, todo := body }

theorem counts_cells (ctx : Worker) (lib : Ops.Library)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ : DistState) (o : Nat) :
    (⟨.global 0, ⟨"counts"⟩, o⟩ : Addr) ∉
      ((Unroll.program ctx layout lib).segment (.ok cursorC)).writes σ := by
  intro h
  have hp : ∀ n v, (n, v) ∈ pins → cursorC.names.lookup n = some v := by
    intro n v hm
    simp only [pins, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
    obtain ⟨rfl, rfl⟩ := hm
    rfl
  have hA : NoPinBind pins (Statement.subsL cursorC.todo) := by
    intro s hs n hn
    simp only [cursorC, body, Statement.subsL, Statement.subs, List.append_nil, List.mem_cons,
      List.not_mem_nil, or_false] at hs
    subst hs
    simp [Statement.binders] at hn
  rcases Unroll.program_segment_cells layout cursorC hp hA σ _ h with
    hg | ⟨n, cs, hs, f, hf, hq⟩ | ⟨c, args, hc, -⟩
  · exact hg 0 rfl
  · rcases hs with ⟨x, hx⟩ | ⟨o', x, hx⟩
    · simp only [cursorC, body, Statement.subsL, Statement.subs, List.append_nil, List.mem_cons,
        List.not_mem_nil, or_false, Statement.assign.injEq, Place.index.injEq] at hx
      obtain ⟨⟨rfl, -⟩, -⟩ := hx
      have := (indexCell_pinned (r := view "out") hf (by simp [pins]) hq).2
      simp [view] at this
    · simp [cursorC, body, Statement.subsL, Statement.subs] at hx
  · simp [cursorC, body, Statement.subsL, Statement.subs] at hc

/-! #3001 review F1: a thread index bound by an assignment is pinned. -/

/-- `tx` is bound by an assignment before the segment, not fixed; `out[tx] = 0` follows. -/
def cursorT : Cursor :=
  { names := (`tx, .integer 1) :: names, fixed := [`out, `counts], floats := none,
    todo := [.assign (.index `out [.atIndex (.ident `tx)]) (.integer 0)] }

def pinsT : List (Name × Expr.Scalar) := [(`out, .region (view "out")), (`tx, .integer 1)]

theorem tx_pinned : ∀ n v, (n, v) ∈ pinsT → cursorT.names.lookup n = some v := by
  intro n v hm
  simp only [pinsT, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl

theorem tx_noPinBind : NoPinBind pinsT (Statement.subsL cursorT.todo) := by
  intro s hs n hn
  simp only [cursorT, Statement.subsL, Statement.subs, List.append_nil, List.mem_cons,
    List.not_mem_nil, or_false] at hs
  subst hs
  simp [Statement.binders] at hn

/-- Every global write of the segment at `cursorT`, for every library, layout and state, is the
cell `out[tx]` at a frame that binds `out` to its buffer and `tx` to `1`. -/
theorem tx_cells (ctx : Worker) (lib : Ops.Library)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ : DistState) {q : Addr}
    (hq : q ∈ ((Unroll.program ctx layout lib).segment (.ok cursorT)).writes σ) (g : Nat)
    (hg : q.space = .global g) :
    ∃ f : Expr.Frame, f.names.lookup `tx = some (.integer 1) ∧
      f.names.lookup `out = some (.region (view "out")) ∧
      q ∈ Expr.indexCell f `out [.atIndex (.ident `tx)] := by
  rcases Unroll.program_segment_cells layout cursorT tx_pinned tx_noPinBind σ _ hq with
    hl | ⟨n, cs, hs, f, hf, hq'⟩ | ⟨c, args, hc, -⟩
  · exact absurd hg (hl g)
  · rcases hs with ⟨x, hx⟩ | ⟨o', x, hx⟩
    · simp only [cursorT, Statement.subsL, Statement.subs, List.append_nil, List.mem_cons,
        List.not_mem_nil, or_false, Statement.assign.injEq, Place.index.injEq] at hx
      obtain ⟨⟨rfl, rfl⟩, -⟩ := hx
      exact ⟨f, hf _ _ (by simp [pinsT]), hf _ _ (by simp [pinsT]), hq'⟩
    · simp [cursorT, Statement.subsL, Statement.subs] at hx
  · simp [cursorT, Statement.subsL, Statement.subs] at hc

/-- Control (the review's probe A): `tx` is not a fixed name of `cursorT`, so the premise of the
earlier form, which asked every pinned name to be fixed, is false there. -/
theorem tx_not_fixed : ¬ ∀ n v, (n, v) ∈ pinsT → n ∈ cursorT.fixed := fun h =>
  absurd (h `tx (.integer 1) (by simp [pinsT])) (by decide)

/-- Control: code that rebinds `tx` is not `NoPinBind`. -/
example : ¬ NoPinBind pinsT [.assign (.variable `tx) (.integer 2)] := fun h =>
  h (.assign (.variable `tx) (.integer 2)) (by simp) `tx (by simp [Statement.binders]) (.integer 1)
    (by simp [pinsT])

#guard (Statement.update (.variable `tx) .add (.integer 1)).binders == [`tx]
#guard (Statement.assign (.unpack [`a, `tx]) (.tuple [.integer 0, .integer 1])).binders == [`a, `tx]

#axiomsClean TileScaleWriteFootprintTests.tx_cells
#axiomsClean TileScaleWriteFootprintTests.tx_not_fixed
#axiomsClean VeriTile.TileLang.Exec.step_pins
#axiomsClean VeriTile.TileLang.Exec.assign_pins
#axiomsClean VeriTile.TileLang.Scale.Unroll.dynamic_binder
/-! P17d: a real rendezvous cut with a global base. -/

/-- A one-dimensional int32 barrier tensor of extent `2` on rank `0`. -/
def bar : Expr.Region :=
  { base := ⟨.global 0, ⟨"bar"⟩, 0⟩, axes := [⟨2, 1⟩], dtype := .int }

/-- The barrier, its key and its count; no phase or word binding (both count from `0`). -/
def namesR : List (Name × Expr.Scalar) :=
  [(BlocksCut.keyName `bar, .integer 0), (BlocksCut.countName `bar, .integer 1), (`bar, .region bar)]

def cursorR : Cursor := { names := namesR, fixed := [], floats := none, todo := [] }

/-- Thread `1` of a CTA on rank `0`: it releases into rank `1`'s word. -/
def agentR : Agent := .thread ⟨0, []⟩ 0 1

def siteR : Statement := .invoke `T.barrier_blocks [.pos (.ident `bar)]

/-- The cut resolves: its first group is the word release on rank `1`. -/
theorem release_eq (layout : Addr → Option Frontend.SignalRegion.Reading) :
    cursorR.resolveCut siteR agentR layout = .ok (.emitGroup
      ⟨agentR, BlocksCut.wordRelease bar.base 1 0 1, .noValue⟩ []
      fun _ => .ok (cursorR.wordNext siteR `bar 0)) := by
  rw [show siteR = Cursor.rendezvousCall Bool.true `bar from rfl, Cursor.resolveCut_call]
  rfl

/-- Through the dispatch lemma, on that group. -/
theorem release_members (layout : Addr → Option Frontend.SignalRegion.Reading) :
    ∀ y ∈ [(⟨agentR, BlocksCut.wordRelease bar.base 1 0 1, .noValue⟩ : Emission)],
      MemberHome (WriteHome namesR siteR.storeNames) y :=
  Cursor.resolveCut_members rfl (release_eq layout)

/-- Every member of every group of the site, for every agent and layout, writes only `bar`
cells and initiates nothing. -/
theorem release_bar (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : cursorR.resolveCut siteR a layout = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, (∀ p ∈ y.event.writeCells, p.region = ⟨"bar"⟩) ∧ ∀ tr, y.event ≠ .initiate tr := by
  intro y hy
  obtain ⟨hw, hi⟩ := Cursor.resolveCut_members rfl h y hy
  refine ⟨fun p hp => ?_, hi⟩
  obtain ⟨m, hm, r, hr, hreg, -⟩ := hw p hp
  have hm' : m = `bar := by simpa [siteR, Statement.storeNames, argHeadNames, Value.headName?] using hm
  subst hm'
  simp only [cursorR, namesR, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
    List.not_mem_nil, or_false] at hr
  rcases hr with ⟨h1, -⟩ | ⟨h1, -⟩ | ⟨-, rfl⟩
  · exact absurd h1 (by decide)
  · exact absurd h1 (by decide)
  · exact hreg

/-- Control: the released word is on rank `1`, not in the base's space, so dropping the peer
disjunct of `WriteHome` makes `release_members` false. -/
theorem release_peer :
    ∃ p ∈ (BlocksCut.wordRelease bar.base 1 0 1).writeCells, p.space ≠ bar.base.space :=
  ⟨⟨.global 1, ⟨"bar"⟩, 0⟩, rfl, by decide⟩

#guard decide ((BlocksCut.wordOn bar.base 1 0 1).space ≠ bar.base.space)
#guard (Statement.invoke `T.atom_add []).namesCut == Bool.false
#guard (Statement.invoke `T.put_warp []).namesCut == Bool.false
#guard (Statement.invoke `T.st []).namesCut == Bool.true

#axiomsClean VeriTile.TileLang.Scale.Cursor.peer_space
#axiomsClean VeriTile.TileLang.Scale.Cursor.memCell_home
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveRendezvous_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.guardCut_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveLd_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveWait_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveBlockBarrier_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_writeSpace
#axiomsClean VeriTile.TileLang.Scale.Cursor.emitActions_members
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfter_members
#axiomsClean TileScaleWriteFootprintTests.release_eq
#axiomsClean TileScaleWriteFootprintTests.release_members
#axiomsClean TileScaleWriteFootprintTests.release_bar
#axiomsClean TileScaleWriteFootprintTests.release_peer
#axiomsClean TileScaleWriteFootprintTests.cursor_next_todo2
#axiomsClean TileScaleWriteFootprintTests.counts_cells
#axiomsClean VeriTile.TileLang.Exec.indexCell_pinned
#axiomsClean VeriTile.TileLang.Exec.loopPlan_binders
#axiomsClean VeriTile.TileLang.Exec.stmtFx_pin
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_pin
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_segment_cells
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveSt_value
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_rest
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutIn_todo
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutIn_names
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_next_todo
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_todo
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_names
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveRendezvous_writes
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveBlockBarrier_writes
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveWait_writes
#axiomsClean VeriTile.Dist.step_pending_nil
#axiomsClean VeriTile.TileLang.Scale.Cursor.nextRelease_writes
#axiomsClean VeriTile.TileLang.Scale.Cursor.roundEvent_writeCells
#axiomsClean VeriTile.TileLang.Scale.Cursor.blockEvent_writeCells
#axiomsClean VeriTile.TileLang.Scale.Cursor.wordNext_regionsIn
#axiomsClean VeriTile.TileLang.Scale.Cursor.rendezvousNext_regionsIn
#axiomsClean VeriTile.TileLang.Scale.Cursor.barrierNext_regionsIn
#axiomsClean TileScaleWriteFootprintTests.cursor_next_todo
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_stores
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_segment_writes
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_segment_writes_thread
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_keeps
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_keeps_stores
#axiomsClean VeriTile.TileLang.Exec.threadLibraryAt_contractsStore
#axiomsClean VeriTile.TileLang.Exec.libraryAt_contractsStore
#axiomsClean VeriTile.Dist.FireGroup.cell_frame
#axiomsClean VeriTile.Dist.deliver_cell_frame
#axiomsClean VeriTile.Dist.step_cell_frame
#axiomsClean VeriTile.TileLang.Scale.resolveSt_writes
#axiomsClean TileScaleWriteFootprintTests.counts_frame

end TileScaleWriteFootprintTests
