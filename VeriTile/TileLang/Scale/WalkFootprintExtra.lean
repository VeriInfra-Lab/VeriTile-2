import VeriTile.TileLang.Scale.WalkFootprint
import VeriTile.TileLang.Scale.BuilderHome

/-! UNSIGNED (#2804, follow-ups from #2971 review 8099200698).

Additive lemmas beside `WalkFootprint` and `BuilderHome` (no existing file edited):
- **(b) Symbolic-rank `tensorsHomeB` lemmas:** `ScaleArgs.tensorsHome_iff_B`,
  `ScaleArgs.tensorsHomeB_nil`, `ScaleArgs.tensorsHomeB_cons_global_rank`,
  `ScaleArgs.tensorsHomeB_cons_symm`, and `ScaleArgs.tensorsHomeB_of_all_rank`, so
  `args.tensorsHomeB symm = Bool.true` (and `args.TensorsHome symm`) closes by `simp` at a free
  symbolic rank `r : Nat`, whereas `rfl` works only at a numeral rank (`r == r` does not reduce
  definitionally for free `r`).
- **(a) Semantic negative cases for `Unroll.program_segment_home` and `Unroll.walk_home`:**
  - `Unroll.walk_home_fails_of_bad_builder` and `Unroll.program_segment_home_fails_of_bad_builder`:
    a one-statement body (`T.clear(x)`) with a `Home` (empty) frame whose library builder reads
    a remote non-symmetric cell `p` outside its frame produces a segment read footprint
    containing `p`, falsifying both `WalkHome` and the conclusion of
    `Unroll.program_segment_home`.
  - `Unroll.program_segment_home_fails_of_remote_load`: a one-statement body loading from a
    remote non-symmetric buffer in scope (with a passing empty library) produces a segment read
    footprint containing an inaccessible cell, showing the `Home` premise cannot be dropped. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.TileLang.Expr (Home)

/-! ## (b) Symbolic-rank `tensorsHomeB` lemmas -/

namespace ScaleArgs

/-- UNSIGNED (#2804). Pointwise predicate matching `tensorsHomeB`. -/
def tensorEntryHomeB (symm : Triton.RegionName → Bool) (rank : Nat)
    (e : Name × Expr.Scalar) : Bool :=
  match e.2 with
  | .region r => match r.base.space with
    | .global q => q == rank || symm r.base.region
    | _ => Bool.false
  | _ => Bool.true

theorem tensorsHomeB_eq_all (symm : Triton.RegionName → Bool) (args : ScaleArgs) :
    args.tensorsHomeB symm = args.tensors.all (tensorEntryHomeB symm args.rank) := rfl

@[simp] theorem tensorsHomeB_nil (symm : Triton.RegionName → Bool) (args : ScaleArgs) :
    ({ args with tensors := [] } : ScaleArgs).tensorsHomeB symm = Bool.true := rfl

@[simp] theorem tensorsHomeB_cons_global_rank (symm : Triton.RegionName → Bool) (args : ScaleArgs)
    (n : Name) (r : Expr.Region) (rest : List (Name × Expr.Scalar))
    (hsp : r.base.space = .global args.rank) :
    ({ args with tensors := (n, .region r) :: rest } : ScaleArgs).tensorsHomeB symm =
      ({ args with tensors := rest } : ScaleArgs).tensorsHomeB symm := by
  simp [tensorsHomeB, hsp]

@[simp] theorem tensorsHomeB_cons_symm (symm : Triton.RegionName → Bool) (args : ScaleArgs)
    (n : Name) (r : Expr.Region) (rest : List (Name × Expr.Scalar)) {q : Nat}
    (hsp : r.base.space = .global q) (hs : symm r.base.region = Bool.true) :
    ({ args with tensors := (n, .region r) :: rest } : ScaleArgs).tensorsHomeB symm =
      ({ args with tensors := rest } : ScaleArgs).tensorsHomeB symm := by
  simp [tensorsHomeB, hsp, hs]

@[simp] theorem tensorsHomeB_cons_integer (symm : Triton.RegionName → Bool) (args : ScaleArgs)
    (n : Name) (v : Int) (rest : List (Name × Expr.Scalar)) :
    ({ args with tensors := (n, .integer v) :: rest } : ScaleArgs).tensorsHomeB symm =
      ({ args with tensors := rest } : ScaleArgs).tensorsHomeB symm := rfl

/-- UNSIGNED (#2804). Equivalence between `TensorsHome` and the computable check `tensorsHomeB`,
for any symbolic rank `args.rank` and symmetric-heap predicate `symm`. -/
theorem tensorsHome_iff_B (symm : Triton.RegionName → Bool) (args : ScaleArgs) :
    args.TensorsHome symm ↔ args.tensorsHomeB symm = Bool.true := by
  constructor
  · intro h
    unfold tensorsHomeB
    rw [List.all_eq_true]
    intro e hm
    rcases e with ⟨k, v⟩
    cases v with
    | region r =>
      obtain ⟨q, hsp, hq⟩ := h k r hm
      simp only [hsp]
      rcases hq with rfl | hs
      · simp
      · simp [hs]
    | _ => rfl
  · exact tensorsHome_of_B

/-- UNSIGNED (#2804). `tensorsHomeB` holds at any symbolic rank `args.rank` whenever every
region entry in `args.tensors` lives in `.global args.rank` or satisfies `symm`. -/
theorem tensorsHomeB_of_all_rank (symm : Triton.RegionName → Bool) (args : ScaleArgs)
    (h : ∀ n r, (n, Expr.Scalar.region r) ∈ args.tensors →
      ∃ q, r.base.space = .global q ∧ (q = args.rank ∨ symm r.base.region = Bool.true)) :
    args.tensorsHomeB symm = Bool.true :=
  (tensorsHome_iff_B symm args).1 h

end ScaleArgs

/-! ## (a) Semantic negative cases for `Unroll.program_segment_home` and `Unroll.walk_home` -/

namespace Unroll

/-- A one-element global `int32` buffer on rank `q` named `reg`. -/
def remoteUnitRegion (q : Nat) (reg : String) : Expr.Region :=
  { base := ⟨.global q, ⟨reg⟩, 0⟩, axes := [⟨1, 1⟩], dtype := .int }

/-- A builder whose contract reads `p` unconditionally, ignoring the frame's bound names. -/
noncomputable def readCellBuilder (p : Addr) : Ops.Builder := fun a _ _ =>
  .ok (Ops.writeContract a True {p} ∅ fun f addr => f addr)

/-- A library whose every entry uses `readCellBuilder p` (reads `p` outside the frame). -/
noncomputable def badReadLib (p : Addr) : Ops.Library := fun _ => some (readCellBuilder p)

private def clearStmt : Statement := .invoke `T.clear [.pos (.ident `x)]

private theorem mem_flat_reads_of_bad_builder (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Addr) (σ : DistState) :
    p ∈ (walk ctx layout (Cursor.start ⟨σ, [], [], none⟩ [clearStmt] [])
          (badReadLib p)).fx.reads ⟨σ, [], [], none⟩ := by
  have hcall : ∃ call, clearStmt.tileOpAt ctx.mode = .ok call := by
    cases ctx.mode <;> exact ⟨_, rfl⟩
  obtain ⟨call, hcall⟩ := hcall
  set cur : Cursor := Cursor.start ⟨σ, [], [], none⟩ [clearStmt] []
  have hsig : cur.signals = [] := rfl
  have hpend : cur.pending = none := rfl
  have hcode : cur.code = [clearStmt] := rfl
  have hno : Macro.anyNestedList (Cursor.site []) [clearStmt] = Bool.false := rfl
  have hpref : cur.localPrefix = .ok [clearStmt] := by
    simp [Cursor.localPrefix, hsig, hcode, hno]
  have hcf : Exec.contractFor ctx.toContext ⟨σ, [], [], none⟩ clearStmt ctx.agent (badReadLib p) =
      .ok (Ops.writeContract ctx.agent True {p} ∅ fun f addr => f addr) := by
    simp [Exec.contractFor, hcall, badReadLib, readCellBuilder, bind, Except.bind]
  simp only [walk, hsig, hcode, hno, Bool.false_eq_true, ↓reduceIte, Walk.fx, Nested.flat,
    Cursor.checkedEffect, Cursor.effect, hpref, hpend, Fx.seq, Fx.ok, LocalWord.writeback,
    Exec.stmtsFx]
  simp only [clearStmt, Exec.stmtFx, Exec.invokeFx]
  left; right; left
  rw [show Statement.invoke `T.clear [.pos (.ident `x)] = clearStmt from rfl, hcf]
  exact rfl

/-- UNSIGNED (#2804). Semantic negative for `Unroll.walk_home`: on a one-statement body
(`T.clear(x)`) with a `Home` (empty) frame whose library builder reads a cell `p` outside the
frame, if `¬ AccessibleAt symm ctx.agent p`, then `WalkHome symm ctx.agent (walk ...)` is false. -/
theorem walk_home_fails_of_bad_builder {symm : Triton.RegionName → Bool} (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Addr) (hinacc : ¬ AccessibleAt symm ctx.agent p) (σ : DistState) :
    ¬ WalkHome symm ctx.agent
        (walk ctx layout (Cursor.start ⟨σ, [], [], none⟩ [clearStmt] []) (badReadLib p)) := by
  intro hw
  have hmem := mem_flat_reads_of_bad_builder ctx layout p σ
  have hhome : Home symm ctx.agent ([] : List (Name × Expr.Scalar)) := fun _ _ hm => by cases hm
  exact hinacc (hw.reads ⟨σ, [], [], none⟩ hhome p hmem)

/-- UNSIGNED (#2804). Semantic negative for `Unroll.program_segment_home` (missing `ContractsHome`):
on a `Home` (empty) start cursor, a bad builder whose contract reads an inaccessible cell `p`
puts `p` in the program segment's read footprint, so the conclusion of `program_segment_home`
is false. -/
theorem program_segment_home_fails_of_bad_builder {symm : Triton.RegionName → Bool} (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Addr) (hinacc : ¬ AccessibleAt symm ctx.agent p) (σ₀ σ : DistState) :
    ¬ (∀ q ∈ ((program ctx layout (badReadLib p)).segment
          (.ok (Cursor.start ⟨σ₀, [], [], none⟩ [clearStmt] []))).reads σ ∪
        ((program ctx layout (badReadLib p)).segment
          (.ok (Cursor.start ⟨σ₀, [], [], none⟩ [clearStmt] []))).writes σ,
        AccessibleAt symm ctx.agent q) := by
  intro hall
  have hmem : p ∈ ((program ctx layout (badReadLib p)).segment
      (.ok (Cursor.start ⟨σ₀, [], [], none⟩ [clearStmt] []))).reads σ := by
    show p ∈ (walk ctx layout (Cursor.start ⟨σ₀, [], [], none⟩ [clearStmt] [])
      (badReadLib p)).fx.reads ⟨σ, [], [], none⟩
    exact mem_flat_reads_of_bad_builder ctx layout p σ
  exact hinacc (hall p (Or.inl hmem))

open private lookupView integer from VeriTile.TileLang.DSL.Expr in
/-- UNSIGNED (#2804). Semantic negative for `Unroll.program_segment_home` (missing `Home`):
with a passing empty library (`ContractsHome` holds), a one-statement load from a remote
non-symmetric buffer `r` in scope puts `r.base` in the program segment's read footprint, so
the conclusion of `program_segment_home` is false. -/
theorem program_segment_home_fails_of_remote_load {symm : Triton.RegionName → Bool} (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (bufName dstName : Name) (q : Nat) (reg : String)
    (hinacc : ¬ AccessibleAt symm ctx.agent (remoteUnitRegion q reg).base) (σ₀ σ : DistState) :
    let f₀ : Expr.Frame := ⟨σ₀, [(bufName, .region (remoteUnitRegion q reg))], [], none⟩
    let body : List Statement := [.assign (.variable dstName) (.index bufName [.atIndex (.integer 0)])]
    let p : Cursor := Cursor.start f₀ body []
    ¬ (∀ a ∈ ((program ctx layout (fun _ => none)).segment (.ok p)).reads σ ∪
        ((program ctx layout (fun _ => none)).segment (.ok p)).writes σ,
        AccessibleAt symm ctx.agent a) := by
  intro f₀ body p hall
  have hmem : (remoteUnitRegion q reg).base ∈
      ((program ctx layout (fun _ => none)).segment (.ok p)).reads σ := by
    have hsig : p.signals = [] := rfl
    have hpend : p.pending = none := rfl
    have hcode : p.code = body := by
      simp [p, body, Cursor.start, Cursor.code, Cursor.site]
    have hno : Macro.anyNestedList (Cursor.site []) body = Bool.false := by
      simp [body, Macro.anyNestedList, Macro.anyNested, Cursor.site]
    have hpref : p.localPrefix = .ok body := by
      simp [Cursor.localPrefix, hsig, hcode, hno]
    have hlu : lookupView ⟨σ, [(bufName, .region (remoteUnitRegion q reg))], [], none⟩ bufName =
        .ok (remoteUnitRegion q reg) := by
      unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
      simp
    have hsub : Expr.subscripts ⟨σ, [(bufName, .region (remoteUnitRegion q reg))], [], none⟩
        [.atIndex (.integer 0)] = .ok [.point 0] := by
      simp [Expr.subscripts, Expr.eval, integer, bind, Except.bind, pure, Except.pure]
    show (remoteUnitRegion q reg).base ∈ (walk ctx layout p (fun _ => none)).fx.reads
      ⟨σ, [(bufName, .region (remoteUnitRegion q reg))], [], none⟩
    simp only [walk, hsig, hcode, hno, Bool.false_eq_true, ↓reduceIte, Walk.fx, Nested.flat,
      Cursor.checkedEffect, Cursor.effect, hpref, hpend, Fx.seq, Fx.ok, LocalWord.writeback,
      body, Exec.stmtsFx, Exec.stmtFx, Exec.stepFx, Expr.stepReads, Expr.evalReads,
      Expr.indexCell, Set.mem_union]
    left; right; left; right
    simp only [bind, Except.bind]
    rw [hlu, hsub]
    simp [remoteUnitRegion, Expr.Region.select, bind, Except.bind, pure, Except.pure]
  exact hinacc (hall _ (Or.inl hmem))

end Unroll
end VeriTile.TileLang.Scale
