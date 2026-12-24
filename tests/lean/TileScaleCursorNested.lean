import VeriTile.TileLang.Scale.CursorNested
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.NcAdmission

/-! #2804 F7a/F7b. The nested-site cursor on the DeepEP branch sites `DL:95`, `DL:118`
(K22, `get_dispatch_layout_main`) and `DC:147` (K28, `combine_main`). The statements are
taken from the quoted references, not retyped. K22 has no site of its own: as F12 will,
the tests insert one `T.sync_threads()` before `DL:103` and before `DL:147`. -/
namespace TileScaleCursorNestedTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def parts : Option Statement → Value × List Statement × List Statement
  | some (.branch c y n) => (c, y, n)
  | _ => (.boolean Bool.false, [], [])

private def sync : Statement := .invoke `T.sync_threads []

/-- The F12 position: before the arm's last statement (`DL:103`, `DL:147`). -/
private def insertSync (arm : List Statement) : List Statement :=
  arm.dropLast ++ sync :: arm.getLast?.toList

private def k22 := kernelBody VeriTile.Bench.References.GetDispatchLayout.program
private def k28 := kernelBody VeriTile.Bench.References.NcAdmission.k28Original

private def dl95 := parts k22[7]?
private def dl118 := parts k22[14]?
private def dc147 := parts (k28.find? fun
  | .branch (.binary .eq (.binary .mod (.ident `bx) (.integer 2)) (.integer 0)) .. => Bool.true
  | _ => Bool.false)

/-! ## The quoted sites -/

-- DL:95 `if expert_begin_idx < expert_end_idx:`, no else; its arm ends with DL:103.
#guard k22[7]? == some (.branch dl95.1 dl95.2.1 dl95.2.2)
#guard dl95.1 == .binary .lt (.ident `expert_begin_idx) (.ident `expert_end_idx)
#guard dl95.2.2.isEmpty
#guard match dl95.2.1.getLast? with
  | some (.branch (.binary .lt (.binary .add (.ident `expert_begin_idx) (.ident `tx))
      (.ident `expert_end_idx)) _ []) => Bool.true
  | _ => Bool.false
-- DL:118 `if rank_begin_idx >= 0 and rank_begin_idx < rank_end_idx:`; its arm ends with DL:147.
#guard k22[14]? == some (.branch dl118.1 dl118.2.1 dl118.2.2)
#guard dl118.1 == .binary .and (.binary .ge (.ident `rank_begin_idx) (.integer 0))
  (.binary .lt (.ident `rank_begin_idx) (.ident `rank_end_idx))
#guard match dl118.2.1.getLast? with
  | some (.branch (.binary .lt (.binary .add (.ident `rank_begin_idx) (.ident `tx))
      (.ident `rank_end_idx)) _ []) => Bool.true
  | _ => Bool.false
-- DC:147 `if bx % 2 == 0:` with both arms holding sites of their own.
#guard dc147.1 == .binary .eq (.binary .mod (.ident `bx) (.integer 2)) (.integer 0)
#guard Macro.anyNestedList (Cursor.site []) dc147.2.1 && Macro.anyNestedList (Cursor.site []) dc147.2.2

private def dl95F12 : Statement := .branch dl95.1 (insertSync dl95.2.1) dl95.2.2
private def dl118F12 : Statement := .branch dl118.1 (insertSync dl118.2.1) dl118.2.2
private def dc147S : Statement := .branch dc147.1 dc147.2.1 dc147.2.2

/-! ## Baseline: the unchanged cursor refuses all three -/

private def frame (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  ⟨.single default, names, [], none⟩

#guard [dl95F12, dl118F12, dc147S].all fun s =>
  match (Cursor.start (frame []) [s]).localPrefix with
  | .error msg => msg == "nested communication site inside local control flow"
  | .ok _ => Bool.false

/-! ## The splice at each quoted site, for every frame, continuation and checker -/

theorem dl95_splice (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk dl95F12 after K).run f = (do
      let .boolean b ← Expr.eval f dl95.1 | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then insertSync dl95.2.1 else dl95.2.2) after K).run f) :=
  Nested.walkS_branch ctx [] chk (by decide) (by decide) f

theorem dl118_splice (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk dl118F12 after K).run f = (do
      let .boolean b ← Expr.eval f dl118.1 | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then insertSync dl118.2.1 else dl118.2.2) after K).run f) :=
  Nested.walkS_branch ctx [] chk (by decide) (by decide) f

theorem dc147_splice (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk dc147S after K).run f = (do
      let .boolean b ← Expr.eval f dc147.1 | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then dc147.2.1 else dc147.2.2) after K).run f) :=
  Nested.walkS_branch ctx [] chk (by decide) (by decide) f

/-! ## DL:95 run in an expert CTA and in a rank CTA -/

private def cta : Cta := ⟨0, [0]⟩
private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }
private def w : Worker := ⟨ctx, some (0, 0)⟩

private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

/-- No token, thread 0; CTA `bx` covers experts `[begin, stop)`. -/
private def expertFrame (begin stop : Nat) : Expr.Frame :=
  frame [(`expert_begin_idx, .integer begin), (`expert_end_idx, .integer stop),
    (`tx, .integer 0), (`num_tokens, .integer 0), (`threads, .integer 256), (`num_topk, .integer 2)]

private noncomputable def run95 (f : Expr.Frame) :=
  ((Nested.walkL w [] okChk [dl95F12] [] (.leaf (okChk []) [])).run f).map Prod.snd

-- Expert CTA: the empty token loop runs, and the walk stops at the inserted cut before DL:103.
example : run95 (expertFrame 0 4) = .ok (sync :: dl95.2.1.getLast?.toList) := by rfl'
-- Rank CTA (`expert_begin_idx = expert_end_idx`): the arm is skipped and the stream ends.
example : run95 (expertFrame 8 8) = .ok [] := by rfl'

/-! ## A nested site resolved by the unchanged resolver -/

private def flag : Addr := ⟨.global 0, ⟨"flag"⟩, 0⟩
private def inc : Statement :=
  .invoke `T.atom_add [.pos (.index `flag [.atIndex (.integer 0)]), .pos (.integer 1)]
private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

/-- The DC:147 shape `if bx % 2 == 0:` around an `atom_add` site. -/
private def onEven (bx : Nat) : Cursor :=
  { names := [(`bx, .integer bx), (`flag, .region ⟨flag, [⟨1, 1⟩], .int, Bool.false⟩)],
    fixed := [`bx, `flag], floats := none, signals := [`flag],
    todo := [.branch dc147.1 [inc] []] }

private def cw : Worker := ⟨ctx, none⟩

-- The unchanged cursor refuses the segment.
example (σ : DistState) :
    ((Cursor.program cw layout).segment (.ok (onEven 0))).run σ = none := by rfl'
-- The nested program emits the atomic update in CTA 0 ...
example (σ : DistState) :
    (match (Nested.program cw layout).next (.ok (onEven 0)) σ with
    | .emitGroup ⟨_, .access .update dst (.atomic .gpu .relaxed), _⟩ [] _ => some dst
    | _ => none) = some flag := by rfl'
-- ... and finishes without an event in CTA 1.
example (σ : DistState) :
    ((Nested.program cw layout).segment (.ok (onEven 1))).run σ = some σ := by rfl'
example (σ : DistState) :
    (match (Nested.program cw layout).next (.ok (onEven 1)) σ with
    | .finish => Bool.true | _ => Bool.false) = Bool.true := by rfl'

/-! ## Refusal: a site nested in a loop -/

example : ((Nested.walkL w [] okChk [.loop [`i] `T.serial [.pos (.integer 2)] [sync]] []
    (.leaf (okChk []) [])).run (frame [])).map Prod.snd = .error Nested.loopRefusal := by rfl'

end TileScaleCursorNestedTests
