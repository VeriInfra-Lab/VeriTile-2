import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.MemCut
import VeriTile.TileLang.Scale.Args
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched

/-! #2804: Per-site `#st_value*` temporaries in `MemCut.hoistStores` and `MemCut.hoistStoresDeep`
(wired into `Nested.hoists`).

Clears the live K25 `DD:388` downstream refusal (`scalar assignment changes its dtype` on
`#st_value = idx_value[0]` in thread class `(0, 32)` after `#2998` gives `idx_value` real `int64`
dtype) while preserving single-site `#st_value` compatibility and `Nested.hoists_id` with zero
frozen-table moves. -/
namespace VeriTile.Tests.TileScaleMemCutFresh
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta0 : Cta := ⟨0, [0]⟩
private def σ0 : DistState :=
  ⟨1, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)
private def cell (n : Name) : Value := idx n [.integer 0]

private def int32Region (n : String) : Expr.Scalar :=
  .region ⟨⟨.local cta0 0, ⟨n⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def int64Region (n : String) : Expr.Scalar :=
  .region ⟨⟨.local cta0 0, ⟨n⟩, 0⟩, Expr.denseAxes [1], .int, Bool.true⟩

private def execList (f : Expr.Frame) : List Statement → Except String Expr.Frame
  | [] => .ok f
  | s :: ss => do
    let g ← Expr.step f s
    execList g ss

private partial def collectStTempAssigns : List Statement → List (Name × Value)
  | [] => []
  | s :: ss =>
    let here := match s with
      | .assign (.variable n) v =>
        match n with
        | .str .anonymous nm => if nm.startsWith "#st_value" then [(n, v)] else []
        | _ => []
      | _ => []
    let inner := match s with
      | .branch _ y n => collectStTempAssigns y ++ collectStTempAssigns n
      | .loop _ _ _ b | .whileLoop _ b | .role _ b | .kernel _ _ b => collectStTempAssigns b
      | _ => []
    here ++ inner ++ collectStTempAssigns ss

/-! ## 1. Per-site temporary names are lowering names, lexical, and preserve index-0 compatibility -/

#guard MemCut.valueNameAt 0 == MemCut.valueName
#guard MemCut.valueNameAt 1 == Name.mkSimple "#st_value_1"
#guard MemCut.valueNameAt 2 == Name.mkSimple "#st_value_2"
#guard MemCut.valueNameAt 0 != MemCut.valueNameAt 1
#guard MemCut.valueNameAt 1 != MemCut.valueNameAt 2
#guard isLoweringName (MemCut.valueNameAt 0)
#guard isLoweringName (MemCut.valueNameAt 1)
#guard isLoweringName (MemCut.valueNameAt 6)

-- Single-site compatibility: hoisting one `T.st` still uses `MemCut.valueName` (`#st_value`).
private def singleSt : Statement :=
  .invoke `T.st [.pos (idx `out [.integer 0]), .pos (cell `token_idx)]

#guard MemCut.hoistStores [singleSt] ==
  [.assign (.variable MemCut.valueName) (cell `token_idx),
   .invoke `T.st [.pos (idx `out [.integer 0]), .pos (.ident MemCut.valueName)]]

/-! ## 2. Live K25 `DD:388` mixed-dtype store reproduction (int32 followed by int64) -/

-- Two stores in one thread: first stores `int32` (`token_idx[0]`), second stores `int64`
-- (`idx_value[0]`, mirroring K25 class `(0, 32)` reaching `DD:388` after an earlier int32 `T.st`).
private def mixedStoreStmts : List Statement :=
  [.branch (.ident `cond)
     [.invoke `T.st [.pos (idx `ch_head [.integer 0]), .pos (cell `token_idx)]] [],
   .invoke `T.st [.pos (idx `ch_idx [.integer 0]), .pos (cell `idx_value)]]

-- Negative control: if both hoisted assigns reuse `MemCut.valueName`, `Expr.step` refuses with
-- `"scalar assignment changes its dtype"`.
private def sharedNameAssigns : List Statement :=
  [.assign (.variable MemCut.valueName) (cell `token_idx),
   .assign (.variable MemCut.valueName) (cell `idx_value)]

private def mixedFrame : Expr.Frame :=
  ⟨σ0, [(`token_idx, int32Region "token_idx"), (`idx_value, int64Region "idx_value")],
    [`token_idx, `idx_value], none⟩

#guard match execList mixedFrame sharedNameAssigns with
  | .error e => e == "scalar assignment changes its dtype"
  | .ok _ => Bool.false

-- Positive check: `Nested.hoists` (`MemCut.hoistStoresDeep`) assigns distinct temps
-- (`#st_value` inside the branch, `#st_value_1` after it), and both hoisted assignments execute
-- cleanly in one `Expr.Frame` (`int32` in `#st_value`, `int64` in `#st_value_1`).
private def hoistedMixed : List Statement := Nested.hoists mixedStoreStmts

private def hoistedMixedAssigns : List Statement :=
  (collectStTempAssigns hoistedMixed).map fun (n, v) => .assign (.variable n) v

#guard (collectStTempAssigns hoistedMixed).map Prod.fst ==
  [MemCut.valueNameAt 0, MemCut.valueNameAt 1]

#guard match execList mixedFrame hoistedMixedAssigns with
  | .ok g =>
    (match g.names.lookup (MemCut.valueNameAt 0) with | some (.integer 0) => Bool.true | _ => Bool.false) &&
    (match g.names.lookup (MemCut.valueNameAt 1) with | some (.int64 0) => Bool.true | _ => Bool.false)
  | .error _ => Bool.false

/-! ## 3. Quoted K25 (`DispatchPatched.programP1P2`) through `Nested.launchBody` -/

-- All 7 hoisted `T.st` sites across K25 receive 7 pairwise-distinct `#st_value*` names, including
-- `DD:388` (`idx_value[0]`) and `DD:400` (`weight_value[0]`), and live `Expr.step` executes both
-- the int32 `token_idx[0]` hoist and the int64 `idx_value[0]` hoist in one thread frame.
private def k25Body : List Statement :=
  match Alloc.parts VeriTile.Bench.References.DispatchPatched.programP1P2 with
  | .ok p => p.body
  | .error _ => []

private def k25Outer : List Name :=
  match Alloc.parts VeriTile.Bench.References.DispatchPatched.programP1P2 with
  | .ok p => p.host ++ p.binders
  | .error _ => []

private def k25HoistedAssigns : List (Name × Value) :=
  match Nested.launchBody k25Outer k25Body with
  | .ok (_, code) => collectStTempAssigns code
  | .error _ => []

#guard k25HoistedAssigns.length == 7
#guard (k25HoistedAssigns.map Prod.fst).Nodup
#guard k25HoistedAssigns.any fun (_, v) => v == cell `idx_value
#guard k25HoistedAssigns.any fun (_, v) => v == cell `weight_value

-- Live execution of K25's hoisted `token_idx[0]` (int32) and `idx_value[0]` (int64) assignments
-- in the same thread frame succeeds without `"scalar assignment changes its dtype"`.
private def k25Int32Int64Assigns : List Statement :=
  k25HoistedAssigns.filterMap fun (n, v) =>
    if v == cell `token_idx || v == cell `idx_value then some (.assign (.variable n) v) else none

#guard k25Int32Int64Assigns.length == 2
#guard (execList mixedFrame k25Int32Int64Assigns).isOk

/-! ## 4. Preservation and lexical control -/

private def lexicalSt : List Statement :=
  [.invoke `T.st [.pos (idx `out [.integer 0]), .pos (.ident `x)]]

#guard Nested.hoists lexicalSt == lexicalSt
#guard MemCut.hoistStoresDeep lexicalSt == lexicalSt

/-! ## 5. Axiom audit -/

#axiomsClean MemCut.valueNameAt_zero
#axiomsClean MemCut.valueNameAt_lexical
#axiomsClean MemCut.hoistStoresAt_keep
#axiomsClean MemCut.hoistStoresAt_id
#axiomsClean MemCut.hoistStores_keep
#axiomsClean MemCut.hoistStores_id
#axiomsClean MemCut.hoistStoresDeepS_id
#axiomsClean MemCut.hoistStoresDeepL_id
#axiomsClean MemCut.hoistStoresDeep_id
#axiomsClean Nested.hoists_id
#axiomsClean Nested.rewrittenLaunchAt_of_preserved

end VeriTile.Tests.TileScaleMemCutFresh
