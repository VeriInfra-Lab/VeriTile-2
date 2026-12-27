import VeriTile.TileLang.Scale.CursorWhile
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 P5 (token & poll `while` loops). Tests for `VeriTile.TileLang.Scale.CursorWhile`.

Covers the 7 token `while` inventory rows and 3 scalar-condition A26 poll `while` rows:
- **Token `while` loops:** K25.5 (`DD:332`), K25.7 (`DD:343`), K25.15 (`DD:451`),
  K26.4 (`DD:601`), K26.6 (`DD:612`), K26.14 (`DD:693`), K28.3 (`DC:171`).
- **A26 poll `while` loops:** K25.16 (`DD:452`), K26.15 (`DD:694`), K28.13 (`DC:242`).

Tests:
1. Quoted DeepEP sources (`DispatchPatched`, `CachedDispatchPatched`, `CombinePatched`): verifies
   all 10 `while` loops are recognized by `CursorWhile.isWhileSiteLoop`.
2. Site-skipping token loop (K25 `DD:343` / K26 `DD:612` shape): skips token 0 via `continue`
   when `is_token_in_rank[0] = false`, then stops at `T.st` on token 1 with updated `token_idx = 1`
   and remainder `[T.st, token_idx += 1, while ..., after]`.
3. Poll loop with `break` (K25 `DD:452` / K26 `DD:694` / K28 `DC:242` shape, `fuel = 1`):
   - Waiting round (`head == tail`): stops at `T.ld` with remainder `[if ..., while ..., after]`.
   - Ready round (`head != tail`): executes `break` and exits cleanly to `after`.
   - Non-polling thread (`tid != 0`): skips the loop directly to `after`.
4. Refusal controls: `fuel = 0` on a taken `while` loop returns `CursorWhile.fuelRefusal`;
   `break` / `continue` outside a `while` loop return `breakRefusal` / `continueRefusal`. -/
namespace TileScaleCursorWhileTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def collectWhile : List Statement → List Statement
  | [] => []
  | s@(.whileLoop _ body) :: ss => s :: collectWhile body ++ collectWhile ss
  | .branch _ a b :: ss => collectWhile a ++ collectWhile b ++ collectWhile ss
  | .loop _ _ _ body :: ss | .kernel _ _ body :: ss | .role _ body :: ss =>
      collectWhile body ++ collectWhile ss
  | _ :: ss => collectWhile ss

private def cta : Cta := ⟨0, [0]⟩
private def ctx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta }
private def w : Worker := ⟨ctx, some (0, 0)⟩
private def okChk : List Statement → Expr.Frame → Except String Unit := fun _ _ => .ok ()

private noncomputable def runWalk (fuel : Nat) (l : List Statement) (f : Expr.Frame) :
    Except String (Expr.Frame × List Statement) :=
  (CursorWhile.walkL w [] okChk (Ops.libraryAt w.mode w.support w.rounding)
    fuel none none l [] (.leaf (okChk []) [])).run f

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)
private def stSite : Statement :=
  .invoke `T.st [.pos (idx `out [.ident `token_idx]), .pos (.integer 1), .keyword `dst_pe (.integer 0)]
private def ldSite : Statement :=
  .invoke `T.ld [.pos (idx `tail [.integer 0]), .pos (.ident `cached_tail)]
private def afterSite : Statement := .invoke `T.sync_threads []

/-! ## 1. Quoted DeepEP `while` loops (7 token + 3 poll + 1 warp_any) -/

private def k25Whiles := collectWhile (kernelBody VeriTile.Bench.References.DispatchPatched.programP1P2)
private def k26Whiles := collectWhile (kernelBody VeriTile.Bench.References.CachedDispatchPatched.programP1)
private def k28Whiles := collectWhile (kernelBody VeriTile.Bench.References.CombinePatched.programP1)

-- K25 has 4 site-bearing `while` loops (`DD:332` K25.5, `DD:343` K25.7, `DD:451` K25.15, `DD:452` K25.16).
#guard k25Whiles.length == 4
#guard k25Whiles.all (CursorWhile.isWhileSiteLoop [])

-- K26 has 4 site-bearing `while` loops (`DD:601` K26.4, `DD:612` K26.6, `DD:693` K26.14, `DD:694` K26.15).
#guard k26Whiles.length == 4
#guard k26Whiles.all (CursorWhile.isWhileSiteLoop [])

-- K28 has 3 site-bearing `while` loops (`DC:171` K28.3, `DC:242` K28.13, `DC:285` K28.21).
#guard k28Whiles.length == 3
#guard k28Whiles.all (CursorWhile.isWhileSiteLoop [])

/-! ## 2. Site-skipping token `while` loop (K25 `DD:343` / K26 `DD:612` shape) -/

private def tokenInc : Statement := .update (.variable `token_idx) .add (.integer 1)
private def tokenWhile : Statement :=
  .whileLoop (.binary .lt (.ident `token_idx) (.ident `token_end_idx))
    [.branch (.binary .eq (.ident `token_idx) (.integer 0)) [tokenInc, .continueLoop] [],
     stSite, tokenInc]

private def mkFrame (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  ⟨.single default, names, [], none⟩

-- With `fuel = 2` and `token_idx = 0, token_end_idx = 2`:
-- iteration 0 takes `continue` (incrementing `token_idx` to `1` without hitting a site),
-- iteration 1 hits `stSite` and returns `[stSite, tokenInc, tokenWhile, afterSite]` with `token_idx = 1`.
example : (runWalk 2 [tokenWhile, afterSite]
    (mkFrame [(`token_idx, .integer 0), (`token_end_idx, .integer 2)])).map
      (fun fr => (fr.1.names.lookup `token_idx, fr.2)) =
    .ok (some (.integer 1), [stSite, tokenInc, tokenWhile, afterSite]) := by rfl'

-- With `token_idx = 2, token_end_idx = 2` (0 trips): exits straight to `afterSite`.
example : (runWalk 1 [tokenWhile, afterSite]
    (mkFrame [(`token_idx, .integer 2), (`token_end_idx, .integer 2)])).map Prod.snd =
    .ok [afterSite] := by rfl'

-- Refusal control: with `fuel = 1`, skipping token 0 exhausts the local-skip budget at iteration 1.
example : (runWalk 1 [tokenWhile, afterSite]
    (mkFrame [(`token_idx, .integer 0), (`token_end_idx, .integer 2)])).map Prod.snd =
    .error CursorWhile.fuelRefusal := by rfl'

/-! ## 3. A26 poll `while` loop with `break` (K25 `DD:452` / K26 `DD:694` / K28 `DC:242` shape) -/

private def pollWhile : Statement :=
  .whileLoop (.binary .eq (.ident `tid) (.integer 0))
    [.branch (.binary .ne (.ident `head) (.ident `tail_val)) [.breakLoop] [],
     ldSite]

-- Polling thread (`tid = 0`), waiting (`head == tail_val`): `fuel = 1` stops at `ldSite` and
-- leaves `[ldSite, pollWhile, afterSite]` in `todo`.
example : (runWalk 1 [pollWhile, afterSite]
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map Prod.snd =
    .ok [ldSite, pollWhile, afterSite] := by rfl'

-- Polling thread (`tid = 0`), ready (`head != tail_val`): `break` exits straight to `afterSite`.
example : (runWalk 1 [pollWhile, afterSite]
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 1)])).map Prod.snd =
    .ok [afterSite] := by rfl'

-- Non-polling thread (`tid = 1`): loop condition is `false`, skips straight to `afterSite`.
example : (runWalk 1 [pollWhile, afterSite]
    (mkFrame [(`tid, .integer 1), (`head, .integer 0), (`tail_val, .integer 0)])).map Prod.snd =
    .ok [afterSite] := by rfl'

/-! ## 4. Refusal controls: `fuel = 0` and top-level `break` / `continue` -/

example : (runWalk 0 [pollWhile, afterSite]
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map Prod.snd =
    .error CursorWhile.fuelRefusal := by rfl'

example : (runWalk 1 [.breakLoop] (mkFrame [])).map Prod.snd =
    .error CursorWhile.breakRefusal := by rfl'

example : (runWalk 1 [.continueLoop] (mkFrame [])).map Prod.snd =
    .error CursorWhile.continueRefusal := by rfl'

#axiomsClean CursorWhile.walkS_sound
#axiomsClean CursorWhile.walkL_sound
#axiomsClean CursorWhile.walkS_home
#axiomsClean CursorWhile.walkL_home
#axiomsClean CursorWhile.walk_sound
#axiomsClean CursorWhile.program_sound
#axiomsClean CursorWhile.walk_home
#axiomsClean CursorWhile.next_determine

end TileScaleCursorWhileTests
