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

On `Nested.threadLaunchAt` / `Nested.rewrittenLaunchAt` (which still walk with `Unroll` until a
kernel `fuel` policy is chosen and wired), these 10 rows are "walker + `CursorWhile.rewrittenLaunchAt`
available; cleared once wired". `K28.21/22` (`DC:285`) is not claimed here.

Tests:
1. Quoted DeepEP sources (`DispatchPatched`, `CachedDispatchPatched`, `CombinePatched`): verifies
   all 10 scalar `while` loops (+ `DC:285`) are recognized by `CursorWhile.isWhileSiteLoop`, and
   `CursorWhile.elimBreakL 0` eliminates every `break` from all three quoted kernel bodies.
2. Site-skipping token loop (K25 `DD:343` / K26 `DD:612` shape): skips token 0 via `continue`
   when `is_token_in_rank[0] = false`, then stops at `T.st` on token 1 with updated `token_idx = 1`
   and remainder `[T.st, token_idx += 1, while ..., after]`.
3. Source-order K25.16 / K26.15 poll loop (`T.ld` BEFORE `if head != tail: ...; break`, B1):
   - After `elimBreakL 0`, step 1 stops at `T.ld` with `#while_brk_0 = false`.
   - Resuming after `T.ld` with `head == tail` (waiting) re-enters the loop and stops at the next `T.ld`.
   - Resuming after `T.ld` with `head != tail` (ready) sets `#while_brk_0 = true`, skips any
     post-`break` statement, and exits cleanly to `[afterSite]` (no `breakRefusal`).
   - Also tests K28 `DC:242` (`if retired: break` before `T.ld`) both before and after `elimBreakL 0`.
4. Refusal controls: `fuel = 0` returns `fuelRefusal`; raw top-level `break` / `continue` return
   `breakRefusal` / `continueRefusal`; shadowing `#while_brk_0` returns `breakFlagRefusal`. -/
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

private def mkFrame (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  ⟨.single default, names, [], none⟩

/-! ## 1. Quoted DeepEP `while` loops and `elimBreakL` on all three kernels -/

private def k25Body := kernelBody VeriTile.Bench.References.DispatchPatched.programP1P2
private def k26Body := kernelBody VeriTile.Bench.References.CachedDispatchPatched.programP1
private def k28Body := kernelBody VeriTile.Bench.References.CombinePatched.programP1

private def k25Whiles := collectWhile k25Body
private def k26Whiles := collectWhile k26Body
private def k28Whiles := collectWhile k28Body

-- K25 has 4 site-bearing `while` loops (`DD:332` K25.5, `DD:343` K25.7, `DD:451` K25.15, `DD:452` K25.16).
#guard k25Whiles.length == 4
#guard k25Whiles.all (CursorWhile.isWhileSiteLoop [])

-- K26 has 4 site-bearing `while` loops (`DD:601` K26.4, `DD:612` K26.6, `DD:693` K26.14, `DD:694` K26.15).
#guard k26Whiles.length == 4
#guard k26Whiles.all (CursorWhile.isWhileSiteLoop [])

-- K28 has 3 site-bearing `while` loops (`DC:171` K28.3, `DC:242` K28.13, `DC:285` K28.21).
#guard k28Whiles.length == 3
#guard k28Whiles.all (CursorWhile.isWhileSiteLoop [])

-- `elimBreakL 0` succeeds on all three quoted kernel bodies and leaves zero `.breakLoop`.
#guard CursorWhile.hasAnyBreakL k25Body &&
  match CursorWhile.elimBreakL 0 k25Body with
  | .ok b => !CursorWhile.hasAnyBreakL b
  | .error _ => Bool.false

#guard CursorWhile.hasAnyBreakL k26Body &&
  match CursorWhile.elimBreakL 0 k26Body with
  | .ok b => !CursorWhile.hasAnyBreakL b
  | .error _ => Bool.false

#guard CursorWhile.hasAnyBreakL k28Body &&
  match CursorWhile.elimBreakL 0 k28Body with
  | .ok b => !CursorWhile.hasAnyBreakL b
  | .error _ => Bool.false

/-! ## 2. Site-skipping token `while` loop (K25 `DD:343` / K26 `DD:612` shape) -/

private def tokenInc : Statement := .update (.variable `token_idx) .add (.integer 1)
private def tokenWhile : Statement :=
  .whileLoop (.binary .lt (.ident `token_idx) (.ident `token_end_idx))
    [.branch (.binary .eq (.ident `token_idx) (.integer 0)) [tokenInc, .continueLoop] [],
     stSite, tokenInc]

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

/-! ## 3. Source-order K25.16 / K26.15 poll `while` loop (`T.ld` BEFORE `break`, B1 fix) -/

/-- Reviewer's exact B1 probe (K25.16 `DD:452–458`, K26.15 `DD:694–700` source order):
`T.ld` comes FIRST, followed by `if head != tail_val: post_flag = 1; break`, followed by a
post-`break` statement `ran_after = 1` to verify trailing body statements are skipped on exit. -/
private def k25PollSourceOrder : Statement :=
  .whileLoop (.binary .eq (.ident `tid) (.integer 0))
    [ldSite,
     .branch (.binary .ne (.ident `head) (.ident `tail_val))
       [.assign (.variable `done) (.integer 1), .breakLoop] [],
     .assign (.variable `ran_after) (.integer 1)]

private def k25PollElim : List Statement :=
  match CursorWhile.elimBreakL 0 [k25PollSourceOrder, afterSite] with
  | .ok ss => ss
  | .error _ => []

private def brk0 : Name := CursorWhile.breakFlagName 0

private def k25PollResumeTodo : List Statement :=
  match k25PollElim with
  | [_, loopStmt@(.whileLoop _ body'), after] => body'.drop 1 ++ [loopStmt, after]
  | _ => []

-- Step 1 (before `ldSite`, `tid = 0`): sets `#while_brk_0 = false` and stops at `ldSite`
-- with exact continuation `ldSite :: k25PollResumeTodo`.
example : (runWalk 1 k25PollElim
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map
      (fun fr => (fr.1.names.lookup brk0, fr.2)) =
    .ok (some (.boolean Bool.false), ldSite :: k25PollResumeTodo) := by rfl'

-- Step 2a (resume after `ldSite` when STILL WAITING, `head == tail_val`):
-- `ran_after = 1` runs, `#while_brk_0` stays `false`, loop re-enters and stops at the next `ldSite`.
example : (runWalk 1 k25PollResumeTodo
    (mkFrame [(brk0, .boolean Bool.false), (`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map
      (fun fr => (fr.1.names.lookup `ran_after, fr.2.head?)) =
    .ok (some (.integer 1), some ldSite) := by rfl'

-- Step 2b (resume after `ldSite` when READY, `head != tail_val` — the B1 exit round!):
-- sets `done = 1` and `#while_brk_0 = true`, skips `ran_after = 1`, exits the loop cleanly to
-- `[afterSite]` with NO `breakRefusal`.
example : (runWalk 1 k25PollResumeTodo
    (mkFrame [(brk0, .boolean Bool.false), (`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 1)])).map
      (fun fr => (fr.1.names.lookup `done, fr.1.names.lookup `ran_after, fr.1.names.lookup brk0, fr.2)) =
    .ok (some (.integer 1), none, some (.boolean Bool.true), [afterSite]) := by rfl'

-- Non-polling thread (`tid = 1`): skips the loop directly to `[afterSite]`.
example : (runWalk 1 k25PollElim
    (mkFrame [(`tid, .integer 1), (`head, .integer 0), (`tail_val, .integer 0)])).map Prod.snd =
    .ok [afterSite] := by rfl'

-- Nested K25/K26 shape (`DD:451 ⊃ DD:452` / `DD:693 ⊃ DD:694`, review 8110974023 F1):
-- `fuel` is shared across `while` nesting, so entry at `fuel = 1` fails closed with `fuelRefusal`,
-- entry at `fuel = 2` sets `#while_brk_1 = false` and stops at `ldSite`, and outer re-entry with a
-- stale `#while_brk_1 = true` resets `#while_brk_1 = false` and re-enters the inner poll loop.
private def brk1 : Name := CursorWhile.breakFlagName 1

private def k25NestedWhile : Statement :=
  .whileLoop (.binary .lt (.ident `recv_count) (.ident `total_count))
    [k25PollSourceOrder, afterSite]

private def k25NestedElim : List Statement :=
  match CursorWhile.elimBreakL 0 [k25NestedWhile] with
  | .ok ss => ss
  | .error _ => []

example : (runWalk 1 k25NestedElim
    (mkFrame [(`recv_count, .integer 0), (`total_count, .integer 2),
      (`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map Prod.snd =
    .error CursorWhile.fuelRefusal := by rfl'

example : (runWalk 2 k25NestedElim
    (mkFrame [(`recv_count, .integer 0), (`total_count, .integer 2),
      (`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map
      (fun fr => (fr.1.names.lookup brk1, fr.2.head?)) =
    .ok (some (.boolean Bool.false), some ldSite) := by rfl'

example : (runWalk 2 k25NestedElim
    (mkFrame [(brk1, .boolean Bool.true), (`recv_count, .integer 1), (`total_count, .integer 2),
      (`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map
      (fun fr => (fr.1.names.lookup brk1, fr.2.head?)) =
    .ok (some (.boolean Bool.false), some ldSite) := by rfl'

/-! ## 4. K28 `DC:242` poll `while` loop (`break` before `T.ld`) -/

private def k28PollWhile : Statement :=
  .whileLoop (.binary .eq (.ident `tid) (.integer 0))
    [.branch (.binary .ne (.ident `head) (.ident `tail_val)) [.breakLoop] [],
     ldSite]

private def k28PollElim : List Statement :=
  match CursorWhile.elimBreakL 0 [k28PollWhile, afterSite] with
  | .ok ss => ss
  | .error _ => []

-- Waiting (`head == tail_val`): stops at `ldSite`.
example : (runWalk 1 k28PollElim
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map
      (fun fr => fr.2.head?) =
    .ok (some ldSite) := by rfl'

-- Ready (`head != tail_val`): skips `ldSite` and exits straight to `[afterSite]`.
example : (runWalk 1 k28PollElim
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 1)])).map Prod.snd =
    .ok [afterSite] := by rfl'

-- Direct walker (without `elimBreakL`) also handles `break` before the first site.
example : (runWalk 1 [k28PollWhile, afterSite]
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 1)])).map Prod.snd =
    .ok [afterSite] := by rfl'

/-! ## 5. Refusal controls -/

-- `fuel = 0` fails closed with `fuelRefusal`.
example : (runWalk 0 k28PollElim
    (mkFrame [(`tid, .integer 0), (`head, .integer 0), (`tail_val, .integer 0)])).map Prod.snd =
    .error CursorWhile.fuelRefusal := by rfl'

-- Raw top-level `break` / `continue` outside a `while` loop return `breakRefusal` / `continueRefusal`.
example : (runWalk 1 [.breakLoop] (mkFrame [])).map Prod.snd =
    .error CursorWhile.breakRefusal := by rfl'

example : (runWalk 1 [.continueLoop] (mkFrame [])).map Prod.snd =
    .error CursorWhile.continueRefusal := by rfl'

-- Shadowing the reserved `#while_brk_0` flag in a `while` body with `break` is refused by name.
#guard match CursorWhile.elimBreakL 0
    [.whileLoop (.boolean Bool.true) [.assign (.variable brk0) (.boolean Bool.false), .breakLoop]] with
  | .error e => e == CursorWhile.breakFlagRefusal
  | .ok _ => Bool.false

/-! ## 6. Axiom audit -/

/-! ## #2879. Local walk fuel and the number of communication rounds are independent.

Drive the program's actual segment and continuation, with a synthetic response at each
cut. This tests how the cursor resumes, not whether a scheduler can deliver the responses. -/

private def probePC (i : Nat) : Except String Cursor :=
  .ok (Cursor.start (mkFrame [(SyncCut.threadsName, .integer 32),
    (`token_idx, .integer i), (`token_end_idx, .integer 2)])
    [.whileLoop (.binary .lt (.ident `token_idx) (.ident `token_end_idx)) [afterSite, tokenInc]])

private noncomputable def probeProgram (fuel : Nat) :=
  CursorWhile.program w (fun _ => none) fuel

-- Zero fuel permits an already false guard. A true guard fails the segment even though
-- inspecting next in isolation would also return finish.
example (σ : DistState) :
    ((probeProgram 0).segment (probePC 2)).run σ = some σ := by rfl'
example (σ : DistState) :
    ((probeProgram 0).segment (probePC 0)).run σ = none := by rfl'

example (σ : DistState) :
    (probeProgram 0).next (probePC 0) σ = .finish := by rfl'

private noncomputable def probeTrace : Nat → Except String Cursor → DistState → Option (List Nat)
  | 0, _, _ => none
  | n + 1, p, σ => do
    let σ' ← ((probeProgram 1).segment p).run σ
    match (probeProgram 1).next p σ' with
    | .emitGroup ⟨_, .bump _, _⟩ [] k => return 0 :: (← probeTrace n (k [none]) σ')
    | .emitGroup ⟨_, .wait _ .ge threshold _, _⟩ [] k =>
      return threshold :: (← probeTrace n (k [none]) σ')
    | .finish => return []
    | _ => none

-- One unit per walk suffices for two rounds. The second wait retains the first phase.
example : probeTrace 5 (probePC 0) (.single default) = some [0, 32, 0, 64] := by rfl'
example : probeTrace 5 (probePC 1) (.single default) = some [0, 32] := by rfl'

#axiomsClean CursorWhile.rewriteBreakS_no_own_break
#axiomsClean CursorWhile.rewriteBreakL_no_own_break
#axiomsClean CursorWhile.walkS_sound
#axiomsClean CursorWhile.walkL_sound
#axiomsClean CursorWhile.walkS_home
#axiomsClean CursorWhile.walkL_home
#axiomsClean CursorWhile.walk_sound
#axiomsClean CursorWhile.program_sound
#axiomsClean CursorWhile.walk_home
#axiomsClean CursorWhile.next_determine
#axiomsClean CursorWhile.rewrittenLaunchAt_program
#axiomsClean CursorWhile.rewrittenLaunchAt_start
#axiomsClean CursorWhile.rewrittenLaunchAt_footprints

end TileScaleCursorWhileTests
