import bench.tilelang.deepep_v1.GeneratedK27Launch

/-! # #2597 K27: where the scan threads of the generated launch stop (non-vacuity, owner list 83 item 4d)

UNSIGNED, CANDIDATE, NO CLAIM.

- `scan_walk_fails`: the nested walk of the scan arm (`DC:41`–`DC:69`, patched 45–73) fails in
  every frame, for every check, continuation and library. Every statement before `DC:52` is a
  plain segment statement, so the walk either fails inside that prefix or reaches `DC:52`, which
  it refuses with `Nested.loopRefusal` (`genK27_dc52_refused`). Whichever happens, no walk
  through the scan arm completes. So a scan thread whose start walk selects the scan arm issues
  no event (its next step is `finish`), and the field theorems of `GeneratedK27Fields` say
  nothing about scan-arm events.

Not proved here: that the start cursor of a scan CTA selects the scan arm (the launch facts run
and `bx == 0` evaluates to false), and the first step of a CTA-0 thread (the `DC:36` arrival).
The symbolic run of the launch facts stops on `Name` equality tests of the frame lookups, which
the `simp` set used for K24's `genK24P_declare_after` does not decide here. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Start
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27

theorem seq_err {A : Fx} {W : Walk} (h : ∀ g, ∃ e, W.run g = .error e) (f : Expr.Frame) :
    ∃ e, (Walk.seq A W).run f = .error e := by
  simp only [Walk.seq]
  cases A.run f with
  | error e => exact ⟨e, rfl⟩
  | ok g => exact h g

theorem scan_walk_fails (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (after : List Statement) (K : Walk) (lib : Ops.Library) :
    ∀ f, ∃ e, (Nested.walkL ctx [] chk k27Scan after K lib).run f = .error e := by
  simp only [k27Scan, Nested.walkL, Nested.walkS, Nested.plain, List.cons_append, List.nil_append]
  simp +decide only [Cursor.site, Macro.anyNested, Macro.anyNestedList, if_false, if_true, Bool.false_eq_true, Bool.or_false]
  repeat (first | exact fun f => ⟨_, rfl⟩ | refine seq_err ?_)

#axiomsClean seq_err
#axiomsClean scan_walk_fails
#print axioms scan_walk_fails

end VeriTile.Bench.DeepEP.GeneratedK27Start
