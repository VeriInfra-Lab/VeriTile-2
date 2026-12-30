import VeriTile.TileLang.Scale.UnifiedScaleLaunch
import VeriTile.Meta.StatementAudit

/-! TileScale (#2596): Complete `Unroll` agreement and exact divergence characterization for
`UnifiedScaleLaunch` (`landedScaleTable`, `Cursor.resolveCutWithScale`, and
`Unroll.programWithTable`) against frozen `Unroll.program` and every landed per-cut resolver:

1. **Generic `Unroll` table-to-table & table-to-frozen agreement**:
   - `Unroll.programWithTable_eq_programWithTable`: for any two `ScaleCutTable` records whose
     `site`, `resolve`, and `widenProgressExit` agree on a scoped statement invariant without
     explicit `uint32 -> int32` cast guards, `Unroll.programWithTable` produces identical
     `segment` and `next` functions.
   - `Unroll.programWithTable_eq_program`: generic table-to-frozen `Unroll.program` agreement.
2. **Exact frozen `Unroll` agreement for `landedScaleTable`** (closing the gap noted in
   `UnifiedScaleLaunch.lean`):
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_program`: on `noScaleExtList p.todo`,
     `unrollProgramWithScale` agrees identically with frozen `Unroll.program`.
3. **Exact per-cut `Unroll` agreement for every landed cut in `landedScaleTable`**:
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_blockTransfer`: exact agreement with
     `Unroll.programWithBlockTransfer` on `blockTransferOnlyList p.todo` (including `T.put_block`
     and `T.get_block` inside `T.serial` loops).
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_fenceSys`: exact agreement with
     `Unroll.programWithFenceSys` on `fenceSysOnlyList p.todo` (including `T.fence_sys` /
     `T.fence_gpu` inside `T.serial` loops).
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_peerCopy`: exact agreement with
     `Unroll.programWithPeerCopy` on `peerCopyOnlyList p.todo` (including peer-keyword `T.copy`
     and statement-form `.invoke `T.atomic_add _` inside `T.serial` loops).
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_putBlock`: exact agreement with
     `Unroll.programWithPutBlock` on `putBlockOnlyList p.todo` when no loop encloses a
     block/warp transfer (`Macro.anyNestedList Unroll.hasLoopProgressTransfer p.todo = Bool.false`).
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_getBlock`: exact agreement with
     `Unroll.programWithGetBlock` on `getBlockOnlyList p.todo` when no loop encloses a
     block/warp transfer.
   - `UnifiedScaleLaunch.unrollProgramWithScale_eq_getWarp`: exact agreement with
     `Unroll.programWithGetWarp` on `getWarpOnlyList p.todo` when no loop encloses a
     block/warp transfer.
   - `UnifiedScaleLaunch.nestedProgramWithScale_eq_uint32Guard`: exact `Nested` agreement with
     `Nested.programWithUint32Guard` on `uint32GuardOnlyList p.todo` (`Uint32GuardCut` defines
     `Cursor` and `Nested`, not `Unroll`).
4. **Sharpness / counterexamples**:
   The four side conditions above are strictly necessary:
   - Loop-nested `T.put_block`, `T.get_block`, and `T.get_warp` diverge between
     `unrollProgramWithScale` (which widens DL-123 via `Unroll.exitAtWithBlockTransfer` to carry
     `PutCut.reserved` progress bindings across unit-iteration boundaries) and the standalone
     per-cut `Unroll` programs (`Unroll.programWithPutBlock`, `Unroll.programWithGetBlock`,
     `Unroll.programWithGetWarp`, which use strict `Unroll.exitAt` and return
     `.error Unroll.scopeRefusal`).
   - Assignment-form `.assign _ (.call `T.atomic_add _)` diverges between
     `unrollProgramWithScale` (where `Cursor.siteWithScale` classifies it as a cut site and
     `Unroll.cutInWithTable` returns `.error PeerCopyCut.atomicAddRefusal`) and
     `Unroll.programWithPeerCopy` (which uses frozen `Cursor.site`, classifying it as non-site
     so it stays in the local prefix).
   Concrete counterexample theorems witnessing all four divergences are proved in
   `tests/lean/TileScaleUnifiedUnrollAgreement.lean`.

**Strictly additive:** leaves `UnifiedScaleLaunch.lean`, `CursorLoop.lean`, every cut module,
and every frozen definition completely untouched. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec

open private mapNextUSL from VeriTile.TileLang.Scale.UnifiedScaleLaunch
open private mapNext from VeriTile.TileLang.Scale.CursorLoop
open private mapNextBT from VeriTile.TileLang.Scale.BlockTransferProgram
open private mapNextFenceSys from VeriTile.TileLang.Scale.FenceSysCut

/-! ## Part 1: Scoped AST Invariants & Generic `Unroll` Table-to-Table Agreement -/

mutual
/-- `P_top` holds on every statement outside a `.loop`, while `P_loop` holds on every statement
inside every `.loop` body. -/
def allStmtsScopedS (P_top P_loop : Statement → Prop) : Statement → Prop
  | s@(.branch _ yes no) =>
    P_top s ∧ allStmtsScopedL P_top P_loop yes ∧ allStmtsScopedL P_top P_loop no
  | s@(.loop _ _ _ body) => P_top s ∧ allStmtsL P_loop body
  | s@(.whileLoop _ body) => P_top s ∧ allStmtsScopedL P_top P_loop body
  | s@(.role _ body) => P_top s ∧ allStmtsScopedL P_top P_loop body
  | s@(.kernel _ _ body) => P_top s ∧ allStmtsScopedL P_top P_loop body
  | s => P_top s

/-- List-level version of `allStmtsScopedS`. -/
def allStmtsScopedL (P_top P_loop : Statement → Prop) : List Statement → Prop
  | [] => True
  | s :: ss => allStmtsScopedS P_top P_loop s ∧ allStmtsScopedL P_top P_loop ss
end

private theorem walk_ext_uua {W₁ W₂ : Walk}
    (hr : ∀ f, W₁.run f = W₂.run f)
    (hR : ∀ f, W₁.reads f = W₂.reads f)
    (hW : ∀ f, W₁.writes f = W₂.writes f) : W₁ = W₂ := by
  cases W₁; cases W₂
  congr <;> funext f
  · exact hr f
  · exact hR f
  · exact hW f

private theorem fx_ext_uua {A B : Fx}
    (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads) (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem mem_of_dropWhile_eq_cons_uua {α : Type} {p : α → Bool} {l : List α}
    {t : α} {S : List α} (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

private theorem sizeOf_append_right_uua {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem allStmtsS_head_uua {P : Statement → Prop} {s : Statement} (h : allStmtsS P s) :
    P s := by
  cases s <;> first | exact h | exact h.1

private theorem allStmtsL_append_uua {P : Statement → Prop} {xs ys : List Statement}
    (hx : allStmtsL P xs) (hy : allStmtsL P ys) : allStmtsL P (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons s ss ih => exact ⟨hx.1, ih hx.2⟩

private theorem allStmtsL_append_inv_uua {P : Statement → Prop} {xs ys : List Statement}
    (h : allStmtsL P (xs ++ ys)) : allStmtsL P xs ∧ allStmtsL P ys := by
  induction xs with
  | nil => exact ⟨trivial, h⟩
  | cons s ss ih =>
    have ⟨h1, h2⟩ := ih h.2
    exact ⟨⟨h.1, h1⟩, h2⟩

private theorem allStmtsScopedL_append {P_top P_loop : Statement → Prop} {xs ys : List Statement}
    (hx : allStmtsScopedL P_top P_loop xs) (hy : allStmtsScopedL P_top P_loop ys) :
    allStmtsScopedL P_top P_loop (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons s ss ih => exact ⟨hx.1, ih hx.2⟩

private theorem allStmtsScopedL_dropWhile {P_top P_loop : Statement → Prop} {p : Statement → Bool}
    {ss : List Statement} (h : allStmtsScopedL P_top P_loop ss) :
    allStmtsScopedL P_top P_loop (ss.dropWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.dropWhile_cons_of_pos hx]; exact ih h.2
    · rw [List.dropWhile_cons_of_neg hx]; exact h

private theorem allStmtsL_takeWhile_uua {P : Statement → Prop} {p : Statement → Bool}
    {ss : List Statement} (h : allStmtsL P ss) : allStmtsL P (ss.takeWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.takeWhile_cons_of_pos hx]; exact ⟨h.1, ih h.2⟩
    · rw [List.takeWhile_cons_of_neg hx]; trivial

private theorem allStmtsL_dropWhile_uua {P : Statement → Prop} {p : Statement → Bool}
    {ss : List Statement} (h : allStmtsL P ss) : allStmtsL P (ss.dropWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.dropWhile_cons_of_pos hx]; exact ih h.2
    · rw [List.dropWhile_cons_of_neg hx]; exact h

mutual
private theorem allStmtsS_to_scoped {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s) :
    ∀ s, allStmtsS P_loop s → allStmtsScopedS P_top P_loop s
  | .branch _ yes no, h =>
    ⟨hsub _ h.1, allStmtsL_to_scoped hsub yes h.2.1, allStmtsL_to_scoped hsub no h.2.2⟩
  | .loop _ _ _ _, h => ⟨hsub _ h.1, h.2⟩
  | .whileLoop _ body, h => ⟨hsub _ h.1, allStmtsL_to_scoped hsub body h.2⟩
  | .role _ body, h => ⟨hsub _ h.1, allStmtsL_to_scoped hsub body h.2⟩
  | .kernel _ _ body, h => ⟨hsub _ h.1, allStmtsL_to_scoped hsub body h.2⟩
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret _, h
  | .assertStatic .., h | .breakLoop, h | .continueLoop, h => hsub _ h

private theorem allStmtsL_to_scoped {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s) :
    ∀ ss, allStmtsL P_loop ss → allStmtsScopedL P_top P_loop ss
  | [], _ => trivial
  | s :: ss, h => ⟨allStmtsS_to_scoped hsub s h.1, allStmtsL_to_scoped hsub ss h.2⟩
end

mutual
private theorem allStmtsS_mono {P Q : Statement → Prop} (hm : ∀ s, P s → Q s) :
    ∀ s, allStmtsS P s → allStmtsS Q s
  | .branch _ yes no, h => ⟨hm _ h.1, allStmtsL_mono hm yes h.2.1, allStmtsL_mono hm no h.2.2⟩
  | .loop _ _ _ body, h => ⟨hm _ h.1, allStmtsL_mono hm body h.2⟩
  | .whileLoop _ body, h => ⟨hm _ h.1, allStmtsL_mono hm body h.2⟩
  | .role _ body, h => ⟨hm _ h.1, allStmtsL_mono hm body h.2⟩
  | .kernel _ _ body, h => ⟨hm _ h.1, allStmtsL_mono hm body h.2⟩
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret _, h
  | .assertStatic .., h | .breakLoop, h | .continueLoop, h => hm _ h

private theorem allStmtsL_mono {P Q : Statement → Prop} (hm : ∀ s, P s → Q s) :
    ∀ ss, allStmtsL P ss → allStmtsL Q ss
  | [], _ => trivial
  | s :: ss, h => ⟨allStmtsS_mono hm s h.1, allStmtsL_mono hm ss h.2⟩
end

mutual
private theorem allStmtsS_and {P Q : Statement → Prop} :
    ∀ s, allStmtsS P s → allStmtsS Q s → allStmtsS (fun u => P u ∧ Q u) s
  | .branch _ yes no, hp, hq =>
    ⟨⟨hp.1, hq.1⟩, allStmtsL_and yes hp.2.1 hq.2.1, allStmtsL_and no hp.2.2 hq.2.2⟩
  | .loop _ _ _ body, hp, hq => ⟨⟨hp.1, hq.1⟩, allStmtsL_and body hp.2 hq.2⟩
  | .whileLoop _ body, hp, hq => ⟨⟨hp.1, hq.1⟩, allStmtsL_and body hp.2 hq.2⟩
  | .role _ body, hp, hq => ⟨⟨hp.1, hq.1⟩, allStmtsL_and body hp.2 hq.2⟩
  | .kernel _ _ body, hp, hq => ⟨⟨hp.1, hq.1⟩, allStmtsL_and body hp.2 hq.2⟩
  | .assign .., hp, hq | .annotate .., hp, hq | .update .., hp, hq | .invoke .., hp, hq
  | .ret _, hp, hq | .assertStatic .., hp, hq | .breakLoop, hp, hq | .continueLoop, hp, hq =>
    ⟨hp, hq⟩

private theorem allStmtsL_and {P Q : Statement → Prop} :
    ∀ ss, allStmtsL P ss → allStmtsL Q ss → allStmtsL (fun u => P u ∧ Q u) ss
  | [], _, _ => trivial
  | s :: ss, hp, hq => ⟨allStmtsS_and s hp.1 hq.1, allStmtsL_and ss hp.2 hq.2⟩
end

mutual
private theorem allStmtsScopedS_to_allStmtsS {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s) :
    ∀ s, allStmtsScopedS P_top P_loop s → allStmtsS P_top s
  | .branch _ yes no, h =>
    ⟨h.1, allStmtsScopedL_to_allStmtsL hsub yes h.2.1, allStmtsScopedL_to_allStmtsL hsub no h.2.2⟩
  | .loop _ _ _ body, h => ⟨h.1, allStmtsL_mono hsub body h.2⟩
  | .whileLoop _ body, h => ⟨h.1, allStmtsScopedL_to_allStmtsL hsub body h.2⟩
  | .role _ body, h => ⟨h.1, allStmtsScopedL_to_allStmtsL hsub body h.2⟩
  | .kernel _ _ body, h => ⟨h.1, allStmtsScopedL_to_allStmtsL hsub body h.2⟩
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret _, h
  | .assertStatic .., h | .breakLoop, h | .continueLoop, h => h

private theorem allStmtsScopedL_to_allStmtsL {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s) :
    ∀ ss, allStmtsScopedL P_top P_loop ss → allStmtsL P_top ss
  | [], _ => trivial
  | s :: ss, h => ⟨allStmtsScopedS_to_allStmtsS hsub s h.1, allStmtsScopedL_to_allStmtsL hsub ss h.2⟩
end

private theorem allStmtsL_of_replayable {P : Statement → Prop}
    (hrep : ∀ s, Unroll.replayable s = Bool.true → allStmtsS P s) :
    ∀ Rb, Rb.all Unroll.replayable = Bool.true → allStmtsL P Rb
  | [], _ => trivial
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    exact ⟨hrep s h.1, allStmtsL_of_replayable hrep ss h.2⟩

private theorem allStmtsL_units {P : Statement → Prop}
    (hunit : ∀ i v B, allStmtsL P B → allStmtsS P (Unroll.unit i v B))
    (i : Name) {B : List Statement} (hB : allStmtsL P B) :
    ∀ vs : List Nat, allStmtsL P (Unroll.units i B vs)
  | [] => trivial
  | v :: vs => ⟨hunit i v B hB, allStmtsL_units hunit i hB vs⟩

private theorem takeWhile_congr_uua {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, P s → p s = q s) :
    ∀ {ss : List Statement}, allStmtsL P ss → ss.takeWhile p = ss.takeWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := heq s (allStmtsS_head_uua h.1)
    cases hq : q s
    · rw [List.takeWhile_cons_of_neg (by rw [hs, hq]; decide),
          List.takeWhile_cons_of_neg (by rw [hq]; decide)]
    · rw [List.takeWhile_cons_of_pos (by rw [hs, hq]),
          List.takeWhile_cons_of_pos hq, takeWhile_congr_uua heq h.2]

private theorem dropWhile_congr_uua {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, P s → p s = q s) :
    ∀ {ss : List Statement}, allStmtsL P ss → ss.dropWhile p = ss.dropWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := heq s (allStmtsS_head_uua h.1)
    cases hq : q s
    · rw [List.dropWhile_cons_of_neg (by rw [hs, hq]; decide),
          List.dropWhile_cons_of_neg (by rw [hq]; decide)]
    · rw [List.dropWhile_cons_of_pos (by rw [hs, hq]),
          List.dropWhile_cons_of_pos hq, dropWhile_congr_uua heq h.2]

mutual
private theorem anyNested_congr_uua {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, allStmtsS P s → p s = q s) :
    (s : Statement) → allStmtsS P s → Macro.anyNested p s = Macro.anyNested q s
  | .branch c yes no, h => by
    simp only [Macro.anyNested, heq (.branch c yes no) h, anyNestedList_congr_uua heq yes h.2.1,
      anyNestedList_congr_uua heq no h.2.2]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, heq (.loop bs it args body) h,
      anyNestedList_congr_uua heq body h.2]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, heq (.whileLoop c body) h, anyNestedList_congr_uua heq body h.2]
  | .role n body, h => by
    simp only [Macro.anyNested, heq (.role n body) h, anyNestedList_congr_uua heq body h.2]
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, heq (.kernel g bs body) h, anyNestedList_congr_uua heq body h.2]
  | .assign a b, h => by simp only [Macro.anyNested, heq (.assign a b) h]
  | .annotate a b c, h => by simp only [Macro.anyNested, heq (.annotate a b c) h]
  | .update a b c, h => by simp only [Macro.anyNested, heq (.update a b c) h]
  | .invoke a b, h => by simp only [Macro.anyNested, heq (.invoke a b) h]
  | .ret a, h => by simp only [Macro.anyNested, heq (.ret a) h]
  | .assertStatic a b, h => by simp only [Macro.anyNested, heq (.assertStatic a b) h]
  | .breakLoop, h => by simp only [Macro.anyNested, heq .breakLoop h]
  | .continueLoop, h => by simp only [Macro.anyNested, heq .continueLoop h]

private theorem anyNestedList_congr_uua {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, allStmtsS P s → p s = q s) :
    (ss : List Statement) → allStmtsL P ss → Macro.anyNestedList p ss = Macro.anyNestedList q ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Macro.anyNestedList, anyNested_congr_uua heq s h.1,
      anyNestedList_congr_uua heq ss h.2]
end

mutual
private theorem anyNested_congr_fn {p q : Statement → Bool} (heq : ∀ s, p s = q s) :
    (s : Statement) → Macro.anyNested p s = Macro.anyNested q s
  | .branch _ yes no => by
    simp only [Macro.anyNested, heq, anyNestedList_congr_fn heq yes, anyNestedList_congr_fn heq no]
  | .loop _ _ _ body => by simp only [Macro.anyNested, heq, anyNestedList_congr_fn heq body]
  | .whileLoop _ body => by simp only [Macro.anyNested, heq, anyNestedList_congr_fn heq body]
  | .role _ body => by simp only [Macro.anyNested, heq, anyNestedList_congr_fn heq body]
  | .kernel _ _ body => by simp only [Macro.anyNested, heq, anyNestedList_congr_fn heq body]
  | .assign .. | .annotate .. | .update .. | .invoke .. | .ret _
  | .assertStatic .. | .breakLoop | .continueLoop => by simp only [Macro.anyNested, heq]

private theorem anyNestedList_congr_fn {p q : Statement → Bool} (heq : ∀ s, p s = q s) :
    (ss : List Statement) → Macro.anyNestedList p ss = Macro.anyNestedList q ss
  | [] => rfl
  | s :: ss => by
    simp only [Macro.anyNestedList, anyNested_congr_fn heq s, anyNestedList_congr_fn heq ss]
end

mutual
private theorem allStmtsS_of_anyNested_false {f : Statement → Bool} :
    ∀ s, Macro.anyNested f s = Bool.false → allStmtsS (fun u => f u = Bool.false) s
  | .branch _ yes no, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact ⟨h.1.1, allStmtsL_of_anyNestedList_false yes h.1.2,
      allStmtsL_of_anyNestedList_false no h.2⟩
  | .loop _ _ _ body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact ⟨h.1, allStmtsL_of_anyNestedList_false body h.2⟩
  | .whileLoop _ body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact ⟨h.1, allStmtsL_of_anyNestedList_false body h.2⟩
  | .role _ body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact ⟨h.1, allStmtsL_of_anyNestedList_false body h.2⟩
  | .kernel _ _ body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    exact ⟨h.1, allStmtsL_of_anyNestedList_false body h.2⟩
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret _, h
  | .assertStatic .., h | .breakLoop, h | .continueLoop, h => by
    simpa [Macro.anyNested] using h

private theorem allStmtsL_of_anyNestedList_false {f : Statement → Bool} :
    ∀ ss, Macro.anyNestedList f ss = Bool.false → allStmtsL (fun u => f u = Bool.false) ss
  | [], _ => trivial
  | s :: ss, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    exact ⟨allStmtsS_of_anyNested_false s h.1, allStmtsL_of_anyNestedList_false ss h.2⟩
end

mutual
private theorem anyNested_false_of_allStmtsS {f : Statement → Bool} :
    ∀ s, allStmtsS (fun u => f u = Bool.false) s → Macro.anyNested f s = Bool.false
  | .branch _ yes no, h => by
    simp only [Macro.anyNested, h.1, anyNestedList_false_of_allStmtsL yes h.2.1,
      anyNestedList_false_of_allStmtsL no h.2.2, Bool.or_false]
  | .loop _ _ _ body, h => by
    simp only [Macro.anyNested, h.1, anyNestedList_false_of_allStmtsL body h.2, Bool.or_false]
  | .whileLoop _ body, h => by
    simp only [Macro.anyNested, h.1, anyNestedList_false_of_allStmtsL body h.2, Bool.or_false]
  | .role _ body, h => by
    simp only [Macro.anyNested, h.1, anyNestedList_false_of_allStmtsL body h.2, Bool.or_false]
  | .kernel _ _ body, h => by
    simp only [Macro.anyNested, h.1, anyNestedList_false_of_allStmtsL body h.2, Bool.or_false]
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret _, h
  | .assertStatic .., h | .breakLoop, h | .continueLoop, h =>
    allStmtsS_head_uua h

private theorem anyNestedList_false_of_allStmtsL {f : Statement → Bool} :
    ∀ ss, allStmtsL (fun u => f u = Bool.false) ss → Macro.anyNestedList f ss = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Macro.anyNestedList, anyNested_false_of_allStmtsS s h.1,
      anyNestedList_false_of_allStmtsL ss h.2, Bool.or_false]
end

private theorem hasUint32GuardList_false_of_allStmts {P : Statement → Prop}
    (hnoU32 : ∀ s, P s → Uint32GuardCut.hasUint32Guard s = Bool.false) :
    ∀ ss, allStmtsL P ss → Uint32GuardCut.hasUint32GuardList ss = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp [Uint32GuardCut.hasUint32GuardList, hnoU32 s (allStmtsS_head_uua h.1),
      hasUint32GuardList_false_of_allStmts hnoU32 ss h.2]

private theorem leaf_ok_uua {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_uua {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

namespace Unroll

private theorem dynamicCellsWithTable_body {table : ScaleCutTable} {cells signals : List Name}
    {bs : List Name} {it : Name} {args : List Argument} {body B' : List Statement}
    {l' : LoopForm} {i' : Name}
    (h : dynamicCellsWithTable? table cells signals (.loop bs it args body) = some (l', i', B')) :
    B' = body := by
  simp only [dynamicCellsWithTable?] at h
  split at h
  · split at h
    · split at h
      · cases h; rfl
      · cases h
    · cases h
  · cases h

private theorem unitHeadWithTable_congr (t₁ t₂ : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → t₁.site sigs s = t₂.site sigs s) (signals : List Name) :
    ∀ s, allStmtsS P s →
      unitHeadWithTable? t₁ signals s = unitHeadWithTable? t₂ signals s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  intro hs
  unfold unitHeadWithTable?
  split
  · rename_i i v w body
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have htS : allStmtsL P (t :: S) := by
        rw [← hdrop]; exact allStmtsL_dropWhile_uua hs.2
      have hlt : sizeOf t < n := by
        have := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_uua hdrop)
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [hsite signals t (allStmtsS_head_uua htS.1), ih _ hlt t rfl htS.1]
  · rfl

private theorem stopWithTable_congr (t₁ t₂ : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → t₁.site sigs s = t₂.site sigs s) (signals : List Name)
    {s : Statement} (hs : allStmtsS P s) :
    stopWithTable t₁ signals s = stopWithTable t₂ signals s := by
  unfold stopWithTable
  rw [hsite signals s (allStmtsS_head_uua hs), unitHeadWithTable_congr t₁ t₂ hsite signals s hs]

private theorem dynamicCellsWithTable_congr (t₁ t₂ : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → t₁.site sigs s = t₂.site sigs s) (cells signals : List Name)
    {s : Statement} (hs : allStmtsS P s) :
    dynamicCellsWithTable? t₁ cells signals s = dynamicCellsWithTable? t₂ cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithTable?,
      anyNestedList_congr_uua (fun u hu => stopWithTable_congr t₁ t₂ hsite signals hu) body hs.2]
  | _ => rfl

private theorem cutAfterWithTable_congr (t₁ t₂ : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → t₁.site sigs s = t₂.site sigs s)
    (hres : ∀ q s a layout, P s → t₁.resolve q s a layout = t₂.resolve q s a layout)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (hp : allStmtsL P p.todo) :
    p.cutAfterWithTable t₁ ctx layout f = p.cutAfterWithTable t₂ ctx layout f := by
  have hrest : p.restWithTable t₁ = p.restWithTable t₂ :=
    dropWhile_congr_uua (fun s hs => by rw [hsite p.signals s hs]) hp
  unfold Cursor.cutAfterWithTable
  rw [hrest]
  cases p.terminal with
  | some _ => cases p.restWithTable t₂ <;> rfl
  | none =>
    cases hr : p.restWithTable t₂ with
    | nil => rfl
    | cons s ss =>
      have hrestP : allStmtsL P (s :: ss) := by
        rw [← hr, ← hrest]; exact allStmtsL_dropWhile_uua hp
      exact hres _ s ctx.agent layout (allStmtsS_head_uua hrestP.1)

private theorem cutInWithTable_congr (t₁ t₂ : ScaleCutTable) {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s)
    (hsite : ∀ sigs s, P_top s → t₁.site sigs s = t₂.site sigs s)
    (hres : ∀ q s a layout, P_top s → t₁.resolve q s a layout = t₂.resolve q s a layout)
    (hwiden : ∀ s, allStmtsScopedS P_top P_loop s →
      t₁.widenProgressExit s = t₂.widenProgressExit s)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (hp : allStmtsScopedL P_top P_loop p.todo) :
    cutInWithTable t₁ ctx layout p f = cutInWithTable t₂ ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  have hpTop : allStmtsL P_top p.todo := allStmtsScopedL_to_allStmtsL hsub p.todo hp
  rw [cutInWithTable, cutInWithTable]
  cases hterm : p.terminal with
  | some _ => exact cutAfterWithTable_congr t₁ t₂ hsite hres ctx layout p f hpTop
  | none =>
    cases htodo : p.todo with
    | nil => exact cutAfterWithTable_congr t₁ t₂ hsite hres ctx layout p f hpTop
    | cons s ss =>
      dsimp only
      have hsScoped : allStmtsScopedS P_top P_loop s := by rw [htodo] at hp; exact hp.1
      have hsTop : allStmtsS P_top s := allStmtsScopedS_to_allStmtsS hsub s hsScoped
      rw [unitHeadWithTable_congr t₁ t₂ hsite p.signals s hsTop]
      cases hu : unitHeadWithTable? t₂ p.signals s with
      | none => exact cutAfterWithTable_congr t₁ t₂ hsite hres ctx layout p f hpTop
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hch := unitHeadWithTable_char hu
        have hbodyLoop : allStmtsL P_loop (Rb ++ t :: S) := by
          rw [hch.1] at hsScoped; exact hsScoped.2
        have htSLoop : allStmtsL P_loop (t :: S) := (allStmtsL_append_inv_uua hbodyLoop).2
        have htSScoped : allStmtsScopedL P_top P_loop (t :: S) :=
          allStmtsL_to_scoped hsub (t :: S) htSLoop
        have htTop : allStmtsS P_top t := allStmtsS_mono hsub t htSLoop.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, Bool.false_eq_true, ↓reduceIte]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            rw [hwiden s hsScoped, unitHeadWithTable_congr t₁ t₂ hsite p.signals t htTop]
            by_cases ht : (unitHeadWithTable? t₂ p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_uua Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hch.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g htSScoped rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              rw [hres _ t ctx.agent layout (allStmtsS_head_uua htTop)]

private theorem checkWithTable_congr (t₁ t₂ : ScaleCutTable) {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s)
    (hsite : ∀ sigs s, P_top s → t₁.site sigs s = t₂.site sigs s)
    (hres : ∀ q s a layout, P_top s → t₁.resolve q s a layout = t₂.resolve q s a layout)
    (hwiden : ∀ s, allStmtsScopedS P_top P_loop s →
      t₁.widenProgressExit s = t₂.widenProgressExit s)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {r : List Statement} (hr : allStmtsScopedL P_top P_loop r) :
    checkWithTable t₁ ctx layout p r = checkWithTable t₂ ctx layout p r := by
  funext f
  simp only [checkWithTable]
  rw [cutInWithTable_congr t₁ t₂ hsub hsite hres hwiden ctx layout (Nested.resume p r) f hr]

private theorem dynKWithTable_preserves (table : ScaleCutTable) {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s)
    (hrep : ∀ s, replayable s = Bool.true → allStmtsS P_loop s)
    (hunit : ∀ i v B, allStmtsL P_loop B → allStmtsS P_loop (unit i v B))
    (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : allStmtsL P_loop B) (ha : allStmtsScopedL P_top P_loop after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → allStmtsL P_loop r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → allStmtsScopedL P_top P_loop r) :
    ∀ vs f g r,
      (dynKWithTable table ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      allStmtsScopedL P_top P_loop r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWithTable_preserves table hsub hrep hunit ctx signals chk i B Wb after K
        hB ha hWb hK vs { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterContWithTable] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨-, -, rfl⟩ := leaf_ok_uua h
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB'
        have htS : allStmtsL P_loop (t :: S) := hWb _ _ _ hr₁
        have hB'Loop : allStmtsL P_loop (Rb ++ t :: S) :=
          allStmtsL_append_uua (allStmtsL_of_replayable hrep Rb hR) htS
        have hunitS : allStmtsScopedS P_top P_loop (unit i v (Rb ++ t :: S)) :=
          allStmtsS_to_scoped hsub _ (hunit i v _ hB'Loop)
        have hunitsL : allStmtsScopedL P_top P_loop (units i B vs) :=
          allStmtsL_to_scoped hsub _ (allStmtsL_units hunit i hB vs)
        exact ⟨hunitS, allStmtsScopedL_append hunitsL ha⟩
      · cases h

private theorem walkLWithTable_preserves (table : ScaleCutTable) {P_loop : Statement → Prop}
    (hrep : ∀ s, replayable s = Bool.true → allStmtsS P_loop s)
    (hunit : ∀ i v B, allStmtsL P_loop B → allStmtsS P_loop (unit i v B))
    (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l (P_top : Statement → Prop),
      (∀ s, P_loop s → P_top s) →
      (∀ s, P_top s → Uint32GuardCut.hasUint32Guard s = Bool.false) →
      ∀ after K, allStmtsScopedL P_top P_loop l → allStmtsScopedL P_top P_loop after →
      (∀ f g r, K.run f = .ok (g, r) → allStmtsScopedL P_top P_loop r) →
      ∀ f g r, (walkLWithTable table ctx signals chk l after K lib).run f = .ok (g, r) →
        allStmtsScopedL P_top P_loop r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro P_top hsub hnoU32 after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    have hK' : ∀ f g r, (walkLWithTable table ctx signals chk ss after K lib).run f = .ok (g, r) →
        allStmtsScopedL P_top P_loop r :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
        P_top hsub hnoU32 after K hl.2 ha hK
    have hcons : allStmtsScopedL P_top P_loop (s :: (ss ++ after)) :=
      ⟨hl.1, allStmtsScopedL_append hl.2 ha⟩
    change (walkSWithTable table ctx signals chk s (ss ++ after)
      (walkLWithTable table ctx signals chk ss after K lib) lib).run f = .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      have hs_u32 : Uint32GuardCut.hasUint32Guard (.branch c yes no) = Bool.false :=
        hnoU32 _ hl.1.1
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.1.1
      have hm_none : (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) = none := by
        rw [hbc]; cases table.enableLocalUint32Guard <;> rfl
      simp only [walkSWithTable, hm_none] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_uua hrun; exact hcons
      · split at hrun
        · obtain ⟨b, -, hrun⟩ := cond_ok_uua
            (fun v hv => by cases v with | boolean b => exact absurd rfl (hv b) | _ => rfl) hrun
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl P_top hsub hnoU32 (ss ++ after) _ hl.1.2.2
              (allStmtsScopedL_append hl.2 ha) hK' f g r hrun
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl P_top hsub hnoU32 (ss ++ after) _ hl.1.2.1
              (allStmtsScopedL_append hl.2 ha) hK' f g r hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | loop bs it args body =>
      simp only [walkSWithTable, plainWithTable] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_uua hrun; exact hcons
      · split at hrun
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCellsWithTable_body hdyn).symm
          obtain ⟨vs, -, hrun⟩ := Expr.bind_ok hrun
          have hWbLoop : ∀ f g r,
              (walkLWithTable table ctx signals chk body [] (.leaf (chk []) []) lib).run f =
                .ok (g, r) →
              allStmtsL P_loop r := by
            intro f' g' r' h'
            have hsc := ih (sizeOf body)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              body rfl P_loop (fun _ h => h) (fun u hu => hnoU32 u (hsub u hu)) [] _
              (allStmtsL_to_scoped (fun _ h => h) body hl.1.2) trivial
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_uua hl'; trivial) f' g' r' h'
            exact allStmtsScopedL_to_allStmtsL (fun _ h => h) r' hsc
          exact dynKWithTable_preserves table hsub hrep hunit ctx signals chk i' body _
            (ss ++ after) _ hl.1.2 (allStmtsScopedL_append hl.2 ha) hWbLoop hK' vs f g r hrun
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun
    | _ =>
      simp only [walkSWithTable, plainWithTable] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_uua hrun; exact hcons
      · split at hrun
        · rename_i hdyn; simp [dynamicCellsWithTable?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun

private theorem dynKWithTable_congr (t₁ t₂ : ScaleCutTable) {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s)
    (hsite : ∀ sigs s, P_top s → t₁.site sigs s = t₂.site sigs s)
    (hrep : ∀ s, replayable s = Bool.true → allStmtsS P_loop s)
    (hunit : ∀ i v B, allStmtsL P_loop B → allStmtsS P_loop (unit i v B))
    (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, allStmtsScopedL P_top P_loop r → chk₁ r = chk₂ r)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : allStmtsL P_loop B) (ha : allStmtsScopedL P_top P_loop after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → allStmtsL P_loop r) :
    ∀ vs,
      dynKWithTable t₁ ctx signals chk₁ i B Wb after K vs =
        dynKWithTable t₂ ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynKWithTable_congr t₁ t₂ hsub hsite hrep hunit ctx signals chk₁ chk₂ hchk
      i B Wb after K hB ha hWb vs
    have hiter : ∀ g r, allStmtsL P_loop r →
        iterContWithTable t₁ ctx signals chk₁ i v (units i B vs ++ after)
          (dynKWithTable t₁ ctx signals chk₁ i B Wb after K vs) g r =
        iterContWithTable t₂ ctx signals chk₂ i v (units i B vs ++ after)
          (dynKWithTable t₂ ctx signals chk₂ i B Wb after K vs) g r := by
      intro g r hr
      cases r with
      | nil => exact ih
      | cons t S =>
        have htTop : allStmtsS P_top t := allStmtsS_mono hsub t hr.1
        simp only [iterContWithTable, hsite signals t (allStmtsS_head_uua htTop),
          unitHeadWithTable_congr t₁ t₂ hsite signals t htTop]
        split
        · apply walk_ext_uua <;> intro f
          · simp only [Walk.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hB'Loop : allStmtsL P_loop (Rb ++ t :: S) :=
                allStmtsL_append_uua (allStmtsL_of_replayable hrep Rb hR) hr
              have hscAll : allStmtsScopedL P_top P_loop
                  (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                ⟨allStmtsS_to_scoped hsub _ (hunit i v _ hB'Loop),
                  allStmtsScopedL_append (allStmtsL_to_scoped hsub _ (allStmtsL_units hunit i hB vs)) ha⟩
              simp only [bind, Except.bind, Walk.leaf, hchk _ hscAll]
          · simp only [Walk.cond, Fx.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hB'Loop : allStmtsL P_loop (Rb ++ t :: S) :=
                allStmtsL_append_uua (allStmtsL_of_replayable hrep Rb hR) hr
              have hscAll : allStmtsScopedL P_top P_loop
                  (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                ⟨allStmtsS_to_scoped hsub _ (hunit i v _ hB'Loop),
                  allStmtsScopedL_append (allStmtsL_to_scoped hsub _ (allStmtsL_units hunit i hB vs)) ha⟩
              simp only [Walk.leaf, Fx.cond, hchk _ hscAll]
          · simp only [Walk.cond, Fx.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hB'Loop : allStmtsL P_loop (Rb ++ t :: S) :=
                allStmtsL_append_uua (allStmtsL_of_replayable hrep Rb hR) hr
              have hscAll : allStmtsScopedL P_top P_loop
                  (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                ⟨allStmtsS_to_scoped hsub _ (hunit i v _ hB'Loop),
                  allStmtsScopedL_append (allStmtsL_to_scoped hsub _ (allStmtsL_units hunit i hB vs)) ha⟩
              simp only [Walk.leaf, Fx.cond, hchk _ hscAll]
        · rfl
    apply walk_ext_uua <;> intro f
    · simp only [dynKWithTable, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => simp only [bind, Except.bind]; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]
    · simp only [dynKWithTable, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => dsimp only; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]
    · simp only [dynKWithTable, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => dsimp only; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]

private theorem walkLWithTable_congr (t₁ t₂ : ScaleCutTable) {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s)
    (hsite : ∀ sigs s, P_top s → t₁.site sigs s = t₂.site sigs s)
    (hnoU32 : ∀ s, P_top s → Uint32GuardCut.hasUint32Guard s = Bool.false)
    (hrep : ∀ s, replayable s = Bool.true → allStmtsS P_loop s)
    (hunit : ∀ i v B, allStmtsL P_loop B → allStmtsS P_loop (unit i v B))
    (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, allStmtsScopedL P_top P_loop r → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂, allStmtsScopedL P_top P_loop l → allStmtsScopedL P_top P_loop after →
      K₁ = K₂ →
      walkLWithTable t₁ ctx signals chk₁ l after K₁ lib =
        walkLWithTable t₂ ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K₁ K₂ hl.2 ha hK
    have hss_after : allStmtsScopedL P_top P_loop (ss ++ after) := allStmtsScopedL_append hl.2 ha
    have hcons : allStmtsScopedL P_top P_loop (s :: (ss ++ after)) := ⟨hl.1, hss_after⟩
    have hsTop : allStmtsS P_top s := allStmtsScopedS_to_allStmtsS hsub s hl.1
    have hstop : stopWithTable t₁ signals s = stopWithTable t₂ signals s :=
      stopWithTable_congr t₁ t₂ hsite signals hsTop
    show walkSWithTable t₁ ctx signals chk₁ s (ss ++ after)
        (walkLWithTable t₁ ctx signals chk₁ ss after K₁ lib) lib =
      walkSWithTable t₂ ctx signals chk₂ s (ss ++ after)
        (walkLWithTable t₂ ctx signals chk₂ ss after K₂ lib) lib
    rw [hK']
    cases s with
    | branch c yes no =>
      have hs_u32 : Uint32GuardCut.hasUint32Guard (.branch c yes no) = Bool.false :=
        hnoU32 _ hl.1.1
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.1.1
      have hy_u32 : Uint32GuardCut.hasUint32GuardList yes = Bool.false := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.1.2
      have hno_u32 : Uint32GuardCut.hasUint32GuardList no = Bool.false := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.2
      have hm1 : (if t₁.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) = none := by
        rw [hbc]; cases t₁.enableLocalUint32Guard <;> rfl
      have hm2 : (if t₂.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) = none := by
        rw [hbc]; cases t₂.enableLocalUint32Guard <;> rfl
      have hy_eq := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after)
        (walkLWithTable t₂ ctx signals chk₂ ss after K₂ lib)
        (walkLWithTable t₂ ctx signals chk₂ ss after K₂ lib) hl.1.2.1 hss_after rfl
      have hno_eq := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after)
        (walkLWithTable t₂ ctx signals chk₂ ss after K₂ lib)
        (walkLWithTable t₂ ctx signals chk₂ ss after K₂ lib) hl.1.2.2 hss_after rfl
      have hany_y : Macro.anyNestedList (stopWithTable t₁ signals) yes =
          Macro.anyNestedList (stopWithTable t₂ signals) yes :=
        anyNestedList_congr_uua (fun u hu => stopWithTable_congr t₁ t₂ hsite signals hu) yes
          (allStmtsScopedL_to_allStmtsL hsub yes hl.1.2.1)
      have hany_n : Macro.anyNestedList (stopWithTable t₁ signals) no =
          Macro.anyNestedList (stopWithTable t₂ signals) no :=
        anyNestedList_congr_uua (fun u hu => stopWithTable_congr t₁ t₂ hsite signals hu) no
          (allStmtsScopedL_to_allStmtsL hsub no hl.1.2.2)
      simp only [walkSWithTable, hstop, hm1, hm2, hy_u32, hno_u32, hany_y, hany_n,
        Bool.or_false, Bool.and_false]
      split
      · rw [hchk _ hcons]
      · split
        · congr 1; funext v
          cases v with
          | boolean b => cases b <;> simp [hy_eq, hno_eq]
          | _ => rfl
        · rfl
    | loop bs it args body =>
      have hdyn_eq : dynamicCellsWithTable? t₁ (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) =
          dynamicCellsWithTable? t₂ (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) :=
        dynamicCellsWithTable_congr t₁ t₂ hsite (threadScalarCells ctx.allocs) signals hsTop
      have hany_eq : Macro.anyNested (stopWithTable t₁ signals) (.loop bs it args body) =
          Macro.anyNested (stopWithTable t₂ signals) (.loop bs it args body) :=
        anyNested_congr_uua (fun u hu => stopWithTable_congr t₁ t₂ hsite signals hu)
          (.loop bs it args body) hsTop
      simp only [walkSWithTable, plainWithTable, hstop, hdyn_eq, hany_eq]
      split
      · rw [hchk _ hcons]
      · cases hdyn : dynamicCellsWithTable? t₂ (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some triple =>
          obtain ⟨l', i', B'⟩ := triple
          obtain rfl : body = B' := (dynamicCellsWithTable_body hdyn).symm
          dsimp only
          have hbodyScoped : allStmtsScopedL P_top P_loop body :=
            allStmtsL_to_scoped hsub body hl.1.2
          have hWbEq : walkLWithTable t₁ ctx signals chk₁ body [] (.leaf (chk₁ []) []) lib =
              walkLWithTable t₂ ctx signals chk₂ body [] (.leaf (chk₂ []) []) lib := by
            apply ih (sizeOf body)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              body rfl [] _ _ hbodyScoped trivial
            rw [hchk [] trivial]
          have hWbOut : ∀ f g r,
              (walkLWithTable t₂ ctx signals chk₂ body [] (.leaf (chk₂ []) []) lib).run f =
                .ok (g, r) →
              allStmtsL P_loop r := by
            intro f g r hrun
            have hsc := walkLWithTable_preserves t₂ hrep hunit ctx signals chk₂ lib body P_loop
              (fun _ h => h) (fun u hu => hnoU32 u (hsub u hu)) [] _
              (allStmtsL_to_scoped (fun _ h => h) body hl.1.2) trivial
              (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_uua hl'; trivial) f g r hrun
            exact allStmtsScopedL_to_allStmtsL (fun _ h => h) r hsc
          rw [hWbEq]
          congr 1; funext vs
          exact dynKWithTable_congr t₁ t₂ hsub hsite hrep hunit ctx signals chk₁ chk₂ hchk
            i' body _ (ss ++ after) _ hl.1.2 hss_after hWbOut vs
    | _ =>
      have hdyn_eq : dynamicCellsWithTable? t₁ (threadScalarCells ctx.allocs) signals _ =
          dynamicCellsWithTable? t₂ (threadScalarCells ctx.allocs) signals _ :=
        dynamicCellsWithTable_congr t₁ t₂ hsite (threadScalarCells ctx.allocs) signals hsTop
      have hany_eq : Macro.anyNested (stopWithTable t₁ signals) _ =
          Macro.anyNested (stopWithTable t₂ signals) _ :=
        anyNested_congr_uua (fun u hu => stopWithTable_congr t₁ t₂ hsite signals hu) _ hsTop
      simp only [walkSWithTable, plainWithTable, hstop, hdyn_eq, hany_eq]
      split
      · rw [hchk _ hcons]
      · split
        · rename_i hdyn; simp [dynamicCellsWithTable?] at hdyn
        · rfl

/-- Generic `Unroll` agreement between any two `ScaleCutTable` instances whose `site`,
`resolve`, and `widenProgressExit` agree on a scoped statement invariant without explicit
`uint32 -> int32` cast guards. -/
theorem programWithTable_eq_programWithTable (t₁ t₂ : ScaleCutTable)
    {P_top P_loop : Statement → Prop}
    (hsub : ∀ s, P_loop s → P_top s)
    (hsite : ∀ sigs s, P_top s → t₁.site sigs s = t₂.site sigs s)
    (hres : ∀ q s a layout, P_top s → t₁.resolve q s a layout = t₂.resolve q s a layout)
    (hnoU32 : ∀ s, P_top s → Uint32GuardCut.hasUint32Guard s = Bool.false)
    (hwiden : ∀ s, allStmtsScopedS P_top P_loop s →
      t₁.widenProgressExit s = t₂.widenProgressExit s)
    (hrep : ∀ s, replayable s = Bool.true → allStmtsS P_loop s)
    (hunit : ∀ i v B, allStmtsL P_loop B → allStmtsS P_loop (unit i v B))
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : allStmtsScopedL P_top P_loop p.todo) :
    (programWithTable t₁ ctx layout lib).segment (.ok p) =
      (programWithTable t₂ ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithTable t₁ ctx layout lib).next (.ok p) σ =
      (programWithTable t₂ ctx layout lib).next (.ok p) σ := by
  have hpTop : allStmtsL P_top p.todo := allStmtsScopedL_to_allStmtsL hsub p.todo hp
  have hcode : p.codeWithTable t₁ = p.codeWithTable t₂ :=
    takeWhile_congr_uua (fun s hs => by rw [hsite p.signals s hs]) hpTop
  have hrest : p.restWithTable t₁ = p.restWithTable t₂ :=
    dropWhile_congr_uua (fun s hs => by rw [hsite p.signals s hs]) hpTop
  have hcodeP : allStmtsL P_top (p.codeWithTable t₂) := by
    rw [← hcode]; exact allStmtsL_takeWhile_uua hpTop
  have hchk : ∀ r, allStmtsScopedL P_top P_loop r →
      checkWithTable t₁ ctx layout p r = checkWithTable t₂ ctx layout p r :=
    fun r hr => checkWithTable_congr t₁ t₂ hsub hsite hres hwiden ctx layout p hr
  have hwalk : walkWithTable t₁ ctx layout p lib = walkWithTable t₂ ctx layout p lib := by
    unfold walkWithTable
    rw [hcode, hasUint32GuardList_false_of_allStmts hnoU32 _ hcodeP,
      anyNestedList_congr_uua (fun u hu => hsite p.signals u (allStmtsS_head_uua hu)) _ hcodeP]
    simp only [Bool.and_false, Bool.or_false]
    split
    · congr 1
      apply walkLWithTable_congr t₁ t₂ hsub hsite hnoU32 hrep hunit ctx p.signals _ _ lib hchk
        p.todo [] _ _ hp trivial
      rw [hchk [] trivial]
    · have hpref : p.localPrefixWithTable t₁ = p.localPrefixWithTable t₂ := by
        unfold Cursor.localPrefixWithTable
        rw [hcode, anyNestedList_congr_uua (fun u hu => hsite p.signals u (allStmtsS_head_uua hu))
          _ hcodeP]
      have heff : p.effectWithTable t₁ ctx lib = p.effectWithTable t₂ ctx lib := by
        unfold Cursor.effectWithTable; rw [hpref]
      have hcutF : p.cutAfterWithTable t₁ ctx layout = p.cutAfterWithTable t₂ ctx layout :=
        funext fun f => cutAfterWithTable_congr t₁ t₂ hsite hres ctx layout p f hpTop
      have hchkE : p.checkedEffectWithTable t₁ ctx layout lib =
          p.checkedEffectWithTable t₂ ctx layout lib := by
        simp only [Cursor.checkedEffectWithTable, heff, hcutF]
      simp only [Nested.flatWithTable, hrest, hchkE]
  have hpres : ∀ f g r, (walkWithTable t₂ ctx layout p lib).run f = .ok (g, r) →
      allStmtsScopedL P_top P_loop r := by
    intro f g r hr
    unfold walkWithTable at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkLWithTable_preserves t₂ hrep hunit ctx p.signals (checkWithTable t₂ ctx layout p)
        lib p.todo P_top hsub hnoU32 [] _ hp trivial
        (fun _ _ _ hl' => by obtain ⟨-, -, rfl⟩ := leaf_ok_uua hl'; trivial) g₁ g r hr
    · obtain ⟨_, -, hg⟩ := Walk.map_ok hr
      have hg' : (_, p.restWithTable t₂) = (g, r) := hg
      obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
      exact allStmtsScopedL_dropWhile hp
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithTable t₁ ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (walkWithTable t₂ ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWithTable t₁ ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithTable t₁ ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((walkWithTable t₂ ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithTable t₂ ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    rw [hwalk]
    cases hw : (walkWithTable t₂ ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr := hpres (p.frame σ) g r hw
      show (cutInWithTable t₁ ctx layout (Nested.resume p r) g).toOption.getD .finish =
        (cutInWithTable t₂ ctx layout (Nested.resume p r) g).toOption.getD .finish
      rw [cutInWithTable_congr t₁ t₂ hsub hsite hres hwiden ctx layout (Nested.resume p r) g hr]

/-! ## Part 2: Exact Bridges from `ScaleCutTable` to Every Landed Per-Cut `Unroll` Stack -/

private theorem mapNextUSL_eq_mapNext {P Q : Type} (g : P → Q) :
    ∀ n : Next P, mapNextUSL g n = mapNext g n
  | .finish => rfl
  | .emitGroup _ _ _ => rfl

private theorem mapNextUSL_eq_mapNextBT {P Q : Type} (g : P → Q) :
    ∀ n : Next P, mapNextUSL g n = mapNextBT g n
  | .finish => rfl
  | .emitGroup _ _ _ => rfl

private theorem mapNextUSL_eq_mapNextGetWarp {P Q : Type} (g : P → Q) :
    ∀ n : Next P, mapNextUSL g n = mapNextGetWarp g n
  | .finish => rfl
  | .emitGroup _ _ _ => rfl

private theorem mapNextUSL_eq_mapNextFenceSys {P Q : Type} (g : P → Q) :
    ∀ n : Next P, mapNextUSL g n = mapNextFenceSys g n
  | .finish => rfl
  | .emitGroup _ _ _ => rfl

private theorem mapNextUSL_fn_eq_mapNext {P Q : Type} (g : P → Q) :
    (mapNextUSL g : Next P → Next Q) = mapNext g := funext (mapNextUSL_eq_mapNext g)

private theorem mapNextUSL_fn_eq_mapNextBT {P Q : Type} (g : P → Q) :
    (mapNextUSL g : Next P → Next Q) = mapNextBT g := funext (mapNextUSL_eq_mapNextBT g)

private theorem mapNextUSL_fn_eq_mapNextGetWarp {P Q : Type} (g : P → Q) :
    (mapNextUSL g : Next P → Next Q) = mapNextGetWarp g := funext (mapNextUSL_eq_mapNextGetWarp g)

private theorem mapNextUSL_fn_eq_mapNextFenceSys {P Q : Type} (g : P → Q) :
    (mapNextUSL g : Next P → Next Q) = mapNextFenceSys g := funext (mapNextUSL_eq_mapNextFenceSys g)

/-! ### 2a. `ResolverProgram.Unroll.programWith res` (covers Frozen, `PutBlockCut`, `PeerCopyCut`) -/

/-- `ScaleCutTable` matching `ResolverProgram.Unroll.programWith res` (frozen `Cursor.site`,
strict `Unroll.exitAt`, no local `uint32` guard). -/
noncomputable def resolverScaleTable (res : CutResolver) : ScaleCutTable where
  site := Cursor.site
  site_superset := fun _ _ h => h
  site_loop_false := fun _ _ _ _ _ => rfl
  resolve := res
  enableLocalUint32Guard := Bool.false
  widenProgressExit := fun _ => Bool.false

private theorem resolver_site (res : CutResolver) : (resolverScaleTable res).site = Cursor.site := rfl
private theorem resolver_enable (res : CutResolver) :
    (resolverScaleTable res).enableLocalUint32Guard = Bool.false := rfl
private theorem resolver_widen (res : CutResolver) :
    (resolverScaleTable res).widenProgressExit = fun _ => Bool.false := rfl

private theorem unitHeadWithTable_resolver (res : CutResolver) (signals : List Name) (s : Statement) :
    unitHeadWithTable? (resolverScaleTable res) signals s = unitHead? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithTable?
  split
  · rename_i i v w body
    rw [unitHead?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hlt : sizeOf t < n := by
        have := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_uua hdrop)
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [ih _ hlt t rfl]; rfl
  · rename_i hne
    unfold unitHead?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

private theorem stopWithTable_resolver (res : CutResolver) (signals : List Name) (s : Statement) :
    stopWithTable (resolverScaleTable res) signals s = stop signals s := by
  simp only [stopWithTable, stop, resolver_site, unitHeadWithTable_resolver]

private theorem dynamicCellsWithTable_resolver (res : CutResolver) (cells signals : List Name)
    (s : Statement) :
    dynamicCellsWithTable? (resolverScaleTable res) cells signals s =
      dynamicCells? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithTable?, dynamicCells?,
      anyNestedList_congr_fn (stopWithTable_resolver res signals)]
    rfl
  | _ => rfl

private theorem cutInWithTable_resolver (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithTable (resolverScaleTable res) ctx layout p f = cutInWith res ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithTable, cutInWith]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      rw [unitHeadWithTable_resolver]
      cases hu : unitHead? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, Bool.false_eq_true, ↓reduceIte]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            simp only [resolver_widen, Bool.false_eq_true, ↓reduceIte,
              unitHeadWithTable_resolver, mapNextUSL_fn_eq_mapNext]
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_uua Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem dynKWithTable_resolver (res : CutResolver) (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk) :
    ∀ vs, dynKWithTable (resolverScaleTable res) ctx signals chk i B Wb after K vs =
      dynK ctx signals chk i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynKWithTable_resolver res ctx signals chk i B Wb after K vs
    have hiter : ∀ g r,
        iterContWithTable (resolverScaleTable res) ctx signals chk i v (units i B vs ++ after)
          (dynKWithTable (resolverScaleTable res) ctx signals chk i B Wb after K vs) g r =
        iterCont ctx signals chk i v (units i B vs ++ after)
          (dynK ctx signals chk i B Wb after K vs) g r := by
      intro g r
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterContWithTable, iterCont, resolver_site, unitHeadWithTable_resolver]
    simp only [dynKWithTable, dynK]
    congr 1; funext g r; exact hiter g r

private theorem walkLWithTable_resolver (res : CutResolver) (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, walkLWithTable (resolverScaleTable res) ctx signals chk l after K lib =
      walkL ctx signals chk l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K
  cases l with
  | nil => rfl
  | cons s ss =>
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
    show walkSWithTable (resolverScaleTable res) ctx signals chk s (ss ++ after)
        (walkLWithTable (resolverScaleTable res) ctx signals chk ss after K lib) lib =
      walkS ctx signals chk s (ss ++ after) (walkL ctx signals chk ss after K lib) lib
    rw [hK']
    cases s with
    | branch c yes no =>
      have hy := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after) (walkL ctx signals chk ss after K lib)
      have hno := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after) (walkL ctx signals chk ss after K lib)
      simp only [walkSWithTable, walkS, resolver_enable, stopWithTable_resolver,
        anyNestedList_congr_fn (stopWithTable_resolver res signals),
        Bool.false_eq_true, ↓reduceIte, Bool.false_and, Bool.or_false]
      split
      · rfl
      · split
        · congr 1; funext v; cases v with | boolean b => cases b <;> simp [hy, hno] | _ => rfl
        · rfl
    | loop bs it args body =>
      have hB := ih (sizeOf body)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
        body rfl [] (.leaf (chk []) [])
      simp only [walkSWithTable, walkS, plainWithTable, plain, stopWithTable_resolver,
        dynamicCellsWithTable_resolver, anyNested_congr_fn (stopWithTable_resolver res signals), hB]
      split
      · rfl
      · cases dynamicCells? (threadScalarCells ctx.allocs) signals (.loop bs it args body) with
        | none => rfl
        | some triple =>
          obtain ⟨l', i', B'⟩ := triple
          dsimp only; congr 1; funext vs
          exact dynKWithTable_resolver res ctx signals chk i' B' _ (ss ++ after) _ vs
    | _ =>
      simp only [walkSWithTable, walkS, plainWithTable, plain, stopWithTable_resolver,
        dynamicCellsWithTable_resolver, anyNested_congr_fn (stopWithTable_resolver res signals)]
      split
      · rfl
      · split
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · rfl

/-- Exact equality between `Unroll.programWithTable (resolverScaleTable res)` and
`ResolverProgram.Unroll.programWith res`. -/
theorem programWithTable_resolverScaleTable (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWithTable (resolverScaleTable res) ctx layout lib = programWith res ctx layout lib := by
  have hchk : ∀ p, checkWithTable (resolverScaleTable res) ctx layout p = checkWith res ctx layout p := by
    intro p; funext r f
    simp only [checkWithTable, checkWith, cutInWithTable_resolver]
  have hwalk : ∀ p, walkWithTable (resolverScaleTable res) ctx layout p lib =
      walkWith res ctx layout p lib := by
    intro p
    unfold walkWithTable walkWith
    simp only [resolver_site, resolver_enable, Bool.false_and, Bool.or_false, hchk p,
      walkLWithTable_resolver]
    rfl
  unfold programWithTable programWith
  congr 1
  · funext pc; cases pc with | error _ => rfl | ok p => simp only [hwalk]
  · funext pc σ; cases pc with | error _ => rfl | ok p => simp only [hwalk, cutInWithTable_resolver]

/-- Generic frozen `Unroll` agreement: whenever `table.site` agrees with `Cursor.site`,
`table.resolve` agrees with `Cursor.resolveCut`, `table.widenProgressExit` is `false`, and no
explicit `uint32 -> int32` cast guard occurs in `p.todo`, `Unroll.programWithTable` agrees
identically with frozen `Unroll.program`. -/
theorem programWithTable_eq_program (table : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → table.site sigs s = Cursor.site sigs s)
    (hres : ∀ q s a layout, P s → table.resolve q s a layout = q.resolveCut s a layout)
    (hnoU32 : ∀ s, P s → Uint32GuardCut.hasUint32Guard s = Bool.false)
    (hnoWiden : ∀ s, allStmtsS P s → table.widenProgressExit s = Bool.false)
    (hrep : ∀ s, replayable s = Bool.true → allStmtsS P s)
    (hunit : ∀ i v B, allStmtsL P B → allStmtsS P (unit i v B))
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : allStmtsL P p.todo) :
    (programWithTable table ctx layout lib).segment (.ok p) =
      (Unroll.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithTable table ctx layout lib).next (.ok p) σ =
      (Unroll.program ctx layout lib).next (.ok p) σ := by
  rw [← programWith_resolveCut ctx layout lib,
      ← programWithTable_resolverScaleTable Cursor.resolveCut ctx layout lib]
  exact programWithTable_eq_programWithTable table (resolverScaleTable Cursor.resolveCut)
    (P_top := P) (P_loop := P) (fun _ h => h) hsite hres hnoU32
    (fun s hs => hnoWiden s (allStmtsScopedS_to_allStmtsS (fun _ h => h) s hs))
    hrep hunit ctx layout lib (allStmtsL_to_scoped (fun _ h => h) p.todo hp)

/-! ### 2b. `BlockTransferProgram` (`Unroll.programWithBlockTransfer`) -/

private theorem siteWithBlockTransfer_superset (sigs : List Name) (s : Statement)
    (h : Cursor.site sigs s = Bool.true) : Cursor.siteWithBlockTransfer sigs s = Bool.true := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.put_block
    · subst h1; rfl
    · by_cases h2 : fn = `T.get_block
      · subst h2; rfl
      · simpa [Cursor.siteWithBlockTransfer, h1, h2] using h
  | _ => exact h

/-- `ScaleCutTable` matching `Unroll.programWithBlockTransfer`. -/
noncomputable def blockTransferScaleTable : ScaleCutTable where
  site := Cursor.siteWithBlockTransfer
  site_superset := siteWithBlockTransfer_superset
  site_loop_false := fun _ _ _ _ _ => rfl
  resolve := Cursor.resolveCutWithBlockTransfer
  enableLocalUint32Guard := Bool.false
  widenProgressExit := hasLoopBlockTransfer

private theorem bt_site : blockTransferScaleTable.site = Cursor.siteWithBlockTransfer := rfl
private theorem bt_enable : blockTransferScaleTable.enableLocalUint32Guard = Bool.false := rfl
private theorem bt_widen : blockTransferScaleTable.widenProgressExit = hasLoopBlockTransfer := rfl

private theorem unitHeadWithTable_bt (signals : List Name) (s : Statement) :
    unitHeadWithTable? blockTransferScaleTable signals s = unitHeadWithBlockTransfer? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithTable?
  split
  · rename_i i v w body
    rw [unitHeadWithBlockTransfer?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hlt : sizeOf t < n := by
        have := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_uua hdrop)
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [ih _ hlt t rfl]; rfl
  · rename_i hne
    unfold unitHeadWithBlockTransfer?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

private theorem stopWithTable_bt (signals : List Name) (s : Statement) :
    stopWithTable blockTransferScaleTable signals s = stopWithBlockTransfer signals s := by
  simp only [stopWithTable, stopWithBlockTransfer, bt_site, unitHeadWithTable_bt]

private theorem dynamicCellsWithTable_bt (cells signals : List Name) (s : Statement) :
    dynamicCellsWithTable? blockTransferScaleTable cells signals s =
      dynamicCellsWithBlockTransfer? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithTable?, dynamicCellsWithBlockTransfer?,
      anyNestedList_congr_fn (stopWithTable_bt signals)]
    rfl
  | _ => rfl

private theorem cutInWithTable_bt (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithTable blockTransferScaleTable ctx layout p f =
      cutInWithBlockTransfer ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithTable, cutInWithBlockTransfer]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      rw [unitHeadWithTable_bt]
      cases hu : unitHeadWithBlockTransfer? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithBlockTransfer_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, Bool.false_eq_true, ↓reduceIte]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            simp only [bt_widen, unitHeadWithTable_bt, mapNextUSL_fn_eq_mapNextBT]
            by_cases ht : (unitHeadWithBlockTransfer? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_uua Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g rfl]
              rfl
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem dynKWithTable_bt (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk) :
    ∀ vs, dynKWithTable blockTransferScaleTable ctx signals chk i B Wb after K vs =
      dynKWithBlockTransfer ctx signals chk i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynKWithTable_bt ctx signals chk i B Wb after K vs
    have hiter : ∀ g r,
        iterContWithTable blockTransferScaleTable ctx signals chk i v (units i B vs ++ after)
          (dynKWithTable blockTransferScaleTable ctx signals chk i B Wb after K vs) g r =
        iterContWithBlockTransfer ctx signals chk i v (units i B vs ++ after)
          (dynKWithBlockTransfer ctx signals chk i B Wb after K vs) g r := by
      intro g r
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterContWithTable, iterContWithBlockTransfer, bt_site, unitHeadWithTable_bt]
    simp only [dynKWithTable, dynKWithBlockTransfer]
    congr 1; funext g r; exact hiter g r

private theorem walkLWithTable_bt (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, walkLWithTable blockTransferScaleTable ctx signals chk l after K lib =
      walkLWithBlockTransfer ctx signals chk l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K
  cases l with
  | nil => rfl
  | cons s ss =>
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
    show walkSWithTable blockTransferScaleTable ctx signals chk s (ss ++ after)
        (walkLWithTable blockTransferScaleTable ctx signals chk ss after K lib) lib =
      walkSWithBlockTransfer ctx signals chk s (ss ++ after)
        (walkLWithBlockTransfer ctx signals chk ss after K lib) lib
    rw [hK']
    cases s with
    | branch c yes no =>
      have hy := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after) (walkLWithBlockTransfer ctx signals chk ss after K lib)
      have hno := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after) (walkLWithBlockTransfer ctx signals chk ss after K lib)
      simp only [walkSWithTable, walkSWithBlockTransfer, bt_enable, stopWithTable_bt,
        anyNestedList_congr_fn (stopWithTable_bt signals),
        Bool.false_eq_true, ↓reduceIte, Bool.false_and, Bool.or_false]
      split
      · rfl
      · split
        · congr 1; funext v; cases v with | boolean b => cases b <;> simp [hy, hno] | _ => rfl
        · rfl
    | loop bs it args body =>
      have hB := ih (sizeOf body)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
        body rfl [] (.leaf (chk []) [])
      simp only [walkSWithTable, walkSWithBlockTransfer, plainWithTable, plainWithBlockTransfer,
        stopWithTable_bt, dynamicCellsWithTable_bt, anyNested_congr_fn (stopWithTable_bt signals), hB]
      split
      · rfl
      · cases dynamicCellsWithBlockTransfer? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some triple =>
          obtain ⟨l', i', B'⟩ := triple
          dsimp only; congr 1; funext vs
          exact dynKWithTable_bt ctx signals chk i' B' _ (ss ++ after) _ vs
    | _ =>
      simp only [walkSWithTable, walkSWithBlockTransfer, plainWithTable, plainWithBlockTransfer,
        stopWithTable_bt, dynamicCellsWithTable_bt, anyNested_congr_fn (stopWithTable_bt signals)]
      split
      · rfl
      · split
        · rename_i hdyn; simp [dynamicCellsWithBlockTransfer?] at hdyn
        · rfl

/-- Exact equality between `Unroll.programWithTable blockTransferScaleTable` and
`Unroll.programWithBlockTransfer`. -/
theorem programWithTable_blockTransferScaleTable (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWithTable blockTransferScaleTable ctx layout lib =
      programWithBlockTransfer ctx layout lib := by
  have hchk : ∀ p, checkWithTable blockTransferScaleTable ctx layout p =
      checkWithBlockTransfer ctx layout p := by
    intro p; funext r f
    simp only [checkWithTable, checkWithBlockTransfer, cutInWithTable_bt]
  have hwalk : ∀ p, walkWithTable blockTransferScaleTable ctx layout p lib =
      walkWithBlockTransfer ctx layout p lib := by
    intro p
    unfold walkWithTable walkWithBlockTransfer
    simp only [bt_site, bt_enable, Bool.false_and, Bool.or_false, hchk p, walkLWithTable_bt]
    rfl
  unfold programWithTable programWithBlockTransfer
  congr 1
  · funext pc; cases pc with | error _ => rfl | ok p => simp only [hwalk]
  · funext pc σ; cases pc with | error _ => rfl | ok p => simp only [hwalk, cutInWithTable_bt]

/-! ### 2c. `GetBlockCut` (`Unroll.programWithGetBlock`) -/

private theorem siteWithGetBlock_superset (sigs : List Name) (s : Statement)
    (h : Cursor.site sigs s = Bool.true) : Cursor.siteWithGetBlock sigs s = Bool.true := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.get_block
    · subst h1; rfl
    · simpa [Cursor.siteWithGetBlock, h1] using h
  | _ => exact h

/-- `ScaleCutTable` matching `Unroll.programWithGetBlock`. -/
noncomputable def getBlockScaleTable : ScaleCutTable where
  site := Cursor.siteWithGetBlock
  site_superset := siteWithGetBlock_superset
  site_loop_false := fun _ _ _ _ _ => rfl
  resolve := Cursor.resolveCutWithGetBlock
  enableLocalUint32Guard := Bool.false
  widenProgressExit := fun _ => Bool.false

private theorem gb_site : getBlockScaleTable.site = Cursor.siteWithGetBlock := rfl
private theorem gb_enable : getBlockScaleTable.enableLocalUint32Guard = Bool.false := rfl
private theorem gb_widen : getBlockScaleTable.widenProgressExit = fun _ => Bool.false := rfl

private theorem unitHeadWithTable_gb (signals : List Name) (s : Statement) :
    unitHeadWithTable? getBlockScaleTable signals s = unitHeadWithGetBlock? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithTable?
  split
  · rename_i i v w body
    rw [unitHeadWithGetBlock?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hlt : sizeOf t < n := by
        have := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_uua hdrop)
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [ih _ hlt t rfl]; rfl
  · rename_i hne
    unfold unitHeadWithGetBlock?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

private theorem stopWithTable_gb (signals : List Name) (s : Statement) :
    stopWithTable getBlockScaleTable signals s = stopWithGetBlock signals s := by
  simp only [stopWithTable, stopWithGetBlock, gb_site, unitHeadWithTable_gb]

private theorem dynamicCellsWithTable_gb (cells signals : List Name) (s : Statement) :
    dynamicCellsWithTable? getBlockScaleTable cells signals s =
      dynamicCellsWithGetBlock? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithTable?, dynamicCellsWithGetBlock?,
      anyNestedList_congr_fn (stopWithTable_gb signals)]
    rfl
  | _ => rfl

private theorem cutInWithTable_gb (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithTable getBlockScaleTable ctx layout p f = cutInWithGetBlock ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithTable, cutInWithGetBlock]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      rw [unitHeadWithTable_gb]
      cases hu : unitHeadWithGetBlock? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithGetBlock_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, Bool.false_eq_true, ↓reduceIte]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            simp only [gb_widen, Bool.false_eq_true, ↓reduceIte,
              unitHeadWithTable_gb, mapNextUSL_fn_eq_mapNext]
            by_cases ht : (unitHeadWithGetBlock? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_uua Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem dynKWithTable_gb (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk) :
    ∀ vs, dynKWithTable getBlockScaleTable ctx signals chk i B Wb after K vs =
      dynKWithGetBlock ctx signals chk i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynKWithTable_gb ctx signals chk i B Wb after K vs
    have hiter : ∀ g r,
        iterContWithTable getBlockScaleTable ctx signals chk i v (units i B vs ++ after)
          (dynKWithTable getBlockScaleTable ctx signals chk i B Wb after K vs) g r =
        iterContWithGetBlock ctx signals chk i v (units i B vs ++ after)
          (dynKWithGetBlock ctx signals chk i B Wb after K vs) g r := by
      intro g r
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterContWithTable, iterContWithGetBlock, gb_site, unitHeadWithTable_gb]
    simp only [dynKWithTable, dynKWithGetBlock]
    congr 1; funext g r; exact hiter g r

private theorem walkLWithTable_gb (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, walkLWithTable getBlockScaleTable ctx signals chk l after K lib =
      walkLWithGetBlock ctx signals chk l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K
  cases l with
  | nil => rfl
  | cons s ss =>
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
    show walkSWithTable getBlockScaleTable ctx signals chk s (ss ++ after)
        (walkLWithTable getBlockScaleTable ctx signals chk ss after K lib) lib =
      walkSWithGetBlock ctx signals chk s (ss ++ after)
        (walkLWithGetBlock ctx signals chk ss after K lib) lib
    rw [hK']
    cases s with
    | branch c yes no =>
      have hy := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after) (walkLWithGetBlock ctx signals chk ss after K lib)
      have hno := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after) (walkLWithGetBlock ctx signals chk ss after K lib)
      simp only [walkSWithTable, walkSWithGetBlock, gb_enable, stopWithTable_gb,
        anyNestedList_congr_fn (stopWithTable_gb signals),
        Bool.false_eq_true, ↓reduceIte, Bool.false_and, Bool.or_false]
      split
      · rfl
      · split
        · congr 1; funext v; cases v with | boolean b => cases b <;> simp [hy, hno] | _ => rfl
        · rfl
    | loop bs it args body =>
      have hB := ih (sizeOf body)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
        body rfl [] (.leaf (chk []) [])
      simp only [walkSWithTable, walkSWithGetBlock, plainWithTable, plainWithGetBlock,
        stopWithTable_gb, dynamicCellsWithTable_gb, anyNested_congr_fn (stopWithTable_gb signals), hB]
      split
      · rfl
      · cases dynamicCellsWithGetBlock? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some triple =>
          obtain ⟨l', i', B'⟩ := triple
          dsimp only; congr 1; funext vs
          exact dynKWithTable_gb ctx signals chk i' B' _ (ss ++ after) _ vs
    | _ =>
      simp only [walkSWithTable, walkSWithGetBlock, plainWithTable, plainWithGetBlock,
        stopWithTable_gb, dynamicCellsWithTable_gb, anyNested_congr_fn (stopWithTable_gb signals)]
      split
      · rfl
      · split
        · rename_i hdyn; simp [dynamicCellsWithGetBlock?] at hdyn
        · rfl

/-- Exact equality between `Unroll.programWithTable getBlockScaleTable` and
`Unroll.programWithGetBlock`. -/
theorem programWithTable_getBlockScaleTable (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWithTable getBlockScaleTable ctx layout lib = programWithGetBlock ctx layout lib := by
  have hchk : ∀ p, checkWithTable getBlockScaleTable ctx layout p = checkWithGetBlock ctx layout p := by
    intro p; funext r f
    simp only [checkWithTable, checkWithGetBlock, cutInWithTable_gb]
  have hwalk : ∀ p, walkWithTable getBlockScaleTable ctx layout p lib =
      walkWithGetBlock ctx layout p lib := by
    intro p
    unfold walkWithTable walkWithGetBlock
    simp only [gb_site, gb_enable, Bool.false_and, Bool.or_false, hchk p, walkLWithTable_gb]
    rfl
  unfold programWithTable programWithGetBlock
  congr 1
  · funext pc; cases pc with | error _ => rfl | ok p => simp only [hwalk]
  · funext pc σ; cases pc with | error _ => rfl | ok p => simp only [hwalk, cutInWithTable_gb]

/-! ### 2d. `GetWarpCut` (`Unroll.programWithGetWarp`) -/

private theorem siteWithGetWarp_superset (sigs : List Name) (s : Statement)
    (h : Cursor.site sigs s = Bool.true) : Cursor.siteWithGetWarp sigs s = Bool.true := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.get_warp
    · subst h1; rfl
    · simpa [Cursor.siteWithGetWarp, h1] using h
  | _ => exact h

/-- `ScaleCutTable` matching `Unroll.programWithGetWarp`. -/
noncomputable def getWarpScaleTable : ScaleCutTable where
  site := Cursor.siteWithGetWarp
  site_superset := siteWithGetWarp_superset
  site_loop_false := fun _ _ _ _ _ => rfl
  resolve := Cursor.resolveCutWithGetWarp
  enableLocalUint32Guard := Bool.false
  widenProgressExit := fun _ => Bool.false

private theorem gw_site : getWarpScaleTable.site = Cursor.siteWithGetWarp := rfl
private theorem gw_enable : getWarpScaleTable.enableLocalUint32Guard = Bool.false := rfl
private theorem gw_widen : getWarpScaleTable.widenProgressExit = fun _ => Bool.false := rfl

private theorem unitHeadWithTable_gw (signals : List Name) (s : Statement) :
    unitHeadWithTable? getWarpScaleTable signals s = unitHeadWithGetWarp? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithTable?
  split
  · rename_i i v w body
    rw [unitHeadWithGetWarp?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hlt : sizeOf t < n := by
        have := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_uua hdrop)
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [ih _ hlt t rfl]; rfl
  · rename_i hne
    unfold unitHeadWithGetWarp?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

private theorem stopWithTable_gw (signals : List Name) (s : Statement) :
    stopWithTable getWarpScaleTable signals s = stopWithGetWarp signals s := by
  simp only [stopWithTable, stopWithGetWarp, gw_site, unitHeadWithTable_gw]

private theorem dynamicCellsWithTable_gw (cells signals : List Name) (s : Statement) :
    dynamicCellsWithTable? getWarpScaleTable cells signals s =
      dynamicCellsWithGetWarp? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithTable?, dynamicCellsWithGetWarp?,
      anyNestedList_congr_fn (stopWithTable_gw signals)]
    rfl
  | _ => rfl

private theorem cutInWithTable_gw (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithTable getWarpScaleTable ctx layout p f = cutInWithGetWarp ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithTable, cutInWithGetWarp]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      rw [unitHeadWithTable_gw]
      cases hu : unitHeadWithGetWarp? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithGetWarp_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, Bool.false_eq_true, ↓reduceIte]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            simp only [gw_widen, Bool.false_eq_true, ↓reduceIte,
              unitHeadWithTable_gw, mapNextUSL_fn_eq_mapNextGetWarp]
            by_cases ht : (unitHeadWithGetWarp? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_uua Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem dynKWithTable_gw (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk) :
    ∀ vs, dynKWithTable getWarpScaleTable ctx signals chk i B Wb after K vs =
      dynKWithGetWarp ctx signals chk i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynKWithTable_gw ctx signals chk i B Wb after K vs
    have hiter : ∀ g r,
        iterContWithTable getWarpScaleTable ctx signals chk i v (units i B vs ++ after)
          (dynKWithTable getWarpScaleTable ctx signals chk i B Wb after K vs) g r =
        iterContWithGetWarp ctx signals chk i v (units i B vs ++ after)
          (dynKWithGetWarp ctx signals chk i B Wb after K vs) g r := by
      intro g r
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterContWithTable, iterContWithGetWarp, gw_site, unitHeadWithTable_gw]
    simp only [dynKWithTable, dynKWithGetWarp]
    congr 1; funext g r; exact hiter g r

private theorem walkLWithTable_gw (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, walkLWithTable getWarpScaleTable ctx signals chk l after K lib =
      walkLWithGetWarp ctx signals chk l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K
  cases l with
  | nil => rfl
  | cons s ss =>
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
    show walkSWithTable getWarpScaleTable ctx signals chk s (ss ++ after)
        (walkLWithTable getWarpScaleTable ctx signals chk ss after K lib) lib =
      walkSWithGetWarp ctx signals chk s (ss ++ after)
        (walkLWithGetWarp ctx signals chk ss after K lib) lib
    rw [hK']
    cases s with
    | branch c yes no =>
      have hy := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after) (walkLWithGetWarp ctx signals chk ss after K lib)
      have hno := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after) (walkLWithGetWarp ctx signals chk ss after K lib)
      simp only [walkSWithTable, walkSWithGetWarp, gw_enable, stopWithTable_gw,
        anyNestedList_congr_fn (stopWithTable_gw signals),
        Bool.false_eq_true, ↓reduceIte, Bool.false_and, Bool.or_false]
      split
      · rfl
      · split
        · congr 1; funext v; cases v with | boolean b => cases b <;> simp [hy, hno] | _ => rfl
        · rfl
    | loop bs it args body =>
      have hB := ih (sizeOf body)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
        body rfl [] (.leaf (chk []) [])
      simp only [walkSWithTable, walkSWithGetWarp, plainWithTable, plainWithGetWarp,
        stopWithTable_gw, dynamicCellsWithTable_gw, anyNested_congr_fn (stopWithTable_gw signals), hB]
      split
      · rfl
      · cases dynamicCellsWithGetWarp? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some triple =>
          obtain ⟨l', i', B'⟩ := triple
          dsimp only; congr 1; funext vs
          exact dynKWithTable_gw ctx signals chk i' B' _ (ss ++ after) _ vs
    | _ =>
      simp only [walkSWithTable, walkSWithGetWarp, plainWithTable, plainWithGetWarp,
        stopWithTable_gw, dynamicCellsWithTable_gw, anyNested_congr_fn (stopWithTable_gw signals)]
      split
      · rfl
      · split
        · rename_i hdyn; simp [dynamicCellsWithGetWarp?] at hdyn
        · rfl

/-- Exact equality between `Unroll.programWithTable getWarpScaleTable` and
`Unroll.programWithGetWarp`. -/
theorem programWithTable_getWarpScaleTable (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWithTable getWarpScaleTable ctx layout lib = programWithGetWarp ctx layout lib := by
  have hchk : ∀ p, checkWithTable getWarpScaleTable ctx layout p = checkWithGetWarp ctx layout p := by
    intro p; funext r f
    simp only [checkWithTable, checkWithGetWarp, cutInWithTable_gw]
  have hwalk : ∀ p, walkWithTable getWarpScaleTable ctx layout p lib =
      walkWithGetWarp ctx layout p lib := by
    intro p
    unfold walkWithTable walkWithGetWarp
    simp only [gw_site, gw_enable, Bool.false_and, Bool.or_false, hchk p, walkLWithTable_gw]
    rfl
  unfold programWithTable programWithGetWarp
  congr 1
  · funext pc; cases pc with | error _ => rfl | ok p => simp only [hwalk]
  · funext pc σ; cases pc with | error _ => rfl | ok p => simp only [hwalk, cutInWithTable_gw]

/-! ### 2e. `FenceSysCut` (`Unroll.programWithFenceSys`) -/

private theorem siteWithFenceSys_superset (sigs : List Name) (s : Statement)
    (h : Cursor.site sigs s = Bool.true) : Cursor.siteWithFenceSys sigs s = Bool.true := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.fence_sys
    · subst h1; rfl
    · by_cases h2 : fn = `T.fence_gpu
      · subst h2; rfl
      · simpa [Cursor.siteWithFenceSys, h1, h2] using h
  | _ => exact h

/-- `ScaleCutTable` matching `Unroll.programWithFenceSys`. -/
noncomputable def fenceSysScaleTable : ScaleCutTable where
  site := Cursor.siteWithFenceSys
  site_superset := siteWithFenceSys_superset
  site_loop_false := fun _ _ _ _ _ => rfl
  resolve := Cursor.resolveCutWithFenceSys
  enableLocalUint32Guard := Bool.false
  widenProgressExit := fun _ => Bool.false

private theorem fs_site : fenceSysScaleTable.site = Cursor.siteWithFenceSys := rfl
private theorem fs_enable : fenceSysScaleTable.enableLocalUint32Guard = Bool.false := rfl
private theorem fs_widen : fenceSysScaleTable.widenProgressExit = fun _ => Bool.false := rfl

private theorem unitHeadWithTable_fs (signals : List Name) (s : Statement) :
    unitHeadWithTable? fenceSysScaleTable signals s = unitHeadWithFenceSys? signals s := by
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  unfold unitHeadWithTable?
  split
  · rename_i i v w body
    rw [unitHeadWithFenceSys?]
    cases hdrop : body.dropWhile replayable with
    | nil => rfl
    | cons t S =>
      dsimp only
      have hlt : sizeOf t < n := by
        have := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_uua hdrop)
        subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      rw [ih _ hlt t rfl]; rfl
  · rename_i hne
    unfold unitHeadWithFenceSys?
    split
    · exfalso; exact hne _ _ _ _ rfl
    · rfl

private theorem stopWithTable_fs (signals : List Name) (s : Statement) :
    stopWithTable fenceSysScaleTable signals s = stopWithFenceSys signals s := by
  simp only [stopWithTable, stopWithFenceSys, fs_site, unitHeadWithTable_fs]

private theorem dynamicCellsWithTable_fs (cells signals : List Name) (s : Statement) :
    dynamicCellsWithTable? fenceSysScaleTable cells signals s =
      dynamicCellsWithFenceSys? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithTable?, dynamicCellsWithFenceSys?,
      anyNestedList_congr_fn (stopWithTable_fs signals)]
    rfl
  | _ => rfl

private theorem cutInWithTable_fs (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithTable fenceSysScaleTable ctx layout p f = cutInWithFenceSys ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWithTable, cutInWithFenceSys]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      rw [unitHeadWithTable_fs]
      cases hu : unitHeadWithFenceSys? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithFenceSys_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi, Bool.false_eq_true, ↓reduceIte]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            simp only [fs_widen, Bool.false_eq_true, ↓reduceIte,
              unitHeadWithTable_fs, mapNextUSL_fn_eq_mapNextFenceSys]
            by_cases ht : (unitHeadWithFenceSys? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_uua Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]; rfl

private theorem dynKWithTable_fs (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk) :
    ∀ vs, dynKWithTable fenceSysScaleTable ctx signals chk i B Wb after K vs =
      dynKWithFenceSys ctx signals chk i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynKWithTable_fs ctx signals chk i B Wb after K vs
    have hiter : ∀ g r,
        iterContWithTable fenceSysScaleTable ctx signals chk i v (units i B vs ++ after)
          (dynKWithTable fenceSysScaleTable ctx signals chk i B Wb after K vs) g r =
        iterContWithFenceSys ctx signals chk i v (units i B vs ++ after)
          (dynKWithFenceSys ctx signals chk i B Wb after K vs) g r := by
      intro g r
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterContWithTable, iterContWithFenceSys, fs_site, unitHeadWithTable_fs]
    simp only [dynKWithTable, dynKWithFenceSys]
    congr 1; funext g r; exact hiter g r

private theorem walkLWithTable_fs (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, walkLWithTable fenceSysScaleTable ctx signals chk l after K lib =
      walkLWithFenceSys ctx signals chk l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K
  cases l with
  | nil => rfl
  | cons s ss =>
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
    show walkSWithTable fenceSysScaleTable ctx signals chk s (ss ++ after)
        (walkLWithTable fenceSysScaleTable ctx signals chk ss after K lib) lib =
      walkSWithFenceSys ctx signals chk s (ss ++ after)
        (walkLWithFenceSys ctx signals chk ss after K lib) lib
    rw [hK']
    cases s with
    | branch c yes no =>
      have hy := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after) (walkLWithFenceSys ctx signals chk ss after K lib)
      have hno := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after) (walkLWithFenceSys ctx signals chk ss after K lib)
      simp only [walkSWithTable, walkSWithFenceSys, fs_enable, stopWithTable_fs,
        anyNestedList_congr_fn (stopWithTable_fs signals),
        Bool.false_eq_true, ↓reduceIte, Bool.false_and, Bool.or_false]
      split
      · rfl
      · split
        · congr 1; funext v; cases v with | boolean b => cases b <;> simp [hy, hno] | _ => rfl
        · rfl
    | loop bs it args body =>
      have hB := ih (sizeOf body)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
        body rfl [] (.leaf (chk []) [])
      simp only [walkSWithTable, walkSWithFenceSys, plainWithTable, plainWithFenceSys,
        stopWithTable_fs, dynamicCellsWithTable_fs, anyNested_congr_fn (stopWithTable_fs signals), hB]
      split
      · rfl
      · cases dynamicCellsWithFenceSys? (threadScalarCells ctx.allocs) signals
            (.loop bs it args body) with
        | none => rfl
        | some triple =>
          obtain ⟨l', i', B'⟩ := triple
          dsimp only; congr 1; funext vs
          exact dynKWithTable_fs ctx signals chk i' B' _ (ss ++ after) _ vs
    | _ =>
      simp only [walkSWithTable, walkSWithFenceSys, plainWithTable, plainWithFenceSys,
        stopWithTable_fs, dynamicCellsWithTable_fs, anyNested_congr_fn (stopWithTable_fs signals)]
      split
      · rfl
      · split
        · rename_i hdyn; simp [dynamicCellsWithFenceSys?] at hdyn
        · rfl

/-- Exact equality between `Unroll.programWithTable fenceSysScaleTable` and
`Unroll.programWithFenceSys`. -/
theorem programWithTable_fenceSysScaleTable (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWithTable fenceSysScaleTable ctx layout lib = programWithFenceSys ctx layout lib := by
  have hchk : ∀ p, checkWithTable fenceSysScaleTable ctx layout p = checkWithFenceSys ctx layout p := by
    intro p; funext r f
    simp only [checkWithTable, checkWithFenceSys, cutInWithTable_fs]
  have hwalk : ∀ p, walkWithTable fenceSysScaleTable ctx layout p lib =
      walkWithFenceSys ctx layout p lib := by
    intro p
    unfold walkWithTable walkWithFenceSys
    simp only [fs_site, fs_enable, Bool.false_and, Bool.or_false, hchk p, walkLWithTable_fs]
    rfl
  unfold programWithTable programWithFenceSys
  congr 1
  · funext pc; cases pc with | error _ => rfl | ok p => simp only [hwalk]
  · funext pc σ; cases pc with | error _ => rfl | ok p => simp only [hwalk, cutInWithTable_fs]

end Unroll

/-! ## Part 3: Concrete `UnifiedScaleLaunch` Agreement Theorems Across Frozen + Every Landed Cut -/

namespace UnifiedScaleLaunch

/-- Whether `s` is one of the multi-step block/warp transfer heads (`T.put_block`, `T.get_block`,
`T.get_warp`) that trigger `Unroll.hasLoopProgressTransfer` when enclosed in a loop. -/
def isProgressTransfer : Statement → Bool
  | .invoke `T.put_block _ | .invoke `T.get_block _ | .invoke `T.get_warp _ => Bool.true
  | _ => Bool.false

private theorem hasLoopProgressTransfer_loop (bs : List Name) (it : Name) (args : List Argument)
    (body : List Statement) :
    Unroll.hasLoopProgressTransfer (.loop bs it args body) =
      Macro.anyNestedList isProgressTransfer body := rfl

private theorem replayable_not_landed {s : Statement} (h : Unroll.replayable s = Bool.true) :
    isLandedInvokeCut s = Bool.false ∧
    Uint32GuardCut.hasUint32Guard s = Bool.false ∧
    isProgressTransfer s = Bool.false ∧
    Unroll.hasLoopProgressTransfer s = Bool.false := by
  unfold Unroll.replayable at h
  split at h
  · exact ⟨rfl, rfl, rfl, rfl⟩
  · rename_i n v _
    cases v with
    | call _ _ => simp [Unroll.replayValue] at h
    | _ => exact ⟨rfl, rfl, rfl, rfl⟩
  · cases h

private theorem replayable_allStmtsS {P : Statement → Prop} {s : Statement}
    (h : Unroll.replayable s = Bool.true) (hp : P s) : allStmtsS P s := by
  unfold Unroll.replayable at h
  split at h
  · exact hp
  · exact hp
  · cases h

mutual
private theorem allStmtsScopedS_of_noLoop {P : Statement → Prop} :
    ∀ s, allStmtsS P s → Macro.anyNested Unroll.hasLoopProgressTransfer s = Bool.false →
      allStmtsScopedS
        (fun u => P u ∧ Unroll.hasLoopProgressTransfer u = Bool.false)
        (fun u => P u ∧ isProgressTransfer u = Bool.false ∧
          Unroll.hasLoopProgressTransfer u = Bool.false) s
  | .branch _ yes no, hp, hnl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hnl
    exact ⟨⟨hp.1, hnl.1.1⟩, allStmtsScopedL_of_noLoop yes hp.2.1 hnl.1.2,
      allStmtsScopedL_of_noLoop no hp.2.2 hnl.2⟩
  | .loop _ _ _ body, hp, hnl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hnl
    have hbodyPT : allStmtsL (fun u => isProgressTransfer u = Bool.false) body :=
      allStmtsL_of_anyNestedList_false body (by simpa [hasLoopProgressTransfer_loop] using hnl.1)
    have hbodyNL : allStmtsL (fun u => Unroll.hasLoopProgressTransfer u = Bool.false) body :=
      allStmtsL_of_anyNestedList_false body hnl.2
    exact ⟨⟨hp.1, hnl.1⟩, allStmtsL_and body hp.2 (allStmtsL_and body hbodyPT hbodyNL)⟩
  | .whileLoop _ body, hp, hnl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hnl
    exact ⟨⟨hp.1, hnl.1⟩, allStmtsScopedL_of_noLoop body hp.2 hnl.2⟩
  | .role _ body, hp, hnl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hnl
    exact ⟨⟨hp.1, hnl.1⟩, allStmtsScopedL_of_noLoop body hp.2 hnl.2⟩
  | .kernel _ _ body, hp, hnl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hnl
    exact ⟨⟨hp.1, hnl.1⟩, allStmtsScopedL_of_noLoop body hp.2 hnl.2⟩
  | .assign .., hp, hnl | .annotate .., hp, hnl | .update .., hp, hnl | .invoke .., hp, hnl
  | .ret _, hp, hnl | .assertStatic .., hp, hnl | .breakLoop, hp, hnl | .continueLoop, hp, hnl => by
    exact ⟨hp, by simpa [Macro.anyNested] using hnl⟩

private theorem allStmtsScopedL_of_noLoop {P : Statement → Prop} :
    ∀ ss, allStmtsL P ss → Macro.anyNestedList Unroll.hasLoopProgressTransfer ss = Bool.false →
      allStmtsScopedL
        (fun u => P u ∧ Unroll.hasLoopProgressTransfer u = Bool.false)
        (fun u => P u ∧ isProgressTransfer u = Bool.false ∧
          Unroll.hasLoopProgressTransfer u = Bool.false) ss
  | [], _, _ => trivial
  | s :: ss, hp, hnl => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hnl
    exact ⟨allStmtsScopedS_of_noLoop s hp.1 hnl.1, allStmtsScopedL_of_noLoop ss hp.2 hnl.2⟩
end

/-! ### 3a. Exact Frozen `Unroll` Agreement (`unrollProgramWithScale_eq_program`) -/

private theorem siteWithScale_eq_site_uua (sigs : List Name) {s : Statement}
    (h : isLandedInvokeCut s = Bool.false) :
    Cursor.siteWithScale sigs s = Cursor.site sigs s := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.put_block
    · subst h1; simp [isLandedInvokeCut] at h
    · by_cases h2 : fn = `T.get_block
      · subst h2; simp [isLandedInvokeCut] at h
      · by_cases h3 : fn = `T.get_warp
        · subst h3; simp [isLandedInvokeCut] at h
        · by_cases h4 : fn = `T.fence_sys
          · subst h4; simp [isLandedInvokeCut] at h
          · by_cases h5 : fn = `T.fence_gpu
            · subst h5; simp [isLandedInvokeCut] at h
            · by_cases h6 : fn = `T.copy
              · subst h6
                have hp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
                  simpa [isLandedInvokeCut] using h
                simp [Cursor.siteWithScale, hp]
              · unfold Cursor.siteWithScale; simp [h1, h2, h3, h4, h5, h6]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases h7 : fn = `T.atomic_add
      · subst h7; simp [isLandedInvokeCut] at h
      · unfold Cursor.siteWithScale; simp [h7]
    | _ => rfl
  | _ => rfl

private theorem isProgressTransfer_false_of_not_landed {s : Statement}
    (h : isLandedInvokeCut s = Bool.false) : isProgressTransfer s = Bool.false := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.put_block
    · subst h1; simp [isLandedInvokeCut] at h
    · by_cases h2 : fn = `T.get_block
      · subst h2; simp [isLandedInvokeCut] at h
      · by_cases h3 : fn = `T.get_warp
        · subst h3; simp [isLandedInvokeCut] at h
        · unfold isProgressTransfer; simp [h1, h2, h3]
  | _ => rfl

/-- Exact frozen `Unroll` agreement for `landedScaleTable`: whenever `p.todo` contains none of
the landed extension cuts or explicit `uint32 -> int32` cast guards (`noScaleExtList p.todo`),
`unrollProgramWithScale` agrees identically with frozen `Unroll.program`. -/
theorem unrollProgramWithScale_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : noScaleExtList p.todo) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.program ctx layout lib).next (.ok p) σ := by
  refine Unroll.programWithTable_eq_program landedScaleTable
    (fun sigs _ h => siteWithScale_eq_site_uua sigs h.1)
    (fun q s a layout h => resolveCutWithScale_frozen_fallback q s a layout h.1 h.2)
    (fun _ h => h.2)
    (fun s hs => ?_)
    (fun s hs => replayable_allStmtsS hs ⟨(replayable_not_landed hs).1, (replayable_not_landed hs).2.1⟩)
    (fun i v B hB => ?_)
    ctx layout lib hp
  · cases s with
    | loop bs it args body =>
      exact anyNestedList_false_of_allStmtsL body
        (allStmtsL_mono (fun _ hu => isProgressTransfer_false_of_not_landed hu.1) body hs.2)
    | _ => rfl
  · refine ⟨⟨rfl, ?_⟩, hB⟩
    exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.2) B hB

/-! ### 3b. Exact Per-Cut `Unroll` Agreement: `BlockTransferProgram` (`T.put_block` + `T.get_block`, including loops) -/

/-- Statement uses no `landedScaleTable` extension outside `BlockTransferProgram`
(`T.put_block` and `T.get_block` are allowed, including inside `T.serial` loops). -/
def blockTransferOnlyAtom (s : Statement) : Prop :=
  (match s with
    | .invoke `T.get_warp _ | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _
    | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => Bool.false
    | .invoke `T.copy args => !PeerCopyCut.isPeerCopyArgs args
    | _ => Bool.true) = Bool.true ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false

/-- List-level version of `blockTransferOnlyAtom`. -/
abbrev blockTransferOnlyList (ss : List Statement) : Prop := allStmtsL blockTransferOnlyAtom ss

/-- Exact `Unroll` agreement with `Unroll.programWithBlockTransfer` on any cursor whose `todo`
uses only frozen ops, `T.put_block`, and `T.get_block` (including loop-nested block transfers). -/
theorem unrollProgramWithScale_eq_blockTransfer (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : blockTransferOnlyList p.todo) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.programWithBlockTransfer ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.programWithBlockTransfer ctx layout lib).next (.ok p) σ := by
  rw [← Unroll.programWithTable_blockTransferScaleTable ctx layout lib]
  refine Unroll.programWithTable_eq_programWithTable landedScaleTable Unroll.blockTransferScaleTable
    (P_top := blockTransferOnlyAtom) (P_loop := blockTransferOnlyAtom)
    (fun _ h => h) (fun sigs s hs => ?_) (fun q s a layout hs => ?_)
    (fun _ hs => hs.2) (fun s hs => ?_)
    (fun s hs => ?_) (fun i v B hB => ?_)
    ctx layout lib (allStmtsL_to_scoped (fun _ h => h) p.todo hp)
  · have h1 := hs.1
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; rfl
      · by_cases hgb : fn = `T.get_block
        · subst hgb; rfl
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.blockTransferScaleTable, Cursor.siteWithScale,
                    Cursor.siteWithBlockTransfer, hnp]
                · unfold landedScaleTable Unroll.blockTransferScaleTable Cursor.siteWithScale
                    Cursor.siteWithBlockTransfer
                  simp [hpb, hgb, hgw, hfs, hfg, hcp]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.blockTransferScaleTable Cursor.siteWithScale
            Cursor.siteWithBlockTransfer
          simp [haa]
      | _ => rfl
    | _ => rfl
  · have h1 := hs.1; have hu32 := hs.2
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; rfl
      · by_cases hgb : fn = `T.get_block
        · subst hgb; rfl
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.blockTransferScaleTable,
                    Cursor.resolveCutWithScale, Cursor.resolveCutWithBlockTransfer,
                    Cursor.resolveCutWithUint32Guard, hnp]
                · by_cases haa : fn = `T.atomic_add
                  · subst haa; simp at h1
                  · unfold landedScaleTable Unroll.blockTransferScaleTable
                      Cursor.resolveCutWithScale Cursor.resolveCutWithBlockTransfer
                    simp [hpb, hgb, hgw, hfs, hfg, hcp, haa, Cursor.resolveCutWithUint32Guard]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.blockTransferScaleTable
            Cursor.resolveCutWithScale Cursor.resolveCutWithBlockTransfer
          simp [haa, Cursor.resolveCutWithUint32Guard]
      | _ => rfl
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1.1
      simp [landedScaleTable, Unroll.blockTransferScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithBlockTransfer, Cursor.resolveCutWithUint32Guard, hbc]
    | whileLoop c body =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1
      simp [landedScaleTable, Unroll.blockTransferScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithBlockTransfer, Cursor.resolveCutWithUint32Guard, hbc]
    | _ => rfl
  · cases s with
    | loop bs it args body =>
      change Macro.anyNestedList isProgressTransfer body =
        Macro.anyNestedList (fun u => Cursor.isPutBlock u || Cursor.isGetBlock u) body
      refine anyNestedList_congr_uua (fun u hu => ?_) body hs.2
      have h1 := (allStmtsS_head_uua hu).1
      cases u with
      | invoke fn args =>
        by_cases hpb : fn = `T.put_block
        · subst hpb; rfl
        · by_cases hgb : fn = `T.get_block
          · subst hgb; rfl
          · by_cases hgw : fn = `T.get_warp
            · subst hgw; simp at h1
            · unfold isProgressTransfer Cursor.isPutBlock Cursor.isGetBlock
              simp [hpb, hgb, hgw]
      | _ => rfl
    | _ => rfl
  · refine replayable_allStmtsS hs ⟨?_, (replayable_not_landed hs).2.1⟩
    unfold Unroll.replayable at hs
    split at hs
    · rfl
    · rename_i _ v _; cases v with | call _ _ => simp [Unroll.replayValue] at hs | _ => rfl
    · cases hs
  · refine ⟨⟨rfl, ?_⟩, hB⟩
    exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.2) B hB

/-! ### 3c. Exact Per-Cut `Unroll` Agreement: `FenceSysCut` (`T.fence_sys` / `T.fence_gpu`, including loops) -/

/-- Statement uses no `landedScaleTable` extension outside `FenceSysCut`
(`T.fence_sys` and `T.fence_gpu` are allowed, including inside `T.serial` loops). -/
def fenceSysOnlyAtom (s : Statement) : Prop :=
  (match s with
    | .invoke `T.put_block _ | .invoke `T.get_block _ | .invoke `T.get_warp _
    | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => Bool.false
    | .invoke `T.copy args => !PeerCopyCut.isPeerCopyArgs args
    | _ => Bool.true) = Bool.true ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false

/-- List-level version of `fenceSysOnlyAtom`. -/
abbrev fenceSysOnlyList (ss : List Statement) : Prop := allStmtsL fenceSysOnlyAtom ss

/-- Exact `Unroll` agreement with `Unroll.programWithFenceSys` on any cursor whose `todo`
uses only frozen ops, `T.fence_sys`, and `T.fence_gpu` (including inside `T.serial` loops). -/
theorem unrollProgramWithScale_eq_fenceSys (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : fenceSysOnlyList p.todo) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.programWithFenceSys ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.programWithFenceSys ctx layout lib).next (.ok p) σ := by
  rw [← Unroll.programWithTable_fenceSysScaleTable ctx layout lib]
  refine Unroll.programWithTable_eq_programWithTable landedScaleTable Unroll.fenceSysScaleTable
    (P_top := fenceSysOnlyAtom) (P_loop := fenceSysOnlyAtom)
    (fun _ h => h) (fun sigs s hs => ?_) (fun q s a layout hs => ?_)
    (fun _ hs => hs.2) (fun s hs => ?_)
    (fun s hs => ?_) (fun i v B hB => ?_)
    ctx layout lib (allStmtsL_to_scoped (fun _ h => h) p.todo hp)
  · have h1 := hs.1
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; rfl
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; rfl
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.fenceSysScaleTable, Cursor.siteWithScale,
                    Cursor.siteWithFenceSys, hnp]
                · unfold landedScaleTable Unroll.fenceSysScaleTable Cursor.siteWithScale
                    Cursor.siteWithFenceSys
                  simp [hpb, hgb, hgw, hfs, hfg, hcp]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.fenceSysScaleTable Cursor.siteWithScale
            Cursor.siteWithFenceSys
          simp [haa]
      | _ => rfl
    | _ => rfl
  · have h1 := hs.1; have hu32 := hs.2
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; rfl
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; rfl
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.fenceSysScaleTable, Cursor.resolveCutWithScale,
                    Cursor.resolveCutWithFenceSys, Cursor.resolveCutWithUint32Guard, hnp]
                · by_cases haa : fn = `T.atomic_add
                  · subst haa; simp at h1
                  · unfold landedScaleTable Unroll.fenceSysScaleTable
                      Cursor.resolveCutWithScale Cursor.resolveCutWithFenceSys
                    simp [hpb, hgb, hgw, hfs, hfg, hcp, haa, Cursor.resolveCutWithUint32Guard]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.fenceSysScaleTable
            Cursor.resolveCutWithScale Cursor.resolveCutWithFenceSys
          simp [haa, Cursor.resolveCutWithUint32Guard]
      | _ => rfl
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1.1
      simp [landedScaleTable, Unroll.fenceSysScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithFenceSys, Cursor.resolveCutWithUint32Guard, hbc]
    | whileLoop c body =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1
      simp [landedScaleTable, Unroll.fenceSysScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithFenceSys, Cursor.resolveCutWithUint32Guard, hbc]
    | _ => rfl
  · cases s with
    | loop bs it args body =>
      exact anyNestedList_false_of_allStmtsL body
        (allStmtsL_mono (fun u hu => by
          have h1 := hu.1
          cases u with
          | invoke fn _ =>
            by_cases hpb : fn = `T.put_block
            · subst hpb; simp at h1
            · by_cases hgb : fn = `T.get_block
              · subst hgb; simp at h1
              · by_cases hgw : fn = `T.get_warp
                · subst hgw; simp at h1
                · simp [hpb, hgb, hgw]
          | _ => rfl) body hs.2)
    | _ => rfl
  · refine replayable_allStmtsS hs ⟨?_, (replayable_not_landed hs).2.1⟩
    unfold Unroll.replayable at hs
    split at hs
    · rfl
    · rename_i _ v _; cases v with | call _ _ => simp [Unroll.replayValue] at hs | _ => rfl
    · cases hs
  · refine ⟨⟨rfl, ?_⟩, hB⟩
    exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.2) B hB

/-! ### 3d. Exact Per-Cut `Unroll` Agreement: `PeerCopyCut` (peer `T.copy` + stmt `T.atomic_add`, including loops) -/

/-- Statement uses no `landedScaleTable` extension outside `PeerCopyCut`'s `Cursor.site`-compatible
surface: peer-keyword `T.copy` and statement-form `.invoke `T.atomic_add _` are allowed (including
inside `T.serial` loops), while assignment-form `.assign _ (.call `T.atomic_add _)` is excluded
because frozen `Cursor.site` (used by `Unroll.programWithPeerCopy`) does not classify it as a cut
site whereas `Cursor.siteWithScale` does. -/
def peerCopyOnlyAtom (s : Statement) : Prop :=
  (match s with
    | .invoke `T.put_block _ | .invoke `T.get_block _ | .invoke `T.get_warp _
    | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _
    | .assign _ (.call `T.atomic_add _) => Bool.false
    | _ => Bool.true) = Bool.true ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false

/-- List-level version of `peerCopyOnlyAtom`. -/
abbrev peerCopyOnlyList (ss : List Statement) : Prop := allStmtsL peerCopyOnlyAtom ss

/-- Exact `Unroll` agreement with `Unroll.programWithPeerCopy` on any cursor whose `todo`
uses only frozen ops, peer-keyword `T.copy`, and statement-form `T.atomic_add` (including inside
`T.serial` loops). -/
theorem unrollProgramWithScale_eq_peerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : peerCopyOnlyList p.todo) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.programWithPeerCopy ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.programWithPeerCopy ctx layout lib).next (.ok p) σ := by
  unfold Unroll.programWithPeerCopy
  rw [← Unroll.programWithTable_resolverScaleTable Cursor.resolveCutWithPeerCopy ctx layout lib]
  refine Unroll.programWithTable_eq_programWithTable landedScaleTable
    (Unroll.resolverScaleTable Cursor.resolveCutWithPeerCopy)
    (P_top := peerCopyOnlyAtom) (P_loop := peerCopyOnlyAtom)
    (fun _ h => h) (fun sigs s hs => ?_) (fun q s a layout hs => ?_)
    (fun _ hs => hs.2) (fun s hs => ?_)
    (fun s hs => ?_) (fun i v B hB => ?_)
    ctx layout lib (allStmtsL_to_scoped (fun _ h => h) p.todo hp)
  · have h1 := hs.1
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  by_cases hp : PeerCopyCut.isPeerCopyArgs args = Bool.true
                  · simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.siteWithScale,
                      hp, Cursor.site_peerCopy sigs hp]
                  · have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
                      cases hc : PeerCopyCut.isPeerCopyArgs args <;> simp_all
                    simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.siteWithScale, hnp]
                · unfold landedScaleTable Unroll.resolverScaleTable Cursor.siteWithScale
                  simp [hpb, hgb, hgw, hfs, hfg, hcp]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.resolverScaleTable Cursor.siteWithScale
          simp [haa]
      | _ => rfl
    | _ => rfl
  · have h1 := hs.1; have hu32 := hs.2
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  by_cases hp : PeerCopyCut.isPeerCopyArgs args = Bool.true
                  · simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
                      Cursor.resolveCutWithPeerCopy, hp]
                  · have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
                      cases hc : PeerCopyCut.isPeerCopyArgs args <;> simp_all
                    simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
                      Cursor.resolveCutWithPeerCopy, Cursor.resolveCutWithUint32Guard, hnp]
                · by_cases haa : fn = `T.atomic_add
                  · subst haa; rfl
                  · unfold landedScaleTable Unroll.resolverScaleTable
                      Cursor.resolveCutWithScale Cursor.resolveCutWithPeerCopy
                    simp [hpb, hgb, hgw, hfs, hfg, hcp, haa, Cursor.resolveCutWithUint32Guard]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.resolverScaleTable
            Cursor.resolveCutWithScale Cursor.resolveCutWithPeerCopy
          simp [haa, Cursor.resolveCutWithUint32Guard]
      | _ => rfl
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1.1
      simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithPeerCopy, Cursor.resolveCutWithUint32Guard, hbc]
    | whileLoop c body =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1
      simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithPeerCopy, Cursor.resolveCutWithUint32Guard, hbc]
    | _ => rfl
  · cases s with
    | loop bs it args body =>
      exact anyNestedList_false_of_allStmtsL body
        (allStmtsL_mono (fun u hu => by
          have h1 := hu.1
          cases u with
          | invoke fn _ =>
            by_cases hpb : fn = `T.put_block
            · subst hpb; simp at h1
            · by_cases hgb : fn = `T.get_block
              · subst hgb; simp at h1
              · by_cases hgw : fn = `T.get_warp
                · subst hgw; simp at h1
                · simp [hpb, hgb, hgw]
          | _ => rfl) body hs.2)
    | _ => rfl
  · refine replayable_allStmtsS hs ⟨?_, (replayable_not_landed hs).2.1⟩
    unfold Unroll.replayable at hs
    split at hs
    · rfl
    · rename_i _ v _; cases v with | call _ _ => simp [Unroll.replayValue] at hs | _ => rfl
    · cases hs
  · refine ⟨⟨rfl, ?_⟩, hB⟩
    exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.2) B hB

/-! ### 3e. Exact Per-Cut `Unroll` Agreement: `PutBlockCut`, `GetBlockCut`, `GetWarpCut` (when no loop encloses a transfer) -/

/-- Statement uses no `landedScaleTable` extension outside `PutBlockCut`. -/
def putBlockOnlyAtom (s : Statement) : Prop :=
  (match s with
    | .invoke `T.get_block _ | .invoke `T.get_warp _
    | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _
    | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => Bool.false
    | .invoke `T.copy args => !PeerCopyCut.isPeerCopyArgs args
    | _ => Bool.true) = Bool.true ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false

/-- List-level version of `putBlockOnlyAtom`. -/
abbrev putBlockOnlyList (ss : List Statement) : Prop := allStmtsL putBlockOnlyAtom ss

/-- Statement uses no `landedScaleTable` extension outside `GetBlockCut`. -/
def getBlockOnlyAtom (s : Statement) : Prop :=
  (match s with
    | .invoke `T.put_block _ | .invoke `T.get_warp _
    | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _
    | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => Bool.false
    | .invoke `T.copy args => !PeerCopyCut.isPeerCopyArgs args
    | _ => Bool.true) = Bool.true ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false

/-- List-level version of `getBlockOnlyAtom`. -/
abbrev getBlockOnlyList (ss : List Statement) : Prop := allStmtsL getBlockOnlyAtom ss

/-- Statement uses no `landedScaleTable` extension outside `GetWarpCut`. -/
def getWarpOnlyAtom (s : Statement) : Prop :=
  (match s with
    | .invoke `T.put_block _ | .invoke `T.get_block _
    | .invoke `T.fence_sys _ | .invoke `T.fence_gpu _
    | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => Bool.false
    | .invoke `T.copy args => !PeerCopyCut.isPeerCopyArgs args
    | _ => Bool.true) = Bool.true ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false

/-- List-level version of `getWarpOnlyAtom`. -/
abbrev getWarpOnlyList (ss : List Statement) : Prop := allStmtsL getWarpOnlyAtom ss

/-- Exact `Unroll` agreement with `Unroll.programWithPutBlock` on any cursor whose `todo`
uses only frozen ops and `T.put_block`, when no loop encloses a block/warp transfer (`hnoLoop`;
a loop-nested multi-step `T.put_block` diverges because `landedScaleTable` widens DL-123 via
`Unroll.exitAtWithBlockTransfer` while `Unroll.programWithPutBlock` uses strict `Unroll.exitAt`). -/
theorem unrollProgramWithScale_eq_putBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : putBlockOnlyList p.todo)
    (hnoLoop : Macro.anyNestedList Unroll.hasLoopProgressTransfer p.todo = Bool.false) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.programWithPutBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.programWithPutBlock ctx layout lib).next (.ok p) σ := by
  unfold Unroll.programWithPutBlock
  rw [← Unroll.programWithTable_resolverScaleTable Cursor.resolveCutWithPutBlock ctx layout lib]
  have hsc := allStmtsScopedL_of_noLoop p.todo hp hnoLoop
  refine Unroll.programWithTable_eq_programWithTable landedScaleTable
    (Unroll.resolverScaleTable Cursor.resolveCutWithPutBlock)
    (P_top := fun u => putBlockOnlyAtom u ∧ Unroll.hasLoopProgressTransfer u = Bool.false)
    (P_loop := fun u => putBlockOnlyAtom u ∧ isProgressTransfer u = Bool.false ∧
      Unroll.hasLoopProgressTransfer u = Bool.false)
    (fun _ h => ⟨h.1, h.2.2⟩) (fun sigs s hs => ?_) (fun q s a layout hs => ?_)
    (fun _ hs => hs.1.2)
    (fun s hs => (allStmtsS_head_uua
      (allStmtsScopedS_to_allStmtsS (fun _ h => ⟨h.1, h.2.2⟩) s hs)).2)
    (fun s hs => ?_) (fun i v B hB => ?_)
    ctx layout lib hsc
  · have h1 := hs.1.1
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.siteWithScale, Cursor.site]
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.siteWithScale, hnp]
                · unfold landedScaleTable Unroll.resolverScaleTable Cursor.siteWithScale
                  simp [hpb, hgb, hgw, hfs, hfg, hcp]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.resolverScaleTable Cursor.siteWithScale
          simp [haa]
      | _ => rfl
    | _ => rfl
  · have h1 := hs.1.1; have hu32 := hs.1.2
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; rfl
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
                    Cursor.resolveCutWithPutBlock, Cursor.resolveCutWithUint32Guard, hnp]
                · by_cases haa : fn = `T.atomic_add
                  · subst haa; simp at h1
                  · unfold landedScaleTable Unroll.resolverScaleTable
                      Cursor.resolveCutWithScale Cursor.resolveCutWithPutBlock
                    simp [hpb, hgb, hgw, hfs, hfg, hcp, haa, Cursor.resolveCutWithUint32Guard]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.resolverScaleTable
            Cursor.resolveCutWithScale Cursor.resolveCutWithPutBlock
          simp [haa, Cursor.resolveCutWithUint32Guard]
      | _ => rfl
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1.1
      simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithPutBlock, Cursor.resolveCutWithUint32Guard, hbc]
    | whileLoop c body =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1
      simp [landedScaleTable, Unroll.resolverScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithPutBlock, Cursor.resolveCutWithUint32Guard, hbc]
    | _ => rfl
  · refine replayable_allStmtsS hs ⟨⟨?_, (replayable_not_landed hs).2.1⟩,
      (replayable_not_landed hs).2.2.1, (replayable_not_landed hs).2.2.2⟩
    unfold Unroll.replayable at hs
    split at hs
    · rfl
    · rename_i _ v _; cases v with | call _ _ => simp [Unroll.replayValue] at hs | _ => rfl
    · cases hs
  · refine ⟨⟨⟨rfl, ?_⟩, rfl, ?_⟩, hB⟩
    · exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.1.2) B hB
    · exact anyNestedList_false_of_allStmtsL B (allStmtsL_mono (fun _ hu => hu.2.1) B hB)

/-- Exact `Unroll` agreement with `Unroll.programWithGetBlock` on any cursor whose `todo`
uses only frozen ops and `T.get_block`, when no loop encloses a block/warp transfer (`hnoLoop`;
a loop-nested multi-step `T.get_block` diverges because `landedScaleTable` widens DL-123 via
`Unroll.exitAtWithBlockTransfer` while `Unroll.programWithGetBlock` uses strict `Unroll.exitAt`). -/
theorem unrollProgramWithScale_eq_getBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : getBlockOnlyList p.todo)
    (hnoLoop : Macro.anyNestedList Unroll.hasLoopProgressTransfer p.todo = Bool.false) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.programWithGetBlock ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.programWithGetBlock ctx layout lib).next (.ok p) σ := by
  rw [← Unroll.programWithTable_getBlockScaleTable ctx layout lib]
  have hsc := allStmtsScopedL_of_noLoop p.todo hp hnoLoop
  refine Unroll.programWithTable_eq_programWithTable landedScaleTable Unroll.getBlockScaleTable
    (P_top := fun u => getBlockOnlyAtom u ∧ Unroll.hasLoopProgressTransfer u = Bool.false)
    (P_loop := fun u => getBlockOnlyAtom u ∧ isProgressTransfer u = Bool.false ∧
      Unroll.hasLoopProgressTransfer u = Bool.false)
    (fun _ h => ⟨h.1, h.2.2⟩) (fun sigs s hs => ?_) (fun q s a layout hs => ?_)
    (fun _ hs => hs.1.2)
    (fun s hs => (allStmtsS_head_uua
      (allStmtsScopedS_to_allStmtsS (fun _ h => ⟨h.1, h.2.2⟩) s hs)).2)
    (fun s hs => ?_) (fun i v B hB => ?_)
    ctx layout lib hsc
  · have h1 := hs.1.1
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; rfl
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.getBlockScaleTable, Cursor.siteWithScale,
                    Cursor.siteWithGetBlock, hnp]
                · unfold landedScaleTable Unroll.getBlockScaleTable Cursor.siteWithScale
                    Cursor.siteWithGetBlock
                  simp [hpb, hgb, hgw, hfs, hfg, hcp]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.getBlockScaleTable Cursor.siteWithScale
            Cursor.siteWithGetBlock
          simp [haa]
      | _ => rfl
    | _ => rfl
  · have h1 := hs.1.1; have hu32 := hs.1.2
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; rfl
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; simp at h1
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.getBlockScaleTable, Cursor.resolveCutWithScale,
                    Cursor.resolveCutWithGetBlock, Cursor.resolveCutWithUint32Guard, hnp]
                · by_cases haa : fn = `T.atomic_add
                  · subst haa; simp at h1
                  · unfold landedScaleTable Unroll.getBlockScaleTable
                      Cursor.resolveCutWithScale Cursor.resolveCutWithGetBlock
                    simp [hpb, hgb, hgw, hfs, hfg, hcp, haa, Cursor.resolveCutWithUint32Guard]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.getBlockScaleTable
            Cursor.resolveCutWithScale Cursor.resolveCutWithGetBlock
          simp [haa, Cursor.resolveCutWithUint32Guard]
      | _ => rfl
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1.1
      simp [landedScaleTable, Unroll.getBlockScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithGetBlock, Cursor.resolveCutWithUint32Guard, hbc]
    | whileLoop c body =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1
      simp [landedScaleTable, Unroll.getBlockScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithGetBlock, Cursor.resolveCutWithUint32Guard, hbc]
    | _ => rfl
  · refine replayable_allStmtsS hs ⟨⟨?_, (replayable_not_landed hs).2.1⟩,
      (replayable_not_landed hs).2.2.1, (replayable_not_landed hs).2.2.2⟩
    unfold Unroll.replayable at hs
    split at hs
    · rfl
    · rename_i _ v _; cases v with | call _ _ => simp [Unroll.replayValue] at hs | _ => rfl
    · cases hs
  · refine ⟨⟨⟨rfl, ?_⟩, rfl, ?_⟩, hB⟩
    · exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.1.2) B hB
    · exact anyNestedList_false_of_allStmtsL B (allStmtsL_mono (fun _ hu => hu.2.1) B hB)

/-- Exact `Unroll` agreement with `Unroll.programWithGetWarp` on any cursor whose `todo`
uses only frozen ops and `T.get_warp`, when no loop encloses a block/warp transfer (`hnoLoop`;
a loop-nested multi-step `T.get_warp` diverges because `landedScaleTable` widens DL-123 via
`Unroll.exitAtWithBlockTransfer` while `Unroll.programWithGetWarp` uses strict `Unroll.exitAt`). -/
theorem unrollProgramWithScale_eq_getWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : getWarpOnlyList p.todo)
    (hnoLoop : Macro.anyNestedList Unroll.hasLoopProgressTransfer p.todo = Bool.false) :
    (unrollProgramWithScale ctx layout lib).segment (.ok p) =
      (Unroll.programWithGetWarp ctx layout lib).segment (.ok p) ∧
    ∀ σ, (unrollProgramWithScale ctx layout lib).next (.ok p) σ =
      (Unroll.programWithGetWarp ctx layout lib).next (.ok p) σ := by
  rw [← Unroll.programWithTable_getWarpScaleTable ctx layout lib]
  have hsc := allStmtsScopedL_of_noLoop p.todo hp hnoLoop
  refine Unroll.programWithTable_eq_programWithTable landedScaleTable Unroll.getWarpScaleTable
    (P_top := fun u => getWarpOnlyAtom u ∧ Unroll.hasLoopProgressTransfer u = Bool.false)
    (P_loop := fun u => getWarpOnlyAtom u ∧ isProgressTransfer u = Bool.false ∧
      Unroll.hasLoopProgressTransfer u = Bool.false)
    (fun _ h => ⟨h.1, h.2.2⟩) (fun sigs s hs => ?_) (fun q s a layout hs => ?_)
    (fun _ hs => hs.1.2)
    (fun s hs => (allStmtsS_head_uua
      (allStmtsScopedS_to_allStmtsS (fun _ h => ⟨h.1, h.2.2⟩) s hs)).2)
    (fun s hs => ?_) (fun i v B hB => ?_)
    ctx layout lib hsc
  · have h1 := hs.1.1
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; rfl
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.getWarpScaleTable, Cursor.siteWithScale,
                    Cursor.siteWithGetWarp, hnp]
                · unfold landedScaleTable Unroll.getWarpScaleTable Cursor.siteWithScale
                    Cursor.siteWithGetWarp
                  simp [hpb, hgb, hgw, hfs, hfg, hcp]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.getWarpScaleTable Cursor.siteWithScale
            Cursor.siteWithGetWarp
          simp [haa]
      | _ => rfl
    | _ => rfl
  · have h1 := hs.1.1; have hu32 := hs.1.2
    cases s with
    | invoke fn args =>
      by_cases hpb : fn = `T.put_block
      · subst hpb; simp at h1
      · by_cases hgb : fn = `T.get_block
        · subst hgb; simp at h1
        · by_cases hgw : fn = `T.get_warp
          · subst hgw; rfl
          · by_cases hfs : fn = `T.fence_sys
            · subst hfs; simp at h1
            · by_cases hfg : fn = `T.fence_gpu
              · subst hfg; simp at h1
              · by_cases hcp : fn = `T.copy
                · subst hcp
                  have hnp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by simpa using h1
                  simp [landedScaleTable, Unroll.getWarpScaleTable, Cursor.resolveCutWithScale,
                    Cursor.resolveCutWithGetWarp, Cursor.resolveCutWithUint32Guard, hnp]
                · by_cases haa : fn = `T.atomic_add
                  · subst haa; simp at h1
                  · unfold landedScaleTable Unroll.getWarpScaleTable
                      Cursor.resolveCutWithScale Cursor.resolveCutWithGetWarp
                    simp [hpb, hgb, hgw, hfs, hfg, hcp, haa, Cursor.resolveCutWithUint32Guard]
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases haa : fn = `T.atomic_add
        · subst haa; simp at h1
        · unfold landedScaleTable Unroll.getWarpScaleTable
            Cursor.resolveCutWithScale Cursor.resolveCutWithGetWarp
          simp [haa, Cursor.resolveCutWithUint32Guard]
      | _ => rfl
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1.1
      simp [landedScaleTable, Unroll.getWarpScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithGetWarp, Cursor.resolveCutWithUint32Guard, hbc]
    | whileLoop c body =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hu32; exact hu32.1
      simp [landedScaleTable, Unroll.getWarpScaleTable, Cursor.resolveCutWithScale,
        Cursor.resolveCutWithGetWarp, Cursor.resolveCutWithUint32Guard, hbc]
    | _ => rfl
  · refine replayable_allStmtsS hs ⟨⟨?_, (replayable_not_landed hs).2.1⟩,
      (replayable_not_landed hs).2.2.1, (replayable_not_landed hs).2.2.2⟩
    unfold Unroll.replayable at hs
    split at hs
    · rfl
    · rename_i _ v _; cases v with | call _ _ => simp [Unroll.replayValue] at hs | _ => rfl
    · cases hs
  · refine ⟨⟨⟨rfl, ?_⟩, rfl, ?_⟩, hB⟩
    · exact hasUint32GuardList_false_of_allStmts (fun _ hu => hu.1.2) B hB
    · exact anyNestedList_false_of_allStmtsL B (allStmtsL_mono (fun _ hu => hu.2.1) B hB)

/-! ### 3f. Exact Per-Cut `Nested` Agreement: `Uint32GuardCut` (`Nested.programWithUint32Guard`) -/

/-- Statement uses no landed direct invoke cut (`T.put_block`, `T.get_block`, `T.get_warp`,
`T.fence_sys`, `T.fence_gpu`, peer `T.copy`, `T.atomic_add`), while allowing explicit
`uint32 -> int32` cast guards. -/
abbrev uint32GuardOnlyAtom (s : Statement) : Prop := isLandedInvokeCut s = Bool.false

/-- List-level version of `uint32GuardOnlyAtom`. -/
abbrev uint32GuardOnlyList (ss : List Statement) : Prop := allStmtsL uint32GuardOnlyAtom ss

private theorem walkLWithScale_eq_walkLWithUint32Guard (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, uint32GuardOnlyList r → chk₁ r = chk₂ r) :
    ∀ l after K, uint32GuardOnlyList l → uint32GuardOnlyList after →
      Nested.walkLWithTable landedScaleTable ctx signals chk₁ l after K lib =
        Nested.walkLWithUint32Guard ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hl.2 ha
    have hss_a : uint32GuardOnlyList (ss ++ after) := allStmtsL_append_uua hl.2 ha
    have hcons : uint32GuardOnlyList (s :: (ss ++ after)) := ⟨hl.1, hss_a⟩
    have hsiteL : landedScaleTable.site signals s = Cursor.site signals s :=
      siteWithScale_eq_site_uua signals (allStmtsS_head_uua hl.1)
    show Nested.walkSWithTable landedScaleTable ctx signals chk₁ s (ss ++ after)
        (Nested.walkLWithTable landedScaleTable ctx signals chk₁ ss after K lib) lib =
      Nested.walkSWithUint32Guard ctx signals chk₂ s (ss ++ after)
        (Nested.walkLWithUint32Guard ctx signals chk₂ ss after K lib) lib
    rw [hss]
    cases s with
    | branch c yes no =>
      have hy := ih (sizeOf yes)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        yes rfl (ss ++ after) (Nested.walkLWithUint32Guard ctx signals chk₂ ss after K lib)
        hl.1.2.1 hss_a
      have hno := ih (sizeOf no)
        (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
        no rfl (ss ++ after) (Nested.walkLWithUint32Guard ctx signals chk₂ ss after K lib)
        hl.1.2.2 hss_a
      have hany_yL : Macro.anyNestedList (landedScaleTable.site signals) yes =
          Macro.anyNestedList (Cursor.site signals) yes :=
        anyNestedList_congr_uua (fun _ hu => siteWithScale_eq_site_uua signals (allStmtsS_head_uua hu))
          yes hl.1.2.1
      have hany_nL : Macro.anyNestedList (landedScaleTable.site signals) no =
          Macro.anyNestedList (Cursor.site signals) no :=
        anyNestedList_congr_uua (fun _ hu => siteWithScale_eq_site_uua signals (allStmtsS_head_uua hu))
          no hl.1.2.2
      have henaL : landedScaleTable.enableLocalUint32Guard = Bool.true := rfl
      simp only [Nested.walkSWithTable, Nested.walkSWithUint32Guard, hsiteL, henaL,
        ↓reduceIte, Bool.true_and, hany_yL, hany_nL]
      split
      · rw [hchk _ hcons]
      · cases Uint32GuardCut.uint32CastGuard? c with
        | some g =>
          dsimp only; congr 1; funext b; cases b <;> simp [hy, hno]
        | none =>
          dsimp only
          simp only [Bool.or_assoc]
          split
          · congr 1; funext v; cases v with | boolean b => cases b <;> simp [hy, hno] | _ => rfl
          · rfl
    | _ =>
      have hanyL : Macro.anyNested (landedScaleTable.site signals) _ =
          Macro.anyNested (Cursor.site signals) _ :=
        anyNested_congr_uua (fun _ hu => siteWithScale_eq_site_uua signals (allStmtsS_head_uua hu))
          _ hl.1
      simp only [Nested.walkSWithTable, Nested.walkSWithUint32Guard, Nested.plainWithTable,
        Nested.plain, hsiteL, hanyL]
      split
      · rw [hchk _ hcons]
      · rfl

private theorem walkWithUint32Guard_preserves {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (hp : uint32GuardOnlyList p.todo)
    (hw : (Nested.walkWithUint32Guard ctx layout p lib).run f = .ok (g, r)) :
    uint32GuardOnlyList r := by
  unfold Nested.walkWithUint32Guard at hw
  split at hw
  · have key := Nested.walkLWithUint32Guard_rec_lib ctx p.signals
      (Nested.checkWith Cursor.resolveCutWithUint32Guard ctx layout p) lib
      (fun W list => uint32GuardOnlyList list → ∀ f g r, W.run f = .ok (g, r) → uint32GuardOnlyList r)
      (fun _ _ _ hl _ _ _ h => by obtain ⟨-, -, rfl⟩ := leaf_ok_uua h; exact hl)
      (fun _ _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK hl _ _ _ h => by obtain ⟨g₁, -, h⟩ := Expr.bind_ok h; exact hK hl.2 g₁ _ _ h)
      (fun _ yes no after _ _ hb hv hP hl f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_uua hv h
        rw [hb] at h
        have hbr : uint32GuardOnlyList ((if b then yes else no) ++ after) := by
          cases b
          · exact allStmtsL_append_uua hl.1.2.2 hl.2
          · exact allStmtsL_append_uua hl.1.2.1 hl.2
        exact hP b hbr f g r h)
      (fun _ _ yes no after _ _ _ hb hP hl f g r h => by
        obtain ⟨b, -, h⟩ := Expr.bind_ok h
        rw [hb] at h
        have hbr : uint32GuardOnlyList ((if b then yes else no) ++ after) := by
          cases b
          · exact allStmtsL_append_uua hl.1.2.2 hl.2
          · exact allStmtsL_append_uua hl.1.2.1 hl.2
        exact hP b hbr f g r h)
      p.todo [] (.leaf (Nested.checkWith Cursor.resolveCutWithUint32Guard ctx layout p []) [])
      (fun _ _ _ _ h => by obtain ⟨-, -, rfl⟩ := leaf_ok_uua h; trivial)
    obtain ⟨g₁, -, hw⟩ := Expr.bind_ok hw
    exact key (by simpa using hp) g₁ g r hw
  · obtain ⟨_, -, hg⟩ := Walk.map_ok hw
    have hg' : (_, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    exact allStmtsL_dropWhile_uua hp

/-- Exact `Nested` agreement with `Nested.programWithUint32Guard` on any cursor whose `todo`
contains no landed direct invoke cut (while allowing explicit `uint32 -> int32` cast guards). -/
theorem nestedProgramWithScale_eq_uint32Guard (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : uint32GuardOnlyList p.todo) :
    (nestedProgramWithScale ctx layout lib).segment (.ok p) =
      (Nested.programWithUint32Guard ctx layout lib).segment (.ok p) ∧
    ∀ σ, (nestedProgramWithScale ctx layout lib).next (.ok p) σ =
      (Nested.programWithUint32Guard ctx layout lib).next (.ok p) σ := by
  have hcut : ∀ (q : Cursor) (f : Expr.Frame), uint32GuardOnlyList q.todo →
      q.cutAfterWithTable landedScaleTable ctx layout f =
        q.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout f := by
    intro q f hq
    have hrest : q.restWithTable landedScaleTable = q.rest :=
      dropWhile_congr_uua (fun s hs => by
        show (!Cursor.siteWithScale q.signals s) = !Cursor.site q.signals s
        rw [siteWithScale_eq_site_uua q.signals hs]) hq
    unfold Cursor.cutAfterWithTable Cursor.cutAfterWith
    rw [hrest]
    cases q.terminal with
    | some _ => cases q.rest <;> rfl
    | none =>
      cases hr : q.rest with
      | nil => rfl
      | cons s ss =>
        have hrestP : uint32GuardOnlyList (s :: ss) := by
          rw [← hr]; exact allStmtsL_dropWhile_uua hq
        exact resolveCutWithScale_uint32Guard_fallback _ s ctx.agent layout
          (allStmtsS_head_uua hrestP.1)
  have hchk : ∀ r, uint32GuardOnlyList r →
      Nested.checkWithTable landedScaleTable ctx layout p r =
        Nested.checkWith Cursor.resolveCutWithUint32Guard ctx layout p r := by
    intro r hr; funext f
    simp only [Nested.checkWithTable, Nested.checkWith]
    rw [hcut (Nested.resume p r) f hr]
  have hcode : p.codeWithTable landedScaleTable = p.code :=
    takeWhile_congr_uua (fun s hs => by
      show (!Cursor.siteWithScale p.signals s) = !Cursor.site p.signals s
      rw [siteWithScale_eq_site_uua p.signals hs]) hp
  have hrest : p.restWithTable landedScaleTable = p.rest :=
    dropWhile_congr_uua (fun s hs => by
      show (!Cursor.siteWithScale p.signals s) = !Cursor.site p.signals s
      rw [siteWithScale_eq_site_uua p.signals hs]) hp
  have hcodeP : uint32GuardOnlyList p.code := by rw [← hcode]; exact allStmtsL_takeWhile_uua hp
  have hwalk : nestedWalkWithScale ctx layout p lib =
      Nested.walkWithUint32Guard ctx layout p lib := by
    unfold nestedWalkWithScale Nested.walkWithTable Nested.walkWithUint32Guard
    have henaL : landedScaleTable.enableLocalUint32Guard = Bool.true := rfl
    have hsiteL : ∀ s, allStmtsS uint32GuardOnlyAtom s →
        landedScaleTable.site p.signals s = Cursor.site p.signals s :=
      fun _ hu => siteWithScale_eq_site_uua p.signals (allStmtsS_head_uua hu)
    rw [hcode, henaL, Bool.true_and, anyNestedList_congr_uua hsiteL p.code hcodeP]
    split
    · rw [hchk [] trivial]
      congr 1
      exact walkLWithScale_eq_walkLWithUint32Guard ctx p.signals _ _ lib hchk p.todo [] _ hp trivial
    · have hpref : p.localPrefixWithTable landedScaleTable = p.localPrefix := by
        unfold Cursor.localPrefixWithTable Cursor.localPrefix
        rw [hcode, anyNestedList_congr_uua hsiteL p.code hcodeP]
      have heff : p.effectWithTable landedScaleTable ctx lib = p.effect ctx lib := by
        unfold Cursor.effectWithTable Cursor.effect; rw [hpref]; rfl
      have hcutF : p.cutAfterWithTable landedScaleTable ctx layout =
          p.cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout :=
        funext fun f => hcut p f hp
      have hchkE : p.checkedEffectWithTable landedScaleTable ctx layout lib =
          p.checkedEffectWith Cursor.resolveCutWithUint32Guard ctx layout lib := by
        simp only [Cursor.checkedEffectWithTable, Cursor.checkedEffectWith, heff, hcutF]
      simp only [Nested.flatWithTable, Nested.flatWith, hrest, hchkE]
  refine ⟨?_, fun σ => ?_⟩
  · show (nestedWalkWithScale ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walkWithUint32Guard ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((nestedWalkWithScale ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWithTable landedScaleTable ctx layout fr.1).toOption.getD .finish =
      ((Nested.walkWithUint32Guard ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout fr.1).toOption.getD .finish
    rw [hwalk]
    cases hw : (Nested.walkWithUint32Guard ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr := walkWithUint32Guard_preserves hp hw
      show ((Nested.resume p r).cutAfterWithTable landedScaleTable ctx layout g).toOption.getD .finish =
        ((Nested.resume p r).cutAfterWith Cursor.resolveCutWithUint32Guard ctx layout g).toOption.getD .finish
      rw [hcut (Nested.resume p r) g hr]

end UnifiedScaleLaunch

/-! ## Part 4: Axiom Cleanliness Audits -/

#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_eq_programWithTable
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_resolverScaleTable
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_eq_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_blockTransferScaleTable
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_getBlockScaleTable
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_getWarpScaleTable
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_fenceSysScaleTable
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_program
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_blockTransfer
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_fenceSys
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_peerCopy
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_putBlock
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_getBlock
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_getWarp
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_eq_uint32Guard

end VeriTile.TileLang.Scale
