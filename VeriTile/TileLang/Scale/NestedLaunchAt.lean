import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.ScalarRewrite
import VeriTile.TileLang.Scale.VectorizedDesugar
import VeriTile.TileLang.Scale.ShuffleElect

/-! UNSIGNED (F15, #2804). One launch with the nested-site walk (F7a/F7b, #2821), the per-thread
library (F10b/F10c, #2828/#2844), P3 scalar rewrites (`ScalarRewrite`, #2992), and P5(3A)
`T.vectorized` → `T.serial` desugaring (`VectorizedDesugar`, #2993), with footprint soundness for
both per-thread launches (DL-132).

`Nested.threadLaunchAt` is `Nested.threadLaunch` with each thread's library set to
`Ops.threadLibraryAt` and each thread's start applying `Nested.preLowerBody` (`ScalarRewrite` +
`VectorizedDesugar`) before `WarpShuffle.generatedStart`. It keeps the `uniformCheck` of
`Nested.threadLaunch`: a body with a CTA-collective site under a thread-divergent branch starts no
participant (DL-120), and a `T.vectorized` body failing `admitsVectorizedBody` starts with
`VectorizedDesugar.crossIterDepRefusal`.

Soundness: `threadLibraryAt`'s contracts are sound (`contractsSoundAt_threadLibraryAt`, from
`threadLibraryAt_sound`), so `Scale.threadLaunchAt` and `Nested.threadLaunchAt` have sound
footprints at every scoped cursor (`threadLaunchAt_sound`, `Nested.threadLaunchAt_sound`), with
no allocation premise. `Nested.threadLaunchAt_footprints` states the footprints field at
scoped cursors; `SoundLaunch.footprints` itself is not proved. -/

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist

/-- UNSIGNED (F15, #2804). The per-thread library builds sound contracts in every context. -/
theorem contractsSoundAt_threadLibraryAt (ctx : Worker) (plan : Ops.FillPlan) :
    ContractsSoundAt ctx (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) :=
  contractsSoundAt_of_builders ctx (threadLibraryAt_sound ctx.mode ctx.support ctx.rounding plan)

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Non-bool allocation names declared in `allocs` (e.g. `int32` `T.alloc_var` cells), which shadow
any identically-named `.bool` tensor parameter. -/
def nonBoolAllocNames (allocs : List Allocation) : List Name :=
  allocs.filterMap fun al => match al.form with
    | .var ty _ | .local _ ty | .shared _ ty | .fragment _ ty =>
      if ScalarRewrite.isBoolDType ty then none else some al.name
    | _ => some al.name

/-- UNSIGNED (#2804 P3). Bool-dtype tensor parameter names bound in `a.tensors` (e.g. K23
`is_token_in_rank`), excluding names shadowed by non-bool local allocations in `a.allocs` or
`extraAllocs`. -/
def ScaleArgs.boolTensorNames (a : ScaleArgs) (extraAllocs : List Allocation := []) : List Name :=
  let shadowed := nonBoolAllocNames (extraAllocs ++ a.allocs)
  a.tensors.filterMap fun (n, v) => match v with
    | .region r => if r.dtype == .bool && !shadowed.contains n then some n else none
    | _ => none

theorem ScaleArgs.boolTensorNames_not_mem_shadowed (a : ScaleArgs) (extraAllocs : List Allocation)
    {n : Name} (hs : (nonBoolAllocNames (extraAllocs ++ a.allocs)).contains n = Bool.true) :
    (a.boolTensorNames extraAllocs).contains n = Bool.false := by
  unfold ScaleArgs.boolTensorNames
  rw [Bool.eq_false_iff]
  intro hc
  have hmem : n ∈ a.tensors.filterMap (fun (m, v) => match v with
      | .region r =>
        if r.dtype == .bool && !(nonBoolAllocNames (extraAllocs ++ a.allocs)).contains m then some m
        else none
      | _ => none) := List.contains_iff_mem.mp hc
  rw [List.mem_filterMap] at hmem
  obtain ⟨⟨m, v⟩, _, hm⟩ := hmem
  cases v with
  | region r =>
    dsimp only at hm
    split at hm
    · rename_i hcond
      cases hm
      rw [hs] at hcond
      simp at hcond
    · cases hm
  | _ => cases hm

/-- UNSIGNED (F15, #2804). Footprint soundness of `Scale.threadLaunchAt` (DL-132). -/
theorem threadLaunchAt_sound {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).segment
      pc).FootprintSound :=
  threadLaunch_sound_lib h (contractsSoundAt_threadLibraryAt a.worker plan)
    (thread_allocsScoped _ _ _) hs

namespace Nested

private def notIndexIn (boolBufs : List Name) : Value → Bool
  | .index b _ => !boolBufs.contains b
  | _ => Bool.true

private theorem promoteBoolRead_of_notIndexIn (boolBufs : List Name) :
    ∀ v : Value, notIndexIn boolBufs v = Bool.true → ScalarRewrite.promoteBoolRead boolBufs v = v
  | .index b cs, h => by
    simp only [notIndexIn, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.promoteBoolRead, h, Bool.false_eq_true, ↓reduceIte]
  | .ident _, _ | .integer _, _ | .decimal _, _ | .string _, _ | .boolean _, _
  | .tuple _, _ | .list _, _ | .neg _, _ | .not _, _ | .binary .., _
  | .conditional .., _ | .call .., _ | .layout .., _ | .layoutMap .., _ => rfl

mutual
/-- Structurally recursive check that no `.index b _` with `b ∈ boolBufs` appears directly under
an arithmetic operator in `v`. -/
def noArithIndexInV (boolBufs : List Name) : Value → Bool
  | .tuple xs | .list xs => noArithIndexInVs boolBufs xs
  | .index _ cs => noArithIndexInIdx boolBufs cs
  | .neg x | .not x => noArithIndexInV boolBufs x
  | .binary op x y =>
    noArithIndexInV boolBufs x && noArithIndexInV boolBufs y &&
      (!ScalarRewrite.isArithOp op || (notIndexIn boolBufs x && notIndexIn boolBufs y))
  | .conditional y c n =>
    noArithIndexInV boolBufs y && noArithIndexInV boolBufs c && noArithIndexInV boolBufs n
  | .call _ args => noArithIndexInArgs boolBufs args
  | .layout s _ m => noArithIndexInV boolBufs s && noArithIndexInV boolBufs m
  | .layoutMap _ l => noArithIndexInV boolBufs l
  | _ => Bool.true

def noArithIndexInVs (boolBufs : List Name) : List Value → Bool
  | [] => Bool.true
  | v :: vs => noArithIndexInV boolBufs v && noArithIndexInVs boolBufs vs

def noArithIndexInArgs (boolBufs : List Name) : List Argument → Bool
  | [] => Bool.true
  | .pos v :: as | .keyword _ v :: as => noArithIndexInV boolBufs v && noArithIndexInArgs boolBufs as

def noArithIndexInIdx (boolBufs : List Name) : List Index → Bool
  | [] => Bool.true
  | .atIndex v :: cs => noArithIndexInV boolBufs v && noArithIndexInIdx boolBufs cs
  | .slice lo hi :: cs =>
    noArithIndexInOpt boolBufs lo && noArithIndexInOpt boolBufs hi && noArithIndexInIdx boolBufs cs

def noArithIndexInOpt (boolBufs : List Name) : Option Value → Bool
  | none => Bool.true
  | some v => noArithIndexInV boolBufs v
end

def noArithIndexInPlace (boolBufs : List Name) : Place → Bool
  | .variable _ | .unpack _ => Bool.true
  | .index _ cs => noArithIndexInIdx boolBufs cs

mutual
def noArithIndexInStmt (boolBufs : List Name) : Statement → Bool
  | .assign dst v => noArithIndexInPlace boolBufs dst && noArithIndexInV boolBufs v
  | .annotate _ sh ty => noArithIndexInV boolBufs sh && noArithIndexInV boolBufs ty
  | .update dst op v =>
    noArithIndexInPlace boolBufs dst && noArithIndexInV boolBufs v &&
      (!ScalarRewrite.isArithOp op || notIndexIn boolBufs v)
  | .invoke _ args => noArithIndexInArgs boolBufs args
  | .ret v | .assertStatic v _ => noArithIndexInV boolBufs v
  | .branch c y n =>
    noArithIndexInV boolBufs c && noArithIndexInStmts boolBufs y && noArithIndexInStmts boolBufs n
  | .loop _ _ args body | .kernel args _ body =>
    noArithIndexInArgs boolBufs args && noArithIndexInStmts boolBufs body
  | .role c body | .whileLoop c body =>
    noArithIndexInV boolBufs c && noArithIndexInStmts boolBufs body
  | .breakLoop | .continueLoop => Bool.true

def noArithIndexInStmts (boolBufs : List Name) : List Statement → Bool
  | [] => Bool.true
  | s :: ss => noArithIndexInStmt boolBufs s && noArithIndexInStmts boolBufs ss
end

/-- Structurally recursive: buffer names indexed directly under an arithmetic operator in `v`. -/
private def indexNameOf : Value → List Name
  | .index b _ => [b]
  | _ => []

mutual
def arithIdxNamesV : Value → List Name
  | .tuple xs | .list xs => arithIdxNamesVs xs
  | .index _ cs => arithIdxNamesIdx cs
  | .neg x | .not x => arithIdxNamesV x
  | .binary op x y =>
    arithIdxNamesV x ++ arithIdxNamesV y ++
      (if ScalarRewrite.isArithOp op then indexNameOf x ++ indexNameOf y else [])
  | .conditional y c n => arithIdxNamesV y ++ arithIdxNamesV c ++ arithIdxNamesV n
  | .call _ args => arithIdxNamesArgs args
  | .layout s _ m => arithIdxNamesV s ++ arithIdxNamesV m
  | .layoutMap _ l => arithIdxNamesV l
  | _ => []

def arithIdxNamesVs : List Value → List Name
  | [] => []
  | v :: vs => arithIdxNamesV v ++ arithIdxNamesVs vs

def arithIdxNamesArgs : List Argument → List Name
  | [] => []
  | .pos v :: as | .keyword _ v :: as => arithIdxNamesV v ++ arithIdxNamesArgs as

def arithIdxNamesIdx : List Index → List Name
  | [] => []
  | .atIndex v :: cs => arithIdxNamesV v ++ arithIdxNamesIdx cs
  | .slice lo hi :: cs => arithIdxNamesOpt lo ++ arithIdxNamesOpt hi ++ arithIdxNamesIdx cs

def arithIdxNamesOpt : Option Value → List Name
  | none => []
  | some v => arithIdxNamesV v
end

def arithIdxNamesPlace : Place → List Name
  | .variable _ | .unpack _ => []
  | .index _ cs => arithIdxNamesIdx cs

mutual
def arithIdxNamesStmt : Statement → List Name
  | .assign dst v => arithIdxNamesPlace dst ++ arithIdxNamesV v
  | .annotate _ sh ty => arithIdxNamesV sh ++ arithIdxNamesV ty
  | .update dst op v =>
    arithIdxNamesPlace dst ++ arithIdxNamesV v ++
      (if ScalarRewrite.isArithOp op then indexNameOf v else [])
  | .invoke _ args => arithIdxNamesArgs args
  | .ret v | .assertStatic v _ => arithIdxNamesV v
  | .branch c y n => arithIdxNamesV c ++ arithIdxNamesStmts y ++ arithIdxNamesStmts n
  | .loop _ _ args body | .kernel args _ body => arithIdxNamesArgs args ++ arithIdxNamesStmts body
  | .role c body | .whileLoop c body => arithIdxNamesV c ++ arithIdxNamesStmts body
  | .breakLoop | .continueLoop => []

def arithIdxNamesStmts : List Statement → List Name
  | [] => []
  | s :: ss => arithIdxNamesStmt s ++ arithIdxNamesStmts ss
end

private theorem notIndexIn_of_disjoint (boolBufs : List Name) :
    ∀ v : Value, (∀ b ∈ indexNameOf v, boolBufs.contains b = Bool.false) →
      notIndexIn boolBufs v = Bool.true
  | .index b _, h => by
    simp only [notIndexIn, Bool.not_eq_true']
    exact h b (by simp [indexNameOf])
  | .ident _, _ | .integer _, _ | .decimal _, _ | .string _, _ | .boolean _, _
  | .tuple _, _ | .list _, _ | .neg _, _ | .not _, _ | .binary .., _
  | .conditional .., _ | .call .., _ | .layout .., _ | .layoutMap .., _ => rfl

mutual
private theorem noArithIndexInV_of_disjoint (boolBufs : List Name) :
    ∀ v : Value, (∀ b ∈ arithIdxNamesV v, boolBufs.contains b = Bool.false) →
      noArithIndexInV boolBufs v = Bool.true
  | .ident _, _ | .integer _, _ | .decimal _, _ | .string _, _ | .boolean _, _ => rfl
  | .tuple xs, h => noArithIndexInVs_of_disjoint boolBufs xs h
  | .list xs, h => noArithIndexInVs_of_disjoint boolBufs xs h
  | .index _ cs, h => noArithIndexInIdx_of_disjoint boolBufs cs h
  | .neg x, h => noArithIndexInV_of_disjoint boolBufs x h
  | .not x, h => noArithIndexInV_of_disjoint boolBufs x h
  | .binary op x y, h => by
    have hx := noArithIndexInV_of_disjoint boolBufs x fun b hb => h b (by simp [arithIdxNamesV, hb])
    have hy := noArithIndexInV_of_disjoint boolBufs y fun b hb => h b (by simp [arithIdxNamesV, hb])
    simp only [noArithIndexInV, hx, hy, Bool.true_and]
    cases ha : ScalarRewrite.isArithOp op
    · rfl
    · simp only [Bool.not_true, Bool.false_or, Bool.and_eq_true]
      exact ⟨notIndexIn_of_disjoint boolBufs x fun b hb => h b (by simp [arithIdxNamesV, ha, hb]),
             notIndexIn_of_disjoint boolBufs y fun b hb => h b (by simp [arithIdxNamesV, ha, hb])⟩
  | .conditional y c n, h => by
    simp only [noArithIndexInV,
      noArithIndexInV_of_disjoint boolBufs y (fun b hb => h b (by simp [arithIdxNamesV, hb])),
      noArithIndexInV_of_disjoint boolBufs c (fun b hb => h b (by simp [arithIdxNamesV, hb])),
      noArithIndexInV_of_disjoint boolBufs n (fun b hb => h b (by simp [arithIdxNamesV, hb]))]
    rfl
  | .call _ args, h => noArithIndexInArgs_of_disjoint boolBufs args h
  | .layout s _ m, h => by
    simp only [noArithIndexInV,
      noArithIndexInV_of_disjoint boolBufs s (fun b hb => h b (by simp [arithIdxNamesV, hb])),
      noArithIndexInV_of_disjoint boolBufs m (fun b hb => h b (by simp [arithIdxNamesV, hb]))]
    rfl
  | .layoutMap _ l, h => noArithIndexInV_of_disjoint boolBufs l h

private theorem noArithIndexInVs_of_disjoint (boolBufs : List Name) :
    ∀ vs : List Value, (∀ b ∈ arithIdxNamesVs vs, boolBufs.contains b = Bool.false) →
      noArithIndexInVs boolBufs vs = Bool.true
  | [], _ => rfl
  | v :: vs, h => by
    simp only [noArithIndexInVs,
      noArithIndexInV_of_disjoint boolBufs v (fun b hb => h b (by simp [arithIdxNamesVs, hb])),
      noArithIndexInVs_of_disjoint boolBufs vs (fun b hb => h b (by simp [arithIdxNamesVs, hb]))]
    rfl

private theorem noArithIndexInArgs_of_disjoint (boolBufs : List Name) :
    ∀ as : List Argument, (∀ b ∈ arithIdxNamesArgs as, boolBufs.contains b = Bool.false) →
      noArithIndexInArgs boolBufs as = Bool.true
  | [], _ => rfl
  | .pos v :: as, h => by
    simp only [noArithIndexInArgs,
      noArithIndexInV_of_disjoint boolBufs v (fun b hb => h b (by simp [arithIdxNamesArgs, hb])),
      noArithIndexInArgs_of_disjoint boolBufs as (fun b hb => h b (by simp [arithIdxNamesArgs, hb]))]
    rfl
  | .keyword _ v :: as, h => by
    simp only [noArithIndexInArgs,
      noArithIndexInV_of_disjoint boolBufs v (fun b hb => h b (by simp [arithIdxNamesArgs, hb])),
      noArithIndexInArgs_of_disjoint boolBufs as (fun b hb => h b (by simp [arithIdxNamesArgs, hb]))]
    rfl

private theorem noArithIndexInIdx_of_disjoint (boolBufs : List Name) :
    ∀ cs : List Index, (∀ b ∈ arithIdxNamesIdx cs, boolBufs.contains b = Bool.false) →
      noArithIndexInIdx boolBufs cs = Bool.true
  | [], _ => rfl
  | .atIndex v :: cs, h => by
    simp only [noArithIndexInIdx,
      noArithIndexInV_of_disjoint boolBufs v (fun b hb => h b (by simp [arithIdxNamesIdx, hb])),
      noArithIndexInIdx_of_disjoint boolBufs cs (fun b hb => h b (by simp [arithIdxNamesIdx, hb]))]
    rfl
  | .slice lo hi :: cs, h => by
    simp only [noArithIndexInIdx,
      noArithIndexInOpt_of_disjoint boolBufs lo (fun b hb => h b (by simp [arithIdxNamesIdx, hb])),
      noArithIndexInOpt_of_disjoint boolBufs hi (fun b hb => h b (by simp [arithIdxNamesIdx, hb])),
      noArithIndexInIdx_of_disjoint boolBufs cs (fun b hb => h b (by simp [arithIdxNamesIdx, hb]))]
    rfl

private theorem noArithIndexInOpt_of_disjoint (boolBufs : List Name) :
    ∀ o : Option Value, (∀ b ∈ arithIdxNamesOpt o, boolBufs.contains b = Bool.false) →
      noArithIndexInOpt boolBufs o = Bool.true
  | none, _ => rfl
  | some v, h => noArithIndexInV_of_disjoint boolBufs v h
end

private theorem noArithIndexInPlace_of_disjoint (boolBufs : List Name) :
    ∀ p : Place, (∀ b ∈ arithIdxNamesPlace p, boolBufs.contains b = Bool.false) →
      noArithIndexInPlace boolBufs p = Bool.true
  | .variable _, _ | .unpack _, _ => rfl
  | .index _ cs, h => noArithIndexInIdx_of_disjoint boolBufs cs h

mutual
private theorem noArithIndexInStmt_of_disjoint (boolBufs : List Name) :
    ∀ s : Statement, (∀ b ∈ arithIdxNamesStmt s, boolBufs.contains b = Bool.false) →
      noArithIndexInStmt boolBufs s = Bool.true
  | .assign dst v, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInPlace_of_disjoint boolBufs dst (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInV_of_disjoint boolBufs v (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .annotate _ sh ty, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInV_of_disjoint boolBufs sh (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInV_of_disjoint boolBufs ty (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .update dst op v, h => by
    have hd := noArithIndexInPlace_of_disjoint boolBufs dst fun b hb => h b (by simp [arithIdxNamesStmt, hb])
    have hv := noArithIndexInV_of_disjoint boolBufs v fun b hb => h b (by simp [arithIdxNamesStmt, hb])
    simp only [noArithIndexInStmt, hd, hv, Bool.true_and]
    cases ha : ScalarRewrite.isArithOp op
    · rfl
    · simp only [Bool.not_true, Bool.false_or]
      exact notIndexIn_of_disjoint boolBufs v fun b hb => h b (by simp [arithIdxNamesStmt, ha, hb])
  | .invoke _ args, h => noArithIndexInArgs_of_disjoint boolBufs args h
  | .ret v, h => noArithIndexInV_of_disjoint boolBufs v h
  | .assertStatic c _, h => noArithIndexInV_of_disjoint boolBufs c h
  | .branch c y n, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInV_of_disjoint boolBufs c (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInStmts_of_disjoint boolBufs y (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInStmts_of_disjoint boolBufs n (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .loop _ _ args body, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInArgs_of_disjoint boolBufs args (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInStmts_of_disjoint boolBufs body (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .kernel args _ body, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInArgs_of_disjoint boolBufs args (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInStmts_of_disjoint boolBufs body (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .role c body, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInV_of_disjoint boolBufs c (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInStmts_of_disjoint boolBufs body (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .whileLoop c body, h => by
    simp only [noArithIndexInStmt,
      noArithIndexInV_of_disjoint boolBufs c (fun b hb => h b (by simp [arithIdxNamesStmt, hb])),
      noArithIndexInStmts_of_disjoint boolBufs body (fun b hb => h b (by simp [arithIdxNamesStmt, hb]))]
    rfl
  | .breakLoop, _ | .continueLoop, _ => rfl

theorem noArithIndexInStmts_of_disjoint (boolBufs : List Name) :
    ∀ ss : List Statement, (∀ b ∈ arithIdxNamesStmts ss, boolBufs.contains b = Bool.false) →
      noArithIndexInStmts boolBufs ss = Bool.true
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noArithIndexInStmts,
      noArithIndexInStmt_of_disjoint boolBufs s (fun b hb => h b (by simp [arithIdxNamesStmts, hb])),
      noArithIndexInStmts_of_disjoint boolBufs ss (fun b hb => h b (by simp [arithIdxNamesStmts, hb]))]
    rfl
end

def noPowPlace : Place → Bool
  | .variable _ | .unpack _ => Bool.true
  | .index _ cs => !ScalarRewrite.hasPowIdx cs

mutual
/-- Structurally recursive check that no `**` occurs anywhere in a statement. -/
def noPowStmt : Statement → Bool
  | .assign dst v | .update dst _ v => noPowPlace dst && !ScalarRewrite.hasPowV v
  | .annotate _ sh ty => !ScalarRewrite.hasPowV sh && !ScalarRewrite.hasPowV ty
  | .invoke _ args => !ScalarRewrite.hasPowArgs args
  | .ret v | .assertStatic v _ => !ScalarRewrite.hasPowV v
  | .branch c y n => !ScalarRewrite.hasPowV c && noPowStmts y && noPowStmts n
  | .loop _ _ args body | .kernel args _ body => !ScalarRewrite.hasPowArgs args && noPowStmts body
  | .role c body | .whileLoop c body => !ScalarRewrite.hasPowV c && noPowStmts body
  | .breakLoop | .continueLoop => Bool.true

/-- Structurally recursive check that no `**` occurs anywhere in a statement list. -/
def noPowStmts : List Statement → Bool
  | [] => Bool.true
  | s :: ss => noPowStmt s && noPowStmts ss
end

mutual
private theorem foldPowV_of_not_hasPow :
    ∀ v : Value, ScalarRewrite.hasPowV v = Bool.false → ScalarRewrite.foldPowV v = v
  | .ident _, h | .integer _, h | .decimal _, h | .string _, h | .boolean _, h => by
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h]
  | .tuple xs, h => by
    have hxs : ScalarRewrite.hasPowVs xs = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowVs_of_not_hasPow xs hxs]
  | .list xs, h => by
    have hxs : ScalarRewrite.hasPowVs xs = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowVs_of_not_hasPow xs hxs]
  | .index b cs, h => by
    have hcs : ScalarRewrite.hasPowIdx cs = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowIdx_of_not_hasPow cs hcs]
  | .neg x, h => by
    have hx : ScalarRewrite.hasPowV x = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowV_of_not_hasPow x hx]
  | .not x, h => by
    have hx : ScalarRewrite.hasPowV x = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowV_of_not_hasPow x hx]
  | .binary op x y, h => by
    cases op with
    | pow => simp [ScalarRewrite.hasPowV] at h
    | _ =>
      have hxy : ScalarRewrite.hasPowV x = Bool.false ∧ ScalarRewrite.hasPowV y = Bool.false := by
        simpa [ScalarRewrite.hasPowV, Bool.or_eq_false_iff] using h
      simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h,
        foldPowV_of_not_hasPow x hxy.1, foldPowV_of_not_hasPow y hxy.2]
  | .conditional y c n, h => by
    have h3 : (ScalarRewrite.hasPowV y = Bool.false ∧ ScalarRewrite.hasPowV c = Bool.false) ∧
        ScalarRewrite.hasPowV n = Bool.false := by
      simpa [ScalarRewrite.hasPowV, Bool.or_eq_false_iff] using h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h,
      foldPowV_of_not_hasPow y h3.1.1, foldPowV_of_not_hasPow c h3.1.2, foldPowV_of_not_hasPow n h3.2]
  | .call callee args, h => by
    have ha : ScalarRewrite.hasPowArgs args = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowArgs_of_not_hasPow args ha]
  | .layout s cs m, h => by
    have hsm : ScalarRewrite.hasPowV s = Bool.false ∧ ScalarRewrite.hasPowV m = Bool.false := by
      simpa [ScalarRewrite.hasPowV, Bool.or_eq_false_iff] using h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h,
      foldPowV_of_not_hasPow s hsm.1, foldPowV_of_not_hasPow m hsm.2]
  | .layoutMap b l, h => by
    have hl : ScalarRewrite.hasPowV l = Bool.false := h
    simp [ScalarRewrite.foldPowV, ScalarRewrite.tryFoldPow, h, foldPowV_of_not_hasPow l hl]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private theorem foldPowVs_of_not_hasPow :
    ∀ vs : List Value, ScalarRewrite.hasPowVs vs = Bool.false → ScalarRewrite.foldPowVs vs = vs
  | [], _ => by simp [ScalarRewrite.foldPowVs]
  | v :: vs, h => by
    simp only [ScalarRewrite.hasPowVs, Bool.or_eq_false_iff] at h
    simp only [ScalarRewrite.foldPowVs, foldPowV_of_not_hasPow v h.1, foldPowVs_of_not_hasPow vs h.2]
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

private theorem foldPowArgs_of_not_hasPow :
    ∀ as : List Argument, ScalarRewrite.hasPowArgs as = Bool.false → ScalarRewrite.foldPowArgs as = as
  | [], _ => by simp [ScalarRewrite.foldPowArgs]
  | .pos v :: as, h => by
    simp only [ScalarRewrite.hasPowArgs, Bool.or_eq_false_iff] at h
    simp only [ScalarRewrite.foldPowArgs, foldPowV_of_not_hasPow v h.1, foldPowArgs_of_not_hasPow as h.2]
  | .keyword k v :: as, h => by
    simp only [ScalarRewrite.hasPowArgs, Bool.or_eq_false_iff] at h
    simp only [ScalarRewrite.foldPowArgs, foldPowV_of_not_hasPow v h.1, foldPowArgs_of_not_hasPow as h.2]
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

private theorem foldPowIdx_of_not_hasPow :
    ∀ cs : List Index, ScalarRewrite.hasPowIdx cs = Bool.false → ScalarRewrite.foldPowIdx cs = cs
  | [], _ => by simp [ScalarRewrite.foldPowIdx]
  | .atIndex v :: cs, h => by
    simp only [ScalarRewrite.hasPowIdx, Bool.or_eq_false_iff] at h
    simp only [ScalarRewrite.foldPowIdx, foldPowV_of_not_hasPow v h.1, foldPowIdx_of_not_hasPow cs h.2]
  | .slice lo hi :: cs, h => by
    simp only [ScalarRewrite.hasPowIdx, Bool.or_eq_false_iff] at h
    simp only [ScalarRewrite.foldPowIdx, foldPowOpt_of_not_hasPow lo h.1.1,
      foldPowOpt_of_not_hasPow hi h.1.2, foldPowIdx_of_not_hasPow cs h.2]
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

private theorem foldPowOpt_of_not_hasPow :
    ∀ o : Option Value, ScalarRewrite.hasPowOpt o = Bool.false → ScalarRewrite.foldPowOpt o = o
  | none, _ => by simp [ScalarRewrite.foldPowOpt]
  | some v, h => by
    have hv : ScalarRewrite.hasPowV v = Bool.false := h
    simp only [ScalarRewrite.foldPowOpt, foldPowV_of_not_hasPow v hv]
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

private theorem foldPowPlace_of_noPow :
    ∀ p : Place, noPowPlace p = Bool.true → ScalarRewrite.foldPowPlace p = p
  | .variable _, _ | .unpack _, _ => rfl
  | .index _ cs, h => by
    simp only [noPowPlace, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowPlace, foldPowIdx_of_not_hasPow cs h]

mutual
private theorem foldPowStmt_of_noPow :
    ∀ s : Statement, noPowStmt s = Bool.true → ScalarRewrite.foldPowStmt s = s
  | .assign dst v, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowPlace_of_noPow dst h.1, foldPowV_of_not_hasPow v h.2]
  | .annotate _ sh ty, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowV_of_not_hasPow sh h.1, foldPowV_of_not_hasPow ty h.2]
  | .update dst _ v, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowPlace_of_noPow dst h.1, foldPowV_of_not_hasPow v h.2]
  | .invoke _ args, h => by
    simp only [noPowStmt, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowArgs_of_not_hasPow args h]
  | .ret v, h => by
    simp only [noPowStmt, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowV_of_not_hasPow v h]
  | .assertStatic c _, h => by
    simp only [noPowStmt, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowV_of_not_hasPow c h]
  | .branch c y n, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowV_of_not_hasPow c h.1.1,
      foldPowStmts_of_noPow y h.1.2, foldPowStmts_of_noPow n h.2]
  | .loop _ _ args body, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowArgs_of_not_hasPow args h.1,
      foldPowStmts_of_noPow body h.2]
  | .kernel args _ body, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowArgs_of_not_hasPow args h.1,
      foldPowStmts_of_noPow body h.2]
  | .role c body, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowV_of_not_hasPow c h.1,
      foldPowStmts_of_noPow body h.2]
  | .whileLoop c body, h => by
    simp only [noPowStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [ScalarRewrite.foldPowStmt, foldPowV_of_not_hasPow c h.1,
      foldPowStmts_of_noPow body h.2]
  | .breakLoop, _ | .continueLoop, _ => by simp [ScalarRewrite.foldPowStmt]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

theorem foldPowStmts_of_noPow :
    ∀ ss : List Statement, noPowStmts ss = Bool.true → ScalarRewrite.foldPowStmts ss = ss
  | [], _ => by simp [ScalarRewrite.foldPowStmts]
  | s :: ss, h => by
    simp only [noPowStmts, Bool.and_eq_true] at h
    simp only [ScalarRewrite.foldPowStmts, foldPowStmt_of_noPow s h.1, foldPowStmts_of_noPow ss h.2]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

mutual
private theorem promoteBoolArithV_of_noArithIndexIn (boolBufs : List Name) :
    ∀ v : Value, noArithIndexInV boolBufs v = Bool.true → ScalarRewrite.promoteBoolArithV boolBufs v = v
  | .ident _, _ | .integer _, _ | .decimal _, _ | .string _, _ | .boolean _, _ => by
    simp [ScalarRewrite.promoteBoolArithV]
  | .tuple xs, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithVs_of_noArithIndexIn boolBufs xs h]
  | .list xs, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithVs_of_noArithIndexIn boolBufs xs h]
  | .index b cs, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithIdx_of_noArithIndexIn boolBufs cs h]
  | .neg x, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithV_of_noArithIndexIn boolBufs x h]
  | .not x, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithV_of_noArithIndexIn boolBufs x h]
  | .binary op x y, h => by
    simp only [noArithIndexInV, Bool.and_eq_true] at h
    obtain ⟨⟨hx, hy⟩, hop⟩ := h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithV_of_noArithIndexIn boolBufs x hx,
      promoteBoolArithV_of_noArithIndexIn boolBufs y hy]
    cases ha : ScalarRewrite.isArithOp op
    · simp
    · simp only [ha, Bool.not_true, Bool.false_or, Bool.and_eq_true] at hop
      simp [promoteBoolRead_of_notIndexIn boolBufs x hop.1,
        promoteBoolRead_of_notIndexIn boolBufs y hop.2]
  | .conditional y c n, h => by
    simp only [noArithIndexInV, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithV,
      promoteBoolArithV_of_noArithIndexIn boolBufs y h.1.1,
      promoteBoolArithV_of_noArithIndexIn boolBufs c h.1.2,
      promoteBoolArithV_of_noArithIndexIn boolBufs n h.2]
  | .call callee args, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithArgs_of_noArithIndexIn boolBufs args h]
  | .layout s cs m, h => by
    simp only [noArithIndexInV, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithV,
      promoteBoolArithV_of_noArithIndexIn boolBufs s h.1,
      promoteBoolArithV_of_noArithIndexIn boolBufs m h.2]
  | .layoutMap b l, h => by
    simp only [noArithIndexInV] at h
    simp only [ScalarRewrite.promoteBoolArithV, promoteBoolArithV_of_noArithIndexIn boolBufs l h]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private theorem promoteBoolArithVs_of_noArithIndexIn (boolBufs : List Name) :
    ∀ vs : List Value, noArithIndexInVs boolBufs vs = Bool.true → ScalarRewrite.promoteBoolArithVs boolBufs vs = vs
  | [], _ => by simp [ScalarRewrite.promoteBoolArithVs]
  | v :: vs, h => by
    simp only [noArithIndexInVs, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithVs,
      promoteBoolArithV_of_noArithIndexIn boolBufs v h.1,
      promoteBoolArithVs_of_noArithIndexIn boolBufs vs h.2]
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

private theorem promoteBoolArithArgs_of_noArithIndexIn (boolBufs : List Name) :
    ∀ as : List Argument, noArithIndexInArgs boolBufs as = Bool.true →
      ScalarRewrite.promoteBoolArithArgs boolBufs as = as
  | [], _ => by simp [ScalarRewrite.promoteBoolArithArgs]
  | .pos v :: as, h => by
    simp only [noArithIndexInArgs, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithArgs,
      promoteBoolArithV_of_noArithIndexIn boolBufs v h.1,
      promoteBoolArithArgs_of_noArithIndexIn boolBufs as h.2]
  | .keyword k v :: as, h => by
    simp only [noArithIndexInArgs, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithArgs,
      promoteBoolArithV_of_noArithIndexIn boolBufs v h.1,
      promoteBoolArithArgs_of_noArithIndexIn boolBufs as h.2]
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

private theorem promoteBoolArithIdx_of_noArithIndexIn (boolBufs : List Name) :
    ∀ cs : List Index, noArithIndexInIdx boolBufs cs = Bool.true →
      ScalarRewrite.promoteBoolArithIdx boolBufs cs = cs
  | [], _ => by simp [ScalarRewrite.promoteBoolArithIdx]
  | .atIndex v :: cs, h => by
    simp only [noArithIndexInIdx, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithIdx,
      promoteBoolArithV_of_noArithIndexIn boolBufs v h.1,
      promoteBoolArithIdx_of_noArithIndexIn boolBufs cs h.2]
  | .slice lo hi :: cs, h => by
    simp only [noArithIndexInIdx, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithIdx,
      promoteBoolArithOpt_of_noArithIndexIn boolBufs lo h.1.1,
      promoteBoolArithOpt_of_noArithIndexIn boolBufs hi h.1.2,
      promoteBoolArithIdx_of_noArithIndexIn boolBufs cs h.2]
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

private theorem promoteBoolArithOpt_of_noArithIndexIn (boolBufs : List Name) :
    ∀ o : Option Value, noArithIndexInOpt boolBufs o = Bool.true →
      ScalarRewrite.promoteBoolArithOpt boolBufs o = o
  | none, _ => by simp [ScalarRewrite.promoteBoolArithOpt]
  | some v, h => by
    simp only [noArithIndexInOpt] at h
    simp only [ScalarRewrite.promoteBoolArithOpt, promoteBoolArithV_of_noArithIndexIn boolBufs v h]
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

private theorem promoteBoolArithPlace_of_noArithIndexIn (boolBufs : List Name) :
    ∀ p : Place, noArithIndexInPlace boolBufs p = Bool.true →
      ScalarRewrite.promoteBoolArithPlace boolBufs p = p
  | .variable _, _ | .unpack _, _ => rfl
  | .index _ cs, h => by
    simp only [noArithIndexInPlace] at h
    simp only [ScalarRewrite.promoteBoolArithPlace, promoteBoolArithIdx_of_noArithIndexIn boolBufs cs h]

mutual
private theorem promoteBoolArithStmt_of_noArithIndexIn (boolBufs : List Name) :
    ∀ s : Statement, noArithIndexInStmt boolBufs s = Bool.true →
      ScalarRewrite.promoteBoolArithStmt boolBufs s = s
  | .assign dst v, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithPlace_of_noArithIndexIn boolBufs dst h.1,
      promoteBoolArithV_of_noArithIndexIn boolBufs v h.2]
  | .annotate n sh ty, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithV_of_noArithIndexIn boolBufs sh h.1,
      promoteBoolArithV_of_noArithIndexIn boolBufs ty h.2]
  | .update dst op v, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    obtain ⟨⟨hd, hv⟩, hop⟩ := h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithPlace_of_noArithIndexIn boolBufs dst hd,
      promoteBoolArithV_of_noArithIndexIn boolBufs v hv]
    cases ha : ScalarRewrite.isArithOp op
    · simp
    · simp only [ha, Bool.not_true, Bool.false_or] at hop
      simp [promoteBoolRead_of_notIndexIn boolBufs v hop]
  | .invoke _ args, h => by
    simp only [noArithIndexInStmt] at h
    simp only [ScalarRewrite.promoteBoolArithStmt, promoteBoolArithArgs_of_noArithIndexIn boolBufs args h]
  | .ret v, h => by
    simp only [noArithIndexInStmt] at h
    simp only [ScalarRewrite.promoteBoolArithStmt, promoteBoolArithV_of_noArithIndexIn boolBufs v h]
  | .assertStatic c _, h => by
    simp only [noArithIndexInStmt] at h
    simp only [ScalarRewrite.promoteBoolArithStmt, promoteBoolArithV_of_noArithIndexIn boolBufs c h]
  | .branch c y n, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithV_of_noArithIndexIn boolBufs c h.1.1,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs y h.1.2,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs n h.2]
  | .loop _ _ args body, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithArgs_of_noArithIndexIn boolBufs args h.1,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs body h.2]
  | .kernel args _ body, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithArgs_of_noArithIndexIn boolBufs args h.1,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs body h.2]
  | .role c body, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithV_of_noArithIndexIn boolBufs c h.1,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs body h.2]
  | .whileLoop c body, h => by
    simp only [noArithIndexInStmt, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmt,
      promoteBoolArithV_of_noArithIndexIn boolBufs c h.1,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs body h.2]
  | .breakLoop, _ | .continueLoop, _ => by
    simp [ScalarRewrite.promoteBoolArithStmt]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

theorem promoteBoolArithStmts_of_noArithIndexIn (boolBufs : List Name) :
    ∀ ss : List Statement, noArithIndexInStmts boolBufs ss = Bool.true →
      ScalarRewrite.promoteBoolArithStmts boolBufs ss = ss
  | [], _ => by simp [ScalarRewrite.promoteBoolArithStmts]
  | s :: ss, h => by
    simp only [noArithIndexInStmts, Bool.and_eq_true] at h
    simp only [ScalarRewrite.promoteBoolArithStmts,
      promoteBoolArithStmt_of_noArithIndexIn boolBufs s h.1,
      promoteBoolArithStmts_of_noArithIndexIn boolBufs ss h.2]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2804 P3 / P5(3A)). Pre-lowering rewrite pass with optional extra non-bool
allocations (e.g. from `Nested.threadLaunchAtCells`): folds closed int32 `**` and promotes
bool-buffer reads in arithmetic (`ScalarRewrite`), then desugars dependence-checked
`T.vectorized` loops to `T.serial` (`VectorizedDesugar`). -/
def preLowerBodyWith (extraAllocs : List Allocation) (a : ScaleArgs) (body : List Statement) :
    Except String (List Statement) :=
  let boolBufs := a.boolTensorNames extraAllocs ++ ScalarRewrite.boolTensorNamesOfStmts body
  if noPowStmts body && noArithIndexInStmts boolBufs body &&
      !VectorizedDesugar.hasVectorized body then
    .ok body
  else
    VectorizedDesugar.desugarStmts (ScalarRewrite.rewriteStmts boolBufs body)

/-- UNSIGNED (#2804 P3 / P5(3A)). Pre-lowering rewrite pass composed into `Nested.threadLaunchAt`. -/
def preLowerBody (a : ScaleArgs) (body : List Statement) : Except String (List Statement) :=
  preLowerBodyWith [] a body

theorem preLowerBodyWith_id (extraAllocs : List Allocation) (a : ScaleArgs) {body : List Statement}
    (hp : noPowStmts body = Bool.true)
    (hd : ∀ b ∈ arithIdxNamesStmts body,
      (a.boolTensorNames extraAllocs ++ ScalarRewrite.boolTensorNamesOfStmts body).contains b = Bool.false)
    (hv : VectorizedDesugar.hasVectorized body = Bool.false) :
    preLowerBodyWith extraAllocs a body = .ok body := by
  have ha := noArithIndexInStmts_of_disjoint _ body hd
  simp [preLowerBodyWith, hp, ha, hv]

mutual
/-- Structurally recursive check that no statement declares a bool-typed annotation. -/
def noBoolAnnotStmt : Statement → Bool
  | .annotate _ _ ty => !ScalarRewrite.isBoolDType ty
  | .branch _ a b => noBoolAnnotStmts a && noBoolAnnotStmts b
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
    noBoolAnnotStmts body
  | _ => Bool.true

/-- Structurally recursive check that no statement in `ss` declares a bool-typed annotation. -/
def noBoolAnnotStmts : List Statement → Bool
  | [] => Bool.true
  | s :: ss => noBoolAnnotStmt s && noBoolAnnotStmts ss
end

theorem boolTensorNamesOfStmts_of_noBoolAnnot :
    ∀ ss : List Statement, noBoolAnnotStmts ss = Bool.true →
      ScalarRewrite.boolTensorNamesOfStmts ss = []
  | [], _ => by simp [ScalarRewrite.boolTensorNamesOfStmts]
  | .annotate n sh ty :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true, Bool.not_eq_true'] at h
    have hss := boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
    simp [ScalarRewrite.boolTensorNamesOfStmts, h.1, hss]
  | .branch c a b :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true] at h
    have ha := boolTensorNamesOfStmts_of_noBoolAnnot a h.1.1
    have hb := boolTensorNamesOfStmts_of_noBoolAnnot b h.1.2
    have hss := boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
    simp [ScalarRewrite.boolTensorNamesOfStmts, ha, hb, hss]
  | .loop bs it args body :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true] at h
    have hb := boolTensorNamesOfStmts_of_noBoolAnnot body h.1
    have hss := boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
    simp [ScalarRewrite.boolTensorNamesOfStmts, hb, hss]
  | .kernel g bs body :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true] at h
    have hb := boolTensorNamesOfStmts_of_noBoolAnnot body h.1
    have hss := boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
    simp [ScalarRewrite.boolTensorNamesOfStmts, hb, hss]
  | .role n body :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true] at h
    have hb := boolTensorNamesOfStmts_of_noBoolAnnot body h.1
    have hss := boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
    simp [ScalarRewrite.boolTensorNamesOfStmts, hb, hss]
  | .whileLoop c body :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true] at h
    have hb := boolTensorNamesOfStmts_of_noBoolAnnot body h.1
    have hss := boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
    simp [ScalarRewrite.boolTensorNamesOfStmts, hb, hss]
  | .assign .. :: ss, h | .update .. :: ss, h | .invoke .. :: ss, h | .ret _ :: ss, h
  | .assertStatic .. :: ss, h | .breakLoop :: ss, h | .continueLoop :: ss, h => by
    simp only [noBoolAnnotStmts, noBoolAnnotStmt, Bool.and_eq_true] at h
    simpa [ScalarRewrite.boolTensorNamesOfStmts] using boolTensorNamesOfStmts_of_noBoolAnnot ss h.2
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic

theorem preLowerBodyWith_id_of_shadowed (extraAllocs : List Allocation) (a : ScaleArgs)
    {body : List Statement}
    (hp : noPowStmts body = Bool.true)
    (hs : (arithIdxNamesStmts body).all
      (fun b => (nonBoolAllocNames (extraAllocs ++ a.allocs)).contains b &&
        !(ScalarRewrite.boolTensorNamesOfStmts body).contains b) = Bool.true)
    (hv : VectorizedDesugar.hasVectorized body = Bool.false) :
    preLowerBodyWith extraAllocs a body = .ok body := by
  refine preLowerBodyWith_id extraAllocs a hp (fun b hb => ?_) hv
  have h1 := List.all_eq_true.mp hs b hb
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h1
  have h2 := ScaleArgs.boolTensorNames_not_mem_shadowed a extraAllocs h1.1
  rw [Bool.eq_false_iff]
  intro hc
  have hmem := List.contains_iff_mem.mp hc
  rcases List.mem_append.mp hmem with hL | hR
  · exact absurd (List.contains_iff_mem.mpr hL) (by rw [h2]; decide)
  · exact absurd (List.contains_iff_mem.mpr hR) (by rw [h1.2]; decide)

/-- Closed-premise shadowing lemma: when every indexed arithmetic buffer is shadowed by
`extraAllocs` (independent of `a.allocs`) and `body` has no bool annotations, `preLowerBodyWith`
is the identity for every `a`. -/
theorem preLowerBodyWith_id_of_extra_shadowed (extraAllocs : List Allocation) (a : ScaleArgs)
    {body : List Statement}
    (hp : noPowStmts body = Bool.true)
    (hnb : noBoolAnnotStmts body = Bool.true)
    (hs : (arithIdxNamesStmts body).all (fun b => (nonBoolAllocNames extraAllocs).contains b) = Bool.true)
    (hv : VectorizedDesugar.hasVectorized body = Bool.false) :
    preLowerBodyWith extraAllocs a body = .ok body := by
  refine preLowerBodyWith_id extraAllocs a hp (fun b hb => ?_) hv
  have h1 := List.all_eq_true.mp hs b hb
  have h1' : (nonBoolAllocNames (extraAllocs ++ a.allocs)).contains b = Bool.true := by
    unfold nonBoolAllocNames at h1 ⊢
    simp only [List.filterMap_append, List.contains_append, h1, Bool.true_or]
  have h2 := ScaleArgs.boolTensorNames_not_mem_shadowed a extraAllocs h1'
  rw [boolTensorNamesOfStmts_of_noBoolAnnot body hnb, List.append_nil]
  exact h2

theorem preLowerBody_id (a : ScaleArgs) {body : List Statement}
    (hp : noPowStmts body = Bool.true)
    (hd : ∀ b ∈ arithIdxNamesStmts body,
      (a.boolTensorNames ++ ScalarRewrite.boolTensorNamesOfStmts body).contains b = Bool.false)
    (hv : VectorizedDesugar.hasVectorized body = Bool.false) :
    preLowerBody a body = .ok body :=
  preLowerBodyWith_id [] a hp hd hv

theorem preLowerBody_id_of_empty (a : ScaleArgs) {body : List Statement}
    (hp : noPowStmts body = Bool.true)
    (ha : arithIdxNamesStmts body = [])
    (hv : VectorizedDesugar.hasVectorized body = Bool.false) :
    preLowerBody a body = .ok body :=
  preLowerBody_id a hp (by simp [ha]) hv

theorem preLowerBody_id_of_no_bool {a : ScaleArgs} {body : List Statement}
    (hp : noPowStmts body = Bool.true)
    (ht : a.boolTensorNames = [])
    (hb : noBoolAnnotStmts body = Bool.true)
    (hv : VectorizedDesugar.hasVectorized body = Bool.false) :
    preLowerBody a body = .ok body :=
  preLowerBody_id a hp (by simp [ht, boolTensorNamesOfStmts_of_noBoolAnnot body hb]) hv

/-- UNSIGNED (#2804 P3 / P5(3A) / P4). Start function with optional extra non-bool allocations
and elected lane `ℓ`: applies `preLowerBodyWith` (`ScalarRewrite` + `VectorizedDesugar`) before
`ShuffleElect.generatedStartAt ℓ` (`WarpShuffle.generatedStart` + `ShuffleElect.lowerL ℓ`). -/
def generatedStartWithAt (ℓ : Nat) (extraAllocs : List Allocation) (a : ScaleArgs) (σ : DistState)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Except String Cursor := do
  let body' ← preLowerBodyWith extraAllocs a body
  ShuffleElect.generatedStartAt ℓ a σ body' signals floats

/-- UNSIGNED (#2804 P3 / P5(3A) / P4). Start function at elected lane `ℓ`. -/
def generatedStartAt (ℓ : Nat) (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor :=
  generatedStartWithAt ℓ [] a σ body signals floats

/-- UNSIGNED (#2804 P3 / P5(3A) / P4). Start function with optional extra non-bool allocations
at elected lane `0` (matching CUDA/DeepEP `DL-152`). -/
def generatedStartWith (extraAllocs : List Allocation) (a : ScaleArgs) (σ : DistState)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Except String Cursor :=
  generatedStartWithAt 0 extraAllocs a σ body signals floats

/-- UNSIGNED (#2804 P3 / P5(3A) / P4). Start function for `Nested.threadLaunchAt`: applies
`preLowerBody` (`ScalarRewrite` + `VectorizedDesugar`) before `ShuffleElect.generatedStartAt 0`. -/
def generatedStart (a : ScaleArgs) (σ : DistState) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Except String Cursor :=
  generatedStartWithAt 0 [] a σ body signals floats

theorem generatedStartWithAt_eq_elect {ℓ : Nat} {extraAllocs : List Allocation} {a : ScaleArgs}
    {σ : DistState} {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBodyWith extraAllocs a body = .ok body) :
    generatedStartWithAt ℓ extraAllocs a σ body signals floats =
      ShuffleElect.generatedStartAt ℓ a σ body signals floats := by
  simp only [generatedStartWithAt, hpre, bind, Except.bind]

theorem generatedStartWith_eq_elect {extraAllocs : List Allocation} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBodyWith extraAllocs a body = .ok body) :
    generatedStartWith extraAllocs a σ body signals floats =
      ShuffleElect.generatedStartAt 0 a σ body signals floats :=
  generatedStartWithAt_eq_elect hpre

theorem generatedStart_eq_elect {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBody a body = .ok body) :
    generatedStart a σ body signals floats =
      ShuffleElect.generatedStartAt 0 a σ body signals floats :=
  generatedStartWithAt_eq_elect hpre

theorem generatedStartWith_eq_warp {extraAllocs : List Allocation} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBodyWith extraAllocs a body = .ok body)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    generatedStartWith extraAllocs a σ body signals floats =
      WarpShuffle.generatedStart a σ body signals floats := by
  rw [generatedStartWith_eq_elect hpre, ShuffleElect.generatedStartAt_of_not_hasElect he]

theorem generatedStartWith_none {extraAllocs : List Allocation} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBodyWith extraAllocs a body = .ok body)
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    generatedStartWith extraAllocs a σ body signals floats =
      a.initialCursor σ body signals floats := by
  rw [generatedStartWith_eq_warp hpre he, WarpShuffle.generatedStart_none hr hw]

theorem generatedStart_eq_warp {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBody a body = .ok body)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    generatedStart a σ body signals floats = WarpShuffle.generatedStart a σ body signals floats :=
  generatedStartWith_eq_warp hpre he

theorem generatedStart_none {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (hpre : preLowerBody a body = .ok body)
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    generatedStart a σ body signals floats = a.initialCursor σ body signals floats :=
  generatedStartWith_none hpre hr hw he

/-- UNSIGNED (F15, #2804). The nested-site thread launch with the per-thread library: `T.fill`,
`T.clear` and the admitted `T.copy` pairs build the thread's share of the pinned partition
(DL-130, DL-134), also inside a branch the walk splices; other per-thread copies into shared or
global memory and fills of a fragment are refused by name (DL-131, DL-133). Each thread start
runs `Nested.generatedStart` (`ScalarRewrite` + `VectorizedDesugar` + `WarpShuffle.generatedStart`). -/
noncomputable def threadLaunchAt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLib env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

/-- UNSIGNED (F15, #2804). Each participating thread runs the loop-walk program `Unroll.program` (#2804 P5b) with its
per-thread library. -/
theorem threadLaunchAt_program {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (threadLaunchAt plan env σ threads body signals floats).program a.threadAgent =
      Unroll.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLib_program (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

/-- UNSIGNED (#2804 P5b). The bridge to the F15 definition: at a cursor with no loop hiding a
site (`Unroll.loopHides`), or whose local prefix hides no site, a participating thread has the segment and next event of
`Nested.program` with its per-thread library. -/
theorem threadLaunchAt_program_nested {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hp : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).segment
        (.ok p) = (program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).segment
        (.ok p) ∧
      ∀ τ, ((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).next
          (.ok p) τ = (program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).next
          (.ok p) τ := by
  rw [threadLaunchAt_program h]
  exact Unroll.program_eq_nested _ _ _ hp

/-- UNSIGNED (F15, #2804). A body unaffected by `preLowerBody` with no `T.thread_return()`, no
warp exchange site, and no `T.shuffle_elect` (#2804 P12 / F11 / P3 / P4 / P5(3A)) that passes
`uniformCheck` starts as `Scale.threadLaunchAt` does. -/
theorem threadLaunchAt_start {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : uniformCheck body = .ok ())
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0)
    (he : ShuffleElect.hasElectL body = Bool.false)
    (hpre : ∀ actor a, threads actor = some a → preLowerBody a body = .ok body) :
    (threadLaunchAt plan env σ threads body signals floats).start =
      (Scale.threadLaunchAt plan env σ threads body signals floats).start := by
  funext actor
  simp only [threadLaunchAt, Scale.threadLaunchAt, Scale.threadLaunch,
    ThreadReturn.uniformCheck_of_not_hasReturn hr, h]
  cases ht : threads actor with
  | none => rfl
  | some a =>
    simp only [Option.map_some]
    split
    · exact congrArg some (generatedStart_none (hpre actor a ht) hr hw he)
    · rfl

/-- UNSIGNED (#2804 P3 / P4 / P5(3A) / P12 / F11). A participating thread of a body passing
`ThreadReturn.uniformCheck` starts at `Nested.generatedStart` (`ScalarRewrite` +
`VectorizedDesugar` + `ShuffleElect.generatedStartAt 0`). -/
theorem threadLaunchAt_start_pre {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck body = .ok ()) :
    (threadLaunchAt plan env σ threads body signals floats).start a.threadAgent =
      some (generatedStart a σ body signals floats) := by
  simp [threadLaunchAt, h, hu]

/-- UNSIGNED (#2804 P4 / P12 / F11). With a body unaffected by `preLowerBody`, a participating
thread passing `ThreadReturn.uniformCheck` starts at `ShuffleElect.generatedStartAt 0`
(DL-152, DL-154, DL-158, DL-159). -/
theorem threadLaunchAt_start_elect {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck body = .ok ())
    (hpre : preLowerBody a body = .ok body) :
    (threadLaunchAt plan env σ threads body signals floats).start a.threadAgent =
      some (ShuffleElect.generatedStartAt 0 a σ body signals floats) := by
  rw [threadLaunchAt_start_pre h hu, generatedStart_eq_elect hpre]

/-- UNSIGNED (#2804 P12 / F11). With a warp exchange site or `T.thread_return()` and a body
unaffected by `preLowerBody` with no `T.shuffle_elect`, a participating thread starts at
`WarpShuffle.generatedStart` (DL-154, DL-158, DL-159). -/
theorem threadLaunchAt_start_warp {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck body = .ok ())
    (hpre : preLowerBody a body = .ok body)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    (threadLaunchAt plan env σ threads body signals floats).start a.threadAgent =
      some (WarpShuffle.generatedStart a σ body signals floats) := by
  rw [threadLaunchAt_start_pre h hu, generatedStart_eq_warp hpre he]

/-- UNSIGNED (F15 / F11, #2804). A body failing `ThreadReturn.uniformCheck` starts no participant
(DL-120, DL-154). -/
theorem threadLaunchAt_refused {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : ThreadReturn.uniformCheck body = .error e)
    (actor : Agent) :
    (threadLaunchAt plan env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp only [threadLaunchAt, h]

/-- UNSIGNED (F15, #2804). Footprint soundness of `Nested.threadLaunchAt` (DL-132). -/
theorem threadLaunchAt_sound {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).segment
      pc).FootprintSound := by
  rw [threadLaunchAt_program h]
  exact Unroll.program_sound_lib (contractsSoundAt_threadLibraryAt a.worker plan)
    (thread_allocsScoped _ _ _) a.signalRegion pc hs

/-- UNSIGNED (F15, #2804). The `footprints` field of `SoundLaunch` for `Nested.threadLaunchAt`,
at cursors whose names are scoped. -/
theorem threadLaunchAt_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLib_footprints (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

end Nested
end VeriTile.TileLang.Scale
