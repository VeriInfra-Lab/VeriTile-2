import VeriTile.TileLang.DSL.Alloc
import VeriTile.TileLang.DSL.Macro

/-! UNSIGNED (#2940 follow-ups: G1, G2, no-`alloc_var` shortcut, and TileLang-mode front end):
branch-arm plain-name binding checks shared by `Scale.scopedBody`, `Program.threadBody`,
`Nested.launchBody`, and `Exec.prepare` (`Program.execCta` / `Program.execGrid`).

With a runtime branch condition, the pinned TileLang/TileScale builders trace both arms
(`tilelang/language/v2/builder.py:365-455`, `:625-631`):
1. **Rebinding an outer or earlier-arm plain name (`armRebindRefusal`, G1):** an `if`/`else` arm
   may not assign a plain name (not a `T.alloc_var` cell) bound before the arm — including a plain
   name first bound in an earlier `if`/`else` arm (G1). A `T.alloc_var` cell store and a fresh
   name within one `if` (even in both arms) stay admitted.
2. **Reading a fresh arm name after the `if` (`armEscapeRefusal`, G2):** a plain name first bound
   inside an `if`/`else` arm (and not bound before the `if`) may not be read after the `if` before
   an outer unconditional overwrite (e.g. `if c: b = 2; y = b` or `if c: b = 2; b += 1` is refused,
   while `if c: b = 2; b = 3` overwrites `b` without reading it and stays admitted).
3. **Preservation witness (`noBranchPlainBinds`):** when no branch arm in `body` binds any plain
   non-allocation name, `checkArmBindings outer body = .ok ()` holds for every `outer`
   (`checkArmBindings_of_noBranchPlainBinds`). -/

namespace VeriTile.TileLang.Scale
open Lean (Name)
open private Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc

/-- #2940. The refusal of a branch-arm assignment to a plain name bound before the arm (including a
plain name first bound in an earlier branch arm, G1). -/
def armRebindRefusal : String := "branch arm rebinds an outer name"

/-- #2940 (G2). The refusal of reading a fresh plain name bound only inside a branch arm after the
branch finishes, before an outer overwrite. -/
def armEscapeRefusal : String := "branch arm name read after branch"

/-- The plain names a statement binds in its own scope. -/
def armOwnBinds : Statement → List Name
  | .assign (.variable n) _ | .update (.variable n) .. | .annotate n .. => [n]
  | .assign (.unpack ns) _ => ns
  | _ => []

private def isPlainAssignBind (cells : List Name) : Statement → List Name
  | .assign (.variable n) (.call c _) =>
    if Alloc.isAllocation c || cells.contains n then [] else [n]
  | .assign (.variable n) _ | .update (.variable n) .. =>
    if cells.contains n then [] else [n]
  | .assign (.unpack ns) _ => ns.filter (!cells.contains ·)
  | _ => []

mutual
/-- Plain (non-`T.alloc_var`-cell) names bound inside a branch arm at any depth (respecting loop
binder shadowing). Used for G1 (earlier-arm → later-arm rebind) and G2 (fresh arm escape). -/
def armBinds (cells : List Name) : Statement → List Name
  | .branch _ a b => armBindsList cells a ++ armBindsList cells b
  | .loop bs _ _ body => (armBindsList cells body).filter (!bs.contains ·)
  | .whileLoop _ body | .role _ body => armBindsList cells body
  | s => isPlainAssignBind cells s

def armBindsList (cells : List Name) : List Statement → List Name
  | [] => []
  | s :: ss =>
    let cells' := match s with | .assign (.variable n) (.call `T.alloc_var _) => n :: cells | _ => cells
    armBinds cells s ++ armBindsList cells' ss
end

private def armRebindLeaf (cells armOuter : List Name) : Statement → Option Name
  | .assign (.variable n) (.call c _) =>
    if Alloc.isAllocation c then none else [n].find? fun n => armOuter.contains n && !cells.contains n
  | .assign (.variable n) _ | .update (.variable n) .. =>
    [n].find? fun n => armOuter.contains n && !cells.contains n
  | .assign (.unpack ns) _ => ns.find? fun n => armOuter.contains n && !cells.contains n
  | _ => none

mutual
/-- #2940 (tier-A decision + G1). The first plain name, bound before an `if`/`else` arm (either in
an outer scope or in an earlier `if`/`else` arm) and not a `T.alloc_var` cell, that a branch arm
assigns at any depth. -/
def armRebind (cells armOuter bound : List Name) : Statement → Option Name
  | .branch _ a b => (armRebindList cells bound bound a).or (armRebindList cells bound bound b)
  | .loop bs _ _ body => armRebindList cells (armOuter.filter (!bs.contains ·)) (bs ++ bound) body
  | .whileLoop _ body | .role _ body => armRebindList cells armOuter bound body
  | s => armRebindLeaf cells armOuter s

def armRebindList (cells armOuter bound : List Name) : List Statement → Option Name
  | [] => none
  | s :: ss =>
    let cells' := match s with | .assign (.variable n) (.call `T.alloc_var _) => n :: cells | _ => cells
    let added := match s with
      | .branch _ a b => armBindsList cells a ++ armBindsList cells b
      | .whileLoop _ body | .role _ body => armBindsList cells body
      | _ => armOwnBinds s
    (armRebind cells armOuter bound s).or (armRebindList cells' armOuter (added ++ bound) ss)
end

/-- Tri-state outcome when scanning statements after a branch for a read of a fresh arm name `n`
before an unconditional outer overwrite. -/
private inductive ReadStatus where
  | none
  | read
  | overwritten
  deriving DecidableEq

mutual
private def readsBeforeOverwriteS (n : Name) : Statement → ReadStatus
  | .assign (.variable m) v =>
    if (Params.valueRefs v).contains n then .read
    else if m == n then .overwritten
    else .none
  | .assign (.unpack ns) v =>
    if (Params.valueRefs v).contains n then .read
    else if ns.contains n then .overwritten
    else .none
  | .update (.variable m) _ v =>
    if m == n || (Params.valueRefs v).contains n then .read else .none
  | .branch c a b =>
    if (Params.valueRefs c).contains n then .read
    else match readsBeforeOverwriteL n a, readsBeforeOverwriteL n b with
      | .read, _ | _, .read => .read
      | .overwritten, .overwritten => .overwritten
      | _, _ => .none
  | .loop bs _ args body =>
    if (Params.argumentsRefs args).contains n then .read
    else if bs.contains n then .none
    else match readsBeforeOverwriteL n body with
      | .read => .read
      | _ => .none
  | .whileLoop c body =>
    if (Params.valueRefs c).contains n then .read
    else match readsBeforeOverwriteL n body with
      | .read => .read
      | _ => .none
  | .role _ body =>
    match readsBeforeOverwriteL n body with
    | .read => .read
    | _ => .none
  | s => if (Macro.stmtRefs s).contains n then .read else .none

private def readsBeforeOverwriteL (n : Name) : List Statement → ReadStatus
  | [] => .none
  | s :: ss => match readsBeforeOverwriteS n s with
    | .read => .read
    | .overwritten => .overwritten
    | .none => readsBeforeOverwriteL n ss
end

mutual
/-- Fresh plain names bound in branch arms inside `s` (through nested `while` / `T.ws` role blocks)
that are not unconditionally overwritten before leaving `s`. -/
private def escapingArmBindsS (cells bound : List Name) : Statement → List Name
  | .branch _ a b =>
    (armBindsList cells a ++ armBindsList cells b).filter fun n =>
      !bound.contains n && !cells.contains n
  | .whileLoop _ body | .role _ body => escapingArmBindsL cells bound body
  | _ => []

private def escapingArmBindsL (cells bound : List Name) : List Statement → List Name
  | [] => []
  | s :: ss =>
    let cells' := match s with | .assign (.variable n) (.call `T.alloc_var _) => n :: cells | _ => cells
    let fromS := (escapingArmBindsS cells bound s).filter fun n =>
      readsBeforeOverwriteL n ss != ReadStatus.overwritten
    let added := match s with
      | .branch _ a b => armBindsList cells a ++ armBindsList cells b
      | .whileLoop _ body | .role _ body => armBindsList cells body
      | _ => armOwnBinds s
    fromS ++ escapingArmBindsL cells' (added ++ bound) ss
end

mutual
/-- #2940 (G2). The first fresh plain name bound inside a branch arm (not bound before the branch
and not a `T.alloc_var` cell) that is read in the enclosing scope after the branch (including
escaping through a `while` or `T.ws` role body) before any unconditional outer overwrite. -/
def armEscape (cells bound : List Name) : Statement → Option Name
  | .branch _ a b => (armEscapeList cells bound a).or (armEscapeList cells bound b)
  | .loop bs _ _ body => armEscapeList cells (bs ++ bound) body
  | .whileLoop _ body | .role _ body => armEscapeList cells bound body
  | _ => none

def armEscapeList (cells bound : List Name) : List Statement → Option Name
  | [] => none
  | s :: ss =>
    let cells' := match s with | .assign (.variable n) (.call `T.alloc_var _) => n :: cells | _ => cells
    let inner := armEscape cells bound s
    let escape := match s with
      | .branch _ a b =>
        let fresh := (armBindsList cells a ++ armBindsList cells b).filter fun n =>
          !bound.contains n && !cells.contains n
        fresh.find? fun n => readsBeforeOverwriteL n ss == ReadStatus.read
      | .whileLoop _ body | .role _ body =>
        let fresh := escapingArmBindsL cells bound body
        fresh.find? fun n => readsBeforeOverwriteL n ss == ReadStatus.read
      | _ => none
    let added := match s with
      | .branch _ a b => armBindsList cells a ++ armBindsList cells b
      | .whileLoop _ body | .role _ body => armBindsList cells body
      | _ => armOwnBinds s
    inner.or (escape.or (armEscapeList cells' (added ++ bound) ss))
end

/-- Unified #2940 check (outer/earlier-arm rebind G1 + fresh arm-name read-after-branch G2). -/
def checkArmBindings (outer : List Name) (body : List Statement) : Except String Unit := do
  if let some n := armRebindList [] [] outer body then throw s!"{armRebindRefusal}: {n}"
  if let some n := armEscapeList [] outer body then throw s!"{armEscapeRefusal}: {n}"
  return ()

private def noPlainLeaf : Statement → Bool
  | .assign (.variable _) (.call c _) => Alloc.isAllocation c
  | .assign (.variable _) _ | .update (.variable _) .. | .assign (.unpack (_ :: _)) _ => Bool.false
  | _ => Bool.true

mutual
/-- True when no statement inside `s` (at any depth inside a branch) binds a plain non-allocation
variable. Used in `Nested.preserved` to discharge `checkArmBindings outer body = .ok ()`
uniformly for every `outer`. -/
def noPlainBindS : Statement → Bool
  | .branch _ a b => noPlainBindL a && noPlainBindL b
  | .loop _ _ _ body | .whileLoop _ body | .role _ body => noPlainBindL body
  | s => noPlainLeaf s

def noPlainBindL : List Statement → Bool
  | [] => Bool.true
  | s :: ss => noPlainBindS s && noPlainBindL ss
end

mutual
/-- True when every branch arm in `s` binds no plain non-allocation variable. -/
def noBranchPlainBindsS : Statement → Bool
  | .branch _ a b => noPlainBindL a && noPlainBindL b
  | .loop _ _ _ body | .whileLoop _ body | .role _ body => noBranchPlainBindsL body
  | _ => Bool.true

def noBranchPlainBindsL : List Statement → Bool
  | [] => Bool.true
  | s :: ss => noBranchPlainBindsS s && noBranchPlainBindsL ss
end

private theorem isPlainAssignBind_of_noPlainLeaf (cells : List Name) (s : Statement)
    (h : noPlainLeaf s = Bool.true) : isPlainAssignBind cells s = [] := by
  unfold isPlainAssignBind
  split
  · rename_i n c args
    simp only [noPlainLeaf] at h
    simp [h]
  · simp [noPlainLeaf] at h
  · simp [noPlainLeaf] at h
  · rename_i ns v
    cases ns with
    | nil => rfl
    | cons _ _ => simp [noPlainLeaf] at h
  · rfl

private theorem armRebindLeaf_of_noPlainLeaf (cells armOuter : List Name) (s : Statement)
    (h : noPlainLeaf s = Bool.true) : armRebindLeaf cells armOuter s = none := by
  unfold armRebindLeaf
  split
  · rename_i n c args
    simp only [noPlainLeaf] at h
    simp [h]
  · simp [noPlainLeaf] at h
  · simp [noPlainLeaf] at h
  · rename_i ns v
    cases ns with
    | nil => rfl
    | cons _ _ => simp [noPlainLeaf] at h
  · rfl

private theorem armRebindLeaf_nil (cells : List Name) (s : Statement) :
    armRebindLeaf cells [] s = none := by
  unfold armRebindLeaf
  split
  · rename_i n c args
    by_cases hc : Alloc.isAllocation c <;> simp [hc]
  · simp
  · simp
  · rename_i ns v
    induction ns with
    | nil => rfl
    | cons _ _ _ => simp
  · rfl

mutual
theorem armBinds_of_noPlainBindS (cells : List Name) :
    (s : Statement) → noPlainBindS s = Bool.true → armBinds cells s = []
  | .branch _ a b, h => by
    simp only [noPlainBindS, Bool.and_eq_true] at h
    simp [armBinds, armBindsList_of_noPlainBindL cells a h.1, armBindsList_of_noPlainBindL cells b h.2]
  | .loop _ _ _ body, h => by
    simp only [noPlainBindS] at h
    simp [armBinds, armBindsList_of_noPlainBindL cells body h]
  | .whileLoop _ body, h => by
    simp only [noPlainBindS] at h
    simp [armBinds, armBindsList_of_noPlainBindL cells body h]
  | .role _ body, h => by
    simp only [noPlainBindS] at h
    simp [armBinds, armBindsList_of_noPlainBindL cells body h]
  | .assign dst val, h => isPlainAssignBind_of_noPlainLeaf cells (.assign dst val) h
  | .update dst op val, h => isPlainAssignBind_of_noPlainLeaf cells (.update dst op val) h
  | .annotate .., _ | .invoke .., _ | .ret _, _ | .kernel .., _
  | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

theorem armBindsList_of_noPlainBindL (cells : List Name) :
    (ss : List Statement) → noPlainBindL ss = Bool.true → armBindsList cells ss = []
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noPlainBindL, Bool.and_eq_true] at h
    simp only [armBindsList, armBinds_of_noPlainBindS cells s h.1,
      armBindsList_of_noPlainBindL _ ss h.2, List.nil_append]
end

mutual
theorem armRebind_of_noPlainBindS (cells armOuter bound : List Name) :
    (s : Statement) → noPlainBindS s = Bool.true → armRebind cells armOuter bound s = none
  | .branch _ a b, h => by
    simp only [noPlainBindS, Bool.and_eq_true] at h
    simp [armRebind, armRebindList_of_noPlainBindL cells bound bound a h.1,
      armRebindList_of_noPlainBindL cells bound bound b h.2]
  | .loop bs _ _ body, h => by
    simp only [noPlainBindS] at h
    exact armRebindList_of_noPlainBindL cells (armOuter.filter (!bs.contains ·)) (bs ++ bound) body h
  | .whileLoop _ body, h => by
    simp only [noPlainBindS] at h
    exact armRebindList_of_noPlainBindL cells armOuter bound body h
  | .role _ body, h => by
    simp only [noPlainBindS] at h
    exact armRebindList_of_noPlainBindL cells armOuter bound body h
  | .assign dst val, h => armRebindLeaf_of_noPlainLeaf cells armOuter (.assign dst val) h
  | .update dst op val, h => armRebindLeaf_of_noPlainLeaf cells armOuter (.update dst op val) h
  | .annotate .., _ | .invoke .., _ | .ret _, _ | .kernel .., _
  | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

theorem armRebindList_of_noPlainBindL (cells armOuter bound : List Name) :
    (ss : List Statement) → noPlainBindL ss = Bool.true → armRebindList cells armOuter bound ss = none
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noPlainBindL, Bool.and_eq_true] at h
    simp only [armRebindList, armRebind_of_noPlainBindS cells armOuter bound s h.1,
      armRebindList_of_noPlainBindL _ armOuter _ ss h.2, Option.or_self]
end

mutual
theorem armRebind_of_noBranchPlainBindsS (cells bound : List Name) :
    (s : Statement) → noBranchPlainBindsS s = Bool.true → armRebind cells [] bound s = none
  | .branch _ a b, h => by
    simp only [noBranchPlainBindsS, Bool.and_eq_true] at h
    simp [armRebind, armRebindList_of_noPlainBindL cells bound bound a h.1,
      armRebindList_of_noPlainBindL cells bound bound b h.2]
  | .loop bs _ _ body, h => by
    simp only [noBranchPlainBindsS] at h
    simpa [armRebind] using armRebindList_of_noBranchPlainBindsL cells (bs ++ bound) body h
  | .whileLoop _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact armRebindList_of_noBranchPlainBindsL cells bound body h
  | .role _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact armRebindList_of_noBranchPlainBindsL cells bound body h
  | .assign dst val, _ => armRebindLeaf_nil cells (.assign dst val)
  | .update dst op val, _ => armRebindLeaf_nil cells (.update dst op val)
  | .annotate .., _ | .invoke .., _ | .ret _, _ | .kernel .., _
  | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

theorem armRebindList_of_noBranchPlainBindsL (cells bound : List Name) :
    (ss : List Statement) → noBranchPlainBindsL ss = Bool.true → armRebindList cells [] bound ss = none
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noBranchPlainBindsL, Bool.and_eq_true] at h
    simp only [armRebindList, armRebind_of_noBranchPlainBindsS cells bound s h.1,
      armRebindList_of_noBranchPlainBindsL _ _ ss h.2, Option.or_self]
end

mutual
private theorem escapingArmBindsS_of_noPlainBindS (cells bound : List Name) :
    (s : Statement) → noPlainBindS s = Bool.true → escapingArmBindsS cells bound s = []
  | .branch _ a b, h => by
    simp only [noPlainBindS, Bool.and_eq_true] at h
    simp [escapingArmBindsS, armBindsList_of_noPlainBindL cells a h.1,
      armBindsList_of_noPlainBindL cells b h.2]
  | .whileLoop _ body, h => by
    simp only [noPlainBindS] at h
    exact escapingArmBindsL_of_noPlainBindL cells bound body h
  | .role _ body, h => by
    simp only [noPlainBindS] at h
    exact escapingArmBindsL_of_noPlainBindL cells bound body h
  | .loop .., _ | .assign .., _ | .update .., _ | .annotate .., _ | .invoke .., _ | .ret _, _
  | .kernel .., _ | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem escapingArmBindsL_of_noPlainBindL (cells bound : List Name) :
    (ss : List Statement) → noPlainBindL ss = Bool.true → escapingArmBindsL cells bound ss = []
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noPlainBindL, Bool.and_eq_true] at h
    simp only [escapingArmBindsL, escapingArmBindsS_of_noPlainBindS cells bound s h.1,
      List.filter_nil, List.nil_append, escapingArmBindsL_of_noPlainBindL _ _ ss h.2]
end

mutual
private theorem escapingArmBindsS_of_noBranchPlainBindsS (cells bound : List Name) :
    (s : Statement) → noBranchPlainBindsS s = Bool.true → escapingArmBindsS cells bound s = []
  | .branch _ a b, h => by
    simp only [noBranchPlainBindsS, Bool.and_eq_true] at h
    simp [escapingArmBindsS, armBindsList_of_noPlainBindL cells a h.1,
      armBindsList_of_noPlainBindL cells b h.2]
  | .whileLoop _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact escapingArmBindsL_of_noBranchPlainBindsL cells bound body h
  | .role _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact escapingArmBindsL_of_noBranchPlainBindsL cells bound body h
  | .loop .., _ | .assign .., _ | .update .., _ | .annotate .., _ | .invoke .., _ | .ret _, _
  | .kernel .., _ | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem escapingArmBindsL_of_noBranchPlainBindsL (cells bound : List Name) :
    (ss : List Statement) → noBranchPlainBindsL ss = Bool.true → escapingArmBindsL cells bound ss = []
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noBranchPlainBindsL, Bool.and_eq_true] at h
    simp only [escapingArmBindsL, escapingArmBindsS_of_noBranchPlainBindsS cells bound s h.1,
      List.filter_nil, List.nil_append, escapingArmBindsL_of_noBranchPlainBindsL _ _ ss h.2]
end

mutual
theorem armEscape_of_noPlainBindS (cells bound : List Name) :
    (s : Statement) → noPlainBindS s = Bool.true → armEscape cells bound s = none
  | .branch _ a b, h => by
    simp only [noPlainBindS, Bool.and_eq_true] at h
    simp [armEscape, armEscapeList_of_noPlainBindL cells bound a h.1,
      armEscapeList_of_noPlainBindL cells bound b h.2]
  | .loop bs _ _ body, h => by
    simp only [noPlainBindS] at h
    exact armEscapeList_of_noPlainBindL cells (bs ++ bound) body h
  | .whileLoop _ body, h => by
    simp only [noPlainBindS] at h
    exact armEscapeList_of_noPlainBindL cells bound body h
  | .role _ body, h => by
    simp only [noPlainBindS] at h
    exact armEscapeList_of_noPlainBindL cells bound body h
  | .assign .., _ | .update .., _ | .annotate .., _ | .invoke .., _ | .ret _, _ | .kernel .., _
  | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

theorem armEscapeList_of_noPlainBindL (cells bound : List Name) :
    (ss : List Statement) → noPlainBindL ss = Bool.true → armEscapeList cells bound ss = none
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noPlainBindL, Bool.and_eq_true] at h
    have hinner := armEscape_of_noPlainBindS cells bound s h.1
    cases s with
    | branch c a b =>
      simp only [noPlainBindS, Bool.and_eq_true] at h
      have ha := armBindsList_of_noPlainBindL cells a h.1.1
      have hb := armBindsList_of_noPlainBindL cells b h.1.2
      simp only [armEscapeList, hinner, ha, hb, List.nil_append, List.filter_nil, List.find?_nil,
        Option.none_or]
      exact armEscapeList_of_noPlainBindL cells bound ss h.2
    | whileLoop c body =>
      simp only [noPlainBindS] at h
      have he := escapingArmBindsL_of_noPlainBindL cells bound body h.1
      simp only [armEscapeList, hinner, he, List.find?_nil, Option.none_or]
      exact armEscapeList_of_noPlainBindL _ _ ss h.2
    | role r body =>
      simp only [noPlainBindS] at h
      have he := escapingArmBindsL_of_noPlainBindL cells bound body h.1
      simp only [armEscapeList, hinner, he, List.find?_nil, Option.none_or]
      exact armEscapeList_of_noPlainBindL _ _ ss h.2
    | _ =>
      simp only [armEscapeList, hinner, Option.none_or]
      exact armEscapeList_of_noPlainBindL _ _ ss h.2
end

mutual
theorem armEscape_of_noBranchPlainBindsS (cells bound : List Name) :
    (s : Statement) → noBranchPlainBindsS s = Bool.true → armEscape cells bound s = none
  | .branch _ a b, h => by
    simp only [noBranchPlainBindsS, Bool.and_eq_true] at h
    simp [armEscape, armEscapeList_of_noPlainBindL cells bound a h.1,
      armEscapeList_of_noPlainBindL cells bound b h.2]
  | .loop bs _ _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact armEscapeList_of_noBranchPlainBindsL cells (bs ++ bound) body h
  | .whileLoop _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact armEscapeList_of_noBranchPlainBindsL cells bound body h
  | .role _ body, h => by
    simp only [noBranchPlainBindsS] at h
    exact armEscapeList_of_noBranchPlainBindsL cells bound body h
  | .assign .., _ | .update .., _ | .annotate .., _ | .invoke .., _ | .ret _, _ | .kernel .., _
  | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => rfl

theorem armEscapeList_of_noBranchPlainBindsL (cells bound : List Name) :
    (ss : List Statement) → noBranchPlainBindsL ss = Bool.true → armEscapeList cells bound ss = none
  | [], _ => rfl
  | s :: ss, h => by
    simp only [noBranchPlainBindsL, Bool.and_eq_true] at h
    have hinner := armEscape_of_noBranchPlainBindsS cells bound s h.1
    cases s with
    | branch c a b =>
      simp only [noBranchPlainBindsS, Bool.and_eq_true] at h
      have ha := armBindsList_of_noPlainBindL cells a h.1.1
      have hb := armBindsList_of_noPlainBindL cells b h.1.2
      simp only [armEscapeList, hinner, ha, hb, List.nil_append, List.filter_nil, List.find?_nil,
        Option.none_or]
      exact armEscapeList_of_noBranchPlainBindsL cells bound ss h.2
    | whileLoop c body =>
      simp only [noBranchPlainBindsS] at h
      have he := escapingArmBindsL_of_noBranchPlainBindsL cells bound body h.1
      simp only [armEscapeList, hinner, he, List.find?_nil, Option.none_or]
      exact armEscapeList_of_noBranchPlainBindsL _ _ ss h.2
    | role r body =>
      simp only [noBranchPlainBindsS] at h
      have he := escapingArmBindsL_of_noBranchPlainBindsL cells bound body h.1
      simp only [armEscapeList, hinner, he, List.find?_nil, Option.none_or]
      exact armEscapeList_of_noBranchPlainBindsL _ _ ss h.2
    | _ =>
      simp only [armEscapeList, hinner, Option.none_or]
      exact armEscapeList_of_noBranchPlainBindsL _ _ ss h.2
end

/-- Preservation helper: when no branch arm in `body` binds a plain non-allocation variable,
`checkArmBindings outer body = .ok ()` holds for every `outer`. -/
theorem checkArmBindings_of_noBranchPlainBinds (outer : List Name) {body : List Statement}
    (h : noBranchPlainBindsL body = Bool.true) :
    checkArmBindings outer body = .ok () := by
  simp [checkArmBindings, armRebindList_of_noBranchPlainBindsL [] outer body h,
    armEscapeList_of_noBranchPlainBindsL [] outer body h, Bind.bind, Except.bind, Pure.pure,
    Except.pure]

end VeriTile.TileLang.Scale
