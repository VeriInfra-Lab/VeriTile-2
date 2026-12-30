import VeriTile.TileLang.Scale.Cursor

/-! UNSIGNED (#2657). Lexically scoped scalar allocations for thread execution.
The ordinary allocation pass remains the entry for programs without scalar cells. -/

namespace VeriTile.TileLang
open Lean VeriTile.Dist
open private Alloc.isAllocation Alloc.mentionsAllocation from VeriTile.TileLang.DSL.Alloc

namespace Scale

structure ThreadBody where
  allocs : List Allocation
  code : List Statement
  deriving Repr, BEq

private def zero : List Index := [.atIndex (.integer 0)]

mutual
/-- Kernel-reducible structural equality on `Value` (`#3020`; the derived `BEq Value` is `partial`). -/
private def valueEq : Value → Value → Bool
  | .ident a, .ident b => a == b
  | .integer a, .integer b => a == b
  | .decimal a, .decimal b => a == b
  | .string a, .string b => a == b
  | .boolean a, .boolean b => a == b
  | .tuple xs, .tuple ys => valueListEq xs ys
  | .list xs, .list ys => valueListEq xs ys
  | .index b1 c1, .index b2 c2 => b1 == b2 && indexListEq c1 c2
  | .neg x, .neg y => valueEq x y
  | .not x, .not y => valueEq x y
  | .binary o1 x1 y1, .binary o2 x2 y2 => o1 == o2 && valueEq x1 x2 && valueEq y1 y2
  | .conditional a1 b1 c1, .conditional a2 b2 c2 =>
    valueEq a1 a2 && valueEq b1 b2 && valueEq c1 c2
  | .call c1 a1, .call c2 a2 => c1 == c2 && argListEq a1 a2
  | .layout s1 cs1 m1, .layout s2 cs2 m2 => valueEq s1 s2 && cs1 == cs2 && valueEq m1 m2
  | .layoutMap b1 l1, .layoutMap b2 l2 => b1 == b2 && valueEq l1 l2
  | _, _ => Bool.false

private def valueListEq : List Value → List Value → Bool
  | [], [] => Bool.true
  | x :: xs, y :: ys => valueEq x y && valueListEq xs ys
  | _, _ => Bool.false

private def argListEq : List Argument → List Argument → Bool
  | [], [] => Bool.true
  | .pos x :: xs, .pos y :: ys => valueEq x y && argListEq xs ys
  | .keyword k1 x :: xs, .keyword k2 y :: ys => k1 == k2 && valueEq x y && argListEq xs ys
  | _, _ => Bool.false

private def indexListEq : List Index → List Index → Bool
  | [], [] => Bool.true
  | .atIndex x :: xs, .atIndex y :: ys => valueEq x y && indexListEq xs ys
  | .slice a1 b1 :: xs, .slice a2 b2 :: ys =>
    (match a1, a2 with | none, none => Bool.true | some x, some y => valueEq x y | _, _ => Bool.false) &&
    (match b1, b2 with | none, none => Bool.true | some x, some y => valueEq x y | _, _ => Bool.false) &&
    indexListEq xs ys
  | _, _ => Bool.false
end

/-- Kernel-reducible structural equality on `AllocForm` (`#3020`). -/
def allocFormEq : AllocForm → AllocForm → Bool
  | .shared s1 d1, .shared s2 d2 => valueEq s1 s2 && valueEq d1 d2
  | .fragment s1 d1, .fragment s2 d2 => valueEq s1 s2 && valueEq d1 d2
  | .local s1 d1, .local s2 d2 => valueEq s1 s2 && valueEq d1 d2
  | .var d1 i1, .var d2 i2 =>
    valueEq d1 d2 && match i1, i2 with
      | none, none => Bool.true
      | some v1, some v2 => valueEq v1 v2
      | _, _ => Bool.false
  | .barrier c1, .barrier c2 => valueEq c1 c2
  | .reducer s1 d1 o1 r1, .reducer s2 d2 o2 r2 =>
    valueEq s1 s2 && valueEq d1 d2 && o1 == o2 && r1 == r2
  | _, _ => Bool.false

/-- Kernel-reducible structural equality on `Allocation` (`#3020`). -/
def allocEq (a b : Allocation) : Bool :=
  a.name == b.name && allocFormEq a.form b.form

/-- Kernel-reducible structural equality on `List Allocation` (`#3020`). -/
def allocListEq : List Allocation → List Allocation → Bool
  | [], [] => Bool.true
  | a :: as, b :: bs => allocEq a b && allocListEq as bs
  | _, _ => Bool.false

private theorem binary_beq_iff (a b : Binary) : (a == b) = Bool.true ↔ a = b := by
  cases a <;> cases b <;> constructor <;> intro h <;> first | rfl | cases h

mutual
private theorem valueEq_iff : ∀ a b : Value, valueEq a b = Bool.true ↔ a = b
  | .ident a, b => by cases b <;> simp [valueEq]
  | .integer a, b => by cases b <;> simp [valueEq]
  | .decimal a, b => by cases b <;> simp [valueEq]
  | .string a, b => by cases b <;> simp [valueEq]
  | .boolean a, b => by cases b <;> simp [valueEq]
  | .tuple xs, b => by
    cases b with
    | tuple ys => simp [valueEq, valueListEq_iff xs ys]
    | _ => simp [valueEq]
  | .list xs, b => by
    cases b with
    | list ys => simp [valueEq, valueListEq_iff xs ys]
    | _ => simp [valueEq]
  | .index b1 c1, b => by
    cases b with
    | index b2 c2 => simp [valueEq, indexListEq_iff c1 c2]
    | _ => simp [valueEq]
  | .neg x, b => by
    cases b with
    | neg y => simp [valueEq, valueEq_iff x y]
    | _ => simp [valueEq]
  | .not x, b => by
    cases b with
    | «not» y => simp [valueEq, valueEq_iff x y]
    | _ => simp [valueEq]
  | .binary o1 x1 y1, b => by
    cases b with
    | binary o2 x2 y2 =>
      simp [valueEq, binary_beq_iff o1 o2, valueEq_iff x1 x2, valueEq_iff y1 y2, and_assoc]
    | _ => simp [valueEq]
  | .conditional a1 b1 c1, b => by
    cases b with
    | conditional a2 b2 c2 =>
      simp [valueEq, valueEq_iff a1 a2, valueEq_iff b1 b2, valueEq_iff c1 c2, and_assoc]
    | _ => simp [valueEq]
  | .call c1 a1, b => by
    cases b with
    | call c2 a2 => simp [valueEq, argListEq_iff a1 a2]
    | _ => simp [valueEq]
  | .layout s1 cs1 m1, b => by
    cases b with
    | layout s2 cs2 m2 => simp [valueEq, valueEq_iff s1 s2, valueEq_iff m1 m2, and_assoc]
    | _ => simp [valueEq]
  | .layoutMap b1 l1, b => by
    cases b with
    | layoutMap b2 l2 => simp [valueEq, valueEq_iff l1 l2]
    | _ => simp [valueEq]

private theorem valueListEq_iff : ∀ xs ys : List Value, valueListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [valueListEq]
  | x :: xs, y :: ys => by simp [valueListEq, valueEq_iff x y, valueListEq_iff xs ys]
  | [], _ :: _ | _ :: _, [] => by simp [valueListEq]

private theorem argListEq_iff : ∀ xs ys : List Argument, argListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [argListEq]
  | .pos x :: xs, .pos y :: ys => by simp [argListEq, valueEq_iff x y, argListEq_iff xs ys]
  | .keyword k1 x :: xs, .keyword k2 y :: ys => by
    simp [argListEq, valueEq_iff x y, argListEq_iff xs ys, and_assoc]
  | .pos _ :: _, .keyword _ _ :: _ | .keyword _ _ :: _, .pos _ :: _
  | [], _ :: _ | _ :: _, [] => by simp [argListEq]

private theorem indexListEq_iff : ∀ xs ys : List Index, indexListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [indexListEq]
  | .atIndex x :: xs, .atIndex y :: ys => by simp [indexListEq, valueEq_iff x y, indexListEq_iff xs ys]
  | .slice a1 b1 :: xs, .slice a2 b2 :: ys => by
    cases a1 with
    | none =>
      cases a2 with
      | none =>
        cases b1 with
        | none => cases b2 <;> simp [indexListEq, indexListEq_iff xs ys]
        | some u1 =>
          cases b2 with
          | none => simp [indexListEq]
          | some u2 => simp [indexListEq, valueEq_iff u1 u2, indexListEq_iff xs ys]
      | some _ => cases b1 <;> cases b2 <;> simp [indexListEq]
    | some v1 =>
      cases a2 with
      | none => cases b1 <;> cases b2 <;> simp [indexListEq]
      | some v2 =>
        cases b1 with
        | none =>
          cases b2 with
          | none => simp [indexListEq, valueEq_iff v1 v2, indexListEq_iff xs ys]
          | some _ => simp [indexListEq]
        | some u1 =>
          cases b2 with
          | none => simp [indexListEq]
          | some u2 => simp [indexListEq, valueEq_iff v1 v2, valueEq_iff u1 u2, indexListEq_iff xs ys, and_assoc]
  | .atIndex _ :: _, .slice _ _ :: _ | .slice _ _ :: _, .atIndex _ :: _
  | [], _ :: _ | _ :: _, [] => by simp [indexListEq]
end

/-- `allocFormEq` is exact structural equality on `AllocForm` (`#3020`). -/
theorem allocFormEq_iff (a b : AllocForm) : allocFormEq a b = Bool.true ↔ a = b := by
  cases a <;> cases b <;> simp [allocFormEq, valueEq_iff, and_assoc]
  rename_i d1 i1 d2 i2
  cases i1 <;> cases i2 <;> simp [valueEq_iff]

/-- `allocEq` is exact structural equality on `Allocation` (`#3020`). -/
theorem allocEq_iff (a b : Allocation) : allocEq a b = Bool.true ↔ a = b := by
  cases a; cases b
  simp [allocEq, allocFormEq_iff]

/-- `allocListEq` is exact structural equality on `List Allocation` (`#3020`). -/
theorem allocListEq_iff : ∀ xs ys : List Allocation, allocListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [allocListEq]
  | x :: xs, y :: ys => by simp [allocListEq, allocEq_iff x y, allocListEq_iff xs ys]
  | [], _ :: _ | _ :: _, [] => by simp [allocListEq]

/-- The same cell backs a read, assignment and augmented assignment. A bare
scalar cannot also be a tensor, callee, binder or unpacking destination. -/
private def rewriteLeaf (σ : Bindings) (s : Statement) : Except String Statement := do
  let uses := match s with
    | .assign (.variable _) v | .update (.variable _) _ v => Params.valueNames v
    | _ => Params.statementNames s
  if uses.any (fun n => (σ.lookup n).isSome) then throw "scalar used as a tensor or callee"
  let s := match s with
    | .assign (.variable n) v =>
      if (σ.lookup n).isSome then .assign (.index n zero) v else s
    | .update (.variable n) op v =>
      if (σ.lookup n).isSome then .update (.index n zero) op v else s
    | _ => s
  if (Macro.rebinds s).any (fun n => (σ.lookup n).isSome) then throw "scalar used as a binder"
  return Params.statement σ s

/-- #2804 P1 (K25 DD:382 `"int64"`, K28 DC:206/DC:332 `"float32"`). The pinned `alloc_var` takes
any dtype string and makes a one-element `local.var` buffer of it (TileScale `9ba8a605`
`allocate.py:94`, `:142`); the model knows the dtypes of `Params.dtypeNamed`. -/
private def isScalarVar : AllocForm → Bool
  | .var d _ => (Params.dtypeOf d).toOption.isSome
  | _ => Bool.false

/-- #2804 F14. The refusal of a scalar read on a path with no store since its declaration. -/
def scalarReadBeforeStore : String := "scalar read before its first store"

/-- #2804 F14. A closed initializer, folded as CPython folds it before the pinned
`alloc_var` sees it (`2 ** 25` at K27 DC:51), so `Expr.eval` never meets `**`.
shortcut: non-negative int32 only; widen when a source needs a negative constant. -/
def staticInit (i : Value) : Except String Value := do
  let .int c ← Params.evalStatic i | throw "expected an integer scalar initializer"
  unless 0 ≤ c && c < 2^31 do throw "scalar initializer outside non-negative int32"
  return .integer c.toNat

/-- #2804 F14. The folded initializer evaluates, in every frame, to the integer that CPython
gives the source expression. -/
theorem staticInit_eval {i v : Value} (h : staticInit i = .ok v) (f : Expr.Frame) :
    ∃ c, Params.evalStatic i = .ok (.int c) ∧ Expr.eval f v = .ok (.integer c) := by
  unfold staticInit at h
  cases he : Params.evalStatic i with
  | error e => simp [he] at h; cases h
  | ok r =>
    cases r with
    | bool b => simp [he] at h; cases h
    | int c =>
      simp only [he, bind, Except.bind] at h
      split at h
      · rename_i hc
        simp only [pure, Except.pure] at h
        cases h
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hc
        refine ⟨c, rfl, ?_⟩
        have hn : c < 2147483648 := by omega
        simp [Expr.eval, Int.toNat_of_nonneg hc.1, if_pos hn, pure, Except.pure]
        rfl
      · cases h

/-- The names an arm allocates at its top level. -/
private def armDecls (arm : List Statement) : List Name := arm.filterMap fun
  | .assign (.variable n) (.call c _) => if Alloc.isAllocation c then some n else none
  | _ => none

/-- #2804 F17. The name a statement declares as a `T.alloc_var` int32 scalar. -/
private def scalarDecl (mode : Mode) : Statement → Option Name
  | .assign (.variable n) (.call c args) =>
    if Alloc.isAllocation c && (Alloc.form mode c args).toOption.any isScalarVar then some n else none
  | _ => none

mutual
/-- #2804 F17 (K22 `expert_idx` DL:98/DL:132, `sum` DL:104/DL:148). The names a statement
mentions, less a scalar's mentions in the arm or loop body that declares it, from its
declaration on. The pin (TVM `23bce012`) parses each `if` arm, each `for` body and each
`while` under its own variable frame and pops it on exit (`parser.py:215`, `:233`, `:521–531`),
so such a name is unbound outside that body and a later declaration of it is a new binding. -/
private def openRefs (mode : Mode) : Statement → List Name
  | .branch c a b => Macro.stmtRefs (.branch c [] []) ++ openRefsList mode a ++ openRefsList mode b
  -- #2804 P1 (K28 DC:276 `for token_idx` beside the sender's scalar `token_idx`): the binders
  -- are bound in the loop's own frame too (`tir/parser.py:215`).
  | .loop bs it args body => (Macro.stmtRefs (.loop [] it args []) ++ openRefsList mode body).filter (!bs.contains ·)
  | .whileLoop c body => Macro.stmtRefs (.whileLoop c []) ++ openRefsList mode body
  | s => Macro.stmtRefs s
private def openRefsList (mode : Mode) : List Statement → List Name
  | [] => []
  | s :: ss => match scalarDecl mode s with
    | some n => (Macro.stmtRefs s ++ openRefsList mode ss).filter (· != n)
    | none => openRefs mode s ++ openRefsList mode ss
end

/-- #2940. The refusal of a branch-arm assignment to a plain name bound before the arm. -/
def armRebindRefusal : String := "branch arm rebinds an outer name"

/-- The plain names a statement binds in its own scope. -/
private def ownBinds : Statement → List Name
  | .assign (.variable n) _ | .update (.variable n) .. | .annotate n .. => [n]
  | .assign (.unpack ns) _ => ns
  | _ => []

mutual
/-- #2940 (tier-A decision). The first plain name, bound before an `if`/`else` arm and not a
`T.alloc_var` cell, that the arm assigns at any depth. With a runtime condition the TileLang
pins trace both arms: an int rebind keeps the last traced arm's value, and a `PrimExpr` rebind
read after the `if` is refused (TileScale `9ba8a605` `tilelang/language/v2/builder.py:365-455`,
`:625-631`), while the model keeps the taken arm's value. A cell store survives the arm at the
pin, as in the model. `armOuter` holds the names bound outside the innermost arm, `bound` the
names bound so far; allocations are left to `lower`. `T.if_then_else` is a value, not an arm. -/
private def armRebind (cells armOuter bound : List Name) : Statement → Option Name
  | .branch _ a b => (armRebindList cells bound bound a).or (armRebindList cells bound bound b)
  | .loop bs _ _ body => armRebindList cells (armOuter.filter (!bs.contains ·)) (bs ++ bound) body
  | .whileLoop _ body | .role _ body => armRebindList cells armOuter bound body
  | .assign (.variable n) (.call c _) =>
    if Alloc.isAllocation c then none else [n].find? fun n => armOuter.contains n && !cells.contains n
  | .assign (.variable n) _ | .update (.variable n) .. =>
    [n].find? fun n => armOuter.contains n && !cells.contains n
  | .assign (.unpack ns) _ => ns.find? fun n => armOuter.contains n && !cells.contains n
  | _ => none
private def armRebindList (cells armOuter bound : List Name) : List Statement → Option Name
  | [] => none
  | s :: ss =>
    let cells := match s with | .assign (.variable n) (.call `T.alloc_var _) => n :: cells | _ => cells
    (armRebind cells armOuter bound s).or (armRebindList cells armOuter (ownBinds s ++ bound) ss)
end

mutual
/-- Structural recursion depth of a statement (`#3020`), giving a pure `Nat.rec` bound so `lower`,
`firstStores`, `zeroDecls`, and `localFirstStoreOK` reduce in the kernel without well-founded recursion. -/
private def stmtDepth : Statement → Nat
  | .branch _ y n => 1 + max (listDepth y) (listDepth n)
  | .loop _ _ _ b | .whileLoop _ b | .kernel _ _ b | .role _ b => 1 + listDepth b
  | _ => 1

private def listDepth : List Statement → Nat
  | [] => 1
  | s :: ss => 1 + max (stmtDepth s) (listDepth ss)
end

/- #2804 gap 2, option (c) (owner list 85, option 2A): syntactic store-before-read pre-check for an
uncleared in-loop `T.alloc_local` buffer `n` in its declaring scope `ss`.
Tracks whether `n` has seen a non-reading store (`T.clear(n)`, `T.fill(n, ...)`,
`n[...] = v`, `T.ld(..., n[...])`, `T.copy(..., n)`):
- Before any store (`stored = false`), every read of `n` (including augmented assignment
  `n[...] += ...`, as in K22 `is_in_rank[rank_idx] += 1` without `T.clear`, and any mention in a
  condition, loop bound, RHS or source argument) is refused (`none`).
- After a store (`stored = true`), later reads and updates are admitted.
- A buffer with no store anywhere in its scope (`stored = false` at scope end) is refused.
- Path and element coverage of first stores are NOT checked syntactically (a branch is accepted if
  either arm stores, a loop body's store counts after the loop, and per-element indices are not
  tracked); soundness is carried by the executor's per-allocation havoc (`Exec.havocLocalRegion`
  under a universally quantified state-dependent `localAllocOracle`).
Fuel-indexed via `listDepth` so `Scale.scopedBody` stays kernel-reducible (`#3020`). -/
mutual
private def localFirstStoreSFuel : Nat → Name → Bool → Statement → Option Bool
  | 0, _, _, _ => none
  | fuel + 1, n, stored, s =>
    if stored then some Bool.true
    else match s with
    | .invoke `T.clear [.pos (.ident m)] =>
      if m == n then some Bool.true else some Bool.false
    | .invoke `T.fill (.pos (.ident m) :: rest) =>
      if m == n then
        if (Params.argumentsRefs rest).contains n then none else some Bool.true
      else if (Macro.stmtRefs s).contains n then none else some Bool.false
    | .assign (.index m idxs) v =>
      if m == n then
        if (Params.indicesRefs idxs).contains n || (Params.valueRefs v).contains n then none
        else some Bool.true
      else if (Macro.stmtRefs s).contains n then none else some Bool.false
    | .invoke `T.ld (.pos src :: .pos (.index m idxs) :: rest) =>
      if m == n then
        if (Params.valueRefs src).contains n || (Params.indicesRefs idxs).contains n ||
            (Params.argumentsRefs rest).contains n then none
        else some Bool.true
      else if (Macro.stmtRefs s).contains n then none else some Bool.false
    | .invoke `T.copy (.pos src :: .pos (.ident m) :: rest) =>
      if m == n then
        if (Params.valueRefs src).contains n || (Params.argumentsRefs rest).contains n then none
        else some Bool.true
      else if (Macro.stmtRefs s).contains n then none else some Bool.false
    | .invoke `T.copy (.pos src :: .pos (.index m idxs) :: rest) =>
      if m == n then
        if (Params.valueRefs src).contains n || (Params.indicesRefs idxs).contains n ||
            (Params.argumentsRefs rest).contains n then none
        else some Bool.true
      else if (Macro.stmtRefs s).contains n then none else some Bool.false
    | .update (.index m _) _ _ =>
      if m == n then none
      else if (Macro.stmtRefs s).contains n then none else some Bool.false
    | .branch cond yes no =>
      if (Params.valueRefs cond).contains n then none
      else do
        let sy ← localFirstStoreLFuel fuel n Bool.false yes
        let sn ← localFirstStoreLFuel fuel n Bool.false no
        return sy || sn
    | .loop _ _ args body =>
      if (Params.argumentsRefs args).contains n then none
      else localFirstStoreLFuel fuel n Bool.false body
    | .whileLoop cond body =>
      if (Params.valueRefs cond).contains n then none
      else localFirstStoreLFuel fuel n Bool.false body
    | _ =>
      if (Macro.stmtRefs s).contains n then none else some Bool.false

private def localFirstStoreLFuel : Nat → Name → Bool → List Statement → Option Bool
  | 0, _, _, _ => none
  | _ + 1, _, stored, [] => some stored
  | fuel + 1, n, stored, s :: ss => do
    let stored' ← localFirstStoreSFuel fuel n stored s
    localFirstStoreLFuel fuel n stored' ss
end

/-- Public pre-check: `n` has at least one pure store in `ss` and no read before its first store.
Path and element coverage of first stores are not checked syntactically (a branch counts as stored
if either arm stores and a loop body's store counts after the loop); the executor havoc
(`Exec.havocLocalRegion`) carries soundness for statements that quantify over the oracle (on the
shared Scale path `ScaleArgs.execContext` fixes the oracle to int 0). -/
def localFirstStoreOK (n : Name) (ss : List Statement) : Bool :=
  localFirstStoreLFuel (listDepth ss) n Bool.false ss == some Bool.true
/-- Re-entering the loop creates a new binding. The physical slot can be
reused: admission requires a full store before any read of the new cell.
The suffix of the enclosing scope is outside the lifetime of inner names.
`base` holds the bindings at the entry of the current branch arm (`[]` at the launch body).
Allocations in an arm live only in that arm (#2804 F14b); a name `base` binds belongs to an
enclosing scope.

Structural fuel-indexed `lower` (`#3020`): compiles to `Nat.rec` so `Scale.scopedBody` and
`Program.threadBody` reduce in the kernel. When called with `fuel := listDepth ss`, fuel never
exhausts on any sub-body or tail. -/
private def lowerFuel : Nat → Mode → List Name → Bindings → Bool → Bindings →
    List Statement → Except String ThreadBody
  | 0, _, _, _, _, _, _ => .error "scopedBody lowering fuel exhausted"
  | _ + 1, _, _, _, _, _, [] => .ok ⟨[], []⟩
  | fuel + 1, mode, outer, σ, nested, base, s :: ss => do
    -- #2804 F17: a scalar scoped to an earlier arm or loop body is not a name of this scope.
    let next := openRefs mode s ++ outer
    match s with
    | .assign (.variable n) (.call c args) =>
      if Alloc.isAllocation c then
        -- #2804 F14 (K23 patched lines 71/104, both in the `bx == 0` arm): a scalar declared
        -- again in the scope of its first declaration is a new buffer under the same name. It
        -- reuses the cell, which `firstStores` treats as unstored. The first declaration already
        -- passed the escape check. Shadowing a name of an enclosing scope (`base`) stays refused.
        let again := !nested && (σ.lookup n).isSome && (base.lookup n).isNone &&
          (Alloc.form mode c args).toOption.any isScalarVar
        if !again && (outer.contains n || (σ.lookup n).isSome) then
          throw "allocation shadows or escapes its scope"
        if Alloc.mentionsAllocation [.invoke `call args] then throw "allocation inside allocation operands"
        let form ← Alloc.form mode c args
        let σs := (n, Value.index n zero) :: σ
        let (form, σ', code) ← match form with
          -- #2804 F14: no immediate store is needed; a read before the first gets the pinned 0
          -- outside every loop (`zeroDecls`, P1) and is refused inside one (`firstStores`).
          | .var d none => do let _ ← Params.dtypeOf d; pure (form, σs, [s])
          | .var d@(.string "int32") (some i) | .var d@(.ident `T.int32) (some i) => do
            -- #2804 F14 (K27 DC:51). The pin stores a constant at the lowered allocation and any
            -- other initializer at the call. Outside a loop the name is fresh, so both are a store here.
            unless mode == .tileScale do throw "expected an uninitialized int32 scalar declaration"
            if nested then throw "scalar initializer inside a serial loop"
            -- The pin evaluates the initializer before it binds the name (`parser.py:274`).
            if (Params.valueRefs i).contains n then throw s!"{scalarReadBeforeStore}: {n}"
            let i ← match Params.evalStatic i with
              | .ok _ => staticInit i
              | .error _ => pure i
            let store ← rewriteLeaf σs (.assign (.variable n) i)
            pure (.var d none, σs, [.assign (.variable n) (.call c [.pos d]), store])
          | .var .. => throw "expected an uninitialized int32 scalar declaration"
          | _ => do
            -- #2804 F18 (K22 DL:128–129) & gap 2 option (c) (owner list 85, K28 DC:294/295/305/306):
            -- a `T.alloc_local` inside a serial or while loop is admitted when immediately cleared
            -- by `T.clear(n)` OR when `localFirstStoreOK n ss` holds (at least one pure store and
            -- no read before the first store, e.g. K22 without `T.clear` still fails at
            -- `is_in_rank[rank_idx] += 1`). Under option (c), an uncleared in-loop `T.alloc_local`
            -- holds arbitrary values at each iteration's allocation (`Scale.LoopLocalAlloc`),
            -- imposing a semantic store-before-read obligation on the kernel proof. Block-scoped and
            -- fragment forms inside loops stay refused.
            let cleared := form matches .local .. && match ss with
              | .invoke fn [.pos (.ident m)] :: _ => fn == `T.clear && m == n
              | _ => Bool.false
            let localStored := form matches .local .. && localFirstStoreOK n ss
            if nested && !cleared && !localStored then throw "only scalar allocations inside serial loops"
            if (Macro.rebindsList ss).contains n then throw "non-scalar allocation rebound"
            pure (form, σ, [s])
        let tail ← lowerFuel fuel mode next σ' nested base ss
        let allocs := if again then tail.allocs else ⟨n, form⟩ :: tail.allocs
        return ⟨allocs, code ++ tail.code⟩
    | .loop bs `T.serial args body =>
      let binders := bs ++ Params.argumentsNames args ++ Params.argumentsCoords args
      if binders.any (fun n => (σ.lookup n).isSome) then throw "scalar used as a loop binder"
      if Alloc.mentionsAllocation [.invoke `call args] then throw "allocation inside loop bounds"
      let boundary := bs ++ Params.argumentsRefs args ++ outer ++ openRefsList mode ss
      let inner ← lowerFuel fuel mode boundary σ Bool.true base body
      let tail ← lowerFuel fuel mode next σ nested base ss
      return ⟨inner.allocs ++ tail.allocs,
        .loop bs `T.serial (Params.arguments σ args) inner.code :: tail.code⟩
    -- #2804 F7d (K25 DD:332, K26 DD:601): a `while` body is a scope entered once per iteration,
    -- as a serial loop body is. Its declarations are fresh in every iteration and may not occur
    -- in the condition, the rest of the scope or after it. Termination is the executor's
    -- counter rule (`Exec.counterShape`), not checked here.
    | .whileLoop cond body =>
      if !Alloc.mentionsAllocation [.branch cond [] []] then
        let .branch cond' _ _ ← rewriteLeaf σ (.branch cond [] []) | throw "expected a branch"
        let boundary := Params.valueRefs cond ++ outer ++ openRefsList mode ss
        let inner ← lowerFuel fuel mode boundary σ Bool.true base body
        let tail ← lowerFuel fuel mode next σ nested base ss
        return ⟨inner.allocs ++ tail.allocs, .whileLoop cond' inner.code :: tail.code⟩
    -- #2804 F14 (K27 DC:55–58, DC:63–67): stores to a scalar inside branch arms.
    -- #2804 F14b (K23 DD:81, K25 DD:311–316, K26 DD:581–586): an allocation in an arm is scoped
    -- to that arm.
    -- Its name may not occur in the condition, the other arm, the rest of the scope or after it,
    -- except in the other arm's own declaration's scope (F14c), which gets its own record.
    | .branch cond yes no =>
      if !Alloc.mentionsAllocation [.branch cond [] []] then
        let .branch cond' _ _ ← rewriteLeaf σ (.branch cond [] []) | throw "expected a branch"
        let around := Params.valueRefs cond ++ outer ++ openRefsList mode ss
        -- #2804 F14c (K25/K26 `cached_channel_tail_idx` in both `bx % 2` arms): a name the other
        -- arm declares at its top level is its own; that arm's lowering refuses a use before it.
        -- #2804 P1 (K28 `weight`, DC:206 in the sender arm, DC:332 in a receiver loop): a scalar the
        -- other arm declares deeper is bound only in its own frame (F17 `openRefsList`).
        -- shortcut: non-scalar allocations at the top level only; widen when a source declares one deeper.
        let other (arm : List Statement) := (openRefsList mode arm).filter (!(armDecls arm).contains ·)
        let yes' ← lowerFuel fuel mode (around ++ other no) σ nested σ yes
        let no' ← lowerFuel fuel mode (around ++ other yes) σ nested σ no
        let both := yes'.allocs.filter fun a => no'.allocs.any (·.name == a.name)
        -- A block-scoped form has one cell per CTA in the model (`Space.shared c`), but the pin
        -- (TVM `23bce012` `parser.py:521–531`) gives each arm its own buffer: admit only per-thread forms.
        if both.any (fun a => !(a.form.lifetime matches .thread)) then
          throw "block-scoped allocation declared in both arms"
        -- Records are found by name, so the two arms' records of one name must be equal.
        if both.any (fun a => no'.allocs.any (fun b => b.name == a.name && !allocEq b a)) then
          throw "allocation declared in both arms with different forms"
        let tail ← lowerFuel fuel mode next σ nested base ss
        return ⟨yes'.allocs ++ no'.allocs ++ tail.allocs, .branch cond' yes'.code no'.code :: tail.code⟩
    | _ => pure ()
    if Alloc.mentionsAllocation [s] then throw "allocation outside a serial or launch scope"
    let head ← rewriteLeaf σ s
    let tail ← lowerFuel fuel mode next σ nested base ss
    return ⟨tail.allocs, head :: tail.code⟩
termination_by structural fuel => fuel

private def lower (mode : Mode) (outer : List Name) (σ : Bindings) (nested : Bool) (base : Bindings)
    (ss : List Statement) : Except String ThreadBody :=
  lowerFuel (listDepth ss) mode outer σ nested base ss

/-- #2804 F14. The pinned CUDA codegen writes 0 into a `local.var` cell where the lowered
`Allocate` sits, and the model starts the cell with whatever memory holds. On the lowered
code, a read of a scalar is refused unless every path from its declaration stores it first.
`unstored` holds the scalars not yet stored on every path.
A loop body may run zero times, so its stores do not count after the loop; its first
iteration starts with the most unstored names, so checking it covers every iteration.
A `T.ld` result operand (`T.ld(src, x)`, F1) is a store.
#2804 P1: with `pin`, a declaration outside every loop puts its scalar in `pinned` instead,
where `zeroDecls` adds the pin's 0 store: a read of it outside every loop is admitted, but a
read inside a `for` or `while` (bounds and condition included) that does not contain the declaration
is refused. The pin may move the allocation into that body (`PlanAndUpdateBufferAllocationLocation`
places it at the lowest common ancestor of its uses), and then writes 0 every iteration.

Structural fuel-indexed `firstStores` (`#3020`): compiles to `Nat.rec` so `Scale.scopedBody`
and `Program.threadBody` reduce in the kernel. -/
private def firstStoresFuel : Nat → List Name → Bool → List Name → List Name →
    List Statement → Except String (List Name × List Name)
  | 0, _, _, _, _, _ => .error "firstStores fuel exhausted"
  | _ + 1, _, _, unstored, pinned, [] => .ok (unstored, pinned)
  | fuel + 1, scalars, pin, unstored, pinned, s :: ss => do
    let checkIn (live refs : List Name) : Except String Unit :=
      match refs.find? live.contains with
      | some x => .error s!"{scalarReadBeforeStore}: {x}"
      | none => .ok ()
    let check := checkIn unstored
    let stored (n : Name) : List Name × List Name :=
      if scalars.contains n then (unstored.filter (· != n), pinned.filter (· != n)) else (unstored, pinned)
    let after ← match s with
      | .assign (.variable n) (.call c _) =>
        if Alloc.isAllocation c && scalars.contains n then
          pure (if pin then (unstored.filter (· != n), n :: pinned) else (n :: unstored, pinned))
        else do check (Macro.stmtRefs s); pure (unstored, pinned)
      | .assign (.index n [.atIndex (.integer 0)]) v => do
        check (Params.valueRefs v)
        pure (stored n)
      | .invoke `T.ld (.pos src :: .pos (.index n [.atIndex (.integer 0)]) :: rest) => do
        check (Params.argumentsRefs (.pos src :: rest))
        pure (stored n)
      | .branch cond yes no => do
        check (Params.valueRefs cond)
        let (ua, pa) ← firstStoresFuel fuel scalars pin unstored pinned yes
        let (ub, pb) ← firstStoresFuel fuel scalars pin unstored pinned no
        pure (ua ++ ub.filter (!ua.contains ·), pa ++ pb.filter (!pa.contains ·))
      | .loop _ _ args body => do
        -- The bounds are accesses of the loop too (review 8065488963), so a pinned scalar is
        -- refused there as in a `while` condition.
        checkIn (unstored ++ pinned) (Params.argumentsRefs args)
        let _ ← firstStoresFuel fuel scalars Bool.false (unstored ++ pinned) [] body
        pure (unstored, pinned)
      -- #2804 F7d: a `while` body is checked like a loop body; it may run zero times.
      | .whileLoop cond body => do
        checkIn (unstored ++ pinned) (Params.valueRefs cond)
        let _ ← firstStoresFuel fuel scalars Bool.false (unstored ++ pinned) [] body
        pure (unstored, pinned)
      | s => do check (Macro.stmtRefs s); pure (unstored, pinned)
    let (u, p) := after
    firstStoresFuel fuel scalars pin u p ss
termination_by structural fuel => fuel

private def firstStores (scalars : List Name) (pin : Bool) (unstored pinned : List Name)
    (ss : List Statement) : Except String (List Name × List Name) :=
  firstStoresFuel (listDepth ss) scalars pin unstored pinned ss

/-- #2804 P1 (K26 DD:682 `total_offset`, read on the lanes that `T.shuffle_elect(32)` skips).
The pinned CUDA codegen starts a `local.var` cell at 0 (TileScale `9ba8a605`
`codegen_cuda.cc:3024–3036`) where the lowered `Allocate` sits. Without warp specialization
`PlanAndUpdateBufferAllocationLocation` (`phase.py:214–216`) puts it at the lowest common ancestor
of the accesses, a `Block` or `For` (`plan_update_buffer_allocation_location.cc:221–240`, TVM
`23bce012` `buffer_access_lca_detector.cc:37–40`), so a loop whose body holds every access
writes 0 each iteration. `firstStores` with `pin` therefore admits a read before the first store
only outside every loop, where a store of 0 right after the declaration (which runs at most once
per thread) is the pinned value. Loop and `while` bodies are not entered here.

Structural fuel-indexed `zeroDecls` (`#3020`): compiles to `Nat.rec`. -/
private def zeroDeclsFuel : Nat → List Name → List Statement → List Statement
  | 0, _, ss => ss
  | _ + 1, _, [] => []
  | fuel + 1, scalars, .branch c yes no :: ss =>
    .branch c (zeroDeclsFuel fuel scalars yes) (zeroDeclsFuel fuel scalars no) ::
      zeroDeclsFuel fuel scalars ss
  | fuel + 1, scalars, s :: ss => match s with
    | .assign (.variable n) (.call c (.pos d :: _)) =>
      if Alloc.isAllocation c && scalars.contains n then
        let z : Value := if d matches .string "bool" | .ident `T.bool then .boolean Bool.false else .integer 0
        s :: .assign (.index n zero) z :: zeroDeclsFuel fuel scalars ss
      else s :: zeroDeclsFuel fuel scalars ss
    | _ => s :: zeroDeclsFuel fuel scalars ss
termination_by structural fuel => fuel

private def zeroDecls (scalars : List Name) (ss : List Statement) : List Statement :=
  zeroDeclsFuel (listDepth ss) scalars ss

/-- Scalar lowering of a launch body, then the F14 store-before-read check. A body that reads
a scalar before storing it, only outside every loop, gets the pin's zero stores (`zeroDecls`);
a body that stores first keeps its code. -/
def scopedBody (mode : Mode) (outer : List Name) (body : List Statement) :
    Except String ThreadBody := do
  let b ← lower mode outer [] Bool.false [] body
  -- #2804 F17: sibling scopes give one name several records; the executor finds one by name.
  if b.allocs.any fun a => b.allocs.any fun c => c.name == a.name && !allocEq c a then
    throw "allocation declared twice with different forms"
  let scalars := b.allocs.filterMap fun a => if isScalarVar a.form then some a.name else none
  let r ← if (firstStores scalars Bool.false [] [] b.code).toOption.isSome then pure b else do
    let _ ← firstStores scalars Bool.true [] [] b.code
    pure {b with code := zeroDecls scalars b.code}
  -- #2940: checked last, on both paths, so every earlier refusal is unchanged. The cursor
  -- (`Program.threadBody`) and the generated launch (`Nested.launchBody`) both reach it.
  -- shortcut: bodies with no `T.alloc_var` skip `scopedBody` and this check; extend
  -- `Nested.preserved` when one such body needs it.
  if let some n := armRebindList [] [] outer body then throw s!"{armRebindRefusal}: {n}"
  return r

/-- UNSIGNED (#3020). Kernel-provable extraction of `b.allocs = expected` from a `decide +kernel`
check on `Scale.scopedBody`. -/
theorem scopedBody_allocs_of_eq {mode : Mode} {outer : List Name} {body : List Statement}
    {expected : List Allocation}
    (h : (match scopedBody mode outer body with
      | .ok b => allocListEq b.allocs expected
      | .error _ => Bool.false) = Bool.true) :
    ∃ b, scopedBody mode outer body = .ok b ∧ b.allocs = expected := by
  cases hb : scopedBody mode outer body with
  | error e => simp [hb] at h
  | ok b =>
    simp only [hb] at h
    exact ⟨b, rfl, (allocListEq_iff b.allocs expected).mp h⟩

end Scale

/-- Thread-specific allocation admission returns the rewritten code together
with its bindings. Do not run the original scalar syntax with the new bindings. -/
def Program.threadBody (p : Program) : Except String Scale.ThreadBody := do
  let parts ← Alloc.parts p
  if !(Params.statementsNames parts.body).contains `T.alloc_var then
    return ⟨← p.allocations, parts.body⟩
  if Alloc.mentionsAllocation parts.outside then throw "an allocation outside the launch body"
  Scale.scopedBody p.mode (parts.host ++ parts.binders ++ Macro.stmtsRefs parts.outside) parts.body

/-- UNSIGNED (#3020). Kernel-provable extraction of `∃ b, p.threadBody = .ok b ∧ b.allocs = expected`
from a `decide +kernel` check using `Scale.allocListEq`. -/
theorem Program.threadBody_ok_allocs_of_eq {p : Program} {expected : List Allocation}
    (h : (match p.threadBody with
      | .ok b => Scale.allocListEq b.allocs expected
      | .error _ => Bool.false) = Bool.true) :
    ∃ b, p.threadBody = .ok b ∧ b.allocs = expected := by
  cases hb : p.threadBody with
  | error e => simp [hb] at h
  | ok b =>
    simp only [hb] at h
    exact ⟨b, rfl, (Scale.allocListEq_iff b.allocs expected).mp h⟩

/-- UNSIGNED (#3020). Kernel-provable `p.threadBody.map (·.allocs) = .ok expected`
from a `decide +kernel` check using `Scale.allocListEq`. -/
theorem Program.threadBody_allocs_of_eq {p : Program} {expected : List Allocation}
    (h : (match p.threadBody with
      | .ok b => Scale.allocListEq b.allocs expected
      | .error _ => Bool.false) = Bool.true) :
    p.threadBody.map (·.allocs) = .ok expected := by
  rcases Program.threadBody_ok_allocs_of_eq h with ⟨b, hb, ha⟩
  simp [hb, ha, Except.map]

namespace Scale.ThreadBody
open Exec

def worker (b : ThreadBody) (ctx : Context) (g t : Nat) : Worker :=
  ⟨{ctx with allocs := b.allocs}, some (g, t)⟩

theorem footprint (b : ThreadBody) (ctx : Context) (g t : Nat) (f : Expr.Frame)
    (hs : Expr.Scoped (.thread ctx.cta g t) f.names) :
    (Segment.ofTileStmts (b.worker ctx g t) f b.code).FootprintSound :=
  thread_footprintSound _ _ _ _ _ hs

theorem cursor (b : ThreadBody) (ctx : Context) (g t : Nat) (f : Expr.Frame) (signals : List Name)
    (hs : Expr.Scoped (.thread ctx.cta g t) f.names) :
    ((Cursor.start f b.code signals).segment (b.worker ctx g t)).FootprintSound :=
  Cursor.segment_sound (thread_allocsScoped _ _ _) hs

end Scale.ThreadBody
end VeriTile.TileLang
