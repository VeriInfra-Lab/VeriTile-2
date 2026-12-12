import VeriTile.TileLang.DSL.Macro
import VeriTile.TileLang.DSL.Sync

/-! A3.8 (#90): the projection of a `tilelang { }` kernel to S3 segments.

S3 slices code between two synchronization or communication points into segments
(`VeriTile.Dist.Segment`). `Program.project` cuts the launch body of an expanded program
(`Program.expand`) the same way, at the source level: a `Piece.code` is a maximal run of
statements that contains no synchronization call and no `T.ws` role, the source of one
segment; a `Piece.sync` is one synchronization call, read by `Statement.syncOp` (A3.7);
a loop or branch that contains a synchronization call is kept around the pieces of its
body. A kernel with `T.ws` roles projects to the code outside every role (`common`) and,
for each role, the code of that role with the control statements around it (`roles`).

Not claimed: a meaning. Which agent runs a piece, which threads a role has, how the
common code is ordered with the roles and what a synchronization call does are the
S2 mapping of #1362; the segment of a piece needs the statement semantics of A5. Role
operands must be integer literals after binding.

`projectBody_syncFree` is the A3.8 theorem: a launch body without synchronization
primitives projects to one code piece (`Piece.code`), the whole body. It is signed (#90
row 1, owner list 9 of 2026-12-12); the signature covers only the syntactic projection of
sync-free bodies. Macro and static-branch expansion, per-role segmentation and
`Program.project_syncFree` are unsigned. -/
namespace VeriTile.TileLang
open Lean

/-- Frozen under `projectBody_syncFree` (#90 row 1).
A piece of a projected launch body. -/
inductive Piece where
  /-- A non-empty run of statements with no synchronization call and no `T.ws` role. -/
  | code (body : List Statement)
  /-- One synchronization call. -/
  | sync (op : SyncOp)
  /-- A loop whose body contains a synchronization call, with the pieces of its body. -/
  | loop (binders : List Name) (iterator : Name) (args : List Argument) (body : List Piece)
  /-- A branch whose arms contain a synchronization call, with the pieces of each arm. -/
  | branch (condition : Value) (yes no : List Piece)
  deriving Repr, BEq, Inhabited

/-- Frozen under `projectBody_syncFree` (#90 row 1).
A projected launch body: the pieces outside every `T.ws` role, and the
pieces of each role, by role number in source order. -/
structure Projection where
  common : List Piece
  roles : List (Nat × List Piece)
  deriving Repr, BEq, Inhabited

namespace Elab

/-- Frozen under `projectBody_syncFree` (#90 row 1).
A call of a synchronization export (A3.7). -/
def isSyncCall : Statement → Bool
  | .invoke n _ => (syncSignature? n).isSome
  | _ => false

def isRole : Statement → Bool
  | .role .. => true
  | _ => false

/-- Frozen under `projectBody_syncFree` (#90 row 1).
A statement uses a synchronization primitive: a synchronization call or a
`T.ws` role, possibly nested. -/
def usesSync (s : Statement) : Bool :=
  Macro.anyNested isSyncCall s || Macro.anyNested isRole s

def push (s : Statement) : List Piece → List Piece
  | .code b :: rest => .code (s :: b) :: rest
  | ps => .code [s] :: ps

mutual
/-- Frozen under `projectBody_syncFree` (#90 row 1).
Cut statements at their synchronization calls. -/
def cut : List Statement → Except String (List Piece)
  | [] => return []
  | s :: rest => do
    let tail ← cut rest
    if usesSync s then return (← cutOne s) :: tail else return push s tail
def cutOne : Statement → Except String Piece
  | .invoke n args => return .sync (← (Statement.invoke n args).syncOp)
  | .loop bs it args body => return .loop bs it args (← cut body)
  | .branch c a b => return .branch c (← cut a) (← cut b)
  | _ => throw "a T.ws role, while loop or launch around a synchronization call is not projected here"
end

mutual
/-- The role operands of a statement and the statements nested in it. -/
def roleValues : Statement → List Value
  | .role v body => v :: roleValuesList body
  | .branch _ a b => roleValuesList a ++ roleValuesList b
  | .loop _ _ _ body | .kernel _ _ body | .whileLoop _ body => roleValuesList body
  | _ => []
def roleValuesList : List Statement → List Value
  | [] => []
  | s :: ss => roleValues s ++ roleValuesList ss
end

mutual
/-- Frozen under `projectBody_syncFree` (#90 row 1).
The code of role `r`, or with `r = none` the code outside every role,
with the loops and branches around it. A loop or branch left without code is dropped. -/
def onRole (r : Option Nat) : Statement → Except String (List Statement)
  | .role v body => do
    if body.any (Macro.anyNested isRole) then throw "a T.ws role nested in a role"
    match r, v with
    | some n, .integer m => return if n == m then body else []
    | _, _ => return []
  | .loop bs it args body => do
    let b ← onRoleList r body
    return if b.isEmpty then [] else [.loop bs it args b]
  | .branch c a b => do
    let a' ← onRoleList r a
    let b' ← onRoleList r b
    return if a'.isEmpty && b'.isEmpty then [] else [.branch c a' b']
  | .whileLoop c body => do
    let b ← onRoleList r body
    return if b.isEmpty then [] else [.whileLoop c b]
  | .kernel .. => throw "a launch inside a launch"
  | s => return if r.isNone then [s] else []
def onRoleList (r : Option Nat) : List Statement → Except String (List Statement)
  | [] => return []
  | s :: ss => return (← onRole r s) ++ (← onRoleList r ss)
end

/-- Frozen under `projectBody_syncFree` (#90 row 1).
Project a launch body: see the module docstring. -/
def projectBody (body : List Statement) : Except String Projection := do
  if !body.any (Macro.anyNested isRole) then return ⟨← cut body, []⟩
  let ids ← (roleValuesList body).mapM fun
    | .integer n => pure n
    | v => throw s!"T.ws operand {repr v} is not an integer literal after binding"
  return ⟨← cut (← onRoleList none body),
    ← ids.eraseDups.mapM fun n => return (n, ← cut (← onRoleList (some n) body))⟩

theorem cut_syncFree : ∀ body : List Statement, (∀ s ∈ body, usesSync s = false) →
    body ≠ [] → cut body = .ok [.code body]
  | [], _, h => absurd rfl h
  | [s], hs, _ => by
    simp [cut, hs s (by simp), push, bind, Except.bind, pure, Except.pure]
  | s :: t :: rest, hs, _ => by
    have ih := cut_syncFree (t :: rest) (fun x hx => hs x (List.mem_cons_of_mem _ hx)) (by simp)
    rw [cut, ih]
    simp [hs s (by simp), push, bind, Except.bind, pure, Except.pure]

/-- Signed (#90 row 1, owner list 9 of 2026-12-12). A3.8: a launch body without
synchronization primitives (no synchronization call and no `T.ws` role, at any depth)
projects to one code piece (`Piece.code`), the whole body, and to no role. The signature
covers only this syntactic projection. -/
theorem projectBody_syncFree (body : List Statement) (hs : ∀ s ∈ body, usesSync s = false)
    (hne : body ≠ []) : projectBody body = .ok ⟨[.code body], []⟩ := by
  have hr : body.any (Macro.anyNested isRole) = false := by
    rw [List.any_eq_false]
    intro s hm
    have := hs s hm
    simp only [usesSync, Bool.or_eq_false_iff] at this
    simp [this.2]
  simp [projectBody, hr, cut_syncFree body hs hne, bind, Except.bind, pure, Except.pure]

end Elab

/-- Unsigned. The launch body of a program: the body of the first `T.Kernel` of the
direct function or of the `prim_func`. -/
def Program.launchBody (p : Program) : Option (List Statement) :=
  let body := match p.definition with
    | .direct f => f.body
    | .factory _ _ prim _ => prim.body
  body.findSome? fun | .kernel _ _ b => some b | _ => none

/-- Unsigned. A3.8 (#90): expand a bound TileLang program (`Program.expand`) and project
its launch body (`Elab.projectBody`). -/
def Program.project (p : Program) : Except String Projection :=
  p.expand.bind fun q => match q.launchBody with
    | some body => Elab.projectBody body
    | none => .error "program has no launch"

/-- Unsigned. A3.8 (#90), for a program: when the expanded launch body has no
synchronization primitive, the kernel projects to one sequential segment, that body. -/
theorem Program.project_syncFree {p q : Program} {body : List Statement}
    (hq : p.expand = .ok q) (hb : q.launchBody = some body)
    (hs : ∀ s ∈ body, Elab.usesSync s = false) (hne : body ≠ []) :
    p.project = .ok ⟨[.code body], []⟩ := by
  rw [Program.project, hq]
  simp only [Except.bind, hb]
  exact Elab.projectBody_syncFree body hs hne

end VeriTile.TileLang
