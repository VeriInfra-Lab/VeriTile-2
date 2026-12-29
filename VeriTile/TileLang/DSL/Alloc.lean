import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.TileOps
import VeriTile.Dist.State

/-! A3.3 (#85): kernel context and allocations.

`Program.kernelContext` reads the single top-level `with T.Kernel` launch: its
grid, its binders and its three thread extents. Without `threads=` the extents
are `[128, 1, 1]`, the documented default of the CUDA dialect `Kernel` that
`tilelang.language` re-exports (`tilelang/cuda/language/kernel.py` L33–36 at
the pin: "Defaults to 128 when omitted"; coordinator decision Q5 on #85).

`Program.allocations` lists the allocations of the launch body and maps each to
an S1 space (`VeriTile/Dist/Space.lean`). The scopes are those of the pinned
`tilelang/language/allocate.py`:

| Form | Pinned scope | S1 space | Lifetime |
| --- | --- | --- | --- |
| `T.alloc_shared` | `shared.dyn` (`shared` for `bool`) | `shared c` | CTA |
| `T.alloc_fragment` | `local.fragment` | `fragment c` | CTA |
| `T.alloc_barrier` | `shared.barrier` | `barrier c` | CTA |
| `T.alloc_local` | `local`, "thread-private storage" | `local c t` | thread |
| `T.alloc_var` | `local.var`, one element | `local c t` (inferred from the scope) | thread |
| `T.alloc_reducer` (#1323, TileLang mode) | `local.reducer`; `local.fragment` with `replication` | `fragment c` | CTA |

`T.alloc_tmem` stays excluded (user decision p, P2). A reducer records its `op` and
`replication`; the pin chooses its physical storage and cross-thread plan, so S1 sees
the CTA-wide fragment space of the legacy form. `Program.reducerFinalizations` links each
`T.finalize_reducer` call of the launch body (#88) to the reducer allocation it names.

Both functions fail closed. An allocation that is not a top-level statement
`name = T.alloc_…(…)` of the launch body (in the prelude, a macro, a loop, a
branch, a role or another operand), a name bound twice, a TileScale `scope`
other than `shared` or `shared.dyn`, a string `alloc_var` initializer, and a
thread count that does not evaluate statically to a positive integer are errors. Neither function checks
admission; `Program.accepted` is a separate decision.

`Allocation.read` is a checked read of an allocation's cell in the S1 state
`DistState`. It fails with `notLive` when the space is not live for the given
running threads, and with `notAccessible` when the reader may not access the
space. The running threads are a parameter; #90's segment projection supplies
them. Dist's step relation has no liveness premise; there a pending transfer into
a space that is not live is a `Fault` (`PendingFault`, #799). -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell)

/-- The launch of a kernel: grid extents, block binders and the three thread extents. -/
structure KernelContext where
  grid : List Value
  binders : List Name
  threads : List Value
  deriving Repr, BEq

/-- An allocation form with its source operands. A barrier keeps its arrive-count
operand; a variable has one element and keeps its optional initializer. -/
inductive AllocForm where
  | shared (shape dtype : Value)
  | fragment (shape dtype : Value)
  | «local» (shape dtype : Value)
  | var (dtype : Value) (init : Option Value)
  | barrier (arriveCounts : Value)
  /-- #1323: a reducer with its pinned `op` and the legacy `replication`, if given. -/
  | reducer (shape dtype : Value) (op : String) (replication : Option String)
  deriving Repr, BEq

structure Allocation where
  name : Name
  form : AllocForm
  deriving Repr, BEq

/-- The S1 space of an allocation made by thread `t` of CTA `c`. -/
def AllocForm.space : AllocForm → Cta → Nat → Space
  | .shared .., c, _ => .shared c
  | .fragment .., c, _ | .reducer .., c, _ => .fragment c
  | .barrier _, c, _ => .barrier c
  | .local .., c, t | .var .., c, t => .local c t

def AllocForm.lifetime : AllocForm → Lifetime
  | .shared .. | .fragment .. | .barrier _ | .reducer .. => .cta
  | .local .. | .var .. => .thread

theorem AllocForm.lifetime_space (f : AllocForm) (c : Cta) (t : Nat) :
    (f.space c t).lifetime = f.lifetime := by
  cases f <;> rfl

/-- The S1 address of cell `offset` of an allocation for thread `t` of CTA `c`. -/
def Allocation.addr (a : Allocation) (c : Cta) (t offset : Nat) : Addr :=
  ⟨a.form.space c t, ⟨a.name.toString⟩, offset⟩

/-- `Space.live` for a finite list of running threads. -/
def liveIn (running : List (Cta × Nat)) : Space → Bool
  | .global _ => true
  | .shared c | .fragment c | .barrier c | .tmem c => running.any (·.1 == c)
  | .local c t => running.contains (c, t)

theorem liveIn_iff (running : List (Cta × Nat)) (s : Space) :
    liveIn running s = true ↔ s.live (fun c t => (c, t) ∈ running) := by
  cases s <;> simp only [liveIn, Space.live, List.any_eq_true, List.contains_iff_mem, beq_iff_eq,
    Prod.exists, exists_and_right, exists_eq_right]

inductive AccessFault where
  | notLive (space : Space)
  | notAccessible (reader : Agent) (space : Space)
  deriving Repr, DecidableEq

/-- Read cell `offset` of an allocation of thread `t` of CTA `c`. -/
def Allocation.read (σ : DistState) (running : List (Cta × Nat)) (reader : Agent)
    (a : Allocation) (c : Cta) (t offset : Nat) : Except AccessFault MemCell :=
  let p := a.addr c t offset
  if !liveIn running p.space then .error (.notLive p.space)
  else if Accessible reader p.space then .ok (σ.cell p)
  else .error (.notAccessible reader p.space)

/-- A read succeeds exactly when the S1 space is live and accessible, and returns the cell. -/
theorem Allocation.read_eq_ok_iff {σ : DistState} {running : List (Cta × Nat)} {reader : Agent}
    {a : Allocation} {c : Cta} {t offset : Nat} {v : MemCell} :
    a.read σ running reader c t offset = .ok v ↔
      (a.form.space c t).live (fun c t => (c, t) ∈ running) ∧
      Accessible reader (a.form.space c t) ∧ v = σ.cell (a.addr c t offset) := by
  rw [← liveIn_iff]
  have hs : (a.addr c t offset).space = a.form.space c t := rfl
  unfold Allocation.read
  simp only [hs]
  by_cases hl : liveIn running (a.form.space c t) = true <;>
    by_cases ha : Accessible reader (a.form.space c t) <;>
    simp [hl, ha, eq_comm]

/-- Reading a space that is not live is an execution failure. -/
theorem Allocation.read_not_live {σ : DistState} {running : List (Cta × Nat)} {reader : Agent}
    {a : Allocation} {c : Cta} {t offset : Nat}
    (h : ¬ (a.form.space c t).live (fun c t => (c, t) ∈ running)) :
    a.read σ running reader c t offset = .error (.notLive (a.form.space c t)) := by
  rw [← liveIn_iff] at h
  have hs : (a.addr c t offset).space = a.form.space c t := rfl
  unfold Allocation.read
  simp only [hs, h, Bool.not_false, if_true]

namespace Alloc

/-- The pinned exports that allocate: the `alloc_` prefix and the TVM block
allocation. The public client checks this list against `exportedNames`. -/
def allocationExports : List String :=
  ["alloc_barrier", "alloc_buffer", "alloc_cluster_barrier", "alloc_descriptor", "alloc_fragment",
   "alloc_global", "alloc_local", "alloc_reducer", "alloc_shared", "alloc_tcgen05_instr_desc",
   "alloc_tcgen05_instruction_desc", "alloc_tcgen05_smem_desc", "alloc_tmem", "alloc_var",
   "alloc_wgmma_desc", "sblock_alloc_buffer"]

private def isAllocation : Name → Bool
  | .str `T field => allocationExports.contains field
  | _ => false

private def mentionsAllocation (ss : List Statement) : Bool :=
  (Params.statementsNames ss).any isAllocation

mutual
/-- Names bound by assignment, update, annotation or binder anywhere in a statement. -/
private def rebinds : Statement → List Name
  | .assign (.variable n) _ | .update (.variable n) .. | .annotate n .. => [n]
  | .assign (.unpack ns) _ | .update (.unpack ns) .. => ns
  | .kernel _ bs body | .loop bs _ _ body => bs ++ rebindsList body
  | .role _ body | .whileLoop _ body => rebindsList body
  | .branch _ a b => rebindsList a ++ rebindsList b
  | _ => []
private def rebindsList : List Statement → List Name
  | [] => []
  | s :: ss => rebinds s ++ rebindsList ss
end

def form (mode : Mode) : Name → List Argument → Except String AllocForm
  | `T.alloc_shared, [.pos s, .pos d] | `T.alloc_shared, [.pos s, .keyword `dtype d] => .ok (.shared s d)
  | `T.alloc_shared, [.pos s, .pos d, .keyword `scope (.string sc)] =>
    if mode == .tileScale && (sc == "shared" || sc == "shared.dyn") then .ok (.shared s d)
    else .error s!"shared scope {sc} is not a shared-memory scope of this mode"
  | `T.alloc_fragment, [.pos s, .pos d] | `T.alloc_fragment, [.pos s, .keyword `dtype d] =>
    .ok (.fragment s d)
  | `T.alloc_local, [.pos s, .pos d] | `T.alloc_local, [.pos s, .keyword `dtype d] => .ok (.local s d)
  | `T.alloc_var, [.pos d] => .ok (.var d none)
  | `T.alloc_var, [.pos d, .pos i] | `T.alloc_var, [.pos d, .keyword `init i] =>
    if i.mentionsString then .error "a string operand of T.alloc_var is a scope, not an initializer"
    else .ok (.var d (some i))
  | `T.alloc_barrier, [.pos counts] => .ok (.barrier counts)
  | `T.alloc_reducer, args@(.pos s :: .pos d :: _) => match mode, reducerKeywords? args with
    | .tileLang, some (op, rep) => .ok (.reducer s d op rep)
    | _, _ => .error "T.alloc_reducer takes shape, dtype and literal op= and replication= keywords, in TileLang mode"
  | c, _ => .error s!"{c} with these operands is not an allocation form of #85"

/-- A positive literal (or closed static integer expression via `Params.evalStatic`, `#2804` K27.1)
thread extent. -/
private def extent : Value → Except String Value
  | .integer (n + 1) => .ok (.integer (n + 1))
  | v => match Params.evalStatic v with
    | .ok (.int (.ofNat (n + 1))) => .ok (.integer (n + 1))
    | _ => .error "a thread extent must be a positive literal; bind the program first"

private def extents : List Value → Except String (List Value)
  | [] => .ok []
  | v :: vs => return (← extent v) :: (← extents vs)

/-- `threads=` as the pinned `_normalize_threads`: an int, or a list or tuple of
one to three extents, padded with 1. -/
def threadExtents : Value → Except String (List Value)
  | .list xs | .tuple xs => do
    unless 1 ≤ xs.length && xs.length ≤ 3 do throw "threads takes one to three extents"
    return (← extents xs) ++ List.replicate (3 - xs.length) (.integer 1)
  | v => return [← extent v, .integer 1, .integer 1]

structure Parts where
  /-- Names the host binds: parameters and prelude targets. -/
  host : List Name
  /-- Host statements that cannot allocate: preludes and macro bodies. -/
  outside : List Statement
  grid : List Argument
  binders : List Name
  body : List Statement

private def paramName : Parameter → Name
  | .required n | .optional n _ | .tensor n .. | .scalar n _ => n

/-- The single top-level launch after the static prelude. -/
def parts (p : Program) : Except String Parts := do
  let (params, pre, macros, rest) := match p.definition with
    | .factory f macros prim _ =>
      let pre := Params.preludeOf prim.body
      (f.params ++ prim.params, f.body ++ pre, macros, prim.body.drop pre.length)
    | .direct f =>
      let pre := Params.preludeOf f.body
      (f.params, pre, [], f.body.drop pre.length)
  let .kernel grid bs body :: after := rest | throw "no top-level launch"
  if after.any (fun | .kernel .. => true | _ => false) then throw "a second launch"
  return ⟨params.map paramName ++ Params.writtenList pre, pre ++ after ++ macros.flatMap (·.body),
    grid, bs, body⟩

end Alloc

/-- The grid, binders and thread extents of the program's launch. -/
def Program.kernelContext (p : Program) : Except String KernelContext := do
  let parts ← Alloc.parts p
  let grid := parts.grid.filterMap fun | .pos v => some v | _ => none
  unless 1 ≤ grid.length && grid.length ≤ 3 && grid.length == parts.binders.length do
    throw "the grid has one to three extents, one per binder"
  let threads ← match parts.grid.drop grid.length with
    | [] => pure [.integer 128, .integer 1, .integer 1]
    | [.keyword `threads v] => Alloc.threadExtents v
    | _ => throw "T.Kernel takes only the grid and threads="
  return ⟨grid, parts.binders, threads⟩

/-- The allocations of the launch body, in source order. -/
def Program.allocations (p : Program) : Except String (List Allocation) := do
  let parts ← Alloc.parts p
  if Alloc.mentionsAllocation parts.outside then
    throw "an allocation outside the launch body"
  let mut out : List Allocation := []
  for s in parts.body do
    match s with
    | .assign (.variable n) (.call c args) =>
      if Alloc.isAllocation c && !Alloc.mentionsAllocation [.invoke `call args] then
        out := out ++ [⟨n, ← Alloc.form p.mode c args⟩]
      else if Alloc.mentionsAllocation [s] then
        throw "a nested allocation; #85 admits only top-level statements of the launch body"
    | _ =>
      if Alloc.mentionsAllocation [s] then
        throw "a nested allocation; #85 admits only top-level statements of the launch body"
  let bound := parts.host ++ parts.binders ++ Alloc.rebindsList parts.body
  if let some a := out.find? (fun a => bound.count a.name != 1) then
    throw s!"allocated name {a.name} is bound more than once"
  return out

/-- #1323: each `T.finalize_reducer` call of the launch body with the reducer allocation its
`reducer` operand names. The allocation is unique and not rebound in the body
(`Program.allocations`). A finalize call in a macro, or one whose reducer is not a name of a
reducer allocation, is an error. -/
def Program.reducerFinalizations (p : Program) : Except String (List (Allocation × TileOpCall)) := do
  let allocs ← p.allocations
  let finalizes := List.filter (·.contract == `T.finalize_reducer)
  let inBody := finalizes (← ((← Alloc.parts p).body.flatMap Statement.tileOps).mapM Statement.tileOp)
  unless inBody.length == (finalizes (← p.tileOps)).length do
    throw "a T.finalize_reducer outside the launch body"
  inBody.mapM fun c => do
    let some (.ident n) := c.operand? `reducer | throw "the reducer operand is not a name"
    let some a := allocs.find? (fun a => a.name == n && a.form matches .reducer ..)
      | throw s!"{n} is not a reducer allocation of the launch body"
    return (a, c)

end VeriTile.TileLang
