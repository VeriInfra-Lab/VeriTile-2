import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.UniformCells
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! # Refusal inventory of the seven DeepEP generated launches (owner list 83 items 4a, 4d)

UNSIGNED DIAGNOSTIC. No ledger row, no signed statement, no frozen definition, no theorem.

For each of K22–K28 this probe takes the quoted reference, runs the front end's own computable
stages of `Nested.rewrittenLaunchAt` (F16): `Alloc.parts`, `Nested.launchBody` (the Scoped
rewrite and the hoists), `Nested.uniformCheck` and `Nested.Cells.uniformCheck` (DL-120), and,
per thread, `ScaleArgs.initialCursor` (the scale-query lowering). It then walks each thread's
code as `Nested.walkS` does and, at every statement, calls the front end's own check for it:

- a site: the arm of `Cursor.resolveCut` that would resolve it (`resolveBlockBarrier` and
  `resolveRendezvous` are evaluated; the other arms are named, not run);
- a statement hiding a site (`Macro.anyNested`): `Nested.loopRefusal` for a loop, `while` or
  role, and `Unroll.plan?` (F7c) for a loop; a branch hiding a site is spliced as `walkS` does;
- an allocation: `Exec.allocate`; an `invoke`: `Statement.tileOpAt` and the per-thread library
  name; a `for` loop: `Statement.loopForm` and `intBound`; a local `while`: `counterShape`;
  anything else: `Expr.step`.

At a refusal it records the refusal and goes on with the pinned meaning of the construct
(`fallback`), so each thread is walked to its end. Memory is modelled as all-zero int32 cells,
so a branch whose condition reads a global tensor is walked on both arms. A `T.thread_return`
ends the thread. A loop or `while` body is walked once. Resolution of `T.ld`, `T.st`,
`T.atom_add`, `T.wait_*`, `T.put_*` and signal guards is not evaluated here (their arms of
`resolveCut` are noncomputable); the site is recorded as reached. -/

namespace VeriTile.Tests.RefusalInventory
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

open private intBound from VeriTile.TileLang.Exec.Stmt

structure Rec where
  construct : String
  refusal : String
  func : String
  deriving BEq, Inhabited

structure St where
  f : Expr.Frame
  recs : Array Rec := #[]
  /-- Sites reached, in order. -/
  sites : Array String := #[]
  /-- Statements the real executor ran before the first refusal or site. -/
  pre : Nat := 0
  /-- Sites reached before the first refusal. -/
  sitesBefore : Option Nat := none
  done : Bool := Bool.false
  /-- The Scoped rewrite was refused: `T.alloc_var` runs as a plain scalar (pinned `local.var`). -/
  rawVars : Bool := Bool.false
  /-- Errors caused by the probe itself (its small configuration, all-zero memory, or a
  fallback after an earlier refusal), not by the front end. -/
  arts : Array Rec := #[]

abbrev M := StateM St

def short (s : String) (n : Nat := 110) : String :=
  let s := (s.replace "\n" " ").replace "  " " "
  let s := (s.replace "  " " ").replace "  " " "
  if s.length ≤ n then s else String.ofList (s.toList.take n) ++ "…"

def opStr : Binary → String
  | .pow => "**" | .mul => "*" | .div => "/" | .floorDiv => "//" | .mod => "%" | .add => "+"
  | .sub => "-" | .xor => "^" | .lt => "<" | .gt => ">" | .le => "<=" | .ge => ">=" | .eq => "=="
  | .ne => "!=" | .and => "and" | .or => "or"

mutual
partial def pv : Value → String
  | .ident n => n.toString | .integer n => toString n | .decimal d => d | .string s => s!"\"{s}\""
  | .boolean b => toString b | .tuple xs => "(" ++ ", ".intercalate (xs.map pv) ++ ")"
  | .list xs => "[" ++ ", ".intercalate (xs.map pv) ++ "]"
  | .index n cs => s!"{n}[" ++ ", ".intercalate (cs.map pi) ++ "]"
  | .neg x => "-" ++ pv x | .not x => "not " ++ pv x
  | .binary o x y => s!"({pv x} {opStr o} {pv y})"
  | .conditional y c n => s!"({pv y} if {pv c} else {pv n})"
  | .call f as => s!"{f}(" ++ ", ".intercalate (as.map pa) ++ ")"
  | v => short (toString (repr v)) 60
partial def pa : Argument → String
  | .pos v => pv v | .keyword k v => s!"{k}={pv v}"
partial def pi : Index → String
  | .atIndex v => pv v
  | .slice a b => s!"{(a.map pv).getD ""}:{(b.map pv).getD ""}"
end

def pp : Place → String
  | .variable n => n.toString | .index n cs => s!"{n}[" ++ ", ".intercalate (cs.map pi) ++ "]"
  | .unpack ns => "(" ++ ", ".intercalate (ns.map (·.toString)) ++ ")"

def showV (v : Value) : String := short (pv v) 90
def showS : Statement → String
  | .assign p v => short s!"{pp p} = {pv v}"
  | .update p o v => short s!"{pp p} {opStr o}= {pv v}"
  | .invoke n as => short (pv (.call n as))
  | .branch c _ _ => short s!"if {pv c}:"
  | .loop bs it as _ => short s!"for {bs} in {pv (.call it as)}:"
  | .whileLoop c _ => short s!"while {pv c}:"
  | .role n _ => short s!"role {pv n}:"
  | s => short (toString (repr s))

def artifactErrors : List String :=
  ["element index outside region", "index rank differs from region rank", "unknown buffer",
   "unbound name", "buffer cell is not", "buffer cell does not hold", "slice outside region",
   "integer division by zero"]

def record (construct refusal func : String) : M Unit := do
  if artifactErrors.any (refusal.startsWith ·) then
    modify fun st => { st with arts := st.arts.push ⟨construct, refusal, func⟩ }
    return
  modify fun st => { st with recs := st.recs.push ⟨construct, refusal, func⟩, sitesBefore := (st.sitesBefore <|> some st.sites.size) }

def noteOk : M Unit :=
  modify fun st => if st.recs.isEmpty && st.sites.isEmpty then { st with pre := st.pre + 1 } else st

def lookupInt (f : Expr.Frame) (n : Name) : Int :=
  match f.names.lookup n with
  | some (.integer i) | some (.int64 i) => i
  | some (.boolean b) => if b then 1 else 0
  | _ => 0

/-- The pinned meaning of an integer expression, with every memory read as `0`. Used only after
a refusal, to go on. -/
partial def mev (f : Expr.Frame) : Value → Int
  | .ident n => lookupInt f n
  | .integer n => n
  | .boolean b => if b then 1 else 0
  | .neg x => - mev f x
  | .not x => if mev f x == 0 then 1 else 0
  | .binary op x y =>
    let a := mev f x; let b := mev f y
    let bool (p : Bool) : Int := if p then 1 else 0
    match op with
    | .add => a + b | .sub => a - b | .mul => a * b
    | .floorDiv => if b == 0 then 0 else Int.fdiv a b
    | .mod => if b == 0 then 0 else Int.fmod a b
    | .div => if b == 0 then 0 else Int.tdiv a b
    | .pow => if b < 0 then 0 else a ^ b.toNat
    | .xor => 0
    | .lt => bool (a < b) | .le => bool (a ≤ b) | .gt => bool (a > b) | .ge => bool (a ≥ b)
    | .eq => bool (a == b) | .ne => bool (a != b)
    | .and => bool (a != 0 && b != 0) | .or => bool (a != 0 || b != 0)
  | .conditional y c n => if mev f c != 0 then mev f y else mev f n
  | .call `T.if_then_else [.pos c, .pos y, .pos n] => if mev f c != 0 then mev f y else mev f n
  | .call `T.ceildiv [.pos a, .pos b] =>
    let b := mev f b; if b == 0 then 0 else Int.fdiv (mev f a + b - 1) b
  | .call `T.truncdiv [.pos a, .pos b] => let b := mev f b; if b == 0 then 0 else Int.tdiv (mev f a) b
  | .call `T.truncmod [.pos a, .pos b] => let b := mev f b; if b == 0 then 0 else Int.tmod (mev f a) b
  | .call `T.floordiv [.pos a, .pos b] => let b := mev f b; if b == 0 then 0 else Int.fdiv (mev f a) b
  | .call `T.floormod [.pos a, .pos b] => let b := mev f b; if b == 0 then 0 else Int.fmod (mev f a) b
  | .call `T.min [.pos a, .pos b] | .call `min [.pos a, .pos b] => min (mev f a) (mev f b)
  | .call `max [.pos a, .pos b] => max (mev f a) (mev f b)
  | .call `T.max [.pos a, .pos b] => max (mev f a) (mev f b)
  | .call `T.cast (.pos x :: _) => mev f x
  | .call `T.shuffle_elect [.pos n] =>
    let n := mev f n; if n ≤ 0 then 0 else if Int.fmod (lookupInt f `tx) n == 0 then 1 else 0
  | .call `T.warp_reduce_sum [.pos x] => mev f x
  | _ => 0

def evalCalls : List Name :=
  [`T.if_then_else, `T.exp2, `T.log2, `T.erf, `T.rsqrt, `T.sqrt, `T.max, `T.min]

/-- The innermost subexpression `Expr.eval` has no case for. -/
partial def gap : Value → Option Value
  | v@(.tuple _) | v@(.list _) | v@(.string _) | v@(.layout ..) | v@(.layoutMap ..) => some v
  | v@(.call f as) =>
    if f == `T.infinity then none
    else if evalCalls.contains f then as.findSome? fun | .pos x | .keyword _ x => gap x
    else some v
  | .binary _ x y => gap x <|> gap y
  | .neg x | .not x => gap x
  | .conditional a b c => gap a <|> gap b <|> gap c
  | .index _ cs => cs.findSome? fun
    | .atIndex x => gap x
    | .slice a b => (a.bind gap) <|> (b.bind gap)
  | _ => none

def gapName (v : Value) : String :=
  match v with
  | .call f _ => f.toString | .tuple _ => "tuple value" | .list _ => "list value"
  | .string _ => "string value" | _ => "expression"

def gapsOf : Statement → List Value
  | .assign _ v | .update _ _ v | .ret v | .branch v .. | .whileLoop v _ | .role v _
  | .assertStatic v _ => [v]
  | .loop _ _ as _ | .invoke _ as => as.map fun | .pos x | .keyword _ x => x
  | _ => []

/-- The construct behind a refusal: the statement, and its first evaluator gap if any. -/
def construct (s : Statement) : String :=
  match (gapsOf s).findSome? gap with
  | some g => s!"{gapName g} in `{showS s}`"
  | none => s!"`{showS s}`"

def bindScalar (n : Name) (v : Expr.Scalar) : M Unit :=
  modify fun st => { st with f := { st.f with names := (n, v) :: st.f.names } }

def bindInt (n : Name) (v : Int) : M Unit :=
  modify fun st => { st with f := { st.f with names := (n, .integer v) :: st.f.names } }

/-- After a refused statement: its pinned effect on the names, memory left as is. -/
def fallback : Statement → M Unit
  | .assign (.variable n) v => do bindInt n (mev (← get).f v)
  | .assign (.unpack ns) (.tuple vs) => do
    let f := (← get).f
    for (n, v) in ns.zip vs do bindInt n (mev f v)
  | .assign (.unpack ns) _ => for n in ns do bindInt n 0
  | .update (.variable n) op v => do
    let f := (← get).f; bindInt n (mev f (.binary op (.ident n) v))
  | _ => pure ()

def dtypeIdent : Value → Value
  | .string s => .ident (Name.mkStr2 "T" s)
  | v => v

def dimsOf (f : Expr.Frame) : Value → Value
  | .list xs | .tuple xs => .list (xs.map fun x => .integer (mev f x).toNat)
  | x => .list [.integer (mev f x).toNat]

/-- An allocation form with its extents evaluated and its dtype as an identifier (fallback). -/
def specialize (f : Expr.Frame) : AllocForm → AllocForm
  | .shared sh ty => .shared (dimsOf f sh) (dtypeIdent ty)
  | .fragment sh ty => .fragment (dimsOf f sh) (dtypeIdent ty)
  | .«local» sh ty => .«local» (dimsOf f sh) (dtypeIdent ty)
  | .var _ _ => .«local» (.list [.integer 1]) (.ident `T.int32)
  | a => a

def siteArm : Statement → String
  | .invoke `T.atom_add _ | .assign _ (.call `T.atom_add _) | .assign _ (.call `atom_add _) => "resolveAtom"
  | .branch .. | .whileLoop .. => "resolveGuard"
  | .invoke `T.st _ => "resolveSt" | .invoke `T.ld _ => "resolveLd"
  | .invoke `T.wait_eq _ | .invoke `T.wait_ne _ | .invoke `T.wait_ge _ | .invoke `T.wait_le _
  | .invoke `T.wait_gt _ | .invoke `T.wait_lt _ => "resolveWait"
  | .invoke `T.put_warp _ => "resolvePutWarp"
  | .invoke `T.sync_threads [] => "resolveBlockBarrier"
  | .invoke `T.sync_threads (_ :: _) => "!named sync_threads has no signed reading"
  | .invoke `T.sync_blocks [.pos (.ident _)] | .invoke `T.sync_blocks [.keyword `barrier (.ident _)]
  | .invoke `T.barrier_blocks [.pos (.ident _)] | .invoke `T.barrier_blocks [.keyword `barrier (.ident _)] =>
    "resolveRendezvous"
  | _ => "!unsupported communication site"

def errOf {α : Type} : Except String α → Option String
  | .error e => some e
  | .ok _ => none

/-- A site: record it, check the arm of `resolveCut`, and evaluate the computable arms. -/
def site (signals : List Name) (a : Agent) (s : Statement) : M Unit := do
  let st ← get
  let arm := siteArm s
  modify fun st => { st with sites := st.sites.push (showS s) }
  if arm.startsWith "!" then
    record (construct s) (arm.drop 1).toString "Cursor.resolveCut (Scale/Cursor.lean:593)"
  let q := Cursor.start st.f [] signals
  match s with
  | .invoke `T.sync_threads [] =>
    if let some e := errOf (q.resolveBlockBarrier s a) then
      record (construct s) e "Cursor.resolveBlockBarrier (Scale/Cursor.lean:538)"
  | .invoke `T.sync_blocks [.pos (.ident n)] | .invoke `T.sync_blocks [.keyword `barrier (.ident n)] =>
    if let some e := errOf (q.resolveRendezvous s a Bool.false n) then
      record (construct s) e "Cursor.resolveRendezvous (Scale/Cursor.lean:575)"
  | .invoke `T.barrier_blocks [.pos (.ident n)] | .invoke `T.barrier_blocks [.keyword `barrier (.ident n)] =>
    if let some e := errOf (q.resolveRendezvous s a Bool.true n) then
      record (construct s) e "Cursor.resolveRendezvous (Scale/Cursor.lean:575)"
  | _ => pure ()
  match s with
  | .assign (.variable n) _ => bindInt n 0
  | _ => pure ()

def isGlobalRead (tensors : List Name) (v : Value) : Bool :=
  (Params.valueRefs v).any tensors.contains

mutual
partial def walkL (signals tensors : List Name) (ctx : Worker) (a : Agent) :
    List Statement → M Unit
  | [] => pure ()
  | s :: ss => do
    if (← get).done then return
    walkS signals tensors ctx a s
    walkL signals tensors ctx a ss

partial def walkS (signals tensors : List Name) (ctx : Worker) (a : Agent) (s : Statement) :
    M Unit := do
  if Cursor.site signals s then
    site signals a s
    match s with
    | .branch _ yes no => do walkL signals tensors ctx a yes; walkL signals tensors ctx a no
    | .whileLoop _ body => walkL signals tensors ctx a body
    | _ => pure ()
    return
  let hides := Macro.anyNested (Cursor.site signals) s
  match s with
  | .branch c yes no => do
    let f := (← get).f
    match Expr.eval f c with
    | .ok (.boolean b) =>
      noteOk
      if isGlobalRead tensors c then
        walkL signals tensors ctx a yes; walkL signals tensors ctx a no
      else walkL signals tensors ctx a (if b then yes else no)
    | r =>
      if isGlobalRead tensors c then
        walkL signals tensors ctx a yes; walkL signals tensors ctx a no
      else
        record (construct s) ((errOf r).getD "expected a boolean condition")
          (if hides then "Nested.walkS (Scale/CursorNested.lean:180), Expr.eval" else "stmtFx branch, Expr.eval (DSL/Expr.lean:309)")
        walkL signals tensors ctx a (if mev f c != 0 then yes else no)
  | .loop _ _ _ body => do
    let f := (← get).f
    if hides then
      record (construct s) Nested.loopRefusal "Nested.plain (Scale/CursorNested.lean:168)"
      for g in (gapsOf s).filterMap gap do
        record s!"{gapName g} in loop header `{showS s}`" "unsupported scalar expression" "Expr.eval (DSL/Expr.lean:309), loop bound"
      if (Unroll.plan? signals s).isNone then
        record (construct s) "not an F7c static loop (literal bounds, positive step, one-site body)"
          "Unroll.plan? (Scale/CursorLoop.lean:55)"
    match s.loopForm with
    | .error e =>
      record (construct s) e "Statement.loopForm (DSL/Loops.lean:76)"
      walkL signals tensors ctx a body
    | .ok lf =>
      let mut start : Int := 0
      for r in lf.ranges do
        for v in [r.start, r.stop, r.step] do
          if let some e := errOf (intBound f v) then
            unless hides do record (construct s) s!"{e}: {showV v}" "Exec.intBound via runSerial (Exec/Stmt.lean:72)"
        start := mev f r.start
        bindInt r.binder start
      unless hides do noteOk
      walkL signals tensors ctx a body
  | .whileLoop c body => do
    if hides then
      record (construct s) Nested.loopRefusal "Nested.plain (Scale/CursorNested.lean:168)"
      if let some g := gap c then
        record s!"{gapName g} in while condition `{showS s}`" "unsupported scalar expression" "Expr.eval (DSL/Expr.lean:309), while condition"
    else
      match counterShape c body with
      | .error e => record (construct s) e "Exec.counterShape via runCounter (Exec/Stmt.lean:116)"
      | .ok _ => noteOk
    walkL signals tensors ctx a body
  | .role n body => do
    if hides then record (construct s) Nested.loopRefusal "Nested.plain (Scale/CursorNested.lean:168)"
    else record (construct s) "role statement" "stepFx / Expr.step"
    let _ := n
    walkL signals tensors ctx a body
  | .invoke `T.thread_return [] => do
    match s.tileOpAt ctx.mode with
    | .error e => record (construct s) e "Statement.tileOpAt (Exec/Signature.lean:40)"
    | .ok c => record (construct s) s!"tile op {c.contract}: no per-thread library builder" "Ops.threadLibraryAt (Exec/ThreadFill.lean:95)"
    modify fun st => { st with done := Bool.true }
  | .invoke n _ => do
    match s.tileOpAt ctx.mode with
    | .error e => record (construct s) e "Statement.tileOpAt (Exec/Signature.lean:40)"
    | .ok c =>
      if [`T.fill, `T.clear, `T.copy].contains c.contract then noteOk
      else record (construct s) s!"tile op {c.contract} (from {n}) goes to libraryAt, not a per-thread builder" "Ops.threadLibraryAt (Exec/ThreadFill.lean:95)"
  | .assign (.variable n) (.call c _) =>
    match ctx.allocs.find? (·.name == n) with
    | some al => do
      match allocate ctx.storage ctx.cta (← get).f al ctx.tid with
      | .ok g => modify fun st => { st with f := g }; noteOk
      | .error e =>
        record (construct s) e "Exec.allocate (Exec/Stmt.lean:41)"
        match allocate ctx.storage ctx.cta (← get).f ⟨n, specialize (← get).f al.form⟩ ctx.tid with
        | .ok g => modify fun st => { st with f := g }
        | .error _ => pure ()
    | none => do
      if c == `T.alloc_var && (← get).rawVars then
        match s with
        | .assign _ (.call _ (.pos (.string "bool") :: _)) => bindScalar n (.boolean Bool.false)
        | .assign _ (.call _ (.pos (.string "int64") :: _)) => bindScalar n (.int64 0)
        | .assign _ (.call _ [_, .pos v]) | .assign _ (.call _ [_, .keyword `init v]) => bindInt n (mev (← get).f v)
        | _ => bindInt n 0
        return
      if let .ok form := Alloc.form ctx.mode c (match s with | .assign _ (.call _ as) => as | _ => []) then
        if !(match form with | .var .. => Bool.true | _ => Bool.false) then
          match allocate ctx.storage ctx.cta (← get).f ⟨n, form⟩ ctx.tid with
          | .ok g => modify fun st => { st with f := g }; noteOk
          | .error e =>
            record (construct s) s!"{e} (allocation not in the thread's allocation list)" "Exec.allocate (Exec/Stmt.lean:41)"
            if let .ok g := allocate ctx.storage ctx.cta (← get).f ⟨n, specialize (← get).f form⟩ ctx.tid then
              modify fun st => { st with f := g }
          return
      match Expr.step (← get).f s with
      | .ok g => modify fun st => { st with f := g }; noteOk
      | .error e =>
        record (construct s) e s!"Expr.step / Expr.eval (DSL/Expr.lean:402) on call {c}"
        fallback s
  | _ => do
    match Expr.step (← get).f s with
    | .ok g => modify fun st => { st with f := g }; noteOk
    | .error e =>
      record (construct s) e "Expr.step / Expr.eval (DSL/Expr.lean:402)"
      fallback s
end

/-! ## Launch inputs -/

/-- The integer value of a factory parameter or dynamic extent at the probe configuration. -/
def config (n : Name) : Nat :=
  match n.toString with
  | "num_ranks" => 2 | "num_experts" => 4 | "num_channels" => 2 | "num_tokens" => 4
  | "num_recv_tokens" => 4 | "hidden" => 8 | "num_topk" => 2 | "expert_alignment" => 1
  | "num_max_send_tokens" => 2 | "num_recv_buffer_tokens" => 4 | "num_worst_tokens" => 0
  | _ => 2

def fact (n : Name) (v : Int) : Statement := .assign (.variable n) (.integer v.toNat)

def threadsArg (g : Expr.Frame) (grid : List Argument) : Nat :=
  match grid.findSome? fun | .keyword `threads v => some v | _ => none with
  | some v => (mev g v).toNat
  | none => 128

def gridExtents (g : Expr.Frame) (grid : List Argument) : List Nat :=
  grid.filterMap fun | .pos v => some (mev g v).toNat | _ => none

partial def rendezvousNames : List Statement → List Name
  | [] => []
  | s :: ss =>
    let here := match s with
      | .invoke `T.sync_blocks [.pos (.ident n)] | .invoke `T.barrier_blocks [.pos (.ident n)]
      | .invoke `T.sync_blocks [.keyword `barrier (.ident n)]
      | .invoke `T.barrier_blocks [.keyword `barrier (.ident n)] => [n]
      | .branch _ y n => rendezvousNames y ++ rendezvousNames n
      | .loop _ _ _ b | .whileLoop _ b | .role _ b => rendezvousNames b
      | _ => []
    here ++ rendezvousNames ss

/-- The probe state: `numRanks` ranks, every cell an int32 `0`. -/
def σ0 (N : Nat) (bools : List String := []) : DistState :=
  ⟨N, fun p => if bools.any (fun b => p.region == ⟨b⟩) then VeriTile.Triton.MemCell.of .bool Bool.false
    else VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

/-- The first `k` statements in pre-order, with compound statements truncated inside. -/
partial def truncL : Nat → List Statement → Nat × List Statement
  | k, [] => (k, [])
  | 0, _ => (0, [])
  | k + 1, s :: ss =>
    let (k', s') := match s with
      | .branch c y n => let (a, y') := truncL k y; let (b, n') := truncL a n; (b, .branch c y' n')
      | .loop bs it as b => let (a, b') := truncL k b; (a, .loop bs it as b')
      | .whileLoop c b => let (a, b') := truncL k b; (a, .whileLoop c b')
      | .role v b => let (a, b') := truncL k b; (a, .role v b')
      | .kernel g bs b => let (a, b') := truncL k b; (a, .kernel g bs b')
      | s => (k, s)
    let (k'', ss') := truncL k' ss
    (k'', s' :: ss')

partial def flat : List Statement → List Statement
  | [] => []
  | s :: ss => s :: (match s with
      | .branch _ y n => flat y ++ flat n
      | .loop _ _ _ b | .whileLoop _ b | .role _ b | .kernel _ _ b => flat b
      | _ => []) ++ flat ss

def count (ss : List Statement) : Nat := (flat ss).length
def nth (k : Nat) (ss : List Statement) : Option Statement := (flat ss)[k - 1]?

structure Probe where
  kernel : String
  stage : String
  threadsPerCta : Nat := 0
  grid : List Nat := []
  classes : List (List (Nat × Nat) × St) := []

def sig (st : St) : String :=
  s!"{st.pre}|{st.sitesBefore}|{st.sites.toList}|" ++
    String.intercalate ";" (st.recs.toList.map fun r => r.construct ++ r.refusal)

def run (kernel : String) (p : Program) (rank : Nat := 0) : Probe := Id.run do
  let fail (stage e : String) : Probe := { kernel, stage := s!"{stage}: {e}" }
  let parts ← match Alloc.parts p with
    | .ok x => pure x | .error e => return fail "Alloc.parts" e
  let (fparams, prim) ← match p.definition with
    | .factory fn _ prim _ => pure (fn.params, prim)
    | .direct fn => pure ([], fn)
  let N := config `num_ranks
  -- factory parameters, scalar prim_func parameters and dynamic extents, then the preludes
  let scal := (fparams ++ prim.params).filterMap fun
    | .required n | .optional n _ => some n | .tensor .. => none
  let dyn := parts.outside.filterMap fun
    | .assign (.variable n) (.call `T.dynamic _) => some n | _ => none
  let pre := parts.outside.filter fun
    | .assign (.variable _) (.call `T.dynamic _) => Bool.false | _ => Bool.true
  let params := (scal ++ dyn).map fun n => fact n (if n == `rank then rank else config n)
  -- the launch shape, evaluated on the parameters and preludes
  let g0 : Expr.Frame := ⟨σ0 N, [], [], none⟩
  let w0 : Worker := ({ rank := rank, numRanks := N, cta := ⟨rank, [0]⟩, grid := [1], binders := [`bx], support := Ops.supportConservative } : ScaleArgs).worker
  let gst := (walkL [] [] w0 (.cta ⟨rank, [0]⟩) (params ++ pre)).run { f := g0 }
  let g := gst.2.f
  let T := threadsArg g parts.grid
  let grid := gridExtents g parts.grid
  -- P1′ (DL-166) at the launch, as the K23 candidate does: the P1 tensor `rank` is dropped and
  -- `rank` is bound to this rank's index (the front end has no P1′ yet).
  let p1 := prim.params.any fun | .tensor `rank .. => Bool.true | _ => Bool.false
  let notes := if p1 then ["P1′ applied at the launch (tensor `rank` dropped, rank = T.get_rank())"] else []
  let params := if p1 then params ++ [fact `rank rank] else params
  let tensorDecls := prim.params.filterMap fun
    | .tensor n sh ty => if n == `rank then none else some (n, sh, ty) | _ => none
  let bools := tensorDecls.filterMap fun (n, _, ty) =>
    match ty with | .string "bool" | .ident `T.bool => some n.toString | _ => none
  let tensorNames := tensorDecls.map (·.1)
  let regionOf (n : Name) (sh ty : Value) : Option Expr.Scalar :=
    let dims : List Value := match sh with
      | .list xs | .tuple xs => xs.map fun x => .integer (mev g x).toNat
      | x => [.integer (mev g x).toNat]
    match Exec.region ⟨.global rank, ⟨n.toString⟩, 0⟩ (.list dims) (dtypeIdent ty) with
    | .ok r => some (.region r) | .error _ => none
  let tensors := tensorDecls.filterMap fun (n, sh, ty) => (regionOf n sh ty).map (n, ·)
  let mut notes := notes
  let mut rawVars := Bool.false
  let (allocs?, code) ← match Nested.launchBody (parts.host ++ parts.binders) parts.body with
    | .ok x => pure x
    | .error e =>
      let at0 := (List.range (count parts.body + 1)).findSome? fun k =>
        match Scale.scopedBody .tileScale (parts.host ++ parts.binders) (truncL k parts.body).2 with
        | .error _ => (nth k parts.body).map showS | .ok _ => none
      notes := notes ++ [s!"REFUSAL [Nested.launchBody → Scale.scopedBody (Scale/Scoped.lean:249), F14/F16] {e} AT `{at0.getD "?"}`; every thread starts with this refusal; probe goes on with the unrewritten body, T.alloc_var as a plain scalar"]
      rawVars := Bool.true
      pure (none, Nested.hoists parts.body)
  let allocs ← match allocs? with
    | some l => pure l
    | none => match p.allocations with
      | .ok l => pure l
      | .error e =>
        notes := notes ++ [s!"REFUSAL [Program.allocations (DSL/Alloc.lean:246)] {e}; probe goes on with no thread allocations"]
        pure []
  if let .error e := Nested.uniformCheck code then
    notes := notes ++ [s!"REFUSAL [Nested.uniformCheck (Scale/CursorNested.lean:1008), DL-120] {e}"]
  let cells := allocs.map (·.name)
  let uc := match Nested.Cells.uniformCheck cells code with
    | .ok _ => "ok" | .error e => s!"Cells.uniformCheck refuses: {e}"
  let sigs := rendezvousNames code
  -- the preludes are walked once (kernel-level records); the threads get their values as facts
  let preNames := (Params.writtenList pre).eraseDups
  let preFacts := preNames.filterMap fun n =>
    match g.names.lookup n with
    | some (.integer i) => some (fact n i) | _ => none
  for r in gst.2.recs do
    notes := notes ++ [s!"PRELUDE REFUSAL (host, caller-specialized) [{r.func}] {r.refusal} AT {r.construct}"]
  let facts := params ++ preFacts ++ [SyncCut.declareThreads T] ++
    (sigs.eraseDups.flatMap fun n => BlocksCut.declare n 0 (T * N))
  let body := facts ++ code
  let txs := ([0, 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 160, 255, 256, T - 1].filter (· < T)).eraseDups
  let bxs := List.range (min 4 (grid.headD 1))
  let mut out : List (List (Nat × Nat) × St) := []
  for b in bxs do
    for tx in txs do
      let a : ScaleArgs := { rank := rank, numRanks := N, cta := ⟨rank, [b]⟩, grid := grid.take 3, binders := parts.binders, threads := [T, 1, 1], threadCoord := [tx, 0, 0], tensors := tensors, allocs := allocs, support := Ops.supportConservative }
      let st : St := match a.initialCursor (σ0 N bools) body [] with
        | .error e => { f := g0, recs := #[⟨"ScaleArgs.initialCursor", e, "ScaleArgs.initialCursor (Scale/ThreadLaunch.lean:52)"⟩], sitesBefore := some 0 }
        | .ok c => ((walkL [] tensorNames a.worker a.threadAgent c.todo).run { f := c.frame (σ0 N bools), rawVars }).2
      match out.findIdx? (fun (_, s) => sig s == sig st) with
      | some i => out := out.modify i fun (ts, s) => (ts ++ [(b, tx)], s)
      | none => out := out ++ [([(b, tx)], st)]
  return { kernel, stage := "\n".intercalate (notes ++ [s!"Cells.uniformCheck: {uc}"]), threadsPerCta := T, grid, classes := out }

/-- Whether the probe evaluates the arm that resolves a site, by its printed head. -/
def siteArmOf (site : String) : String :=
  if site.startsWith "T.sync_threads()" then "resolveBlockBarrier, evaluated"
  else if site.startsWith "T.sync_blocks" || site.startsWith "T.barrier_blocks" then "resolveRendezvous, evaluated"
  else "not evaluated by the probe"

def render (pr : Probe) : List String :=
  [s!"## {pr.kernel}: T = {pr.threadsPerCta}, grid = {pr.grid}; {pr.stage}"] ++
  (pr.classes.zipIdx.flatMap fun ((ts, st), i) =>
    let before := st.sitesBefore.getD st.sites.size
    let first := st.sites.toList.head?.getD "none"
    let verdict :=
      if before == 0 then
        if st.sites.isEmpty && st.recs.isEmpty then "yes (no site: one segment, then finish)"
        else "NO: the first refusal comes before the first site, so the thread emits no event"
      else s!"yes: first event at `{first}` (resolveCut arm {siteArmOf first})"
    [s!"### class {i + 1}: (bx, tx) ∈ {ts}",
     s!"- non-vacuity (4d): {verdict}; {before} of {st.sites.size} sites reached before the first refusal",
     s!"- sites reached: {st.sites.toList}"] ++
    st.recs.toList.map (fun r => s!"- REFUSAL [{r.func}] {r.refusal} AT {r.construct}") ++
    st.arts.toList.map (fun r => s!"- probe-artifact [{r.func}] {r.refusal} AT {r.construct}"))

def kernels : List (String × Program) :=
  [("K25 dispatch_main (DispatchPatched.programP1P2)", VeriTile.Bench.References.DispatchPatched.programP1P2),
   ("K26 cached_dispatch_main (CachedDispatchPatched.programP1)", VeriTile.Bench.References.CachedDispatchPatched.programP1),
   ("K28 combine_main (CombinePatched.programP1)", VeriTile.Bench.References.CombinePatched.programP1),
   ("K27 cached_notify_combine_main (CachedNotifyCombinePatched.program)", VeriTile.Bench.References.CachedNotifyCombinePatched.program),
   ("K23 notify_dispatch_main (NotifyDispatchPatched.programP1)", VeriTile.Bench.References.NotifyDispatchPatched.programP1),
   ("K22 get_dispatch_layout_main (GetDispatchLayout.program)", VeriTile.Bench.References.GetDispatchLayout.program),
   ("K24 cached_notify_dispatch_main (CachedNotifyDispatchPatched.program)", VeriTile.Bench.References.CachedNotifyDispatchPatched.program)]

def main : IO Unit := do
  for (k, p) in kernels do
    for l in render (run k p) do IO.println l

#eval main

end VeriTile.Tests.RefusalInventory
