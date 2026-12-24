import VeriTile.TileLang
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Scale.Args
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Cursor
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.Protocol.Core
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Bench-Local AST-Driven TileScale-to-S4 Lowering and Protocol Proof Engine (#2587 Part 2)

Provides:
1. **Bench-local AST-to-`List Protocol.Instr` lowering** (`lowerProgramAgent`, `astLaunch`) for
   project-authored TileScale tutorial ports (the pinned upstream TileScale `71e71457` tree has no
   such tutorials). Reuses `#2595`/`#2655`'s landed argument, expression, and row lowerers
   (`ScaleArgs.ofProgram`, `ScaleArgs.toExecFrame`, `evalScaleExpr`, `evalAddressRange`,
   `evalRegionOperand`, `evalPeerOperand`, `ScaleArgs.putArgs`/`memArgs`/`waitArgs`,
   `Cursor.site`, `Statement.syncOp`, `Scale.Mem.lower .tileScale71e7145`,
   `Scale.Comm.lowerWait .eq`, and `Rows.TileScale.«put_block»`) — **not** `Scale.Cursor.program`,
   which cannot yet resolve `put_block`, `st`, or `wait_eq`.
   Bench-local lowering choices:
   - `T.sync_threads()` emits no runtime instructions under the A5(a) CTA-level abstraction
     (while each barrier site is separately verified via `Statement.syncOp` + signed
     `TileLangSync.blockBarrier`);
   - CTA actors evaluate at thread coordinate `tx = 0` (`[0, 0, 0]`);
   - `T.put_block` expands to per-cell `.copy` instructions;
   - `T.serial` loop unrolling uses fuel 64.
2. Generic `Protocol.launch` S4 soundness (`protocol_sound`), fault-freedom (`protocol_no_fault`),
   per-actor script-to-history order correspondence (`actorIssued_prefix`, `actorIssued_complete`),
   exact memory and copy-value tracking (`protocol_mem_eq_and_waits`, `replayMem_cases`,
   `last_write_before_wait`, `protocol_copy_value`), pure CUDA release/acquire HB (`hb_of_po`,
   `hb_of_sys_rel_acq`, zero `CountingEdge`s), symbolic step combinators (`step_finish`,
   `step_emit_store`, `step_emit_wait`, `step_copy`), and a kernel-checked `Replay` engine.
3. Elaborated-AST keyword mutation helpers (`Program.mutateKwString`) for negative controls
   (one kind of change, applied to every matching keyword site).

Status: UNSIGNED. Standard-axiom kernel-checked infrastructure (`#print_trust_assumptions` = `none`). -/
namespace VeriTile.Bench.TileScaleTutorials.Common

open Lean VeriTile VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.TileLang.Ops
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol

/-! ## 1. Standard `CellWrites` and Helper States -/

/-- Standard `CellWrites` backed by `DistState.putCell`. -/
def stdCells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by unfold DistState.SameLocal DistState.view; cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Minimal `DistState` with `numRanks = n` (used when AST lowering does not read memory). -/
def emptyState (n : Nat) : DistState :=
  { DistState.single default with numRanks := n }

/-- Region name produced by `ScaleArgs.ofProgram` for a kernel buffer identifier `n`. -/
abbrev bufReg (n : Name) : RegionName := ⟨n.toString⟩

/-- Symmetric-heap membership predicate defined directly from buffer identifier `Name`s,
avoiding kernel reduction of `Lean.Name.toString`. -/
def symmOfNames (ns : List Name) (r : RegionName) : Bool :=
  ns.any fun n => decide (r = ⟨n.toString⟩)

theorem symmOfNames_mem {ns : List Name} {n : Name} (h : n ∈ ns) :
    symmOfNames ns ⟨n.toString⟩ = Bool.true :=
  List.any_eq_true.2 ⟨n, h, by simp⟩

theorem symmOfNames_not_mem {ns : List Name} {n : Name}
    (h : ∀ m ∈ ns, (⟨n.toString⟩ : RegionName) ≠ ⟨m.toString⟩) :
    symmOfNames ns ⟨n.toString⟩ = Bool.false := by
  unfold symmOfNames
  rw [List.any_eq_false]
  intro m hm
  simp [h m hm]

/-- Kernel-checked inequality of two atomic buffer `RegionName`s via `atomicName_toString_ne`. -/
theorem regName_ne {s₁ s₂ : String}
    (h11 : s₁ ≠ s₂ := by decide)
    (h12 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide)
    (h21 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂ := by decide)
    (h22 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
           Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide) :
    (⟨(Lean.Name.str .anonymous s₁).toString⟩ : RegionName) ≠
      ⟨(Lean.Name.str .anonymous s₂).toString⟩ := by
  intro h
  exact VeriTile.TileLang.DSL.atomicName_toString_ne h11 h12 h21 h22 (by injection h)

/-- Decidable check that two atomic `Name`s have distinct `RegionName`s in the kernel. -/
def atomicNamesNeCheck : Name → Name → Bool
  | .str .anonymous s₁, .str .anonymous s₂ =>
    (s₁ != s₂) &&
    (s₁ != Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) &&
    (Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString != s₂) &&
    (Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString !=
      Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
  | _, _ => Bool.false

theorem atomicNamesNeCheck_sound {n₁ n₂ : Name} (h : atomicNamesNeCheck n₁ n₂ = Bool.true) :
    (⟨n₁.toString⟩ : RegionName) ≠ ⟨n₂.toString⟩ := by
  cases n₁ with
  | anonymous | num _ _ => cases h
  | str p₁ s₁ =>
    cases p₁ with
    | str _ _ | num _ _ => cases h
    | anonymous =>
      cases n₂ with
      | anonymous | num _ _ => cases h
      | str p₂ s₂ =>
        cases p₂ with
        | str _ _ | num _ _ => cases h
        | anonymous =>
          simp only [atomicNamesNeCheck, Bool.and_eq_true, bne_iff_ne] at h
          exact regName_ne h.1.1.1 h.1.1.2 h.1.2 h.2

/-! ## 2. Static Conditional Folding in Bound Parameter Shapes (for K6 `MODE = 0/1`) -/

/-- Fuel-bounded folding of pure constant integer-equality conditionals (`a if m == n else b`). -/
def foldConstCondFuel : Nat → Value → Value
  | 0, v => v
  | fuel + 1, v =>
    match v with
    | .conditional yes (.binary .eq (.integer a) (.integer b)) no =>
      if a == b then foldConstCondFuel fuel yes else foldConstCondFuel fuel no
    | .conditional yes cond no =>
      .conditional (foldConstCondFuel fuel yes) (foldConstCondFuel fuel cond) (foldConstCondFuel fuel no)
    | .binary op x y => .binary op (foldConstCondFuel fuel x) (foldConstCondFuel fuel y)
    | .neg x => .neg (foldConstCondFuel fuel x)
    | .not x => .not (foldConstCondFuel fuel x)
    | .tuple xs => .tuple (xs.map (foldConstCondFuel fuel))
    | .list xs => .list (xs.map (foldConstCondFuel fuel))
    | .index b cs =>
      .index b (cs.map fun
        | .atIndex x => .atIndex (foldConstCondFuel fuel x)
        | .slice lo hi => .slice (lo.map (foldConstCondFuel fuel)) (hi.map (foldConstCondFuel fuel)))
    | .call c args =>
      .call c (args.map fun
        | .pos x => .pos (foldConstCondFuel fuel x)
        | .keyword k x => .keyword k (foldConstCondFuel fuel x))
    | other => other

private def foldParamConds : Parameter → Parameter
  | .tensor n sh ty => .tensor n (foldConstCondFuel 16 sh) ty
  | p => p

/-- Fold constant integer-equality conditionals in bound tensor parameter shapes only,
leaving all kernel body statements untouched. -/
def Program.foldStaticParamConds (p : Program) : Program :=
  match p.definition with
  | .factory f macros prim ret =>
    { p with definition := .factory f macros { prim with params := prim.params.map foldParamConds } ret }
  | .direct proc =>
    { p with definition := .direct { proc with params := proc.params.map foldParamConds } }

/-! ## 3. AST Keyword Mutation Helpers for Negative Controls (One Kind of Change, Every Site) -/

private def mutateKwArg (key : Name) (oldVal newVal : String) : Argument → Argument
  | .keyword k (.string s) =>
    if k == key && s == oldVal then .keyword k (.string newVal) else .keyword k (.string s)
  | a => a

private def mutateStmtKwFuel : Nat → Name → String → String → Statement → Statement
  | 0, _, _, _, s => s
  | fuel + 1, key, oldVal, newVal, s =>
    match s with
    | .invoke callee args => .invoke callee (args.map (mutateKwArg key oldVal newVal))
    | .branch c yes no =>
      .branch c (yes.map (mutateStmtKwFuel fuel key oldVal newVal))
        (no.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .loop bs it args body =>
      .loop bs it args (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .kernel grid bs body =>
      .kernel grid bs (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .role n body =>
      .role n (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | .whileLoop c body =>
      .whileLoop c (body.map (mutateStmtKwFuel fuel key oldVal newVal))
    | other => other

/-- Rewrite every string keyword argument `key = oldVal` to `key = newVal` directly inside
an elaborated `VeriTile.TileLang.Program` AST (one kind of change, applied to every matching site). -/
def Program.mutateKwString (key : Name) (oldVal newVal : String) (p : Program) : Program :=
  match p.definition with
  | .factory f macros prim ret =>
    let prim' := { prim with body := prim.body.map (mutateStmtKwFuel 32 key oldVal newVal) }
    { p with definition := .factory f macros prim' ret }
  | .direct proc =>
    let proc' := { proc with body := proc.body.map (mutateStmtKwFuel 32 key oldVal newVal) }
    { p with definition := .direct proc' }

/-! ## 4. Barrier Extraction and Signed `TileLangSync.blockBarrier` Lowering -/

/-- Extract all `T.sync_threads` statements from a `Statement` tree in program order. -/
def extractBarriersFuel : Nat → Statement → List Statement
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke `T.sync_threads _ => [s]
    | .branch _ yes no =>
      yes.flatMap (extractBarriersFuel fuel) ++ no.flatMap (extractBarriersFuel fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (extractBarriersFuel fuel)
    | _ => []

/-- Extract all `T.sync_threads` statements from an elaborated `Program`. -/
def extractBarriers (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ prim _ => prim.body.flatMap (extractBarriersFuel 32)
  | .direct proc => proc.body.flatMap (extractBarriersFuel 32)

/-- Lower a barrier statement through `Statement.syncOp` and signed `TileLangSync.blockBarrier`. -/
def lowerBlockBarrierStmt (s : Statement) (x : TileLangSync.Args) : Option Primitive.Instance :=
  match s.syncOp with
  | .ok .blockBarrier => TileLangSync.blockBarrier x
  | _ => none

theorem syncThreads_lower_tilelangSync (x : TileLangSync.Args) {c : Cta} {g t : Nat}
    (hi : x.issuer = .thread c g t) (he : 0 < x.epoch)
    (ht : 0 < x.threads) (hw : x.warps = (x.threads + 31) / 32) :
    lowerBlockBarrierStmt (.invoke `T.sync_threads []) x =
      some (Primitive.Instance.barrier
        (.bump ⟨.phase c (blockPhaseId x.named x.warps), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId x.named x.warps)) .ge (x.epoch * x.threads)
          (.atomic .cta .acquire)) Bool.false) := by
  have hsync : (Statement.invoke `T.sync_threads []).syncOp = .ok .blockBarrier := rfl
  simp only [lowerBlockBarrierStmt, hsync]
  exact TileLangSync.blockBarrier_eq x hi he ht hw

/-! ## 5. Direct AST-to-`List Protocol.Instr` Site Lowerer (via `#2595`/`#2655` `ScaleArgs` & `Cursor`) -/

private def posArgs (args : List Argument) : List Value :=
  args.filterMap fun | .pos v => some v | .keyword _ _ => none

private def kwArg? (key : Name) (args : List Argument) : Option Value :=
  args.findSome? fun | .keyword k v => if k == key then some v else none | _ => none

private def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun | .keyword k (.string s) => if k == key then some s else none | _ => none

/-- Extract the launch kernel body statements from a specialized `Program`. -/
def kernelBodyOf (p : Program) : Except String (List Statement) :=
  match p.definition with
  | .factory _ _ prim _ =>
    match prim.body with
    | [.kernel _ _ body] => .ok body
    | _ => .error "expected a single kernel launch in specialized prim_func"
  | .direct proc =>
    match proc.body.drop (Params.preludeOf proc.body).length with
    | [.kernel _ _ body, .ret _] => .ok body
    | _ => .error "expected a single eager kernel launch"

private def serialRangeFuel : Nat → Int → Int → Int → List Int
  | 0, _, _, _ => []
  | fuel + 1, cur, stop, step =>
    if cur < stop then cur :: serialRangeFuel fuel (cur + step) stop step else []

private def bindScalar (f : Expr.Frame) (n : Name) (v : Expr.Scalar) : Expr.Frame :=
  { f with names := (n, v) :: f.names }

private def lowerSerialList (step : Expr.Frame → Int → Except String (Expr.Frame × List Protocol.Instr)) :
    List Int → Expr.Frame → Except String (Expr.Frame × List Protocol.Instr)
  | [], f => .ok (f, [])
  | idxVal :: rest, f => do
    let (f1, ins1) ← step f idxVal
    let (f2, ins2) ← lowerSerialList step rest f1
    return (f2, ins1 ++ ins2)

private def lowerOneStmt (args : ScaleArgs) (issuer : Agent)
    (recurse : Expr.Frame → List Statement → Except String (Expr.Frame × List Protocol.Instr))
    (f : Expr.Frame) (s : Statement) : Except String (Expr.Frame × List Protocol.Instr) :=
  match s with
  | .assign (.variable n) v => do
    let sv ← evalScaleExpr args f v
    pure (bindScalar f n sv, [])
  | .assign (.index buf coords) rhs => do
    let r ← evalRegionOperand args f (.index buf coords)
    unless r.axes.isEmpty do throw "indexed assignment must target a single cell"
    let v ← evalScaleInt args f rhs
    let cell : MemCell := .of .int v
    let f1 : Expr.Frame := { f with memory := f.memory.putCell r.base cell }
    pure (f1, [.emit (.access .store r.base .plain) (.store cell)])
  | .branch cond yes no => do
    let .boolean b ← evalScaleExpr args f cond | throw "expected boolean branch condition"
    recurse f (if b then yes else no)
  | .loop [var] `T.serial loopArgs body => do
    let ps := posArgs loopArgs
    let (start, stop, step) ← match ps with
      | [eStop] => do
        let st ← evalScaleInt args f eStop
        pure ((0 : Int), st, (1 : Int))
      | [eStart, eStop] => do
        let sa ← evalScaleInt args f eStart
        let st ← evalScaleInt args f eStop
        pure (sa, st, (1 : Int))
      | [eStart, eStop, eStep] => do
        let sa ← evalScaleInt args f eStart
        let st ← evalScaleInt args f eStop
        let sp ← evalScaleInt args f eStep
        pure (sa, st, sp)
      | _ => throw "unsupported T.serial arity"
    unless 0 < step do throw "T.serial requires positive step"
    let vals := serialRangeFuel 64 start stop step
    lowerSerialList (fun curF idxVal => recurse (bindScalar curF var (.integer idxVal)) body) vals f
  | .invoke `T.sync_threads [] => do
    unless Cursor.site [] s do throw "T.sync_threads not classified as cursor site"
    match s.syncOp with
    | .ok .blockBarrier => pure (f, [])
    | _ => throw "T.sync_threads failed Statement.syncOp"
  | .invoke `T.put_block callArgs => do
    unless Cursor.site [] s do throw "T.put_block not classified as cursor site"
    let [srcExpr, dstExpr, countExpr] := posArgs callArgs
      | throw "T.put_block expects 3 positional arguments"
    let cnt ← evalScaleInt args f countExpr
    unless 0 ≤ cnt do throw "T.put_block requires non-negative count"
    let srcCells ← evalAddressRange args f srcExpr cnt.toNat
    let dstCells ← evalAddressRange args f dstExpr cnt.toNat
    let pe? ← match kwArg? `dst_pe callArgs with
      | some peExpr => some <$> evalPeerOperand args f peExpr
      | none => pure none
    let pArgs ← args.putArgs srcCells dstCells pe? issuer
    unless (Rows.TileScale.«put_block».instantiate pArgs).isSome do
      throw "T.put_block failed Rows.TileScale instantiation"
    pure (f, (pArgs.src.zip pArgs.dst).map fun (src, dst) => .copy src dst)
  | .invoke `T.st callArgs => do
    unless Cursor.site [] s do throw "T.st not classified as cursor site"
    let [targetExpr, valExpr] := posArgs callArgs
      | throw "T.st expects 2 positional arguments"
    let r ← evalRegionOperand args f targetExpr
    unless r.axes.isEmpty do throw "T.st must target a single cell"
    let v ← evalScaleInt args f valExpr
    unless 0 ≤ v do throw "T.st expects non-negative signal value"
    let sc := (kwString? `scope callArgs).getD "gpu"
    let sm := (kwString? `sem callArgs).getD "weak"
    let pe? ← match kwArg? `dst_pe callArgs with
      | some peExpr => some <$> evalPeerOperand args f peExpr
      | none => pure none
    let pArgs ← args.memArgs r.base pe? issuer
    let some (.lanes [[ev]]) := Scale.Mem.lower .tileScale71e7145 .st sc sm pArgs
      | throw s!"T.st failed Scale.Mem.lower (scope={sc}, sem={sm})"
    pure (f, [.emit ev (.store (.of .nat v.toNat))])
  | .invoke `T.wait_eq callArgs => do
    unless Cursor.site [] s do throw "T.wait_eq not classified as cursor site"
    let [targetExpr, valExpr] := posArgs callArgs
      | throw "T.wait_eq expects 2 positional arguments"
    let r ← evalRegionOperand args f targetExpr
    unless r.axes.isEmpty do throw "T.wait_eq must target a single cell"
    let v ← evalScaleInt args f valExpr
    unless 0 ≤ v do throw "T.wait_eq expects non-negative wait value"
    let sc := (kwString? `scope callArgs).getD "sys"
    let sm := (kwString? `semantics callArgs).getD "acquire"
    let pe? ← match kwArg? `peer callArgs with
      | some peExpr => some <$> evalPeerOperand args f peExpr
      | none => pure none
    let pArgs ← args.waitArgs r.base v.toNat pe? issuer
    let some (.events [ev]) := Scale.Comm.lowerWait .eq sc sm pArgs
      | throw s!"T.wait_eq failed Scale.Comm.lowerWait (scope={sc}, semantics={sm})"
    pure (f, [.emit ev .noValue])
  | _ => throw "unsupported statement in TileScale AST lowering"

/-- Lower a TileScale `Statement` list directly from its elaborated AST into `List Protocol.Instr`
using `#2595`/`#2655` `ScaleArgs`, `Cursor.site`, `evalScaleExpr`, `evalAddressRange`,
`evalRegionOperand`, `evalPeerOperand`, `ScaleArgs.putArgs`/`memArgs`/`waitArgs`,
`Scale.Mem.lower .tileScale71e7145`, `Scale.Comm.lowerWait .eq`, `Rows.TileScale.«put_block»`,
and `Statement.syncOp`. Every operand, target rank, wait value, store value, scope, and ordering
is resolved directly from the AST without caller-supplied duplicates. -/
def lowerStmts (args : ScaleArgs) (issuer : Agent) (fuel : Nat)
    (f : Expr.Frame) (stmts : List Statement) : Except String (Expr.Frame × List Protocol.Instr) :=
  match fuel, stmts with
  | 0, _ => .error "AST lowering fuel exhausted"
  | _ + 1, [] => .ok (f, [])
  | fuel + 1, s :: rest => do
    let (f', headInstrs) ← lowerOneStmt args issuer (lowerStmts args issuer fuel) f s
    let (f'', tailInstrs) ← lowerStmts args issuer fuel f' rest
    return (f'', headInstrs ++ tailInstrs)
termination_by structural fuel

/-- Lower a single actor `(rank, pid, threadCoord)` of a specialized `Program` directly through
`Program.accepted`, E-TS5 `noncoherentLoadsAccepted`, `ScaleArgs.ofProgram`, `ScaleArgs.toExecFrame`,
and `lowerStmts`. -/
def lowerProgramAgent (p : Program) (rank numRanks : Nat) (pid threadCoord : List Nat)
    (symm : RegionName → Bool) (issuer : Agent) (init : DistState) :
    Except String (List Protocol.Instr) := do
  unless p.accepted do throw "program outside admitted TileScale syntax"
  unless p.noncoherentLoadsAccepted do throw "program failed E-TS5 noncoherent-load check"
  let args ← ScaleArgs.ofProgram p rank numRanks pid threadCoord symm (support := supportConservative)
  let f0 ← args.toExecFrame init
  let body ← kernelBodyOf p
  let (_, instrs) ← lowerStmts args issuer 256 f0 body
  return instrs

/-! ### 5b. Structurally Recursive `Name`-Keyed Fuel Evaluator Bridge

`Expr.eval` and `lowerScaleQueries` use well-founded recursion on `sizeOf`, and `Lean.Name.toString`
calls the `@[extern]`/`partial` fast path `needsNoEscapeAsciiRest` which blocks kernel reduction
whenever `RegionName` strings are compared. The purely structural fuel evaluator below operates
directly over buffer `Name`s (`SymAddr`, `SymInstr`), an optional metadata oracle `metaRead`, and a
symmetric-buffer name list `symmNames`, avoiding both `WellFounded.fix` and `Lean.Name.toString`
during `decide +kernel`. `lowerProgramAgent_eq_of_checkSym` proves soundness directly against the
real `lowerProgramAgent` / `ScaleArgs.ofProgram` / `evalScaleExpr` semantics using only standard
Lean axioms (`#axiomsClean`). -/

/-- Symbolic physical address keyed by buffer `Name` (purely inductive equality in the kernel). -/
structure SymAddr where
  space : Space
  region : Name
  offset : Nat
  deriving DecidableEq

/-- Materialize a `SymAddr` to the exact `Addr` produced by `ScaleArgs.ofProgram`. -/
def SymAddr.toAddr (a : SymAddr) : Addr :=
  ⟨a.space, ⟨a.region.toString⟩, a.offset⟩

/-- Symbolic straight-line protocol instruction keyed by buffer `Name`. -/
inductive SymInstr where
  | copy (src dst : SymAddr)
  | store (p : SymAddr) (mode : Dist.Mode) (val : MemCell)
  | waitEq (p : SymAddr) (expected : Nat) (mode : Dist.Mode)

/-- Materialize a `SymInstr` to a `Protocol.Instr`. -/
def SymInstr.toInstr : SymInstr → Protocol.Instr
  | .copy s d => .copy s.toAddr d.toAddr
  | .store p m v => .emit (.access .store p.toAddr m) (.store v)
  | .waitEq p n m => .emit (.wait (.word p.toAddr) .eq n m) .noValue

/-- Decidable equality check for `.nat`/`.int`/`.bool` `MemCell`s. -/
def cellEq : MemCell → MemCell → Bool
  | ⟨.nat, a⟩, ⟨.nat, b⟩ => a == b
  | ⟨.int, a⟩, ⟨.int, b⟩ => a == b
  | ⟨.bool, a⟩, ⟨.bool, b⟩ => a == b
  | _, _ => Bool.false

theorem cellEq_sound {c1 c2 : MemCell} (h : cellEq c1 c2 = Bool.true) : c1 = c2 := by
  cases c1 with | mk d1 v1 =>
  cases c2 with | mk d2 v2 =>
  cases d1 <;> cases d2 <;> simp [cellEq] at h
  all_goals subst h; rfl

/-- Decidable equality check for `SymInstr` (zero `Lean.Name.toString` comparisons). -/
def symInstrEq : SymInstr → SymInstr → Bool
  | .copy s1 d1, .copy s2 d2 => (s1 == s2) && (d1 == d2)
  | .store p1 m1 v1, .store p2 m2 v2 => (p1 == p2) && (m1 == m2) && cellEq v1 v2
  | .waitEq p1 n1 m1, .waitEq p2 n2 m2 => (p1 == p2) && (n1 == n2) && (m1 == m2)
  | _, _ => Bool.false

theorem symInstrEq_sound {i1 i2 : SymInstr} (h : symInstrEq i1 i2 = Bool.true) : i1 = i2 := by
  cases i1 <;> cases i2 <;> try (simp [symInstrEq] at h; done)
  · simp only [symInstrEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨rfl, rfl⟩; rfl
  · simp only [symInstrEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨rfl, rfl⟩, hv⟩
    rw [cellEq_sound hv]
  · simp only [symInstrEq, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨rfl, rfl⟩, rfl⟩; rfl

/-- Decidable equality check for `List SymInstr`. -/
def symInstrListEq : List SymInstr → List SymInstr → Bool
  | [], [] => Bool.true
  | x :: xs, y :: ys => symInstrEq x y && symInstrListEq xs ys
  | _, _ => Bool.false

theorem symInstrListEq_sound {xs ys : List SymInstr} (h : symInstrListEq xs ys = Bool.true) :
    xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys with | nil => rfl | cons _ _ => cases h
  | cons x xs ih =>
    cases ys with
    | nil => cases h
    | cons y ys =>
      simp only [symInstrListEq, Bool.and_eq_true] at h
      rw [symInstrEq_sound h.1, ih h.2]

/-- Every tensor binding `(n, .region r)` in `args.tensors` has `.global rank` and `⟨n.toString⟩`. -/
def TensorsCanonical (rank : Nat) : List (Name × Expr.Scalar) → Prop
  | [] => True
  | (n, .region r) :: rest =>
    r.base.space = .global rank ∧ r.base.region = ⟨n.toString⟩ ∧ TensorsCanonical rank rest
  | _ :: _ => False

/-- Canonical-tensor and `symmetric` witness for a concrete `Program` launch (discharged by `rfl`
without forcing `Lean.Name.toString` or unfolding private `ScaleArgs` helpers). -/
def TensorsCanonicalOf (p : Program) (rank numRanks : Nat) (pid threadCoord : List Nat)
    (symm : RegionName → Bool) : Prop :=
  match ScaleArgs.ofProgramCore Bool.false p rank numRanks pid threadCoord symm
      (support := supportConservative) with
  | .ok args => args.symmetric = symm ∧ TensorsCanonical rank args.tensors
  | .error _ => False

private theorem tensorsCanonical_lookup {rank : Nat} :
    ∀ {ts : List (Name × Expr.Scalar)} (_ : TensorsCanonical rank ts)
      {buf : Name} {view : Expr.Region},
    ts.lookup buf = some (.region view) →
    view.base.space = .global rank ∧ view.base.region = ⟨buf.toString⟩
  | [], _, _, _, h => by cases h
  | (n, .region r) :: rest, ⟨hsp, hreg, hrest⟩, buf, view, h => by
    simp only [List.lookup] at h
    cases hbeq : (buf == n) with
    | «true» =>
      rw [hbeq] at h
      have hbn : buf = n := eq_of_beq hbeq
      subst hbn
      cases h
      exact ⟨hsp, hreg⟩
    | «false» =>
      rw [hbeq] at h
      exact tensorsCanonical_lookup hrest h
  | (_, .integer _) :: _, h, _, _, _ => False.elim h
  | (_, .int64 _) :: _, h, _, _, _ => False.elim h
  | (_, .boolean _) :: _, h, _, _, _ => False.elim h
  | (_, .float _ _) :: _, h, _, _, _ => False.elim h

private def NamesRel (rank : Nat) (metaRead : Name → Nat → Option Int)
    (names : List (Name × Expr.Scalar)) (f : Expr.Frame) : Prop :=
  f.names = names ∧
  (∀ buf off i, metaRead buf off = some i →
    (f.memory.cell ⟨.global rank, ⟨buf.toString⟩, off⟩).readAs .int = some i) ∧
  ∀ buf view, names.lookup buf = some (.region view) →
    view.base.space = .global rank ∧ view.base.region = ⟨buf.toString⟩

private theorem namesRel_bind_nonRegion {rank : Nat} {metaRead : Name → Nat → Option Int}
    {names : List (Name × Expr.Scalar)} {f : Expr.Frame}
    (hrel : NamesRel rank metaRead names f) (n : Name) {sv : Expr.Scalar}
    (hnr : ∀ r, sv ≠ .region r) :
    NamesRel rank metaRead ((n, sv) :: names) (bindScalar f n sv) := by
  refine ⟨by simp [bindScalar, hrel.1], hrel.2.1, fun buf view hlk => ?_⟩
  simp only [List.lookup] at hlk
  cases hbeq : (buf == n) with
  | «true» =>
    rw [hbeq] at hlk
    cases hlk
    exact False.elim (hnr view rfl)
  | «false» =>
    rw [hbeq] at hlk
    exact hrel.2.2 buf view hlk

/-- Metadata oracle soundness: whenever `metaRead buf off = some i`, `buf ∈ metaBufs` and
the initial state holds integer `i` at `⟨.global rank, ⟨buf.toString⟩, off⟩`. -/
def MetaSound (rank : Nat) (init : DistState) (metaBufs : List Name)
    (metaRead : Name → Nat → Option Int) : Prop :=
  (∀ buf off i, metaRead buf off = some i → buf ∈ metaBufs) ∧
  (∀ buf off i, metaRead buf off = some i →
    (init.cell ⟨.global rank, ⟨buf.toString⟩, off⟩).readAs .int = some i)

/-- Empty metadata oracle (for kernels that do not read metadata buffers in AST expressions). -/
def noMeta : Name → Nat → Option Int := fun _ _ => none

theorem noMeta_sound (rank : Nat) (init : DistState) : MetaSound rank init [] noMeta :=
  ⟨fun _ _ _ h => (nomatch h), fun _ _ _ h => (nomatch h)⟩

/-- Symmetric-name soundness: every `Name` in `symmNames` is marked symmetric by `symm`. -/
def SymmSound (symmNames : List Name) (symm : RegionName → Bool) : Prop :=
  ∀ n ∈ symmNames, symm ⟨n.toString⟩ = Bool.true

theorem symmSound_of_symmOfNames (ns : List Name) : SymmSound ns (symmOfNames ns) :=
  fun _ hn => symmOfNames_mem hn

private def evalPureIntScalar : Expr.Scalar → Except String Int
  | .integer i | .int64 i => .ok i
  | _ => .error "expected signed integer"

private def evalScaleQueryFuel (args : ScaleArgs) (callee : Name) (callArgs : List Argument) :
    Except String Expr.Scalar :=
  match callee, callArgs with
  | `T.get_rank, [] => .ok (.integer (Int.ofNat args.rank))
  | `T.get_num_ranks, [] => .ok (.integer (Int.ofNat args.numRanks))
  | `T.get_thread_binding, [.pos (.integer d)] =>
    if d < 3 then
      match args.threadCoord[d]? with
      | some c => .ok (.integer (Int.ofNat c))
      | none => .error "oob threadCoord"
    else .error "oob dim"
  | `T.get_block_binding, [.pos (.integer d)] =>
    if d < args.grid.length then
      match args.cta.pid[d]? with
      | some p => .ok (.integer (Int.ofNat p))
      | none => .error "oob pid"
    else .error "oob dim"
  | _, _ => .error "unsupported scale query"

private theorem evalScaleQueryFuel_sound {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame)
    {callee : Name} {callArgs : List Argument} {sc : Expr.Scalar}
    (h : evalScaleQueryFuel args callee callArgs = .ok sc) :
    evalScaleExpr args f (.call callee callArgs) = .ok sc := by
  unfold evalScaleQueryFuel at h
  split at h
  · cases h; exact evalScaleExpr_get_rank hv f
  · cases h; exact evalScaleExpr_get_num_ranks hv f
  · rename_i d
    split at h
    · rename_i hd
      have hci : d < args.threadCoord.length := by rw [hv.threadCoord_len]; exact hd
      rw [List.getElem?_eq_getElem hci] at h; cases h
      exact evalScaleExpr_get_thread_binding hv f hd
    · cases h
  · rename_i d
    split at h
    · rename_i hd
      have hpi : d < args.cta.pid.length := by rw [hv.pid_len]; exact hd
      rw [List.getElem?_eq_getElem hpi] at h; cases h
      exact evalScaleExpr_get_block_binding hv f hd
    · cases h
  · cases h

mutual
def evalPureExprFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) : Nat → Value → Except String Expr.Scalar
  | 0, _ => .error "expr fuel exhausted"
  | fuel + 1, v =>
    match v with
    | .integer n =>
      if n < 2^31 then .ok (.integer (Int.ofNat n)) else .error "literal outside signed int32"
    | .boolean b => .ok (.boolean b)
    | .ident n =>
      match names.lookup n with
      | some sc => .ok sc
      | none => .error s!"unbound name {n}"
    | .neg x => do
      let sx ← evalPureExprFuel args names metaRead fuel x
      match sx with
      | .integer i =>
        if -2^31 ≤ -i && -i < 2^31 then .ok (.integer (-i)) else .error "signed int32 overflow"
      | _ => .error "unsupported neg"
    | .not x => do
      let .boolean b ← evalPureExprFuel args names metaRead fuel x | .error "expected boolean"
      .ok (.boolean !b)
    | .binary .and x y => do
      let .boolean bx ← evalPureExprFuel args names metaRead fuel x | .error "expected boolean"
      let .boolean by_ ← evalPureExprFuel args names metaRead fuel y | .error "expected boolean"
      .ok (.boolean (bx && by_))
    | .binary .or x y => do
      let .boolean bx ← evalPureExprFuel args names metaRead fuel x | .error "expected boolean"
      let .boolean by_ ← evalPureExprFuel args names metaRead fuel y | .error "expected boolean"
      .ok (.boolean (bx || by_))
    | .binary op x y => do
      let sx ← evalPureExprFuel args names metaRead fuel x
      let sy ← evalPureExprFuel args names metaRead fuel y
      match sx, sy with
      | .integer a, .integer b =>
        match op with
        | .add => if -2^31 ≤ a + b && a + b < 2^31 then .ok (.integer (a + b)) else .error "overflow"
        | .sub => if -2^31 ≤ a - b && a - b < 2^31 then .ok (.integer (a - b)) else .error "overflow"
        | .mul => if -2^31 ≤ a * b && a * b < 2^31 then .ok (.integer (a * b)) else .error "overflow"
        | .floorDiv =>
          if b == 0 then .error "div0"
          else
            let q := if b > 0 then a / b else (-a) / (-b)
            if -2^31 ≤ q && q < 2^31 then .ok (.integer q) else .error "overflow"
        | .mod =>
          if b == 0 then .error "div0"
          else
            let q := if b > 0 then a / b else (-a) / (-b)
            let r := a - b * q
            if -2^31 ≤ r && r < 2^31 then .ok (.integer r) else .error "overflow"
        | .eq => .ok (.boolean (a == b))
        | .ne => .ok (.boolean (a != b))
        | .lt => .ok (.boolean (a < b))
        | .le => .ok (.boolean (a ≤ b))
        | .gt => .ok (.boolean (a > b))
        | .ge => .ok (.boolean (a ≥ b))
        | _ => .error "unsupported op"
      | .boolean a, .boolean b =>
        match op with
        | .eq => .ok (.boolean (a == b))
        | .ne => .ok (.boolean (a != b))
        | _ => .error "unsupported bool op"
      | _, _ => .error "unsupported operands"
    | .index buf coords => do
      let view ← match names.lookup buf with
        | some (.region r) => .ok r
        | _ => .error s!"unknown buffer {buf}"
      let subs ← evalSubscriptsFuel args names metaRead fuel coords
      let r ← view.select subs
      unless r.axes.isEmpty do .error "vector-valued slice load is unsupported"
      match r.dtype with
      | .int =>
        match metaRead buf r.base.offset with
        | some i =>
          .ok (if r.int64 then .int64 (Int64.ofInt i).toInt else .integer (Int32.ofInt i).toInt)
        | none => .error "buffer cell is not an integer"
      | _ => .error "unsupported buffer dtype"
    | .call callee callArgs => evalScaleQueryFuel args callee callArgs
    | _ => .error "unsupported expr in fuel evaluator"

def evalSubscriptsFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) :
    Nat → List Index → Except String (List Expr.Subscript)
  | 0, _ => .error "subscript fuel exhausted"
  | _ + 1, [] => .ok []
  | fuel + 1, .atIndex x :: xs => do
    let sx ← evalPureExprFuel args names metaRead fuel x
    let ix ← evalPureIntScalar sx
    let rest ← evalSubscriptsFuel args names metaRead fuel xs
    .ok (.point ix :: rest)
  | fuel + 1, .slice lo hi :: xs =>
    match lo with
    | none =>
      match hi with
      | none => do
        let rest ← evalSubscriptsFuel args names metaRead fuel xs
        .ok (.range none none :: rest)
      | some y => do
        let sy ← evalPureExprFuel args names metaRead fuel y
        let iy ← evalPureIntScalar sy
        let rest ← evalSubscriptsFuel args names metaRead fuel xs
        .ok (.range none (some iy) :: rest)
    | some x =>
      match hi with
      | none => do
        let sx ← evalPureExprFuel args names metaRead fuel x
        let ix ← evalPureIntScalar sx
        let rest ← evalSubscriptsFuel args names metaRead fuel xs
        .ok (.range (some ix) none :: rest)
      | some y => do
        let sx ← evalPureExprFuel args names metaRead fuel x
        let ix ← evalPureIntScalar sx
        let sy ← evalPureExprFuel args names metaRead fuel y
        let iy ← evalPureIntScalar sy
        let rest ← evalSubscriptsFuel args names metaRead fuel xs
        .ok (.range (some ix) (some iy) :: rest)
end

private theorem except_bind_eq_ok {α β : Type} {x : Except String α} {g : α → Except String β} {b : β} :
    (x >>= g) = .ok b ↔ ∃ a, x = .ok a ∧ g a = .ok b := by
  cases x <;> simp [Bind.bind, Except.bind]

private theorem eval_not_infinity {f : Expr.Frame} {d : Value} {sc : Expr.Scalar}
    (h : Expr.eval f (.call `T.infinity [.pos d]) = .ok sc) : False := by
  rw [Expr.eval.eq_def] at h
  cases h

private theorem except_bind_congr_left {α β : Type} {x y : Except String α} {k : α → Except String β}
    (h : x = y) : (x >>= k) = (y >>= k) := by rw [h]

private theorem eval_neg_int_of_ok {f : Expr.Frame} {x' : Value} {i : Int}
    (hevx : Expr.eval f x' = .ok (.integer i))
    (hrng : (-2^31 ≤ -i && -i < 2^31) = Bool.true) :
    Expr.eval f (.neg x') = .ok (.integer (-i)) := by
  have hneg : (if (-2^31 ≤ -i && -i < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer (-i))
      else Except.error "signed int32 overflow") = Except.ok (Expr.Scalar.integer (-i)) := by
    rw [if_pos hrng]
  cases x' with
  | call c as =>
    cases as with
    | cons a rest =>
      cases a with
      | pos d =>
        cases rest with
        | nil =>
          cases c with
          | anonymous | num _ _ =>
            rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg
          | str p s =>
            cases p with
            | str p2 s2 =>
              cases p2 with
              | anonymous =>
                by_cases hs2 : s2 = "T"
                · subst hs2
                  by_cases hs : s = "infinity"
                  · subst hs; exact False.elim (eval_not_infinity hevx)
                  · rw [Expr.eval.eq_def]
                    have hne : Name.str `T s ≠ `T.infinity := fun h => hs (by injection h)
                    simp [hne, hevx, bind, Except.bind]
                    exact hneg
                · rw [Expr.eval.eq_def]
                  have hne : Name.str (Name.str .anonymous s2) s ≠ `T.infinity := fun h =>
                    hs2 (by injection h with hp; injection hp)
                  simp [hne, hevx, bind, Except.bind]
                  exact hneg
              | _ => rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg
            | _ => rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg
        | cons _ _ => rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg
      | keyword _ _ => rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg
    | nil => rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg
  | _ =>
    rw [Expr.eval.eq_def]; simp only [hevx, bind, Except.bind]; exact hneg

private theorem evalPureExprFuel_sound_aux {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    (f : Expr.Frame) (hrel : NamesRel args.rank metaRead names f) :
    ∀ fuel,
      (∀ v sc, evalPureExprFuel args names metaRead fuel v = .ok sc →
        ∃ v', lowerScaleQueries args f v = .ok v' ∧ Expr.eval f v' = .ok sc) ∧
      (∀ coords subs, evalSubscriptsFuel args names metaRead fuel coords = .ok subs →
        ∃ coords', lowerScaleQueriesIndices args f coords = .ok coords' ∧
          Expr.subscripts f coords' = .ok subs) := by
  intro fuel
  induction fuel with
  | zero =>
    constructor
    · intro v sc h; cases h
    · intro coords subs h; cases h
  | succ fuel ih =>
    obtain ⟨ihV, ihC⟩ := ih
    constructor
    · intro v sc h
      cases v with
      | integer n =>
        simp only [evalPureExprFuel] at h
        split at h
        · rename_i hlt; cases h
          refine ⟨.integer n, by rw [lowerScaleQueries.eq_def], ?_⟩
          have hlt' : n < 2147483648 := by omega
          rw [Expr.eval.eq_def]; simp [hlt', bind, Except.bind, pure, Except.pure]
        · cases h
      | boolean b =>
        simp only [evalPureExprFuel] at h; cases h
        refine ⟨.boolean b, by rw [lowerScaleQueries.eq_def], ?_⟩
        rw [Expr.eval.eq_def]; rfl
      | ident n =>
        simp only [evalPureExprFuel] at h
        cases hlk : names.lookup n with
        | none => rw [hlk] at h; cases h
        | some s =>
          rw [hlk] at h; cases h
          refine ⟨.ident n, by rw [lowerScaleQueries.eq_def], ?_⟩
          rw [Expr.eval.eq_def]; simp [hrel.1, hlk, pure, Except.pure]
      | neg x =>
        simp only [evalPureExprFuel] at h
        obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
        obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
        cases sx with
        | integer i =>
          dsimp only at h1
          split at h1
          · rename_i hrng; cases h1
            refine ⟨.neg x', ?_, ?_⟩
            · rw [lowerScaleQueries.eq_def]; simp [hqx, bind, Except.bind, pure, Except.pure]
            · exact eval_neg_int_of_ok hevx hrng
          · cases h1
        | _ => cases h1
      | «not» x =>
        simp only [evalPureExprFuel] at h
        obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
        obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
        cases sx with
        | boolean b =>
          cases h1
          refine ⟨.not x', ?_, ?_⟩
          · rw [lowerScaleQueries.eq_def]; simp [hqx, bind, Except.bind, pure, Except.pure]
          · rw [Expr.eval.eq_def]; simp [hevx, bind, Except.bind]; rfl
        | _ => cases h1
      | binary op x y =>
        cases op with
        | «and» =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          cases sx with
          | boolean bx =>
            obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
            cases sy with
            | boolean by_ =>
              cases h2
              obtain ⟨x', hqx, hevx⟩ := ihV x (.boolean bx) hx
              obtain ⟨y', hqy, hevy⟩ := ihV y (.boolean by_) hy
              refine ⟨.binary .and x' y', ?_, ?_⟩
              · rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure]
              · rw [Expr.eval.eq_def]; dsimp only
                cases bx <;> simp [hevx, hevy, bind, Except.bind] <;> rfl
            | _ => cases h2
          | _ => cases h1
        | «or» =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          cases sx with
          | boolean bx =>
            obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
            cases sy with
            | boolean by_ =>
              cases h2
              obtain ⟨x', hqx, hevx⟩ := ihV x (.boolean bx) hx
              obtain ⟨y', hqy, hevy⟩ := ihV y (.boolean by_) hy
              refine ⟨.binary .or x' y', ?_, ?_⟩
              · rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure]
              · rw [Expr.eval.eq_def]; dsimp only
                cases bx <;> simp [hevx, hevy, bind, Except.bind] <;> rfl
            | _ => cases h2
          | _ => cases h1
        | add =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
          refine ⟨.binary .add x' y', by rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure], ?_⟩
          rw [Expr.eval.eq_def]; simp only [hevx, hevy, bind, Except.bind]
          cases sx <;> cases sy <;> try cases h2
          rename_i a b; dsimp only at h2
          split at h2
          · rename_i hok; cases h2
            change (if (-2^31 ≤ a + b && a + b < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer (a + b)) else Except.error "signed int32 overflow") = _
            rw [if_pos hok]
          · cases h2
        | sub =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
          refine ⟨.binary .sub x' y', by rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure], ?_⟩
          rw [Expr.eval.eq_def]; simp only [hevx, hevy, bind, Except.bind]
          cases sx <;> cases sy <;> try cases h2
          rename_i a b; dsimp only at h2
          split at h2
          · rename_i hok; cases h2
            change (if (-2^31 ≤ a - b && a - b < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer (a - b)) else Except.error "signed int32 overflow") = _
            rw [if_pos hok]
          · cases h2
        | mul =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
          refine ⟨.binary .mul x' y', by rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure], ?_⟩
          rw [Expr.eval.eq_def]; simp only [hevx, hevy, bind, Except.bind]
          cases sx <;> cases sy <;> try cases h2
          rename_i a b; dsimp only at h2
          split at h2
          · rename_i hok; cases h2
            change (if (-2^31 ≤ a * b && a * b < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer (a * b)) else Except.error "signed int32 overflow") = _
            rw [if_pos hok]
          · cases h2
        | floorDiv =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
          refine ⟨.binary .floorDiv x' y', by rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure], ?_⟩
          rw [Expr.eval.eq_def]; simp only [hevx, hevy, bind, Except.bind]
          cases sx <;> cases sy <;> try cases h2
          rename_i a b; dsimp only at h2
          by_cases hzero : (b == 0) = Bool.true
          · simp [hzero] at h2
          · simp only [hzero, Bool.false_eq_true, ↓reduceIte] at h2
            let q := if b > 0 then a / b else (-a) / (-b)
            by_cases hok : (-2^31 ≤ q && q < 2^31) = Bool.true
            · simp only [q, hok, ↓reduceIte, Except.ok.injEq] at h2; subst h2
              change (if (b == 0) = Bool.true then Except.error "integer division by zero" else
                if (-2^31 ≤ q && q < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer q) else Except.error "signed int32 overflow") = _
              rw [if_neg hzero, if_pos hok]
            · change (if (-2^31 ≤ q && q < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer q) else Except.error "overflow") = _ at h2
              rw [if_neg hok] at h2; cases h2
        | mod =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
          refine ⟨.binary .mod x' y', by rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure], ?_⟩
          rw [Expr.eval.eq_def]; simp only [hevx, hevy, bind, Except.bind]
          cases sx <;> cases sy <;> try cases h2
          rename_i a b; dsimp only at h2
          by_cases hzero : (b == 0) = Bool.true
          · simp [hzero] at h2
          · simp only [hzero, Bool.false_eq_true, ↓reduceIte] at h2
            let q := if b > 0 then a / b else (-a) / (-b)
            let r := a - b * q
            by_cases hok : (-2^31 ≤ r && r < 2^31) = Bool.true
            · simp only [r, q, hok, ↓reduceIte, Except.ok.injEq] at h2; subst h2
              change (if (b == 0) = Bool.true then Except.error "integer division by zero" else
                if (-2^31 ≤ r && r < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer r) else Except.error "signed int32 overflow") = _
              rw [if_neg hzero, if_pos hok]
            · change (if (-2^31 ≤ r && r < 2^31) = Bool.true then Except.ok (Expr.Scalar.integer r) else Except.error "overflow") = _ at h2
              rw [if_neg hok] at h2; cases h2
        | eq | ne | lt | le | gt | ge =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
          refine ⟨.binary _ x' y', by rw [lowerScaleQueries.eq_def]; simp [hqx, hqy, bind, Except.bind, pure, Except.pure]; rfl, ?_⟩
          rw [Expr.eval.eq_def]; simp only [hevx, hevy, bind, Except.bind]
          cases sx <;> cases sy <;> first | (cases h2; rfl) | cases h2
        | div | pow | xor =>
          simp only [evalPureExprFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sy, hy, h2⟩ := except_bind_eq_ok.1 h1
          cases sx <;> cases sy <;> cases h2
      | index buf coords =>
        simp only [evalPureExprFuel] at h
        cases hlk : names.lookup buf with
        | none => rw [hlk] at h; cases h
        | some s =>
          cases s with
          | region view =>
            rw [hlk] at h
            simp only [bind, Except.bind] at h
            obtain ⟨subs, hsubs, h1⟩ := except_bind_eq_ok.1 h
            obtain ⟨r, hr, h2⟩ := except_bind_eq_ok.1 h1
            obtain ⟨coords', hqc, hevc⟩ := ihC coords subs hsubs
            obtain ⟨hspV, hregV⟩ := hrel.2.2 buf view hlk
            obtain ⟨hspR, hregR, -⟩ := Expr.Region.select_base hr
            cases r with | mk rbase raxes rdt r64 =>
              cases raxes with
              | cons _ _ => simp at h2
              | nil =>
                cases rdt with
                | int =>
                  dsimp only at h2 hspR hregR
                  cases hrd : metaRead buf rbase.offset with
                  | none => rw [hrd] at h2; cases h2
                  | some i =>
                    rw [hrd] at h2; cases h2
                    have hbaseEq : rbase = ⟨.global args.rank, ⟨buf.toString⟩, rbase.offset⟩ := by
                      cases rbase; dsimp only at hspR hregR
                      rw [hspR, hspV, hregR, hregV]
                    have hcell : (f.memory.cell rbase).readAs .int = some i := by
                      rw [hbaseEq]
                      exact hrel.2.1 buf rbase.offset i hrd
                    refine ⟨.index buf coords', ?_, ?_⟩
                    · rw [lowerScaleQueries.eq_def]; simp [hqc, bind, Except.bind, pure, Except.pure]
                    · rw [Expr.eval.eq_def]
                      refine (except_bind_congr_left (y := .ok view) (by
                        change (match f.names.lookup buf with
                          | some (.region r) => Except.ok r
                          | _ => Except.error s!"unknown buffer {buf}") = .ok view
                        rw [hrel.1, hlk])).trans ?_
                      dsimp only [bind, Except.bind]
                      rw [hevc]; dsimp only [bind, Except.bind]
                      rw [hr]; dsimp only [bind, Except.bind]
                      show (do
                        let cell := f.memory.cell rbase
                        let some k := cell.readAs .int | Except.error "buffer cell is not an integer"
                        Except.ok (if r64 then Expr.Scalar.int64 (Int64.ofInt k).toInt else Expr.Scalar.integer (Int32.ofInt k).toInt)) = _
                      dsimp only
                      rw [hcell]
                | _ => cases h2
          | _ => rw [hlk] at h; cases h
      | call callee callArgs =>
        simp only [evalPureExprFuel] at h
        have heq := evalScaleQueryFuel_sound hv f h
        unfold evalScaleExpr at heq
        exact except_bind_eq_ok.1 heq
      | _ => simp only [evalPureExprFuel] at h; cases h
    · intro coords subs h
      cases coords with
      | nil =>
        simp only [evalSubscriptsFuel] at h; cases h
        refine ⟨[], by rw [lowerScaleQueriesIndices.eq_def], by rw [Expr.subscripts.eq_def]; rfl⟩
      | cons idx rest =>
        cases idx with
        | atIndex x =>
          simp only [evalSubscriptsFuel] at h
          obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨ix, hix, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨rs, hrs, h3⟩ := except_bind_eq_ok.1 h2
          cases h3
          obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
          obtain ⟨rest', hqr, hevr⟩ := ihC rest rs hrs
          refine ⟨.atIndex x' :: rest', ?_, ?_⟩
          · rw [lowerScaleQueriesIndices.eq_def]; simp [hqx, hqr, bind, Except.bind, pure, Except.pure]
          · rw [Expr.subscripts.eq_def]
            simp only [hevx, hevr, bind, Except.bind]
            cases sx <;> simp [evalPureIntScalar] at hix
            all_goals subst hix; rfl
        | slice lo hi =>
          simp only [evalSubscriptsFuel] at h
          cases lo with
          | none =>
            cases hi with
            | none =>
              obtain ⟨rs, hrs, h1⟩ := except_bind_eq_ok.1 h; cases h1
              obtain ⟨rest', hqr, hevr⟩ := ihC rest rs hrs
              refine ⟨.slice none none :: rest', ?_, ?_⟩
              · rw [lowerScaleQueriesIndices.eq_def]; simp [hqr, bind, Except.bind, pure, Except.pure]
              · rw [Expr.subscripts.eq_def]; simp [hevr, bind, Except.bind, pure, Except.pure]
            | some y =>
              obtain ⟨sy, hy, h1⟩ := except_bind_eq_ok.1 h
              obtain ⟨iy, hiy, h2⟩ := except_bind_eq_ok.1 h1
              obtain ⟨rs, hrs, h3⟩ := except_bind_eq_ok.1 h2; cases h3
              obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
              obtain ⟨rest', hqr, hevr⟩ := ihC rest rs hrs
              refine ⟨.slice none (some y') :: rest', ?_, ?_⟩
              · rw [lowerScaleQueriesIndices.eq_def]; simp [hqy, hqr, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
              · rw [Expr.subscripts.eq_def]; simp only [hevy, hevr, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
                cases sy <;> simp [evalPureIntScalar] at hiy
                all_goals subst hiy; rfl
          | some x =>
            cases hi with
            | none =>
              obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
              obtain ⟨ix, hix, h2⟩ := except_bind_eq_ok.1 h1
              obtain ⟨rs, hrs, h3⟩ := except_bind_eq_ok.1 h2; cases h3
              obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
              obtain ⟨rest', hqr, hevr⟩ := ihC rest rs hrs
              refine ⟨.slice (some x') none :: rest', ?_, ?_⟩
              · rw [lowerScaleQueriesIndices.eq_def]; simp [hqx, hqr, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
              · rw [Expr.subscripts.eq_def]; simp only [hevx, hevr, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
                cases sx <;> simp [evalPureIntScalar] at hix
                all_goals subst hix; rfl
            | some y =>
              obtain ⟨sx, hx, h1⟩ := except_bind_eq_ok.1 h
              obtain ⟨ix, hix, h2⟩ := except_bind_eq_ok.1 h1
              obtain ⟨sy, hy, h3⟩ := except_bind_eq_ok.1 h2
              obtain ⟨iy, hiy, h4⟩ := except_bind_eq_ok.1 h3
              obtain ⟨rs, hrs, h5⟩ := except_bind_eq_ok.1 h4; cases h5
              obtain ⟨x', hqx, hevx⟩ := ihV x sx hx
              obtain ⟨y', hqy, hevy⟩ := ihV y sy hy
              obtain ⟨rest', hqr, hevr⟩ := ihC rest rs hrs
              refine ⟨.slice (some x') (some y') :: rest', ?_, ?_⟩
              · rw [lowerScaleQueriesIndices.eq_def]; simp [hqx, hqy, hqr, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
              · rw [Expr.subscripts.eq_def]; simp only [hevx, hevy, hevr, bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
                cases sx <;> simp [evalPureIntScalar] at hix
                all_goals (cases sy <;> simp [evalPureIntScalar] at hiy; all_goals (subst hix; subst hiy; rfl))

theorem evalPureExprFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {fuel : Nat} {v : Value} {sc : Expr.Scalar}
    (h : evalPureExprFuel args names metaRead fuel v = .ok sc) :
    evalScaleExpr args f v = .ok sc := by
  obtain ⟨v', hq, hev⟩ := (evalPureExprFuel_sound_aux hv f hrel fuel).1 v sc h
  unfold evalScaleExpr
  rw [hq]; exact hev

def evalPureIntFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) (fuel : Nat) (v : Value) : Except String Int := do
  evalPureIntScalar (← evalPureExprFuel args names metaRead fuel v)

theorem evalPureIntFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {fuel : Nat} {v : Value} {i : Int}
    (h : evalPureIntFuel args names metaRead fuel v = .ok i) :
    evalScaleInt args f v = .ok i := by
  obtain ⟨sc, hsc, hi⟩ := except_bind_eq_ok.1 h
  unfold evalScaleInt
  rw [evalPureExprFuel_sound hv hrel hsc]
  cases sc <;> simp [evalPureIntScalar] at hi
  all_goals subst hi; rfl

def evalScaleSubscriptsFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) (fuel : Nat) :
    List Index → Except String (List Expr.Subscript)
  | [] => .ok []
  | .atIndex x :: xs => do
    return .point (← evalPureIntFuel args names metaRead fuel x) ::
      (← evalScaleSubscriptsFuel args names metaRead fuel xs)
  | .slice lo hi :: xs =>
    match lo with
    | none =>
      match hi with
      | none => do
        return .range none none :: (← evalScaleSubscriptsFuel args names metaRead fuel xs)
      | some y => do
        let j ← evalPureIntFuel args names metaRead fuel y
        return .range none (some j) :: (← evalScaleSubscriptsFuel args names metaRead fuel xs)
    | some x =>
      match hi with
      | none => do
        let i ← evalPureIntFuel args names metaRead fuel x
        return .range (some i) none :: (← evalScaleSubscriptsFuel args names metaRead fuel xs)
      | some y => do
        let i ← evalPureIntFuel args names metaRead fuel x
        let j ← evalPureIntFuel args names metaRead fuel y
        return .range (some i) (some j) :: (← evalScaleSubscriptsFuel args names metaRead fuel xs)

theorem evalScaleSubscriptsFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {fuel : Nat} {xs : List Index}
    {subs : List Expr.Subscript}
    (h : evalScaleSubscriptsFuel args names metaRead fuel xs = .ok subs) :
    evalScaleSubscripts args f xs = .ok subs := by
  induction xs generalizing subs with
  | nil => cases h; rfl
  | cons idx xs ih =>
    cases idx with
    | atIndex x =>
      simp only [evalScaleSubscriptsFuel] at h
      obtain ⟨i, hi, h1⟩ := except_bind_eq_ok.1 h
      obtain ⟨rs, hrs, h2⟩ := except_bind_eq_ok.1 h1
      cases h2
      simp [evalScaleSubscripts, evalPureIntFuel_sound hv hrel hi, ih hrs,
        bind, Except.bind, pure, Except.pure]
    | slice lo hi =>
      simp only [evalScaleSubscriptsFuel] at h
      cases lo with
      | none =>
        cases hi with
        | none =>
          obtain ⟨rs, hrs, h1⟩ := except_bind_eq_ok.1 h; cases h1
          simp [evalScaleSubscripts, ih hrs, bind, Except.bind, pure, Except.pure]
        | some y =>
          obtain ⟨j, hj, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨rs, hrs, h2⟩ := except_bind_eq_ok.1 h1; cases h2
          simp [evalScaleSubscripts, evalPureIntFuel_sound hv hrel hj, ih hrs,
            bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
      | some x =>
        cases hi with
        | none =>
          obtain ⟨i, hi', h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨rs, hrs, h2⟩ := except_bind_eq_ok.1 h1; cases h2
          simp [evalScaleSubscripts, evalPureIntFuel_sound hv hrel hi', ih hrs,
            bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
        | some y =>
          obtain ⟨i, hi', h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨j, hj, h2⟩ := except_bind_eq_ok.1 h1
          obtain ⟨rs, hrs, h3⟩ := except_bind_eq_ok.1 h2; cases h3
          simp [evalScaleSubscripts, evalPureIntFuel_sound hv hrel hi',
            evalPureIntFuel_sound hv hrel hj, ih hrs,
            bind, Except.bind, pure, Except.pure, Functor.map, Except.map]

/-- Evaluate a region operand returning `(bufName, selectedRegion)` so `bufName` stays symbolic. -/
def evalRegionOperandSymFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) (fuel : Nat) :
    Value → Except String (Name × Expr.Region)
  | .ident n =>
    match names.lookup n with
    | some (.region r) => .ok (n, r)
    | _ => .error s!"unknown buffer {n}"
  | .index n coords => do
    let r ← match names.lookup n with
      | some (.region r) => .ok r
      | _ => .error s!"unknown buffer {n}"
    let sel ← r.select (← evalScaleSubscriptsFuel args names metaRead fuel coords)
    return (n, sel)
  | _ => .error "expected a buffer name or indexed view"

theorem evalRegionOperandSymFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {fuel : Nat} {v : Value} {buf : Name} {r : Expr.Region}
    (h : evalRegionOperandSymFuel args names metaRead fuel v = .ok (buf, r)) :
    evalRegionOperand args f v = .ok r ∧
    r.base.space = .global args.rank ∧
    r.base = (SymAddr.mk r.base.space buf r.base.offset).toAddr := by
  cases v with
  | ident n =>
    simp only [evalRegionOperandSymFuel] at h
    cases hlk : names.lookup n with
    | none => rw [hlk] at h; cases h
    | some sc =>
      cases sc with
      | region view =>
        rw [hlk] at h; cases h
        obtain ⟨hsp, hreg⟩ := hrel.2.2 buf r hlk
        refine ⟨by simp [evalRegionOperand, hrel.1, hlk], hsp, ?_⟩
        cases r with | mk b _ _ _ => cases b; simp [SymAddr.toAddr] at hreg ⊢; exact hreg
      | _ => rw [hlk] at h; cases h
  | index n coords =>
    simp only [evalRegionOperandSymFuel] at h
    cases hlk : names.lookup n with
    | none => rw [hlk] at h; cases h
    | some sc =>
      cases sc with
      | region view =>
        rw [hlk] at h
        simp only [bind, Except.bind, pure, Except.pure] at h
        obtain ⟨subs, hsubs, h1⟩ := except_bind_eq_ok.1 h
        obtain ⟨sel, hsel, h2⟩ := except_bind_eq_ok.1 h1
        cases h2
        obtain ⟨hspV, hregV⟩ := hrel.2.2 buf view hlk
        obtain ⟨hspS, hregS, -⟩ := Expr.Region.select_base hsel
        refine ⟨by simp [evalRegionOperand, hrel.1, hlk,
          evalScaleSubscriptsFuel_sound hv hrel hsubs, hsel, bind, Except.bind],
          by rw [hspS, hspV], ?_⟩
        cases r with | mk b _ _ _ =>
          cases b; dsimp only at hregS
          simp [SymAddr.toAddr, hregS, hregV]
      | _ => rw [hlk] at h; cases h
  | _ => cases h

/-- Evaluate `T.address_of(buf[...])` returning `(bufName, startAddr, view)`. -/
def evalAddressOfWithRegionSymFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) (fuel : Nat) :
    Value → Except String (Name × Addr × Expr.Region)
  | .call `T.address_of [.pos (.index buf coords)] =>
    if coords.isEmpty then .error "T.address_of requires at least one element index"
    else match names.lookup buf with
      | some (.region view) => do
        let idx ← coords.mapM fun
          | .atIndex x => do
            let i ← evalPureIntFuel args names metaRead fuel x
            if 0 ≤ i then .ok i.toNat else .error "T.address_of: negative element index"
          | .slice .. => .error "T.address_of does not admit slice subscripts"
        let selected ← view.select (idx.map fun i => Expr.Subscript.point (Int.ofNat i))
        if selected.axes.isEmpty then .ok (buf, selected.base, view)
        else .error "T.address_of must select a single element"
      | _ => .error s!"T.address_of: unknown buffer {buf}"
  | _ => .error "expected T.address_of(buf[...])"

private theorem mapM_addrIdx_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f) {fuel : Nat} :
    ∀ (coords : List Index) (idx : List Nat),
    coords.mapM (fun
      | .atIndex x => do
        let i ← evalPureIntFuel args names metaRead fuel x
        if 0 ≤ i then .ok i.toNat else .error "T.address_of: negative element index"
      | .slice .. => .error "T.address_of does not admit slice subscripts") = .ok idx →
    coords.mapM (fun
      | .atIndex x => do
        let i ← evalScaleInt args f x
        if 0 ≤ i then .ok i.toNat else .error "T.address_of: negative element index"
      | .slice .. => .error "T.address_of does not admit slice subscripts") = .ok idx := by
  intro coords
  induction coords with
  | nil => intro idx h; cases h; rfl
  | cons c cs ih =>
    intro idx h
    cases c with
    | slice _ _ => simp [List.mapM_cons, bind, Except.bind] at h
    | atIndex x =>
      simp only [List.mapM_cons] at h ⊢
      obtain ⟨n0, hn0, hrest⟩ := except_bind_eq_ok.1 h
      obtain ⟨i, hi, hni⟩ := except_bind_eq_ok.1 hn0
      obtain ⟨rest, hr, hcons⟩ := except_bind_eq_ok.1 hrest
      cases hcons
      have hih := ih rest hr
      simp only [evalPureIntFuel_sound hv hrel hi, bind, Except.bind, pure, Except.pure] at hih ⊢
      rw [hni]; dsimp only
      rw [hih]

theorem evalAddressOfWithRegionSymFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {fuel : Nat} {v : Value} {buf : Name} {start : Addr} {view : Expr.Region}
    (h : evalAddressOfWithRegionSymFuel args names metaRead fuel v = .ok (buf, start, view)) :
    evalAddressOfWithRegion args f v = .ok (start, view) ∧
    start.space = view.base.space ∧
    start.region = view.base.region ∧
    view.base.region = ⟨buf.toString⟩ := by
  unfold evalAddressOfWithRegionSymFuel at h
  split at h
  · rename_i buf' coords
    cases hne : coords.isEmpty with
    | «true» => simp [hne] at h
    | «false» =>
      simp only [hne, Bool.false_eq_true, ↓reduceIte] at h
      cases hlk : names.lookup buf' with
      | none => rw [hlk] at h; cases h
      | some sc =>
        cases sc with
        | region view' =>
          rw [hlk] at h
          obtain ⟨idx, hidx, h1⟩ := except_bind_eq_ok.1 h
          obtain ⟨sel, hsel, h2⟩ := except_bind_eq_ok.1 h1
          cases hax : sel.axes.isEmpty with
          | «false» => simp [hax] at h2
          | «true» =>
            simp only [hax, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at h2
            rcases h2 with ⟨rfl, rfl, rfl⟩
            have hmap := mapM_addrIdx_sound hv hrel coords idx hidx
            obtain ⟨hspS, hregS, -⟩ := Expr.Region.select_base hsel
            obtain ⟨-, hregV⟩ := hrel.2.2 buf' view' hlk
            refine ⟨?_, hspS, hregS, hregV⟩
            unfold evalAddressOfWithRegion
            simp only [hne, Bool.false_eq_true, ↓reduceIte, hrel.1, hlk]
            refine (except_bind_congr_left hmap).trans ?_
            dsimp only [bind, Except.bind]
            rw [hsel]; simp [hax, bind, Except.bind]
        | _ => rw [hlk] at h; cases h
  · cases h

/-- Dense cell range check omitting the redundant `start.region != view.base.region` comparison
(guaranteed equal by `Expr.Region.select_base`), returning symbolic `List SymAddr`. -/
def denseCellRangeSym (buf : Name) (view : Expr.Region) (start : Addr) (count : Nat) :
    Except String (List SymAddr) :=
  if view.layout != (Expr.denseAxes view.extents).map (fun ax => (ax.extent, ax.stride)) then
    .error "contiguous address range requires a dense row-major buffer"
  else if view.base.offset ≤ start.offset ∧
      start.offset + count ≤ view.base.offset + view.extents.prod then
    .ok ((List.range count).map fun k => ⟨start.space, buf, start.offset + k⟩)
  else .error "address range extends outside buffer bounds"

theorem denseCellRangeSym_sound {buf : Name} {view : Expr.Region} {start : Addr}
    {count : Nat} {cells : List SymAddr}
    (hsp : start.space = view.base.space)
    (hreg : start.region = view.base.region)
    (hbuf : view.base.region = ⟨buf.toString⟩)
    (h : denseCellRangeSym buf view start count = .ok cells) :
    denseCellRange view start count = .ok (cells.map SymAddr.toAddr) := by
  unfold denseCellRangeSym at h
  unfold denseCellRange
  split at h
  · cases h
  · rename_i hlay
    have hsame : (start.space != view.base.space || start.region != view.base.region) = Bool.false := by
      simp [hsp, hreg]
    simp only [hlay, ↓reduceIte, hsame, Bool.false_eq_true]
    split at h
    · rename_i hbd
      cases h
      rw [if_pos hbd]
      simp only [Except.ok.injEq, List.map_map]
      apply List.map_congr_left
      intro k _
      cases start with | mk sp reg off =>
        dsimp only at hreg
        simp [SymAddr.toAddr, Function.comp_def, hreg, hbuf]
    · cases h

def evalAddressRangeSymFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) (fuel : Nat) (addrExpr : Value) (count : Nat) :
    Except String (List SymAddr) := do
  let (buf, start, view) ← evalAddressOfWithRegionSymFuel args names metaRead fuel addrExpr
  denseCellRangeSym buf view start count

theorem evalAddressRangeSymFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {fuel : Nat} {addrExpr : Value} {count : Nat} {cells : List SymAddr}
    (h : evalAddressRangeSymFuel args names metaRead fuel addrExpr count = .ok cells) :
    evalAddressRange args f addrExpr count = .ok (cells.map SymAddr.toAddr) := by
  obtain ⟨⟨buf, start, view⟩, ha, hd⟩ := except_bind_eq_ok.1 h
  obtain ⟨ha', hsp, hreg, hbuf⟩ := evalAddressOfWithRegionSymFuel_sound hv hrel ha
  unfold evalAddressRange
  rw [ha']
  exact denseCellRangeSym_sound hsp hreg hbuf hd

/-- Purely symbolic peer resolution using `symmNames : List Name` (zero `Name.toString` evaluation). -/
def resolvePeSym (args : ScaleArgs) (symmNames : List Name) (sa : SymAddr) (pe : Option Int) :
    Except String SymAddr :=
  match pe with
  | none | some (-1) =>
    let localOK := match sa.space with
      | .global r => r == args.rank
      | s => s.cta? == some args.cta
    if localOK then .ok sa else .error "local address is not accessible to this CTA"
  | some k =>
    if k < 0 then .error "invalid negative peer rank"
    else if !(k.toNat < args.numRanks) then .error "peer rank outside world size"
    else if sa.space != .global args.rank then
      .error "peer mapping requires a global address on the local rank"
    else if symmNames.contains sa.region then
      .ok { sa with space := .global k.toNat }
    else .error "peer mapping requires a symmetric-heap region"

theorem resolvePeSym_sound {args : ScaleArgs} {symmNames : List Name}
    (hsym : SymmSound symmNames args.symmetric) {sa sa' : SymAddr} {pe : Option Int}
    (h : resolvePeSym args symmNames sa pe = .ok sa') :
    resolvePeAddr args sa.toAddr pe = .ok sa'.toAddr := by
  have hlocal :
      (let localOK := match sa.space with
         | .global r => r == args.rank
         | s => s.cta? == some args.cta
       if localOK then Except.ok sa else Except.error "local address is not accessible to this CTA") = .ok sa' →
      (let localOK := match sa.toAddr.space with
         | .global r => r == args.rank
         | s => s.cta? == some args.cta
       if localOK then Except.ok sa.toAddr else Except.error "local address is not accessible to this CTA") =
        .ok sa'.toAddr := by
    intro hloc
    dsimp only [SymAddr.toAddr] at hloc ⊢
    cases hb : (match sa.space with | .global r => r == args.rank | s => s.cta? == some args.cta) with
    | «false» => simp [hb] at hloc
    | «true» => simp only [hb, ↓reduceIte, Except.ok.injEq] at hloc ⊢; subst hloc; rfl
  cases pe with
  | none => exact hlocal h
  | some k =>
    by_cases hm1 : k = -1
    · subst hm1; exact hlocal h
    · unfold resolvePeSym at h
      unfold resolvePeAddr
      have hne : some k ≠ some (-1 : Int) := fun heq => hm1 (Option.some.inj heq)
      simp only [resolvePeSym, resolvePeAddr] at h ⊢
      have hsym_k :
          (if k < 0 then Except.error "invalid negative peer rank"
           else if !(k.toNat < args.numRanks) then Except.error "peer rank outside world size"
           else if sa.space != .global args.rank then
             Except.error "peer mapping requires a global address on the local rank"
           else if symmNames.contains sa.region then
             Except.ok { sa with space := .global k.toNat }
           else Except.error "peer mapping requires a symmetric-heap region") = Except.ok sa' := by
        cases k with
        | ofNat n => exact h
        | negSucc m =>
          cases m with
          | zero => exact False.elim (hm1 rfl)
          | succ m' => exact h
      have hnotNeg : ¬(k < 0) := by
        intro hlt; simp [hlt] at hsym_k
      simp only [hnotNeg, ↓reduceIte] at hsym_k
      by_cases hlt : k.toNat < args.numRanks
      · rw [if_neg (by simp [hlt])] at hsym_k
        by_cases hsp : sa.space = .global args.rank
        · rw [if_neg (by simp [hsp])] at hsym_k
          cases hmem : symmNames.contains sa.region with
          | «false» => rw [hmem] at hsym_k; simp at hsym_k
          | «true» =>
            rw [hmem] at hsym_k
            simp only [↓reduceIte, Except.ok.injEq] at hsym_k
            subst hsym_k
            have hin : sa.region ∈ symmNames := List.mem_of_elem_eq_true hmem
            have hmap : mapPeerAddr args sa.toAddr k.toNat =
                .ok ({ sa with space := .global k.toNat }).toAddr :=
              mapPeerAddr_eq_ok_iff.2 ⟨hlt, hsp, hsym sa.region hin, rfl⟩
            cases k with
            | ofNat n => simpa [hnotNeg] using hmap
            | negSucc m =>
              cases m with
              | zero => exact False.elim (hm1 rfl)
              | succ m' => exact False.elim (hnotNeg (Int.negSucc_lt_zero _))
        · simp [hsp] at hsym_k
      · simp [hlt] at hsym_k

private theorem mapM_resolvePeSym_sound {args : ScaleArgs} {symmNames : List Name}
    (hsym : SymmSound symmNames args.symmetric) (pe : Option Int) :
    ∀ (xs ys : List SymAddr),
      xs.mapM (fun sa => resolvePeSym args symmNames sa pe) = .ok ys →
      (xs.map SymAddr.toAddr).mapM (fun p => resolvePeAddr args p pe) =
        .ok (ys.map SymAddr.toAddr) := by
  intro xs
  induction xs with
  | nil => intro ys h; cases h; rfl
  | cons x xs ih =>
    intro ys h
    simp only [List.mapM_cons] at h
    obtain ⟨y, hy, h1⟩ := except_bind_eq_ok.1 h
    obtain ⟨rest, hr, h2⟩ := except_bind_eq_ok.1 h1
    cases h2
    simp only [List.map_cons, List.mapM_cons, resolvePeSym_sound hsym hy, ih rest hr,
      bind, Except.bind, pure, Except.pure]

/-- Explicit `Dist.Mode` for `Scale.Mem.lower .tileScale71e7145 .st sc sm`. -/
private def stMode71e7145 (sc sm : String) : Option Dist.Mode :=
  match sc, sm with
  | "sys", "release" => some (.atomic .sys .release)
  | "gpu", "release" => some (.atomic .gpu .release)
  | "sys", "relaxed" => some (.atomic .sys .relaxed)
  | "gpu", "relaxed" => some (.atomic .gpu .relaxed)
  | "sys", "weak" | "sys", "volatile" | "gpu", "weak" | "gpu", "volatile"
  | "cta", "weak" | "cta", "volatile" | "cta", "relaxed" | "cta", "release" => some .plain
  | _, _ => none

private theorem stMode71e7145_sound {sc sm : String} {m : Dist.Mode}
    (h : stMode71e7145 sc sm = some m) (pArgs : Primitive.Args)
    (hcells : pArgs.cells = [pArgs.word]) :
    Scale.Mem.lower .tileScale71e7145 .st sc sm pArgs =
      some (.lanes [[.access .store pArgs.word m]]) := by
  cases pArgs with | mk issuer cells src dst word value targetRank cuda cmp =>
    dsimp only at hcells; subst hcells
    unfold stMode71e7145 at h
    split at h <;> cases h <;> rfl

private def updateMemRead (rd : Name → Nat → Option Int)
    (targetBuf : Name) (targetOff : Nat) (val : Int) (b : Name) (o : Nat) : Option Int :=
  if b == targetBuf && o == targetOff then some val
  else if atomicNamesNeCheck targetBuf b || (b == targetBuf && o != targetOff) then rd b o
  else none

private def lowerSerialListSym
    (step : List (Name × Expr.Scalar) → (Name → Nat → Option Int) → Int →
      Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr)) :
    List Int → List (Name × Expr.Scalar) → (Name → Nat → Option Int) →
    Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr)
  | [], ns, rd => .ok (ns, rd, [])
  | idxVal :: rest, ns, rd => do
    let (ns1, rd1, ins1) ← step ns rd idxVal
    let (ns2, rd2, ins2) ← lowerSerialListSym step rest ns1 rd1
    return (ns2, rd2, ins1 ++ ins2)

private def isRegionScalar : Expr.Scalar → Bool
  | .region _ => Bool.true
  | _ => Bool.false

private def evalKwPeFuel (args : ScaleArgs) (names : List (Name × Expr.Scalar))
    (metaRead : Name → Nat → Option Int) (key : Name) (callArgs : List Argument) :
    Except String (Option Int) :=
  match kwArg? key callArgs with
  | some peExpr => some <$> evalPureIntFuel args names metaRead 32 peExpr
  | none => pure none

private theorem evalKwPeFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {names : List (Name × Expr.Scalar)} {metaRead : Name → Nat → Option Int}
    {f : Expr.Frame} (hrel : NamesRel args.rank metaRead names f)
    {key : Name} {callArgs : List Argument} {pe? : Option Int}
    (h : evalKwPeFuel args names metaRead key callArgs = .ok pe?) :
    (kwArg? key callArgs = none ∧ pe? = none) ∨
    (∃ peExpr pv, kwArg? key callArgs = some peExpr ∧ pe? = some pv ∧
      evalPeerOperand args f peExpr = .ok pv) := by
  unfold evalKwPeFuel at h
  cases hkw : kwArg? key callArgs with
  | none =>
    rw [hkw] at h; cases h; exact Or.inl ⟨rfl, rfl⟩
  | some peExpr =>
    rw [hkw] at h; dsimp only at h
    cases hpv : evalPureIntFuel args names metaRead 32 peExpr with
    | error _ => rw [hpv] at h; cases h
    | ok pv =>
      rw [hpv] at h
      simp only [Functor.map, Except.map, Except.ok.injEq] at h
      subst h
      exact Or.inr ⟨peExpr, pv, rfl, rfl, evalPureIntFuel_sound hv hrel hpv⟩

private def lowerOneStmtSymFuel (args : ScaleArgs) (symmNames : List Name)
    (recurse : List (Name × Expr.Scalar) → (Name → Nat → Option Int) → List Statement →
      Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr))
    (names : List (Name × Expr.Scalar)) (rd : Name → Nat → Option Int) (s : Statement) :
    Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr) :=
  match s with
  | .assign (.variable n) v => do
    let sv ← evalPureExprFuel args names rd 32 v
    if isRegionScalar sv then throw "scalar assignment cannot bind a region"
    else pure ((n, sv) :: names, rd, [])
  | .assign (.index buf coords) rhs => do
    let (buf', r) ← evalRegionOperandSymFuel args names rd 32 (.index buf coords)
    unless r.axes.isEmpty do throw "indexed assignment must target a single cell"
    let v ← evalPureIntFuel args names rd 32 rhs
    let rd' := updateMemRead rd buf' r.base.offset v
    pure (names, rd', [.store ⟨r.base.space, buf', r.base.offset⟩ .plain (.of .int v)])
  | .branch cond yes no => do
    let .boolean b ← evalPureExprFuel args names rd 32 cond
      | throw "expected boolean branch condition"
    recurse names rd (if b then yes else no)
  | .loop [var] `T.serial loopArgs body => do
    let ps := posArgs loopArgs
    let (start, stop, step) ← match ps with
      | [eStop] => do
        let st ← evalPureIntFuel args names rd 32 eStop
        pure ((0 : Int), st, (1 : Int))
      | [eStart, eStop] => do
        let sa ← evalPureIntFuel args names rd 32 eStart
        let st ← evalPureIntFuel args names rd 32 eStop
        pure (sa, st, (1 : Int))
      | [eStart, eStop, eStep] => do
        let sa ← evalPureIntFuel args names rd 32 eStart
        let st ← evalPureIntFuel args names rd 32 eStop
        let sp ← evalPureIntFuel args names rd 32 eStep
        pure (sa, st, sp)
      | _ => throw "unsupported T.serial arity"
    unless 0 < step do throw "T.serial requires positive step"
    let vals := serialRangeFuel 64 start stop step
    lowerSerialListSym (fun curNs curRd idxVal => recurse ((var, .integer idxVal) :: curNs) curRd body) vals names rd
  | .invoke `T.sync_threads [] => do
    unless Cursor.site [] s do throw "T.sync_threads not classified as cursor site"
    match s.syncOp with
    | .ok .blockBarrier => pure (names, rd, [])
    | _ => throw "T.sync_threads failed Statement.syncOp"
  | .invoke `T.put_block callArgs => do
    unless Cursor.site [] s do throw "T.put_block not classified as cursor site"
    let [srcExpr, dstExpr, countExpr] := posArgs callArgs
      | throw "T.put_block expects 3 positional arguments"
    let cnt ← evalPureIntFuel args names rd 32 countExpr
    unless 0 ≤ cnt do throw "T.put_block requires non-negative count"
    let srcCells ← evalAddressRangeSymFuel args names rd 32 srcExpr cnt.toNat
    let dstCells ← evalAddressRangeSymFuel args names rd 32 dstExpr cnt.toNat
    let pe? ← evalKwPeFuel args names rd `dst_pe callArgs
    if srcCells.length != dstCells.length then throw "put source and destination lengths differ"
    else do
      let src' ← srcCells.mapM fun p => resolvePeSym args symmNames p none
      let dst' ← dstCells.mapM fun p => resolvePeSym args symmNames p pe?
      pure (names, rd, (src'.zip dst').map fun (src, dst) => .copy src dst)
  | .invoke `T.st callArgs => do
    unless Cursor.site [] s do throw "T.st not classified as cursor site"
    let [targetExpr, valExpr] := posArgs callArgs
      | throw "T.st expects 2 positional arguments"
    let (buf, r) ← evalRegionOperandSymFuel args names rd 32 targetExpr
    unless r.axes.isEmpty do throw "T.st must target a single cell"
    let v ← evalPureIntFuel args names rd 32 valExpr
    unless 0 ≤ v do throw "T.st expects non-negative signal value"
    let sc := (kwString? `scope callArgs).getD "gpu"
    let sm := (kwString? `sem callArgs).getD "weak"
    let pe? ← evalKwPeFuel args names rd `dst_pe callArgs
    let target ← resolvePeSym args symmNames ⟨r.base.space, buf, r.base.offset⟩ pe?
    let some mode := stMode71e7145 sc sm
      | throw s!"T.st failed Scale.Mem.lower (scope={sc}, sem={sm})"
    pure (names, rd, [.store target mode (.of .nat v.toNat)])
  | .invoke `T.wait_eq callArgs => do
    unless Cursor.site [] s do throw "T.wait_eq not classified as cursor site"
    let [targetExpr, valExpr] := posArgs callArgs
      | throw "T.wait_eq expects 2 positional arguments"
    let (buf, r) ← evalRegionOperandSymFuel args names rd 32 targetExpr
    unless r.axes.isEmpty do throw "T.wait_eq must target a single cell"
    let v ← evalPureIntFuel args names rd 32 valExpr
    unless 0 ≤ v do throw "T.wait_eq expects non-negative wait value"
    let sc := (kwString? `scope callArgs).getD "sys"
    let sm := (kwString? `semantics callArgs).getD "acquire"
    let pe? ← evalKwPeFuel args names rd `peer callArgs
    let target ← resolvePeSym args symmNames ⟨r.base.space, buf, r.base.offset⟩ pe?
    let some cm := Scale.Comm.waitMode sc sm
      | throw s!"T.wait_eq failed Scale.Comm.lowerWait (scope={sc}, semantics={sm})"
    pure (names, rd, [.waitEq target v.toNat (Ordering.cuda.mode cm)])
  | _ => throw "unsupported statement in TileScale AST lowering"

def lowerStmtsSymFuel (args : ScaleArgs) (symmNames : List Name) (fuel : Nat)
    (names : List (Name × Expr.Scalar)) (rd : Name → Nat → Option Int) (stmts : List Statement) :
    Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr) :=
  match fuel, stmts with
  | 0, _ => .error "AST lowering fuel exhausted"
  | _ + 1, [] => .ok (names, rd, [])
  | fuel + 1, s :: rest => do
    let (ns', rd', headInstrs) ← lowerOneStmtSymFuel args symmNames
      (lowerStmtsSymFuel args symmNames fuel) names rd s
    let (ns'', rd'', tailInstrs) ← lowerStmtsSymFuel args symmNames fuel ns' rd' rest
    return (ns'', rd'', headInstrs ++ tailInstrs)
termination_by structural fuel

private theorem mapM_eq_ok_length {α β : Type} {f : α → Except String β} {xs : List α} {ys : List β}
    (h : xs.mapM f = .ok ys) : ys.length = xs.length := by
  induction xs generalizing ys with
  | nil => cases h; rfl
  | cons x xs ih =>
    simp only [List.mapM_cons] at h
    obtain ⟨y, _, h1⟩ := except_bind_eq_ok.1 h
    obtain ⟨rest, hr, h2⟩ := except_bind_eq_ok.1 h1
    cases h2; simp [ih hr]

private theorem zip_map_toAddr (xs ys : List SymAddr) :
    ((xs.map SymAddr.toAddr).zip (ys.map SymAddr.toAddr)).map (fun (s, d) => Protocol.Instr.copy s d) =
      ((xs.zip ys).map fun (s, d) => SymInstr.copy s d).map SymInstr.toInstr := by
  induction xs generalizing ys with
  | nil => rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      simp only [List.map_cons, List.zip_cons_cons, SymInstr.toInstr, ih ys]

private theorem lowerSerialListSym_sound {rank : Nat}
    {step1 : List (Name × Expr.Scalar) → (Name → Nat → Option Int) → Int →
      Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr)}
    {step2 : Expr.Frame → Int → Except String (Expr.Frame × List Protocol.Instr)}
    (hstep : ∀ ns rd f i ns' rd' ins, NamesRel rank rd ns f → step1 ns rd i = .ok (ns', rd', ins) →
      ∃ f', NamesRel rank rd' ns' f' ∧ step2 f i = .ok (f', ins.map SymInstr.toInstr)) :
    ∀ vals ns rd f ns' rd' ins, NamesRel rank rd ns f →
      lowerSerialListSym step1 vals ns rd = .ok (ns', rd', ins) →
      ∃ f', NamesRel rank rd' ns' f' ∧
        lowerSerialList step2 vals f = .ok (f', ins.map SymInstr.toInstr) := by
  intro vals
  induction vals with
  | nil =>
    intro ns rd f ns' rd' ins hrel h; cases h
    exact ⟨f, hrel, rfl⟩
  | cons v vs ih =>
    intro ns rd f ns' rd' ins hrel h
    obtain ⟨⟨ns1, rd1, ins1⟩, h1, h2⟩ := except_bind_eq_ok.1 h
    obtain ⟨⟨ns2, rd2, ins2⟩, h3, h4⟩ := except_bind_eq_ok.1 h2
    cases h4
    obtain ⟨f1, hrel1, hs1⟩ := hstep ns rd f v ns1 rd1 ins1 hrel h1
    obtain ⟨f2, hrel2, hs2⟩ := ih ns1 rd1 f1 ns' rd' ins2 hrel1 h3
    refine ⟨f2, hrel2, ?_⟩
    simp only [lowerSerialList, hs1, hs2, List.map_append, bind, Except.bind, pure, Except.pure]

private theorem lowerOneStmtSymFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {symmNames : List Name} (hsym : SymmSound symmNames args.symmetric)
    {issuer : Agent}
    {rec1 : List (Name × Expr.Scalar) → (Name → Nat → Option Int) → List Statement →
      Except String (List (Name × Expr.Scalar) × (Name → Nat → Option Int) × List SymInstr)}
    {rec2 : Expr.Frame → List Statement → Except String (Expr.Frame × List Protocol.Instr)}
    (hrec : ∀ ns rd f ss ns' rd' ins, NamesRel args.rank rd ns f → rec1 ns rd ss = .ok (ns', rd', ins) →
      ∃ f', NamesRel args.rank rd' ns' f' ∧ rec2 f ss = .ok (f', ins.map SymInstr.toInstr))
    {ns : List (Name × Expr.Scalar)} {rd : Name → Nat → Option Int} {f : Expr.Frame} {s : Statement}
    {ns' : List (Name × Expr.Scalar)} {rd' : Name → Nat → Option Int} {ins : List SymInstr}
    (hrel : NamesRel args.rank rd ns f)
    (hs : lowerOneStmtSymFuel args symmNames rec1 ns rd s = .ok (ns', rd', ins)) :
    ∃ f', NamesRel args.rank rd' ns' f' ∧
      lowerOneStmt args issuer rec2 f s = .ok (f', ins.map SymInstr.toInstr) := by
  cases s with
  | assign dst rhs =>
    cases dst with
    | «variable» n =>
      unfold lowerOneStmtSymFuel at hs; unfold lowerOneStmt
      obtain ⟨sv, hsv, h1⟩ := except_bind_eq_ok.1 hs
      cases hreg : isRegionScalar sv with
      | «true» => simp [hreg] at h1
      | «false» =>
        simp only [hreg, Bool.false_eq_true, ↓reduceIte, pure, Except.pure, Except.ok.injEq,
          Prod.mk.injEq] at h1
        rcases h1 with ⟨rfl, rfl, rfl⟩
        have hnr : ∀ r, sv ≠ .region r := by
          intro r heq; subst heq; cases hreg
        refine ⟨bindScalar f n sv, namesRel_bind_nonRegion hrel n hnr, ?_⟩
        simp [evalPureExprFuel_sound hv hrel hsv, bind, Except.bind, pure, Except.pure]
    | index buf coords =>
      unfold lowerOneStmtSymFuel at hs; unfold lowerOneStmt
      obtain ⟨⟨buf', r⟩, hr, h1⟩ := except_bind_eq_ok.1 hs
      obtain ⟨hrReal, hspEq, hbaseEq⟩ := evalRegionOperandSymFuel_sound hv hrel hr
      cases hax : r.axes.isEmpty with
      | «false» =>
        simp only [hax, Bool.false_eq_true, ↓reduceIte, bind, Except.bind,
          MonadExceptOf.throw] at h1
        cases h1
      | «true» =>
        simp only [hax, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h1
        obtain ⟨v, hv', h2⟩ := except_bind_eq_ok.1 h1
        cases h2
        let cell : MemCell := .of .int v
        let f1 : Expr.Frame := { f with memory := f.memory.putCell r.base cell }
        have hrel1 : NamesRel args.rank (updateMemRead rd buf' r.base.offset v) ns f1 := by
          refine ⟨hrel.1, fun mb off i hmr => ?_, hrel.2.2⟩
          unfold updateMemRead at hmr
          by_cases hsame : (mb == buf' && off == r.base.offset) = Bool.true
          · simp only [hsame, ↓reduceIte, Option.some.injEq] at hmr
            subst hmr
            simp only [Bool.and_eq_true, beq_iff_eq] at hsame
            rcases hsame with ⟨rfl, rfl⟩
            have haddrEq : (⟨.global args.rank, ⟨mb.toString⟩, r.base.offset⟩ : Addr) = r.base := by
              rw [hbaseEq, hspEq]; rfl
            change ((f.memory.putCell r.base cell).cell ⟨.global args.rank, ⟨mb.toString⟩, r.base.offset⟩).readAs .int = some v
            rw [haddrEq, DistState.cell_putCell]
            rfl
          · simp only [hsame, ↓reduceIte] at hmr
            by_cases hne : (atomicNamesNeCheck buf' mb || (mb == buf' && off != r.base.offset)) = Bool.true
            · simp only [hne, ↓reduceIte] at hmr
              have haddrNe : (⟨.global args.rank, ⟨mb.toString⟩, off⟩ : Addr) ≠ r.base := by
                intro heq
                simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hne
                rcases hne with hregChk | ⟨-, hoffNe⟩
                · have hregNe := atomicNamesNeCheck_sound hregChk
                  have hregEq : (⟨mb.toString⟩ : RegionName) = r.base.region := congrArg Addr.region heq
                  rw [hbaseEq] at hregEq
                  exact hregNe hregEq.symm
                · exact hoffNe (congrArg Addr.offset heq)
              change ((f.memory.putCell r.base cell).cell ⟨.global args.rank, ⟨mb.toString⟩, off⟩).readAs .int = some i
              rw [DistState.cell_putCell_ne f.memory haddrNe cell]
              exact hrel.2.1 mb off i hmr
            · simp only [hne, ↓reduceIte] at hmr; cases hmr
        refine ⟨f1, hrel1, ?_⟩
        simp only [hrReal, hax, ↓reduceIte,
          evalPureIntFuel_sound hv hrel hv', bind, Except.bind, pure, Except.pure,
          List.map_cons, List.map_nil, SymInstr.toInstr, ← hbaseEq]
        rfl
    | _ => simp [lowerOneStmtSymFuel] at hs
  | branch cond yes no =>
    unfold lowerOneStmtSymFuel at hs; unfold lowerOneStmt
    obtain ⟨sc, hsc, h1⟩ := except_bind_eq_ok.1 hs
    cases sc with
    | boolean b =>
      obtain ⟨f', hrel', hr⟩ := hrec ns rd f (if b then yes else no) ns' rd' ins hrel h1
      exact ⟨f', hrel', by simp [evalPureExprFuel_sound hv hrel hsc, hr, bind, Except.bind]⟩
    | _ => cases h1
  | loop vars iter loopArgs body =>
    cases vars with
    | nil => simp [lowerOneStmtSymFuel] at hs
    | cons var vs =>
      cases vs with
      | cons _ _ => simp [lowerOneStmtSymFuel] at hs
      | nil =>
        by_cases hser : iter = `T.serial
        · subst hser
          simp only [lowerOneStmtSymFuel] at hs; simp only [lowerOneStmt]
          have hstep : ∀ curNs curRd curF (idxVal : Int) resNs resRd resIns,
              NamesRel args.rank curRd curNs curF →
              rec1 ((var, .integer idxVal) :: curNs) curRd body = .ok (resNs, resRd, resIns) →
              ∃ f', NamesRel args.rank resRd resNs f' ∧
                rec2 (bindScalar curF var (.integer idxVal)) body = .ok (f', resIns.map SymInstr.toInstr) :=
            fun curNs curRd curF idxVal resNs resRd resIns hr0 h0 =>
              hrec _ curRd _ body resNs resRd resIns (namesRel_bind_nonRegion hr0 var (fun _ h => by cases h)) h0
          match hpa : posArgs loopArgs with
          | [eStop] =>
            simp only [hpa] at hs ⊢
            obtain ⟨st, hst, h1⟩ := except_bind_eq_ok.1 hs
            simp only [show (0 : Int) < 1 by decide, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h1
            obtain ⟨f', hrel', hser'⟩ := lowerSerialListSym_sound hstep _ ns rd f ns' rd' ins hrel h1
            exact ⟨f', hrel', by simp [evalPureIntFuel_sound hv hrel hst,
              show (0 : Int) < 1 by decide, hser', bind, Except.bind, pure, Except.pure]⟩
          | [eStart, eStop] =>
            simp only [hpa] at hs ⊢
            obtain ⟨sa, hsa, h1⟩ := except_bind_eq_ok.1 hs
            obtain ⟨st, hst, h2⟩ := except_bind_eq_ok.1 h1
            simp only [show (0 : Int) < 1 by decide, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h2
            obtain ⟨f', hrel', hser'⟩ := lowerSerialListSym_sound hstep _ ns rd f ns' rd' ins hrel h2
            exact ⟨f', hrel', by simp [evalPureIntFuel_sound hv hrel hsa,
              evalPureIntFuel_sound hv hrel hst,
              show (0 : Int) < 1 by decide, hser', bind, Except.bind, pure, Except.pure]⟩
          | [eStart, eStop, eStep] =>
            simp only [hpa] at hs ⊢
            obtain ⟨sa, hsa, h1⟩ := except_bind_eq_ok.1 hs
            obtain ⟨st, hst, h2⟩ := except_bind_eq_ok.1 h1
            obtain ⟨sp0, hsp0, h3⟩ := except_bind_eq_ok.1 h2
            by_cases hpos : (0 : Int) < sp0
            · simp only [hpos, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h3
              obtain ⟨f', hrel', hser'⟩ := lowerSerialListSym_sound hstep _ ns rd f ns' rd' ins hrel h3
              exact ⟨f', hrel', by simp [evalPureIntFuel_sound hv hrel hsa,
                evalPureIntFuel_sound hv hrel hst, evalPureIntFuel_sound hv hrel hsp0,
                hpos, hser', bind, Except.bind, pure, Except.pure]⟩
            · simp only [bind, Except.bind, pure, Except.pure, hpos, ↓reduceIte,
                throwThe, MonadExceptOf.throw] at h3
              cases h3
          | [] | _ :: _ :: _ :: _ :: _ => simp [hpa, bind, Except.bind] at hs
        · cases iter with
          | anonymous | num _ _ => simp [lowerOneStmtSymFuel] at hs
          | str p s =>
            cases p with
            | str p2 s2 =>
              cases p2 with
              | anonymous =>
                by_cases h1 : s2 = "T" ∧ s = "serial"
                · rcases h1 with ⟨rfl, rfl⟩; exact False.elim (hser rfl)
                · cases Decidable.em (s2 = "T") with
                  | inl hs2 => subst hs2; have hne : s ≠ "serial" := fun h => h1 ⟨rfl, h⟩; simp [lowerOneStmtSymFuel, hne] at hs
                  | inr hs2 => simp [lowerOneStmtSymFuel, hs2] at hs
              | _ => simp [lowerOneStmtSymFuel] at hs
            | _ => simp [lowerOneStmtSymFuel] at hs
  | invoke callee callArgs =>
    by_cases hsy : callee = `T.sync_threads ∧ callArgs = []
    · rcases hsy with ⟨rfl, rfl⟩
      simp only [lowerOneStmtSymFuel] at hs
      have hsync : (Statement.invoke `T.sync_threads []).syncOp = .ok .blockBarrier := rfl
      have hcs : Cursor.site [] (.invoke `T.sync_threads []) = Bool.true := rfl
      simp only [hcs, not_true_eq_false, ↓reduceIte, hsync, bind, Except.bind, pure, Except.pure,
        Except.ok.injEq, Prod.mk.injEq] at hs
      rcases hs with ⟨rfl, rfl, rfl⟩
      exact ⟨f, hrel, by simp [lowerOneStmt, hcs, hsync, bind, Except.bind, pure, Except.pure]⟩
    · by_cases hpb : callee = `T.put_block
      · subst hpb
        simp only [lowerOneStmtSymFuel] at hs; simp only [lowerOneStmt]
        have hcs : Cursor.site [] (.invoke `T.put_block callArgs) = Bool.true := rfl
        simp only [hcs, not_true_eq_false, ↓reduceIte, bind, Except.bind, pure, Except.pure] at hs ⊢
        match hpa : posArgs callArgs with
        | [srcExpr, dstExpr, countExpr] =>
          simp only [hpa] at hs ⊢
          obtain ⟨cnt, hcnt, h1⟩ := except_bind_eq_ok.1 hs
          split at h1
          · rename_i hnn
            obtain ⟨sc, hsc, h2⟩ := except_bind_eq_ok.1 h1
            obtain ⟨dc, hdc, h3⟩ := except_bind_eq_ok.1 h2
            obtain ⟨pe?, hpe, h4⟩ := except_bind_eq_ok.1 h3
            have hpeReal := evalKwPeFuel_sound hv hrel hpe
            by_cases hlen : sc.length = dc.length
            · simp only [hlen, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h4
              obtain ⟨src', hsrc', h5⟩ := except_bind_eq_ok.1 h4
              obtain ⟨dst', hdst', h6⟩ := except_bind_eq_ok.1 h5
              cases h6
              have hsrcMap := mapM_resolvePeSym_sound hsym none sc src' hsrc'
              have hdstMap := mapM_resolvePeSym_sound hsym pe? dc dst' hdst'
              have hlenOut : (src'.map SymAddr.toAddr).length = (dst'.map SymAddr.toAddr).length := by
                simp [mapM_eq_ok_length hsrc', mapM_eq_ok_length hdst', hlen]
              let word0 := (dst'.map SymAddr.toAddr).headD ⟨.global args.rank, ⟨""⟩, 0⟩
              let tr0 := match word0.space with | .global r => r | _ => args.rank
              let pArgs : Primitive.Args := {
                issuer := issuer, cells := dst'.map SymAddr.toAddr,
                src := src'.map SymAddr.toAddr, dst := dst'.map SymAddr.toAddr,
                word := word0, targetRank := tr0
              }
              have hputArgs : args.putArgs (sc.map SymAddr.toAddr) (dc.map SymAddr.toAddr) pe? issuer =
                  .ok pArgs := by
                unfold ScaleArgs.putArgs
                simp only [List.length_map, hlen, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
                  hsrcMap, hdstMap, bind, Except.bind, pure, Except.pure]
                rfl
              have hinst : (Rows.TileScale.«put_block».instantiate pArgs).isSome = Bool.true := by
                have hci := (Scale.Comm.copy_lane_eq_ld_st Rows.TileScale.«put_block»
                  (by simp [Scale.Comm.copyRows]) pArgs hlenOut).1
                simp [hci]
              refine ⟨f, hrel, ?_⟩
              rcases hpeReal with ⟨hkw, rfl⟩ | ⟨peExpr, pv, hkw, rfl, hpv⟩
              · simp only [evalPureIntFuel_sound hv hrel hcnt, hnn, ↓reduceIte,
                  evalAddressRangeSymFuel_sound hv hrel hsc,
                  evalAddressRangeSymFuel_sound hv hrel hdc,
                  hkw, hputArgs, hinst, not_true_eq_false, bind, Except.bind, pure, Except.pure]
                exact congrArg (Except.ok ∘ (f, ·)) (zip_map_toAddr src' dst')
              · simp only [evalPureIntFuel_sound hv hrel hcnt, hnn, ↓reduceIte,
                  evalAddressRangeSymFuel_sound hv hrel hsc,
                  evalAddressRangeSymFuel_sound hv hrel hdc,
                  hkw, hpv, Functor.map, Except.map, hputArgs, hinst, not_true_eq_false,
                  bind, Except.bind, pure, Except.pure]
                exact congrArg (Except.ok ∘ (f, ·)) (zip_map_toAddr src' dst')
            · simp [hlen] at h4
          · cases h1
        | [] | [_] | [_, _] | _ :: _ :: _ :: _ :: _ => simp [hpa] at hs
      · by_cases hst : callee = `T.st
        · subst hst
          simp only [lowerOneStmtSymFuel] at hs; simp only [lowerOneStmt]
          have hcs : Cursor.site [] (.invoke `T.st callArgs) = Bool.true := rfl
          simp only [hcs, not_true_eq_false, ↓reduceIte, bind, Except.bind, pure, Except.pure] at hs ⊢
          match hpa : posArgs callArgs with
          | [targetExpr, valExpr] =>
            simp only [hpa] at hs ⊢
            obtain ⟨⟨buf, r⟩, hr, h1⟩ := except_bind_eq_ok.1 hs
            obtain ⟨hrReal, _, hbaseEq⟩ := evalRegionOperandSymFuel_sound hv hrel hr
            cases hax : r.axes.isEmpty with
            | «false» => simp [hax] at h1
            | «true» =>
              simp only [hax, not_true_eq_false, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h1
              obtain ⟨v, hv', h2⟩ := except_bind_eq_ok.1 h1
              split at h2
              · rename_i hnn
                obtain ⟨pe?, hpe, h3⟩ := except_bind_eq_ok.1 h2
                have hpeReal := evalKwPeFuel_sound hv hrel hpe
                obtain ⟨target, ht, h4⟩ := except_bind_eq_ok.1 h3
                cases hmd : stMode71e7145 ((kwString? `scope callArgs).getD "gpu")
                    ((kwString? `sem callArgs).getD "weak") with
                | none => simp [hmd] at h4
                | some mode =>
                  simp only [hmd, Except.ok.injEq, Prod.mk.injEq] at h4
                  rcases h4 with ⟨rfl, rfl, rfl⟩
                  have hresPe : resolvePeAddr args r.base pe? = .ok target.toAddr := by
                    rw [hbaseEq]; exact resolvePeSym_sound hsym ht
                  let tr0 := match target.toAddr.space with | .global r => r | _ => args.rank
                  let pArgs : Primitive.Args := {
                    issuer := issuer, cells := [target.toAddr], src := [], dst := [],
                    word := target.toAddr, targetRank := tr0
                  }
                  have hmemArgs : args.memArgs r.base pe? issuer = .ok pArgs := by
                    unfold ScaleArgs.memArgs
                    rw [hresPe]; rfl
                  have hlow := stMode71e7145_sound hmd pArgs rfl
                  refine ⟨f, hrel, ?_⟩
                  rcases hpeReal with ⟨hkw, rfl⟩ | ⟨peExpr, pv, hkw, rfl, hpv⟩
                  · simp only [hrReal, hax, not_true_eq_false, ↓reduceIte,
                      evalPureIntFuel_sound hv hrel hv', hnn, hkw, hmemArgs, hlow,
                      bind, Except.bind, pure, Except.pure]
                    rfl
                  · simp only [hrReal, hax, not_true_eq_false, ↓reduceIte,
                      evalPureIntFuel_sound hv hrel hv', hnn, hkw, hpv, Functor.map, Except.map,
                      hmemArgs, hlow, bind, Except.bind, pure, Except.pure]
                    rfl
              · cases h2
          | [] | [_] | _ :: _ :: _ :: _ => simp [hpa] at hs
        · by_cases hw : callee = `T.wait_eq
          · subst hw
            simp only [lowerOneStmtSymFuel] at hs; simp only [lowerOneStmt]
            have hcs : Cursor.site [] (.invoke `T.wait_eq callArgs) = Bool.true := rfl
            simp only [hcs, not_true_eq_false, ↓reduceIte, bind, Except.bind, pure, Except.pure] at hs ⊢
            match hpa : posArgs callArgs with
            | [targetExpr, valExpr] =>
              simp only [hpa] at hs ⊢
              obtain ⟨⟨buf, r⟩, hr, h1⟩ := except_bind_eq_ok.1 hs
              obtain ⟨hrReal, _, hbaseEq⟩ := evalRegionOperandSymFuel_sound hv hrel hr
              cases hax : r.axes.isEmpty with
              | «false» => simp [hax] at h1
              | «true» =>
                simp only [hax, not_true_eq_false, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h1
                obtain ⟨v, hv', h2⟩ := except_bind_eq_ok.1 h1
                split at h2
                · rename_i hnn
                  obtain ⟨pe?, hpe, h3⟩ := except_bind_eq_ok.1 h2
                  have hpeReal := evalKwPeFuel_sound hv hrel hpe
                  obtain ⟨target, ht, h4⟩ := except_bind_eq_ok.1 h3
                  cases hcm : Scale.Comm.waitMode ((kwString? `scope callArgs).getD "sys")
                      ((kwString? `semantics callArgs).getD "acquire") with
                  | none => simp [hcm] at h4
                  | some cm =>
                    simp only [hcm, Except.ok.injEq, Prod.mk.injEq] at h4
                    rcases h4 with ⟨rfl, rfl, rfl⟩
                    have hresPe : resolvePeAddr args r.base pe? = .ok target.toAddr := by
                      rw [hbaseEq]; exact resolvePeSym_sound hsym ht
                    let tr0 := match target.toAddr.space with | .global r => r | _ => args.rank
                    let pArgs : Primitive.Args := {
                      issuer := issuer, cells := [target.toAddr], src := [], dst := [],
                      word := target.toAddr, value := v.toNat, targetRank := tr0
                    }
                    have hwaitArgs : args.waitArgs r.base v.toNat pe? issuer = .ok pArgs := by
                      unfold ScaleArgs.waitArgs
                      rw [hresPe]; rfl
                    have hlow := Scale.Comm.lowerWait_eq hcm .eq pArgs
                    refine ⟨f, hrel, ?_⟩
                    rcases hpeReal with ⟨hkw, rfl⟩ | ⟨peExpr, pv, hkw, rfl, hpv⟩
                    · simp only [hrReal, hax, not_true_eq_false, ↓reduceIte,
                        evalPureIntFuel_sound hv hrel hv', hnn, hkw, hwaitArgs, hlow,
                        bind, Except.bind, pure, Except.pure]
                      rfl
                    · simp only [hrReal, hax, not_true_eq_false, ↓reduceIte,
                        evalPureIntFuel_sound hv hrel hv', hnn, hkw, hpv, Functor.map, Except.map,
                        hwaitArgs, hlow, bind, Except.bind, pure, Except.pure]
                      rfl
                · cases h2
            | [] | [_] | _ :: _ :: _ :: _ => simp [hpa] at hs
          · cases callee with
            | anonymous | num _ _ => simp [lowerOneStmtSymFuel] at hs
            | str p s =>
              cases p with
              | str p2 s2 =>
                cases p2 with
                | anonymous =>
                  by_cases hs2 : s2 = "T"
                  · subst hs2
                    by_cases h1 : s = "sync_threads"
                    · subst h1
                      cases callArgs with
                      | nil => exact False.elim (hsy ⟨rfl, rfl⟩)
                      | cons _ _ => simp [lowerOneStmtSymFuel] at hs
                    · by_cases h2 : s = "put_block"
                      · subst h2; exact False.elim (hpb rfl)
                      · by_cases h3 : s = "st"
                        · subst h3; exact False.elim (hst rfl)
                        · by_cases h4 : s = "wait_eq"
                          · subst h4; exact False.elim (hw rfl)
                          · simp [lowerOneStmtSymFuel, h1, h2, h3, h4] at hs
                  · simp [lowerOneStmtSymFuel, hs2] at hs
                | _ => simp [lowerOneStmtSymFuel] at hs
              | _ => simp [lowerOneStmtSymFuel] at hs
  | _ => simp [lowerOneStmtSymFuel] at hs

theorem lowerStmtsSymFuel_sound {args : ScaleArgs} (hv : args.Valid)
    {symmNames : List Name} (hsym : SymmSound symmNames args.symmetric)
    {issuer : Agent} :
    ∀ fuel ns rd f stmts ns' rd' ins,
      NamesRel args.rank rd ns f →
      lowerStmtsSymFuel args symmNames fuel ns rd stmts = .ok (ns', rd', ins) →
      ∃ f', NamesRel args.rank rd' ns' f' ∧
        lowerStmts args issuer fuel f stmts = .ok (f', ins.map SymInstr.toInstr) := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ _ h; cases h
  | succ fuel ih =>
    intro ns rd f stmts ns' rd' ins hrel h
    cases stmts with
    | nil => cases h; exact ⟨f, hrel, rfl⟩
    | cons s rest =>
      simp only [lowerStmtsSymFuel] at h
      obtain ⟨⟨ns1, rd1, headIns⟩, hs, hrest⟩ := except_bind_eq_ok.1 h
      obtain ⟨⟨ns2, rd2, tailIns⟩, ht, hret⟩ := except_bind_eq_ok.1 hrest
      cases hret
      obtain ⟨f1, hrel1, hsReal⟩ := lowerOneStmtSymFuel_sound hv hsym
        (fun n0 r0 f0 ss0 n1 r1 i1 hr0 h0 => ih n0 r0 f0 ss0 n1 r1 i1 hr0 h0) hrel hs
      obtain ⟨f2, hrel2, htReal⟩ := ih ns1 rd1 f1 rest ns2 rd2 tailIns hrel1 ht
      refine ⟨f2, hrel2, ?_⟩
      rw [lowerStmts.eq_def]
      dsimp only
      rw [hsReal]; dsimp only [bind, Except.bind]
      rw [htReal]; simp [bind, Except.bind, pure, Except.pure]

/-- Structural `Name`-keyed fuel version of `lowerProgramAgent` (never evaluates `symm`, `init`, or
`Lean.Name.toString` during `decide +kernel`). -/
def lowerProgramAgentSymFuel (p : Program) (rank numRanks : Nat) (pid threadCoord : List Nat)
    (symm : RegionName → Bool) (symmNames _metaBufs : List Name)
    (metaRead : Name → Nat → Option Int) :
    Except String (List SymInstr) := do
  let args ← ScaleArgs.ofProgramCore Bool.false p rank numRanks pid threadCoord symm
    (support := supportConservative)
  if args.rank != rank || args.numRanks != numRanks then .error "rank/numRanks mismatch"
  else
    let coords := args.binders.zip (args.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))
    let body ← kernelBodyOf p
    let (_, _, instrs) ← lowerStmtsSymFuel args symmNames 256 (coords ++ args.tensors) metaRead body
    return instrs

/-- Boolean check that `lowerProgramAgentSymFuel` produces `expected`, decidable in the kernel via
`decide +kernel` without `WellFounded.fix` or `Lean.Name.toString`. -/
def checkLowerProgramAgentSym (p : Program) (rank numRanks : Nat) (pid threadCoord : List Nat)
    (symm : RegionName → Bool) (symmNames metaBufs : List Name)
    (metaRead : Name → Nat → Option Int) (expected : List SymInstr) : Bool :=
  match lowerProgramAgentSymFuel p rank numRanks pid threadCoord symm symmNames metaBufs metaRead with
  | .ok instrs => symInstrListEq instrs expected
  | .error _ => Bool.false

private theorem lookup_zip_integer_ne_region {bs : List Name} {ps : List Nat}
    {buf : Name} {view : Expr.Region} :
    (bs.zip (ps.map fun i => Expr.Scalar.integer (Int.ofNat i))).lookup buf ≠ some (.region view) := by
  induction bs generalizing ps with
  | nil => simp
  | cons b bs ih =>
    cases ps with
    | nil => simp
    | cons p ps =>
      simp only [List.map_cons, List.zip_cons_cons, List.lookup]
      cases hbeq : (buf == b) with
      | «true» => simp
      | «false» => exact ih

private theorem lookup_append_region {xs ys : List (Name × Expr.Scalar)}
    {buf : Name} {view : Expr.Region}
    (hno : ∀ v, xs.lookup buf ≠ some (.region v))
    (h : (xs ++ ys).lookup buf = some (.region view)) :
    ys.lookup buf = some (.region view) := by
  induction xs with
  | nil => exact h
  | cons p ps ih =>
    rcases p with ⟨a, b⟩
    simp only [List.cons_append, List.lookup] at h
    cases hbeq : (buf == a) with
    | «true» =>
      simp only [hbeq] at h
      have h1 : ((a, b) :: ps).lookup buf = some (.region view) := by
        simp only [List.lookup, hbeq, h]
      exact False.elim (hno view h1)
    | «false» =>
      simp only [hbeq] at h
      apply ih _ h
      intro v hlk
      exact hno v (by simp [List.lookup, hbeq, hlk])

/-- Kernel-checked bridge from `checkLowerProgramAgentSym` to the real `lowerProgramAgent`. -/
theorem lowerProgramAgent_eq_of_checkSym {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool} {symmNames metaBufs : List Name}
    {metaRead : Name → Nat → Option Int} {issuer : Agent}
    {init : DistState} {expected : List SymInstr}
    (hacc : p.accepted = Bool.true)
    (hnc : p.noncoherentLoadsAccepted = Bool.true)
    (hinit : init.numRanks = numRanks)
    (hsym : SymmSound symmNames symm)
    (hmeta : MetaSound rank init metaBufs metaRead)
    (htens : TensorsCanonicalOf p rank numRanks pid threadCoord symm)
    (hchk : checkLowerProgramAgentSym p rank numRanks pid threadCoord symm symmNames metaBufs metaRead expected = Bool.true) :
    lowerProgramAgent p rank numRanks pid threadCoord symm issuer init =
      .ok (expected.map SymInstr.toInstr) := by
  unfold checkLowerProgramAgentSym at hchk
  cases hfuel : lowerProgramAgentSymFuel p rank numRanks pid threadCoord symm symmNames metaBufs metaRead with
  | error _ => rw [hfuel] at hchk; cases hchk
  | ok instrs =>
    rw [hfuel] at hchk
    have heq := symInstrListEq_sound hchk
    subst heq
    unfold lowerProgramAgentSymFuel at hfuel
    obtain ⟨args, hargs, h1⟩ := except_bind_eq_ok.1 hfuel
    unfold TensorsCanonicalOf at htens
    rw [hargs] at htens
    rcases htens with ⟨hsymEq, htens⟩
    split at h1
    · cases h1
    · rename_i hrr
      simp only [Bool.or_eq_true, bne_iff_ne, not_or, not_ne_iff] at hrr
      rcases hrr with ⟨hrank, hnumR⟩
      obtain ⟨body, hbody, h2⟩ := except_bind_eq_ok.1 h1
      obtain ⟨⟨nsEnd, rdEnd, instrs'⟩, hst, hret⟩ := except_bind_eq_ok.1 h2
      cases hret
      have hv : args.Valid := ScaleArgs.ofProgramCore_valid hargs
      have hvalidB : args.valid = Bool.true := (ScaleArgs.valid_iff args).2 hv
      have hargsStrict : ScaleArgs.ofProgram p rank numRanks pid threadCoord symm
          (support := supportConservative) = .ok args := by
        unfold ScaleArgs.ofProgram
        unfold ScaleArgs.ofProgramCore at hargs ⊢
        simpa [hacc] using hargs
      let coords := args.binders.zip (args.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))
      let f0 : Expr.Frame :=
        Expr.Frame.mk init (coords ++ args.tensors) (args.tensors.map Prod.fst ++ args.binders) none
      have hf0 : args.toExecFrame init = .ok f0 := by
        unfold ScaleArgs.toExecFrame
        simp [hvalidB, hnumR, hinit, f0, coords]
      have hsymArgs : SymmSound symmNames args.symmetric := by
        rw [hsymEq]; exact hsym
      have hrel0 : NamesRel args.rank metaRead (coords ++ args.tensors) f0 := by
        refine ⟨rfl, ?_, fun buf view hlk => ?_⟩
        · rw [hrank]; exact hmeta.2
        · have hlkT : args.tensors.lookup buf = some (.region view) :=
            lookup_append_region (fun _ => lookup_zip_integer_ne_region) hlk
          rw [hrank]
          exact tensorsCanonical_lookup htens hlkT
      obtain ⟨fEnd, -, hstReal⟩ := lowerStmtsSymFuel_sound hv hsymArgs 256
        (coords ++ args.tensors) metaRead f0 body nsEnd rdEnd instrs hrel0 hst
      unfold lowerProgramAgent
      simp only [hacc, hnc, ↓reduceIte, hargsStrict, hf0, hbody,
        bind, Except.bind, pure, Except.pure]
      rw [hstReal]

/-- Build the `Protocol.launch` environment at `reach := .global` and 1D grid rank. -/
def mkEnv (symm : RegionName → Bool) (w : CellWrites) : Launch (List Protocol.Instr) where
  program a := ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm := symm
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

/-- Construct a `Protocol.launch` body directly from an elaborated specialized `Program` and an
active-actor coordinate table `actors : Agent → Option (Nat × List Nat × List Nat)`. -/
def astBody (p : Program) (numRanks : Nat) (symm : RegionName → Bool) (init : DistState)
    (actors : Agent → Option (Nat × List Nat × List Nat)) : Agent → Option (List Protocol.Instr) :=
  fun a =>
    match actors a with
    | none => none
    | some (rank, pid, tcoord) =>
      (lowerProgramAgent p rank numRanks pid tcoord symm a init).toOption

/-- S4 `Launch (List Protocol.Instr)` built directly from an elaborated `Program` AST (`reach := .global`). -/
def astLaunch (p : Program) (numRanks : Nat) (symm : RegionName → Bool) (init : DistState)
    (actors : Agent → Option (Nat × List Nat × List Nat)) (w : CellWrites) :
    Launch (List Protocol.Instr) :=
  Protocol.launch (mkEnv symm w) (astBody p numRanks symm init actors)

/-! ## 6. Generic S4 Protocol Soundness, Fault-Freedom, History, Memory, Copy, and HB Lemmas -/

/-- An instruction supported by the TileScale straight-line S4 protocol engine. -/
def SupportedInstr (symm : RegionName → Bool) (a : Agent) : Protocol.Instr → Prop
  | .copy src dst => AccessibleAt symm a src ∧ AccessibleAt symm a dst
  | .emit (.access .store p _) (.store _) => AccessibleAt symm a p
  | .emit (.wait (.word p) .eq _ _) .noValue => AccessibleAt symm a p
  | _ => False

/-- Every instruction of a code list satisfies `SupportedInstr`. -/
def SupportedCode (symm : RegionName → Bool) (a : Agent) (code : List Protocol.Instr) : Prop :=
  ∀ ins ∈ code, SupportedInstr symm a ins

/-- The four exact `Occurrence` shapes reachable in any supported `Protocol.launch`. -/
inductive SupportedOcc : Occurrence → Prop where
  | seg (a : Agent) : SupportedOcc (.segment a ∅ ∅)
  | load (a : Agent) (p : Addr) : SupportedOcc (.issued a ⟨a, .access .load p .plain, .noValue⟩)
  | store (a : Agent) (p : Addr) (m : Dist.Mode) (v : MemCell) :
      SupportedOcc (.issued a ⟨a, .access .store p m, .store v⟩)
  | wait (a : Agent) (p : Addr) (n : Nat) (m : Dist.Mode) :
      SupportedOcc (.issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩)

theorem supported_barrierFree {symm : RegionName → Bool} {a : Agent} {code : List Protocol.Instr}
    (hs : SupportedCode symm a code) : BarrierFreeCode code := by
  rw [BarrierFreeCode, List.all_eq_true]
  intro ins hmem
  have h := hs ins hmem
  cases ins with
  | copy _ _ => rfl
  | emit e d =>
    cases e <;> try exact False.elim h
    · rename_i k p m; cases k <;> cases d <;> first | exact False.elim h | rfl
    · rename_i c cmp n m; cases c <;> cases cmp <;> cases d <;> first | exact False.elim h | rfl

theorem supported_noInit {symm : RegionName → Bool} {a : Agent} {code : List Protocol.Instr}
    (hs : SupportedCode symm a code) :
    ∀ transfer, (a, .initiate transfer) ∉ scriptTrace a code := by
  induction code with
  | nil => intro _ h; cases h
  | cons ins rest ih =>
    have hhead := hs ins (List.mem_cons_self ..)
    have htail : SupportedCode symm a rest := fun x hx => hs x (List.mem_cons_of_mem _ hx)
    intro tr hmem
    cases ins with
    | copy src dst =>
      simp only [scriptTrace, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hmem
      exact ih htail tr hmem
    | emit e d =>
      simp only [scriptTrace, List.mem_cons] at hmem
      rcases hmem with heq | hrest
      · cases heq; cases hhead
      · exact ih htail tr hrest

/-- Generic `SoundLaunch` for any `Protocol.launch (mkEnv symm w) body` with 1D CTA/thread actors
and `SupportedCode` bodies. -/
theorem protocol_sound (symm : RegionName → Bool) (w : CellWrites)
    (body : Agent → Option (List Protocol.Instr))
    (hdims : ∀ a c, (body a).isSome → a.cta? = some c → c.pid.length = 1)
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code) :
    SoundLaunch (Protocol.launch (mkEnv symm w) body) := by
  refine Protocol.launch_sound (mkEnv symm w) body hdims ?_
  refine Protocol.launch_rosters (mkEnv symm w) body ?_
  intro a entry hb
  exact supported_barrierFree (hsup a entry hb)

private def SupportedCursor (symm : RegionName → Bool) (c : Config (List Protocol.Instr)) : Prop :=
  c.pending = [] ∧
  (∀ x ∈ c.trace, ∀ t, x.2 ≠ .initiate t) ∧
  ∀ a cur, c.pc a = some cur →
    match cur with
    | .ready code => SupportedCode symm a code
    | .waiting h t k =>
      t = [] ∧ h.actor = a ∧
      (match h.event, h.data with
       | .access .load p .plain, .noValue =>
         AccessibleAt symm a p ∧
         (∃ dst rest, ∀ v, k [some v] = Protocol.store dst v :: rest) ∧
         (∀ v, SupportedCode symm a (k [some v]))
       | .access .store p _, .store _ =>
         AccessibleAt symm a p ∧ ∀ v, SupportedCode symm a (k [v])
       | .wait (.word p) .eq _ _, .noValue =>
         AccessibleAt symm a p ∧ ∀ v, SupportedCode symm a (k [v])
       | _, _ => False)

private theorem supportedCursor_init (symm : RegionName → Bool) (w : CellWrites)
    (body : Agent → Option (List Protocol.Instr)) (s : DistState)
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code) :
    SupportedCursor symm ((Protocol.launch (mkEnv symm w) body).initial s) := by
  refine ⟨rfl, by simp [Launch.initial, Machine.trace], fun a cur hpc => ?_⟩
  simp only [Launch.initial, Protocol.launch] at hpc
  cases hb : body a with
  | none => simp [hb] at hpc
  | some code =>
    simp only [hb, Option.map_some, Option.some.injEq] at hpc
    subst hpc
    exact hsup a code hb

private theorem supportedCursor_step {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {s t : Config (List Protocol.Instr)} {ch : Choice}
    (inv : SupportedCursor symm s) (st : step (Protocol.launch (mkEnv symm w) body) s ch t) :
    SupportedCursor symm t := by
  obtain ⟨hp, hclean, hcur⟩ := inv
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have hsc : SupportedCode symm a pc := hcur a (.ready pc) atPC
    refine ⟨hp, by simpa [Machine.trace, Occurrence.event?] using hclean, fun b cur hpc => ?_⟩
    by_cases heq : b = a
    · subst b
      simp only [Function.update_self] at hpc
      cases pc with
      | nil => simp [Protocol.launch, nextAction, Next.cursor] at hpc
      | cons ins rest =>
        have hhead := hsc ins (List.mem_cons_self ..)
        have htail : SupportedCode symm a rest := fun x hx => hsc x (List.mem_cons_of_mem _ hx)
        cases ins with
        | copy src dst =>
          simp only [Protocol.launch, nextAction, Next.cursor, Option.some.injEq] at hpc
          cases hpc
          refine ⟨rfl, rfl, hhead.1, ⟨dst, rest, fun _ => rfl⟩, fun v => ?_⟩
          intro x hx
          change x ∈ Protocol.store dst v :: rest at hx
          rcases List.mem_cons.mp hx with hEq | hr
          · rw [hEq]; exact hhead.2
          · exact htail x hr
        | emit e d =>
          simp only [Protocol.launch, nextAction, Next.cursor, Option.some.injEq] at hpc
          cases hpc
          refine ⟨rfl, rfl, ?_⟩
          cases e with
          | access k p m =>
            cases k <;> cases d <;> first | exact False.elim hhead | exact ⟨hhead, fun _ => htail⟩
          | wait c cmp n m =>
            cases c <;> cases cmp <;> cases d <;> first | exact False.elim hhead | exact ⟨hhead, fun _ => htail⟩
          | _ => exact False.elim hhead
    · exact hcur b cur (by simpa [Function.update, heq] using hpc)
  | @fire a h tail k final vals atPC owned events =>
    have hwc := hcur a (.waiting h tail k) atPC
    obtain ⟨rfl, hact, hcase⟩ := hwc
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      have hneInit : ∀ tr, h.event ≠ .initiate tr := by
        intro tr heq; rw [heq] at hcase; exact False.elim hcase
      have hpend : s.pending = [] := hp
      cases h with | mk actor ev val =>
        dsimp only at hact hcase hneInit
        subst hact
        cases ev with
        | access kind p m =>
          cases kind with
          | load =>
            cases m with
            | plain =>
              cases val with
              | noValue =>
                cases fire
                refine ⟨hpend, ?_, fun b cur hpc => ?_⟩
                · intro x hx tr
                  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                    Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
                  rcases hx with prev | rfl
                  · exact hclean x prev tr
                  · exact hneInit tr
                · by_cases heq : b = actor
                  · subst b; simp only [Function.update_self, Option.some.injEq] at hpc; cases hpc
                    exact hcase.2.2 _
                  · exact hcur b cur (by simpa [Function.update, heq] using hpc)
              | _ => exact False.elim hcase
            | _ => exact False.elim hcase
          | store =>
            cases val with
            | store v =>
              cases fire
              refine ⟨hpend, ?_, fun b cur hpc => ?_⟩
              · intro x hx tr
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                  Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
                rcases hx with prev | rfl
                · exact hclean x prev tr
                · exact hneInit tr
              · by_cases heq : b = actor
                · subst b; simp only [Function.update_self, Option.some.injEq] at hpc; cases hpc
                  exact hcase.2 _
                · exact hcur b cur (by simpa [Function.update, heq] using hpc)
            | _ => exact False.elim hcase
          | update => exact False.elim hcase
        | wait c cmp n m =>
          cases c with
          | word p =>
            cases cmp with
            | eq =>
              cases val with
              | noValue =>
                cases fire
                refine ⟨hpend, ?_, fun b cur hpc => ?_⟩
                · intro x hx tr
                  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
                    Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
                  rcases hx with prev | rfl
                  · exact hclean x prev tr
                  · exact hneInit tr
                · by_cases heq : b = actor
                  · subst b; simp only [Function.update_self, Option.some.injEq] at hpc; cases hpc
                    exact hcase.2 _
                  · exact hcur b cur (by simpa [Function.update, heq] using hpc)
              | _ => exact False.elim hcase
            | _ => exact False.elim hcase
          | _ => exact False.elim hcase
        | _ => exact False.elim hcase
  | deliver hpend => rw [hp] at hpend; simp at hpend

private theorem supportedCursor_run {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {s : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial s) cs f) :
    SupportedCursor symm f := by
  have go : ∀ {u v : Config (List Protocol.Instr)} {ds},
      Run (Protocol.launch (mkEnv symm w) body) u ds v →
      SupportedCursor symm u → SupportedCursor symm v := by
    intro u v ds r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (supportedCursor_step inv st)
  exact go run (supportedCursor_init symm w body s hsup)

/-- Every reachable configuration of a supported `Protocol.launch` has empty `pending`. -/
theorem protocol_pending_empty {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {s : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial s) cs f) :
    f.pending = [] :=
  (supportedCursor_run hsup run).1

/-- Generic fault-freedom (`¬ Fault`) for every reachable configuration of a supported
`Protocol.launch` whose waited signal words remain `.nat`-typed across all reachable states. -/
theorem protocol_no_fault {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {s : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (hnat : ∀ a p n m, (a, Event.wait (.word p) .eq n m) ∈ scriptTrace a ((body a).getD []) →
      ∃ actual, (f.mem.cell p).readAs .nat = some actual)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial s) cs f) :
    ¬ Fault (Protocol.launch (mkEnv symm w) body) f := by
  obtain ⟨hp, hclean, hcur⟩ := supportedCursor_run hsup run
  have hfree : ∀ p : Addr, ¬ InFlight f.trace p := by
    rintro p ⟨tr, hpos, _⟩
    have hz : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
      apply List.countP_eq_zero.mpr
      intro x hx; simp [hclean x hx tr]
    simp [Transfer.pending, hz] at hpos
  rintro (⟨a, cur, atPC, hnoStep, hbad⟩ | ⟨o, ho, _⟩)
  · cases cur with
    | ready pc =>
      apply hnoStep
      exact ⟨_, step.segment (seg := idleSegment a) atPC rfl rfl (by simp [idleSegment]) rfl⟩
    | waiting h tail k =>
      obtain ⟨rfl, hact, hcase⟩ := hcur a (.waiting h tail k) atPC
      cases h with | mk actor ev val =>
        dsimp only at hact hcase; subst hact
        have hown : ∀ x ∈ [Emission.mk actor ev val], x.actor.within actor := by
          intro x hx; simp at hx; subst hx; exact Protocol.withinSelf actor
        cases ev with
        | access kind p m =>
          cases kind with
          | load =>
            cases m with
            | plain =>
              cases val with
              | noValue =>
                apply hnoStep
                have hacc : (Event.access .load p .plain).AccessibleBy (Protocol.launch (mkEnv symm w) body).symm actor := by
                  intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hcase.1
                refine ⟨_, step.fire atPC hown (.cons hacc (fun _ q _ _ => hfree q) ?_ (.load actor p .plain) (.nil _))⟩
                rintro (⟨_, hm', _⟩ | ⟨_, _, hm', _⟩) <;> simp [hp] at hm'
              | _ => exact False.elim hcase
            | _ => exact False.elim hcase
          | store =>
            cases val with
            | store cellVal =>
              apply hnoStep
              have hacc : (Event.access .store p m).AccessibleBy (Protocol.launch (mkEnv symm w) body).symm actor := by
                intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hcase.1
              refine ⟨_, step.fire atPC hown (.cons hacc (fun _ q _ _ => hfree q) ?_ (.store actor p m cellVal) (.nil _))⟩
              rintro (⟨_, hm', _⟩ | ⟨_, _, hm', _⟩) <;> simp [hp] at hm'
            | _ => exact False.elim hcase
          | update => exact False.elim hcase
        | wait c cmp n m =>
          cases c with
          | word p =>
            cases cmp with
            | eq =>
              cases val with
              | noValue =>
                by_cases hval : (f.mem.cell p).readAs .nat = some n
                · apply hnoStep
                  have hacc : (Event.wait (.word p) .eq n m).AccessibleBy (Protocol.launch (mkEnv symm w) body).symm actor := by
                    intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hcase.1
                  refine ⟨_, step.fire atPC hown (.cons hacc (fun _ q _ _ => hfree q) ?_ (.wait actor (.word p) .eq n m n hval rfl) (.nil _))⟩
                  rintro (⟨_, hm', _⟩ | ⟨_, _, hm', _⟩) <;> simp [hp] at hm'
                · have hmemWait : (actor, Event.wait (.word p) .eq n m) ∈ scriptTrace actor ((body actor).getD []) := by
                    have hnoInit : ∀ b tr, (b, .initiate tr) ∉ scriptTrace b ((body b).getD []) := by
                      intro b tr
                      cases hb : body b with
                      | none => simp [scriptTrace]
                      | some code => exact supported_noInit (hsup b code hb) tr
                    have hinv : ∃ code, nextAction actor id code = .emitGroup ⟨actor, .wait (.word p) .eq n m, .noValue⟩ [] k ∧
                        f.trace.filter (fun y => decide (y.1 = actor)) ++ scriptTrace actor code =
                          scriptTrace actor ((body actor).getD []) := by
                      have hgo : ∀ {u v : Config (List Protocol.Instr)} {ds},
                          Run (Protocol.launch (mkEnv symm w) body) u ds v →
                          (u.pending = [] ∧ ∀ b, ∃ code,
                            (match u.pc b with
                             | none => code = []
                             | some (.ready pc) => code = pc
                             | some (.waiting h' t' k') => nextAction b id code = .emitGroup h' t' k') ∧
                            u.trace.filter (fun y => decide (y.1 = b)) ++ scriptTrace b code =
                              scriptTrace b ((body b).getD [])) →
                          (v.pending = [] ∧ ∀ b, ∃ code,
                            (match v.pc b with
                             | none => code = []
                             | some (.ready pc) => code = pc
                             | some (.waiting h' t' k') => nextAction b id code = .emitGroup h' t' k') ∧
                            v.trace.filter (fun y => decide (y.1 = b)) ++ scriptTrace b code =
                              scriptTrace b ((body b).getD [])) := by
                        intro u v ds r
                        induction r with
                        | nil => exact id
                        | cons st _ ih =>
                          intro ⟨up, uact⟩
                          apply ih
                          cases st with
                          | @segment b pc seg mem atB _ _ _ _ =>
                            refine ⟨up, fun c => ?_⟩
                            obtain ⟨rem, hrc, htrc⟩ := uact c
                            refine ⟨rem, ?_, by simpa [Machine.trace, Occurrence.event?] using htrc⟩
                            by_cases hcb : c = b
                            · subst c; rw [atB] at hrc; subst hrc; simp only [Function.update_self]
                              cases hn : nextAction b id rem with
                              | finish =>
                                simp only [Protocol.launch, hn, Next.cursor]
                                cases rem with
                                | nil => rfl
                                | cons ins _ => cases ins <;> cases hn
                              | emitGroup _ _ _ =>
                                simp only [Protocol.launch, hn, Next.cursor]
                            · simpa [Function.update_of_ne hcb] using hrc
                          | @fire b h' t' k' fin vs atB _ evs =>
                            obtain ⟨rem, hrc, htrc⟩ := uact b
                            rw [atB] at hrc
                            cases rem with
                            | nil => cases hrc
                            | cons ins rest =>
                              cases ins with
                              | emit e' d' =>
                                cases hrc
                                cases evs with
                                | cons _ _ _ fi tl =>
                                  cases tl
                                  have hneI : ∀ tr, e' ≠ .initiate tr := by
                                    intro tr heq; subst heq
                                    exact hnoInit b tr (htrc ▸ List.mem_append_right _ (.head _))
                                  refine ⟨by cases fi <;> first | exact up | exact False.elim (hneI _ rfl), fun c => ?_⟩
                                  by_cases hcb : c = b
                                  · subst c; refine ⟨rest, by simp [Function.update_self], ?_⟩
                                    simpa [Machine.trace, Occurrence.event?, List.filterMap_append,
                                      List.filter_append, List.append_assoc, scriptTrace] using htrc
                                  · obtain ⟨rem', hrc', htrc'⟩ := uact c
                                    refine ⟨rem', by simpa [Function.update_of_ne hcb] using hrc', ?_⟩
                                    simpa [Machine.trace, Occurrence.event?, List.filterMap_append,
                                      List.filter_append, Ne.symm hcb] using htrc'
                              | copy src' dst' =>
                                cases hrc
                                cases evs with
                                | cons _ _ _ fi tl =>
                                  cases tl; cases fi
                                  refine ⟨up, fun c => ?_⟩
                                  by_cases hcb : c = b
                                  · subst c
                                    refine ⟨_, by simp [Function.update_self]; rfl, ?_⟩
                                    simpa [Machine.trace, Occurrence.event?, List.filterMap_append,
                                      List.filter_append, List.append_assoc, scriptTrace, Protocol.store] using htrc
                                  · obtain ⟨rem', hrc', htrc'⟩ := uact c
                                    refine ⟨rem', by simpa [Function.update_of_ne hcb] using hrc', ?_⟩
                                    simpa [Machine.trace, Occurrence.event?, List.filterMap_append,
                                      List.filter_append, Ne.symm hcb] using htrc'
                          | deliver hpend => rw [up] at hpend; simp at hpend
                      have hinit : ((Protocol.launch (mkEnv symm w) body).initial s).pending = [] ∧
                          ∀ b, ∃ code,
                            (match ((Protocol.launch (mkEnv symm w) body).initial s).pc b with
                             | none => code = []
                             | some (.ready pc) => code = pc
                             | some (.waiting h' t' k') => nextAction b id code = .emitGroup h' t' k') ∧
                            ((Protocol.launch (mkEnv symm w) body).initial s).trace.filter (fun y => decide (y.1 = b)) ++
                              scriptTrace b code = scriptTrace b ((body b).getD []) := by
                        refine ⟨rfl, fun b => ⟨(body b).getD [], ?_, by simp [Launch.initial, Machine.trace]⟩⟩
                        cases hb : body b <;> simp [Launch.initial, Protocol.launch, hb]
                      obtain ⟨_, hact⟩ := hgo run hinit
                      obtain ⟨code, hcode, htr⟩ := hact actor
                      rw [atPC] at hcode
                      exact ⟨code, hcode, htr⟩
                    obtain ⟨code, hcode, htr⟩ := hinv
                    cases code with
                    | nil => cases hcode
                    | cons ins rest =>
                      cases ins with
                      | copy _ _ => cases hcode
                      | emit e' d' =>
                        cases hcode
                        rw [← htr]
                        exact List.mem_append_right _ (.head _)
                  obtain ⟨actual, hactual⟩ := hnat actor p n m hmemWait
                  apply hbad
                  refine ⟨hown, [], ⟨actor, .wait (.word p) .eq n m, .noValue⟩, [], f.toMachine, [],
                    rfl, .nil _, ?_⟩
                  have hacc : (Event.wait (.word p) .eq n m).AccessibleBy (Protocol.launch (mkEnv symm w) body).symm actor := by
                    intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hcase.1
                  refine ⟨hacc, fun _ q _ _ => hfree q, Or.inr ⟨.word p, .eq, n, m, actual, rfl, rfl, hactual, ?_⟩⟩
                  intro hholds
                  simp only [Cmp.holds] at hholds
                  subst hholds
                  exact hval hactual
              | _ => exact False.elim hcase
            | _ => exact False.elim hcase
          | _ => exact False.elim hcase
        | _ => exact False.elim hcase
  · rw [hp] at ho; simp at ho

/-- Every occurrence in `f.history` of a supported `Protocol.launch` satisfies `SupportedOcc`. -/
theorem protocol_history_supported {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {s : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial s) cs f) :
    ∀ x ∈ f.history, SupportedOcc x := by
  have go : ∀ {u v : Config (List Protocol.Instr)} {ds},
      Run (Protocol.launch (mkEnv symm w) body) u ds v →
      SupportedCursor symm u →
      (∀ x ∈ u.history, SupportedOcc x) →
      ∀ x ∈ v.history, SupportedOcc x := by
    intro u v ds r
    induction r with
    | nil => exact fun _ h => h
    | cons st _ ih =>
      intro inv hpre
      apply ih (supportedCursor_step inv st)
      cases st with
      | @segment a pc seg mem atPC code _ _ _ =>
        intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hp | rfl
        · exact hpre x hp
        · have hseg : seg = idleSegment a := code
          rw [hseg]; exact .seg a
      | @fire a h tail k final vals atPC _ events =>
        obtain ⟨rfl, hact, hcase⟩ := inv.2.2 a (.waiting h tail k) atPC
        cases events with
        | cons _ _ _ _ rest =>
          cases rest
          intro x hx
          simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hp | rfl
          · exact hpre x hp
          · cases h with | mk actor ev val =>
              dsimp only at hact hcase; subst hact
              cases ev with
              | access kind p m =>
                cases kind with
                | load =>
                  cases m with
                  | plain =>
                    cases val with
                    | noValue => exact .load actor p
                    | _ => exact False.elim hcase
                  | _ => exact False.elim hcase
                | store =>
                  cases val with
                  | store v => exact .store actor p m v
                  | _ => exact False.elim hcase
                | update => exact False.elim hcase
              | wait c cmp n m =>
                cases c with
                | word p =>
                  cases cmp with
                  | eq =>
                    cases val with
                    | noValue => exact .wait actor p n m
                    | _ => exact False.elim hcase
                  | _ => exact False.elim hcase
                | _ => exact False.elim hcase
              | _ => exact False.elim hcase
      | deliver hpend => rw [inv.1] at hpend; simp at hpend
  exact go run (supportedCursor_init symm w body s hsup) (by intro x hx; cases hx)

/-- If `f.history[i]? = some x` accesses cell `p`, then `x` is `.issued a ⟨a, e, d⟩` with
`(k, p, m) ∈ e.accesses` and `(a, e) ∈ f.trace`. -/
theorem protocol_access_issued {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {s : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial s) cs f)
    {i : Nat} {x : Occurrence} {p : Addr} {k : AccessKind} {m : Dist.Mode}
    (hi : f.history[i]? = some x) (hacc : x.access p k m) :
    ∃ a e d, x = .issued a ⟨a, e, d⟩ ∧ (k, p, m) ∈ e.accesses ∧ (a, e) ∈ f.trace := by
  have hmem : x ∈ f.history := List.mem_of_getElem? hi
  cases protocol_history_supported hsup run x hmem with
  | seg a =>
    cases k <;> cases m <;> exact False.elim hacc
  | load a q =>
    exact ⟨a, _, _, rfl, hacc, List.mem_filterMap.mpr ⟨_, hmem, rfl⟩⟩
  | store a q md v =>
    exact ⟨a, _, _, rfl, hacc, List.mem_filterMap.mpr ⟨_, hmem, rfl⟩⟩
  | wait a q n md =>
    exact ⟨a, _, _, rfl, hacc, List.mem_filterMap.mpr ⟨_, hmem, rfl⟩⟩

/-- Program-order HB: two `.issued a _` occurrences by the same actor `a` with `i < j`. -/
theorem hb_of_po {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent} {e₁ e₂ : Emission}
    (hlt : i < j) (hi : h[i]? = some (.issued a e₁)) (hj : h[j]? = some (.issued a e₂)) :
    HB l h p i j :=
  .single ⟨_, _, hi, hj, hlt, Or.inl ⟨a, rfl, rfl⟩⟩

/-- Pure CUDA system-scope release-store to system-scope acquire-wait HB edge (zero `CountingEdge`s). -/
theorem hb_of_sys_rel_acq {l : Launch P} {h : History} {p sig : Addr} {i j : Nat}
    {a b : Agent} {d : AccessValue} {n : Nat}
    (hlt : i < j)
    (hi : h[i]? = some (.issued a ⟨a, .access .store sig (.atomic .sys .release), d⟩))
    (hj : h[j]? = some (.issued b ⟨b, .wait (.word sig) .eq n (.atomic .sys .acquire), .noValue⟩))
    (hclean : ∀ k x, i < k → k < j → h[k]? = some x →
      ∀ kind mode, x.access sig kind mode → kind.writes = Bool.false) :
    HB l h p i j := by
  have hsync : SyncEdge l.reach p
      (a, .access .store sig (.atomic .sys .release))
      (b, .wait (.word sig) .eq n (.atomic .sys .acquire)) :=
    ⟨.word sig, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
     ⟨rfl, rfl, trivial, trivial⟩⟩
  have hrf : ReadsFrom h i j (.word sig) := by
    refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
    intro k x h1 h2 hk kind mode hacc hw
    exact absurd (hclean k x h1 h2 hk kind mode hacc) (by simp [hw])
  exact SyncEdge.hb_of_readsFrom hsync (by simp [hi, Occurrence.event?])
    (by simp [hj, Occurrence.event?]) rfl hrf

/-! ## 7. Exact Memory Replay, Last-Write-Before-Wait, Copy-Value, and Script-Order Tracking -/

/-- Replay all `.issued _ ⟨_, .access .store p _, .store v⟩` writes in `h` starting from `init`. -/
def replayMem (w : CellWrites) (init : DistState) : History → DistState
  | [] => init
  | .issued _ ⟨_, .access .store p _, .store v⟩ :: rest =>
    replayMem w (w.put init p v) rest
  | _ :: rest => replayMem w init rest

theorem replayMem_append (w : CellWrites) (init : DistState) (h₁ h₂ : History) :
    replayMem w init (h₁ ++ h₂) = replayMem w (replayMem w init h₁) h₂ := by
  induction h₁ generalizing init with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | segment _ _ _ => exact ih init
    | delivered _ _ _ => exact ih init
    | issued a e =>
      cases e with | mk act ev val =>
        cases ev <;> try exact ih init
        · rename_i k p m; cases k <;> cases val <;> exact ih _

/-- Predicate asserting that occurrence `x` writes cell `p`. -/
def writesCell (p : Addr) (x : Occurrence) : Prop :=
  ∃ k m, x.access p k m ∧ k.writes = Bool.true

private theorem replayMem_step_other (w : CellWrites) (σ : DistState) (x : Occurrence) (p : Addr)
    (hs : SupportedOcc x) (hnw : ¬ writesCell p x) :
    (replayMem w σ [x]).cell p = σ.cell p := by
  cases hs with
  | seg _ => rfl
  | load _ _ => rfl
  | wait _ _ _ _ => rfl
  | store a q m v =>
    have hne : q ≠ p := by
      intro heq; subst heq
      exact hnw ⟨.store, m, by simp [Occurrence.access, Event.accesses], rfl⟩
    exact w.read_other σ q p v hne.symm

/-- Exact memory and wait-observation invariant across every `Run` of a supported `Protocol.launch`. -/
theorem protocol_mem_eq_and_waits {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f) :
    f.mem = replayMem w init f.history ∧
    (∀ i a p n m,
      f.history[i]? = some (.issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩) →
      ((replayMem w init (f.history.take i)).cell p).readAs .nat = some n) := by
  have go : ∀ {u v : Config (List Protocol.Instr)} {ds},
      Run (Protocol.launch (mkEnv symm w) body) u ds v →
      SupportedCursor symm u →
      (u.mem = replayMem w init u.history ∧
       ∀ i a p n m, u.history[i]? = some (.issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩) →
         ((replayMem w init (u.history.take i)).cell p).readAs .nat = some n) →
      (v.mem = replayMem w init v.history ∧
       ∀ i a p n m, v.history[i]? = some (.issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩) →
         ((replayMem w init (v.history.take i)).cell p).readAs .nat = some n) := by
    intro u v ds r
    induction r with
    | nil => exact fun _ h => h
    | @cons u mid v ch ds st _ ih =>
      intro inv ⟨hmem, hwait⟩
      apply ih (supportedCursor_step inv st)
      cases st with
      | @segment a pc seg mem atPC code _ _ success =>
        have hseg : seg = idleSegment a := code
        rw [hseg] at success
        simp only [idleSegment, Option.some.injEq] at success; cases success
        refine ⟨by rw [replayMem_append, ← hmem]; rfl, fun i b p n m hi => ?_⟩
        by_cases hlt : i < u.history.length
        · rw [List.getElem?_append_left hlt] at hi
          rw [List.take_append_of_le_length (Nat.le_of_lt hlt)]
          exact hwait i b p n m hi
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
          cases hidx : i - u.history.length with
          | zero => simp [hidx] at hi
          | succ _ => simp [hidx] at hi
      | @fire a h tail k final vals atPC _ events =>
        obtain ⟨rfl, hact, hcase⟩ := inv.2.2 a (.waiting h tail k) atPC
        cases events with
        | cons _ _ _ fire rest =>
          cases rest
          cases h with | mk actor ev val =>
            dsimp only at hact hcase; subst hact
            cases ev with
            | access kind p m =>
              cases kind with
              | load =>
                cases m with
                | plain =>
                  cases val with
                  | noValue =>
                    cases fire
                    refine ⟨by rw [replayMem_append, ← hmem]; rfl, fun i b q n' m' hi => ?_⟩
                    by_cases hlt : i < u.history.length
                    · rw [List.getElem?_append_left hlt] at hi
                      rw [List.take_append_of_le_length (Nat.le_of_lt hlt)]
                      exact hwait i b q n' m' hi
                    · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                      cases hidx : i - u.history.length with
                      | zero => simp [hidx] at hi
                      | succ _ => simp [hidx] at hi
                  | _ => exact False.elim hcase
                | _ => exact False.elim hcase
              | store =>
                cases val with
                | store v =>
                  cases fire
                  refine ⟨by rw [replayMem_append, ← hmem]; rfl, fun i b q n' m' hi => ?_⟩
                  by_cases hlt : i < u.history.length
                  · rw [List.getElem?_append_left hlt] at hi
                    rw [List.take_append_of_le_length (Nat.le_of_lt hlt)]
                    exact hwait i b q n' m' hi
                  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                    cases hidx : i - u.history.length with
                    | zero => simp [hidx] at hi
                    | succ _ => simp [hidx] at hi
                | _ => exact False.elim hcase
              | update => exact False.elim hcase
            | wait c cmp n m =>
              cases c with
              | word p =>
                cases cmp with
                | eq =>
                  cases val with
                  | noValue =>
                    cases fire with
                    | wait _ _ _ _ _ cur hread hholds =>
                      simp only [Cmp.holds] at hholds; subst hholds
                      refine ⟨by rw [replayMem_append, ← hmem]; rfl, fun i b q n' m' hi => ?_⟩
                      by_cases hlt : i < u.history.length
                      · rw [List.getElem?_append_left hlt] at hi
                        rw [List.take_append_of_le_length (Nat.le_of_lt hlt)]
                        exact hwait i b q n' m' hi
                      · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
                        cases hidx : i - u.history.length with
                        | zero =>
                          have hiEq : i = u.history.length := by
                            have hlen := (List.getElem?_eq_some_iff.mp hi).1; omega
                          simp only [hidx, List.getElem?_cons_zero, Option.some.injEq,
                            Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq,
                            Counter.word.injEq] at hi
                          rcases hi with ⟨rfl, -, ⟨rfl, -, rfl, rfl⟩, -⟩
                          rw [hiEq, List.take_append_of_le_length (Nat.le_refl _), List.take_length, ← hmem]
                          exact hread
                        | succ _ => simp [hidx] at hi
                  | _ => exact False.elim hcase
                | _ => exact False.elim hcase
              | _ => exact False.elim hcase
            | _ => exact False.elim hcase
      | deliver hpend => rw [inv.1] at hpend; simp at hpend
  exact go run (supportedCursor_init symm w body init hsup)
    ⟨rfl, by intro i _ _ _ _ hi; simp [Launch.initial] at hi⟩

/-- **Last-write trichotomy for `replayMem`:** For any cell `p` and supported history `h`,
either no occurrence in `h` writes `p` (and `(replayMem w init h).cell p = init.cell p`),
OR there exists a LAST store to `p` at index `i < h.length` with value `v` such that
`(replayMem w init h).cell p = v` and NO occurrence strictly after `i` writes `p`. -/
theorem replayMem_cases (w : CellWrites) (init : DistState) (h : History) (p : Addr)
    (hs : ∀ x ∈ h, SupportedOcc x) :
    ((∀ (k : Nat) (x : Occurrence), h[k]? = some x → ¬ writesCell p x) ∧ (replayMem w init h).cell p = init.cell p) ∨
    (∃ i a m v, i < h.length ∧
      h[i]? = some (.issued a ⟨a, .access .store p m, .store v⟩) ∧
      (replayMem w init h).cell p = v ∧
      (∀ (k : Nat) (x : Occurrence), i < k → h[k]? = some x → ¬ writesCell p x)) := by
  classical
  induction h using List.reverseRecOn with
  | nil => left; exact ⟨fun _ _ hk => by simp at hk, rfl⟩
  | append_singleton xs x ih =>
    have hs_xs : ∀ y ∈ xs, SupportedOcc y := fun y hy => hs y (List.mem_append_left _ hy)
    have hs_x : SupportedOcc x := hs x (List.mem_append_right _ (List.mem_singleton_self _))
    by_cases hwx : writesCell p x
    · cases hs_x with
      | seg _ =>
        obtain ⟨k, m, ha, _⟩ := hwx
        cases k <;> cases m <;> exact False.elim ha
      | load _ _ =>
        obtain ⟨k, _, ha, hw⟩ := hwx
        simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
        rcases ha with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hw
      | wait _ _ _ _ =>
        obtain ⟨k, _, ha, hw⟩ := hwx
        simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
        rcases ha with ⟨rfl, -, -⟩; simp [AccessKind.writes] at hw
      | store a q m v =>
        obtain ⟨k, m', ha, _⟩ := hwx
        simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
        rcases ha with ⟨rfl, hqp, hmm⟩
        subst hqp; subst hmm
        right
        refine ⟨xs.length, a, m', v, by simp, by simp, ?_, ?_⟩
        · rw [replayMem_append]; exact w.read_same _ p v
        · intro idx y hgt hidx
          have hlen := (List.getElem?_eq_some_iff.mp hidx).1
          simp at hlen; omega
    · have hstep := replayMem_step_other w (replayMem w init xs) x p hs_x hwx
      rcases ih hs_xs with ⟨hno, heq⟩ | ⟨i, a', m', v', hilt, hi, hval, hafter⟩
      · left
        refine ⟨?_, by rw [replayMem_append, hstep, heq]⟩
        intro k y hk
        by_cases hlt : k < xs.length
        · rw [List.getElem?_append_left hlt] at hk; exact hno k y hk
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hk
          cases hidx : k - xs.length with
          | zero => simp [hidx] at hk; subst hk; exact hwx
          | succ _ => simp [hidx] at hk
      · right
        refine ⟨i, a', m', v', by simp; omega, by rw [List.getElem?_append_left hilt]; exact hi,
          by rw [replayMem_append, hstep, hval], ?_⟩
        intro k y hgt hk
        by_cases hlt : k < xs.length
        · rw [List.getElem?_append_left hlt] at hk; exact hafter k y hgt hk
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hk
          cases hidx : k - xs.length with
          | zero => simp [hidx] at hk; subst hk; exact hwx
          | succ _ => simp [hidx] at hk

/-- **Last-write-before-wait theorem:** Whenever a `.wait (.word p) .eq n m` fires at history
index `j` and `(init.cell p).readAs .nat ≠ some n`, there exists a LAST store to `p` strictly
before `j` (at index `i < j`) whose stored value `v` satisfies `v.readAs .nat = some n`, and
NO occurrence strictly between `i` and `j` writes `p` (immediately yielding `ReadsFrom`!). -/
theorem last_write_before_wait {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    {j : Nat} {b : Agent} {p : Addr} {n : Nat} {m : Dist.Mode}
    (hj : f.history[j]? = some (.issued b ⟨b, .wait (.word p) .eq n m, .noValue⟩))
    (hneInit : (init.cell p).readAs .nat ≠ some n) :
    ∃ i a m' v, i < j ∧
      f.history[i]? = some (.issued a ⟨a, .access .store p m', .store v⟩) ∧
      v.readAs .nat = some n ∧
      (∀ k x, i < k → k < j → f.history[k]? = some x → ¬ writesCell p x) := by
  have hobs := (protocol_mem_eq_and_waits hsup run).2 j b p n m hj
  have hs_all := protocol_history_supported hsup run
  have hs_take : ∀ x ∈ f.history.take j, SupportedOcc x :=
    fun x hx => hs_all x (List.mem_of_mem_take hx)
  have hjlt : j < f.history.length := (List.getElem?_eq_some_iff.mp hj).1
  rcases replayMem_cases w init (f.history.take j) p hs_take with
    ⟨_, heq⟩ | ⟨i, a, m', v, hilt, hi, hval, hafter⟩
  · rw [heq] at hobs; exact absurd hobs hneInit
  · have hilt' : i < j := by
      have : (f.history.take j).length = j := List.length_take_of_le (Nat.le_of_lt hjlt)
      omega
    rw [List.getElem?_take_of_lt hilt'] at hi
    rw [hval] at hobs
    refine ⟨i, a, m', v, hilt', hi, hobs, ?_⟩
    intro k x h1 h2 hk
    have hk' : (f.history.take j)[k]? = some x := by rw [List.getElem?_take_of_lt h2]; exact hk
    exact hafter k x h1 hk'

private def PendingLoadInv (w : CellWrites) (init : DistState) (c : Config (List Protocol.Instr)) : Prop :=
  (∀ i a src,
    c.history[i]? = some (Occurrence.issued a ⟨a, Event.access .load src .plain, AccessValue.noValue⟩) →
    (∀ k, i < k → k < c.history.length → ∀ em, c.history[k]? ≠ some (Occurrence.issued a em)) →
    ∃ dst rest,
      (c.pc a = some (Cursor.ready (Protocol.store dst ((replayMem w init (c.history.take i)).cell src) :: rest)) ∨
       c.pc a = some (Cursor.waiting ⟨a, Event.access .store dst .plain,
         AccessValue.store ((replayMem w init (c.history.take i)).cell src)⟩ [] (fun _ => rest)))) ∧
  (∀ i j a src e d,
    i < j →
    c.history[i]? = some (Occurrence.issued a ⟨a, Event.access .load src .plain, AccessValue.noValue⟩) →
    c.history[j]? = some (Occurrence.issued a ⟨a, e, d⟩) →
    (∀ k, i < k → k < j → ∀ em, c.history[k]? ≠ some (Occurrence.issued a em)) →
    ∃ dst, e = Event.access .store dst .plain ∧
      d = AccessValue.store ((replayMem w init (c.history.take i)).cell src))

/-- Every `.access .load src .plain` in a supported `Protocol.launch` (which arises exclusively
from `Protocol.Instr.copy src dst`) is immediately followed in its actor's issued history by
`.access .store dst .plain` carrying `(replayMem w init (f.history.take i)).cell src`. -/
theorem protocol_copy_value {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    {i j : Nat} {a : Agent} {src : Addr} {e : Event} {d : AccessValue}
    (hlt : i < j)
    (hi : f.history[i]? = some (.issued a ⟨a, .access .load src .plain, .noValue⟩))
    (hj : f.history[j]? = some (.issued a ⟨a, e, d⟩))
    (hnext : ∀ k, i < k → k < j → ∀ em, f.history[k]? ≠ some (.issued a em)) :
    ∃ dst, e = .access .store dst .plain ∧ d = .store ((replayMem w init (f.history.take i)).cell src) := by
  have go : ∀ {u v : Config (List Protocol.Instr)} {ds},
      Run (Protocol.launch (mkEnv symm w) body) u ds v →
      SupportedCursor symm u →
      u.mem = replayMem w init u.history →
      PendingLoadInv w init u →
      PendingLoadInv w init v := by
    intro u v ds r
    induction r with
    | nil => exact fun _ _ h => h
    | @cons u mid v ch ds st _ ih =>
      intro inv hmem ⟨hpending, hpair⟩
      have hmem' : mid.mem = replayMem w init mid.history := by
        cases st with
        | @segment a pc seg mem atPC code _ _ success =>
          have hseg : seg = idleSegment a := code
          rw [hseg] at success ⊢; simp only [idleSegment, Option.some.injEq] at success; cases success
          rw [replayMem_append, ← hmem]; rfl
        | @fire a h tail k final vals atPC _ events =>
          obtain ⟨rfl, hact, hcase⟩ := inv.2.2 a (.waiting h tail k) atPC
          cases events with
          | cons _ _ _ fire rest =>
            cases rest; cases h with | mk actor ev val =>
              dsimp only at hact hcase; subst hact
              cases ev with
              | access kind p m =>
                cases kind with
                | load =>
                  cases m with
                  | plain =>
                    cases val with
                    | noValue => cases fire; rw [replayMem_append, ← hmem]; rfl
                    | _ => exact False.elim hcase
                  | _ => exact False.elim hcase
                | store =>
                  cases val with
                  | store v => cases fire; rw [replayMem_append, ← hmem]; rfl
                  | _ => exact False.elim hcase
                | update => exact False.elim hcase
              | wait c cmp n m =>
                cases c with
                | word p =>
                  cases cmp with
                  | eq =>
                    cases val with
                    | noValue => cases fire; rw [replayMem_append, ← hmem]; rfl
                    | _ => exact False.elim hcase
                  | _ => exact False.elim hcase
                | _ => exact False.elim hcase
              | _ => exact False.elim hcase
        | deliver hpend => rw [inv.1] at hpend; simp at hpend
      apply ih (supportedCursor_step inv st) hmem'
      cases st with
      | @segment a pc seg mem atPC code _ _ success =>
        have hseg : seg = idleSegment a := code
        rw [hseg] at success ⊢; simp only [idleSegment, Option.some.injEq] at success; cases success
        refine ⟨?_, ?_⟩
        · intro idx b src hidx hnone
          have hlt' : idx < u.history.length := by
            by_cases hlt1 : idx < u.history.length
            · exact hlt1
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt1)] at hidx
              cases hsub : idx - u.history.length with
              | zero => simp [hsub] at hidx
              | succ _ => simp [hsub] at hidx
          rw [List.getElem?_append_left hlt'] at hidx
          have hnone' : ∀ k, idx < k → k < u.history.length → ∀ em, u.history[k]? ≠ some (.issued b em) := by
            intro k h1 h2 em hk
            exact hnone k h1 (by simp; omega) em (by rw [List.getElem?_append_left h2]; exact hk)
          obtain ⟨dst, rest, hpc⟩ := hpending idx b src hidx hnone'
          rw [List.take_append_of_le_length (Nat.le_of_lt hlt')]
          by_cases hba : b = a
          · subst b
            rw [atPC] at hpc
            rcases hpc with heq | heq
            · injection heq with h1; injection h1 with hpcEq
              subst hpcEq
              refine ⟨dst, rest, Or.inr ?_⟩
              simp [Function.update_self, Protocol.launch, nextAction, Protocol.store, Next.cursor]
            · cases heq
          · refine ⟨dst, rest, ?_⟩
            simpa [Function.update_of_ne hba] using hpc
        · intro idx jdx b src ev' dv' hij hidx hjdx hno
          have hjlt : jdx < u.history.length := by
            by_cases h1 : jdx < u.history.length
            · exact h1
            · rw [List.getElem?_append_right (Nat.le_of_not_lt h1)] at hjdx
              cases hsub : jdx - u.history.length with
              | zero => simp [hsub] at hjdx
              | succ _ => simp [hsub] at hjdx
          have hilt : idx < u.history.length := Nat.lt_trans hij hjlt
          rw [List.getElem?_append_left hilt] at hidx
          rw [List.getElem?_append_left hjlt] at hjdx
          rw [List.take_append_of_le_length (Nat.le_of_lt hilt)]
          exact hpair idx jdx b src ev' dv' hij hidx hjdx (fun k h1 h2 em hk =>
            hno k h1 h2 em (by rw [List.getElem?_append_left (Nat.lt_trans h2 hjlt)]; exact hk))
      | @fire a h tail k final vals atPC _ events =>
        obtain ⟨rfl, hact, hcase⟩ := inv.2.2 a (.waiting h tail k) atPC
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases h with | mk actor ev val =>
            dsimp only at hact hcase; subst hact
            refine ⟨?_, ?_⟩
            · intro idx b src hidx hnone
              by_cases hlt1 : idx < u.history.length
              · rw [List.getElem?_append_left hlt1] at hidx
                by_cases hba : b = actor
                · subst b
                  exfalso
                  exact hnone u.history.length hlt1 (by simp) ⟨actor, ev, val⟩ (by simp)
                · have hnone' : ∀ k', idx < k' → k' < u.history.length → ∀ em, u.history[k']? ≠ some (.issued b em) := by
                    intro k' h1 h2 em hk'
                    exact hnone k' h1 (by simp; omega) em (by rw [List.getElem?_append_left h2]; exact hk')
                  obtain ⟨dst, rest, hpc⟩ := hpending idx b src hidx hnone'
                  rw [List.take_append_of_le_length (Nat.le_of_lt hlt1)]
                  exact ⟨dst, rest, by simpa [Function.update_of_ne hba] using hpc⟩
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt1)] at hidx
                cases hsub : idx - u.history.length with
                | succ _ => simp [hsub] at hidx
                | zero =>
                  have hidxEq : idx = u.history.length := by
                    have hlen := (List.getElem?_eq_some_iff.mp hidx).1
                    omega
                  simp only [hsub, List.getElem?_cons_zero, Option.some.injEq,
                    Occurrence.issued.injEq, Emission.mk.injEq] at hidx
                  rcases hidx with ⟨rfl, -, rfl, rfl⟩
                  cases fire
                  obtain ⟨_, ⟨dst, rest, hkEq⟩, _⟩ := hcase
                  refine ⟨dst, rest, Or.inl ?_⟩
                  rw [hidxEq, List.take_append_of_le_length (Nat.le_refl _), List.take_length, ← hmem]
                  simp [Function.update_self, hkEq]
            · intro idx jdx b src ev' dv' hij hidx hjdx hno
              by_cases hjlt : jdx < u.history.length
              · have hilt : idx < u.history.length := Nat.lt_trans hij hjlt
                rw [List.getElem?_append_left hilt] at hidx
                rw [List.getElem?_append_left hjlt] at hjdx
                rw [List.take_append_of_le_length (Nat.le_of_lt hilt)]
                exact hpair idx jdx b src ev' dv' hij hidx hjdx (fun k' h1 h2 em hk' =>
                  hno k' h1 h2 em (by rw [List.getElem?_append_left (Nat.lt_trans h2 hjlt)]; exact hk'))
              · rw [List.getElem?_append_right (Nat.le_of_not_lt hjlt)] at hjdx
                cases hsub : jdx - u.history.length with
                | succ _ => simp [hsub] at hjdx
                | zero =>
                  have hjEq : jdx = u.history.length := by
                    have hlen := (List.getElem?_eq_some_iff.mp hjdx).1
                    omega
                  simp only [hsub, List.getElem?_cons_zero, Option.some.injEq,
                    Occurrence.issued.injEq, Emission.mk.injEq] at hjdx
                  rcases hjdx with ⟨rfl, -, rfl, rfl⟩
                  have hilt : idx < u.history.length := by omega
                  rw [List.getElem?_append_left hilt] at hidx
                  have hno' : ∀ k', idx < k' → k' < u.history.length → ∀ em, u.history[k']? ≠ some (.issued actor em) := by
                    intro k' h1 h2 em hk'
                    exact hno k' h1 (by omega) em (by rw [List.getElem?_append_left h2]; exact hk')
                  obtain ⟨dst, rest, hpc⟩ := hpending idx actor src hidx hno'
                  rw [atPC] at hpc
                  rcases hpc with hbad | heq
                  · cases hbad
                  · injection heq with h1
                    injection h1 with hEm _ _
                    injection hEm with _ hEv hVal
                    rw [List.take_append_of_le_length (Nat.le_of_lt hilt)]
                    exact ⟨dst, hEv, hVal⟩
      | deliver hpend => rw [inv.1] at hpend; simp at hpend
  have hinv := go run (supportedCursor_init symm w body init hsup) rfl
    ⟨fun _ _ _ hi => by simp [Launch.initial] at hi,
     fun _ _ _ _ _ _ _ hi => by simp [Launch.initial] at hi⟩
  exact hinv.2 i j a src e d hlt hi hj hnext

/-! ## 8. Per-Actor Issued-Event Order Correspondence with `scriptTrace` -/

/-- Extract all `(historyIndex, event, accessValue)` triples issued by actor `a` in `h`,
preserving exact history order. -/
def actorIssued (a : Agent) (h : History) : List (Nat × Event × AccessValue) :=
  (List.zipIdx h).filterMap fun
    | (.issued b ⟨_, e, d⟩, idx) => if b == a then some (idx, e, d) else none
    | _ => none

private theorem actorIssued_append_segment (a b : Agent) (h : History) (rs ws : Set Addr) :
    actorIssued a (h ++ [.segment b rs ws]) = actorIssued a h := by
  unfold actorIssued
  rw [List.zipIdx_append, List.filterMap_append]
  simp [List.zipIdx]

private theorem actorIssued_append_issued_eq (a : Agent) (h : History) (e : Event) (d : AccessValue) :
    actorIssued a (h ++ [.issued a ⟨a, e, d⟩]) = actorIssued a h ++ [(h.length, e, d)] := by
  unfold actorIssued
  rw [List.zipIdx_append, List.filterMap_append]
  simp [List.zipIdx]

private theorem actorIssued_append_issued_ne (a b : Agent) (hne : b ≠ a) (h : History)
    (e : Event) (d : AccessValue) :
    actorIssued a (h ++ [.issued b ⟨b, e, d⟩]) = actorIssued a h := by
  unfold actorIssued
  rw [List.zipIdx_append, List.filterMap_append]
  simp [List.zipIdx, List.filterMap_nil, hne]

/-- Every element of `actorIssued a h` points to an `.issued a` occurrence in `h`,
its indices are strictly increasing, and its projected event list equals `f.trace.filter (·.1 == a)`. -/
theorem actorIssued_spec {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    (a : Agent) :
    (actorIssued a f.history).map (fun x => (a, x.2.1)) =
      f.trace.filter (fun y => decide (y.1 = a)) ∧
    (actorIssued a f.history).Pairwise (fun x y => x.1 < y.1) ∧
    (∀ idx e d, (idx, e, d) ∈ actorIssued a f.history ↔
      f.history[idx]? = some (.issued a ⟨a, e, d⟩)) := by
  have hs := protocol_history_supported hsup run
  have h1 : ∀ h : History, (∀ x ∈ h, SupportedOcc x) →
      (actorIssued a h).map (fun x => (a, x.2.1)) =
        (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)) ∧
      (actorIssued a h).Pairwise (fun x y => x.1 < y.1) ∧
      (∀ idx e d, (idx, e, d) ∈ actorIssued a h ↔ h[idx]? = some (.issued a ⟨a, e, d⟩)) := by
    intro h hh
    induction h using List.reverseRecOn with
    | nil =>
      refine ⟨rfl, .nil, fun idx e d => by simp [actorIssued]⟩
    | append_singleton xs x ih =>
      have hxs : ∀ y ∈ xs, SupportedOcc y := fun y hy => hh y (List.mem_append_left _ hy)
      have hx : SupportedOcc x := hh x (List.mem_append_right _ (List.mem_singleton_self _))
      obtain ⟨hmap, hpw, hmem⟩ := ih hxs
      have hlt_all : ∀ p ∈ actorIssued a xs, p.1 < xs.length := by
        intro p hp
        rcases p with ⟨idx, e, d⟩
        exact (List.getElem?_eq_some_iff.mp ((hmem idx e d).mp hp)).1
      have handleIssued : ∀ (b : Agent) (ev : Event) (val : AccessValue),
          (actorIssued a (xs ++ [Occurrence.issued b ⟨b, ev, val⟩])).map (fun z => (a, z.2.1)) =
            ((xs ++ [Occurrence.issued b ⟨b, ev, val⟩]).filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)) ∧
          (actorIssued a (xs ++ [Occurrence.issued b ⟨b, ev, val⟩])).Pairwise (fun z₁ z₂ => z₁.1 < z₂.1) ∧
          (∀ idx e d, (idx, e, d) ∈ actorIssued a (xs ++ [Occurrence.issued b ⟨b, ev, val⟩]) ↔
            (xs ++ [Occurrence.issued b ⟨b, ev, val⟩])[idx]? = some (Occurrence.issued a ⟨a, e, d⟩)) := by
        intro b ev val
        by_cases hba : b = a
        · subst b
          rw [actorIssued_append_issued_eq]
          refine ⟨by simp [List.map_append, List.filterMap_append, List.filter_append, Occurrence.event?, hmap],
            List.pairwise_append.mpr ⟨hpw, List.pairwise_singleton _ _, fun u hu v hv => by
              simp at hv; subst hv; exact hlt_all u hu⟩,
            fun idx e d => ?_⟩
          simp only [List.mem_append, List.mem_singleton, Prod.mk.injEq, hmem]
          constructor
          · rintro (hi | ⟨rfl, rfl, rfl⟩)
            · rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi
            · simp
          · intro hi
            by_cases hlt : idx < xs.length
            · left; rwa [List.getElem?_append_left hlt] at hi
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
              cases hsub : idx - xs.length with
              | zero =>
                have hidxEq : idx = xs.length := by
                  have hlen := (List.getElem?_eq_some_iff.mp hi).1; omega
                simp only [hsub, List.getElem?_cons_zero, Option.some.injEq,
                  Occurrence.issued.injEq, Emission.mk.injEq] at hi
                right; exact ⟨hidxEq, hi.2.2.1.symm, hi.2.2.2.symm⟩
              | succ _ => simp [hsub] at hi
        · rw [actorIssued_append_issued_ne a b hba]
          refine ⟨by simp [List.filterMap_append, List.filter_append, Occurrence.event?, hba, hmap],
            hpw, fun idx e d => ?_⟩
          rw [hmem idx e d]
          constructor
          · intro hi; rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi
          · intro hi
            by_cases hlt : idx < xs.length
            · rwa [List.getElem?_append_left hlt] at hi
            · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
              cases hsub : idx - xs.length with
              | zero =>
                simp only [hsub, List.getElem?_cons_zero, Option.some.injEq,
                  Occurrence.issued.injEq] at hi
                exact absurd hi.1 hba
              | succ _ => simp [hsub] at hi
      cases hx with
      | seg b =>
        rw [actorIssued_append_segment]
        refine ⟨by simpa [List.filterMap_append, Occurrence.event?] using hmap, hpw, fun idx e d => ?_⟩
        rw [hmem idx e d]
        constructor
        · intro hi; rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi
        · intro hi
          by_cases hlt : idx < xs.length
          · rwa [List.getElem?_append_left hlt] at hi
          · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hi
            cases hsub : idx - xs.length with
            | zero => simp [hsub] at hi
            | succ _ => simp [hsub] at hi
      | load b p => exact handleIssued b _ _
      | store b p m v => exact handleIssued b _ _
      | wait b p n m => exact handleIssued b _ _
  exact h1 f.history hs

/-- Per-actor script-prefix theorem. -/
theorem actorIssued_prefix {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    (a : Agent) :
    (actorIssued a f.history).map (fun x => (a, x.2.1)) <+:
      scriptTrace a ((body a).getD []) := by
  rw [(actorIssued_spec hsup run a).1]
  refine Protocol.script_prefix ?_ run a
  intro b tr
  cases hb : body b with
  | none => simp [scriptTrace]
  | some code => exact supported_noInit (hsup b code hb) tr

/-- Per-actor script-completion theorem. -/
theorem actorIssued_complete {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    (done : Complete f) (a : Agent) :
    (actorIssued a f.history).map (fun x => (a, x.2.1)) =
      scriptTrace a ((body a).getD []) := by
  rw [(actorIssued_spec hsup run a).1]
  refine Protocol.script_complete ?_ run done a
  intro b tr
  cases hb : body b with
  | none => simp [scriptTrace]
  | some code => exact supported_noInit (hsup b code hb) tr

theorem pairwise_lt_of_getElem? {α : Type} {f : α → Nat} {xs : List α}
    (hpw : xs.Pairwise (fun x y => f x < f y)) {p q : Nat} {x y : α}
    (hpq : p < q) (hx : xs[p]? = some x) (hy : xs[q]? = some y) :
    f x < f y := by
  obtain ⟨hp, rfl⟩ := List.getElem?_eq_some_iff.mp hx
  obtain ⟨hq, rfl⟩ := List.getElem?_eq_some_iff.mp hy
  exact List.pairwise_iff_getElem.mp hpw p q hp hq hpq

theorem prefix_getElem? {α β : Type} {g : α → β} {xs : List α} {ys : List β}
    (hpref : xs.map g <+: ys) {p : Nat} {x : α} (hx : xs[p]? = some x) :
    ys[p]? = some (g x) := by
  obtain ⟨rest, hEq⟩ := hpref
  have hlt : p < (xs.map g).length := by
    simp [(List.getElem?_eq_some_iff.mp hx).1]
  rw [← hEq, List.getElem?_append_left hlt, List.getElem?_map, hx]
  rfl

theorem actorIssued_at_pos {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    {a : Agent} {pos : Nat} {e : Event}
    (hlt : pos < (actorIssued a f.history).length)
    (hscript : (scriptTrace a ((body a).getD []))[pos]? = some (a, e)) :
    ∃ idx d, (actorIssued a f.history)[pos]? = some (idx, e, d) ∧
      f.history[idx]? = some (.issued a ⟨a, e, d⟩) := by
  have hget : ∃ t, (actorIssued a f.history)[pos]? = some t :=
    ⟨(actorIssued a f.history)[pos], List.getElem?_eq_getElem hlt⟩
  obtain ⟨⟨idx, e', d⟩, hpos⟩ := hget
  have hpre := prefix_getElem? (actorIssued_prefix hsup run a) hpos
  rw [hscript] at hpre
  injection hpre with hp; injection hp with _ heEq
  subst heEq
  exact ⟨idx, d, hpos, ((actorIssued_spec hsup run a).2.2 idx e d).mp (List.mem_of_getElem? hpos)⟩

theorem issued_has_script_pos {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    {a : Agent} {j : Nat} {e : Event} {d : AccessValue}
    (hj : f.history[j]? = some (.issued a ⟨a, e, d⟩)) :
    ∃ pos, pos < (actorIssued a f.history).length ∧
      (actorIssued a f.history)[pos]? = some (j, e, d) ∧
      (scriptTrace a ((body a).getD []))[pos]? = some (a, e) := by
  have hmem := ((actorIssued_spec hsup run a).2.2 j e d).mpr hj
  obtain ⟨pos, hlt, hget⟩ := List.mem_iff_getElem.mp hmem
  have hpos : (actorIssued a f.history)[pos]? = some (j, e, d) := by
    rw [List.getElem?_eq_getElem hlt, hget]
  exact ⟨pos, hlt, hpos, prefix_getElem? (actorIssued_prefix hsup run a) hpos⟩

theorem actorIssued_consecutive_no_between {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    {a : Agent} {pos i j : Nat} {e₁ e₂ : Event} {d₁ d₂ : AccessValue}
    (h1 : (actorIssued a f.history)[pos]? = some (i, e₁, d₁))
    (h2 : (actorIssued a f.history)[pos + 1]? = some (j, e₂, d₂)) :
    i < j ∧ ∀ k, i < k → k < j → ∀ em, f.history[k]? ≠ some (.issued a em) := by
  have hspec := actorIssued_spec hsup run a
  have hij : i < j := pairwise_lt_of_getElem? hspec.2.1 (Nat.lt_succ_self pos) h1 h2
  refine ⟨hij, fun k hk1 hk2 em hk => ?_⟩
  have hmem : (k, em.event, em.data) ∈ actorIssued a f.history := by
    have hs := protocol_history_supported hsup run _ (List.mem_of_getElem? hk)
    cases hs with
    | load _ _ => exact (hspec.2.2 k _ _).mpr hk
    | store _ _ _ _ => exact (hspec.2.2 k _ _).mpr hk
    | wait _ _ _ _ => exact (hspec.2.2 k _ _).mpr hk
  obtain ⟨r, hrlt, hrget⟩ := List.mem_iff_getElem.mp hmem
  have hrpos : (actorIssued a f.history)[r]? = some (k, em.event, em.data) := by
    rw [List.getElem?_eq_getElem hrlt, hrget]
  by_cases hrle : r ≤ pos
  · rcases Nat.lt_or_eq_of_le hrle with hlt | rfl
    · have := pairwise_lt_of_getElem? hspec.2.1 hlt hrpos h1; omega
    · rw [h1] at hrpos; cases hrpos; omega
  · have hge : pos + 1 ≤ r := by omega
    rcases Nat.lt_or_eq_of_le hge with hlt | rfl
    · have := pairwise_lt_of_getElem? hspec.2.1 hlt h2 hrpos; omega
    · rw [h2] at hrpos; cases hrpos; omega

/-! ## 9. Kernel-Checked Concrete Replay Engine and Symbolic Run Combinators -/

namespace Replay

structure Prefix (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr)) where
  cfg : Config (List Protocol.Instr)
  pending : cfg.pending = []
  clean : ∀ x ∈ cfg.trace, ∀ t, x.2 ≠ .initiate t

private theorem Prefix.free {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    (s : Prefix env body) (p : Addr) : ¬ InFlight s.cfg.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : s.cfg.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr; intro x hx; simp [s.clean x hx t]
  simp [Transfer.pending, hz] at pos

def start (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr))
    (s : DistState) : Prefix env body :=
  ⟨(Protocol.launch env body).initial s, rfl, by simp [Machine.trace, Launch.initial]⟩

private abbrev Advance (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr))
    (s : Prefix env body) (a : Agent) :=
  Σ' t : Prefix env body, step (Protocol.launch env body) s.cfg (.agent a) t.cfg

private def enter (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr))
    (s : Prefix env body) (a : Agent) (pc : List Protocol.Instr)
    (h : s.cfg.pc a = some (.ready pc)) : Advance env body s a := by
  let t : Config (List Protocol.Instr) := { s.cfg with
    history := s.cfg.history ++ [.segment a ∅ ∅]
    pc := Function.update s.cfg.pc a ((nextAction a id pc).cursor) }
  refine ⟨⟨t, s.pending, ?_⟩, ?_⟩
  · simpa [t, Machine.trace, Occurrence.event?, List.filterMap_append] using s.clean
  · exact step.segment (seg := idleSegment a) h rfl rfl (by simp [idleSegment]) rfl

private def issue (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr))
    (s : Prefix env body) (a : Agent) (e : Event) (d : AccessValue)
    (k : List (Option MemCell) → List Protocol.Instr) (mem : DistState) (v : Option MemCell)
    (cursor : s.cfg.pc a = some (.waiting ⟨a, e, d⟩ [] k))
    (owned : a.within a) (accessible : e.AccessibleBy (Protocol.launch env body).symm a)
    (plain : ∀ t, e ≠ .initiate t)
    (fire : Fire (Protocol.launch env body) s.cfg.toMachine ⟨a, e, d⟩ mem s.cfg.pending v) :
    Advance env body s a := by
  let m : Machine := ⟨mem, s.cfg.history ++ [.issued a ⟨a, e, d⟩], s.cfg.pending⟩
  let t : Config (List Protocol.Instr) := { m with pc := Function.update s.cfg.pc a (some (.ready (k [v]))) }
  refine ⟨⟨t, s.pending, ?_⟩, ?_⟩
  · intro x hx
    simp [t, m, Machine.trace, List.filterMap_append, Occurrence.event?] at hx
    rcases hx with prev | rfl
    · exact s.clean x (List.mem_filterMap.mpr prev)
    · exact plain
  · apply step.fire (final := m) (values := [v]) cursor
    · simpa using owned
    · refine .cons accessible (fun _ p _ _ => s.free p) ?_ fire (.nil _)
      rintro (⟨prior, member, _⟩ | ⟨_, prior, member, _⟩) <;> simp [s.pending] at member

/-- Advance actor `a` by one S4 step. -/
def tick (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr))
    (s : Prefix env body) (a : Agent) : Option (Advance env body s a) := do
  match h : s.cfg.pc a with
  | some (.ready pc) => return enter env body s a pc h
  | some (.waiting ⟨actor, e, d⟩ [] k) =>
    if ha : actor = a then
      if ho : a.within a then
        if accessible : e.accesses.all (fun (_, p, _) => decide (AccessibleAt (Protocol.launch env body).symm a p)) then
          have access : e.AccessibleBy (Protocol.launch env body).symm a := fun k p m member =>
            of_decide_eq_true (List.all_eq_true.mp accessible (k, p, m) member)
          match e, d, h, access with
          | .access .store p m, .store v, h, acc =>
            return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
              (by intro t bad; cases bad) (.store a p m v)
          | .access .load p .plain, .noValue, h, acc =>
            return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
              (by intro t bad; cases bad) (.load a p .plain)
          | .wait (.word p) .eq n m, .noValue, h, acc =>
            if hn : (s.cfg.mem.cell p).readAs .nat = some n then
              return issue env body s a _ _ k _ _ (ha ▸ h) ho acc
                (by intro t bad; cases bad) (.wait a (.word p) .eq n m n hn rfl)
            else none
          | _, _, _, _ => none
        else none
      else none
    else none
  | _ => none

/-- Replay a list of actor choices, returning a real kernel-checked `Run` certificate. -/
def replay (env : Launch (List Protocol.Instr)) (body : Agent → Option (List Protocol.Instr))
    (s : Prefix env body) : (agents : List Agent) →
    Option (Σ' t : Prefix env body, Run (Protocol.launch env body) s.cfg (agents.map Choice.agent) t.cfg)
  | [] => some ⟨s, .nil _⟩
  | a :: as => do
    let ⟨next, h⟩ ← tick env body s a
    let ⟨final, rest⟩ ← replay env body next as
    return ⟨final, .cons h rest⟩

end Replay

theorem run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (h₁ : Run l s cs₁ t) (h₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction h₁ with
  | nil _ => exact h₂
  | cons st _ ih => exact .cons st (ih h₂)

private theorem free_after_seg {s : Config (List Protocol.Instr)} {a : Agent}
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∀ q : Addr, ¬ InFlight (List.filterMap Occurrence.event? (s.history ++ [Occurrence.segment a ∅ ∅])) q := by
  rintro q ⟨tr, hpos, _⟩
  have htr : List.filterMap Occurrence.event? (s.history ++ [Occurrence.segment a ∅ ∅]) = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  rw [htr] at hpos
  have hz : s.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    apply List.countP_eq_zero.mpr; intro x hx; simp [hclean x hx tr]
  simp [Transfer.pending, hz] at hpos

theorem step_finish {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent}
    (hpc : s.pc a = some (.ready [])) :
    Run (Protocol.launch env body) s [.agent a]
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a none } :=
  Run.cons (step.segment (seg := idleSegment a) hpc rfl rfl (by simp [idleSegment]) rfl) (Run.nil _)

theorem step_emit_store {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent} {p : Addr} {m : Dist.Mode} {v : MemCell}
    {rest : List Protocol.Instr}
    (hpc : s.pc a = some (.ready (.emit (.access .store p m) (.store v) :: rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hacc : AccessibleAt env.symm a p) :
    Run (Protocol.launch env body) s [.agent a, .agent a]
      { mem := env.cells.put s.mem p v
        history := s.history ++ [.segment a ∅ ∅, .issued a ⟨a, .access .store p m, .store v⟩]
        pending := s.pending
        pc := Function.update s.pc a (some (.ready rest)) } := by
  have h1 : step (Protocol.launch env body) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (some (.waiting ⟨a, .access .store p m, .store v⟩ [] (fun _ => rest))) } :=
    step.segment (seg := idleSegment a) hpc rfl rfl (by simp [idleSegment]) rfl
  have haccE : (Event.access .store p m).AccessibleBy (Protocol.launch env body).symm a := by
    intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hacc
  have h2 := step.fire (l := Protocol.launch env body) (a := a) (k := fun _ => rest)
    (s := { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a (some (.waiting ⟨a, .access .store p m, .store v⟩ [] (fun _ => rest))) })
    (by simp)
    (by intro x hx; simp at hx; subst hx; exact Protocol.withinSelf a)
    (.cons haccE (fun _ q _ _ => free_after_seg hclean q)
      (by rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [hp] at hm)
      (.store a p m v) (.nil _))
  simpa [Function.update_idem, List.append_assoc] using Run.cons h1 (Run.cons h2 (Run.nil _))

theorem step_emit_wait {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent} {p : Addr} {n : Nat} {m : Dist.Mode}
    {rest : List Protocol.Instr}
    (hpc : s.pc a = some (.ready (.emit (.wait (.word p) .eq n m) .noValue :: rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hacc : AccessibleAt env.symm a p)
    (hval : (s.mem.cell p).readAs .nat = some n) :
    Run (Protocol.launch env body) s [.agent a, .agent a]
      { mem := s.mem
        history := s.history ++ [.segment a ∅ ∅, .issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩]
        pending := s.pending
        pc := Function.update s.pc a (some (.ready rest)) } := by
  have h1 : step (Protocol.launch env body) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (some (.waiting ⟨a, .wait (.word p) .eq n m, .noValue⟩ [] (fun _ => rest))) } :=
    step.segment (seg := idleSegment a) hpc rfl rfl (by simp [idleSegment]) rfl
  have haccE : (Event.wait (.word p) .eq n m).AccessibleBy (Protocol.launch env body).symm a := by
    intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hacc
  have h2 := step.fire (l := Protocol.launch env body) (a := a) (k := fun _ => rest)
    (s := { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a (some (.waiting ⟨a, .wait (.word p) .eq n m, .noValue⟩ [] (fun _ => rest))) })
    (by simp)
    (by intro x hx; simp at hx; subst hx; exact Protocol.withinSelf a)
    (.cons haccE (fun _ q _ _ => free_after_seg hclean q)
      (by rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [hp] at hm)
      (.wait a (.word p) .eq n m n hval rfl) (.nil _))
  simpa [Function.update_idem, List.append_assoc] using Run.cons h1 (Run.cons h2 (Run.nil _))

theorem step_copy {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent} {src dst : Addr}
    {rest : List Protocol.Instr}
    (hpc : s.pc a = some (.ready (.copy src dst :: rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (haccS : AccessibleAt env.symm a src)
    (haccD : AccessibleAt env.symm a dst) :
    Run (Protocol.launch env body) s [.agent a, .agent a, .agent a, .agent a]
      { mem := env.cells.put s.mem dst (s.mem.cell src)
        history := s.history ++
          [.segment a ∅ ∅,
           .issued a ⟨a, .access .load src .plain, .noValue⟩,
           .segment a ∅ ∅,
           .issued a ⟨a, .access .store dst .plain, .store (s.mem.cell src)⟩]
        pending := s.pending
        pc := Function.update s.pc a (some (.ready rest)) } := by
  let cont : List (Option MemCell) → List Protocol.Instr :=
    fun rs => match rs with | [some v] => Protocol.store dst v :: rest | _ => []
  have h1 : step (Protocol.launch env body) s (.agent a)
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a (some (.waiting ⟨a, .access .load src .plain, .noValue⟩ [] cont)) } :=
    step.segment (seg := idleSegment a) hpc rfl rfl (by simp [idleSegment]) rfl
  have haccL : (Event.access .load src .plain).AccessibleBy (Protocol.launch env body).symm a := by
    intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact haccS
  have h2 := step.fire (l := Protocol.launch env body) (a := a) (k := cont)
    (s := { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a (some (.waiting ⟨a, .access .load src .plain, .noValue⟩ [] cont)) })
    (by simp)
    (by intro x hx; simp at hx; subst hx; exact Protocol.withinSelf a)
    (.cons haccL (fun _ q _ _ => free_after_seg hclean q)
      (by rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> simp [hp] at hm)
      (.load a src .plain) (.nil _))
  have hclean2 : ∀ x ∈ List.filterMap Occurrence.event?
      (s.history ++ [Occurrence.segment a ∅ ∅] ++ [Occurrence.issued a ⟨a, .access .load src .plain, .noValue⟩]),
      ∀ tr, x.2 ≠ .initiate tr := by
    intro x hx tr
    simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
      List.append_nil, List.mem_append, List.mem_singleton] at hx
    rcases hx with hprev | rfl
    · exact hclean x hprev tr
    · intro bad; cases bad
  let mid : Config (List Protocol.Instr) :=
    { mem := s.mem
      history := s.history ++ [Occurrence.segment a ∅ ∅] ++ [Occurrence.issued a ⟨a, .access .load src .plain, .noValue⟩]
      pending := s.pending
      pc := Function.update (Function.update s.pc a (some (.waiting ⟨a, .access .load src .plain, .noValue⟩ [] cont))) a
        (some (.ready (cont [some (s.mem.cell src)]))) }
  have h12 : Run (Protocol.launch env body) s [.agent a, .agent a] mid :=
    Run.cons h1 (Run.cons h2 (Run.nil _))
  have h34 := step_emit_store (env := env) (body := body) (s := mid) (a := a)
    (p := dst) (m := .plain) (v := s.mem.cell src) (rest := rest)
    (by simp [mid, cont, Protocol.store]) hp hclean2 haccD
  have hrun := run_trans h12 h34
  simp only [mid, Function.update_idem, List.append_assoc, List.cons_append, List.nil_append] at hrun
  exact hrun

/-- Generic store-value invariant: if every static `.emit (.access .store p m) (.store v)` in
`body a` satisfies `P a p m v` and every `.copy _ dst` in `body a` satisfies `∀ v, P a dst .plain v`,
then every `.issued a ⟨a, .access .store p m, .store v⟩` in every reachable history satisfies `P a p m v`. -/
theorem protocol_store_val_pred {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (P : Agent → Addr → Dist.Mode → MemCell → Prop)
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (hEmit : ∀ a code, body a = some code →
      ∀ p m v, (.emit (.access .store p m) (.store v)) ∈ code → P a p m v)
    (hCopy : ∀ a code, body a = some code →
      ∀ src dst, (.copy src dst) ∈ code → ∀ v, P a dst .plain v)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f) :
    ∀ x ∈ f.history, ∀ a p m v,
      x = .issued a ⟨a, .access .store p m, .store v⟩ → P a p m v := by
  let CodeOK (a : Agent) (code : List Protocol.Instr) : Prop :=
    (∀ p m v, (.emit (.access .store p m) (.store v)) ∈ code → P a p m v) ∧
    (∀ src dst, (.copy src dst) ∈ code → ∀ v, P a dst .plain v)
  let CurOK (c : Config (List Protocol.Instr)) : Prop :=
    ∀ a cur, c.pc a = some cur →
      match cur with
      | .ready code => CodeOK a code
      | .waiting h t k =>
        t = [] ∧ h.actor = a ∧
        (∀ p m v, h.event = .access .store p m → h.data = .store v → P a p m v) ∧
        (∀ rs, CodeOK a (k rs))
  have hgo : ∀ {u v : Config (List Protocol.Instr)} {ds},
      Run (Protocol.launch (mkEnv symm w) body) u ds v →
      SupportedCursor symm u →
      CurOK u →
      (∀ x ∈ u.history, ∀ a p m val, x = .issued a ⟨a, .access .store p m, .store val⟩ → P a p m val) →
      ∀ x ∈ v.history, ∀ a p m val, x = .issued a ⟨a, .access .store p m, .store val⟩ → P a p m val := by
    intro u v ds r
    induction r with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      intro inv hcur hhist
      apply ih (supportedCursor_step inv st)
      · cases st with
        | @segment b pc seg mem atB _ _ _ _ =>
          obtain ⟨hE, hC⟩ := hcur b (.ready pc) atB
          intro a cur hpc
          by_cases hab : a = b
          · subst a; simp only [Function.update_self] at hpc
            cases pc with
            | nil => simp [Protocol.launch, nextAction, Next.cursor] at hpc
            | cons ins rest =>
              have hrest : CodeOK b rest :=
                ⟨fun p m v hm => hE p m v (List.mem_cons_of_mem _ hm),
                 fun src dst hm => hC src dst (List.mem_cons_of_mem _ hm)⟩
              cases ins with
              | copy src dst =>
                simp only [Protocol.launch, nextAction, Next.cursor, Option.some.injEq] at hpc
                cases hpc
                refine ⟨rfl, rfl, (fun _ _ _ heq _ => by cases heq), fun rs => ?_⟩
                cases rs with
                | nil => exact ⟨(fun _ _ _ hm => by dsimp only at hm; cases hm), (fun _ _ hm => by dsimp only at hm; cases hm)⟩
                | cons r0 rs' =>
                  cases rs' with
                  | nil =>
                    cases r0 with
                    | none => exact ⟨(fun _ _ _ hm => by dsimp only at hm; cases hm), (fun _ _ hm => by dsimp only at hm; cases hm)⟩
                    | some cv =>
                      refine ⟨fun p m v hm => ?_, fun s' d' hm => ?_⟩
                      · rcases List.mem_cons.mp hm with h1 | h2
                        · simp only [Protocol.store, Protocol.Instr.emit.injEq,
                            Event.access.injEq, AccessValue.store.injEq] at h1
                          rcases h1 with ⟨⟨-, rfl, rfl⟩, rfl⟩
                          exact hC src p (List.mem_cons_self ..) v
                        · exact hrest.1 p m v h2
                      · rcases List.mem_cons.mp hm with h1 | h2
                        · simp [Protocol.store] at h1
                        · exact hrest.2 s' d' h2
                  | cons _ _ => exact ⟨(fun _ _ _ hm => by cases r0 <;> simp at hm), (fun _ _ hm => by cases r0 <;> simp at hm)⟩
              | emit e d =>
                simp only [Protocol.launch, nextAction, Next.cursor, Option.some.injEq] at hpc
                cases hpc
                refine ⟨rfl, rfl, fun p m v heq hval => ?_, fun _ => hrest⟩
                subst heq; subst hval
                exact hE p m v (List.mem_cons_self ..)
          · exact hcur a cur (by simpa [Function.update_of_ne hab] using hpc)
        | @fire b h' t' k' fin vs atB _ evs =>
          obtain ⟨rfl, hact, _, hkOK⟩ := hcur b (.waiting h' t' k') atB
          intro a cur hpc
          by_cases hab : a = b
          · subst a; simp only [Function.update_self, Option.some.injEq] at hpc; cases hpc
            exact hkOK vs
          · exact hcur a cur (by simpa [Function.update_of_ne hab] using hpc)
        | deliver hpend => rw [inv.1] at hpend; simp at hpend
      · cases st with
        | @segment b pc seg mem atB _ _ _ _ =>
          intro x hx a p m val hEq
          simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with prev | rfl
          · exact hhist x prev a p m val hEq
          · cases hEq
        | @fire b h' t' k' fin vs atB _ evs =>
          obtain ⟨rfl, hact, hEvOK, _⟩ := hcur b (.waiting h' t' k') atB
          cases evs with
          | cons _ _ _ _ tl =>
            cases tl
            intro x hx a p m val hEq
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with prev | rfl
            · exact hhist x prev a p m val hEq
            · cases h' with | mk actor ev dt =>
                dsimp only at hact hEvOK; subst hact
                simp only [Occurrence.issued.injEq, Emission.mk.injEq] at hEq
                rcases hEq with ⟨rfl, -, rfl, rfl⟩
                exact hEvOK p m val rfl rfl
        | deliver hpend => rw [inv.1] at hpend; simp at hpend
  refine hgo run (supportedCursor_init symm w body init hsup) ?_ (by intro x hx; cases hx)
  intro a cur hpc
  simp only [Launch.initial, Protocol.launch] at hpc
  cases hb : body a with
  | none => simp [hb] at hpc
  | some code =>
    simp only [hb, Option.map_some, Option.some.injEq] at hpc; cases hpc
    exact ⟨hEmit a code hb, hCopy a code hb⟩

/-- Convenience corollary: if every waited cell `p` starts `.nat`-typed in `init` and every
store to `p` in `body` stores a `.nat`-typed value (and no `.copy` targets `p`), then every
reachable state `f` keeps `(f.mem.cell p).readAs .nat = some actual`, discharging `protocol_no_fault`'s
`hnat` premise directly. -/
theorem protocol_nat_cell_preserved {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)} {p : Addr}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (hinit : ∃ n, (init.cell p).readAs .nat = some n)
    (hEmit : ∀ a code, body a = some code →
      ∀ m v, (.emit (.access .store p m) (.store v)) ∈ code → ∃ n, v.readAs .nat = some n)
    (hCopy : ∀ a code, body a = some code → ∀ src, (.copy src p) ∉ code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f) :
    ∃ actual, (f.mem.cell p).readAs .nat = some actual := by
  have hmem := (protocol_mem_eq_and_waits hsup run).1
  have hsupp := protocol_history_supported hsup run
  rw [hmem]
  rcases replayMem_cases w init f.history p hsupp with
    ⟨_, hEq⟩ | ⟨i, a, m, v, _, hi, hEq, _⟩
  · rw [hEq]; exact hinit
  · rw [hEq]
    have hP := protocol_store_val_pred (fun _ q _ val => q = p → ∃ n, val.readAs .nat = some n)
      hsup
      (fun a code hb q m val hm hqp => by subst hqp; exact hEmit a code hb m val hm)
      (fun a code hb src dst hm _ hdp => by subst hdp; exact False.elim (hCopy a code hb src hm))
      run
    exact hP _ (List.mem_of_getElem? hi) a p m v rfl rfl

/-- Existential wrapper around `step_copy` preserving `pending = []` and clean trace. -/
theorem run_copy {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent} {src dst : Addr} {rest : List Protocol.Instr}
    (hpc : s.pc a = some (.ready (.copy src dst :: rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hsrc : AccessibleAt env.symm a src) (hdst : AccessibleAt env.symm a dst) :
    ∃ cs t, Run (Protocol.launch env body) s cs t ∧
      t.mem = env.cells.put s.mem dst (s.mem.cell src) ∧
      t.history = s.history ++
        [.segment a ∅ ∅,
         .issued a ⟨a, .access .load src .plain, .noValue⟩,
         .segment a ∅ ∅,
         .issued a ⟨a, .access .store dst .plain, .store (s.mem.cell src)⟩] ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc a (some (.ready rest)) := by
  refine ⟨_, _, step_copy hpc hp hclean hsrc hdst, rfl, rfl, hp, ?_, rfl⟩
  intro x hx tr
  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with hprev | rfl | rfl
  · exact hclean x hprev tr
  · intro b; cases b
  · intro b; cases b

/-- Existential wrapper around `step_emit_store` preserving `pending = []` and clean trace. -/
theorem run_emit_store {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent} {p : Addr} {m : Dist.Mode} {v : MemCell}
    {rest : List Protocol.Instr}
    (hpc : s.pc a = some (.ready (.emit (.access .store p m) (.store v) :: rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hacc : AccessibleAt env.symm a p) :
    ∃ cs t, Run (Protocol.launch env body) s cs t ∧
      t.mem = env.cells.put s.mem p v ∧
      t.history = s.history ++
        [.segment a ∅ ∅,
         .issued a ⟨a, .access .store p m, .store v⟩] ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc a (some (.ready rest)) := by
  refine ⟨_, _, step_emit_store hpc hp hclean hacc, rfl, rfl, hp, ?_, rfl⟩
  intro x hx tr
  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with hprev | rfl
  · exact hclean x hprev tr
  · intro b; cases b

/-- Existential wrapper around `step_emit_wait` preserving `pending = []` and clean trace. -/
theorem run_emit_wait {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent} {p : Addr} {n : Nat} {m : Dist.Mode}
    {rest : List Protocol.Instr}
    (hpc : s.pc a = some (.ready (.emit (.wait (.word p) .eq n m) .noValue :: rest)))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr)
    (hacc : AccessibleAt env.symm a p)
    (hval : (s.mem.cell p).readAs .nat = some n) :
    ∃ cs t, Run (Protocol.launch env body) s cs t ∧
      t.mem = s.mem ∧
      t.history = s.history ++
        [.segment a ∅ ∅,
         .issued a ⟨a, .wait (.word p) .eq n m, .noValue⟩] ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc a (some (.ready rest)) := by
  refine ⟨_, _, step_emit_wait hpc hp hclean hacc hval, rfl, rfl, hp, ?_, rfl⟩
  intro x hx tr
  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with hprev | rfl
  · exact hclean x hprev tr
  · intro b; cases b

/-- Existential wrapper around `step_finish` preserving `pending = []` and clean trace. -/
theorem run_finish {env : Launch (List Protocol.Instr)} {body : Agent → Option (List Protocol.Instr)}
    {s : Config (List Protocol.Instr)} {a : Agent}
    (hpc : s.pc a = some (.ready []))
    (hp : s.pending = [])
    (hclean : ∀ x ∈ s.trace, ∀ tr, x.2 ≠ .initiate tr) :
    ∃ cs t, Run (Protocol.launch env body) s cs t ∧
      t.mem = s.mem ∧
      t.history = s.history ++ [.segment a ∅ ∅] ∧
      t.pending = [] ∧
      (∀ x ∈ t.trace, ∀ tr, x.2 ≠ .initiate tr) ∧
      t.pc = Function.update s.pc a none := by
  refine ⟨_, _, step_finish hpc, rfl, rfl, hp, ?_, rfl⟩
  simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hclean

/-- On any `SupportedOcc` history of a `Protocol.launch (mkEnv symm w) body`, the only `DirectHB`
edges that can exist are `po` and `sync` (from a store release to a wait acquire whose modes pair
at `.global`). Thus any predicate `P : Nat → Prop` closed under those two edge families is
preserved by transitive `HB`. -/
theorem hb_preserves_of_no_cross {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {h : List Occurrence} {p : Addr}
    (hsupp : ∀ x ∈ h, SupportedOcc x)
    (P : Nat → Prop)
    (hpo : ∀ i j x y, i < j → h[i]? = some x → h[j]? = some y →
      x.program? = y.program? → P i → P j)
    (hsync : ∀ i j a1 a2 q m1 m2 v1 n2, i < j →
      h[i]? = some (.issued a1 ⟨a1, .access .store q m1, .store v1⟩) →
      h[j]? = some (.issued a2 ⟨a2, .wait (.word q) .eq n2 m2, .noValue⟩) →
      Mode.Pairs .global p a1 a2 m1 m2 → P i → P j) :
    ∀ i j, HB (Protocol.launch (mkEnv symm w) body) h p i j → P i → P j := by
  have hstep : ∀ i j, DirectHB (Protocol.launch (mkEnv symm w) body) h p i j → P i → P j := by
    intro i j ⟨x, y, hx, hy, hlt, hdir⟩ hPi
    have hsx := hsupp x (List.mem_of_getElem? hx)
    have hsy := hsupp y (List.mem_of_getElem? hy)
    rcases hdir with ⟨act, hxa, hya⟩ | hround | ⟨_, _, hinit, _⟩ | ⟨ae1, ae2, c, m, hxE, hyE, hrel, _, hsyncE⟩ |
        hcnt | hbar | hq
    · exact hpo i j x y hlt hx hy (by rw [hxa, hya]) hPi
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hbi, _⟩ := hround
      rw [hx] at hbi; cases hsx <;> simp [Occurrence.event?] at hbi
    · cases hsx <;> simp [Occurrence.event?] at hinit
    · cases hsx with
      | seg _ => simp [Occurrence.event?] at hxE
      | load _ _ =>
        simp only [Occurrence.event?, Option.some.injEq] at hxE; subst hxE
        simp [Event.releaseOf?, AccessKind.writes] at hrel
      | wait _ _ _ _ =>
        simp only [Occurrence.event?, Option.some.injEq] at hxE; subst hxE
        simp [Event.releaseOf?] at hrel
      | store a1 q1 m1 v1 =>
        simp only [Occurrence.event?, Option.some.injEq] at hxE; subst hxE
        cases hsy with
        | seg _ => simp [Occurrence.event?] at hyE
        | load _ _ =>
          simp only [Occurrence.event?, Option.some.injEq] at hyE; subst hyE
          obtain ⟨_, _, _, _, hacq, hpairs⟩ := hsyncE
          simp only [Event.acquireOf?, AccessKind.reads, Option.some.injEq, Prod.mk.injEq] at hacq
          rcases hacq with ⟨_, rfl⟩
          simp [Mode.Pairs] at hpairs
        | store _ _ _ _ =>
          simp only [Occurrence.event?, Option.some.injEq] at hyE; subst hyE
          obtain ⟨_, _, _, _, hacq, _⟩ := hsyncE
          simp [Event.acquireOf?, AccessKind.reads] at hacq
        | wait a2 q2 n2 m2 =>
          simp only [Occurrence.event?, Option.some.injEq] at hyE; subst hyE
          obtain ⟨c', m1', m2', hrel', hacq', hpairs⟩ := hsyncE
          simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq,
            Prod.mk.injEq] at hrel'
          rcases hrel' with ⟨rfl, rfl⟩
          simp only [Event.acquireOf?, Option.some.injEq, Prod.mk.injEq, Counter.word.injEq] at hacq'
          rcases hacq' with ⟨rfl, rfl⟩
          exact hsync i j a1 a2 q2 m1 m2 v1 n2 hlt hx hy hpairs hPi
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hbi, hbump, _⟩ := hcnt
      rw [hx] at hbi
      cases hsx <;> simp [Occurrence.event?] at hbi
      all_goals (rcases hbi with ⟨_, rfl⟩; simp [Event.bump?] at hbump)
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [hx] at hdel; cases hsx <;> simp at hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq
      rw [hx] at hdel; cases hsx <;> simp at hdel
  intro i j hhb
  induction hhb with
  | single d => exact hstep _ _ d
  | tail _ d ih => intro hPi; exact hstep _ _ d (ih hPi)

/-- Per-event static store-value table for a straight-line `List Protocol.Instr`:
`.copy` produces two `none` slots (dynamic copy values), an explicit `.emit (.access .store _ _) (.store v)`
produces `some v`, and any other `.emit` (e.g. `.wait`) produces `none`. -/
def instrEmitData : List Protocol.Instr → List (Option MemCell)
  | [] => []
  | .copy _ _ :: rest => none :: none :: instrEmitData rest
  | .emit (.access .store _ _) (.store v) :: rest => some v :: instrEmitData rest
  | .emit _ _ :: rest => none :: instrEmitData rest

private def DataRefines : List (Option MemCell) → List (Option MemCell) → Prop
  | [], [] => True
  | none :: xs, _ :: ys => DataRefines xs ys
  | some v :: xs, some v' :: ys => v = v' ∧ DataRefines xs ys
  | _, _ => False

private theorem dataRefines_refl (xs : List (Option MemCell)) : DataRefines xs xs := by
  induction xs with
  | nil => trivial
  | cons x xs ih =>
    cases x with
    | none => exact ih
    | some v => exact ⟨rfl, ih⟩

/-- If an actor `a`'s script has an explicit static store value `some v` at position `pos` of
`instrEmitData ((body a).getD [])`, then on every reachable run the `pos`-th issued event of `a`
carries `.store v` as its emitted data. -/
theorem actorIssued_emit_data_at_pos {symm : RegionName → Bool} {w : CellWrites}
    {body : Agent → Option (List Protocol.Instr)} {init : DistState} {cs : Schedule}
    {f : Config (List Protocol.Instr)}
    (hsup : ∀ a code, body a = some code → SupportedCode symm a code)
    (run : Run (Protocol.launch (mkEnv symm w) body) ((Protocol.launch (mkEnv symm w) body).initial init) cs f)
    {a : Agent} {pos idx : Nat} {e : Event} {d : AccessValue} {v : MemCell}
    (hget : (actorIssued a f.history)[pos]? = some (idx, e, d))
    (hdata : (instrEmitData ((body a).getD []))[pos]? = some (some v)) :
    d = .store v := by
  let Inv (c : Config (List Protocol.Instr)) : Prop :=
    SupportedCursor symm c ∧
    ∀ b,
      (∀ (p' i' : Nat) (e' : Event) (d' : AccessValue) (v' : MemCell),
        (actorIssued b c.history)[p']? = some (i', e', d') →
        (instrEmitData ((body b).getD []))[p']? = some (some v') → d' = .store v') ∧
      match c.pc b with
      | none => True
      | some (.ready code) =>
        DataRefines ((instrEmitData ((body b).getD [])).drop (actorIssued b c.history).length) (instrEmitData code)
      | some (.waiting h t k) =>
        t = [] ∧ h.actor = b ∧
        match h.event, h.data with
        | .access .load _ .plain, .noValue =>
          ∃ dst rest, k = (fun rs => match rs with | [some cv] => Protocol.store dst cv :: rest | _ => []) ∧
            DataRefines ((instrEmitData ((body b).getD [])).drop (actorIssued b c.history).length)
              (none :: none :: instrEmitData rest)
        | .access .store _ _, .store sv =>
          ∃ rest, k = (fun _ => rest) ∧
            DataRefines ((instrEmitData ((body b).getD [])).drop (actorIssued b c.history).length)
              (some sv :: instrEmitData rest)
        | .wait _ _ _ _, .noValue =>
          ∃ rest, k = (fun _ => rest) ∧
            DataRefines ((instrEmitData ((body b).getD [])).drop (actorIssued b c.history).length)
              (none :: instrEmitData rest)
        | _, _ => False
  have hgo : ∀ {c cs' c'}, Run (Protocol.launch (mkEnv symm w) body) c cs' c' → Inv c → Inv c' := by
    intro c cs' c' hr
    induction hr with
    | nil _ => exact id
    | @cons s s' t act rest st _ ih =>
      intro ⟨hsupS, hcur⟩
      apply ih
      refine ⟨supportedCursor_step hsupS st, ?_⟩
      intro b
      cases st with
      | @segment a0 pc seg mem atA _ _ _ _ =>
        have hact : actorIssued b (s.history ++ [.segment a0 (seg.reads s.mem) (seg.writes s.mem)]) = actorIssued b s.history := by
          simp [actorIssued, List.zipIdx_append]
        rw [hact]
        refine ⟨(hcur b).1, ?_⟩
        by_cases hba : b = a0
        · subst b
          simp only [Function.update_self]
          have hcurA := (hcur a0).2; rw [atA] at hcurA
          have hsupA := hsupS.2.2 a0 (.ready pc) atA
          cases pc with
          | nil => simp [Protocol.launch, nextAction, Next.cursor]
          | cons ins tail =>
            have hhead := hsupA ins (List.mem_cons_self ..)
            cases ins with
            | copy src dst =>
              dsimp only [Protocol.launch, nextAction, Next.cursor]
              exact ⟨rfl, rfl, dst, tail, rfl, hcurA⟩
            | emit e0 d0 =>
              dsimp only [Protocol.launch, nextAction, Next.cursor]
              cases e0 with
              | access kind p0 m0 =>
                cases kind <;> cases d0 <;> try exact False.elim hhead
                exact ⟨rfl, rfl, tail, rfl, hcurA⟩
              | wait c0 cmp0 n0 m0 =>
                cases c0 <;> cases cmp0 <;> cases d0 <;> try exact False.elim hhead
                exact ⟨rfl, rfl, tail, rfl, hcurA⟩
              | _ => exact False.elim hhead
        · simp only [Function.update_of_ne hba]; exact (hcur b).2
      | @fire a0 h' t' k' fin vs atA _ evs =>
        have hcurA := (hcur a0).2; rw [atA] at hcurA
        obtain ⟨rfl, hact, hwait⟩ := hcurA
        cases evs with
        | cons _ _ _ hfire tl =>
          cases tl
          have hactEq : actorIssued b (s.history ++ [.issued a0 h']) =
              if b = a0 then actorIssued b s.history ++ [(s.history.length, h'.event, h'.data)]
              else actorIssued b s.history := by
            unfold actorIssued
            rw [List.zipIdx_append]
            simp only [List.zipIdx_cons, List.zipIdx_nil, List.filterMap_append,
              List.filterMap_cons, List.filterMap_nil]
            by_cases hba : b = a0
            · subst b; simp
            · simp [hba, Ne.symm hba]
          dsimp only
          rw [hactEq]
          by_cases hba : b = a0
          · subst b
            simp only [↓reduceIte, Function.update_self]
            have hdrop : ∀ (xs : List (Option MemCell)) (n : Nat), xs.drop n = match xs[n]? with | none => [] | some x => x :: xs.drop (n + 1) := by
              intro xs n
              induction xs generalizing n with
              | nil => simp
              | cons x xs ih =>
                cases n with
                | zero => simp
                | succ n => simpa using ih n
            cases hev : h'.event with
            | access kind p0 m0 =>
              cases kind with
              | load =>
                cases m0 <;> cases hd0 : h'.data <;> rw [hev, hd0] at hwait <;> try exact False.elim hwait
                obtain ⟨dst, tail, rfl, href⟩ := hwait
                have hhd : (instrEmitData ((body a0).getD []))[ (actorIssued a0 s.history).length ]? = some none := by
                  rw [hdrop] at href
                  cases hq : (instrEmitData ((body a0).getD []))[ (actorIssued a0 s.history).length ]? with
                  | none => rw [hq] at href; exact False.elim href
                  | some opt =>
                    rw [hq] at href
                    cases opt with
                    | none => rfl
                    | some _ => exact False.elim href
                have htailRef : DataRefines ((instrEmitData ((body a0).getD [])).drop ((actorIssued a0 s.history).length + 1))
                    (none :: instrEmitData tail) := by
                  rw [hdrop, hhd] at href; exact href
                constructor
                · intro p' i' e' d' v' hget' hd'
                  by_cases hlt : p' < (actorIssued a0 s.history).length
                  · rw [List.getElem?_append_left hlt] at hget'
                    exact (hcur a0).1 p' i' e' d' v' hget' hd'
                  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hget'
                    cases hdiff : p' - (actorIssued a0 s.history).length with
                    | zero =>
                      have hpeq : p' = (actorIssued a0 s.history).length := by omega
                      subst hpeq; rw [hhd] at hd'; cases hd'
                    | succ _ => rw [hdiff] at hget'; simp at hget'
                · rw [List.length_append, List.length_singleton]
                  cases hfire with
                  | load =>
                    simp only [Protocol.store, instrEmitData]
                    cases hnext : (instrEmitData ((body a0).getD [])).drop ((actorIssued a0 s.history).length + 1) with
                    | nil => rw [hnext] at htailRef; exact False.elim htailRef
                    | cons x0 xs0 =>
                      rw [hnext] at htailRef
                      cases x0 with
                      | none => exact htailRef
                      | some _ => exact False.elim htailRef
                  | _ => simp at hev
              | store =>
                cases hd0 : h'.data <;> rw [hev, hd0] at hwait <;> try exact False.elim hwait
                rename_i sv
                obtain ⟨tail, rfl, href⟩ := hwait
                have hhd : ∀ v', (instrEmitData ((body a0).getD []))[ (actorIssued a0 s.history).length ]? = some (some v') → v' = sv := by
                  intro v' hv'
                  rw [hdrop, hv'] at href; exact href.1
                have htailRef : DataRefines ((instrEmitData ((body a0).getD [])).drop ((actorIssued a0 s.history).length + 1))
                    (instrEmitData tail) := by
                  rw [hdrop] at href
                  cases hq : (instrEmitData ((body a0).getD []))[ (actorIssued a0 s.history).length ]? with
                  | none => rw [hq] at href; exact False.elim href
                  | some opt =>
                    rw [hq] at href
                    cases opt with
                    | none => exact href
                    | some _ => exact href.2
                constructor
                · intro p' i' e' d' v' hget' hd'
                  by_cases hlt : p' < (actorIssued a0 s.history).length
                  · rw [List.getElem?_append_left hlt] at hget'
                    exact (hcur a0).1 p' i' e' d' v' hget' hd'
                  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hget'
                    cases hdiff : p' - (actorIssued a0 s.history).length with
                    | zero =>
                      have hpeq : p' = (actorIssued a0 s.history).length := by omega
                      subst hpeq
                      rw [hdiff] at hget'; simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hget'
                      rcases hget' with ⟨-, -, rfl⟩
                      exact congrArg AccessValue.store (hhd v' hd').symm
                    | succ _ => rw [hdiff] at hget'; simp at hget'
                · rw [List.length_append, List.length_singleton]; exact htailRef
              | update => rw [hev] at hwait; exact False.elim hwait
            | wait c0 cmp0 n0 m0 =>
              cases hd0 : h'.data <;> rw [hev, hd0] at hwait <;> try exact False.elim hwait
              obtain ⟨tail, rfl, href⟩ := hwait
              have hhd : (instrEmitData ((body a0).getD []))[ (actorIssued a0 s.history).length ]? = some none := by
                rw [hdrop] at href
                cases hq : (instrEmitData ((body a0).getD []))[ (actorIssued a0 s.history).length ]? with
                | none => rw [hq] at href; exact False.elim href
                | some opt =>
                  rw [hq] at href
                  cases opt with
                  | none => rfl
                  | some _ => exact False.elim href
              have htailRef : DataRefines ((instrEmitData ((body a0).getD [])).drop ((actorIssued a0 s.history).length + 1))
                  (instrEmitData tail) := by
                rw [hdrop, hhd] at href; exact href
              constructor
              · intro p' i' e' d' v' hget' hd'
                by_cases hlt : p' < (actorIssued a0 s.history).length
                · rw [List.getElem?_append_left hlt] at hget'
                  exact (hcur a0).1 p' i' e' d' v' hget' hd'
                · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at hget'
                  cases hdiff : p' - (actorIssued a0 s.history).length with
                  | zero =>
                    have hpeq : p' = (actorIssued a0 s.history).length := by omega
                    subst hpeq; rw [hhd] at hd'; cases hd'
                  | succ _ => rw [hdiff] at hget'; simp at hget'
              · rw [List.length_append, List.length_singleton]; exact htailRef
            | _ => rw [hev] at hwait; exact False.elim hwait
          · simp only [if_neg hba, Function.update_of_ne hba]; exact hcur b
      | deliver hpend => rw [hsupS.1] at hpend; simp at hpend
  have hinit : Inv ((Protocol.launch (mkEnv symm w) body).initial init) := by
    refine ⟨supportedCursor_init symm w body init hsup, fun b => ⟨fun _ _ _ _ _ hg _ => by simp [Launch.initial, actorIssued] at hg, ?_⟩⟩
    simp only [Launch.initial, Protocol.launch, actorIssued, List.zipIdx_nil, List.filterMap_nil,
      List.length_nil, List.drop_zero]
    cases hb : body b with
    | none => trivial
    | some code => exact dataRefines_refl (instrEmitData code)
  exact ((hgo run hinit).2 a).1 pos idx e d v hget hdata

#axiomsClean symmOfNames_mem
#axiomsClean symmOfNames_not_mem
#axiomsClean regName_ne
#axiomsClean syncThreads_lower_tilelangSync
#axiomsClean lowerProgramAgent_eq_of_checkSym
#axiomsClean protocol_sound
#axiomsClean protocol_no_fault
#axiomsClean protocol_history_supported
#axiomsClean protocol_store_val_pred
#axiomsClean protocol_nat_cell_preserved
#axiomsClean hb_of_po
#axiomsClean hb_of_sys_rel_acq
#axiomsClean protocol_mem_eq_and_waits
#axiomsClean replayMem_cases
#axiomsClean last_write_before_wait
#axiomsClean protocol_copy_value
#axiomsClean actorIssued_spec
#axiomsClean actorIssued_prefix
#axiomsClean actorIssued_complete
#axiomsClean actorIssued_consecutive_no_between
#axiomsClean run_copy
#axiomsClean run_emit_store
#axiomsClean run_emit_wait
#axiomsClean run_finish
#axiomsClean hb_preserves_of_no_cross
#axiomsClean actorIssued_emit_data_at_pos

/--
info: Trust assumptions used by protocol_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions protocol_no_fault
/--
info: Trust assumptions used by last_write_before_wait:
  none
-/
#guard_msgs in #print_trust_assumptions last_write_before_wait
/--
info: Trust assumptions used by protocol_copy_value:
  none
-/
#guard_msgs in #print_trust_assumptions protocol_copy_value
/--
info: Trust assumptions used by lowerProgramAgent_eq_of_checkSym:
  none
-/
#guard_msgs in #print_trust_assumptions lowerProgramAgent_eq_of_checkSym

end VeriTile.Bench.TileScaleTutorials.Common
