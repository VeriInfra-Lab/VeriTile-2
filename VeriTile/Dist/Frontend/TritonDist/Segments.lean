-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:154-168
-- Licence: MIT
-- Changes: transcribed to Lean; expand the K11 helper with fresh argument bindings
import VeriTile.Dist.Frontend.TritonDist.RawPython
import VeriTile.Dist.Frontend.TritonDist.SignedIntegers
import VeriTile.Dist.Frontend.TritonDist.DL
import VeriTile.Dist.Frontend.TritonDist.Shmem
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra
import VeriTile.Dist.Frontend.RegionHandoff
import VeriTile.Dist.State
import VeriTile.Dist.Footprint.Stmt
import VeriTile.Triton.KernelLemmas.EvalHelpers
import VeriTile.Triton.Semantics.ProgramRewrite

/-! Compose the signed call frontends with the base Triton algorithm IR.
The resulting body retains control flow and the inputs and continuations of
distributed calls. Base `Stmt.atomicAdd` statements, at any depth, are cut
out of the code as atomic nodes (#696). The operands of these nodes, and of
the loops and branches lifted around them, are assigned to registers in the
preceding code, so a load in them stays in a segment (#755). Instantiation
and event projection consume this IR. -/

/-- Infer implicit CTA/lane handoffs for a source quotation. A source-transcription
client may retain the ordinary body for an unprojected kernel. Explicit SIMT
regions always go through the region checks. -/
register_option tritonDist.inferImplicitRegions : Bool := {
  defValue := Bool.true
  descr := "infer implicit CTA/lane handoffs for distributed source quotations"
}

/-- A13 reading 3 (#1476, D3 repairs C8 and C11; signed 2026-12-15, owner list 34): elected
thread-0 SET signals followed by a `quiet` and an exit barrier on a lane-source
path (`CheckedLaneScope`). `scripts/check_implicit_region_exceptions.py` allows it
only on the repaired D3 quotation and on the reading's tests (Coverage). -/
register_option tritonDist.a13Reading3 : Bool := {
  defValue := Bool.false
  descr := "A13 reading 3: elected thread-0 SET signals with a quiet and an exit barrier on lane-source paths (allowlisted declarations only)"
}

namespace VeriTile.Dist.Frontend.TritonDist

open Lean Meta Elab Term
open VeriTile.Triton VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist

inductive Call where
  | dl (call : DL.Call)
  | shmem (call : Shmem.Call)
  | shmemThreadZero (call : Shmem.Call)
  | extra (call : LanguageExtra.Call)
  | simtParam (width : Bool)
  | gridBarrier (cooperative : Syntax)
  | selectRole (reg : RegName)
  | handoff (entry : Bool)

structure ResultRegister where
  name : RegName
  dtype : TileDType
  shape : TileShape

/-- Source element declarations retained before algorithm IR erases fixed integer widths. -/
inductive SignalStorage where
  | i32 | i64 | u64 | other
  deriving DecidableEq

private def SignalStorage.agrees : SignalStorage → SignalRegion.Reading → Bool
  | .i32, .int32 | .i64, .int64 | .i64, .nvshmem Bool.true | .u64, .nvshmem Bool.false => Bool.true
  | _, _ => Bool.false

structure CallSite where
  id : Nat
  call : Call
  operands : List RegName
  dest : Option ResultRegister
  /-- The earlier wait site whose token this call consumes. -/
  waitSource : Option Nat
  operandTypes : List ResultRegister
  /-- The pointer's element dtype at an atomic add site (#766). -/
  element : Option TileDType := none
  /-- `language_extra.atomic_add` requires an integer pointer element (E-TD19, #793). -/
  intElementOnly : Bool := Bool.false
  /-- Original region values survive peer aliases and pointer offsets. -/
  sourceStorage : List (RegionName × SignalStorage) := []

private def CallSite.checkedReading (site : CallSite) (layout : Addr → Option SignalRegion.Reading)
    (p : Addr) : Option (Option SignalRegion.Reading) := do
  let r := layout p
  if let some view := r then
    guard (site.sourceStorage.all fun (name, storage) => name != p.region || storage.agrees view)
  return r

inductive LoopBounds where
  | counted (stop : RegName)
  | natRange (start stop step : RegName)
  | intRange (start stop step : RegName)

/-- The registers that hold the address of a lifted atomic. -/
inductive AtomicAddress (dtype : TileDType) where
  | region (region : Region dtype) (offset : RegName)
  | ptr (ptr : RegName)

inductive Node where
  | code (stmts : List Stmt)
  | site (call : CallSite)
  | loop (index : RegName) (bounds : LoopBounds) (body : List Node)
  | branch (condition : RegName) (thenBody elseBody : List Node)
  /-- A base `Stmt.atomicAdd`, cut out of its segment (Q3 (a) of #696). Its
  operands are registers that the preceding code assigns (#755). -/
  | atomic (id : Nat) {dtype : TileDType} (numeric : NumericDType dtype) (shape : TileShape)
      (address : AtomicAddress dtype) (value : RegName) (mask : Option RegName)

mutual
private def noAtomicStmt : Stmt → Bool
  | .atomicAdd .. | .atomicRMW .. => Bool.false
  | .forLoop _ _ body | .forRange _ _ _ _ body | .forRangeDyn _ _ _ _ body
  | .forRangeInt _ _ _ _ body | .ifThen _ body => noAtomicStmts body
  | .ifThenElse _ yes no => noAtomicStmts yes && noAtomicStmts no
  | .assign .. | .store .. => Bool.true

def noAtomicStmts : List Stmt → Bool
  | [] => Bool.true
  | stmt :: rest => noAtomicStmt stmt && noAtomicStmts rest
end

private def joinCode : List Node → List Node → List Node
  | [.code a], .code b :: rest => .code (a ++ b) :: rest
  | head, tail => head ++ tail

/-- The register of a lifted operand. Each lifted node reads its registers
once, on entry, right after the preceding code assigns them, so nested nodes
reuse the same names. -/
private def liftReg (root role : String) : RegName := root ++ "lift_" ++ role

/-- Assign a base atomic's operands to registers (#755), in the order upstream
`stepStmt` evaluates them. A block-pointer atomic has no projection and stays code. -/
private def liftAtomic (root : String) (id : Nat) : Stmt → Option (List Node)
  | @Stmt.atomicAdd dtype numeric shape mem value mask =>
    let (maskCode, maskReg) : List Stmt × Option RegName := match mask with
      | .none => ([], none)
      | .mask m | .maskOther m _ => ([.assign .bool shape (liftReg root "mask") m], some (liftReg root "mask"))
    let lifted := fun (address : Stmt) (reg : AtomicAddress dtype) => some
      [.code (.assign dtype shape (liftReg root "value") value :: maskCode ++ [address]),
        .atomic id numeric shape reg (liftReg root "value") maskReg]
    match mem with
    | .region region offset =>
      lifted (.assign .nat shape (liftReg root "offset") offset) (.region region (liftReg root "offset"))
    | .ptr ptr => lifted (.assign .ptr shape (liftReg root "ptr") ptr) (.ptr (liftReg root "ptr"))
    | .blockPtr .. => none
  | _ => none

/-- A loop lifted around an atomic, after the code that assigns its bounds. -/
private def liftRange (root : String) (dtype : TileDType) (index : RegName)
    (start stop : Op dtype []) (step : Op .nat []) (body : List Node) : List Node :=
  let (start', stop', step') := (liftReg root "start", liftReg root "stop", liftReg root "step")
  let bounds := if dtype = .int then LoopBounds.intRange start' stop' step' else .natRange start' stop' step'
  [.code [.assign dtype [] start' start, .assign dtype [] stop' stop, .assign .nat [] step' step],
    .loop index bounds body]

/-- A branch lifted around an atomic, after the code that assigns its condition. -/
private def liftBranch (root : String) (condition : Op .bool []) (yes no : List Node) : List Node :=
  [.code [.assign .bool [] (liftReg root "condition") condition], .branch (liftReg root "condition") yes no]

mutual
/-- Cut every base `Stmt.atomicAdd`, at any depth, out of upstream code (Q3 (a)
of #696). A loop or branch that holds one becomes a front-end node; other
statements stay code. The operands of the new nodes are assigned to registers
named from `root` in the code before them (#755). Atomics are numbered from
`id` for the order parameter. `Stmt.atomicRMW` stays code, where the
projection rejects it. -/
def cutStmt (root : String) : Nat → Stmt → List Node × Nat
  | id, stmt@(.atomicAdd ..) => match liftAtomic root id stmt with
    | some nodes => (nodes, id + 1)
    | none => ([.code [stmt]], id)
  | id, stmt@(.forLoop index n body) =>
    let (nodes, next) := cutStmts root id body
    if next = id then ([.code [stmt]], id)
    else ([.code [.assign .nat [] (liftReg root "stop") (.constNat n)],
      .loop index (.counted (liftReg root "stop")) nodes], next)
  | id, stmt@(.forRange index start stop step body) =>
    let (nodes, next) := cutStmts root id body
    if next = id then ([.code [stmt]], id)
    else (liftRange root .nat index (.constNat start) (.constNat stop) (.constNat step) nodes, next)
  | id, stmt@(.forRangeDyn index start stop step body) =>
    let (nodes, next) := cutStmts root id body
    if next = id then ([.code [stmt]], id) else (liftRange root .nat index start stop step nodes, next)
  | id, stmt@(.forRangeInt index start stop step body) =>
    let (nodes, next) := cutStmts root id body
    if next = id then ([.code [stmt]], id) else (liftRange root .int index start stop step nodes, next)
  | id, stmt@(.ifThen condition body) =>
    let (nodes, next) := cutStmts root id body
    if next = id then ([.code [stmt]], id) else (liftBranch root condition nodes [], next)
  | id, stmt@(.ifThenElse condition yes no) =>
    let (thenNodes, mid) := cutStmts root id yes
    let (elseNodes, next) := cutStmts root mid no
    if next = id then ([.code [stmt]], id) else (liftBranch root condition thenNodes elseNodes, next)
  | id, stmt => ([.code [stmt]], id)

def cutStmts (root : String) : Nat → List Stmt → List Node × Nat
  | id, [] => ([], id)
  | id, stmt :: rest =>
    let (head, mid) := cutStmt root id stmt
    let (tail, next) := cutStmts root mid rest
    (joinCode head tail, next)
end

mutual
/-- Apply `cutStmts` to every code node, keeping atomic-free code unchanged. -/
def cutNode (root : String) : Nat → Node → List Node × Nat
  | id, .code stmts => if noAtomicStmts stmts then ([.code stmts], id) else cutStmts root id stmts
  | id, .loop index bounds body =>
    let (nodes, next) := cutNodes root id body
    ([.loop index bounds nodes], next)
  | id, .branch condition yes no =>
    let (thenNodes, mid) := cutNodes root id yes
    let (elseNodes, next) := cutNodes root mid no
    ([.branch condition thenNodes elseNodes], next)
  | id, node => ([node], id)

def cutNodes (root : String) : Nat → List Node → List Node × Nat
  | id, [] => ([], id)
  | id, node :: rest =>
    let (head, mid) := cutNode root id node
    let (tail, next) := cutNodes root mid rest
    (head ++ tail, next)
end

/-- The ports are base Triton's metadata for the rewritten quotation. They
include loads inserted for result type inference, and exclude distributed
accesses that have no base load or store. Use the statements and events to
compute footprints. The nodes hold no base `Stmt.atomicAdd` outside a block
pointer; `cutNodes` moves each into an atomic node. -/
structure Body where
  inputs : List RegionName
  outputs : List RegionName
  nodes : List Node

/-- A launch selects exactly one of the two source-derived programs per agent.
The internal selector binds a fresh scalar and emits no event. -/
def Body.forRoles (cta lanes : Body) (reg : RegName) : Body :=
  let select : CallSite := {
    id := 0
    call := .selectRole reg
    operands := []
    dest := none
    waitSource := none
    operandTypes := []
    sourceStorage := []
  }
  ⟨(cta.inputs ++ lanes.inputs).eraseDups, (cta.outputs ++ lanes.outputs).eraseDups,
    [.site select, .branch reg lanes.nodes cta.nodes]⟩

/-- Whole-kernel SIMT elaboration starts with the internal lane-parameter cut. -/
def Body.wholeSimt (body : Body) : Bool :=
  match body.nodes with
  | .site site :: _ =>
    match site.call with
    | .simtParam width => !width
    | _ => Bool.false
  | _ => Bool.false

set_option maxHeartbeats 1600000 in
/-- The registers an expression reads. Every constructor is listed, so a new
one with operands cannot be skipped silently. -/
private def opRegs : Op d sh → List RegName
  | .const _ => []
  | .constFloat _ _ => []
  | .constNat _ => []
  | .constInt _ => []
  | .constBool _ => []
  | .negInf => []
  | .programId _ => []
  | .numPrograms _ => []
  | .ref _ _ name => [name]
  | .arange _ => []
  | .philox4x32 _ _ _ seed c0 c1 c2 c3 => opRegs seed ++ (opRegs c0 ++ (opRegs c1 ++ (opRegs c2 ++ opRegs c3)))
  | .uniform32 word => opRegs word
  | .rand _ seed offsets => opRegs seed ++ opRegs offsets
  | .randTensor _ seed offsets => opRegs seed ++ opRegs offsets
  | .broadcast e _ => opRegs e
  | .full _ e => opRegs e
  | .withPrecision _ _ e => opRegs e
  | .castFloat _ _ e => opRegs e
  | .castNatToInt e => opRegs e
  | .negFloat _ e => opRegs e
  | .absFloat _ e => opRegs e
  | .floatToInt _ _ _ e => opRegs e
  | .floatToNat _ _ _ e => opRegs e
  | .castIntToNat e => opRegs e
  | .castRealToInt8 e => opRegs e
  | .decodeFloat8E5 _ e => opRegs e
  | .add _ _ a b => opRegs a ++ opRegs b
  | .sub _ _ a b => opRegs a ++ opRegs b
  | .mul _ _ a b => opRegs a ++ opRegs b
  | .div _ _ a b => opRegs a ++ opRegs b
  | .divRN _ a b => opRegs a ++ opRegs b
  | .floorDiv _ _ a b => opRegs a ++ opRegs b
  | .mod _ _ a b => opRegs a ++ opRegs b
  | .bitAnd _ a b => opRegs a ++ opRegs b
  | .bitOr _ a b => opRegs a ++ opRegs b
  | .bitXor _ a b => opRegs a ++ opRegs b
  | .shiftLeft _ a b => opRegs a ++ opRegs b
  | .shiftRight _ a b => opRegs a ++ opRegs b
  | .exp a => opRegs a
  | .libdeviceExp a => opRegs a
  | .libdeviceLog a => opRegs a
  | .libdeviceExpm1 a => opRegs a
  | .libdeviceTanh a => opRegs a
  | .libdeviceLog1p a => opRegs a
  | .exp2 a => opRegs a
  | .log a => opRegs a
  | .log2 a => opRegs a
  | .sigmoid a => opRegs a
  | .sqrt a => opRegs a
  | .sqrtRN a => opRegs a
  | .rsqrt a => opRegs a
  | .libdeviceRsqrt a => opRegs a
  | .tanh a => opRegs a
  | .sin a => opRegs a
  | .cos a => opRegs a
  | .tan a => opRegs a
  | .atan a => opRegs a
  | .cosh a => opRegs a
  | .sinh a => opRegs a
  | .erf a => opRegs a
  | .minPosInf a => opRegs a
  | .lt _ _ a b => opRegs a ++ opRegs b
  | .le _ _ a b => opRegs a ++ opRegs b
  | .eq _ _ a b => opRegs a ++ opRegs b
  | .gt _ _ a b => opRegs a ++ opRegs b
  | .ge _ _ a b => opRegs a ++ opRegs b
  | .ne _ _ a b => opRegs a ++ opRegs b
  | .boolAnd _ a b => opRegs a ++ opRegs b
  | .boolOr _ a b => opRegs a ++ opRegs b
  | .boolNot a => opRegs a
  | .max2 _ a b => opRegs a ++ opRegs b
  | .maximumFloat _ _ a b => opRegs a ++ opRegs b
  | .minimumFloat _ _ a b => opRegs a ++ opRegs b
  | .pow _ a b => opRegs a ++ opRegs b
  | .libdevicePowi _ a b => opRegs a ++ opRegs b
  | .where c a b => opRegs c ++ (opRegs a ++ opRegs b)
  | .ite c a b => opRegs c ++ (opRegs a ++ opRegs b)
  | .natRequire c a => opRegs c ++ opRegs a
  | .intRequire c a => opRegs c ++ opRegs a
  | .reduceMin _ _ a => opRegs a
  | .reduceMax _ _ a => opRegs a
  | .reduceMaxNat _ _ a => opRegs a
  | .reduceMaxInt _ _ a => opRegs a
  | .reduceSumInt _ _ a => opRegs a
  | .reduceSum _ _ a => opRegs a
  | .reduceSumBool _ _ a => opRegs a
  | .reduceSumTyped _ _ _ a => opRegs a
  | .reduceMaxTyped _ _ _ a => opRegs a
  | .scan _ _ _ a => opRegs a
  | .argMax _ a => opRegs a
  | .argMaxInt _ a => opRegs a
  | .argMaxTyped _ _ a _ => opRegs a
  | .indexedMaxValue _ _ a => opRegs a
  | .argMin _ a => opRegs a
  | .sort _ a => opRegs a
  | .dot a b _ => opRegs a ++ opRegs b
  | .dotAcc _ _ _ a b acc _ => opRegs a ++ (opRegs b ++ opRegs acc)
  | .dotTyped _ _ _ a b _ => opRegs a ++ opRegs b
  | .dotInt a b _ => opRegs a ++ opRegs b
  | .transpose a => opRegs a
  | .reshape _ a => opRegs a
  | .remap _ _ a => opRegs a
  | .join a b => opRegs a ++ opRegs b
  | .split _ a => opRegs a
  | .expandDim _ a => opRegs a
  | .ptrBase _ => []
  | .ptrAdd _ ptr off => opRegs ptr ++ opRegs off
  | .ptrSub _ ptr off => opRegs ptr ++ opRegs off
  | .makeBlockPtr _ _ _ _ _ _ => []
  | .makeBlockPtrDyn _ base _ _ _ _ => opRegs base
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets => opRegs base ++ offsets.flatMap opRegs
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      opRegs base ++ strides.flatMap opRegs ++ offsets.flatMap opRegs
  | .advanceBlockPtr ptr _ => opRegs ptr
  | .advanceBlockPtrDyn ptr deltas => opRegs ptr ++ deltas.flatMap opRegs
  | .load _ mem mask _ =>
      (match mem with
        | .region _ off => opRegs off
        | .ptr ptr => opRegs ptr
        | .blockPtr ptr _ => opRegs ptr) ++
      (match mask with
        | .none => []
        | .mask m => opRegs m
        | .maskOther m other => opRegs m ++ opRegs other)
  | .natToReal a => opRegs a
  | .intToReal a => opRegs a

private def accessRegs : MemAccess d sh → List RegName
  | .region _ off => opRegs off
  | .ptr ptr | .blockPtr ptr _ => opRegs ptr

private def maskRegs : MaskOpt d sh → List RegName
  | .none => []
  | .mask m => opRegs m
  | .maskOther m other => opRegs m ++ opRegs other

mutual
/-- The registers a statement assigns or reads, loop indices included. -/
private def stmtRegs : Stmt → List RegName
  | .assign _ _ name e => name :: opRegs e
  | .store _ _ mem value mask | .atomicAdd _ _ mem value mask =>
    accessRegs mem ++ opRegs value ++ maskRegs mask
  | .atomicRMW _ _ _ mem input extra mask dest =>
    accessRegs mem ++ opRegs input ++ (extra.map opRegs).getD [] ++ maskRegs mask ++ dest.toList
  | .forLoop index _ body | .forRange index _ _ _ body => index :: stmtsRegs body
  | .forRangeDyn index start stop step body =>
    index :: opRegs start ++ opRegs stop ++ opRegs step ++ stmtsRegs body
  | .forRangeInt index start stop step body =>
    index :: opRegs start ++ opRegs stop ++ opRegs step ++ stmtsRegs body
  | .ifThen condition body => opRegs condition ++ stmtsRegs body
  | .ifThenElse condition yes no => opRegs condition ++ stmtsRegs yes ++ stmtsRegs no

private def stmtsRegs : List Stmt → List RegName
  | [] => []
  | stmt :: rest => stmtRegs stmt ++ stmtsRegs rest
end

/-- The first root `__triton_dist_`, `__triton_dist__`, ... such that no name
in `names` starts with its `lift_` prefix. A name starts with the prefix of at
most one root, so one of the first `names.length + 1` roots is free. -/
private def liftRoot (names : List RegName) : String :=
  let roots := (List.range (names.length + 1)).map fun k => Nat.repeat (· ++ "_") k "__triton_dist_"
  (roots.find? fun root => !names.any (·.startsWith (liftReg root ""))).getD ""

-- Each name occurs only at the collector branch it exercises.
example : stmtsRegs [
    .assign .nat [] "a" (.ref .nat [] "b"),
    .store .nat [] (.blockPtr (.advanceBlockPtrDyn
      (.makeBlockPtrDynOffsets ⟨"r"⟩ (.ref .nat [] "c") [] [] [] [.ref .nat [] "d"])
      [.ref .int [] "e"]) []) (.ref .nat [] "f") (.maskOther (.ref .bool [] "g") (.ref .nat [] "h")),
    .forLoop "i" 1 [.forRange "j" 0 1 1 []],
    .assign .nat [] "loaded" (.load .nat (.region ⟨"r"⟩ (.constNat 0))
      (.maskOther (.constBool Bool.true) (.ref .nat [] "x"))),
    .atomicRMW .add .nat [] (.region ⟨"r"⟩ (.constNat 0)) (.constNat 1) none .none (some "y")] =
    ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "loaded", "x", "y"] := by rfl'
example : liftRoot ["x", "__triton_dist_lift_mask", "__triton_dist__lift_step"] = "__triton_dist___" := by rfl'
example : liftRoot ["x", "__triton_dist_lift"] = "__triton_dist_" := by rfl'

/-- A kernel without distributed calls; its base atomics are cut (Q3 (a) of #696).
The lifted registers are fresh for `k`'s registers (#758), as `freshPrefix`
makes them for quotations. -/
def Body.ofKernel (k : Kernel) : Body :=
  ⟨k.inputs, k.outputs, (cutStmts (liftRoot (stmtsRegs k.body)) 0 k.body).1⟩

/-- The atomic-free code of a cut statement list: one code node, none if empty. -/
def codeNodes (body : List Stmt) : List Node := if body = [] then [] else [.code body]

mutual
/-- Cutting leaves an atomic-free statement as code and takes no atomic number. -/
private theorem cutStmt_noAtomic (root : String) (id : Nat) :
    (stmt : Stmt) → noAtomicStmt stmt = Bool.true → cutStmt root id stmt = ([.code [stmt]], id)
  | .assign .., _ | .store .., _ => by simp [cutStmt]
  | .atomicAdd .., h | .atomicRMW .., h => by simp [noAtomicStmt] at h
  | .forLoop _ _ body, h | .forRange _ _ _ _ body, h | .forRangeDyn _ _ _ _ body, h
  | .forRangeInt _ _ _ _ body, h | .ifThen _ body, h => by
    rw [noAtomicStmt] at h
    simp [cutStmt, cutStmts_noAtomic root id body h]
  | .ifThenElse _ yes no, h => by
    rw [noAtomicStmt, Bool.and_eq_true] at h
    simp [cutStmt, cutStmts_noAtomic root id yes h.1, cutStmts_noAtomic root id no h.2]

/-- Cutting atomic-free code (Q3 (a) of #696, the atomic-free case of #46)
gives the code as one node and takes no atomic number. -/
theorem cutStmts_noAtomic (root : String) (id : Nat) :
    (body : List Stmt) → noAtomicStmts body = Bool.true → cutStmts root id body = (codeNodes body, id)
  | [], _ => by simp [cutStmts, codeNodes]
  | stmt :: rest, h => by
    rw [noAtomicStmts, Bool.and_eq_true] at h
    simp only [cutStmts, cutStmt_noAtomic root id stmt h.1, cutStmts_noAtomic root id rest h.2]
    cases rest <;> simp [codeNodes, joinCode]
end

/-- An atomic-free kernel is one code node: nothing is cut and no register is lifted. -/
theorem Body.ofKernel_noAtomic (k : Kernel) (h : noAtomicStmts k.body = Bool.true) :
    (Body.ofKernel k).nodes = codeNodes k.body := by
  simp [Body.ofKernel, cutStmts_noAtomic _ _ _ h]

private abbrev TritonStmt := TSyntax `tritonStmt
private abbrev TritonExpr := TSyntax `tritonExpr
private abbrev WaitBindings := List (Name × Nat)

private structure Cut where
  id : Nat
  call : TSyntax `term
  operands : Array RegName
  dest : Option RegName
  waitSource : Option Nat
  element : Option RegName
  intElementOnly : Bool

private structure RewriteState where
  cuts : Std.HashMap RegName Cut := {}
  nextId : Nat := 0

private abbrev RewriteM := StateRefT RewriteState TermElabM

private def assignedNames (stx : Syntax) : List Name :=
  let lhs := stx.getArgs.toList.takeWhile fun arg =>
    !(arg.isAtom && ["=", ":=", "+=", "-=", "*=", "/="].contains arg.getAtomVal)
  if lhs.length == stx.getNumArgs then [] else
    lhs.filterMap fun arg => if arg.isIdent then some arg.getId else none

private partial def writes (stx : Syntax) : List Name :=
  assignedNames stx ++ stx.getArgs.toList.flatMap writes

private partial def unparen (e : TritonExpr) : TritonExpr :=
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) => unparen inner
  | _ => e

private def isWaitAssignment (stx : Syntax) : Bool :=
  match (⟨stx⟩ : TritonStmt) with
  | `(tritonStmt| $_:ident = $rhs:tritonExpr)
  | `(tritonStmt| $_:ident := $rhs:tritonExpr) =>
    let raw := (unparen rhs).raw
    if !raw.isOfKind ``dlExpr then Bool.false else
    match (⟨raw[0]⟩ : TSyntax `distributedCallExpr) with
    | `(distributedCallExpr| dl.wait($_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr))
    | `(distributedCallExpr| dl.wait($_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr, waitValue=$_:tritonExpr))
    | `(distributedCallExpr| dl.wait($_:tritonExpr, $_:tritonExpr, scope=$_:tritonExpr, semantic=$_:tritonExpr, waitValue=$_:tritonExpr)) => Bool.true
    | _ => Bool.false
  | _ => Bool.false

private def isExtraAtomicAdd (raw : Syntax) : Bool :=
  if raw.isOfKind ``pendingExtraExpr then
    match (⟨raw[0]⟩ : TSyntax `extraCallExpr) with
    | `(extraCallExpr| atomic_add($_:tritonExpr, $_:tritonExpr, semantic=$_:tritonExpr, scope=$_:tritonExpr))
    | `(extraCallExpr| atomic_add($_:tritonExpr, $_:tritonExpr, scope=$_:tritonExpr, semantic=$_:tritonExpr)) =>
      Bool.true
    | _ => Bool.false
  else if raw.isOfKind ``pendingExtraStmt then
    match (⟨raw[0]⟩ : TSyntax `extraCallStmt) with
    | `(extraCallStmt| atomic_add($_:tritonExpr, $_:tritonExpr, semantic=$_:tritonExpr, scope=$_:tritonExpr))
    | `(extraCallStmt| atomic_add($_:tritonExpr, $_:tritonExpr, scope=$_:tritonExpr, semantic=$_:tritonExpr)) =>
      Bool.true
    | _ => Bool.false
  else Bool.false

-- The whole-region elaborator injects these two scalar inputs after parsing.
private def simtParamKind : Name := `VeriTile.Dist.Frontend.TritonDist.simtParam

private def handoffKind : Name := `VeriTile.Dist.Frontend.TritonDist.handoff

private def threadZeroSignalKind : Name := `VeriTile.Dist.Frontend.TritonDist.threadZeroSignal

private def isComposedCall (raw : Syntax) : Bool :=
  (family? raw.getKind).isSome || raw.isOfKind simtParamKind || raw.isOfKind threadZeroSignalKind ||
    raw.isOfKind handoffKind

private def hasDistributedSyntax (stx : Syntax) : Bool :=
  (stx.find? isComposedCall).isSome

private def startsWithName (nameRoot : String) (stx : Syntax) : Bool :=
  (stx.find? fun s => s.isIdent && s.getId.toString.startsWith nameRoot).isSome

/-- The source and split passes share a namespace absent from the input. -/
private def freshPrefix (stx : Syntax) : String := Id.run do
  let mut nameRoot := "__triton_dist_"
  while startsWithName nameRoot stx do
    nameRoot := nameRoot ++ "_"
  return nameRoot

private structure CapturedOperand where
  name : Ident
  kind : OperandKind
  input : TritonExpr

/-- A key passed to the existing Call.lower interface. The continuation
reads the corresponding register after executing the preceding code. -/
private def captureOperand (nameRoot : String) (waits : WaitBindings)
    (saved : IO.Ref (Array CapturedOperand)) (waitSource : IO.Ref (Option Nat)) :
    QuoteOperand := fun kind source => do
  if kind == .token then
    let `(tritonExpr| $name:ident) := unparen ⟨source⟩
      | throwErrorAt source "dl.consume_token: expected a token bound by an earlier dl.wait in this agent"
    let some id := waits.lookup name.getId
      | throwErrorAt source "dl.consume_token: expected a token bound by an earlier dl.wait in this agent"
    waitSource.set (some id)
    return ← quoteDistSyntax (← `(tritonExpr| $name:ident))
  let save (kind : OperandKind) (input : TritonExpr) : TermElabM Ident := do
    let index := (← saved.get).size
    let name := mkIdentFrom source (Name.mkSimple (nameRoot ++ "arg" ++ toString index))
    saved.modify (·.push ⟨name, kind, input⟩)
    pure name
  if source.isOfKind ``shmemByteView then
    -- Keep the explicit byte view, including its optional byte offset.
    let ptr ← save .address ⟨source[1]⟩
    let ptr ← `(tritonExpr| $ptr:ident)
    let view ← match (⟨source⟩ : TSyntax `shmemPtr) with
      | `(shmemPtr| tl.cast($_:tritonExpr, tl.pointer_type(tl.int8))) =>
        `(shmemPtr| tl.cast($ptr:tritonExpr, tl.pointer_type(tl.int8)))
      | `(shmemPtr| tl.cast($_:tritonExpr, tl.pointer_type(tl.int8)) + $off:tritonExpr) => do
        let offset ← save .nat off
        let off ← `(tritonExpr| $offset:ident)
        `(shmemPtr| tl.cast($ptr:tritonExpr, tl.pointer_type(tl.int8)) + $off:tritonExpr)
      | _ => throwErrorAt source "unsupported NVSHMEM byte view"
    return ← quoteDistSyntax view
  let name ← save kind ⟨source⟩
  quoteDistSyntax (← `(tritonExpr| $name:ident))

private def natLiteral (n : TSyntax `num) : TermElabM TritonExpr := do
  let term ← `(($n : Nat))
  `(tritonExpr| $($term))

private def operandExpr (kind : OperandKind) (input : TritonExpr) : TermElabM TritonExpr := do
  match unparen input with
  | `(tritonExpr| $_:ident) => do
    if kind == .address then
      let zero ← natLiteral ⟨Syntax.mkNumLit "0"⟩
      `(tritonExpr| $input + $zero:tritonExpr)
    else pure input
  | `(tritonExpr| $n:num) =>
    if kind == .nat then natLiteral n
    -- `to_tensor` types a Python `int` below 2^31 as `int32` (#766).
    else if kind == .addend && n.getNat < 2 ^ 31 then do
      let term ← `(($n : Int))
      `(tritonExpr| $($term))
    else pure input
  | _ => pure input

/-- The placeholder establishes the result's register type through base
elaboration. The split checks and removes it before emitting the body. -/
private def placeholder (raw : Syntax) (operands : Array CapturedOperand) :
    TermElabM TritonExpr := do
  let registerAt (index : Nat) : TermElabM Ident := do
    let some operand := operands[index]? | throwErrorAt raw "missing distributed result operand"
    pure operand.name
  if raw.isOfKind ``dlExpr then
    match (⟨raw[0]⟩ : TSyntax `distributedCallExpr) with
    | `(distributedCallExpr| dl.symm_at($_:tritonExpr, $_:tritonExpr))
    | `(distributedCallExpr| dl.consume_token($_:tritonExpr, $_:tritonExpr)) =>
      let input ← registerAt 0
      return ← `(tritonExpr| $input:ident)
    | _ => pure ()
  if raw.isOfKind ``pendingExtraExpr then
    match (⟨raw[0]⟩ : TSyntax `extraCallExpr) with
    | `(extraCallExpr| __shfl_sync_i32($_:tritonExpr, $_:tritonExpr, $_:tritonExpr))
    | `(extraCallExpr| __shfl_up_sync_i32($_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
      let input ← registerAt 1
      return ← `(tritonExpr| $input:ident)
    | _ =>
      if let some ptr := operands.find? (·.kind == .address) then
        let source ← `(tritonExpr| $ptr.name:ident)
        return ← `(tritonExpr| tl.load($source:tritonExpr))
  natLiteral ⟨Syntax.mkNumLit "0"⟩

private def quoteComposedCall (raw : Syntax) (operand : QuoteOperand) :
    TermElabM (TSyntax `term) := do
  if raw.isOfKind handoffKind then
    if raw[0].getAtomVal == "entry" then return ← `(Call.handoff Bool.true)
    return ← `(Call.handoff Bool.false)
  if raw.isOfKind simtParamKind then
    if raw[0].getAtomVal == "width" then return ← `(Call.simtParam Bool.true)
    return ← `(Call.simtParam Bool.false)
  if let some call ← DL.quoteCall raw operand then
    if let `(distributedCallStmt| with dl.simt_exec_region() as ($_:ident, $_:ident) { $_:tritonStmt* }) :=
        (⟨raw[0]⟩ : TSyntax `distributedCallStmt) then
      throwErrorAt raw "dl.simt_exec_region: composed elaboration requires thread-program support"
    return ← `(Call.dl $call)
  if raw.isOfKind ``commonStmt then
    match (⟨raw[0]⟩ : TSyntax `commonCallStmt) with
    | `(commonCallStmt| barrier_on_this_grid($p:tritonExpr, $flag:tritonExpr))
    | `(commonCallStmt| barrier_on_this_grid($p:tritonExpr, use_cooperative=$flag:tritonExpr)) =>
      discard (operand .address p)
      let flag ← operand .value flag
      return ← `(Call.gridBarrier $flag)
    | _ => throwErrorAt raw "TritonDist: the intra-node CAS helper requires a whole-kernel SIMT region"
  if raw.isOfKind threadZeroSignalKind then
    let call ← Shmem.quoteCall operand ⟨raw[0]⟩
    return ← `(Call.shmemThreadZero $call)
  if raw.isOfKind ``shmemWaitExpr then
    let call ← Shmem.quoteWaitExpr operand raw
    return ← `(Call.shmem $call)
  if raw.isOfKind ``pendingShmemStmt then
    let call ← Shmem.quoteCall operand ⟨raw[0]⟩
    return ← `(Call.shmem $call)
  if raw.isOfKind ``pendingExtraExpr then
    if let `(extraCallExpr| atomic_cas($_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) :=
        (⟨raw[0]⟩ : TSyntax `extraCallExpr) then
      -- Q5 (a) of #696: the accepted set at S3 is {add}; only the A3 spin form remains.
      throwErrorAt raw "TritonDist: non-spin atomic_cas is not yet supported by S3 (#696)"
  let call ←
    if raw.isOfKind ``pendingExtraExpr then LanguageExtra.quoteExpr operand ⟨raw[0]⟩
    else if raw.isOfKind ``pendingExtraStmt then LanguageExtra.quoteStmt operand ⟨raw[0]⟩
    else if (raw[1].find? (·.isOfKind ``pendingExtraExpr)).isSome then
      LanguageExtra.quoteSpin operand ⟨raw[1]⟩
    else
      throwErrorAt raw "TritonDist: empty while requires a language_extra polling call"
  `(Call.extra $call)

mutual

private partial def rewriteTree (nameRoot : String) (waits : WaitBindings) (raw : Syntax) :
    RewriteM (Array TritonStmt × Syntax) := do
  if isComposedCall raw then
    return ← rewriteCall nameRoot waits raw
  let mut prefixStmts := #[]
  let mut args := raw.getArgs
  for i in [:args.size] do
    let arg := args[i]!
    let previous := if i == 0 then Syntax.missing else args[i - 1]!
    if arg.isOfKind nullKind && previous.getAtomVal == "{" then
      -- A loop index shadows an enclosing wait token with the same name.
      let visible := if ["for", "tl.for", "tl.static_range"].contains
          (raw[0].getAtomVal.trimAscii.toString) && raw[1].isIdent then
        waits.filter (fun binding => binding.1 != raw[1].getId)
        else waits
      let block ← rewriteBlock nameRoot visible arg.getArgs
      args := args.set! i (arg.setArgs (block.map (·.raw)))
    else if hasDistributedSyntax arg then
      let (before, replacement) ← rewriteTree nameRoot waits arg
      prefixStmts := prefixStmts ++ before
      args := args.set! i replacement
  return (prefixStmts, raw.setArgs args)

private partial def rewriteBlock (nameRoot : String) (outer : WaitBindings)
    (stmts : Array Syntax) : RewriteM (Array TritonStmt) := do
  -- E-TD2/E-TD4 tie the access to the earlier wait in the same agent.
  -- Enclosing bindings are visible here; branch-local bindings do not escape.
  let mut waits := outer
  let mut result := #[]
  for stmt in stmts do
    let id := (← get).nextId
    let (before, rewritten) ← rewriteTree nameRoot waits stmt
    result := result ++ before
    unless rewritten.isMissing do result := result.push ⟨rewritten⟩
    let rebound := writes stmt
    waits := waits.filter (fun entry => !rebound.contains entry.1)
    if isWaitAssignment stmt then
      if let [dest] := assignedNames stmt then
        waits := (dest, id) :: waits
  return result

private partial def rewriteCall (nameRoot : String) (waits : WaitBindings) (raw : Syntax) :
    RewriteM (Array TritonStmt × Syntax) := do
  let id := (← get).nextId
  modify fun s => { s with nextId := id + 1 }
  let stem := nameRoot ++ "site" ++ toString id ++ "_"
  let saved ← IO.mkRef #[]
  let waitSource ← IO.mkRef none
  let call ← liftM <| quoteComposedCall raw (captureOperand stem waits saved waitSource)
  let operands ← saved.get
  let mut stmts := #[]
  for arg in operands do
    let (earlier, input) ← rewriteTree nameRoot waits arg.input.raw
    let value ← liftM <| operandExpr arg.kind ⟨input⟩
    let reg := arg.name
    let assign ← liftMacroM <| `(tritonStmt| $reg:ident = $value:tritonExpr)
    stmts := stmts ++ earlier |>.push assign
  let marker := mkIdentFrom raw (Name.mkSimple (stem ++ "cut"))
  let cut ← liftMacroM <| `(tritonStmt| $marker:ident = 0)
  stmts := stmts.push cut
  let mut replacement := Syntax.missing
  let mut dest := none
  if raw.isOfKind ``dlExpr || raw.isOfKind ``pendingExtraExpr ||
      raw.isOfKind ``shmemWaitExpr || raw.isOfKind simtParamKind then
    let reg := mkIdentFrom raw (Name.mkSimple (stem ++ "result"))
    let value ← liftM <| placeholder raw operands
    let assign ← liftMacroM <| `(tritonStmt| $reg:ident = $value:tritonExpr)
    stmts := stmts.push assign
    replacement := (← liftMacroM <| `(tritonExpr| $reg:ident)).raw
    dest := some reg.getId.toString
  -- #766: a load placeholder gives an atomic add the pointer's element dtype.
  -- The split removes it, as it removes the result placeholder.
  let mut element := none
  if operands.any (·.kind == .addend) then
    if let some ptr := operands.find? (·.kind == .address) then
      let reg := mkIdentFrom raw (Name.mkSimple (stem ++ "element"))
      let assign ← liftMacroM <| `(tritonStmt| $reg:ident = tl.load($ptr.name:ident))
      stmts := stmts.push assign
      element := some reg.getId.toString
  let entry := ⟨id, call, operands.map (·.name.getId.toString), dest, ← waitSource.get, element,
    isExtraAtomicAdd raw⟩
  modify fun s => { s with cuts := s.cuts.insert marker.getId.toString entry }
  return (stmts, replacement)

end

private def assignmentName (stmt : Expr) : Option String :=
  if stmt.getAppFn.isConstOf ``Stmt.assign then
    getStringValue? stmt.getAppArgs[2]!
  else none

private def registerDescriptor (name : RegName) (assign : Expr) : Expr :=
  let types := assign.getAppArgs
  mkApp3 (mkConst ``ResultRegister.mk) (mkStrLit name) types[0]! types[1]!

private structure SplitState where
  storage : Option Expr := none
  seen : List Nat := []
  registers : Std.HashMap RegName Expr := {}

private def makeSite (cut : Cut) (dest element storage : Expr)
    (registers : Std.HashMap RegName Expr) : TermElabM Expr := do
  let call ← elabTerm cut.call (some (mkConst ``Call))
  let operands ← mkListLit (mkConst ``String) (cut.operands.toList.map mkStrLit)
  let types ← cut.operands.toList.mapM fun name => do
    let some ty := registers.get? name
      | throwError "TritonDist: missing operand register for site {cut.id}"
    pure ty
  let types ← mkListLit (mkConst ``ResultRegister) types
  let wait ← match cut.waitSource with
    | none => mkAppOptM ``Option.none #[some (mkConst ``Nat)]
    | some id => mkAppM ``Option.some #[mkNatLit id]
  let intOnly : Expr := Lean.mkConst (if cut.intElementOnly then ``Bool.true else ``Bool.false)
  return mkAppN (Lean.mkConst ``CallSite.mk) #[mkNatLit cut.id, call, operands, dest, wait, types, element, intOnly, storage]

private def splitDest (cut : Cut) (stmts : Expr) : TermElabM (Expr × Expr) := do
  let some name := cut.dest
    | return (← mkAppOptM ``Option.none #[some (mkConst ``ResultRegister)], stmts)
  let list ← whnf stmts
  unless list.getAppFn.isConstOf ``List.cons do
    throwError "TritonDist: missing result register for site {cut.id}"
  let args := list.getAppArgs
  let stmt ← whnf args[1]!
  unless assignmentName stmt == some name do
    throwError "TritonDist: misplaced result register for site {cut.id}"
  let dest := registerDescriptor name stmt
  return (← mkAppM ``Option.some #[dest], args[2]!)

/-- Remove the element placeholder of an atomic add and return its dtype. -/
private def splitElement (cut : Cut) (stmts : Expr) : TermElabM (Expr × Expr) := do
  let some name := cut.element
    | return (← mkAppOptM ``Option.none #[some (mkConst ``TileDType)], stmts)
  let list ← whnf stmts
  unless list.getAppFn.isConstOf ``List.cons do
    throwError "TritonDist: missing element placeholder for site {cut.id}"
  let args := list.getAppArgs
  let stmt ← whnf args[1]!
  unless assignmentName stmt == some name do
    throwError "TritonDist: misplaced element placeholder for site {cut.id}"
  return (← mkAppM ``Option.some #[stmt.getAppArgs[0]!], args[2]!)

private def mkAssign (dtype : Name) (name : Expr) (value : Expr) : Expr :=
  mkApp4 (mkConst ``Stmt.assign) (mkConst dtype)
    (mkApp (mkConst ``List.nil [Level.zero]) (mkConst ``Nat)) name value

private def nodeList (nodes : Array Expr) : MetaM Expr :=
  mkListLit (mkConst ``Node) nodes.toList

private def pushCode (nodes code : Array Expr) : MetaM (Array Expr) := do
  if code.isEmpty then return nodes
  let stmts ← mkListLit (mkConst ``Stmt) code.toList
  return nodes.push (mkApp (mkConst ``Node.code) stmts)

private def controlRegister (nameRoot : String) (path : List Nat) (role : String) : Expr :=
  mkStrLit (nameRoot ++ "control_" ++ String.intercalate "_" (path.reverse.map toString) ++ "_" ++ role)

/-- Check the identity of every cut recovered from base expansion. -/
def checkCutCoverage (expected observed : List Nat) : Except String Unit := do
  let mut seen : Std.HashSet Nat := {}
  for id in observed do
    if seen.contains id then
      throw s!"TritonDist: duplicate cut marker for site {id}"
    seen := seen.insert id
  for id in expected do
    unless seen.contains id do
      throw s!"TritonDist: missing cut marker for site {id}"

mutual

private partial def splitList (nameRoot : String) (cuts : Std.HashMap RegName Cut)
    (split : IO.Ref SplitState) (path : List Nat) (body : Expr) :
    TermElabM (Bool × Array Expr) := do
  let mut nodes := #[]
  let mut code := #[]
  let mut stmts := body
  let mut hasSite := Bool.false
  let mut index := 0
  repeat
    let list ← whnf stmts
    if list.getAppFn.isConstOf ``List.nil then break
    unless list.getAppFn.isConstOf ``List.cons do
      throwError "TritonDist: expected a finite base statement list"
    let args := list.getAppArgs
    let stmt ← whnf args[1]!
    stmts := args[2]!
    let place := index :: path
    index := index + 1
    let bound := assignmentName stmt
    if stmt.isAppOf ``Stmt.atomicRMW then
      -- Q4 (a) of #696: only `tl.atomic_add` reaches the distributed composition.
      let name := match (← whnf stmt.getAppArgs[0]!).constName? with
        | some ``RMWOp.xchg => "tl.atomic_xchg"
        | some ``RMWOp.cas => "tl.atomic_cas"
        | _ => "this read-modify-write atomic"
      throwError "TritonDist: {name} is not supported on the distributed path; only tl.atomic_add is (#696)"
    if let some cut := bound.bind cuts.get? then
      split.modify fun s => { s with seen := cut.id :: s.seen }
      let (dest, rest) ← splitDest cut stmts
      let (element, rest) ← splitElement cut rest
      stmts := rest
      let st ← split.get
      let some storage := st.storage | throwError "TritonDist: missing source storage table"
      let site ← makeSite cut dest element storage st.registers
      nodes := (← pushCode nodes code).push (mkApp (mkConst ``Node.site) site)
      code := #[]
      hasSite := Bool.true
    else if let some (prelude, node) ← splitControl nameRoot cuts split place stmt then
      nodes := (← pushCode nodes (code ++ prelude)).push node
      code := #[]
      hasSite := Bool.true
    else
      if let some name := bound then
        split.modify fun s => { s with registers := s.registers.insert name (registerDescriptor name stmt) }
      code := code.push stmt
  return (hasSite, ← pushCode nodes code)

private partial def splitControl (nameRoot : String) (cuts : Std.HashMap RegName Cut)
    (split : IO.Ref SplitState) (path : List Nat) (stmt : Expr) :
    TermElabM (Option (Array Expr × Expr)) := do
  let args := stmt.getAppArgs
  let kind := stmt.getAppFn.constName?
  if kind == some ``Stmt.ifThen || kind == some ``Stmt.ifThenElse then
    let (hasThen, thenNodes) ← splitList nameRoot cuts split (0 :: path) args[1]!
    let (hasElse, elseNodes) ← if kind == some ``Stmt.ifThenElse then
      splitList nameRoot cuts split (1 :: path) args[2]!
      else pure (Bool.false, #[])
    unless hasThen || hasElse do return none
    let condition := controlRegister nameRoot path "condition"
    let prelude := #[mkAssign ``TileDType.bool condition args[0]!]
    let node := mkApp3 (mkConst ``Node.branch) condition
      (← nodeList thenNodes) (← nodeList elseNodes)
    return some (prelude, node)
  let isCounted := kind == some ``Stmt.forLoop
  let isStatic := kind == some ``Stmt.forRange
  let isSigned := kind == some ``Stmt.forRangeInt
  unless isCounted || isStatic || isSigned || kind == some ``Stmt.forRangeDyn do return none
  let (hasSite, children) ← splitList nameRoot cuts split (0 :: path) args.back!
  unless hasSite do return none
  let children ← nodeList children
  let index := args[0]!
  let liftNat := fun n => mkApp (mkConst ``Op.constNat) n
  let stop := controlRegister nameRoot path "stop"
  if isCounted then
    let prelude := #[mkAssign ``TileDType.nat stop (liftNat args[1]!)]
    let bounds := mkApp (mkConst ``LoopBounds.counted) stop
    return some (prelude, mkApp3 (mkConst ``Node.loop) index bounds children)
  let start := controlRegister nameRoot path "start"
  let step := controlRegister nameRoot path "step"
  let value := fun i => if isStatic then liftNat args[i]! else args[i]!
  let dtype := if isSigned then ``TileDType.int else ``TileDType.nat
  let prelude := #[mkAssign dtype start (value 1), mkAssign dtype stop (value 2),
    mkAssign ``TileDType.nat step (value 3)]
  let bounds := mkApp3 (mkConst (if isSigned then ``LoopBounds.intRange else ``LoopBounds.natRange))
    start stop step
  return some (prelude, mkApp3 (mkConst ``Node.loop) index bounds children)

end

private def inlineCasHelper (root : String) (stmt : TritonStmt) : StateT Nat TermElabM TritonStmt := do
  unless stmt.raw.isOfKind ``commonStmt do return stmt
  let `(commonCallStmt| barrier_all_intra_node_atomic_cas_block(
      $localRank:tritonExpr, $rank:tritonExpr, $localSize:tritonExpr, $flags:tritonExpr)) :=
    (⟨stmt.raw[0]⟩ : TSyntax `commonCallStmt) | return stmt
  -- Only a matched K11 invocation advances its lexical index. Other
  -- common helper statements must not consume the first-call namespace.
  let index ← get
  set (index + 1)
  let callRoot := if index = 0 then root else root ++ "call_" ++ toString index ++ "_"
  let ident := fun suffix => mkIdentFrom stmt.raw (Name.mkSimple (callRoot ++ "k11_" ++ suffix))
  let lr := ident "local_rank"
  let r := ident "rank"
  let n := ident "size"
  let p := ident "flags"
  let i := ident "thread"
  let size := ident "block_size"
  let off := ident "offset"
  let remote := ident "remote"
  let zero ← natLiteral ⟨Syntax.mkNumLit "0"⟩
  `(tritonStmt|
    with dl.simt_exec_region() as ($i:ident, $size:ident) {
      $lr:ident = $localRank
      $r:ident = $rank
      $n:ident = $localSize
      $p:ident = $flags + $zero:tritonExpr
      $off:ident = tl.cast($r:ident, tl.int64) - tl.cast($lr:ident, tl.int64)
      if $i:ident < $n:ident {
        $remote:ident = dl.symm_at($p:ident + $lr:ident, $i:ident + $off:ident)
        while atomic_cas($remote:ident, 0, 1, "sys", "release") != 0 { pass }
      }
      if $i:ident < $n:ident {
        while atomic_cas($p:ident + $i:ident, 1, 0, "sys", "acquire") != 1 { pass }
      }
      __syncthreads()
    })

private def isSimtSyntax (raw : Syntax) : Bool :=
  if !raw.isOfKind ``dlStmt then Bool.false else
  match (⟨raw[0]⟩ : TSyntax `distributedCallStmt) with
  | `(distributedCallStmt| with dl.simt_exec_region() as ($_:ident, $_:ident) { $_:tritonStmt* }) =>
    Bool.true
  | _ => Bool.false

private def isCtaBarrier (raw : Syntax) : Bool :=
  if raw.isOfKind ``pendingExtraStmt then
    match (⟨raw[0]⟩ : TSyntax `extraCallStmt) with
    | `(extraCallStmt| __syncthreads()) => Bool.true
    | _ => Bool.false
  else Bool.false

private partial def hasCtaBarrier (raw : Syntax) : Bool :=
  !isSimtSyntax raw && (isCtaBarrier raw || raw.getArgs.any hasCtaBarrier)

private def isLiteralFalseExpr (e : TritonExpr) : Bool :=
  match unparen e with
  | `(tritonExpr| false) => Bool.true
  | `(tritonExpr| $id:ident) => id.getId.eraseMacroScopes == `False
  | _ => Bool.false

private def isLiteralTrueExpr (e : TritonExpr) : Bool :=
  match unparen e with
  | `(tritonExpr| true) => Bool.true
  | `(tritonExpr| $id:ident) => id.getId.eraseMacroScopes == `True
  | _ => Bool.false

private def isLiteralFalseGridBarrier (raw : Syntax) : Bool :=
  if raw.isOfKind ``commonStmt then
    match (⟨raw[0]⟩ : TSyntax `commonCallStmt) with
    | `(commonCallStmt| barrier_on_this_grid($_:tritonExpr, $flag:tritonExpr))
    | `(commonCallStmt| barrier_on_this_grid($_:tritonExpr, use_cooperative=$flag:tritonExpr)) =>
      isLiteralFalseExpr flag
    | _ => Bool.false
  else Bool.false

private partial def findLiteralFalseGridBarrier? (raw : Syntax) : Option Syntax :=
  if isSimtSyntax raw then none
  else if isLiteralFalseGridBarrier raw then some raw
  else raw.getArgs.findSome? findLiteralFalseGridBarrier?

private def isTidSyntax (raw : Syntax) : Bool :=
  if raw.isOfKind ``pendingExtraExpr then
    match (⟨raw[0]⟩ : TSyntax `extraCallExpr) with
    | `(extraCallExpr| tid($_:tritonExpr))
    | `(extraCallExpr| tid(axis=$_:tritonExpr)) => Bool.true
    | _ => Bool.false
  else Bool.false

private partial def hasTidOutsideSimt (raw : Syntax) : Bool :=
  !isSimtSyntax raw && (isTidSyntax raw || raw.getArgs.any hasTidOutsideSimt)

private def unsupportedTidMsg : String :=
  "TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form"

private def threadIndexBinding (stmt : TritonStmt) : Option Name := do
  let `(tritonStmt| $name:ident = $rhs:tritonExpr) := stmt | none
  let raw := (unparen rhs).raw
  guard (raw.isOfKind ``pendingExtraExpr)
  let axisSyntax ← match (⟨raw[0]⟩ : TSyntax `extraCallExpr) with
    | `(extraCallExpr| tid($n:tritonExpr))
    | `(extraCallExpr| tid(axis=$n:tritonExpr)) => some n
    | _ => none
  let `(tritonExpr| $n:num) := unparen axisSyntax | none
  guard (n.getNat = 0)
  return name.getId

private def threadZeroBranch (index : Name) (stmt : TritonStmt) : Option (Array TritonStmt) := do
  let `(tritonStmt| if $cond:tritonExpr { $body:tritonStmt* }) := stmt | none
  let `(tritonExpr| $lane:ident == $n:num) := unparen cond | none
  guard (lane.getId = index ∧ n.getNat = 0)
  return body

private def arms (raw : Syntax) : Array (Array Syntax) := Id.run do
  let args := raw.getArgs
  let mut result := #[]
  for i in [1:args.size] do
    if args[i]!.isOfKind nullKind && args[i-1]!.getAtomVal == "{" then
      result := result.push args[i]!.getArgs
  return result

/-- A Python `range` loop: its index, whether the source spells a zero start
(`range(0, …)`), the expressions of its header and its body. -/
private def rangeLoop? (raw : Syntax) : Option (Name × Bool × Array TritonExpr × Array Syntax) := do
  guard (raw.getNumArgs > 3 && raw[0].isAtom && raw[0].getAtomVal.trimAscii.toString == "for" && raw[1].isIdent)
  let args := raw.getArgs
  let some open_ := (List.range args.size).find? fun k => k > 1 && args[k]!.isAtom && args[k]!.getAtomVal == "{" | none
  let header := args.extract 2 open_
  let some range := header.find? fun a => a.isAtom && a.getAtomVal.trimAscii.toString.startsWith "range(" | none
  let exprs := header.toList.flatMap fun a =>
    if a.isAtom then [] else if a.isOfKind nullKind then (a.getArgs.filter (!·.isAtom)).toList else [a]
  let [body] := (arms raw).toList | none
  return (raw[1].getId, range.getAtomVal.trimAscii.toString == "range(0,", exprs.toArray.map (⟨·⟩), body)

private partial def threadSignalTree (stmt : TritonStmt) : Bool :=
  if stmt.raw.isOfKind ``pendingShmemStmt then Bool.true else
  match stmt with
  | `(tritonStmt| if $cond:tritonExpr { $yes:tritonStmt* })
  | `(tritonStmt| tl.if $cond:tritonExpr { $yes:tritonStmt* }) =>
    !hasDistributedSyntax cond.raw && yes.all threadSignalTree
  | `(tritonStmt| if $cond:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* })
  | `(tritonStmt| tl.if $cond:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
    !hasDistributedSyntax cond.raw && yes.all threadSignalTree && no.all threadSignalTree
  -- `with_triton_signature` (`specializeRanges`) respells a `range` loop whose bound
  -- is a static Nat constexpr (D3 L148, L305) this way; the bound is launch-determined.
  | `(tritonStmt| tl.for $_:ident in $($_:term) { $body:tritonStmt* }) => body.all threadSignalTree
  | _ =>
    -- A `range` loop of signals (D3 L147, L149, L306). Thread 0 issues them in
    -- program order, as for the unrolled sequence; the header reads no
    -- distributed call, the caller checks it reads no thread index, and
    -- `checkElectedBarriers` that it performs no CTA memory access.
    match rangeLoop? stmt.raw with
    | some (_, _, header, body) =>
      header.all (!hasDistributedSyntax ·.raw) && body.all (threadSignalTree ⟨·⟩)
    | none => Bool.false

private partial def markThreadSignals (raw : Syntax) : Syntax :=
  if raw.isOfKind ``pendingShmemStmt then mkNode threadZeroSignalKind raw.getArgs else
    raw.setArgs (raw.getArgs.map markThreadSignals)

private def usesName (index : Name) (raw : Syntax) : Bool :=
  (raw.find? fun n => n.isIdent && n.getId == index).isSome

/-- The condition of an `if` statement, with or without `else`. -/
private def branchCondition? (raw : Syntax) : Option TritonExpr :=
  match (⟨raw⟩ : TritonStmt) with
  | `(tritonStmt| if $cond:tritonExpr { $_:tritonStmt* })
  | `(tritonStmt| if $cond:tritonExpr { $_:tritonStmt* } else { $_:tritonStmt* }) => some cond
  | _ => none

private def isFlatNonControlStmt (raw : Syntax) : Bool :=
  (branchCondition? raw).isNone &&
  !raw.isOfKind ``extraSpinStmt &&
  (raw.find? fun n => n.isAtom && (n.getAtomVal == "{" || n.getAtomVal == "return")).isNone

/-- Pre-existing flat scalar-`tid(0)` form (e.g. `t = tid(0); st(p + t, 1)`):
one top-level `tid(0)` binding, no other `tid(...)`, and no control flow.
A `.cta` agent hits the top-level `tid(0)` unconditionally and fails projection. -/
private def isStraightLineScalarTid (stmts : Array Syntax) : Bool :=
  let tidBindings := stmts.filter fun raw => (threadIndexBinding ⟨raw⟩).isSome
  tidBindings.size == 1 &&
  stmts.all fun raw =>
    isFlatNonControlStmt raw &&
    ((threadIndexBinding ⟨raw⟩).isSome || !hasTidOutsideSimt raw)

/-- Wait forms that require a CTA rendezvous when issued by thread zero (#860).
Extend this predicate when another SHMEM wait form is admitted. -/
private def isThreadWait (raw : Syntax) : Bool :=
  if !raw.isOfKind ``pendingShmemStmt then Bool.false else
  match (⟨raw[0]⟩ : TSyntax `shmemCallStmt) with
  | `(shmemCallStmt| libshmem_device.signal_wait_until($_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
    Bool.true
  | _ => Bool.false

/-- A scalar expression admitted between a CTA barrier and an elected release.
Calls with pointer effects and unknown calls cannot discharge the requirement. -/
private partial def scalarExpr (expr : TritonExpr) : Bool :=
  let expr := unparen expr
  -- Rank and world size are launch queries (E-TD6), not memory/event results.
  -- The CTA and every lane of that CTA replay the same two values.
  if expr.raw.isOfKind ``dlExpr then
    match (⟨expr.raw[0]⟩ : TSyntax `distributedCallExpr) with
    | `(distributedCallExpr| dl.rank()) | `(distributedCallExpr| dl.num_ranks()) => Bool.true
    | _ => Bool.false
  else match expr with
  | `(tritonExpr| $_:num) | `(tritonExpr| $_:ident) | `(tritonExpr| $($_:term))
  | `(tritonExpr| tl.program_id($_:num)) | `(tritonExpr| tl.program_id(axis=$_:num))
  | `(tritonExpr| tl.num_programs($_:num)) | `(tritonExpr| tl.num_programs(axis=$_:num)) => Bool.true
  | `(tritonExpr| -$a:tritonExpr) => scalarExpr a
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) | `(tritonExpr| $a:tritonExpr == $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) | `(tritonExpr| $a:tritonExpr < $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr > $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) | `(tritonExpr| $a:tritonExpr and $b:tritonExpr)
    => scalarExpr a && scalarExpr b
  | _ => Bool.false

/-- These describe the common call interface of both agents and perform no CTA work. -/
private def interfaceDeclaration (st : TritonStmt) : Bool :=
  match st with
  | `(tritonStmt| tl.call_signature)
  | `(tritonStmt| tl.ports inputs=[$_:term,*], outputs=[$_:term,*])
  | `(tritonStmt| tl.region $_:ident = $_:tritonDType $[, $_:ident = $_:tritonDType]*)
  | `(tritonStmt| tl.param $_:ident : $_:tritonDType)
  | `(tritonStmt| tl.param $_:ident : $_:tritonDType (carrier=$_:tritonDType)) => Bool.true
  | _ => Bool.false

private def ctaWork (raw : Syntax) : Bool :=
  if interfaceDeclaration ⟨raw⟩ || (threadIndexBinding ⟨raw⟩).isSome then Bool.false else
  if let some cond := branchCondition? raw then !scalarExpr cond else
  match (⟨raw⟩ : TritonStmt) with
  | `(tritonStmt| $_:ident = $rhs:tritonExpr) => !scalarExpr rhs
  | _ => Bool.true

/-- The reserved binding that `CheckedLaneScope` emits before an elected branch it
has checked under A13 reading 3; `forkBlock` issues only such a branch as thread
0's signals on a region path. -/
private def reading3Marker : Name := `__a13_reading3__

private def isReading3Marker (raw : Syntax) : Bool :=
  match (⟨raw⟩ : TritonStmt) with
  | `(tritonStmt| $id:ident = $_:tritonExpr) => id.getId.eraseMacroScopes == reading3Marker
  | _ => Bool.false

/-- Set only by the procedure adapter (`DistProcedures.elaborate`), after it has
refused the marker name in the expanded source. It is not a registered option,
so a source `set_option` cannot set it (as `checkedExitOption`). -/
private def reading3MarkerOption : Name := `tritonDist.a13Reading3Marker

private def reading3Reserved : String :=
  s!"TritonDist: the name {reading3Marker} is reserved for A13 reading 3"

private def spellsReading3 (raw : Syntax) : Option Syntax :=
  raw.find? fun node => node.isIdent && node.getId.eraseMacroScopes == reading3Marker

private def threadRelease (raw : Syntax) : Bool :=
  if !raw.isOfKind ``pendingShmemStmt then Bool.false else
  match (⟨raw[0]⟩ : TSyntax `shmemCallStmt) with
  | `(shmemCallStmt| libshmem_device.signal_op($_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
    Bool.true
  | _ => Bool.false

private def effectfulRelease (raw : Syntax) : Bool :=
  if !raw.isOfKind ``pendingShmemStmt then Bool.false else
  match (⟨raw[0]⟩ : TSyntax `shmemCallStmt) with
  | `(shmemCallStmt| libshmem_device.signal_op($p:tritonExpr, $v:tritonExpr, $_:tritonExpr, $peer:tritonExpr)) =>
    !scalarExpr p || !scalarExpr v || !scalarExpr peer
  | _ => Bool.false

private def signalBody? (index : Name) (raw : Syntax) : Option (Array TritonStmt) := do
  let body ← threadZeroBranch index ⟨raw⟩
  guard (!body.any (usesName index ·.raw) && body.all threadSignalTree)
  return body

/-- A direct barrier clears the obligation on its own path. At a join every
possible arm contributes, including the empty else arm of a one-armed if.
A caller can treat a recognized thread branch as one operation. -/
private partial def barrierWalk (opens rejects atomic : Syntax → Bool)
    (message : String) (stmts : Array Syntax) (initial := Bool.false)
    (clears : Syntax → Bool := fun _ => Bool.false) : Except String Bool := do
  let mut pending := initial
  for raw in stmts do
    if isCtaBarrier raw || clears raw then
      pending := Bool.false
    else
      if pending && rejects raw then throw message
      pending := pending || opens raw
      if !atomic raw && (branchCondition? raw).isSome then
        let alternatives := arms raw
        let mut joined := alternatives.size < 2 && pending
        for body in alternatives do
          let after ← barrierWalk opens rejects atomic message body pending clears
          joined := joined || after
        pending := joined
  return pending

/-- A condition is launch-determined only if all its dependencies are unchanged
launch values or scalar computations from other such values. Assignment under
a data-dependent guard also taints the assigned name. -/
private partial def checkLaunchControl (index : Name) (stmts : Array Syntax)
    (inherited : List Name := []) (underData := Bool.false) : Except String (List Name) := do
  let mut tainted := inherited
  for raw in stmts do
    if interfaceDeclaration ⟨raw⟩ then continue
    if (signalBody? index raw).isSome then
      if underData then
        throw "TritonDist: thread-0 branch requires launch-determined enclosing conditions"
      continue
    let depends := fun (e : TritonExpr) => !scalarExpr e || tainted.any (usesName · e.raw)
    if let some cond := branchCondition? raw then
      let bodyData := underData || depends cond
      let options := arms raw
      let mut joined := if options.size < 2 then tainted else []
      for branch in options do
        joined := joined ++ (← checkLaunchControl index branch tainted bodyData)
      tainted := joined.eraseDups
    else if let `(tritonStmt| $name:ident = $rhs:tritonExpr) := (⟨raw⟩ : TritonStmt) then
      let rhsData := underData || depends rhs
      tainted := tainted.erase name.getId
      if rhsData then tainted := name.getId :: tainted
    else
      -- A loop body can rebind any of its local variables. Until loops have a
      -- fixed-point dependence analysis, retain every such name conservatively.
      tainted := (writes raw ++ tainted).eraseDups
  return tainted

private def checkElectedBarriers (index : Name) (stmts : Array Syntax) (reading3 := Bool.false) :
    Except String Unit := do
  let elected := fun raw => (signalBody? index raw).isSome
  let contains := fun (pred : Syntax → Bool) raw =>
    (signalBody? index raw).any fun body => body.any fun stmt => (stmt.raw.find? pred).isSome
  -- A `range` header decides how often thread 0 releases, as a condition does.
  let impureDecision := fun node => ((branchCondition? node).any (!scalarExpr ·) ||
      (rangeLoop? node).any fun (_, _, header, _) => header.any (!scalarExpr ·)) &&
    (node.find? threadRelease).isSome
  if stmts.any fun stmt => (stmt.find? (contains fun node => effectfulRelease node || impureDecision node)).isSome then
    throw "TritonDist: thread-0 release operands must not perform a CTA memory access"
  let _ ← barrierWalk (contains isThreadWait) (fun raw => !elected raw) elected
    "TritonDist: thread-0 wait requires a CTA __syncthreads() before the next CTA statement" stmts
  -- A13 reading 3: `CheckedLaneScope` checked the entry of a branch after its marker.
  let _ ← barrierWalk (fun raw => !elected raw && ctaWork raw) (contains threadRelease) elected
    "TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access" stmts
    (clears := fun raw => reading3 && isReading3Marker raw)

/-- Issue each `if index == 0` branch of signal calls from the CTA program with
a thread-0 actor, also under branches whose condition does not read the index
(K4). Before every other statement that reads the index, re-bind it, so that
only a path reaching such a statement evaluates `tid(0)`. -/
private partial def threadZeroBlock (index : Name) (binding : Syntax) (stmts : Array Syntax) :
    Array Syntax × Bool := Id.run do
  let mut out := #[]
  let mut found := Bool.false
  for raw in stmts do
    if let some body := signalBody? index raw then
      out := out ++ body.map (markThreadSignals ·.raw)
      found := Bool.true
      continue
    match branchCondition? raw with
    | some cond =>
      if usesName index cond.raw || hasDistributedSyntax cond.raw then
        out := out.push binding |>.push raw
      else
        let mut args := raw.getArgs
        for i in [1:args.size] do
          if args[i]!.isOfKind nullKind && args[i - 1]!.getAtomVal == "{" then
            let (block, inner) := threadZeroBlock index binding args[i]!.getArgs
            args := args.set! i (args[i]!.setArgs block)
            found := found || inner
        out := out.push (raw.setArgs args)
    | none => out := if usesName index raw then out.push binding |>.push raw else out.push raw
  return (out, found)

private def isCooperativeGridBarrier (raw : Syntax) : Bool :=
  if raw.isOfKind ``commonStmt then
    match (⟨raw[0]⟩ : TSyntax `commonCallStmt) with
    | `(commonCallStmt| barrier_on_this_grid($p:tritonExpr, $flag:tritonExpr))
    | `(commonCallStmt| barrier_on_this_grid($p:tritonExpr, use_cooperative=$flag:tritonExpr)) =>
      scalarExpr p && isLiteralTrueExpr flag
    | _ => Bool.false
  else Bool.false

private def isShmemQuiet (raw : Syntax) : Bool :=
  if raw.isOfKind ``pendingShmemStmt then
    match (⟨raw[0]⟩ : TSyntax `shmemCallStmt) with
    | `(shmemCallStmt| libshmem_device.quiet()) => Bool.true
    | _ => Bool.false
  else Bool.false

private def quietBeforeBarrierMsg : String :=
  "TritonDist: thread-0 release requires libshmem_device.quiet() before the closing CTA __syncthreads() or cooperative barrier_on_this_grid"

private def multiSignalMsg : String :=
  "TritonDist: thread-0 release requires libshmem_device.quiet() and a closing CTA __syncthreads() or cooperative barrier_on_this_grid before another signal_op"

/-- Walk the body of a single 2B elected `if index == 0` branch and refuse any
execution path that issues two `signal_op` calls (including across a `range` or
`tl.for` loop back-edge). Because `.shmemThreadZero` lowers only `signal_op` and
`signal_wait_until` (not `quiet()`), a single 2B elected branch can issue at most
one `signal_op` per execution path (`#1654` / DL-38 option B). -/
private partial def electedBodyWalk (stmts : Array Syntax) (seen : Bool := Bool.false) :
    Except String Bool := do
  let mut hasSignal := seen
  for raw in stmts do
    if threadRelease raw then
      if hasSignal then throw multiSignalMsg
      hasSignal := Bool.true
    else if let some (_, _, _, body) := rangeLoop? raw then
      let s1 ← electedBodyWalk body hasSignal
      let s2 ← electedBodyWalk body (hasSignal || s1)
      hasSignal := hasSignal || s1 || s2
    else
      match (⟨raw⟩ : TritonStmt) with
      | `(tritonStmt| if $_:tritonExpr { $yes:tritonStmt* })
      | `(tritonStmt| tl.if $_:tritonExpr { $yes:tritonStmt* }) =>
        let s ← electedBodyWalk (yes.map (·.raw)) hasSignal
        hasSignal := hasSignal || s
      | `(tritonStmt| if $_:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* })
      | `(tritonStmt| tl.if $_:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
        let s1 ← electedBodyWalk (yes.map (·.raw)) hasSignal
        let s2 ← electedBodyWalk (no.map (·.raw)) hasSignal
        hasSignal := s1 || s2
      | `(tritonStmt| tl.for $_:ident in $($_:term) { $body:tritonStmt* }) =>
        let s1 ← electedBodyWalk (body.map (·.raw)) hasSignal
        let s2 ← electedBodyWalk (body.map (·.raw)) (hasSignal || s1)
        hasSignal := hasSignal || s1 || s2
      | _ => pure ()
  return hasSignal

/-- After-side check for the region-free elected-signal reading (`#1577` item 2B,
tightened under `#1654` / DL-38 option B). It is weaker than A13 reading 3 only on a
terminal single release (T04 K6 relies on a single terminal `signal_op` with no
`quiet()` or closing barrier, and a terminal `signal_op` followed only by a closing
barrier with no subsequent CTA work or elected branch is also accepted): every
non-final 2B `signal_op` requires `libshmem_device.quiet()` followed by a closing
CTA `__syncthreads()` or cooperative `barrier_on_this_grid` before any subsequent
CTA work or subsequent `signal_op`, and a single 2B elected branch may issue at most
one `signal_op` per execution path. A `libshmem_device.quiet()` after an elected
release without a closing exit barrier is refused. Tracks `(unquieted, barriered,
quieted)` reachability through `if`/`else` arms (joining across arms, including
empty else) and `range`/`tl.for` loops (including loop back-edges), where
`barriered` records an unquieted release followed by a closing barrier and throws
`quietBeforeBarrierMsg` if any CTA work, `quiet()`, or elected branch follows. -/
private partial def releaseExitWalk (electedBody : Syntax → Option (Array TritonStmt))
    (stmts : Array Syntax) (initial : Bool × Bool × Bool := (Bool.false, Bool.false, Bool.false)) :
    Except String (Bool × Bool × Bool) := do
  let mut (unquieted, barriered, quieted) := initial
  let msg :=
    "TritonDist: thread-0 release requires a CTA __syncthreads() or cooperative barrier_on_this_grid before subsequent CTA work"
  for raw in stmts do
    if isCtaBarrier raw || isCooperativeGridBarrier raw then
      barriered := barriered || unquieted
      unquieted := Bool.false
      quieted := Bool.false
    else if isShmemQuiet raw then
      if barriered then throw quietBeforeBarrierMsg
      if unquieted then
        unquieted := Bool.false
        quieted := Bool.true
    else if let some body := electedBody raw then
      if quieted then throw msg
      if barriered then throw quietBeforeBarrierMsg
      let opens ← electedBodyWalk (body.map (·.raw))
      if unquieted && opens then throw multiSignalMsg
      if opens then
        unquieted := Bool.true
    else if let some (_, _, header, body) := rangeLoop? raw then
      if (unquieted || quieted) && header.any (!scalarExpr ·) then throw msg
      if barriered && header.any (!scalarExpr ·) then throw quietBeforeBarrierMsg
      let (u1, b1, q1) ← releaseExitWalk electedBody body (unquieted, barriered, quieted)
      let (u2, b2, q2) ← releaseExitWalk electedBody body
        (unquieted || u1, barriered || b1, quieted || q1)
      unquieted := unquieted || u1 || u2
      barriered := barriered || b1 || b2
      quieted := quieted || q1 || q2
    else if let `(tritonStmt| tl.for $_:ident in $($_:term) { $body:tritonStmt* }) := (⟨raw⟩ : TritonStmt) then
      let rawBody := body.map (·.raw)
      let (u1, b1, q1) ← releaseExitWalk electedBody rawBody (unquieted, barriered, quieted)
      let (u2, b2, q2) ← releaseExitWalk electedBody rawBody
        (unquieted || u1, barriered || b1, quieted || q1)
      unquieted := unquieted || u1 || u2
      barriered := barriered || b1 || b2
      quieted := quieted || q1 || q2
    else
      if (unquieted || quieted) && ctaWork raw then throw msg
      if barriered && ctaWork raw then throw quietBeforeBarrierMsg
      if (branchCondition? raw).isSome then
        let alternatives := arms raw
        let mut joinU := alternatives.size < 2 && unquieted
        let mut joinB := alternatives.size < 2 && barriered
        let mut joinQ := alternatives.size < 2 && quieted
        for body in alternatives do
          let (u, b, q) ← releaseExitWalk electedBody body (unquieted, barriered, quieted)
          joinU := joinU || u
          joinB := joinB || b
          joinQ := joinQ || q
        unquieted := joinU
        barriered := joinB
        quieted := joinQ
  return (unquieted, barriered, quieted)

private def checkElectedReleaseExit (index : Name) (stmts : Array Syntax) : Except String Unit := do
  let (_, _, quieted) ← releaseExitWalk (signalBody? index) stmts
  if quieted then
    throw "TritonDist: thread-0 release with quiet() requires a closing CTA __syncthreads() or cooperative barrier_on_this_grid"

/-- K6 and K4: one top-level `tid(0)` binding whose thread-0 branches
`threadZeroBlock` issues. None if there is no such branch; the binding then
stays an ordinary `tid` call. A CTA program cannot evaluate `tid(0)`, so every
path that reaches a statement naming the index, including one assigning it,
has no projection either way; moving the binding changes no projected path. -/
private def threadZeroStatements (stmts : Array Syntax) : Except String (Option (Array Syntax)) := do
  let [(index, pos)] := stmts.toList.zipIdx.filterMap (fun (raw, pos) =>
      (threadIndexBinding ⟨raw⟩).map fun name => (name, pos)) | return none
  checkElectedBarriers index stmts
  checkElectedReleaseExit index stmts
  let _ ← checkLaunchControl index stmts
  let (rest, found) := threadZeroBlock index stmts[pos]! (stmts.extract (pos + 1) stmts.size)
  return if found then some (stmts.extract 0 pos ++ rest) else none

/-- Inspect the same region declarations emitted by `with_triton_signature`.
Use the Lean region value so evaluating a caller-supplied name and remapping it
to a peer still checks the original declaration. -/
private def sourceStorage (stmts : Array TritonStmt) : TermElabM Expr := do
  let mut pairs := []
  for stmt in stmts do
    if let `(tritonStmt| tl.region $i:ident = $d:tritonDType $[, $is:ident = $ds:tritonDType]*) := stmt then
      for (name, dtype) in #[(i, d)] ++ is.zip ds do
        let k := match dtype with
          | `(tritonDType| tl.int32) => ``SignalStorage.i32
          | `(tritonDType| tl.int64) => ``SignalStorage.i64
          | `(tritonDType| tl.uint64) => ``SignalStorage.u64
          | _ => ``SignalStorage.other
        -- A shared call signature may list unused pointer formals that the
        -- enclosing Lean definition did not bind. They have no physical region.
        unless (← resolveId? name).isSome do continue
        let region ← elabTermEnsuringType name (mkConst ``RegionName)
        pairs := (← mkAppM ``Prod.mk #[region, mkConst k]) :: pairs
  mkListLit (← mkAppM ``Prod #[mkConst ``RegionName, mkConst ``SignalStorage]) pairs.reverse

/-- Carry the source cast to the SHMEM byte-range resolver, preserving the
separate byte offset even for a client that distinguishes byte and cell offsets. -/
private partial def applyByteViews (names : List Name) (raw : Syntax) : TermElabM Syntax := do
  match (⟨raw⟩ : TSyntax `shmemPtr) with
  | `(shmemPtr| $x:ident + $off:tritonExpr) =>
    if names.contains x.getId then
      return (← `(shmemPtr| tl.cast($x:ident, tl.pointer_type(tl.int8)) + $off:tritonExpr)).raw
  | `(shmemPtr| $x:ident) =>
    if names.contains x.getId then
      return (← `(shmemPtr| tl.cast($x:ident, tl.pointer_type(tl.int8)))).raw
  | _ => pure ()
  if raw.isIdent && names.contains raw.getId then
    throwErrorAt raw "TritonDist: byte-pointer view requires a direct SHMEM byte-range operand"
  return raw.setArgs (← raw.getArgs.mapM (applyByteViews names))

open private allWrites from VeriTile.Dist.Frontend.TritonDist.SignedIntegers

/-- An unmodified pointer to int8 already uses byte offsets. Only its own
top-level self-cast is an identity. Any intervening assignment invalidates
that fact, including writes in a nested branch. -/
private def prepareByteRebindings (stmts : Array TritonStmt) : TermElabM (Array TritonStmt) := do
  unless stmts.any (·.raw.isOfKind ``bytePointerRebind) do return stmts
  let mut bytePointers : List Name := []
  let mut views : List Name := []
  let mut result := #[]
  for st in stmts do
    if let `(tritonStmt| tl.region $i:ident = $d:tritonDType $[, $is:ident = $ds:tritonDType]*) := st then
      for (name, dtype) in #[(i, d)] ++ is.zip ds do
        bytePointers := bytePointers.erase name.getId
        if let `(tritonDType| tl.int8) := dtype then bytePointers := name.getId :: bytePointers
    else if let `(tritonStmt| $dst:ident = tl.cast($src:ident, tl.pointer_type(tl.int8))) := st then
      unless dst.getId == src.getId && bytePointers.contains src.getId do
        throwErrorAt st "TritonDist: byte-pointer rebinding requires an unmodified int8 pointer self-cast"
      views := src.getId :: views.erase src.getId
      continue
    else
      let assigned := allWrites st.raw
      if views.any (fun n => assigned.contains n.eraseMacroScopes) then
        throwErrorAt st "TritonDist: assigning to an active byte-pointer view is unsupported"
      bytePointers := bytePointers.filter (fun n => !assigned.contains n.eraseMacroScopes)
    let raw ← if views.isEmpty then pure st.raw else applyByteViews views st.raw
    result := result.push ⟨raw⟩
  return result

private def regionSyntax? (raw : Syntax) :=
  if !raw.isOfKind ``dlStmt then none else
  match (⟨raw[0]⟩ : TSyntax `distributedCallStmt) with
  | `(distributedCallStmt| with dl.simt_exec_region() as ($index:ident, $size:ident) {
      $inner:tritonStmt* }) => some (index, size, inner)
  | _ => none

private def handoffMarker (entry : Bool) : Syntax :=
  mkNode handoffKind #[mkAtom (if entry then "entry" else "exit")]

/-- The reserved binding that `CheckedLaneScope` emits in place of a checked
call's consumed closing barrier (#1534, D3 refusal inventory row 4). `forkBlock`
reads it right after a region as that region's clean exit and drops it. -/
private def checkedExitMarker : Name := `__vt_checked_exit__

/-- Set only by the procedure adapter (`DistProcedures.elaborate`), after it has
refused the marker name in the expanded source. It is not a registered option,
so a source `set_option` cannot set it. -/
private def checkedExitOption : Name := `tritonDist.checkedExitMarker

private def checkedExitReserved : String :=
  s!"TritonDist: the name {checkedExitMarker} is reserved for a checked call exit"

private def spellsCheckedExit (raw : Syntax) : Option Syntax :=
  raw.find? fun node => node.isIdent && node.getId.eraseMacroScopes == checkedExitMarker

private def isCheckedExitMarker (raw : Syntax) : Bool :=
  match (⟨raw⟩ : TritonStmt) with
  | `(tritonStmt| $id:ident = $_:tritonExpr) => id.getId.eraseMacroScopes == checkedExitMarker
  | _ => Bool.false

private def laneParam (id : Ident) (field : String) : TermElabM Syntax := do
  let value : TritonExpr := ⟨mkNode simtParamKind #[mkAtom field]⟩
  return (← `(tritonStmt| $id:ident = $value:tritonExpr)).raw

private structure RegionFlow where
  aliases : List Name := []
  dataNames : List Name := []
  dirty : Bool := Bool.false
  visitedRegion : Bool := Bool.false
  ordinaryBarrier : Bool := Bool.false
  regionLocals : List Name := []
  /-- Names bound by `tid(0)` itself and not written since (the A14 elected
  signal and #1476 Q1 (b) reading 2 test only these; `aliases` also holds names derived from them). -/
  tidNames : List Name := []
  /-- `dirty` comes only from the last region, whose closing barrier
  `CheckedLaneScope` consumed (`checkedExitMarker`): its exit handoff is followed
  by no CTA work, as after a source barrier. Only the implicit-region entry
  reads this; every other check still sees `dirty` (#1534). Implies `dirty`. -/
  checkedExit : Bool := Bool.false
  deriving Inhabited

private def RegionFlow.join (a b : RegionFlow) : RegionFlow :=
  ⟨(a.aliases ++ b.aliases).eraseDups, (a.dataNames ++ b.dataNames).eraseDups,
   a.dirty || b.dirty, a.visitedRegion || b.visitedRegion, a.ordinaryBarrier || b.ordinaryBarrier, (a.regionLocals ++ b.regionLocals).eraseDups,
   a.tidNames.filter b.tidNames.contains,
   (a.dirty || b.dirty) && (a.checkedExit || !a.dirty) && (b.checkedExit || !b.dirty)⟩

private def RegionFlow.same (a b : RegionFlow) : Bool :=
  let eq (x y : List Name) := x.all y.contains && y.all x.contains
  eq a.aliases b.aliases && eq a.dataNames b.dataNames && a.dirty == b.dirty &&
    a.visitedRegion == b.visitedRegion && a.ordinaryBarrier == b.ordinaryBarrier &&
    eq a.regionLocals b.regionLocals && eq a.tidNames b.tidNames && a.checkedExit == b.checkedExit

private def pureBinding? (raw : Syntax) : Option (Name × TritonExpr) := do
  let `(tritonStmt| $id:ident = $rhs:tritonExpr) := (⟨raw⟩ : TritonStmt) | none
  guard (scalarExpr rhs)
  return (id.getId,rhs)

/-- `while ld_acquire(p, s) <cmp> e: pass` with scalar `p` and `e`: a read-only spin. -/
private def acquireSpin (raw : Syntax) : Bool := Id.run do
  unless raw.isOfKind ``extraSpinStmt do return Bool.false
  let (poll, bound) ← match unparen (⟨raw[1]⟩ : TritonExpr) with
    | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) =>
      pure (unparen a, b)
    | _ => return Bool.false
  unless poll.raw.isOfKind ``pendingExtraExpr do return Bool.false
  match (⟨poll.raw[0]⟩ : TSyntax `extraCallExpr) with
  | `(extraCallExpr| ld_acquire($p:tritonExpr, $_:tritonExpr)) => return scalarExpr p && scalarExpr bound
  | _ => return Bool.false

/-- #1476 Q1 (b), L293 reading (signed 2026-12-12): the body of a thread-0 branch
closed by a barrier may only wait. Every statement is an `acquireSpin`, and
none reads a name in `forbidden` (the `tid(0)` name, lane aliases and region
locals), so the CTA agent performing it reads only values it shares with
thread 0 and writes neither memory nor a register. A binding is refused: it
would set thread 0's register only, but the CTA agent's for every thread. -/
private def threadZeroWait (forbidden : List Name) (body : Array TritonStmt) : Bool :=
  body.all fun st => !forbidden.any (usesName · st.raw) && acquireSpin st.raw

private def replaceArms (raw : Syntax) (newArms : Array (Array Syntax)) : Syntax := Id.run do
  let mut args := raw.getArgs
  let mut j := 0
  for i in [1:args.size] do
    if args[i]!.isOfKind nullKind && args[i-1]!.getAtomVal == "{" then
      args := args.set! i (args[i]!.setArgs newArms[j]!)
      j := j + 1
  return raw.setArgs args

private partial def sourceNames (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId] else raw.getArgs.toList.flatMap sourceNames

/-- Backward liveness on the lane replay. No CTA memory access is duplicated.
A scalar binding is replayed only if a later selected region or its guard uses it. -/
private partial def trimReplay (input : Array Syntax) (needed : List Name := []) :
    Array Syntax × List Name := Id.run do
  let mut out := #[]
  let mut live := needed
  let mut inside := Bool.false
  for raw in input.reverse do
    if raw.isOfKind handoffKind then
      inside := raw[0].getAtomVal == "exit"
      out := out.push raw
      continue
    if inside then
      out := out.push raw
      live := (live ++ sourceNames raw).eraseDups
      continue
    if let some cond := branchCondition? raw then
      let branches := (arms raw).map fun block => trimReplay block live
      if branches.any fun b => !b.1.isEmpty then
        out := out.push (replaceArms raw (branches.map Prod.fst))
        live := ((sourceNames cond.raw) ++ live ++ branches.toList.flatMap Prod.snd).eraseDups
    else if let `(tritonStmt| $id:ident = $rhs:tritonExpr) := (⟨raw⟩ : TritonStmt) then
      if live.contains id.getId || (rhs.raw.find? isComposedCall).isSome && !rhs.raw.isOfKind simtParamKind then
        out := out.push raw
        live := ((live.erase id.getId) ++ sourceNames rhs.raw).eraseDups
    else
      out := out.push raw
      live := (live ++ sourceNames raw).eraseDups
  return (out.reverse,live)

/-- The names a block reads before binding them, and the names bound after it.
A `range` loop reads its header and checks its body with the index bound; a
binding in the body does not escape the loop. An `if` reads its condition and
checks each arm separately; a name bound on both arms of an if/else (a lowered
`x = a if c else b`) is bound after it. Any other statement that is a plain
`x = …` reads its right-hand side and binds `x`; every remaining statement
reads all of its names. -/
private partial def freeScoped (stmts : List Syntax) (initial : List Name) : List Name × List Name := Id.run do
  let mut bound := initial
  let mut free := []
  for raw in stmts do
    if let some (i, _, header, body) := rangeLoop? raw then
      free := free ++ (header.toList.flatMap (sourceNames ·.raw)).filter (!bound.contains ·)
      free := free ++ (freeScoped body.toList (i :: bound)).1
    else if let some cond := branchCondition? raw then
      free := free ++ (sourceNames cond.raw).filter (!bound.contains ·)
      let results := (arms raw).map fun arm => freeScoped arm.toList bound
      for r in results do free := free ++ r.1
      if results.size == 2 then
        bound := (results[0]!.2.filter results[1]!.2.contains) ++ bound
    else match (⟨raw⟩ : TritonStmt) with
      | `(tritonStmt| $name:ident = $rhs:tritonExpr) =>
        free := free ++ (sourceNames rhs.raw).filter (!bound.contains ·)
        bound := name.getId :: bound
      | _ =>
        let args := raw.getArgs
        match args.findIdx? (fun a => a.isAtom && a.getAtomVal.trimAscii.toString == "=") with
        | some k =>
          let lhs := (args.extract 0 k).filterMap fun a => if a.isIdent then some a.getId else none
          if k > 0 && lhs.size == k then
            free := free ++ ((args.extract (k+1) args.size).toList.flatMap sourceNames).filter (!bound.contains ·)
            bound := lhs.toList ++ bound
          else free := free ++ (sourceNames raw).filter (!bound.contains ·)
        | none => free := free ++ (sourceNames raw).filter (!bound.contains ·)
  return (free, bound)

/-- Names read before a local binding in an explicit region. Local temporaries
may be reused in the next source region without transmitting a lane register. -/
private def freeInputs (inner : Array TritonStmt) (initial : List Name) : List Name :=
  (freeScoped (inner.toList.map (·.raw)) initial).1.eraseDups

private partial def expandCas (root : String) (raw : Syntax) : StateT Nat TermElabM Syntax := do
  if raw.isOfKind ``commonStmt then
    return (← inlineCasHelper root ⟨raw⟩).raw
  return raw.setArgs (← raw.getArgs.mapM (expandCas root))

private partial def forkBlock (stmts : Array Syntax) (incoming : RegionFlow := {})
    (dataControl := Bool.false) (nested := Bool.false) : TermElabM (Array Syntax × Array Syntax × RegionFlow) := do
  let mut flow := incoming
  let mut cta := #[]
  let mut lanes := #[]
  let mut pos := 0
  -- A separating barrier in this block is consumed by the next implicit
  -- region. A barrier on another path cannot serve as its separator.
  let mut separator : Option Nat := none
  while pos < stmts.size do
    let raw := stmts[pos]!
    pos := pos + 1
    flow := { flow with tidNames := flow.tidNames.filter (!(writes raw).contains ·) }
    if interfaceDeclaration ⟨raw⟩ then
      cta := cta.push raw
      lanes := lanes.push raw
      continue
    -- A13 reading 3: a branch that `CheckedLaneScope` checked is thread 0's signals,
    -- issued by the CTA program also on a region path. It is CTA work, but no
    -- ordinary barrier (its exit barrier, if a `__syncthreads`, was consumed).
    if isReading3Marker raw then
      unless tritonDist.a13Reading3.get (← getOptions) && (← getOptions).getBool reading3MarkerOption do
        throwErrorAt raw reading3Reserved
      let elected := stmts[pos]?.bind fun next =>
        (flow.aliases.find? fun i => flow.tidNames.contains i && (signalBody? i next).isSome).bind
          fun i => signalBody? i next
      let some elected := elected
        | throwErrorAt raw "TritonDist: A13 reading 3 marker requires an elected signal branch"
      pos := pos + 1
      cta := cta ++ elected.map (markThreadSignals ·.raw)
      flow := { flow with dirty := Bool.true, checkedExit := Bool.false }
      continue
    -- #1534: the checked call's closing barrier was consumed. Its exit handoff and
    -- a next implicit region's entry handoff have no CTA work between them, which
    -- is what one `__syncthreads` gives. Elsewhere the marker leaves the flow as it was.
    if isCheckedExitMarker raw then
      unless (← getOptions).getBool checkedExitOption do throwErrorAt raw checkedExitReserved
      if pos ≥ 2 && (regionSyntax? stmts[pos-2]!).isSome then
        flow := { flow with checkedExit := Bool.true }
      continue
    if let some (i,n,inner) := regionSyntax? raw then
      if dataControl then throwErrorAt raw "TritonDist: region requires launch-determined control"
      if (freeInputs inner #[i.getId,n.getId].toList).any flow.dataNames.contains then
        throwErrorAt raw "TritonDist: region input depends on CTA memory or an event"
      if flow.ordinaryBarrier || separator.isSome then
        throwErrorAt raw "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
      cta := cta ++ #[handoffMarker Bool.true, handoffMarker Bool.false]
      lanes := lanes ++ #[handoffMarker Bool.true, ← laneParam i "lane", ← laneParam n "width"] ++
        inner.map (·.raw) ++ #[handoffMarker Bool.false]
      flow := { flow with
        visitedRegion := Bool.true, dirty := Bool.true, checkedExit := Bool.false
        dataNames := (writes raw ++ flow.dataNames).eraseDups
        regionLocals := (writes raw ++ flow.regionLocals).eraseDups }
      continue
    if let some name := threadIndexBinding ⟨raw⟩ then
      if nested then
        throwErrorAt raw "{unsupportedTidMsg}"
      lanes := lanes.push (← laneParam (mkIdentFrom raw name) "lane")
      flow := { flow with aliases := name :: flow.aliases.erase name, dataNames := flow.dataNames.erase name
                          tidNames := name :: flow.tidNames.erase name }
      continue
    if let some cond := branchCondition? raw then
      if hasTidOutsideSimt cond.raw then
        throwErrorAt raw "{unsupportedTidMsg}"
      if flow.regionLocals.any (usesName · cond.raw) then
        throwErrorAt raw "TritonDist: CTA continuation cannot read a lane-local register"
      if let some index := flow.aliases.find? (usesName · cond.raw) then
        -- Only a name bound by `tid(0)` itself: `u = t + 1; if u == 0:` elects no thread.
        if let some elected := (signalBody? index raw).filter fun _ => flow.tidNames.contains index then
          if dataControl then throwErrorAt raw "TritonDist: thread-0 branch requires launch-determined enclosing conditions"
          if flow.visitedRegion then
            throwErrorAt raw "TritonDist: a thread-0 branch on a region path requires a separate source barrier"
          cta := cta ++ elected.map (markThreadSignals ·.raw)
          flow := { flow with ordinaryBarrier := Bool.true, dirty := Bool.true, checkedExit := Bool.false }
          continue
        -- #1476 Q1 (b), signed 2026-12-12: `if idx == 0: W`, with `idx` bound by
        -- `tid(0)` itself and not rewritten since (`tidNames`), immediately followed by
        -- `__syncthreads()`, where W only waits (`threadZeroWait`), is thread 0's
        -- wait plus its closing barrier. The CTA agent performs W in program
        -- order; the barrier is consumed. Only where the implicit-region reading
        -- below refuses (dirty entry, CTA data input or an earlier ordinary
        -- barrier), so accepted kernels are unchanged.
        if let some body := threadZeroBranch index ⟨raw⟩ then
          if flow.tidNames.contains index && !dataControl && separator.isNone && pos < stmts.size && isCtaBarrier stmts[pos]! &&
              threadZeroWait (flow.aliases ++ flow.regionLocals) body &&
              (flow.dirty || flow.ordinaryBarrier || flow.dataNames.any (usesName · raw)) then
            pos := pos + 1
            cta := cta ++ body.map (·.raw)
            flow := { flow with dirty := Bool.false, checkedExit := Bool.false, dataNames := (writes raw ++ flow.dataNames).eraseDups }
            continue
        if dataControl || !scalarExpr cond then
          throwErrorAt raw "TritonDist: region requires launch-determined control"
        if flow.dataNames.any (usesName · raw) then
          throwErrorAt raw "TritonDist: region input depends on CTA memory or an event"
        if flow.dirty && !flow.checkedExit then
          throwErrorAt raw "TritonDist: implicit region requires a separating __syncthreads after CTA work"
        if flow.ordinaryBarrier then
          throwErrorAt raw "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
        if let some index := separator then cta := cta.eraseIdx! index
        separator := none
        let mut between := #[]
        while pos < stmts.size && (pureBinding? stmts[pos]!).isSome do
          if (flow.aliases ++ flow.regionLocals ++ writes raw).any (usesName · stmts[pos]!) then
            throwErrorAt stmts[pos]! "TritonDist: CTA continuation cannot read a lane-local register"
          between := between.push stmts[pos]!
          pos := pos + 1
        unless pos < stmts.size && isCtaBarrier stmts[pos]! do
          throwErrorAt raw "TritonDist: implicit region requires a closing __syncthreads before CTA work"
        pos := pos + 1
        cta := cta ++ #[handoffMarker Bool.true, handoffMarker Bool.false] ++ between
        lanes := lanes ++ #[handoffMarker Bool.true,raw,handoffMarker Bool.false] ++ between
        flow := { flow with
          visitedRegion := Bool.true, dirty := Bool.false, checkedExit := Bool.false
          dataNames := (writes raw ++ between.toList.flatMap writes ++ flow.dataNames).eraseDups
          regionLocals := (writes raw ++ flow.regionLocals).eraseDups }
        continue
      if separator.isSome then
        if flow.visitedRegion then throwErrorAt raw "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
        flow := { flow with ordinaryBarrier := Bool.true }
        separator := none
      let isMemoryCondition := !scalarExpr cond
      if isMemoryCondition then flow := { flow with dirty := Bool.true, checkedExit := Bool.false }
      let data := dataControl || isMemoryCondition || flow.dataNames.any (usesName · cond.raw)
      let branches ← (arms raw).mapM fun block => forkBlock block flow data Bool.true
      cta := cta.push (replaceArms raw (branches.map Prod.fst))
      if branches.any (fun b => !b.2.1.isEmpty) then
        lanes := lanes.push (replaceArms raw (branches.map (·.2.1)))
      let initial := if branches.size < 2 then flow else branches[0]!.2.2
      flow := branches.foldl (fun acc b => acc.join b.2.2) initial
      if data then flow := {flow with dataNames := (writes raw ++ flow.dataNames).eraseDups}
      continue
    if isCtaBarrier raw then
      if separator.isSome && flow.visitedRegion then throwErrorAt raw "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
      if separator.isSome then flow := { flow with ordinaryBarrier := Bool.true }
      separator := some cta.size
      cta := cta.push raw
      flow := { flow with dirty := Bool.false, checkedExit := Bool.false }
      continue
    if let some (name,rhs) := pureBinding? raw then
      if hasTidOutsideSimt rhs.raw then
        throwErrorAt raw "{unsupportedTidMsg}"
      if flow.regionLocals.any (usesName · rhs.raw) then
        throwErrorAt raw "TritonDist: CTA continuation cannot read a lane-local register"
      let dependent := flow.aliases.any (usesName · rhs.raw)
      let dataBound := dataControl || flow.dataNames.any (usesName · rhs.raw)
      if !dependent then cta := cta.push raw
      if !dataBound then lanes := lanes.push raw
      flow := {flow with
        regionLocals := flow.regionLocals.erase name
        aliases := if dependent then name :: flow.aliases.erase name else flow.aliases.erase name
        dataNames := if dataBound then name :: flow.dataNames.erase name else flow.dataNames.erase name}
      continue
    -- #1476 Q2 (i): a SIMT region in a loop with a launch-determined trip
    -- count. Both roles run the same loop; the body is forked from the entry
    -- flow and again from its own end flow, and both forks must agree, so
    -- every iteration emits the same handoffs. After the loop the flow is
    -- the join of zero and one or more trips.
    -- Only loops that the generic case below refuses: a SIMT region or a
    -- lane alias inside, or a CTA barrier inside on a region path.
    if let some (i, _, header, body) := rangeLoop? raw then
     if !hasTidOutsideSimt raw && !flow.regionLocals.any (usesName · raw) &&
        ((raw.find? isSimtSyntax).isSome || flow.aliases.any (usesName · raw) ||
          ((raw.find? isCtaBarrier).isSome && flow.visitedRegion)) then
      if dataControl || !header.all scalarExpr ||
          (flow.dataNames ++ flow.regionLocals ++ flow.aliases).any (fun n => header.any (usesName n ·.raw)) then
        throwErrorAt raw "TritonDist: region requires launch-determined control"
      if separator.isSome || ((raw.find? isSimtSyntax).isSome && flow.ordinaryBarrier) then
        throwErrorAt raw "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
      let enter (f : RegionFlow) : RegionFlow := { f with
        aliases := f.aliases.erase i, dataNames := f.dataNames.erase i, regionLocals := f.regionLocals.erase i
        tidNames := f.tidNames.erase i }
      let (c1, l1, f1) ← forkBlock body (enter flow) Bool.false Bool.true
      let (c2, l2, f2) ← forkBlock body (enter f1) Bool.false Bool.true
      unless c1 == c2 && l1 == l2 && f1.same f2 do
        throwErrorAt raw "TritonDist: region loop requires a loop-invariant region flow"
      cta := cta.push (replaceArms raw #[c1])
      if !l1.isEmpty then lanes := lanes.push (replaceArms raw #[l1])
      let joined := flow.join f1
      -- The index is not a launch value after the loop.
      flow := { joined with dataNames := (i :: joined.dataNames).eraseDups }
      continue
    if hasTidOutsideSimt raw then
      throwErrorAt raw "{unsupportedTidMsg}"
    if flow.regionLocals.any (usesName · raw) then
      throwErrorAt raw "TritonDist: CTA continuation cannot read a lane-local register"
    if (raw.find? isSimtSyntax).isSome || flow.aliases.any (usesName · raw) then
      throwErrorAt raw "TritonDist: unsupported region control or lane-dependent CTA statement"
    let hasNestedBarrier := (raw.find? isCtaBarrier).isSome
    if (separator.isSome || hasNestedBarrier) && flow.visitedRegion then
      throwErrorAt raw "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
    cta := cta.push raw
    flow := { flow with
      dirty := Bool.true, checkedExit := Bool.false
      ordinaryBarrier := flow.ordinaryBarrier || separator.isSome || hasNestedBarrier
      dataNames := (writes raw ++ flow.dataNames).eraseDups }
    separator := none
  if separator.isSome then flow := { flow with ordinaryBarrier := Bool.true }
  if flow.visitedRegion && separator.isSome then
    throwError "TritonDist: CTA-level __syncthreads requires a whole-CTA agent"
  return (cta,lanes,flow)

private def assembleBody (stx : Syntax) (nameRoot : String) (normalized : Array Syntax) (storage : Expr)
    (transform : Expr → TermElabM Expr) : TermElabM Expr := do
  let (rewritten, state) ← (rewriteBlock nameRoot [] normalized).run {}
  let rewritten ← liftMacroM <| SignedIntegers.prepareQuotientUpdates rewritten
  let base ← try
    withoutErrToSorry <| elabTermAndSynthesize
      (← `(triton { $rewritten:tritonStmt* })) (some (mkConst ``ComputeKernel))
  catch e =>
    let msg ← e.toMessageData.toString
    if msg.startsWith "unexpected syntax" && (msg.splitOn nameRoot).length > 1 then
      throwErrorAt stx "unexpected syntax{indentD stx}"
    throw e
  let projected ← whnf (mkApp (mkConst ``ComputeKernel.toAlgorithm?) base)
  unless projected.getAppFn.isConstOf ``Except.ok do
    throwErrorAt stx "TritonDist: base kernel cannot project to algorithm statements{indentExpr projected}"
  let alg ← whnf projected.getAppArgs.back!
  unless alg.getAppFn.isConstOf ``Kernel.mk do
    throwErrorAt stx "TritonDist: expected an expanded algorithm kernel"
  let args := alg.getAppArgs
  let split ← IO.mkRef ({storage := some storage} : SplitState)
  let body ← transform args[2]!
  SignedIntegers.rejectNaturalSub body
  let (_, nodes) ← splitList nameRoot state.cuts split [] body
  let expectedCuts := (state.cuts.toList.map (·.2.id)).mergeSort
  match checkCutCoverage expectedCuts (← split.get).seen.reverse with
  | .ok () => pure ()
  | .error msg => throwErrorAt stx "{msg}"
  -- Base atomics are numbered after the distributed sites.
  let cut := mkApp3 (mkConst ``cutNodes) (mkStrLit nameRoot) (mkNatLit state.nextId) (← nodeList nodes)
  let result := mkApp3 (mkConst ``Body.mk) args[0]! args[1]! (← mkAppM ``Prod.fst #[cut])
  return result

/-- Run composed elaboration with a test transform on the expanded base
statement list. The duplicate-marker regression uses this hook to exercise
the splitter and coverage check. Ordinary elaboration uses the list unchanged. -/
def elaborateBodyWithStatements (transform : Expr → TermElabM Expr) : TermElab := fun stx expected => do
  let `(triton { $stmts:tritonStmt* }) := stx | throwUnsupportedSyntax
  unless hasDistributedSyntax stx do throwUnsupportedSyntax
  unless (← getOptions).getBool checkedExitOption do
    if let some name := spellsCheckedExit stx then throwErrorAt name checkedExitReserved
  unless (← getOptions).getBool reading3MarkerOption do
    if let some name := spellsReading3 stx then throwErrorAt name reading3Reserved
  if let some type := expected then
    let type ← whnf type
    if [``DL.Source, ``Shmem.Source, ``LanguageExtra.Source].any type.isConstOf then
      throwUnsupportedSyntax
  let stmts ← prepareByteRebindings stmts
  let stmts ← SignedIntegers.prepare stmts
  checkPendingCalls stx
  let nameRoot := freshPrefix stx
  let (stmts, _) ← (stmts.mapM (m := StateT Nat TermElabM) fun (stmt : TritonStmt) => do
    return (⟨← expandCas nameRoot stmt.raw⟩ : TritonStmt)).run 0
  let storage ← sourceStorage stmts
  let inferRegions := tritonDist.inferImplicitRegions.get (← getOptions)
  let regions := stmts.filterMap (regionSyntax? ·.raw)
  if regions.size != stmts.size then
    let raw ← liftMacroM <| stmts.mapM fun stmt => Inference.normalizeControlFlow stmt.raw
    let explicit := raw.any fun stmt => (stmt.find? isSimtSyntax).isSome
    let indices := raw.filterMap fun stmt => threadIndexBinding ⟨stmt⟩
    -- Keep the pre-existing pure thread-0 and scalar tid interpretations.
    -- The condition must actually consume a lane outside the elected shape.
    let possibleImplicit := !indices.isEmpty && raw.any fun stmt =>
      (stmt.find? fun node => (branchCondition? node).any fun cond =>
        indices.any fun id => (usesName id cond.raw && (signalBody? id node).isNone)).isSome ||
      (stmt.find? fun node => (pureBinding? node).any fun (_,rhs) =>
        indices.any (usesName · rhs.raw)).isSome
    if explicit || (inferRegions && possibleImplicit) then
      for id in indices do
        if let .error message := checkElectedBarriers id raw (tritonDist.a13Reading3.get (← getOptions)) then
          throwErrorAt stx "{message}"
      let (cta,lanes,flow) ← forkBlock raw
      if flow.visitedRegion then
        -- #974 (#1328 / A13 follow-up): refuse literal non-cooperative W4 barriers in
        -- kernels with SIMT or implicit thread regions at elaboration time, beside #1195;
        -- runtime-flag callers are not hit here and still fail closed in `lowerW4`.
        if let some site := cta.findSome? findLiteralFalseGridBarrier? then
          throwErrorAt site "TritonDist: non-cooperative barrier_on_this_grid requires a whole-CTA agent"
        if inferRegions && cta.any hasTidOutsideSimt then
          throwErrorAt stx "{unsupportedTidMsg}"
        let c ← assembleBody stx nameRoot cta storage transform
        let l ← assembleBody stx nameRoot (trimReplay lanes).1 storage transform
        return ← ensureHasType expected (mkApp3 (mkConst ``Body.forRoles) c l (mkStrLit (nameRoot ++ "role")))
  let normalized : Array Syntax ⊕ Array Syntax ← do
    if regions.size == stmts.size then
      let scalar (field : String) : TritonExpr := ⟨mkNode simtParamKind #[mkAtom field]⟩
      let laneValue := scalar "lane"
      let countValue := scalar "width"
      let mut result := #[]
      for (index, size, inner) in regions do
        let lane ← `(tritonStmt| $index:ident = $laneValue:tritonExpr)
        let count ← `(tritonStmt| $size:ident = $countValue:tritonExpr)
        let inner ← liftMacroM <| inner.mapM (fun stmt => Inference.normalizeControlFlow stmt.raw)
        result := result ++ #[lane.raw, count.raw] ++ inner
      pure (Sum.inr result)
    else
      let raw ← liftMacroM <| stmts.mapM fun stmt => Inference.normalizeControlFlow stmt.raw
      match threadZeroStatements raw with
      | .ok (some marked) =>
        -- Default-deny (#1213, list ec): reject any remaining unhandled `tid()` outside a SIMT region.
        if inferRegions && marked.any hasTidOutsideSimt then
          throwErrorAt stx "{unsupportedTidMsg}"
        pure (Sum.inl marked)
      | .ok none =>
        -- Default-deny (#1213, list ec): under default A14 (`tritonDist.inferImplicitRegions = true`),
        -- only these six explicitly named `tid()` forms pass:
        -- (i) `tid(...)` inside an explicit `with dl.simt_exec_region()`;
        -- (ii) top-level `x = tid(0)` / `x = tid(axis=0)` handled by A14 implicit-region `forkBlock`
        --   (`flow.visitedRegion = true`; nested `threadIndexBinding` is rejected in ordinary branch
        --   arms and loops, and unhandled `tid(...)` is rejected in conditions, pure bindings, and
        --   CTA statements/loops);
        -- (iii) single top-level `x = tid(0)` / `x = tid(axis=0)` handled by `threadZeroStatements`
        --   leaving zero remaining `tid(...)`;
        -- (iv) flat straight-line single top-level scalar `x = tid(0)` / `x = tid(axis=0)`
        --   (`isStraightLineScalarTid`, where `.cta` unconditionally hits `tid(0)` and returns `none`);
        -- (v) `tid(...)` (including a nested `u = tid(0)` binding) inside the arm of an A14-inferred
        --   implicit region (emitted only into the lane program, never the CTA program);
        -- (vi) the pinned disabled-profiler leader `is_leader=(tid(0) == 0)` (`Profiler.create(...,
        --   ENABLE_PROFILING=False)`, validated and erased by `Profiler.lean` before body elaboration).
        if inferRegions && raw.any hasTidOutsideSimt && !isStraightLineScalarTid raw then
          throwErrorAt stx "{unsupportedTidMsg}"
        pure (Sum.inr raw)
      | .error msg =>
        if (stx.find? isSimtSyntax).isSome then
          throwErrorAt stx "TritonDist: a tid(0) == 0 branch in a kernel with a SIMT region requires the region fork (#840)"
        throwErrorAt stx "{msg}"
  let normalized ← match normalized with
    | .inr raw => pure raw
    | .inl marked =>
      -- Decision 5 of #699: a CTA with thread programs takes the fork (#840).
      if (stx.find? isSimtSyntax).isSome then
        throwErrorAt stx "TritonDist: a tid(0) == 0 branch in a kernel with a SIMT region requires the region fork (#840)"
      pure marked
  ensureHasType expected (← assembleBody stx nameRoot normalized storage transform)

@[scoped term_elab VeriTile.Triton.DSL.tritonBlock]
def elaborateBody : TermElab := elaborateBodyWithStatements pure

end VeriTile.Dist.Frontend.TritonDist

namespace VeriTile.Dist.Frontend.TritonDist

open Lean VeriTile.Triton

/-- Explicitly opted-in value parameter for the M7/W3 warp-local calls
(`laneid`, `__shfl_up_sync_i32`, `__shfl_sync_i32`) under decision c1' (#1137).
Keyed by site ID, lane index, and dynamic warp-operation occurrence (`Cursor.warpStep`).
Default `LaunchArgs.warpPremise` is `none`, leaving signed M7 lowering
(`.unspecified => none`) completely unchanged. Every numerical theorem using
this opt-in reading quantifies universally over the oracle. -/
structure WarpPremiseOracle where
  laneId : (site lane step : Nat) → Nat
  shuffle : (kind : LanguageExtra.Shuffle) → (site lane step : Nat) → Int

/-- The launch data and the source readings used to instantiate each agent.
The byte-range resolver supplies the layout for the current block view.
Byte offsets are present only for the explicit NVSHMEM byte-view spelling. -/
structure LaunchArgs where
  agent : Agent
  numRanks : Nat
  symmetric : RegionName → Bool
  waitReading : DL.WaitReading
  order : (site n : Nat) → Equiv.Perm (Fin n)
  wholeCta : Bool
  byteRange : BlockState → Addr → Option Nat → Nat → Option (List Addr) := fun _ _ _ _ => none
  collectiveReady : Shmem.Call → Bool := fun _ => Bool.false
  teamKey : Nat := 0
  threadCount : Nat := 0
  /-- A14 private words, keyed injectively by the full CTA identity. -/
  handoffWords : Option { w : RegionHandoff.Words // w.Separated } := none
  /-- Injective launch/rank key and CTA count for a cooperative grid (A9). -/
  cooperativeGrid : Option (Nat × Nat) := none
  /-- Physical ABI of declared signal addresses (#897). -/
  signalRegion : Addr → Option SignalRegion.Reading := fun _ => none
  /-- The value an inactive lane of a binding atomic returns (#766).
  Like `order`, it is a parameter of the launch, and the theorems quantify
  over it; the default only keeps existing launches unchanged. -/
  inactive : (site lane : Nat) → (dtype : TileDType) → TileCarrier dtype :=
    fun _ _ dtype => BlockState.defaultCarrier dtype
  /-- Opt-in CUDA warp premise value oracle (#1137, decision c1').
  Default `none` preserves signed M7 lowering (`.unspecified => none`) and the
  existing 32-lane warp refusal unchanged. -/
  warpPremise : Option WarpPremiseOracle := none

private def copyKindUsesWarp : Shmem.CopyKind → Bool
  | .get _ => Bool.false
  | .put _ => Bool.false
  | .signalBlock .. => Bool.false
  | .signalWarp .. => Bool.true

private def shmemCallUsesWarp : Shmem.Call → Bool
  | .barrier => Bool.false
  | .fence => Bool.false
  | .quiet => Bool.false
  | .copy kind .. => copyKindUsesWarp kind
  | .signalOp .. => Bool.false
  | .signalWait .. => Bool.false

private def extraCallUsesWarp : LanguageExtra.Call → Bool
  | .tid _ => Bool.false
  | .laneid => Bool.false
  | .shuffle .. => Bool.true
  | .barrier => Bool.false
  | .membar => Bool.false
  | .memory .. => Bool.false
  | .wait .. => Bool.false
  | .ldAcquireSpin .. => Bool.false
  | .compareExchangeSpin .. => Bool.false

private def extraCallUsesWarpEvent : LanguageExtra.Call → Bool
  | .tid _ => Bool.false
  | .laneid => Bool.false
  | .shuffle .. => Bool.false
  | .barrier => Bool.false
  | .membar => Bool.false
  | .memory .. => Bool.false
  | .wait .. => Bool.false
  | .ldAcquireSpin .. => Bool.false
  | .compareExchangeSpin .. => Bool.false

private def dlCallUsesWarp : DL.Call → Bool
  | .rank => Bool.false
  | .numRanks => Bool.false
  | .symmAt .. => Bool.false
  | .wait .. => Bool.false
  | .consumeToken .. => Bool.false
  | .notify .. => Bool.false
  | .simtRegion .. => Bool.false

/-- The source forms whose participants are a warp. Every constructor of `Call`,
`DL.Call`, `Shmem.Call`, `Shmem.CopyKind`, `LanguageExtra.Call` and `Node` is
matched explicitly so adding a new constructor requires classifying it (#889).
Scalar lane IDs do not communicate between lanes. The remaining admitted event
scopes are CTA/GPU/system. -/
private def Call.usesWarp : Call → Bool
  | .dl c => dlCallUsesWarp c
  | .shmem c => shmemCallUsesWarp c
  | .shmemThreadZero c => shmemCallUsesWarp c
  | .extra c => extraCallUsesWarp c
  | .simtParam _ => Bool.false
  | .gridBarrier _ => Bool.false
  -- Role selection writes a local register. Both handoffs access CTA-scoped
  -- words shared by this CTA and its participants, independently of warp width.
  | .selectRole _ => Bool.false
  | .handoff _ => Bool.false

/-- Warp-scoped operations that emit a warp-scoped event (currently only
`putmem_signal_nbi_warp`, whose lowering in `Shmem.lean` requires a `.group`
issuer). Every constructor is matched explicitly (#889). These remain refused
at 32 or more group-zero lanes even under the opt-in CUDA warp premise (#1137). -/
private def Call.usesWarpEvent : Call → Bool
  | .dl c => dlCallUsesWarp c
  | .shmem c => shmemCallUsesWarp c
  | .shmemThreadZero c => shmemCallUsesWarp c
  | .extra c => extraCallUsesWarpEvent c
  | .simtParam _ => Bool.false
  | .gridBarrier _ => Bool.false
  | .selectRole _ => Bool.false
  | .handoff _ => Bool.false

mutual
private def nodeUsesWarp : Node → Bool
  | .code _ => Bool.false
  | .site s => s.call.usesWarp
  | .loop _ _ body => nodesUseWarp body
  | .branch _ yes no => nodesUseWarp yes || nodesUseWarp no
  | .atomic .. => Bool.false

private def nodesUseWarp : List Node → Bool
  | [] => Bool.false
  | node :: rest => nodeUsesWarp node || nodesUseWarp rest
end

mutual
private def nodeUsesWarpEvent : Node → Bool
  | .code _ => Bool.false
  | .site s => s.call.usesWarpEvent
  | .loop _ _ body => nodesUseWarpEvent body
  | .branch _ yes no => nodesUseWarpEvent yes || nodesUseWarpEvent no
  | .atomic .. => Bool.false

private def nodesUseWarpEvent : List Node → Bool
  | [] => Bool.false
  | node :: rest => nodeUsesWarpEvent node || nodesUseWarpEvent rest
end

/-- Check the source body before constructing its group-zero lane roster.
The caller supplies every launched lane, including nonparticipating lanes. -/
def Body.checkedThreadArgs (body : Body) (args : LaunchArgs) (count : Nat) :
    Except String (List LaunchArgs) := do
  unless body.wholeSimt && 0 < count do
    throw "TritonDist: thread projection requires a nonempty whole-kernel SIMT launch"
  let .cta c := args.agent | throw "TritonDist: thread projection requires a CTA issuer"
  match args.warpPremise with
  | none =>
    if 32 ≤ count && nodesUseWarp body.nodes then
      throw "TritonDist: group-zero projection of 32 or more lanes cannot issue a warp-scoped operation"
  | some _ =>
    if 32 ≤ count && nodesUseWarpEvent body.nodes then
      throw "TritonDist: group-zero projection of 32 or more lanes cannot issue a warp-scoped operation"
    if count % 32 != 0 then
      throw "TritonDist: CUDA warp premise requires a lane count divisible by 32"
  return (List.range count).map fun t =>
    { args with agent := .thread c 0 t, wholeCta := Bool.false, threadCount := count }

/-- Existing projection clients use the optional form of the checked roster. -/
def Body.threadArgs (body : Body) (args : LaunchArgs) (count : Nat) : Option (List LaunchArgs) :=
  (body.checkedThreadArgs args count).toOption

/-- The documented atomics admitted at S3 (#696): the add of
`language_extra.atomic_add` and of scoped and base `tl.atomic_add`. Base
`tl.atomic_xchg` and `tl.atomic_cas` (Q4 (a)) and the non-spin `atomic_cas`
(Q5 (a)) are rejected by the composed elaborator. -/
inductive AtomicOp where
  | add {dtype : TileDType} (numeric : NumericDType dtype) (value : TileCarrier dtype)

/-- One lane of upstream `stepStmt (.atomicAdd …)` on the old cell (Q11 (a)):
read it as `readMemValue`, so a cell of another dtype reads as that function
does, add, and write as `writeMemTyped`. -/
def AtomicOp.apply : AtomicOp → MemCell → MemCell
  | .add (dtype := dtype) numeric value, old =>
    let cell : BlockState := { (default : BlockState) with mem := fun _ _ => old }
    (cell.writeMemTyped dtype ⟨""⟩ 0 (numeric.add (cell.readMemValue dtype ⟨""⟩ 0) value)).mem ⟨""⟩ 0

/-- The add of an operand cell at the cell's dtype. The composed front end
reaches it only through `AtomicOp.atElement`. -/
def AtomicOp.ofCell : MemCell → Option AtomicOp
  | ⟨.real, v⟩ => some (.add .real v)
  | ⟨.fp32, v⟩ => some (.add .fp32 v)
  | ⟨.fp16, v⟩ => some (.add .fp16 v)
  | ⟨.bf16, v⟩ => some (.add .bf16 v)
  | ⟨.f8e4, v⟩ => some (.add .f8e4 v)
  | ⟨.f8e5, v⟩ => some (.add .f8e5 v)
  | ⟨.int, v⟩ => some (.add .int v)
  | ⟨.nat, v⟩ => some (.add .nat v)
  | _ => none

private def floatDType? : TileDType → Option FloatDType
  | .real => some .real
  | .fp32 => some .fp32
  | .fp16 => some .fp16
  | .bf16 => some .bf16
  | .f8e4 => some .f8e4
  | .f8e5 => some .f8e5
  | _ => none

/-- An atomic add operand cast to the pointer's element dtype (#766),
as pinned Triton `v3.5.1` casts it (`semantic.py` line 1329). The casts are
those `evalOp` gives (`castNatToInt`, `castIntToNat`, `natToReal`/`intToReal`
and `castFloat`). A float operand of an integer element has no cast, as
`evalOp` has none for `floatToInt`/`floatToNat`. A negative `int` operand of a
`nat` element has none either: `castIntToNat` would clamp it to 0, where Triton
adds it (#791). -/
def castAddend (element : TileDType) (operand : MemCell) : Option MemCell :=
  if operand.1 = element then some operand else
  match operand, element, floatDType? element with
  | ⟨.nat, n⟩, .int, _ => some (.of .int (Int.ofNat n))
  | ⟨.int, i⟩, .nat, _ => if i < 0 then none else some (.of .nat i.toNat)
  | ⟨.nat, n⟩, _, some dst => some ⟨_, dst.ofWithBot (some (n : ℝ))⟩
  | ⟨.int, i⟩, _, some dst => some ⟨_, dst.ofWithBot (some (i : ℝ))⟩
  | ⟨.real, v⟩, _, some dst => some ⟨_, FloatDType.cast .real dst v⟩
  | ⟨.fp32, v⟩, _, some dst => some ⟨_, FloatDType.cast .fp32 dst v⟩
  | ⟨.fp16, v⟩, _, some dst => some ⟨_, FloatDType.cast .fp16 dst v⟩
  | ⟨.bf16, v⟩, _, some dst => some ⟨_, FloatDType.cast .bf16 dst v⟩
  | ⟨.f8e4, v⟩, _, some dst => some ⟨_, FloatDType.cast .f8e4 dst v⟩
  | ⟨.f8e5, v⟩, _, some dst => some ⟨_, FloatDType.cast .f8e5 dst v⟩
  | _, _, _ => none

/-- The add of a `language_extra` or scoped `tl.atomic_add` at the pointer's
element dtype (#766). This **deviates** from upstream
`Stmt.atomicAdd`, which adds at the operand's dtype. The two agree when the
operand already has the element dtype (`AtomicOp.atElement_self`); base
`tl.atomic_add` keeps the upstream reading (Q11 (a)). -/
def AtomicOp.atElement (element : TileDType) (operand : MemCell) : Option AtomicOp :=
  (castAddend element operand).bind AtomicOp.ofCell

/-- Where the element-dtype add and upstream `Stmt.atomicAdd` agree: an operand at the
element dtype is not cast, so the add is at the operand's dtype. -/
theorem AtomicOp.atElement_self (operand : MemCell) :
    AtomicOp.atElement operand.1 operand = AtomicOp.ofCell operand := by
  simp [AtomicOp.atElement, castAddend]

/-- One event with its write payload. The `ldAcquire` case preserves the
source operation across the cursor before conversion to an `Event`. The
`atomic` case is the only source of an update payload; its event is the
update access of its address. -/
inductive SiteEvent where
  | mk (event : Event) (store : Option MemCell)
  | ldAcquire (wait : LanguageExtra.LdAcquireWait)
  | threadZero (cta : Cta) (event : Event)
  | atomic (addr : Addr) (mode : Mode) (op : AtomicOp)

def SiteEvent.event : SiteEvent → Event
  | .mk event _ | .threadZero _ event => event
  | .ldAcquire wait => wait.event
  | .atomic addr mode _ => .access .update addr mode

def SiteEvent.store : SiteEvent → Option MemCell
  | .mk _ store => store
  | .ldAcquire _ | .atomic .. | .threadZero .. => none

/-- A load reads one lane. The last lane commits the typed tile to the
continuation before the subsequent segment runs. -/
structure ReadLane where
  dest : ResultRegister
  lane : Nat
  last : Bool
  counting : Option SignalRegion.Reading := none

structure SiteGroup where
  head : SiteEvent
  tail : List SiteEvent := []
  readLane : Option ReadLane := none

inductive Work where
  | code (body : List Node)
  | iterations (bindings : List Stmt) (body : List Node)
  | emit (group : SiteGroup)
  | finishWait (site : Nat)

structure Cursor where
  work : List Work
  regionRound : Nat := 0
  ctaPhase : Nat := 0
  gridPhase : Nat := 0
  teamPhase : Nat := 0
  waits : List Nat := []
  readLanes : List (Nat × MemCell) := []
  returned : Option (ResultRegister × List (Nat × MemCell)) := none
  invalid : Bool := Bool.false
  wholeSimt : Bool := Bool.false
  /-- Dynamic occurrence counter for opt-in warp-premise calls (`laneid`, shuffles). -/
  warpStep : Nat := 0
  /-- Inside the poll loop of a W4 grid barrier (#800). -/
  gridPoll : Bool := Bool.false
  /-- This agent's earlier unsignalled transfers whose completions bump its `.delivered` counter (target of `quiet`, #1358). -/
  deliveredCount : Nat := 0

def Body.start (body : Body) : Cursor :=
  { work := [.code body.nodes], wholeSimt := body.wholeSimt }

/-- Execute the source program with explicit scalar and constexpr bindings.
The typed register file supplies scalar inputs, and Lean parameters of the
quotation already specialize constexprs. -/
structure Prefix where
  state : BlockState
  code : List Stmt := []

structure CutResult where
  evaluated : Prefix
  next : Option (SiteGroup × Cursor)

private def operandName (src : Syntax) : Option RegName :=
  match src[0].getId with
  | .str .anonymous name => some name
  | _ => none

private def CallSite.operandType (s : CallSite) (src : Syntax) : Option ResultRegister := do
  let name ← operandName src
  s.operandTypes.find? (·.name == name)

private def natReg (state : BlockState) (name : RegName) : Option Nat :=
  (state.regs .nat [] name).map (·.data PUnit.unit)

private def intReg (state : BlockState) (name : RegName) : Option Int :=
  (state.regs .int [] name).map (·.data PUnit.unit)

private def readOperand (state : BlockState) (reg : ResultRegister) (lane : Nat) :
    Option MemCell := do
  let tile ← state.regs reg.dtype reg.shape reg.name
  let index ← if reg.shape.isEmpty then reg.shape.allIndices.head?
    else reg.shape.allIndices[lane]?
  return MemCell.of reg.dtype (tile.data index)

private def scalarNat (v : MemCell) : Option Nat := do
  match v with
  | ⟨.nat, n⟩ => some n
  | ⟨.int, i⟩ => if i < 0 then none else some i.toNat
  | _ => none

private def pointerAddr (a : Agent) (c : MemCell) : Option Addr := do
  let (region, offset) ← c.readAs .ptr
  return ViewName.address a region offset

private def operandValue (state : BlockState) (site : CallSite) (src : Syntax) (lane : Nat) :
    Option MemCell := do
  readOperand state (← site.operandType src) lane

private def operandNat (state : BlockState) (site : CallSite) (src : Syntax) : Option Nat := do
  let reg ← site.operandType src
  guard reg.shape.isEmpty
  scalarNat (← readOperand state reg 0)

private def nvSignalOperand (state : BlockState) (site : CallSite) (src : Syntax) : Option Nat := do
  let reg ← site.operandType src
  guard reg.shape.isEmpty
  let v ← readOperand state reg 0
  let i : Int ← match v with
    | ⟨.int, i⟩ => some i
    | ⟨.nat, n⟩ => some (Int.ofNat n)
    | _ => none
  return (← SignalRegion.nvOperand i).toNat

private def operandAddress (state : BlockState) (site : CallSite) (args : LaunchArgs)
    (src : Syntax) (lane : Nat) : Option Addr := do
  let addr ← pointerAddr args.agent (← operandValue state site src lane)
  guard (AccessibleAt args.symmetric args.agent addr)
  return addr

private def scalarAddress (state : BlockState) (site : CallSite) (args : LaunchArgs)
    (src : Syntax) : Option Addr := do
  guard (← site.operandType src).shape.isEmpty
  operandAddress state site args src 0

private def bytesAt (state : BlockState) (site : CallSite) (args : LaunchArgs)
    (src : Syntax) (count : Nat) : Option (List Addr) := do
  if src.isOfKind ``shmemByteView then
    match (⟨src⟩ : TSyntax `shmemPtr) with
    | `(shmemPtr| tl.cast($ptr:tritonExpr, tl.pointer_type(tl.int8))) =>
      args.byteRange state (← scalarAddress state site args ptr) (some 0) count
    | `(shmemPtr| tl.cast($ptr:tritonExpr, tl.pointer_type(tl.int8)) + $off:tritonExpr) =>
      args.byteRange state (← scalarAddress state site args ptr)
        (some (← operandNat state site off)) count
    | _ => none
  else args.byteRange state (← scalarAddress state site args src) none count

private def singleton (e : Event) : Work := .emit { head := .mk e none }

private def scalarResult (site : CallSite) (n : Nat) : Option Stmt := do
  let dest ← site.dest
  guard (dest.dtype = .nat ∧ dest.shape = [])
  return .assign .nat [] dest.name (.constNat n)

private def intOrNatResult (site : CallSite) (v : Int) : Option Stmt := do
  let dest ← site.dest
  guard (dest.shape = [])
  match dest.dtype with
  | .int => return .assign .int [] dest.name (.constInt v)
  | .nat =>
    if v < 0 then none
    else return .assign .nat [] dest.name (.constNat v.toNat)
  | _ => none

private def copyResult (site : CallSite) (src : Syntax) : Option Stmt := do
  let dest ← site.dest
  let reg ← site.operandType src
  guard (dest.dtype = reg.dtype ∧ dest.shape = reg.shape)
  return .assign reg.dtype reg.shape dest.name (.ref reg.dtype reg.shape reg.name)

private def pointerResult (args : LaunchArgs) (site : CallSite) (addr : Addr) : Option Stmt := do
  let dest ← site.dest
  guard (dest.dtype = .ptr ∧ dest.shape = [] ∧ AccessibleAt args.symmetric args.agent addr)
  let region := ViewName.ofSpace args.agent addr.space addr.region
  return .assign .ptr [] dest.name (.ptrAdd .nil (.ptrBase region) (.constNat addr.offset))

private def writeCode (stmt : Stmt) : Work := .code [.code [stmt]]

private def reordered (args : LaunchArgs) (site : Nat) (n : Nat) : List (Fin n) :=
  (List.finRange n).map (args.order site n)

private def lowerDL (args : LaunchArgs) (pc : Cursor) (state : BlockState)
    (site : CallSite) (call : DL.Call) : Option (Cursor × List Work) := do
  let ctx : DL.CallContext := {
    agent := args.agent, numRanks := args.numRanks, blockSize := 0
    symmetric := args.symmetric, evalAddr := scalarAddress state site args
    evalNat := operandNat state site, signalRegion := fun p => (site.checkedReading args.signalRegion p).join }
  match ← call.lower ctx with
  | .scalar n => return (pc, [writeCode (← scalarResult site n)])
  | .address p => return (pc, [writeCode (← pointerResult args site p)])
  | .event e => return (pc, [singleton e])
  | .wait req =>
    let bind ← scalarResult site site.id
    let waits := (reordered args site.id req.count).map fun i =>
      singleton (req.event args.waitReading i)
    return (pc, waits ++ [.finishWait site.id, writeCode bind])
  | .afterWait src _ =>
    guard (site.waitSource.any pc.waits.contains)
    return (pc, [writeCode (← copyResult site src)])
  | .simt .. => none

private def shmemEventWork (resolveBytes : Syntax → Nat → Option (List Addr))
    (site : CallSite) (call : Shmem.Call) (e : Event) : Option Work := do
  let some dest := site.dest | return singleton e
  let .wait (.word p) _ n _ := e | none
  guard (dest.dtype = .nat ∧ dest.shape = [] ∧ n < 2^64)
  let .signalWait source _ _ := call | none
  guard (resolveBytes source 8 == some [p])
  return .emit { head := .mk e none, readLane := some ⟨dest, 0, Bool.true, none⟩ }

private def Cursor.recordTransfer (pc : Cursor) (agent : Agent) (t : Transfer) : Cursor :=
  match t.completion with
  | some ⟨.delivered a, .add, n, _⟩ =>
    if a = agent then { pc with deliveredCount := pc.deliveredCount + n } else pc
  | _ => pc

@[simp] private theorem Cursor.recordTransfer_returned (pc : Cursor) (agent : Agent) (t : Transfer) :
    (pc.recordTransfer agent t).returned = pc.returned := by
  unfold Cursor.recordTransfer
  split <;> (try split) <;> rfl

@[simp] private theorem Cursor.recordTransfer_work (pc : Cursor) (agent : Agent) (t : Transfer) :
    (pc.recordTransfer agent t).work = pc.work := by
  unfold Cursor.recordTransfer
  split <;> (try split) <;> rfl

private def lowerShmem (args : LaunchArgs) (pc : Cursor) (state : BlockState)
    (site : CallSite) (call : Shmem.Call) : Option (Cursor × List Work) := do
  let phase := pc.teamPhase + 1
  let ctx : Shmem.Context := {
    issuer := args.agent, peCount := args.numRanks, symmetric := args.symmetric
    evalNat := operandNat state site, evalSignalValue := some (nvSignalOperand state site), signalRegion := fun p => (site.checkedReading args.signalRegion p).join
    evalByteRange := bytesAt state site args
    evalSignalWord := scalarAddress state site args, collectiveReady := args.collectiveReady
    teamRound := some ⟨args.teamKey, phase⟩, deliveredTarget := pc.deliveredCount }
  match ← call.lower ctx with
  | .event e => return (pc, [← shmemEventWork (bytesAt state site args) site call e])
  | .transfer t =>
    -- Blocking-get completion is a scheduler delivery, not an agent emission
    -- in the current S4 interface. Keep that path unprojected.
    guard (!t.completesInCall)
    return (pc.recordTransfer args.agent t.transfer, [singleton (.initiate t.transfer)])
  | .barrier b => return ({ pc with teamPhase := phase }, b.events.map singleton)

private def isIntElement : TileDType → Bool
  | .nat | .int => Bool.true
  | _ => Bool.false

private def projectAccess (args : LaunchArgs) (site : CallSite) (last : Bool)
    (access : LanguageExtra.AccessPlan MemCell) : Option Work := do
  let reading ← site.checkedReading args.signalRegion access.addr
  match access.op with
  | .load => do
    let dest ← site.dest
    if let some r := reading then
      match r with
      | .nvshmem _ => none
      | .int32 | .int64 => guard (dest.dtype = .int)
    return .emit { head := .mk (.access .load access.addr access.mode) none
                   readLane := some ⟨dest, access.lane, last, reading⟩ }
  | .store value => do
    let value : MemCell ← match reading with
      | none => pure value
      | some (.nvshmem _) => none
      | some r => (r.fromStorage "typed flag store" value).toOption.map (MemCell.of .nat)
    some (.emit { head := .mk (.access .store access.addr access.mode) (some value) })
  -- The binding form returns the old value of each lane to the continuation.
  | .add value => do
    let element ← site.element
    -- E-TD19 (#793): pinned Triton-distributed `language_extra.atomic_add` asserts an integer element.
    if site.intElementOnly then
      guard (isIntElement element)
    let op : AtomicOp ← match reading with
      | none => AtomicOp.atElement element value
      | some (.nvshmem _) => none
      | some r => do
        guard (element = .int)
        let n ← (r.fromStorage "typed flag add" value).toOption
        pure (.add .nat n)
    return .emit { head := .atomic access.addr access.mode op
                   readLane := site.dest.map fun dest => ⟨dest, access.lane, last, reading⟩ }
  -- Q5 (a) of #696: the composed elaborator rejects the non-spin form.
  | .compareExchange .. => none

/-- Explicit side condition for a masked binding atomic (#792, option (b)):
at least one lane of the mask is active. With no active lane no event is
emitted to commit the result tile, so the projection fails closed (`none`). -/
def HasActiveLane (mask : List Bool) : Prop :=
  ∃ i : Nat, mask[i]? = some Bool.true

/-- A binding memory access (`site.dest.isSome`) requires at least one active
access lane (#792). Non-binding accesses may have zero active lanes. -/
def bindingHasActiveLane {α : Type} (dest : Option ResultRegister) (accesses : List α) : Bool :=
  dest.isNone || !accesses.isEmpty

/-- Natural-number model of the lane mask at `allgather_group_gemm.py:150–152, 160–161`:
`for n in range(pid, num_blocks, 1):` with `num_blocks = tl.cdiv(M, BLOCK_SIZE)` (line 106),
`off = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`, `mask = off < M`.
Here `blockSize` is `BLOCK_SIZE` and `n` is the loop index. Because the model is over `Nat`,
it leaves out int32 wraparound of `n * BLOCK_SIZE + lane`. -/
def blockRangeMask (M blockSize n : Nat) : List Bool :=
  (List.range blockSize).map fun lane => decide (n * blockSize + lane < M)

/-- Pinned use (`allgather_group_gemm.py:106, 150–152, 160–161`, #792): whenever
`blockSize > 0` and `n < cdiv M blockSize` (discharged by `for n in range(pid, num_blocks, 1)`
with `num_blocks = tl.cdiv(M, BLOCK_SIZE)`, which also forces `M > 0`), lane 0 of
`blockRangeMask M blockSize n` is active (over `Nat`, leaving out int32 wraparound). -/
theorem blockRangeMask_lane0_active {M blockSize n : Nat}
    (hB : 0 < blockSize) (hn : n < VeriTile.Triton.cdiv M blockSize) :
    (blockRangeMask M blockSize n)[0]? = some Bool.true := by
  have hdiv : (n + 1) * blockSize ≤ M + blockSize - 1 := by
    have hle : n + 1 ≤ (M + blockSize - 1) / blockSize := hn
    exact (Nat.le_div_iff_mul_le hB).mp hle
  have hlt : n * blockSize < M := by
    have : n * blockSize + blockSize = (n + 1) * blockSize := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  simp [blockRangeMask, hB, hlt]

/-- Pinned use (`allgather_group_gemm.py:106, 150–152, 160–161`, #792) satisfies `HasActiveLane`. -/
theorem blockRangeMask_hasActiveLane {M blockSize n : Nat}
    (hB : 0 < blockSize) (hn : n < VeriTile.Triton.cdiv M blockSize) :
    HasActiveLane (blockRangeMask M blockSize n) :=
  ⟨0, blockRangeMask_lane0_active hB hn⟩

/-- `HasActiveLane` holds iff filtering the mask's active lane indices is non-empty. -/
theorem hasActiveLane_iff_activeLanes_nonempty (mask : List Bool) :
    HasActiveLane mask ↔
      !(mask.zipIdx.filterMap fun (enabled, i) => if enabled then some i else none).isEmpty := by
  rw [Bool.not_eq_true', List.isEmpty_eq_false_iff]
  constructor
  · rintro ⟨i, hi⟩
    have hlt : i < mask.length := by
      by_contra h
      simp [List.getElem?_eq_none (Nat.le_of_not_lt h)] at hi
    have hmem : (Bool.true, i) ∈ mask.zipIdx := by
      rw [List.mem_iff_getElem?]
      refine ⟨i, ?_⟩
      simp [List.getElem?_zipIdx, hi]
    intro hempty
    have hne : i ∈ mask.zipIdx.filterMap (fun (enabled, i) => if enabled then some i else none) := by
      rw [List.mem_filterMap]
      exact ⟨(Bool.true, i), hmem, rfl⟩
    simp [hempty] at hne
  · intro hne
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ hne
    rw [List.mem_filterMap] at hx
    obtain ⟨⟨enabled, i⟩, hmem, hsome⟩ := hx
    cases enabled
    · simp at hsome
    · rw [List.mem_iff_getElem?] at hmem
      obtain ⟨j, hj⟩ := hmem
      simp only [List.getElem?_zipIdx] at hj
      cases hget : mask[j]? with
      | none => simp [hget] at hj
      | some b =>
        simp [hget] at hj
        exact ⟨j, by simpa [hj.1] using hget⟩

private theorem mapM_option_length {α β : Type} {f : α → Option β} {xs : List α} {ys : List β}
    (h : xs.mapM f = some ys) : ys.length = xs.length := by
  induction xs generalizing ys with
  | nil => simp at h; subst h; rfl
  | cons x xs ih =>
    rw [List.mapM_cons] at h
    obtain ⟨y, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨ys', hys', h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    simp [ih hys']

/-- Link between `LanguageExtra.Call.lower` and `HasActiveLane` (#792, C2(a)):
for a masked memory call lowered to `.accesses plans`, `plans` is non-empty
iff the evaluated mask has an active lane. -/
theorem lower_memory_nonempty_iff_hasActiveLane
    {ctx : LanguageExtra.Context MemCell} {ptr maskSrc : Syntax} {mode : Mode}
    {op : LanguageExtra.MemoryOp Syntax} {mask : List Bool}
    {plans : List (LanguageExtra.AccessPlan MemCell)}
    (hmask : ctx.evalMask maskSrc = some mask)
    (hlower : (LanguageExtra.Call.memory ptr (some maskSrc) mode op).lower ctx =
      some (.accesses plans)) :
    plans ≠ [] ↔ HasActiveLane mask := by
  unfold LanguageExtra.Call.lower at hlower
  dsimp only at hlower
  obtain ⟨count, _, hlower⟩ := Option.bind_eq_some_iff.mp hlower
  rw [hmask] at hlower
  obtain ⟨active, hactive, hlower⟩ := Option.bind_eq_some_iff.mp hlower
  cases hactive
  obtain ⟨_, _, hlower⟩ := Option.bind_eq_some_iff.mp hlower
  obtain ⟨plans', hmap, hret⟩ := Option.bind_eq_some_iff.mp hlower
  cases hret
  have hlen : plans.length =
      (mask.zipIdx.filterMap fun (enabled, i) => if enabled then some i else none).length :=
    mapM_option_length hmap
  rw [hasActiveLane_iff_activeLanes_nonempty, Bool.not_eq_true', List.isEmpty_eq_false_iff,
      ne_eq, ← List.length_eq_zero_iff, hlen, List.length_eq_zero_iff]

/-- The `bindingHasActiveLane` guard checked by `lowerExtra` on a masked binding
access holds iff the evaluated mask satisfies `HasActiveLane` (#792, C2(a)). -/
theorem lower_memory_bindingHasActiveLane_iff
    {ctx : LanguageExtra.Context MemCell} {ptr maskSrc : Syntax} {mode : Mode}
    {op : LanguageExtra.MemoryOp Syntax} {mask : List Bool}
    {plans : List (LanguageExtra.AccessPlan MemCell)} (dest : ResultRegister)
    (hmask : ctx.evalMask maskSrc = some mask)
    (hlower : (LanguageExtra.Call.memory ptr (some maskSrc) mode op).lower ctx =
      some (.accesses plans)) :
    bindingHasActiveLane (some dest) plans = Bool.true ↔ HasActiveLane mask := by
  simp only [bindingHasActiveLane, Option.isNone_some, Bool.false_or, Bool.not_eq_true',
    List.isEmpty_eq_false_iff]
  exact lower_memory_nonempty_iff_hasActiveLane hmask hlower

#print axioms blockRangeMask_lane0_active
#print axioms blockRangeMask_hasActiveLane
#print axioms hasActiveLane_iff_activeLanes_nonempty
#print axioms lower_memory_nonempty_iff_hasActiveLane
#print axioms lower_memory_bindingHasActiveLane_iff

/-- #766, #792: a mask-inactive lane of a binding access returns
`args.inactive` at its site and lane, so the last active lane commits the
whole tile. With no active lane no event is emitted, and `lowerExtra` fails
closed (`none`) under the explicit `HasActiveLane` / `bindingHasActiveLane`
side condition (#792, option (b)). -/
private def seedInactive (args : LaunchArgs) (site : CallSite)
    (accesses : List (LanguageExtra.AccessPlan MemCell)) (pc : Cursor) : Cursor :=
  match site.dest, accesses with
  | some dest, _ :: _ =>
    let active := accesses.map (·.lane)
    let inactive := (List.range dest.shape.product).filter (!active.contains ·)
    { pc with readLanes := inactive.map (fun lane =>
        (lane, ⟨dest.dtype, args.inactive site.id lane dest.dtype⟩)) ++ pc.readLanes }
  | _, _ => pc

/-- `tid(0)` of a thread agent is its lane `t`: every lane is named
`.thread c 0 t` (#699, tier-A decision 6). `tid(1)` and `tid(2)` stay unprojected. -/
private def threadCoord (agent : Agent) : LanguageExtra.Axis → Option Nat
  | .x => match agent with
    | .thread _ _ t => some t
    | _ => none
  | _ => none

/-- Opt-in lowering of M7/W3 `.unspecified` calls (`laneid`, `__shfl_up_sync_i32`,
`__shfl_sync_i32`) under decision c1' (#1137). Returns `none` whenever
`args.warpPremise = none` (preserving signed M7), for non-group-zero or
non-thread agents, or when the lane count is not a positive multiple of 32.
Emits no event and reads no memory cell. -/
private def lowerWarpPremise (args : LaunchArgs) (pc : Cursor) (site : CallSite)
    (call : LanguageExtra.Call) : Option (Cursor × List Work) := do
  let oracle ← args.warpPremise
  let .thread _ 0 t := args.agent | none
  guard (0 < args.threadCount && args.threadCount % 32 == 0 && t < args.threadCount)
  let value ← match call with
    | .laneid => some (Int.ofNat (oracle.laneId site.id t pc.warpStep))
    | .shuffle kind _ _ _ => some (oracle.shuffle kind site.id t pc.warpStep)
    | _ => none
  let stmt ← intOrNatResult site value
  return ({ pc with warpStep := pc.warpStep + 1 }, [writeCode stmt])

private def lowerExtra (args : LaunchArgs) (pc : Cursor) (state : BlockState)
    (site : CallSite) (call : LanguageExtra.Call) : Option (Cursor × List Work) := do
  if let (.barrier, .cta c) := (call, args.agent) then
    guard args.wholeCta
    let phase := pc.ctaPhase + 1
    let plan : LanguageExtra.Barrier := ⟨c, ⟨phase, 1⟩⟩
    return ({ pc with ctaPhase := phase }, plan.events.map singleton)
  else
    let phase := pc.ctaPhase + 1
    let ctx : LanguageExtra.Context MemCell := {
      agent := args.agent, symmetric := args.symmetric
      laneCount := fun src => (site.operandType src).map (·.shape.allIndices.length)
      evalAddr := operandAddress state site args, evalValue := operandValue state site
      evalMask := fun src => do
        let r ← site.operandType src
        let t ← state.regs .bool r.shape r.name
        return r.shape.allIndices.map t.data
      evalWordValue := operandNat state site, threadCoord := threadCoord args.agent
      signalRegion := fun p => (site.checkedReading args.signalRegion p).join
      round := if pc.wholeSimt then some ⟨phase, args.threadCount⟩ else none }
    if let .ldAcquireSpin ptr threshold cmp := call then
      let wait ← LanguageExtra.lowerLdAcquireSpin ctx ptr threshold cmp
      return (pc, [.emit { head := .ldAcquire wait }])
    match ← call.lower ctx with
    | .scalar n => return (pc, [writeCode (← scalarResult site n)])
    | .unspecified => lowerWarpPremise args pc site call
    | .barrier plan => return ({ pc with ctaPhase := phase }, plan.events.map singleton)
    | .step [] => return (pc, [])
    | .step (e :: es) =>
      return (pc, [.emit { head := .mk e none, tail := es.map (fun event => .mk event none) }])
    | .accesses accesses =>
      -- #792 (option (b)): a binding masked access requires at least one active lane.
      guard (bindingHasActiveLane site.dest accesses)
      let array := accesses.toArray
      let order := reordered args site.id array.size
      let work ← order.zipIdx.mapM fun (i, pos) =>
        projectAccess args site (pos + 1 == array.size) array[i]
      return (seedInactive args site accesses pc, work)

/-- Base `tl.atomic_add` has no `sem` or `scope` (M5). Its documented
defaults are `acq_rel` and `gpu` (E-TR1, `PrimitiveSources.md` §4.5), read
through A1(d) (decision Q10 (a) of #82). -/
def baseAtomicMode : Mode := .atomic .gpu .acqRel

/-- One update per active lane of a base `Stmt.atomicAdd`, in the order of
the order parameter. Operands, addresses and the mask are evaluated once on
the view after the preceding code, as upstream `stepStmt` does. Block-pointer
atomics have no projection. -/
noncomputable def atomicActive (state : BlockState) {dtype : TileDType} {shape : TileShape} :
    MaskOpt dtype shape → Option (TileIndex shape → Bool)
  | .none => some fun _ => Bool.true
  | .mask m | .maskOther m _ => (evalOp m state).map fun masks => masks.data

noncomputable def atomicCell (state : BlockState) {dtype : TileDType} {shape : TileShape} :
    MemAccess dtype shape → Option (TileIndex shape → RegionName × Nat)
  | .region region offset => (evalOp offset state).map fun offsets i =>
    (Region.cast region, offsets.data i)
  | .ptr ptr => (evalOp ptr state).map fun ptrs => ptrs.data
  | .blockPtr .. => none

noncomputable def atomicLanes (args : LaunchArgs) (site : Nat) {dtype : TileDType} (numeric : NumericDType dtype)
    (shape : TileShape) (mem : MemAccess dtype shape) (value : Op dtype shape)
    (mask : MaskOpt dtype shape) (state : BlockState) : Option (List SiteEvent) := do
  let values ← evalOp value state
  let active ← atomicActive state mask
  let cell ← atomicCell state mem
  let lanes := (TileShape.allIndices shape).filter active
  (reordered args site lanes.length).mapM fun i => do
    let lane := lanes[i]
    let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
    guard (AccessibleAt args.symmetric args.agent addr)
    return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))

/-- `AtomicOp.apply` on a cell of a block state is one lane of upstream
`stepStmt (.atomicAdd …)` at that cell (Q11 (a)). -/
theorem AtomicOp.apply_add {dtype : TileDType} (numeric : NumericDType dtype)
    (value : TileCarrier dtype) (s : BlockState) (region : RegionName) (offset : Nat) :
    (AtomicOp.add numeric value).apply (s.mem region offset) =
      (s.writeMemTyped dtype region offset
        (numeric.add (s.readMemValue dtype region offset) value)).mem region offset := by
  cases numeric <;> simp [AtomicOp.apply, BlockState.writeMemTyped, BlockState.writeMemAs,
    BlockState.readMemValue, BlockState.readMemAs, BlockState.readMemTyped]

/-- A scalar base atomic with no mask has one lane. Its single update targets
the cell that upstream `stepStmt` writes, with the evaluated operand. -/
theorem atomicLanes_scalar {args : LaunchArgs} {site : Nat} {dtype : TileDType}
    {numeric : NumericDType dtype} {mem : MemAccess dtype []} {value : Op dtype []}
    {state : BlockState} {lanes : List SiteEvent}
    (h : atomicLanes args site numeric [] mem value .none state = some lanes) :
    ∃ region offset v, evalOp value state = some v ∧
      lanes = [.atomic (ViewName.address args.agent region offset) baseAtomicMode
        (.add numeric (v.data PUnit.unit))] ∧
      stepStmt (.atomicAdd numeric [] mem value .none) state =
        some (state.writeMemTyped dtype region offset
          (numeric.add (state.readMemValue dtype region offset) (v.data PUnit.unit))) := by
  have hone : ∀ i : Fin 1, i = 0 := fun i => Subsingleton.elim _ _
  cases mem with
  | blockPtr ptr check => simp [atomicLanes, atomicCell] at h
  | region region offset =>
    cases hv : evalOp value state with
    | none => simp [atomicLanes, hv] at h
    | some v =>
      cases ho : evalOp offset state with
      | none => simp [atomicLanes, atomicActive, atomicCell, hv, ho] at h
      | some o =>
        by_cases hacc : AccessibleAt args.symmetric args.agent
            (ViewName.address args.agent (Region.cast region) (o.data PUnit.unit))
        · simp [atomicLanes, atomicActive, atomicCell, hv, ho, reordered, hone, hacc, List.filter, List.finRange_succ,
            List.finRange_zero] at h
          subst h
          refine ⟨Region.cast region, o.data PUnit.unit, v, rfl, rfl, ?_⟩
          rw [stepStmt]
          simp [hv, ho]
        · simp [atomicLanes, atomicActive, atomicCell, hv, ho, reordered, hone, hacc, List.filter, List.finRange_succ,
            List.finRange_zero] at h
  | ptr ptr =>
    cases hv : evalOp value state with
    | none => simp [atomicLanes, hv] at h
    | some v =>
      cases hp : evalOp ptr state with
      | none => simp [atomicLanes, atomicActive, atomicCell, hv, hp] at h
      | some q =>
        by_cases hacc : AccessibleAt args.symmetric args.agent
            (ViewName.address args.agent (q.data PUnit.unit).1 (q.data PUnit.unit).2)
        · simp [atomicLanes, atomicActive, atomicCell, hv, hp, reordered, hone, hacc, List.filter, List.finRange_succ,
            List.finRange_zero] at h
          subst h
          refine ⟨(q.data PUnit.unit).1, (q.data PUnit.unit).2, v, rfl, rfl, ?_⟩
          rw [stepStmt]
          simp [hv, hp]
        · simp [atomicLanes, atomicActive, atomicCell, hv, hp, reordered, hone, hacc, List.filter, List.finRange_succ,
            List.finRange_zero] at h

private theorem mapM_identity_order {α β : Type} (l : List α) (f : α → Option β) :
    ((List.finRange l.length).map ⇑(1 : Equiv.Perm (Fin l.length))).mapM (fun i => f l[i]) =
      l.mapM f := by
  have h := List.mapM_map (f := fun i : Fin l.length => l[i.1]) (g := f) (l := List.finRange l.length)
  rw [List.map_getElem_finRange] at h
  rw [Equiv.Perm.coe_one, List.map_id, h]
  rfl

/-- Under the identity order at `site`, the updates of a base atomic are
its active lanes in upstream index order (#46). -/
theorem atomicLanes_identity {args : LaunchArgs} {site : Nat}
    (horder : ∀ n, args.order site n = 1) {dtype : TileDType} (numeric : NumericDType dtype)
    (shape : TileShape) (mem : MemAccess dtype shape) (value : Op dtype shape)
    (mask : MaskOpt dtype shape) (state : BlockState) :
    atomicLanes args site numeric shape mem value mask state = (do
      let values ← evalOp value state
      let active ← atomicActive state mask
      let cell ← atomicCell state mem
      ((TileShape.allIndices shape).filter active).mapM fun lane => do
        let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
        guard (AccessibleAt args.symmetric args.agent addr)
        return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))) := by
  simp only [atomicLanes, reordered, horder]
  exact congrArg _ <| funext fun values => congrArg _ <| funext fun active =>
    congrArg _ <| funext fun cell =>
      mapM_identity_order ((TileShape.allIndices shape).filter active) fun lane => do
        let addr := ViewName.address args.agent (cell lane).1 (cell lane).2
        guard (AccessibleAt args.symmetric args.agent addr)
        return SiteEvent.atomic addr baseAtomicMode (.add numeric (values.data lane))

/-- The upstream operands of a lifted atomic: its registers. -/
def AtomicAddress.access {dtype : TileDType} (shape : TileShape) : AtomicAddress dtype → MemAccess dtype shape
  | .region r offset => .region r (.ref .nat shape offset)
  | .ptr p => .ptr (.ref .ptr shape p)

def liftedMask {dtype : TileDType} (shape : TileShape) : Option RegName → MaskOpt dtype shape
  | none => .none
  | some mask => .mask (.ref .bool shape mask)

/-- The updates of a lifted atomic node: `atomicLanes` on its registers. -/
noncomputable def liftedLanes (args : LaunchArgs) (site : Nat) {dtype : TileDType}
    (numeric : NumericDType dtype) (shape : TileShape) (address : AtomicAddress dtype)
    (value : RegName) (mask : Option RegName) (state : BlockState) : Option (List SiteEvent) :=
  atomicLanes args site numeric shape (address.access shape) (.ref dtype shape value)
    (liftedMask shape mask) state

/-- A lifted atomic reads only registers (#755): two states with the same
register file give the same updates. -/
theorem liftedLanes_regs {args : LaunchArgs} {site : Nat} {dtype : TileDType}
    {numeric : NumericDType dtype} {shape : TileShape} (address : AtomicAddress dtype)
    (value : RegName) (mask : Option RegName) {s t : BlockState} (h : s.regs = t.regs) :
    liftedLanes args site numeric shape address value mask s =
      liftedLanes args site numeric shape address value mask t := by
  cases address <;> cases mask <;>
    simp only [liftedLanes, atomicLanes, atomicActive, atomicCell, AtomicAddress.access, liftedMask, evalOp_ref, h]

#print axioms AtomicOp.apply_add
#print axioms AtomicOp.atElement_self
#print axioms atomicLanes_scalar
#print axioms atomicLanes_identity
#print axioms liftedLanes_regs

/-- A marker's owner is the program that actually issues it. No CTA program
can issue a lane marker, and only launched group-zero threads can participate. -/
private def sourceMarker (a : Agent) (whole entry : Bool) (threads : Nat) :
    Option { x : Cta × RegionHandoff.Marker // x.2.actor x.1 = a } :=
  match a with
  | .cta c => if whole then some ⟨(c,if entry then .ctaEntry else .ctaExit),
      by cases entry <;> rfl⟩ else none
  | .thread c 0 t => if !whole && t < threads then
      some ⟨(c,if entry then .threadEntry t else .threadExit t), by cases entry <;> rfl⟩ else none
  | _ => none

/-- The event supplied to a real A14 cut in the source cursor. -/
def LaunchArgs.regionEvent (args : LaunchArgs) (entry : Bool) (round : Nat) : Option Event :=
  match args.handoffWords with
  | none => none
  | some ⟨w,_⟩ =>
    if 0 < round && 0 < args.threadCount then
      (sourceMarker args.agent args.wholeCta entry args.threadCount).map fun marker =>
        marker.val.2.event w marker.val.1 round args.threadCount
    else none

/-- Any pair of accesses through the same launch's projected handoff words
has both actual issuing agents in one CTA, even for different pids on a rank. -/
theorem regionEvent_sameCta {w : RegionHandoff.Words} {sep : w.Separated}
    {a b : LaunchArgs} (wa : a.handoffWords = some ⟨w,sep⟩) (wb : b.handoffWords = some ⟨w,sep⟩)
    {left right k k' e e' first last p m m'}
    (ea : a.regionEvent left k = some e) (eb : b.regionEvent right k' = some e')
    (accessA : (first,p,m) ∈ e.accesses) (accessB : (last,p,m') ∈ e'.accesses) :
    ∃ c, a.agent.within (.cta c) ∧ b.agent.within (.cta c) := by
  simp only [LaunchArgs.regionEvent,wa,wb] at ea eb
  split at ea <;> try contradiction
  split at eb <;> try contradiction
  obtain ⟨ma, _, rfl⟩ := Option.map_eq_some_iff.mp ea
  obtain ⟨mb, _, rfl⟩ := Option.map_eq_some_iff.mp eb
  obtain ⟨_, ac, bc⟩ := RegionHandoff.sameCta_of_shared_access sep accessA accessB
  exact ⟨ma.val.1, by simpa only [ma.property] using ac, by simpa only [mb.property] using bc⟩

/-! ### W4: the non-cooperative grid barrier (#800)

Outside a cooperative launch, `barrier_on_this_grid(ptr, False)` calls
`unsafe_barrier_on_this_grid(ptr)` (nvidia `common_ops.py` L138–L142 at TD
`7908e4ea`), and W4 gives the call the meaning of that body (L61–L85):
1. `__syncthreads()` (L65);
2. the CTA master adds `nb` to the `uint32` word with
   `atomic_add(scope="gpu", semantic="release")` (L76, A1(b)) and keeps the
   old value; `nb` is `0x80000000 − (expected − 1)` on the GPU master and `1`
   elsewhere, with `expected` the product of `tl.num_programs` (L66–L75);
3. the master reads the word with `ld_acquire` (W1: a plain load) until bit
   31 of `old ^ current` is set (L80–L83);
4. `__syncthreads()` (L85).
Under A13 the whole CTA is one agent, so the CTA issues the master's update
and loads; the update stays an `AtomicOp` site event of the CTA (#696). The
word holds `nat` cells: bit 31 of a sum depends only on its value modulo
`2^32`, so the poll agrees with the `uint32` reading. Each poll iteration
emits one load; the site re-enters itself as cursor work. -/

private def w4Old (site : CallSite) : ResultRegister := ⟨s!"w4#old{site.id}", .nat, []⟩
private def w4Cur (site : CallSite) : ResultRegister := ⟨s!"w4#cur{site.id}", .nat, []⟩

/-- `0x80000000`, the bit the poll compares (L82). -/
def w4HighBit : Nat := 2 ^ 31

/-- The master's addend (L66–L75). The GPU master has every program id zero. -/
def w4Addend (pids numPids : Nat → Nat) : Option Nat := do
  let expected := numPids 0 * numPids 1 * numPids 2
  guard (0 < expected && expected ≤ w4HighBit)
  return if pids 0 + pids 1 + pids 2 = 0 then w4HighBit - (expected - 1) else 1

/-- L82: the master keeps polling while bit 31 of `old ^ current` is clear. -/
def w4Polling (old current : Nat) : Bool := (old ^^^ current) &&& w4HighBit == 0

/-- The scalar barrier word. A word with a declared signal-storage reading is
refused: the update is a `nat` add, not a typed flag update. -/
private def w4Word (args : LaunchArgs) (state : BlockState) (site : CallSite) : Option Addr := do
  let reg ← site.operandTypes.find? (·.dtype == .ptr)
  guard reg.shape.isEmpty
  let addr ← pointerAddr args.agent (← readOperand state reg 0)
  guard (AccessibleAt args.symmetric args.agent addr)
  guard (args.signalRegion addr).isNone
  return addr

private def w4Load (site : CallSite) (addr : Addr) : Work :=
  .emit { head := .mk (.access .load addr .plain) none
          readLane := some ⟨w4Cur site, 0, Bool.true, none⟩ }

/-- On first entry: the opening barrier, the update and the first load. In
the poll: another load, or the closing barrier once bit 31 differs. -/
private def lowerW4 (args : LaunchArgs) (pc : Cursor) (state : BlockState)
    (site : CallSite) : Option (Cursor × List Work) := do
  let .cta c := args.agent | none
  guard args.wholeCta
  -- A13: a CTA with thread programs (A14 handoff words) has no CTA-level barrier.
  guard args.handoffWords.isNone
  let addr ← w4Word args state site
  let phase := pc.ctaPhase + 1
  let barrier := (LanguageExtra.Barrier.events ⟨c, ⟨phase, 1⟩⟩).map singleton
  if pc.gridPoll then do
    let old ← natReg state (w4Old site).name
    let current ← natReg state (w4Cur site).name
    if w4Polling old current then pure (pc, [w4Load site addr, .code [.site site]])
    else pure ({ pc with ctaPhase := phase, gridPoll := Bool.false }, barrier)
  else do
    let nb ← w4Addend state.pids state.numPids
    pure ({ pc with ctaPhase := phase, gridPoll := Bool.true }, barrier ++
      [.emit { head := .atomic addr (.atomic .gpu .release) (.add .nat nb)
               readLane := some ⟨w4Old site, 0, Bool.true, none⟩ },
       w4Load site addr, .code [.site site]])

/-- `lowerW4` keeps the pending work and the returned register. -/
private theorem lowerW4_cursor {args : LaunchArgs} {pc k : Cursor} {state : BlockState}
    {site : CallSite} {work : List Work} (h : lowerW4 args pc state site = some (k, work)) :
    k.work = pc.work ∧ k.returned = pc.returned := by
  unfold lowerW4 at h
  split at h
  · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      split at h <;> cases h <;> exact ⟨rfl, rfl⟩
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; exact ⟨rfl, rfl⟩
  · cases h


/-- The value of the `use_cooperative` operand. -/
private def gridFlag (state : BlockState) (site : CallSite) (flag : Syntax) : Option Bool := do
  let reg ← site.operandType flag
  return (← state.regs .bool [] reg.name).data PUnit.unit

private def lowerSite (args : LaunchArgs) (pc : Cursor) (state : BlockState)
    (site : CallSite) : Option (Cursor × List Work) :=
  match site.call with
  | .dl call => lowerDL args pc state site call
  | .shmem call => lowerShmem args pc state site call
  | .shmemThreadZero call =>
    (do
      let .cta c := args.agent | none
      guard args.wholeCta
      match call with
      | .signalOp .. | .signalWait .. =>
        let (_, [.emit ⟨.mk event none, [], none⟩]) ←
          lowerShmem { args with agent := .thread c 0 0 } pc state site call | none
        return [Work.emit { head := .threadZero c event }]
      | _ => none).map fun work => (pc, work)
  | .extra call => lowerExtra args pc state site call
  | .simtParam width =>
    (do
      guard pc.wholeSimt
      let .thread _ 0 t := args.agent | none
      let n := if width then args.threadCount else t
      return [writeCode (← scalarResult site n)]).map fun work => (pc, work)
  | .gridBarrier flag =>
    -- W4 supplies no grid rendezvous: a false flag lowers the helper body.
    if pc.gridPoll || gridFlag state site flag == some Bool.false then
      lowerW4 args pc state site else
    let phase := pc.gridPhase + 1
    (do
      let reg ← site.operandType flag
      let value ← state.regs .bool [] reg.name
      guard (value.data PUnit.unit)
      let .cta _ := args.agent | none
      guard args.wholeCta
      let (key, participants) ← args.cooperativeGrid
      guard (0 < participants)
      let counter := Counter.rendezvous (2 * key)
      return [singleton (.bump ⟨counter, .add, 1, .atomic .gpu .release⟩),
        singleton (.wait counter .ge (phase * participants) (.atomic .gpu .acquire))]).map
      fun work => ({ pc with gridPhase := phase }, work)

  | .selectRole reg =>
    (do
      match args.agent with
      | .cta _ => guard args.wholeCta; return Bool.false
      | .thread _ 0 t => guard (!args.wholeCta && t < args.threadCount); return Bool.true
      | _ => none).map fun lanes =>
        ({ pc with wholeSimt := lanes }, [writeCode (.assign .bool [] reg (.constBool lanes))])
  | .handoff entry =>
    let k := if entry then pc.regionRound + 1 else pc.regionRound
    (args.regionEvent entry k).map fun event =>
      ({ pc with regionRound := k }, [singleton event])

/-- The layout resolver may consult the block's memory when lowering byte ranges.
This footprint records which cells determine its answer, including failure. -/
def LaunchArgs.ByteRangeRespects (args : LaunchArgs) (Q : Set BlockCell) : Prop :=
  ∀ ⦃s t : BlockState⦄, BlockAgree Q s t → ∀ addr off count,
    args.byteRange s addr off count = args.byteRange t addr off count

/-- Every resolver respects the full memory window. -/
theorem LaunchArgs.byteRangeRespects_univ (args : LaunchArgs) : args.ByteRangeRespects Set.univ := by
  intro s t agree addr off count
  have mem : s.mem = t.mem := funext fun r => funext fun o => agree.mem (r := r) (o := o) trivial
  obtain ⟨_, regs, pids, undef, numPids⟩ := agree
  cases s; cases t; simp_all

/-- A layout that depends only on the physical byte operands needs no memory cells. -/
theorem LaunchArgs.byteRangeRespects_of_static (args : LaunchArgs)
    (resolve : Addr → Option Nat → Nat → Option (List Addr))
    (layout : ∀ state, args.byteRange state = resolve) (Q : Set BlockCell) :
    args.ByteRangeRespects Q := by
  intro s t _ addr off count
  rw [layout s, layout t]

private theorem lowerSite_congr {args : LaunchArgs} {pc : Cursor} {site : CallSite}
    {Q : Set BlockCell} {s t : BlockState} (resolves : args.ByteRangeRespects Q)
    (agree : BlockAgree Q s t) : lowerSite args pc s site = lowerSite args pc t site := by
  have regs := agree.regs
  have resolver : args.byteRange s = args.byteRange t :=
    funext fun a => funext fun off => funext fun len => resolves agree a off len
  have bytes (agent : Agent) :
      bytesAt s site { args with agent := agent } = bytesAt t site { args with agent := agent } := by
    funext src count
    simp only [bytesAt, scalarAddress, operandAddress, operandValue, operandNat, readOperand, regs, resolver]
  have bytesHere : bytesAt s site args = bytesAt t site args := bytes args.agent
  have natOperand : operandNat s site = operandNat t site := by
    funext src
    simp only [operandNat, readOperand, regs]
  have nv : nvSignalOperand s site = nvSignalOperand t site := by
    funext src
    simp only [nvSignalOperand, readOperand, regs]
  have value : operandValue s site = operandValue t site := by
    funext src lane
    simp only [operandValue, readOperand, regs]
  have address : operandAddress s site args = operandAddress t site args := by
    funext src lane
    simp only [operandAddress, value]
  have scalar : scalarAddress s site args = scalarAddress t site args := by
    funext src
    simp only [scalarAddress, address]
  have scalarAt (agent : Agent) :
      scalarAddress s site { args with agent := agent } = scalarAddress t site { args with agent := agent } := by
    funext src
    simp only [scalarAddress, operandAddress, value]
  have pids : s.pids = t.pids := agree.pids
  have numPids : s.numPids = t.numPids := agree.numPids
  cases h : site.call <;> simp only [lowerSite, h, lowerDL, lowerShmem, lowerExtra,
    bytesHere, bytes, natOperand, nv, value, address, scalar, scalarAt, regs,
    lowerW4, w4Word, gridFlag, natReg, readOperand, pids, numPids]

#print axioms lowerSite_congr

-- Expose the common nonrecursive cases to kernel reduction without
-- unfolding the upstream well-founded fixed point at each assignment.
private noncomputable def stepPrefixStmt : Stmt → BlockState → Option BlockState
  | .assign dtype shape name op, state => do
    let value ← evalOp op state
    return state.setReg name dtype shape value
  | .store dtype [] (.region region offset) op .none, state => do
    let value ← evalOp op state
    let offset ← evalOp offset state
    return state.writeMemTyped dtype (Region.cast region) (offset.data PUnit.unit)
      (value.data PUnit.unit)
  | .store dtype [] (.ptr ptr) op .none, state => do
    let value ← evalOp op state
    let address := (← evalOp ptr state).data PUnit.unit
    return state.writeMemTyped dtype address.1 address.2 (value.data PUnit.unit)
  | stmt, state => stepStmt stmt state

private theorem stepPrefixStmt_eq (stmt : Stmt) (state : BlockState) :
    stepPrefixStmt stmt state = stepStmt stmt state := by
  unfold stepPrefixStmt
  split <;> first | rfl | (rw [stepStmt]; rfl)

private noncomputable def stepPrefixCode : List Stmt → BlockState → Option BlockState
  | [], state => some state
  | stmt :: rest, state => do
    stepPrefixCode rest (← stepPrefixStmt stmt state)

theorem stepPrefixCode_eq (code : List Stmt) (state : BlockState) :
    stepPrefixCode code state = stepStmts code state := by
  induction code generalizing state with
  | nil => simp [stepPrefixCode]
  | cons stmt rest ih =>
    rw [stepPrefixCode, stepStmts, stepPrefixStmt_eq]
    cases h : stepStmt stmt state with
    | none => rfl
    | some after => exact ih after

#print axioms stepPrefixStmt_eq
#print axioms stepPrefixCode_eq

private noncomputable def Prefix.run (evaluated : Prefix) (code : List Stmt) : Option Prefix := do
  guard (noAtomicStmts code)
  return ⟨← stepPrefixCode code evaluated.state, evaluated.code ++ code⟩

private def natBindings (index : RegName) (first last step : Nat) : List Stmt :=
  let count := if step = 0 then 0 else (last - first + step - 1) / step
  (List.range count).map fun i => .assign .nat [] index (.constNat (first + i * step))

private def intBindings (index : RegName) (first last : Int) (step : Nat) : List Stmt :=
  let count := if step = 0 then 0 else ((last - first).toNat + step - 1) / step
  (List.range count).map fun i => .assign .int [] index (.constInt (first + i * step))

private noncomputable def iterationBindings (state : BlockState) (index : RegName) :
    LoopBounds → Option (List Stmt)
  | .counted stop => do
    return (List.range (← natReg state stop)).map fun i => .assign .nat [] index (.constNat i)
  | .natRange start stop stride => do
    let first ← natReg state start
    let last ← natReg state stop
    let step ← natReg state stride
    guard (step ≠ 0)
    return natBindings index first last step
  | .intRange start stop stride => do
    let first ← intReg state start
    let last ← intReg state stop
    let step ← natReg state stride
    guard (step ≠ 0)
    return intBindings index first last step

-- Zero stride fails even when the interval would be empty (#1733).
example (s : BlockState) (i a b stride : RegName) (hz : natReg s stride = some 0) :
    iterationBindings s i (.natRange a b stride) = none := by
  simp only [iterationBindings, hz]
  cases natReg s a <;> cases natReg s b <;> rfl

example (s : BlockState) (i a b stride : RegName) (hz : natReg s stride = some 0) :
    iterationBindings s i (.intRange a b stride) = none := by
  simp only [iterationBindings, hz]
  cases intReg s a <;> cases intReg s b <;> rfl

example (s : BlockState) (i a stride : RegName) (n : Nat)
    (ha : natReg s a = some n) (hp : natReg s stride = some 1) :
    iterationBindings s i (.natRange a a stride) = some [] := by
  simp [iterationBindings, ha, hp, guard, natBindings]

/-- The bounds of every loop, lifted or not, are read from registers (#755). -/
private theorem iterationBindings_regs {s t : BlockState} (h : s.regs = t.regs) (index : RegName)
    (bounds : LoopBounds) : iterationBindings s index bounds = iterationBindings t index bounds := by
  cases bounds <;> simp [iterationBindings, natReg, intReg, h]

#print axioms iterationBindings_regs

private inductive Advance where
  | more (evaluated : Prefix) (pc : Cursor)
  | cut (evaluated : Prefix) (event : SiteGroup) (pc : Cursor)

private noncomputable def visitSite (evaluated : Prefix) (pc : Cursor) : List Work → Option Advance
  | [] => some (.more evaluated pc)
  | .code [.code code] :: more => do
    visitSite (← evaluated.run code) pc more
  | .finishWait id :: more => visitSite evaluated { pc with waits := id :: pc.waits } more
  | .emit e :: more => some (.cut evaluated e { pc with work := more })
  | _ => none

private noncomputable def visitIterations
    (visit : Prefix → Cursor → Option Advance) (body : List Node) :
    List Stmt → Prefix → Cursor → Option Advance
  | [], evaluated, pc => some (.more evaluated pc)
  | binding :: rest, evaluated, pc => do
    match ← visit (← evaluated.run [binding]) pc with
    | .more p k => visitIterations visit body rest p k
    | .cut p evt k => return (.cut p evt { k with work := k.work ++ [.iterations rest body] })

mutual
private noncomputable def visitNodes (args : LaunchArgs) :
    (body : List Node) → Prefix → Cursor → Option Advance
  | [], evaluated, pc => some (.more evaluated pc)
  | node :: rest, evaluated, pc => do
    match ← visitNode args node evaluated pc with
    | .more p k => visitNodes args rest p k
    | .cut p evt k => return (.cut p evt { k with work := k.work ++ [.code rest] })
termination_by structural body _ _ => body

private noncomputable def visitNode (args : LaunchArgs) :
    (node : Node) → Prefix → Cursor → Option Advance
  | .code code, evaluated, pc => do
    return .more (← evaluated.run code) pc
  | .site site, evaluated, pc => do
    let (next, work) ← lowerSite args pc evaluated.state site
    visitSite evaluated next work
  | .branch condition yes no, evaluated, pc => do
    let v ← evaluated.state.regs .bool [] condition
    if v.data PUnit.unit then visitNodes args yes evaluated pc else visitNodes args no evaluated pc
  | .atomic id numeric shape address value mask, evaluated, pc => do
    let lanes ← liftedLanes args id numeric shape address value mask evaluated.state
    visitSite evaluated pc (lanes.map fun lane => .emit { head := lane })
  | .loop idx bounds body, evaluated, pc => do
    let indices ← iterationBindings evaluated.state idx bounds
    visitIterations (visitNodes args body) body indices evaluated pc
termination_by structural node _ _ => node
end

private noncomputable def visitWork (args : LaunchArgs) :
    List Work → Prefix → Cursor → Option CutResult
  | [], evaluated, _ => some ⟨evaluated, none⟩
  | task :: rest, evaluated, pc => do
    let advanced ← match task with
      | .code body => visitNodes args body evaluated pc
      | .iterations bindings body => visitIterations (visitNodes args body) body bindings evaluated pc
      | .emit group => return ⟨evaluated, some (group, { pc with work := rest })⟩
      | .finishWait site => return ← visitWork args rest evaluated { pc with waits := site :: pc.waits }
    match advanced with
    | .more p k => visitWork args rest p k
    | .cut p evt k => return ⟨p, some (evt, { k with work := k.work ++ rest })⟩

/-- Apply a completed memory-read continuation to the next segment's
register file. Each lane must exist and have the declared dtype. -/
noncomputable def Cursor.enter (pc : Cursor) (state : BlockState) : Option BlockState := do
  guard (!pc.invalid)
  let some (reg, lanes) := pc.returned | return state
  let values ← (List.range reg.shape.product).mapM fun lane => do
    let cell ← lanes.lookup lane
    cell.readAs reg.dtype
  let tile : Tile reg.dtype reg.shape := ⟨fun index =>
    values[reg.shape.linearIndex index]?.getD (BlockState.defaultCarrier reg.dtype)⟩
  return state.setReg reg.name reg.dtype reg.shape tile

private def validResultWord (event : SiteEvent) (value : MemCell) : Bool :=
  match event with
  | .mk (.wait (.word _) ..) _ => (value.readAs .nat).any (· < 2^64)
  | _ => Bool.true

def Cursor.resume (pc : Cursor) (event : SiteGroup) (results : List (Option MemCell)) : Cursor :=
  match event.readLane with
  | none => pc
  | some r =>
    match results with
    | [some value] =>
      let source := match r.counting with
        | some reading => (reading.toStorage "typed flag load" value).toOption
        | none => some value
      if let some stored := source.filter (fun _ => validResultWord event.head value) then
        let lanes := (r.lane, stored) :: pc.readLanes
        if r.last then { pc with readLanes := [], returned := some (r.dest, lanes) }
        else { pc with readLanes := lanes }
      else { pc with invalid := Bool.true }
    | _ => { pc with invalid := Bool.true }

/-- Evaluate the maximal sequential prefix, stopping before the next event.
Failure means the input, control path or source operation has no projection. -/
noncomputable def Cursor.prepare (pc : Cursor) (args : LaunchArgs)
    (state : BlockState) : Option CutResult := do
  let validThread := match args.agent with
    | .thread _ 0 t => decide (t < args.threadCount)
    | _ => Bool.false
  guard ((args.agent.cta?.isSome && args.agent.rankOf < args.numRanks) &&
    (!pc.wholeSimt || validThread))
  let state ← pc.enter state
  visitWork args pc.work ⟨state, []⟩ { pc with work := [], returned := none }

/-- Discover the lane roster from its actual first source cut. The lane part
contains only launch-determined scalar replay before its first entry wait,
so a CTA whose path does not enter a region has no thread programs. The
caller supplies the source and other bookkeeping footprints of this launch. -/
noncomputable def Body.regionPrograms (body : Body) (args : LaunchArgs) (count : Nat)
    (initial : DistState) (source other : Set Addr) (w : RegionHandoff.Words)
    (valid : w.Valid initial source other)
    (_launchInputs : ∀ c t, args.agent = .cta c → t < count →
      (initial.context (.thread c 0 t)).regs = (initial.context (.cta c)).regs ∧
      (initial.context (.thread c 0 t)).numPids = (initial.context (.cta c)).numPids) :
    Option (List LaunchArgs) := do
  let .site first :: _ := body.nodes | none
  let .selectRole _ := first.call | none
  let .cta c := args.agent | none
  guard (args.wholeCta && 0 < count)
  let cta := { args with handoffWords := some ⟨w,valid.toSeparated⟩, threadCount := count }
  let lane := fun t => { cta with agent := .thread c 0 t, wholeCta := Bool.false }
  let start ← body.start.prepare (lane 0) (initial.subView (.thread c 0 0))
  match start.next with
  | none => return [cta]
  | some (group, _) =>
    guard (group.head.event = RegionHandoff.threadEntry w c 1)
    let warpAllowed : Bool := match args.warpPremise with
      | none => decide (count < 32) || !nodesUseWarp body.nodes
      | some _ => (count % 32 == 0) && (decide (count < 32) || !nodesUseWarpEvent body.nodes)
    guard (warpAllowed = Bool.true)
    return cta :: (List.range count).map lane

/-- The atomic-free case of Q3 (a) condition 1 (#46): from the start of an
atomic-free kernel, preparation runs upstream `stepStmts` on the whole body
and reaches no event. -/
theorem Cursor.prepare_ofKernel_noAtomic (k : Kernel) (h : noAtomicStmts k.body = Bool.true)
    (args : LaunchArgs) (state : BlockState)
    (hargs : (args.agent.cta?.isSome && args.agent.rankOf < args.numRanks) = Bool.true) :
    (Body.ofKernel k).start.prepare args state =
      (stepStmts k.body state).map fun after => ⟨⟨after, k.body⟩, none⟩ := by
  have noSimt : (Body.ofKernel k).wholeSimt = Bool.false := by
    by_cases empty : k.body = [] <;>
      simp [Body.wholeSimt, Body.ofKernel_noAtomic k h, codeNodes, empty]
  simp only [Cursor.prepare, Body.start, noSimt, Body.ofKernel_noAtomic k h, hargs,
    Bool.not_false, Bool.true_or, Bool.and_true, Cursor.enter]
  unfold codeNodes
  split
  · rename_i hk
    simp [hk, visitWork, visitNodes]
  · simp [visitWork, visitNodes, visitNode, Prefix.run, h, stepPrefixCode_eq]
    cases stepStmts k.body state <;> rfl

#print axioms cutStmts_noAtomic
#print axioms Body.ofKernel_noAtomic
#print axioms Cursor.prepare_ofKernel_noAtomic

private def Advance.cursor : Advance → Cursor
  | .more _ k | .cut _ _ k => k

private def PreservesReturned (visit : Prefix → Cursor → Option Advance) : Prop :=
  ∀ {p pc a}, visit p pc = some a → a.cursor.returned = pc.returned

private theorem lowerWarpPremise_spec {args pc site call k work}
    (h : lowerWarpPremise args pc site call = some (k, work)) :
    ∃ v st, intOrNatResult site v = some st ∧
      k = { pc with warpStep := pc.warpStep + 1 } ∧ work = [writeCode st] := by
  unfold lowerWarpPremise at h
  obtain ⟨oracle, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases hag : args.agent <;> simp only [hag] at h
  · cases h
  · cases h
  · cases h
  · rename_i c g t
    cases g with
    | succ _ => cases h
    | zero =>
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases call <;> dsimp only at h
      case laneid =>
        obtain ⟨v, _, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
        cases h
        exact ⟨v, st, hst, rfl, rfl⟩
      case shuffle kind _ _ _ =>
        obtain ⟨v, _, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
        cases h
        exact ⟨v, st, hst, rfl, rfl⟩
      all_goals cases h

private theorem lowerWarpPremise_returned {args pc site call k work}
    (h : lowerWarpPremise args pc site call = some (k, work)) : k.returned = pc.returned := by
  obtain ⟨_, _, _, rfl, _⟩ := lowerWarpPremise_spec h
  rfl

private theorem lowerSite_returned {args pc state site k work}
    (h : lowerSite args pc state site = some (k, work)) : k.returned = pc.returned := by
  unfold lowerSite at h
  split at h
  · unfold lowerDL at h
    obtain ⟨plan,_,h⟩ := Option.bind_eq_some_iff.mp h
    cases plan <;> repeat' first | (cases h <;> rfl) | (obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h)
  · unfold lowerShmem at h
    obtain ⟨plan,_,h⟩ := Option.bind_eq_some_iff.mp h
    cases plan <;> repeat' first | (cases h <;> simp) | (obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h)
  · obtain ⟨_, _, result⟩ := Option.map_eq_some_iff.mp h
    cases result
    rfl
  · unfold lowerExtra at h
    split at h
    · obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
      cases h
      rfl
    · dsimp only at h
      split at h
      · obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
        cases h; rfl
      · simp only [pure_bind] at h
        obtain ⟨plan,_,h⟩ := Option.bind_eq_some_iff.mp h
        cases plan with
        | scalar =>
          obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
          cases h; rfl
        | accesses =>
          obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
          obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
          cases h; unfold seedInactive; split <;> rfl
        | unspecified => exact lowerWarpPremise_returned h
        | barrier => cases h; rfl
        | step events => cases events <;> cases h <;> rfl
  · obtain ⟨_, _, result⟩ := Option.map_eq_some_iff.mp h
    cases result
    rfl
  · split at h
    · exact (lowerW4_cursor h).2
    · obtain ⟨_, _, result⟩ := Option.map_eq_some_iff.mp h
      cases result
      rfl

  · obtain ⟨_, _, result⟩ := Option.map_eq_some_iff.mp h
    cases result; rfl
  · obtain ⟨_, _, result⟩ := Option.map_eq_some_iff.mp h
    cases result; rfl

private theorem visitSite_returned (work : List Work) {p pc a}
    (h : visitSite p pc work = some a) : a.cursor.returned = pc.returned := by
  induction work generalizing p pc a with
  | nil => cases h; rfl
  | cons task work ih =>
    cases task with
    | code nodes =>
      cases nodes with
      | nil => cases h
      | cons node tail =>
        cases node <;> cases tail <;> first
          | solve | cases h
          | (obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h; exact ih h)
    | iterations => cases h
    | emit => cases h; rfl
    | finishWait id => exact ih (pc := {pc with waits := id :: pc.waits}) h

private theorem visitIterations_returned {visit} (preserve : PreservesReturned visit)
    (body : List Node) (bindings : List Stmt) : PreservesReturned (visitIterations visit body bindings) := by
  intro p pc a h
  induction bindings generalizing p pc a with
  | nil => cases h; rfl
  | cons binding rest ih =>
    rw [visitIterations] at h
    obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨adv,hadv,h⟩ := Option.bind_eq_some_iff.mp h
    have keep := preserve hadv
    cases adv with
    | more => exact (ih h).trans keep
    | cut => cases h; exact keep

mutual
private theorem visitNodes_returned (args : LaunchArgs) (body : List Node) :
    PreservesReturned (visitNodes args body) := by
  intro p pc a h
  cases body with
  | nil => cases h; rfl
  | cons node rest =>
    rw [visitNodes] at h
    obtain ⟨adv,hadv,h⟩ := Option.bind_eq_some_iff.mp h
    have keep := visitNode_returned args node hadv
    cases adv with
    | more => exact (visitNodes_returned args rest h).trans keep
    | cut => cases h; exact keep
termination_by structural body

private theorem visitNode_returned (args : LaunchArgs) (node : Node) :
    PreservesReturned (visitNode args node) := by
  intro p pc a h
  cases node <;> rw [visitNode] at h
  case code =>
    obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
    cases h; rfl
  case site =>
    obtain ⟨⟨k,work⟩,hk,h⟩ := Option.bind_eq_some_iff.mp h
    exact (visitSite_returned work h).trans (lowerSite_returned hk)
  case branch condition yes no =>
    obtain ⟨v,_,h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · exact visitNodes_returned args yes h
    · exact visitNodes_returned args no h
  case atomic =>
    obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
    exact visitSite_returned _ h
  case loop idx bounds body =>
    obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp h
    exact visitIterations_returned (visitNodes_returned args body) _ _ h
termination_by structural node
end

private theorem visitWork_returned (args : LaunchArgs) (todo : List Work)
    {p pc prepared group rest} (h : visitWork args todo p pc = some prepared)
    (hn : prepared.next = some (group, rest)) : rest.returned = pc.returned := by
  induction todo generalizing p pc prepared group rest with
  | nil => cases h; cases hn
  | cons task todo ih =>
    cases task <;> rw [visitWork] at h
    case code body =>
      obtain ⟨adv,hadv,h⟩ := Option.bind_eq_some_iff.mp h
      have keep := visitNodes_returned args body hadv
      cases adv with
      | more => exact (ih h hn).trans keep
      | cut => cases h; cases hn; exact keep
    case iterations bindings body =>
      obtain ⟨adv,hadv,h⟩ := Option.bind_eq_some_iff.mp h
      have keep := visitIterations_returned (visitNodes_returned args body) body bindings hadv
      cases adv with
      | more => exact (ih h hn).trans keep
      | cut => cases h; cases hn; exact keep
    case emit => cases h; cases hn; rfl
    case finishWait site =>
      exact ih (pc := { pc with waits := site :: pc.waits }) (by simpa only [bind_pure] using h) hn

/-- A successful preparation consumes any previously returned register before
visiting the work list, and every event continuation preserves that cleared field. -/
theorem Cursor.prepare_rest_returned_none {pc : Cursor} {args : LaunchArgs} {state : BlockState}
    {prepared : CutResult} {group : SiteGroup} {rest : Cursor}
    (hp : pc.prepare args state = some prepared) (hn : prepared.next = some (group, rest)) :
    rest.returned = none := by
  unfold Cursor.prepare at hp
  obtain ⟨_,_,hp⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨_,_,hp⟩ := Option.bind_eq_some_iff.mp hp
  exact visitWork_returned args _ hp hn

#print axioms Cursor.prepare_rest_returned_none


/-! A prepared cut evaluates only its executed statement prefix, scalar controls
in its register file and the byte-layout resolver. Track all three while
replaying the ordinary state transitions from an agreeing view. -/
private theorem read_append (a b : List Stmt) {s t : BlockState} (run : stepStmts a s = some t) :
    (stmtsFoot (a ++ b) s).1 = (stmtsFoot a s).1 ∪ (stmtsFoot b t).1 := by
  induction a generalizing s with
  | nil =>
    simp only [stepStmts.nil, Option.some.injEq] at run
    subst s
    simp [stmtsFoot]
  | cons h tail ih =>
    cases hh : stepStmt h s with
    | none => simp [stepStmts,hh] at run
    | some mid =>
      rw [stepStmts.cons_some hh] at run
      simp [stmtsFoot, Foot.seq, hh, ih run, Set.union_assoc]

/-- A visitor follows the same statements to the same control result. The
resulting block states can still disagree on memory outside the frame. -/
private class FramedResult (α : Type) where
  atPrefix : α → Prefix
  replace : α → Prefix → α
  eta : ∀ x, replace x (atPrefix x) = x

private instance : FramedResult Prefix := ⟨id, fun _ x => x, fun _ => rfl⟩
private instance : FramedResult Advance where
  atPrefix | .more p _ | .cut p .. => p
  replace | .more _ k, p => .more p k | .cut _ e k, p => .cut p e k
  eta x := by cases x <;> rfl
private instance : FramedResult CutResult where
  atPrefix x := x.evaluated
  replace x p := {x with evaluated := p}
  eta _ := rfl

private def Transports (Q : Set BlockCell) {α : Type} [FramedResult α]
    (f : Prefix → Option α) : Prop :=
  ∀ p x, f p = some x →
    ∃ code, (FramedResult.atPrefix x).code = p.code ++ code ∧
      stepStmts code p.state = some (FramedResult.atPrefix x).state ∧
      ∀ t, t.code = p.code → BlockAgree Q p.state t.state → (stmtsFoot code p.state).1 ⊆ Q →
        ∃ u, u.code = (FramedResult.atPrefix x).code ∧
          BlockAgree Q (FramedResult.atPrefix x).state u.state ∧
          f t = some (FramedResult.replace x u)

private theorem transports_pure [FramedResult α] (mk : Prefix → α)
    (front : ∀ p, FramedResult.atPrefix (mk p) = p)
    (same : ∀ p u, FramedResult.replace (mk p) u = mk u) :
    Transports Q (fun p => some (mk p)) := by
  intro p x hx
  cases hx
  refine ⟨[], by simp [front], by simp [front], fun t eq agree _ => ?_⟩
  exact ⟨t, by simpa [front] using eq, by simpa [front] using agree, by rw [same]⟩

private theorem transports_bind [FramedResult α] [FramedResult β]
    {f : Prefix → Option α} {g : α → Option β} (first : Transports Q f)
    (second : ∀ v, Transports Q (fun p => g (FramedResult.replace v p))) :
    Transports Q (fun p => (f p).bind g) := by
  intro p x hx
  obtain ⟨v,hf,hg⟩ := Option.bind_eq_some_iff.mp hx
  obtain ⟨l,hl,runl,siml⟩ := first _ _ hf
  have hv : g (FramedResult.replace v (FramedResult.atPrefix v)) = some x := by
    simpa only [FramedResult.eta] using hg
  obtain ⟨r,hr,runr,simr⟩ := second v _ _ hv
  refine ⟨l ++ r, by rw [hr,hl,List.append_assoc], (stepStmts.append_some runl).trans runr, ?_⟩
  intro t eq agree covers
  rw [read_append _ _ runl, Set.union_subset_iff] at covers
  obtain ⟨v',ve,va,hv'⟩ := siml t eq agree covers.1
  obtain ⟨u,ue,ua,hu⟩ := simr v' ve va covers.2
  exact ⟨u,ue,ua,by simp only [hv',Option.bind_some]; exact hu⟩

private theorem transports_select [FramedResult β] {k : Prefix → Option α}
    (locality : ∀ p t, BlockAgree Q p.state t.state → k p = k t)
    {g : α → Prefix → Option β} (branch : ∀ a, Transports Q (g a)) :
    Transports Q (fun p => (k p).bind (fun a => g a p)) := by
  intro p x hx
  obtain ⟨v,hk,hg⟩ := Option.bind_eq_some_iff.mp hx
  obtain ⟨l,eq,run,sim⟩ := branch v _ _ hg
  refine ⟨l,eq,run,?_⟩
  intro t he ha read
  obtain ⟨u,ue,ua,hu⟩ := sim t he ha read
  exact ⟨u,ue,ua,by simpa only [← locality p t ha,hk,Option.bind_some] using hu⟩

private theorem transports_run (code : List Stmt) : Transports Q (fun p => p.run code) := by
  intro p x hx
  by_cases h : noAtomicStmts code = Bool.true
  · cases hr : stepStmts code p.state with
    | none => simp [Prefix.run,h,stepPrefixCode_eq,hr] at hx
    | some z =>
      simp [Prefix.run,h,stepPrefixCode_eq,hr] at hx
      subst x
      refine ⟨code,rfl,hr,?_⟩
      intro t eq agree reads
      have sim := (stmtsFoot_congr code Q p.state t.state agree reads).2
      rw [hr] at sim
      cases ht : stepStmts code t.state with
      | none => rw [ht] at sim; cases sim
      | some z' =>
        rw [ht] at sim
        cases sim with
        | some rel =>
          refine ⟨⟨z',t.code ++ code⟩,by change t.code ++ code = p.code ++ code; rw [eq],BlockAgree.mono Set.subset_union_left rel.1,?_⟩
          simp [Prefix.run,h,stepPrefixCode_eq,ht,FramedResult.replace]
  · simp [Prefix.run,h] at hx


private theorem transports_none [FramedResult α] : Transports Q (fun _ => (none : Option α)) :=
  fun _ _ h => by cases h

private theorem transports_site (work : List Work) (pc : Cursor) :
    Transports Q (fun p => visitSite p pc work) := by
  induction work generalizing pc with
  | nil => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
  | cons w more ih =>
    cases w with
    | emit e => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
    | iterations => exact transports_none
    | finishWait => exact ih _
    | code ns =>
      cases ns with
      | nil => exact transports_none
      | cons head ns =>
        cases head <;> try exact transports_none
        rename_i code
        cases ns with
        | cons => exact transports_none
        | nil => exact transports_bind (transports_run code) (fun _ => ih _)

/-- Continue a completed node or retain an event cut and its suspended work. -/
private theorem transports_advance {visit : Prefix → Option Advance} {tail : Prefix → Cursor → Option Advance}
    (update : Cursor → Cursor) (first : Transports Q visit) (later : ∀ pc, Transports Q (tail · pc)) :
    Transports Q (fun p => (visit p).bind fun
      | .more q k => tail q k
      | .cut q e k => some (.cut q e (update k))) := by
  apply transports_bind first
  intro v
  cases v with
  | more _ k => exact later k
  | cut => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)

private theorem transports_iterations (visit : Prefix → Cursor → Option Advance)
    (acts : ∀ pc, Transports Q (visit · pc)) (body : List Node) (bindings : List Stmt) (pc : Cursor) :
    Transports Q (fun p => visitIterations visit body bindings p pc) := by
  induction bindings generalizing pc with
  | nil => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
  | cons b bs ih =>
    simp only [visitIterations, bind]
    apply transports_bind (transports_run [b])
    intro v
    exact transports_advance _ (acts pc) ih

mutual
private theorem transports_nodes (resolver : args.ByteRangeRespects Q) (ns : List Node) (pc : Cursor) :
    Transports Q (fun p => visitNodes args ns p pc) := by
  cases ns with
  | nil => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
  | cons n ns => exact transports_advance _ (transports_node resolver n pc) (transports_nodes resolver ns)
termination_by structural ns
private theorem transports_node (resolver : args.ByteRangeRespects Q) (n : Node) (pc : Cursor) :
    Transports Q (fun p => visitNode args n p pc) := by
  cases n with
  | code code =>
    exact transports_bind (transports_run code) (fun _ => transports_pure _ (fun _ => rfl) (fun _ _ => rfl))
  | site site =>
    apply transports_select (k := fun p => lowerSite args pc p.state site)
      (fun _ _ agree => lowerSite_congr resolver agree)
    intro v
    exact transports_site v.2 v.1
  | branch cond yes no =>
    apply transports_select (k := fun p => p.state.regs .bool [] cond)
      (fun p t agree => congrFun (congrFun (congrFun agree.2.1 .bool) []) cond)
    intro v
    by_cases h : v.data PUnit.unit
    · simpa [h] using transports_nodes resolver yes pc
    · simpa [h] using transports_nodes resolver no pc
  | atomic site num shape address value mask =>
    apply transports_select (k := fun p => liftedLanes args site num shape address value mask p.state)
      (fun _ _ agree => liftedLanes_regs address value mask agree.2.1)
    intro lanes
    exact transports_site _ _
  | loop i bounds body =>
    apply transports_select (k := fun p => iterationBindings p.state i bounds)
      (fun _ _ agree => iterationBindings_regs agree.2.1 i bounds)
    intro bindings
    exact transports_iterations _ (transports_nodes resolver body) body bindings pc
termination_by structural n
end

private theorem transports_work (resolver : args.ByteRangeRespects Q) (ws : List Work) (pc : Cursor) :
    Transports Q (fun p => visitWork args ws p pc) := by
  induction ws generalizing pc with
  | nil => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
  | cons w tail ih =>
    have more (f : Prefix → Option Advance) (base : Transports Q f) :
        Transports Q (fun p => (f p).bind fun
          | .more q k => visitWork args tail q k
          | .cut q e k => some (⟨q, some (e, {k with work := k.work ++ tail})⟩ : CutResult)) := by
      apply transports_bind base
      intro v
      cases v with
      | more _ k => exact ih k
      | cut => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
    cases w with
    | code body => exact more _ (transports_nodes resolver body pc)
    | iterations it body => exact more _ (transports_iterations _ (transports_nodes resolver body) body it pc)
    | emit e => exact transports_pure _ (fun _ => rfl) (fun _ _ => rfl)
    | finishWait site => simpa only [visitWork, bind_pure] using ih {pc with waits := site :: pc.waits}

/-- The extracted ordinary statements execute from the entered register file
to the evaluated cut state, before the next synchronization event. -/
theorem Cursor.prepare_code_runs {args : LaunchArgs} {pc : Cursor} {s entered : BlockState}
    {cut : CutResult} (prepared : pc.prepare args s = some cut)
    (enter : pc.enter s = some entered) :
    stepStmts cut.evaluated.code entered = some cut.evaluated.state := by
  unfold Cursor.prepare at prepared
  obtain ⟨_,_,work⟩ := Option.bind_eq_some_iff.mp prepared
  simp only [enter] at work
  obtain ⟨code, heq, run, _⟩ := transports_work args.byteRangeRespects_univ pc.work _ _ _ work
  change cut.evaluated.code = [] ++ code at heq
  simpa only [heq,List.nil_append] using run

/-- Replaying an actual cut in an agreeing block view preserves its emitted
group, continuation and exact sequence of evaluated statements. The read
footprint is measured after installing the returned register, if present. -/
theorem Cursor.prepare_frame {args : LaunchArgs} {Q : Set BlockCell} {pc : Cursor}
    {s t entered : BlockState} {cut : CutResult} (resolver : args.ByteRangeRespects Q)
    (run : pc.prepare args s = some cut) (hs : pc.enter s = some entered)
    (agree : BlockAgree Q s t) (covers : (stmtsFoot cut.evaluated.code entered).1 ⊆ Q) :
    ∃ cut', pc.prepare args t = some cut' ∧ cut'.next = cut.next ∧
      cut'.evaluated.code = cut.evaluated.code ∧ BlockAgree Q cut.evaluated.state cut'.evaluated.state := by
  have enter : ∃ v, pc.enter t = some v ∧ BlockAgree Q entered v := by
    unfold Cursor.enter at hs ⊢
    by_cases inv : pc.invalid = Bool.true <;> simp [inv] at hs ⊢
    cases h : pc.returned with
    | none => simp [h] at hs ⊢; subst entered; exact agree
    | some pair =>
      obtain ⟨reg,lanes⟩ := pair
      simp only [h] at hs ⊢
      obtain ⟨values,vals,put⟩ := Option.bind_eq_some_iff.mp hs
      cases put
      rw [vals]
      exact ⟨_,rfl,BlockAgree.setReg agree _ _ _ _⟩
  obtain ⟨v, hv, both⟩ := enter
  unfold Cursor.prepare at run ⊢
  dsimp only at run ⊢
  obtain ⟨_, hg, run⟩ := Option.bind_eq_some_iff.mp run
  simp only [hs] at run
  obtain ⟨code,eq,_,replay⟩ := transports_work resolver pc.work _ _ _ run
  change cut.evaluated.code = [] ++ code at eq
  simp only [List.nil_append] at eq
  obtain ⟨u,uCode,uState,hu⟩ := replay ⟨v,[]⟩ rfl both (eq ▸ covers)
  refine ⟨{cut with evaluated := u}, ?_, rfl, uCode, uState⟩
  rw [hg]
  simpa only [hv,Option.bind_some] using hu

#print axioms LaunchArgs.byteRangeRespects_univ
#print axioms LaunchArgs.byteRangeRespects_of_static
#print axioms Cursor.prepare_code_runs
#print axioms Cursor.prepare_frame

/-! ## `CASGroup` and actor-containment invariant for cursor preparation (#828) -/

/-- A `SiteEvent` stays within its program's owning agent. Only `.threadZero c _`
redirects to lane 0, which is within `.cta c` (the only agent under which
`lowerSite` constructs `.threadZero`). -/
def SiteEvent.withinAgent (a : Agent) : SiteEvent → Prop
  | .threadZero c _ => (Agent.thread c 0 0).within a
  | _ => True

/-- Every emitted `SiteGroup` from a well-formed cursor is either a singleton or
an atomic CAS pair (`wait` with non-releasing order followed by `bump .set` with
non-acquiring order on the same word), and every member stays within `a`. -/
def SiteGroup.Valid (a : Agent) (g : SiteGroup) : Prop :=
  (g.tail = [] ∨ ∃ p expected next scope readOrder writeOrder,
    g.head = .mk (.wait (.word p) .eq expected (.atomic scope readOrder)) none ∧
    g.tail = [.mk (.bump ⟨.word p, .set, next, .atomic scope writeOrder⟩) none] ∧
    readOrder.releases = Bool.false ∧ writeOrder.acquires = Bool.false) ∧
  g.head.withinAgent a ∧ ∀ e ∈ g.tail, e.withinAgent a

/-- Every `compareExchangeSpin` call carries an `.atomic` mode so
`LanguageExtra.Call.lower` splits it into a valid CAS pair. -/
def Call.atomicCasModes : Call → Bool
  | .extra (.compareExchangeSpin _ _ _ mode) =>
    match mode with
    | .atomic _ _ => Bool.true
    | _ => Bool.false
  | _ => Bool.true

mutual
def Node.atomicCasModes : Node → Bool
  | .code _ | .atomic .. => Bool.true
  | .site s => Call.atomicCasModes s.call
  | .loop _ _ body => Nodes.atomicCasModes body
  | .branch _ yes no => Nodes.atomicCasModes yes && Nodes.atomicCasModes no

def Nodes.atomicCasModes : List Node → Bool
  | [] => Bool.true
  | n :: rest => Node.atomicCasModes n && Nodes.atomicCasModes rest
end

def Work.Valid (a : Agent) : Work → Prop
  | .code body | .iterations _ body => Nodes.atomicCasModes body = Bool.true
  | .emit g => SiteGroup.Valid a g
  | .finishWait _ => True

def Cursor.ValidWork (a : Agent) (pc : Cursor) : Prop :=
  ∀ w ∈ pc.work, Work.Valid a w

theorem Body.start_validWork {body : Body} (a : Agent)
    (h : Nodes.atomicCasModes body.nodes = Bool.true) :
    body.start.ValidWork a := by
  intro w hw
  simp only [Body.start, List.mem_singleton] at hw
  subst hw
  exact h

theorem Cursor.resume_validWork (a : Agent) (pc : Cursor) (g : SiteGroup)
    (vs : List (Option MemCell)) :
    (pc.resume g vs).ValidWork a ↔ pc.ValidWork a := by
  unfold Cursor.resume
  cases g.readLane with
  | none => rfl
  | some r =>
    cases vs with
    | nil => rfl
    | cons v rest =>
      cases v with
      | none => rfl
      | some cell =>
        cases rest with
        | nil =>
          dsimp only
          split
          · split <;> rfl
          · rfl
        | cons _ _ => rfl

private theorem singleton_valid (a : Agent) (e : Event) : Work.Valid a (singleton e) :=
  ⟨.inl rfl, trivial, fun _ h => nomatch h⟩

private theorem writeCode_valid (a : Agent) (stmt : Stmt) : Work.Valid a (writeCode stmt) := rfl

private theorem projectAccess_valid {args : LaunchArgs} {site : CallSite} {last : Bool}
    {access : LanguageExtra.AccessPlan MemCell} {w : Work}
    (h : projectAccess args site last access = some w) : Work.Valid args.agent w := by
  unfold projectAccess at h
  obtain ⟨reading, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases hop : access.op with
  | load =>
    simp only [hop] at h
    obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases reading with
    | none =>
      simp only [Option.pure_def] at h
      cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
    | some r =>
      cases r with
      | nvshmem _ => simp at h
      | int32 | int64 =>
        obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
  | store value =>
    simp only [hop] at h
    cases reading with
    | none =>
      simp only [Option.pure_def] at h
      cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
    | some r =>
      cases r with
      | nvshmem _ => simp at h
      | int32 | int64 =>
        obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
  | add value =>
    simp only [hop] at h
    obtain ⟨el, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases hio : site.intElementOnly
    · simp only [hio, Bool.false_eq_true, ↓reduceIte] at h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases reading with
      | none =>
        obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
      | some r =>
        cases r with
        | nvshmem _ => simp at h
        | int32 | int64 =>
          obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
          obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
          simp only [Option.pure_def] at h
          cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
    · simp only [hio, ↓reduceIte] at h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases reading with
      | none =>
        obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
      | some r =>
        cases r with
        | nvshmem _ => simp at h
        | int32 | int64 =>
          obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
          obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
          simp only [Option.pure_def] at h
          cases h; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
  | compareExchange _ _ => simp [hop] at h

private theorem lowerExtra_step_valid {ctx : LanguageExtra.Context MemCell} {call : LanguageExtra.Call}
    {e : Event} {es : List Event} (a : Agent)
    (hmode : Call.atomicCasModes (.extra call) = Bool.true)
    (h : call.lower ctx = some (.step (e :: es))) :
    SiteGroup.Valid a { head := .mk e none, tail := es.map (fun ev => .mk ev none) } := by
  cases call with
  | tid _ =>
    unfold LanguageExtra.Call.lower at h
    cases hag : ctx.agent <;> rw [hag] at h <;> dsimp only at h
    · cases h
    · cases h
    · cases h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h; cases h
  | laneid => simp [LanguageExtra.Call.lower] at h
  | shuffle _ _ _ _ =>
    unfold LanguageExtra.Call.lower at h
    dsimp only at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
  | barrier =>
    unfold LanguageExtra.Call.lower at h
    cases hag : ctx.agent <;> rw [hag] at h <;> dsimp only at h
    · cases h
    · cases h
    · cases h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
  | membar =>
    simp only [LanguageExtra.Call.lower, Option.some.injEq, LanguageExtra.Result.step.injEq,
      List.cons.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
  | memory _ mask _ _ =>
    unfold LanguageExtra.Call.lower at h
    dsimp only at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases mask <;> simp only at h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
  | wait _ _ _ _ =>
    unfold LanguageExtra.Call.lower at h
    dsimp only at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
  | ldAcquireSpin _ _ _ =>
    unfold LanguageExtra.Call.lower at h
    dsimp only at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
  | compareExchangeSpin ptr expected replacement mode =>
    cases mode with
    | plain | shmem _ => simp [Call.atomicCasModes] at hmode
    | atomic scope order =>
      unfold LanguageExtra.Call.lower at h
      dsimp only at h
      obtain ⟨addr, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨expv, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨repv, _, h⟩ := Option.bind_eq_some_iff.mp h
      simp only [Option.pure_def] at h
      cases h
      refine ⟨.inr ⟨addr, expv, repv, scope,
        if order.acquires then .acquire else .relaxed,
        if order.releases then .release else .relaxed,
        rfl, rfl, ?_, ?_⟩, trivial, ?_⟩
      · cases order <;> rfl
      · cases order <;> rfl
      · intro ev hev
        simp only [List.map_cons, List.map_nil, List.mem_singleton] at hev
        subst hev; trivial

private theorem mapM_option_mem {α β : Type} {f : α → Option β} {xs : List α} {ys : List β}
    (h : xs.mapM f = some ys) {y : β} (hy : y ∈ ys) : ∃ x ∈ xs, f x = some y := by
  induction xs generalizing ys with
  | nil => simp at h; subst h; cases hy
  | cons x xs ih =>
    rw [List.mapM_cons] at h
    obtain ⟨y0, hy0, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨ys', hys', h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    rcases List.mem_cons.mp hy with rfl | hy'
    · exact ⟨x, List.mem_cons_self .., hy0⟩
    · obtain ⟨x', hx', hfx'⟩ := ih hys' hy'
      exact ⟨x', List.mem_cons_of_mem _ hx', hfx'⟩

/-- Every work item of `lowerW4` is well formed (#828): singletons, the update
and loads of the CTA itself, and the site's own re-entry. -/
private theorem lowerW4_work {args : LaunchArgs} {pc k : Cursor} {state : BlockState}
    {site : CallSite} {work : List Work} (h : lowerW4 args pc state site = some (k, work)) :
    ∀ w ∈ work, w = .code [.site site] ∨ ∃ g : SiteGroup, w = .emit g ∧ g.tail = [] ∧
      (g.head.withinAgent args.agent) := by
  have load (addr : Addr) : ∃ g : SiteGroup, w4Load site addr = .emit g ∧ g.tail = [] ∧
      g.head.withinAgent args.agent := ⟨_, rfl, rfl, trivial⟩
  have bar (e : Event) : ∃ g : SiteGroup, singleton e = .emit g ∧ g.tail = [] ∧
      g.head.withinAgent args.agent := ⟨_, rfl, rfl, trivial⟩
  unfold lowerW4 at h
  split at h
  · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨addr, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      split at h <;> cases h <;> intro w hw
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
        rcases hw with rfl | rfl
        · exact .inr (load addr)
        · exact .inl rfl
      · obtain ⟨e, _, rfl⟩ := List.mem_map.mp hw
        exact .inr (bar e)
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; intro w hw
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with hw | rfl | rfl | rfl
      · obtain ⟨e, _, rfl⟩ := List.mem_map.mp hw
        exact .inr (bar e)
      · exact .inr ⟨_, rfl, rfl, trivial⟩
      · exact .inr (load addr)
      · exact .inl rfl
  · cases h

private theorem lowerSite_validWork {args : LaunchArgs} {pc next : Cursor} {state : BlockState}
    {site : CallSite} {work : List Work}
    (hmode : Call.atomicCasModes site.call = Bool.true)
    (h : lowerSite args pc state site = some (next, work)) :
    next.work = pc.work ∧ ∀ w ∈ work, Work.Valid args.agent w := by
  unfold lowerSite at h
  cases hc : site.call with
  | dl call =>
    simp only [hc] at h
    unfold lowerDL at h
    obtain ⟨res, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases res with
    | scalar _ =>
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
    | address _ =>
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
    | event e =>
      cases h; exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact singleton_valid _ _⟩
    | wait req =>
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; refine ⟨rfl, fun w hw => ?_⟩
      simp only [List.mem_append, List.mem_map, List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with ⟨_, _, rfl⟩ | rfl | rfl
      · exact singleton_valid _ _
      · trivial
      · exact writeCode_valid _ _
    | afterWait _ _ =>
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
    | simt _ _ _ _ => simp at h
  | shmem call =>
    simp only [hc] at h
    unfold lowerShmem at h
    obtain ⟨res, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases res with
    | event e =>
      obtain ⟨w0, hw0, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; refine ⟨rfl, fun w hw => ?_⟩
      simp at hw; subst hw
      unfold shmemEventWork at hw0
      split at hw0
      · split at hw0
        · obtain ⟨_, _, hw0⟩ := Option.bind_eq_some_iff.mp hw0
          split at hw0
          · obtain ⟨_, _, hw0⟩ := Option.bind_eq_some_iff.mp hw0
            cases hw0; exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
          · cases hw0
        · cases hw0
      · cases hw0; exact singleton_valid _ _
    | transfer t =>
      obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; exact ⟨Cursor.recordTransfer_work _ _ _, fun w hw => by simp at hw; subst hw; exact singleton_valid _ _⟩
    | barrier b =>
      cases h; refine ⟨rfl, fun w hw => ?_⟩
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw
      exact singleton_valid _ _
  | shmemThreadZero call =>
    simp only [hc] at h
    obtain ⟨ws, hws, hpair⟩ := Option.map_eq_some_iff.mp h
    cases hpair
    cases ha : args.agent <;> simp only [ha] at hws
    · simp at hws
    · obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
      cases call <;> simp at hws
      all_goals
        obtain ⟨res, _, hws⟩ := Option.bind_eq_some_iff.mp hws
        cases res with | mk _ wl =>
        cases wl with | nil => simp at hws | cons x xs =>
        cases xs with | cons _ _ => simp at hws | nil =>
        cases x with | code _ | iterations _ _ | finishWait _ => simp at hws | emit g =>
        cases g with | mk hd tl rl =>
        cases hd with | ldAcquire _ | threadZero _ _ | atomic _ _ _ => simp at hws | mk ev st =>
        cases st with | some _ => simp at hws | none =>
        cases tl with | cons _ _ => simp at hws | nil =>
        cases rl with | some _ => simp at hws | none =>
        cases hws
        refine ⟨rfl, fun w hw => ?_⟩
        simp at hw; subst hw
        exact ⟨.inl rfl, by simp [SiteEvent.withinAgent, Agent.within, Agent.cta?], fun _ hm => nomatch hm⟩
    · simp at hws
    · simp at hws
  | extra call =>
    simp only [hc] at h hmode
    unfold lowerExtra at h
    split at h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h; refine ⟨rfl, fun w hw => ?_⟩
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw
      exact singleton_valid _ _
    · dsimp only at h
      split at h
      · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        cases h; refine ⟨rfl, fun w hw => ?_⟩
        simp at hw; subst hw
        exact ⟨.inl rfl, trivial, fun _ hm => nomatch hm⟩
      · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨res, hres, h⟩ := Option.bind_eq_some_iff.mp h
        cases res with
        | scalar _ =>
          obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
          cases h; exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
        | unspecified =>
          obtain ⟨_, _, _, rfl, rfl⟩ := lowerWarpPremise_spec h
          exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
        | barrier plan =>
          cases h; refine ⟨rfl, fun w hw => ?_⟩
          obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw
          exact singleton_valid _ _
        | step evs =>
          cases evs with
          | nil => cases h; exact ⟨rfl, fun _ hm => nomatch hm⟩
          | cons e es =>
            cases h; refine ⟨rfl, fun w hw => ?_⟩
            simp at hw; subst hw
            exact lowerExtra_step_valid args.agent hmode hres
        | accesses accs =>
          obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
          obtain ⟨ws, hws, h⟩ := Option.bind_eq_some_iff.mp h
          cases h
          refine ⟨?_, fun w hw => ?_⟩
          · unfold seedInactive; split <;> rfl
          · obtain ⟨⟨i, pos⟩, _, hp⟩ := mapM_option_mem hws hw
            exact projectAccess_valid hp
  | simtParam _ =>
    simp only [hc] at h
    obtain ⟨ws, hws, hpair⟩ := Option.map_eq_some_iff.mp h
    cases hpair
    obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
    cases ha : args.agent <;> simp only [ha] at hws
    · simp at hws
    · simp at hws
    · simp at hws
    · rename_i c g t
      cases g with
      | succ _ => simp at hws
      | zero =>
        obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
        cases hws; exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
  | gridBarrier _ =>
    simp only [hc] at h
    split at h
    · refine ⟨(lowerW4_cursor h).1, fun w hw => ?_⟩
      rcases lowerW4_work h w hw with rfl | ⟨g, rfl, tl, within⟩
      · show Nodes.atomicCasModes [.site site] = Bool.true
        simp [Nodes.atomicCasModes, Node.atomicCasModes, Call.atomicCasModes, hc]
      · exact ⟨.inl tl, within, by simp [tl]⟩
    obtain ⟨ws, hws, hpair⟩ := Option.map_eq_some_iff.mp h
    cases hpair
    obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
    obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
    obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
    cases ha : args.agent <;> simp only [ha] at hws
    · simp at hws
    · obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
      obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
      obtain ⟨_, _, hws⟩ := Option.bind_eq_some_iff.mp hws
      cases hws; refine ⟨rfl, fun w hw => ?_⟩
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with rfl | rfl <;> exact singleton_valid _ _
    · simp at hws
    · simp at hws
  | selectRole reg =>
    simp only [hc] at h
    obtain ⟨lanes, _, hpair⟩ := Option.map_eq_some_iff.mp h
    cases hpair
    exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact writeCode_valid _ _⟩
  | handoff entry =>
    simp only [hc] at h
    obtain ⟨event, _, hpair⟩ := Option.map_eq_some_iff.mp h
    cases hpair
    exact ⟨rfl, fun w hw => by simp at hw; subst hw; exact singleton_valid _ _⟩

private def Advance.Valid (a : Agent) : Advance → Prop
  | .more _ pc => pc.ValidWork a
  | .cut _ g pc => SiteGroup.Valid a g ∧ pc.ValidWork a

private theorem visitSite_valid {a : Agent} {evaluated : Prefix} {pc : Cursor}
    {work : List Work} {adv : Advance}
    (hpc : pc.ValidWork a) (hw : ∀ w ∈ work, Work.Valid a w)
    (h : visitSite evaluated pc work = some adv) : adv.Valid a := by
  induction work generalizing evaluated pc with
  | nil => cases h; exact hpc
  | cons item more ih =>
    cases item with
    | code body =>
      cases body with
      | nil => simp [visitSite] at h
      | cons n ns =>
        cases n with
        | code stmts =>
          cases ns with
          | cons _ _ => simp [visitSite] at h
          | nil =>
            unfold visitSite at h
            obtain ⟨ev', _, h⟩ := Option.bind_eq_some_iff.mp h
            exact ih hpc (fun w hm => hw w (List.mem_cons_of_mem _ hm)) h
        | site _ | loop _ _ _ | branch _ _ _ | atomic _ _ _ _ _ _ => simp [visitSite] at h
    | finishWait id =>
      unfold visitSite at h
      exact ih (by intro w hm; exact hpc w hm) (fun w hm => hw w (List.mem_cons_of_mem _ hm)) h
    | emit g =>
      unfold visitSite at h
      cases h
      exact ⟨hw _ (List.mem_cons_self ..), fun w hm => hw w (List.mem_cons_of_mem _ hm)⟩
    | iterations _ _ => simp [visitSite] at h

private theorem visitIterations_valid {a : Agent} {visit : Prefix → Cursor → Option Advance}
    {body : List Node} {bindings : List Stmt} {evaluated : Prefix} {pc : Cursor} {adv : Advance}
    (hbody : Nodes.atomicCasModes body = Bool.true)
    (hvisit : ∀ p k adv', k.ValidWork a → visit p k = some adv' → adv'.Valid a)
    (hpc : pc.ValidWork a)
    (h : visitIterations visit body bindings evaluated pc = some adv) : adv.Valid a := by
  induction bindings generalizing evaluated pc with
  | nil => cases h; exact hpc
  | cons b rest ih =>
    unfold visitIterations at h
    obtain ⟨ev', _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨adv', hadv', h⟩ := Option.bind_eq_some_iff.mp h
    have hv := hvisit ev' pc adv' hpc hadv'
    cases adv' with
    | more p k => exact ih hv h
    | cut p evt k =>
      cases h
      refine ⟨hv.1, ?_⟩
      intro w hm
      rcases List.mem_append.mp hm with hm | hm
      · exact hv.2 w hm
      · simp only [List.mem_singleton] at hm; subst hm; exact hbody

mutual
private theorem visitNodes_valid {args : LaunchArgs} {body : List Node}
    {evaluated : Prefix} {pc : Cursor} {adv : Advance}
    (hbody : Nodes.atomicCasModes body = Bool.true) (hpc : pc.ValidWork args.agent)
    (h : visitNodes args body evaluated pc = some adv) : adv.Valid args.agent := by
  match body with
  | [] => cases h; exact hpc
  | node :: rest =>
    simp only [Nodes.atomicCasModes, Bool.and_eq_true] at hbody
    unfold visitNodes at h
    obtain ⟨adv', hadv', h⟩ := Option.bind_eq_some_iff.mp h
    have hv := visitNode_valid hbody.1 hpc hadv'
    cases adv' with
    | more p k => exact visitNodes_valid hbody.2 hv h
    | cut p evt k =>
      cases h
      refine ⟨hv.1, ?_⟩
      intro w hm
      rcases List.mem_append.mp hm with hm | hm
      · exact hv.2 w hm
      · simp only [List.mem_singleton] at hm; subst hm; exact hbody.2
termination_by structural body

private theorem visitNode_valid {args : LaunchArgs} {node : Node}
    {evaluated : Prefix} {pc : Cursor} {adv : Advance}
    (hnode : Node.atomicCasModes node = Bool.true) (hpc : pc.ValidWork args.agent)
    (h : visitNode args node evaluated pc = some adv) : adv.Valid args.agent := by
  match node with
  | .code code =>
    unfold visitNode at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; exact hpc
  | .site site =>
    unfold visitNode at h
    obtain ⟨⟨next, work⟩, hlow, h⟩ := Option.bind_eq_some_iff.mp h
    dsimp only at h
    obtain ⟨hnw, hwk⟩ := lowerSite_validWork hnode hlow
    have hnext : next.ValidWork args.agent := fun w hm => hpc w (hnw ▸ hm)
    exact visitSite_valid hnext hwk h
  | .branch cond yes no =>
    simp only [Node.atomicCasModes, Bool.and_eq_true] at hnode
    unfold visitNode at h
    obtain ⟨v, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · exact visitNodes_valid hnode.1 hpc h
    · exact visitNodes_valid hnode.2 hpc h
  | .atomic id numeric shape address value mask =>
    unfold visitNode at h
    obtain ⟨lanes, hlanes, h⟩ := Option.bind_eq_some_iff.mp h
    refine visitSite_valid hpc ?_ h
    intro w hm
    obtain ⟨lane, hlane, rfl⟩ := List.mem_map.mp hm
    cases lane with
    | mk _ _ | ldAcquire _ | atomic _ _ _ => exact ⟨.inl rfl, trivial, fun _ h' => nomatch h'⟩
    | threadZero c ev =>
      -- `liftedLanes` never constructs `.threadZero`.
      exfalso
      unfold liftedLanes atomicLanes at hlanes
      cases address with
      | region _ _ | ptr _ =>
        simp only [AtomicAddress.access] at hlanes
        obtain ⟨_, _, hlanes⟩ := Option.bind_eq_some_iff.mp hlanes
        obtain ⟨_, _, hlanes⟩ := Option.bind_eq_some_iff.mp hlanes
        obtain ⟨_, _, hlanes⟩ := Option.bind_eq_some_iff.mp hlanes
        obtain ⟨_, _, hi⟩ := mapM_option_mem hlanes hlane
        obtain ⟨_, _, hi⟩ := Option.bind_eq_some_iff.mp hi
        cases hi
  | .loop idx bounds body =>
    unfold visitNode at h
    obtain ⟨indices, _, h⟩ := Option.bind_eq_some_iff.mp h
    exact visitIterations_valid hnode (fun _ _ _ hk hv => visitNodes_valid hnode hk hv) hpc h
termination_by structural node
end

private theorem visitWork_valid {args : LaunchArgs} {work : List Work}
    {evaluated : Prefix} {pc : Cursor} {prepared : CutResult}
    (hwork : ∀ w ∈ work, Work.Valid args.agent w)
    (hpc : pc.ValidWork args.agent)
    (h : visitWork args work evaluated pc = some prepared) :
    ∀ group rest, prepared.next = some (group, rest) →
      SiteGroup.Valid args.agent group ∧ rest.ValidWork args.agent := by
  induction work generalizing evaluated pc with
  | nil => cases h; intro _ _ hn; cases hn
  | cons task rest ih =>
    have htask : Work.Valid args.agent task := hwork task (List.mem_cons_self ..)
    have hrest : ∀ w ∈ rest, Work.Valid args.agent w :=
      fun w hm => hwork w (List.mem_cons_of_mem _ hm)
    cases task with
    | code body =>
      unfold visitWork at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      have hv := visitNodes_valid htask hpc hadv
      cases adv with
      | more p k => exact ih hrest hv h
      | cut p evt k =>
        cases h
        intro group rest' hn
        cases hn
        refine ⟨hv.1, ?_⟩
        intro w hm
        rcases List.mem_append.mp hm with hm | hm
        · exact hv.2 w hm
        · exact hrest w hm
    | iterations bindings body =>
      unfold visitWork at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      have hv := visitIterations_valid htask (fun _ _ _ hk hv' => visitNodes_valid htask hk hv') hpc hadv
      cases adv with
      | more p k => exact ih hrest hv h
      | cut p evt k =>
        cases h
        intro group rest' hn
        cases hn
        refine ⟨hv.1, ?_⟩
        intro w hm
        rcases List.mem_append.mp hm with hm | hm
        · exact hv.2 w hm
        · exact hrest w hm
    | emit g =>
      unfold visitWork at h
      cases h
      intro group rest' hn
      cases hn
      exact ⟨htask, hrest⟩
    | finishWait site =>
      unfold visitWork at h
      simp only [bind_pure] at h
      exact ih (pc := { pc with waits := site :: pc.waits }) hrest (fun w hm => hpc w hm) h

/-- Every cut prepared from a cursor with well-formed work produces a valid
`CASGroup`-compatible `SiteGroup` whose events stay within `args.agent`, and
leaves the continuation cursor with well-formed work (#828). -/
theorem Cursor.prepare_validWork {args : LaunchArgs} {pc : Cursor} {state : BlockState}
    {prepared : CutResult} {group : SiteGroup} {rest : Cursor}
    (hvalid : pc.ValidWork args.agent)
    (hp : pc.prepare args state = some prepared)
    (hn : prepared.next = some (group, rest)) :
    SiteGroup.Valid args.agent group ∧ rest.ValidWork args.agent := by
  unfold Cursor.prepare at hp
  obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨entered, _, hp⟩ := Option.bind_eq_some_iff.mp hp
  exact visitWork_valid hvalid (fun _ hm => by cases hm) hp group rest hn

#print axioms Body.start_validWork
#print axioms Cursor.resume_validWork
#print axioms Cursor.prepare_validWork

/-! ## Read-free cursor invariant (`Cursor.ReadFree`, #1047) -/

/-- A statement whose execution reads no memory cells in any block state. -/
def stmtReadFree (st : Stmt) : Prop :=
  ∀ s, (stmtFoot st s).1 = ∅

theorem stmtsFoot_reads_empty_of_readFree {code : List Stmt}
    (h : ∀ st ∈ code, stmtReadFree st) (s : BlockState) :
    (stmtsFoot code s).1 = ∅ := by
  induction code generalizing s with
  | nil => simp [stmtsFoot]
  | cons st rest ih =>
    unfold stmtsFoot
    have hst : (stmtFoot st s).1 = ∅ := h st (List.mem_cons_self ..) s
    cases stepStmt st s with
    | none => simp [Foot.seq, hst]
    | some s' =>
      have hrest := ih (fun x hx => h x (List.mem_cons_of_mem _ hx)) s'
      simp [Foot.seq, hst, hrest]

/-- Distributed calls that lower only to read-free register assignments and
non-returning (`readLane = none`) event emissions. -/
def Call.ReadFree : Call → Prop
  | .dl _ => True
  | .simtParam _ => True
  | .selectRole _ => True
  | .handoff _ => True
  | .extra .laneid => True
  | .extra (.shuffle ..) => True
  | .extra .barrier => True
  | .extra (.compareExchangeSpin ..) => True
  | .extra (.wait ..) => True
  | .extra (.ldAcquireSpin ..) => True
  | .extra (.memory _ _ _ (.store _)) => True
  | _ => False

mutual
def Node.ReadFree : Node → Prop
  | .code stmts => ∀ st ∈ stmts, stmtReadFree st
  | .site s => s.call.ReadFree
  | .loop _ _ body => Nodes.ReadFree body
  | .branch _ yes no => Nodes.ReadFree yes ∧ Nodes.ReadFree no
  | .atomic .. => False

def Nodes.ReadFree : List Node → Prop
  | [] => True
  | n :: rest => Node.ReadFree n ∧ Nodes.ReadFree rest
end

def Work.ReadFree : Work → Prop
  | .code body => Nodes.ReadFree body
  | .iterations bindings body => (∀ st ∈ bindings, stmtReadFree st) ∧ Nodes.ReadFree body
  | .emit g => g.readLane = none
  | .finishWait _ => True

/-- A cursor whose pending work reads no memory cells and carries no returned
register (`returned = none`). -/
def Cursor.ReadFree (pc : Cursor) : Prop :=
  pc.returned = none ∧ ∀ w ∈ pc.work, w.ReadFree

theorem Body.start_readFree {body : Body} (h : Nodes.ReadFree body.nodes) :
    body.start.ReadFree := by
  refine ⟨rfl, fun w hw => ?_⟩
  simp only [Body.start, List.mem_singleton] at hw
  subst hw
  exact h

theorem Cursor.resume_readFree {pc : Cursor} {g : SiteGroup} (hr : g.readLane = none)
    (vs : List (Option MemCell)) :
    (pc.resume g vs).ReadFree ↔ pc.ReadFree := by
  simp [Cursor.resume, hr]

private theorem intOrNatResult_readFree {site : CallSite} {v : Int} {st : Stmt}
    (h : intOrNatResult site v = some st) : stmtReadFree st := by
  unfold intOrNatResult at h
  obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases hdt : dest.dtype <;> simp only [hdt] at h <;> first
    | (cases h; done)
    | (cases h; intro s; simp [stmtFoot, opReads])
    | (split at h <;> cases h; intro s; simp [stmtFoot, opReads])

private theorem scalarResult_readFree {site : CallSite} {n : Nat} {st : Stmt}
    (h : scalarResult site n = some st) : stmtReadFree st := by
  unfold scalarResult at h
  obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  intro s; simp [stmtFoot, opReads]

private theorem copyResult_readFree {site : CallSite} {src : Syntax} {st : Stmt}
    (h : copyResult site src = some st) : stmtReadFree st := by
  unfold copyResult at h
  obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨reg, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  intro s; simp [stmtFoot, opReads]

private theorem pointerResult_readFree {args : LaunchArgs} {site : CallSite} {addr : Addr} {st : Stmt}
    (h : pointerResult args site addr = some st) : stmtReadFree st := by
  unfold pointerResult at h
  obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  intro s; simp [stmtFoot, opReads]

private theorem writeCode_readFree {st : Stmt} (h : stmtReadFree st) : (writeCode st).ReadFree :=
  ⟨fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact h, trivial⟩

private theorem singleton_readFree (e : Event) : (singleton e).ReadFree := rfl

private theorem lowerDL_readFree {args : LaunchArgs} {pc pc' : Cursor} {state : BlockState}
    {site : CallSite} {call : DL.Call} {work : List Work}
    (hpc : pc.ReadFree)
    (h : lowerDL args pc state site call = some (pc', work)) :
    pc'.ReadFree ∧ ∀ w ∈ work, w.ReadFree := by
  unfold lowerDL at h
  obtain ⟨res, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases res with
  | scalar n =>
    obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨hpc, fun w hw => ?_⟩
    simp only [List.mem_singleton] at hw; subst hw
    exact writeCode_readFree (scalarResult_readFree hst)
  | address p =>
    obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨hpc, fun w hw => ?_⟩
    simp only [List.mem_singleton] at hw; subst hw
    exact writeCode_readFree (pointerResult_readFree hst)
  | event e =>
    cases h
    refine ⟨hpc, fun w hw => ?_⟩
    simp only [List.mem_singleton] at hw; subst hw
    exact singleton_readFree e
  | wait req =>
    obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨hpc, fun w hw => ?_⟩
    rcases List.mem_append.mp hw with hw | hw
    · obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw
      exact singleton_readFree _
    · rcases List.mem_cons.mp hw with rfl | hw
      · trivial
      · simp only [List.mem_singleton] at hw; subst hw
        exact writeCode_readFree (scalarResult_readFree hst)
  | afterWait src _ =>
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨hpc, fun w hw => ?_⟩
    simp only [List.mem_singleton] at hw; subst hw
    exact writeCode_readFree (copyResult_readFree hst)
  | simt _ _ _ _ => cases h

private theorem list_mapM_forall {α β : Type _} {f : α → Option β} {P : β → Prop}
    {xs : List α} {ys : List β} (hm : xs.mapM f = some ys)
    (hf : ∀ x ∈ xs, ∀ y, f x = some y → P y) : ∀ y ∈ ys, P y := by
  induction xs generalizing ys with
  | nil => simp at hm; subst hm; intro _ h; cases h
  | cons x xs ih =>
    rw [List.mapM_cons] at hm
    obtain ⟨y, hy, hm⟩ := Option.bind_eq_some_iff.mp hm
    obtain ⟨ys', hys', hret⟩ := Option.bind_eq_some_iff.mp hm
    simp only [Pure.pure, Option.some.injEq] at hret
    subst hret
    intro z hz
    rcases List.mem_cons.mp hz with rfl | hz'
    · exact hf x (List.mem_cons_self ..) _ hy
    · exact ih hys' (fun a ha => hf a (List.mem_cons_of_mem _ ha)) z hz'

private theorem projectAccess_store_readFree {args : LaunchArgs} {site : CallSite} {last : Bool}
    {a : LanguageExtra.AccessPlan MemCell} {v : MemCell} {w : Work}
    (hop : a.op = .store v) (hp : projectAccess args site last a = some w) : w.ReadFree := by
  unfold projectAccess at hp
  obtain ⟨reading, _, hp⟩ := Option.bind_eq_some_iff.mp hp
  rw [hop] at hp
  dsimp only at hp
  cases reading with
  | none =>
    simp only [Bind.bind, Option.bind, Option.some.injEq] at hp
    subst hp; rfl
  | some r =>
    cases r with
    | nvshmem _ =>
      simp only [Bind.bind, Option.bind] at hp
      cases hp
    | int32 | int64 =>
      obtain ⟨val, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      simp only [Option.some.injEq] at hp
      subst hp; rfl

open private evalAddr evalOp from VeriTile.Dist.Frontend.TritonDist.LanguageExtra in
private theorem lower_memory_store_ops {ctx : LanguageExtra.Context MemCell}
    {ptr : Syntax} {mask : Option Syntax} {mode : Mode} {val : Syntax}
    {accesses : List (LanguageExtra.AccessPlan MemCell)}
    (hres : (LanguageExtra.Call.memory ptr mask mode (.store val)).lower ctx = some (.accesses accesses)) :
    ∀ p ∈ accesses, ∃ v, p.op = .store v := by
  unfold LanguageExtra.Call.lower at hres
  dsimp only at hres
  obtain ⟨count, _, hres⟩ := Option.bind_eq_some_iff.mp hres
  have hbody : ∀ (active : List Bool),
      (do
        guard (active.length = count)
        let lanes := active.zipIdx.filterMap fun (enabled, i) => if enabled then some i else none
        let plans ← lanes.mapM fun lane => do
          return ⟨lane, ← evalAddr ctx ptr lane, mode, ← evalOp ctx lane (.store val)⟩
        return LanguageExtra.Result.accesses plans) = some (.accesses accesses) →
      ∀ p ∈ accesses, ∃ v, p.op = .store v := by
    intro active hact
    obtain ⟨_, _, hact⟩ := Option.bind_eq_some_iff.mp hact
    obtain ⟨plans, hmap, hret⟩ := Option.bind_eq_some_iff.mp hact
    simp only [Pure.pure, Option.some.injEq, LanguageExtra.Result.accesses.injEq] at hret
    subst hret
    exact list_mapM_forall hmap fun lane _ p hp => by
      obtain ⟨addr, _, hp⟩ := Option.bind_eq_some_iff.mp hp
      obtain ⟨opv, hopv, hp⟩ := Option.bind_eq_some_iff.mp hp
      simp only [Pure.pure, Option.some.injEq] at hp
      subst hp
      change (ctx.evalValue val lane).map .store = some opv at hopv
      obtain ⟨v, _, hv⟩ := Option.map_eq_some_iff.mp hopv
      exact ⟨v, hv.symm⟩
  cases mask with
  | some maskSrc =>
    dsimp only at hres
    obtain ⟨active, _, hres⟩ := Option.bind_eq_some_iff.mp hres
    exact hbody active hres
  | none =>
    exact hbody (List.replicate count Bool.true) hres

private theorem lowerSite_readFree {args : LaunchArgs} {pc pc' : Cursor} {state : BlockState}
    {site : CallSite} {work : List Work}
    (hcall : site.call.ReadFree) (hpc : pc.ReadFree)
    (h : lowerSite args pc state site = some (pc', work)) :
    pc'.ReadFree ∧ ∀ w ∈ work, w.ReadFree := by
  cases hc : site.call with
  | dl call =>
    simp only [lowerSite, hc] at h
    exact lowerDL_readFree hpc h
  | simtParam width =>
    simp only [lowerSite, hc, Option.map_eq_some_iff] at h
    obtain ⟨w, hw, hpair⟩ := h
    cases hpair
    obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
    cases hag : args.agent <;> rw [hag] at hw <;> try cases hw
    rename_i c g t
    cases g with
    | zero =>
      obtain ⟨st, hst, hw⟩ := Option.bind_eq_some_iff.mp hw
      cases hw
      refine ⟨hpc, fun x hx => ?_⟩
      simp only [List.mem_singleton] at hx; subst hx
      exact writeCode_readFree (scalarResult_readFree hst)
    | succ _ => cases hw
  | extra call =>
    simp only [Call.ReadFree, hc] at hcall
    simp only [lowerSite, hc] at h
    unfold lowerExtra at h
    split at h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
      refine ⟨hpc, fun w hw => ?_⟩
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw
      exact singleton_readFree _
    · dsimp only at h
      split at h
      · obtain ⟨wait, _, h⟩ := Option.bind_eq_some_iff.mp h
        cases h
        refine ⟨hpc, fun w hw => ?_⟩
        simp only [List.mem_singleton] at hw; subst hw; rfl
      · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨res, hres, h⟩ := Option.bind_eq_some_iff.mp h
        cases res with
        | scalar n =>
          obtain ⟨st, hst, h⟩ := Option.bind_eq_some_iff.mp h
          cases h
          refine ⟨hpc, fun w hw => ?_⟩
          simp only [List.mem_singleton] at hw; subst hw
          exact writeCode_readFree (scalarResult_readFree hst)
        | unspecified =>
          obtain ⟨_, st, hst, rfl, rfl⟩ := lowerWarpPremise_spec h
          refine ⟨hpc, fun w hw => ?_⟩
          simp only [List.mem_singleton] at hw; subst hw
          exact writeCode_readFree (intOrNatResult_readFree hst)
        | barrier plan =>
          cases h
          refine ⟨hpc, fun w hw => ?_⟩
          obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw
          exact singleton_readFree _
        | step es =>
          cases es with
          | nil => cases h; exact ⟨hpc, fun _ hm => nomatch hm⟩
          | cons e rest =>
            cases h
            refine ⟨hpc, fun w hw => ?_⟩
            simp only [List.mem_singleton] at hw; subst hw; rfl
        | accesses accesses =>
          cases call with
          | barrier =>
            unfold LanguageExtra.Call.lower at hres
            cases hag : args.agent <;> simp only [hag] at hres
            · cases hres
            · cases hres
            · cases hres
            · obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
              obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
              cases hres
          | compareExchangeSpin _ _ _ _ =>
            unfold LanguageExtra.Call.lower at hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            cases hres
          | wait _ _ _ _ =>
            unfold LanguageExtra.Call.lower at hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            cases hres
          | ldAcquireSpin _ _ _ =>
            unfold LanguageExtra.Call.lower at hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            cases hres
          | memory ptr mask mode op =>
            cases op with
            | store val =>
              have hstore := lower_memory_store_ops hres
              obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
              obtain ⟨work', hmapW, h⟩ := Option.bind_eq_some_iff.mp h
              cases h
              have hpc' : (seedInactive args site accesses pc).ReadFree := by
                unfold seedInactive
                cases site.dest <;> cases accesses <;> exact hpc
              refine ⟨hpc', list_mapM_forall hmapW fun item _ w hw => ?_⟩
              have hmem : accesses.toArray[item.1] ∈ accesses := by
                simp [List.getElem_mem]
              obtain ⟨v, hv⟩ := hstore _ hmem
              exact projectAccess_store_readFree hv hw
            | load | add _ | compareExchange _ _ => cases hcall
          | tid _ | membar =>
            cases hcall
          | laneid =>
            simp [LanguageExtra.Call.lower] at hres
          | shuffle _ _ _ _ =>
            unfold LanguageExtra.Call.lower at hres
            dsimp only at hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            obtain ⟨_, _, hres⟩ := Option.bind_eq_some_iff.mp hres
            cases hres
  | selectRole reg =>
    simp only [lowerSite, hc, Option.map_eq_some_iff] at h
    obtain ⟨lanes, _, hpair⟩ := h
    cases hpair
    refine ⟨hpc, fun w hw => ?_⟩
    simp only [List.mem_singleton] at hw; subst hw
    exact writeCode_readFree (fun s => by simp [stmtFoot, opReads])
  | handoff entry =>
    simp only [lowerSite, hc, Option.map_eq_some_iff] at h
    obtain ⟨ev, _, hpair⟩ := h
    cases hpair
    refine ⟨hpc, fun w hw => ?_⟩
    simp only [List.mem_singleton] at hw; subst hw
    exact singleton_readFree _
  | shmem _ | shmemThreadZero _ | gridBarrier _ =>
    simp only [Call.ReadFree, hc] at hcall

private theorem prefix_run_code {evaluated next : Prefix} {code : List Stmt}
    (h : evaluated.run code = some next) :
    next.code = evaluated.code ++ code := by
  unfold Prefix.run at h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  rfl

private theorem iterationBindings_readFree {state : BlockState} {index : RegName}
    {bounds : LoopBounds} {stmts : List Stmt}
    (h : iterationBindings state index bounds = some stmts) :
    ∀ st ∈ stmts, stmtReadFree st := by
  cases bounds with
  | counted stop =>
    unfold iterationBindings at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    intro st hmem
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hmem
    intro s; simp [stmtFoot, opReads]
  | natRange start stop stride =>
    unfold iterationBindings at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    intro st hmem
    unfold natBindings at hmem
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hmem
    intro s; simp [stmtFoot, opReads]
  | intRange start stop stride =>
    unfold iterationBindings at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    intro st hmem
    unfold intBindings at hmem
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hmem
    intro s; simp [stmtFoot, opReads]

private def Advance.ReadFree : Advance → Prop
  | .more p k => (∀ st ∈ p.code, stmtReadFree st) ∧ k.ReadFree
  | .cut p g k => (∀ st ∈ p.code, stmtReadFree st) ∧ g.readLane = none ∧ k.ReadFree

private theorem visitSite_readFree {evaluated : Prefix} {pc : Cursor}
    {work : List Work} {adv : Advance}
    (hcode : ∀ st ∈ evaluated.code, stmtReadFree st)
    (hpc : pc.ReadFree)
    (hwork : ∀ w ∈ work, w.ReadFree)
    (h : visitSite evaluated pc work = some adv) :
    adv.ReadFree := by
  induction work generalizing evaluated pc with
  | nil =>
    cases h
    exact ⟨hcode, hpc⟩
  | cons first more ih =>
    have hfirst : first.ReadFree := hwork first (List.mem_cons_self ..)
    have hmore : ∀ w ∈ more, w.ReadFree := fun w hm => hwork w (List.mem_cons_of_mem _ hm)
    cases first with
    | code body =>
      cases body with
      | nil => cases h
      | cons n tail =>
        cases n with
        | code stmts =>
          cases tail with
          | nil =>
            unfold visitSite at h
            obtain ⟨next, hrun, h⟩ := Option.bind_eq_some_iff.mp h
            have hcode' : ∀ st ∈ next.code, stmtReadFree st := by
              rw [prefix_run_code hrun]
              intro st hm
              rcases List.mem_append.mp hm with hm | hm
              · exact hcode st hm
              · exact hfirst.1 st hm
            exact ih hcode' hpc hmore h
          | cons _ _ => cases h
        | site _ | branch _ _ _ | loop _ _ _ | atomic _ _ _ _ _ _ => cases h
    | finishWait id =>
      unfold visitSite at h
      exact ih (pc := { pc with waits := id :: pc.waits }) hcode hpc hmore h
    | emit g =>
      cases h
      exact ⟨hcode, hfirst, hpc.1, hmore⟩
    | iterations _ _ => cases h

private theorem visitIterations_readFree
    {visit : Prefix → Cursor → Option Advance}
    {bindings : List Stmt} {body : List Node} {evaluated : Prefix} {pc : Cursor} {adv : Advance}
    (hcode : ∀ st ∈ evaluated.code, stmtReadFree st)
    (hbind : ∀ st ∈ bindings, stmtReadFree st)
    (hbody : Nodes.ReadFree body)
    (hvisit : ∀ (p : Prefix) (c : Cursor) (a : Advance),
      (∀ st ∈ p.code, stmtReadFree st) → c.ReadFree → visit p c = some a → a.ReadFree)
    (hpc : pc.ReadFree)
    (h : visitIterations visit body bindings evaluated pc = some adv) :
    adv.ReadFree := by
  induction bindings generalizing evaluated pc with
  | nil =>
    cases h
    exact ⟨hcode, hpc⟩
  | cons binding rest ih =>
    have hb : stmtReadFree binding := hbind binding (List.mem_cons_self ..)
    have hrest : ∀ st ∈ rest, stmtReadFree st := fun st hm => hbind st (List.mem_cons_of_mem _ hm)
    unfold visitIterations at h
    obtain ⟨nextState, hrun, h⟩ := Option.bind_eq_some_iff.mp h
    have hcode' : ∀ st ∈ nextState.code, stmtReadFree st := by
      rw [prefix_run_code hrun]
      intro st hm
      rcases List.mem_append.mp hm with hm | hm
      · exact hcode st hm
      · simp only [List.mem_singleton] at hm; subst hm; exact hb
    obtain ⟨stepAdv, hstep, h⟩ := Option.bind_eq_some_iff.mp h
    have hstepRF := hvisit nextState pc stepAdv hcode' hpc hstep
    cases stepAdv with
    | more p k => exact ih hstepRF.1 hrest hstepRF.2 h
    | cut p g k =>
      cases h
      refine ⟨hstepRF.1, hstepRF.2.1, hstepRF.2.2.1, fun w hw => ?_⟩
      rcases List.mem_append.mp hw with hw | hw
      · exact hstepRF.2.2.2 w hw
      · simp only [List.mem_singleton] at hw; subst hw; exact ⟨hrest, hbody⟩

mutual
private theorem visitNodes_readFree {args : LaunchArgs} {nodes : List Node}
    {evaluated : Prefix} {pc : Cursor} {adv : Advance}
    (hcode : ∀ st ∈ evaluated.code, stmtReadFree st)
    (hnodes : Nodes.ReadFree nodes)
    (hpc : pc.ReadFree)
    (h : visitNodes args nodes evaluated pc = some adv) :
    adv.ReadFree := by
  cases nodes with
  | nil => cases h; exact ⟨hcode, hpc⟩
  | cons node rest =>
    obtain ⟨hnode, hrest⟩ := hnodes
    unfold visitNodes at h
    obtain ⟨stepAdv, hstep, h⟩ := Option.bind_eq_some_iff.mp h
    have hstepRF := visitNode_readFree hcode hnode hpc hstep
    cases stepAdv with
    | more p k => exact visitNodes_readFree hstepRF.1 hrest hstepRF.2 h
    | cut p g k =>
      cases h
      refine ⟨hstepRF.1, hstepRF.2.1, hstepRF.2.2.1, fun w hw => ?_⟩
      rcases List.mem_append.mp hw with hw | hw
      · exact hstepRF.2.2.2 w hw
      · simp only [List.mem_singleton] at hw; subst hw; exact hrest
termination_by structural nodes

private theorem visitNode_readFree {args : LaunchArgs} {node : Node}
    {evaluated : Prefix} {pc : Cursor} {adv : Advance}
    (hcode : ∀ st ∈ evaluated.code, stmtReadFree st)
    (hnode : Node.ReadFree node)
    (hpc : pc.ReadFree)
    (h : visitNode args node evaluated pc = some adv) :
    adv.ReadFree := by
  cases node with
  | code stmts =>
    unfold visitNode at h
    obtain ⟨next, hrun, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨?_, hpc⟩
    rw [prefix_run_code hrun]
    intro st hm
    rcases List.mem_append.mp hm with hm | hm
    · exact hcode st hm
    · exact hnode st hm
  | atomic _ _ _ _ _ _ => cases hnode
  | site s =>
    unfold visitNode at h
    obtain ⟨⟨pc', work⟩, hlow, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨hpc', hworkRF⟩ := lowerSite_readFree hnode hpc hlow
    exact visitSite_readFree hcode hpc' hworkRF h
  | branch cond yes no =>
    unfold visitNode at h
    obtain ⟨flag, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · exact visitNodes_readFree hcode hnode.1 hpc h
    · exact visitNodes_readFree hcode hnode.2 hpc h
  | loop idx bounds body =>
    unfold visitNode at h
    obtain ⟨indices, hind, h⟩ := Option.bind_eq_some_iff.mp h
    exact visitIterations_readFree hcode (iterationBindings_readFree hind) hnode
      (fun _ _ _ hc hk hvn => visitNodes_readFree hc hnode hk hvn) hpc h
termination_by structural node
end

private theorem visitWork_readFree {args : LaunchArgs} {work : List Work}
    {evaluated : Prefix} {pc : Cursor} {prepared : CutResult}
    (hcode : ∀ st ∈ evaluated.code, stmtReadFree st)
    (hwork : ∀ w ∈ work, w.ReadFree)
    (hpc : pc.ReadFree)
    (h : visitWork args work evaluated pc = some prepared) :
    (∀ st ∈ prepared.evaluated.code, stmtReadFree st) ∧
    ∀ group rest, prepared.next = some (group, rest) →
      group.readLane = none ∧ rest.ReadFree := by
  induction work generalizing evaluated pc with
  | nil =>
    cases h
    exact ⟨hcode, fun _ _ hn => nomatch hn⟩
  | cons task rest ih =>
    have htask : task.ReadFree := hwork task (List.mem_cons_self ..)
    have hrest : ∀ w ∈ rest, w.ReadFree := fun w hm => hwork w (List.mem_cons_of_mem _ hm)
    cases task with
    | code body =>
      unfold visitWork at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      have hrf := visitNodes_readFree hcode htask hpc hadv
      cases adv with
      | more p k => exact ih hrf.1 hrest hrf.2 h
      | cut p g k =>
        cases h
        refine ⟨hrf.1, fun group rest' hn => ?_⟩
        cases hn
        refine ⟨hrf.2.1, hrf.2.2.1, fun w hm => ?_⟩
        rcases List.mem_append.mp hm with hm | hm
        · exact hrf.2.2.2 w hm
        · exact hrest w hm
    | iterations bindings body =>
      unfold visitWork at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      have hrf := visitIterations_readFree hcode htask.1 htask.2
        (fun _ _ _ hc hk hvn => visitNodes_readFree hc htask.2 hk hvn) hpc hadv
      cases adv with
      | more p k => exact ih hrf.1 hrest hrf.2 h
      | cut p g k =>
        cases h
        refine ⟨hrf.1, fun group rest' hn => ?_⟩
        cases hn
        refine ⟨hrf.2.1, hrf.2.2.1, fun w hm => ?_⟩
        rcases List.mem_append.mp hm with hm | hm
        · exact hrf.2.2.2 w hm
        · exact hrest w hm
    | emit g =>
      unfold visitWork at h
      cases h
      refine ⟨hcode, fun group rest' hn => ?_⟩
      cases hn
      exact ⟨htask, hpc.1, hrest⟩
    | finishWait site =>
      unfold visitWork at h
      dsimp only at h
      obtain ⟨p', hp', h⟩ := Option.bind_eq_some_iff.mp h
      cases h
      exact ih (pc := { pc with waits := site :: pc.waits }) hcode hrest hpc hp'

/-- Every cut prepared from a `Cursor.ReadFree` cursor evaluates only read-free
statements (`(stmtsFoot cut.evaluated.code s).1 = ∅`), emits only non-returning
groups (`group.readLane = none`), and leaves the continuation cursor `ReadFree` (#1047). -/
theorem Cursor.prepare_readFree {args : LaunchArgs} {pc : Cursor} {state : BlockState}
    {prepared : CutResult}
    (hrf : pc.ReadFree) (hp : pc.prepare args state = some prepared) :
    (∀ s, (stmtsFoot prepared.evaluated.code s).1 = ∅) ∧
    ∀ group rest, prepared.next = some (group, rest) →
      group.readLane = none ∧ rest.ReadFree := by
  unfold Cursor.prepare at hp
  obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
  obtain ⟨entered, _, hp⟩ := Option.bind_eq_some_iff.mp hp
  have hvw := visitWork_readFree (pc := { pc with work := [], returned := none })
    (fun _ hm => False.elim (List.not_mem_nil hm)) hrf.2
    ⟨rfl, fun _ hm => False.elim (List.not_mem_nil hm)⟩ hp
  exact ⟨fun s => stmtsFoot_reads_empty_of_readFree hvw.1 s, hvw.2⟩

#print axioms Body.start_readFree
#print axioms Cursor.resume_readFree
#print axioms Cursor.prepare_readFree

/-! ### Read-back of cut nodes and the cursor's sequential run (#46, F2)

A node list without call sites reads back as upstream statements: an atomic
node as the base atomic on its registers, a lifted loop as `forRangeDyn` or
`forRangeInt` on its bound registers, and a lifted branch as `ifThenElse` on
its condition register. `Cursor.prepare_workRuns` relates one preparation of
the cursor to that read-back. The sequential run of `agentProgram` chains it in
`VeriTile/Staging/Dist/TritonDistProgram.lean`. -/

/-- The upstream loop of a lifted loop node, on its bound registers. -/
def LoopBounds.readBack (index : RegName) (body : List Stmt) : LoopBounds → Stmt
  | .counted stop => .forRangeDyn index (.constNat 0) (.ref .nat [] stop) (.constNat 1) body
  | .natRange start stop step =>
    .forRangeDyn index (.ref .nat [] start) (.ref .nat [] stop) (.ref .nat [] step) body
  | .intRange start stop step =>
    .forRangeInt index (.ref .int [] start) (.ref .int [] stop) (.ref .nat [] step) body

mutual
/-- The upstream statements of a node. A call site has none. -/
def Node.readBack : Node → Option (List Stmt)
  | .code stmts => some stmts
  | .site _ => none
  | .loop index bounds body => (Nodes.readBack body).map fun stmts => [bounds.readBack index stmts]
  | .branch condition yes no => do
    return [.ifThenElse (.ref .bool [] condition) (← Nodes.readBack yes) (← Nodes.readBack no)]
  | @Node.atomic _ dtype numeric shape address value mask =>
    some [.atomicAdd numeric shape (address.access shape) (.ref dtype shape value) (liftedMask shape mask)]

def Nodes.readBack : List Node → Option (List Stmt)
  | [] => some []
  | node :: rest => do return (← node.readBack) ++ (← Nodes.readBack rest)
end

/-- One fired lane update on the block view of agent `a`: the update applied
at the cell its address names. -/
def SiteEvent.LaneStep (a : Agent) (e : SiteEvent) (b b' : BlockState) : Prop :=
  ∃ n i mode op, e = .atomic (ViewName.address a n i) mode op ∧
    b' = { b with mem := fun n' i' => if n' = n ∧ i' = i then op.apply (b.mem n i) else b.mem n' i' }

/-- The upstream meaning of remaining cursor work, run by agent `a` from block
state `b` to `b'`: code and iterations by `stepStmts` of their read-back, an
issued lane by its update. -/
inductive WorkRuns (a : Agent) : List Work → BlockState → BlockState → Prop
  | nil (b : BlockState) : WorkRuns a [] b b
  | code {nodes : List Node} {w : List Work} {stmts : List Stmt} {b m b' : BlockState}
      (read : Nodes.readBack nodes = some stmts) (run : stepStmts stmts b = some m)
      (rest : WorkRuns a w m b') : WorkRuns a (.code nodes :: w) b b'
  | iterations {bindings : List Stmt} {body : List Node} {w : List Work} {stmts : List Stmt}
      {b m b' : BlockState} (read : Nodes.readBack body = some stmts)
      (run : stepStmts (bindings.flatMap (· :: stmts)) b = some m)
      (rest : WorkRuns a w m b') : WorkRuns a (.iterations bindings body :: w) b b'
  | lane {g : SiteGroup} {w : List Work} {b m b' : BlockState}
      (fire : g.head.LaneStep a b m) (rest : WorkRuns a w m b') : WorkRuns a (.emit g :: w) b b'

theorem WorkRuns.split {a : Agent} {x : List Work} :
    ∀ {w : List Work} {b b' : BlockState}, WorkRuns a (w ++ x) b b' →
      ∃ m, WorkRuns a w b m ∧ WorkRuns a x m b'
  | [], b, _, h => ⟨b, .nil b, h⟩
  | _ :: _, _, _, h => by
    cases h with
    | code read run rest =>
      obtain ⟨m, h1, h2⟩ := WorkRuns.split rest
      exact ⟨m, .code read run h1, h2⟩
    | iterations read run rest =>
      obtain ⟨m, h1, h2⟩ := WorkRuns.split rest
      exact ⟨m, .iterations read run h1, h2⟩
    | lane fire rest =>
      obtain ⟨m, h1, h2⟩ := WorkRuns.split rest
      exact ⟨m, .lane fire h1, h2⟩

/-- Work that has a read-back: code and loop bodies without call sites, and
single lane updates of agent `a`. -/
def Work.ReadsBack (a : Agent) : Work → Prop
  | .code body | .iterations _ body => ∃ stmts, Nodes.readBack body = some stmts
  | .emit g => g.tail = [] ∧ g.readLane = none ∧
      ∃ n i mode op, g.head = .atomic (ViewName.address a n i) mode op
  | .finishWait _ => False

/-- The lanes of a lifted atomic, fired in order, give upstream `stepStmt` of
the atomic on its registers. `laneAgreement_of_identity` proves it under the
identity lane order. -/
def LaneAgreement (args : LaunchArgs) : Prop :=
  ∀ (id : Nat) {dtype : TileDType} (numeric : NumericDType dtype) (shape : TileShape)
    (address : AtomicAddress dtype) (value : RegName) (mask : Option RegName)
    {b b' : BlockState} {lanes : List SiteEvent},
    liftedLanes args id numeric shape address value mask b = some lanes →
    WorkRuns args.agent (lanes.map fun e => .emit { head := e }) b b' →
    stepStmt (.atomicAdd numeric shape (address.access shape) (.ref dtype shape value)
      (liftedMask shape mask)) b = some b'

/-- Every update of a lifted atomic is a lane of the issuing agent. -/
theorem liftedLanes_lane {args : LaunchArgs} {site : Nat} {dtype : TileDType}
    {numeric : NumericDType dtype} {shape : TileShape} {address : AtomicAddress dtype}
    {value : RegName} {mask : Option RegName} {state : BlockState} {lanes : List SiteEvent}
    (h : liftedLanes args site numeric shape address value mask state = some lanes) :
    ∀ e ∈ lanes, ∃ n i mode op, e = .atomic (ViewName.address args.agent n i) mode op := by
  intro e he
  simp only [liftedLanes, atomicLanes, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨_, _, _, _, _, _, hmap⟩ := h
  obtain ⟨x, _, hx⟩ := mapM_option_mem hmap he
  simp only [Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq] at hx
  obtain ⟨_, _, rfl⟩ := hx
  exact ⟨_, _, _, _, rfl⟩

private theorem stepStmts_single (st : Stmt) (s : BlockState) : stepStmts [st] s = stepStmt st s := by
  rw [stepStmts]
  cases stepStmt st s <;> simp

/-- The cut property of a visitor: a cut at the lane `g` with continuation work
`work`, after the lane's update, finishes the statements `stmts` started at
`start` and then continues with any further work. -/
private def CutRuns (a : Agent) (stmts : List Stmt) (start cut : BlockState) (g : SiteGroup)
    (work : List Work) : Prop :=
  (Work.emit g).ReadsBack a ∧ (∀ x ∈ work, x.ReadsBack a) ∧
    ∀ m X b', g.head.LaneStep a cut m → WorkRuns a (work ++ X) m b' →
      ∃ q, stepStmts stmts start = some q ∧ WorkRuns a X q b'

private theorem CutRuns.prefix {a : Agent} {s1 s2 : List Stmt} {start mid cut : BlockState}
    {g : SiteGroup} {work : List Work} (run : stepStmts s1 start = some mid)
    (h : CutRuns a s2 mid cut g work) : CutRuns a (s1 ++ s2) start cut g work := by
  obtain ⟨hg, hw, hrun⟩ := h
  refine ⟨hg, hw, fun m X b' fire rest => ?_⟩
  obtain ⟨q, hq, hX⟩ := hrun m X b' fire rest
  exact ⟨q, stepStmts.append_some_iff.mpr ⟨mid, run, hq⟩, hX⟩

private theorem CutRuns.suffix {a : Agent} {s1 s2 : List Stmt} {start cut : BlockState}
    {g : SiteGroup} {work : List Work} {t : Work} (h : CutRuns a s1 start cut g work)
    (ht : t.ReadsBack a)
    (next : ∀ q X b', WorkRuns a (t :: X) q b' → ∃ q', stepStmts s2 q = some q' ∧ WorkRuns a X q' b') :
    CutRuns a (s1 ++ s2) start cut g (work ++ [t]) := by
  obtain ⟨hg, hw, hrun⟩ := h
  refine ⟨hg, fun x hx => ?_, fun m X b' fire rest => ?_⟩
  · rcases List.mem_append.mp hx with hx | hx
    · exact hw x hx
    · rw [List.mem_singleton.mp hx]; exact ht
  · rw [List.append_assoc, List.singleton_append] at rest
    obtain ⟨q, hq, hX⟩ := hrun m _ b' fire rest
    obtain ⟨q', hq', hX'⟩ := next q X b' hX
    exact ⟨q', stepStmts.append_some_iff.mpr ⟨q, hq, hq'⟩, hX'⟩

private theorem CutRuns.congr {a : Agent} {s1 s2 : List Stmt} {start cut : BlockState}
    {g : SiteGroup} {work : List Work} (same : stepStmts s1 start = stepStmts s2 start)
    (h : CutRuns a s1 start cut g work) : CutRuns a s2 start cut g work := by
  obtain ⟨hg, hw, hrun⟩ := h
  exact ⟨hg, hw, fun m X b' fire rest => by
    obtain ⟨q, hq, hX⟩ := hrun m X b' fire rest
    exact ⟨q, same ▸ hq, hX⟩⟩

/-- A visitor started on an empty work list without call sites: a run to the
end is `stepStmts stmts`, and a cut satisfies `CutRuns`. -/
private def VisitSim (a : Agent) (stmts : List Stmt) (visit : Prefix → Cursor → Option Advance) : Prop :=
  ∀ p pc, pc.work = [] →
    (∀ p' k, visit p pc = some (.more p' k) → k = pc ∧ stepStmts stmts p.state = some p'.state) ∧
    (∀ p' g k, visit p pc = some (.cut p' g k) → CutRuns a stmts p.state p'.state g k.work)

private theorem prefix_run_state {p p' : Prefix} {code : List Stmt} (h : p.run code = some p') :
    stepStmts code p.state = some p'.state := by
  unfold Prefix.run at h
  obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨state, hs, h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  rw [← stepPrefixCode_eq]
  exact hs

private theorem visitIterations_sim {a : Agent} {visit : Prefix → Cursor → Option Advance}
    {body : List Node} {stmts : List Stmt} (read : Nodes.readBack body = some stmts)
    (sim : VisitSim a stmts visit) :
    ∀ bindings : List Stmt, VisitSim a (bindings.flatMap (· :: stmts)) (visitIterations visit body bindings)
  | [] => fun p pc _ => ⟨fun p' k h => by cases h; exact ⟨rfl, by simp⟩,
      fun p' g k h => by cases h⟩
  | binding :: rest => fun p pc hpc => by
    have shape : (binding :: rest).flatMap (· :: stmts) =
        [binding] ++ (stmts ++ rest.flatMap (· :: stmts)) := by simp
    rw [shape]
    constructor
    · intro p' k h
      rw [visitIterations] at h
      obtain ⟨p1, h1, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      cases adv with
      | more p2 k2 =>
        obtain ⟨hk, run2⟩ := (sim p1 pc hpc).1 p2 k2 hadv
        subst k2
        obtain ⟨rfl, run3⟩ := (visitIterations_sim read sim rest p2 pc hpc).1 p' k h
        exact ⟨rfl, stepStmts.append_some_iff.mpr ⟨p1.state, prefix_run_state h1,
          stepStmts.append_some_iff.mpr ⟨p2.state, run2, run3⟩⟩⟩
      | cut => cases h
    · intro p' g k h
      rw [visitIterations] at h
      obtain ⟨p1, h1, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      cases adv with
      | more p2 k2 =>
        obtain ⟨hk, run2⟩ := (sim p1 pc hpc).1 p2 k2 hadv
        subst k2
        exact CutRuns.prefix (prefix_run_state h1)
          (CutRuns.prefix run2 ((visitIterations_sim read sim rest p2 pc hpc).2 p' g k h))
      | cut p2 g2 k2 =>
        cases h
        refine CutRuns.prefix (prefix_run_state h1) ?_
        refine CutRuns.suffix ((sim p1 pc hpc).2 _ _ _ hadv) ⟨stmts, read⟩ ?_
        intro q X b' h
        cases h with
        | iterations read' run rest =>
          rw [read] at read'
          cases read'
          exact ⟨_, run, rest⟩

private theorem natBindings_cons {index : RegName} {cur stop step : Nat} (hstep : step ≠ 0)
    (hlt : cur < stop) :
    natBindings index cur stop step =
      .assign .nat [] index (.constNat cur) :: natBindings index (cur + step) stop step := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have hcount : (stop - cur + step - 1) / step = (stop - (cur + step) + step - 1) / step + 1 := by
    have h1 : stop - cur + step - 1 = (stop - cur - 1) + step := by omega
    rw [h1, Nat.add_div_right _ hpos]
    congr 1
    by_cases hle : cur + step ≤ stop
    · congr 1; omega
    · rw [Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
  simp only [natBindings, hstep, if_false, hcount, List.range_succ_eq_map, List.map_cons,
    List.map_map]
  refine congrArg₂ _ (by simp) (List.map_congr_left fun i _ => ?_)
  simp only [Function.comp_apply, Nat.succ_eq_add_one]
  congr 2
  ring

/-- The iteration count of a lifted `range` loop is the trip count of upstream
`stepForRangeAux`. -/
private theorem natBindings_run (index : RegName) (body : List Stmt) (cur stop step : Nat)
    (s : BlockState) (hstep : step ≠ 0) :
    stepStmts ((natBindings index cur stop step).flatMap (· :: body)) s =
      stepForRangeAux index cur stop step body s := by
  by_cases hlt : cur < stop
  · rw [natBindings_cons hstep hlt, stepForRangeAux.step_lt hstep hlt]
    simp only [List.flatMap_cons, List.cons_append]
    rw [stepStmts.cons_some (s' := s.setReg index .nat [] (Tile.scalar cur)) (by rw [stepStmt]; simp),
      ProgramRewrite.append]
    congr 1
    funext s'
    exact natBindings_run index body (cur + step) stop step s' hstep
  · have hzero : (stop - cur + step - 1) / step = 0 := Nat.div_eq_of_lt (by omega)
    simp [natBindings, hstep, hzero, stepForRangeAux.step_ge hstep (Nat.le_of_not_lt hlt)]
termination_by stop - cur

private theorem intBindings_eq {index : RegName} {first last : Int} {step : Nat} (hstep : step ≠ 0) :
    intBindings index first last step =
      (List.range (((last - first).toNat + step - 1) / step)).map
        fun i : Nat => Stmt.assign .int [] index (.constInt (first + (i : Int) * step)) := by
  have cast : ∀ l : List Nat,
      List.flatMap (fun (a : Nat) => ([(a : Int)] : List Int)) l = l.map (fun a : Nat => (a : Int)) := by
    intro l
    induction l with
    | nil => rfl
    | cons x l ih => simp only [List.flatMap_cons, List.map_cons, ih]; rfl
  simp [intBindings, hstep, cast, List.map_map, Function.comp_def]

private theorem intBindings_cons {index : RegName} {cur stop : Int} {step : Nat} (hstep : step ≠ 0)
    (hlt : cur < stop) :
    intBindings index cur stop step =
      .assign .int [] index (.constInt cur) :: intBindings index (cur + step) stop step := by
  have hpos : 0 < step := Nat.pos_of_ne_zero hstep
  have hcount : ((stop - cur).toNat + step - 1) / step =
      ((stop - (cur + step)).toNat + step - 1) / step + 1 := by
    have h1 : (stop - cur).toNat + step - 1 = ((stop - cur).toNat - 1) + step := by omega
    rw [h1, Nat.add_div_right _ hpos]
    congr 1
    by_cases hle : cur + step ≤ stop
    · congr 1; omega
    · rw [Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
  rw [intBindings_eq hstep, intBindings_eq hstep, hcount, List.range_succ_eq_map]
  simp only [List.map_cons, List.map_map]
  refine congrArg₂ _ (by simp) (List.map_congr_left fun i _ => ?_)
  simp only [Function.comp_apply, Nat.succ_eq_add_one, Nat.cast_add, Nat.cast_one]
  congr 2
  ring

/-- The iteration count of a lifted signed loop is the trip count of upstream
`stepForRangeIntAux`. -/
private theorem intBindings_run (index : RegName) (body : List Stmt) (cur stop : Int) (step : Nat)
    (s : BlockState) (hstep : step ≠ 0) :
    stepStmts ((intBindings index cur stop step).flatMap (· :: body)) s =
      stepForRangeIntAux index cur stop step body s := by
  by_cases hlt : cur < stop
  · rw [intBindings_cons hstep hlt, stepForRangeIntAux.step_lt hstep hlt]
    simp only [List.flatMap_cons, List.cons_append]
    rw [stepStmts.cons_some (s' := s.setReg index .int [] (Tile.scalar cur)) (by rw [stepStmt]; simp [evalOp]),
      ProgramRewrite.append]
    congr 1
    funext s'
    exact intBindings_run index body (cur + step) stop step s' hstep
  · have hzero : ((stop - cur).toNat + step - 1) / step = 0 := Nat.div_eq_of_lt (by omega)
    simp [intBindings, hstep, hzero, stepForRangeIntAux.step_ge hstep (by omega : stop ≤ cur)]
termination_by (stop - cur).toNat

/-- The iterations of a lifted loop, each followed by the body, are the
upstream loop on its bound registers. -/
private theorem iterationBindings_readBack {state : BlockState} {index : RegName}
    {bounds : LoopBounds} {bindings : List Stmt}
    (h : iterationBindings state index bounds = some bindings) (body : List Stmt) :
    stepStmts (bindings.flatMap (· :: body)) state = stepStmt (bounds.readBack index body) state := by
  cases bounds with
  | counted stop =>
    cases ht : state.regs .nat [] stop with
    | none => simp [iterationBindings, natReg, ht] at h
    | some t =>
      simp only [iterationBindings, natReg, ht] at h
      simp at h
      subst h
      have hnat : (List.range (t.data PUnit.unit)).map (fun i => Stmt.assign .nat [] index (.constNat i)) =
          natBindings index 0 (t.data PUnit.unit) 1 := by simp [natBindings]
      rw [hnat, natBindings_run (hstep := Nat.one_ne_zero), LoopBounds.readBack,
        stepForRangeAux.forRangeDyn_unfold]
      simp [ht]
  | natRange start stop step =>
    cases h1 : state.regs .nat [] start with
    | none => simp [iterationBindings, natReg, h1] at h
    | some t1 =>
      cases h2 : state.regs .nat [] stop with
      | none => simp [iterationBindings, natReg, h1, h2] at h
      | some t2 =>
        cases h3 : state.regs .nat [] step with
        | none => simp [iterationBindings, natReg, h1, h2, h3] at h
        | some t3 =>
          by_cases hstep : t3.data PUnit.unit = 0
          · simp [iterationBindings, natReg, h1, h2, h3, guard, hstep] at h
          simp [iterationBindings, natReg, h1, h2, h3, guard, hstep] at h
          subst h
          rw [natBindings_run (hstep := hstep), LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold]
          simp [h1, h2, h3]
  | intRange start stop step =>
    cases h1 : state.regs .int [] start with
    | none => simp [iterationBindings, intReg, h1] at h
    | some t1 =>
      cases h2 : state.regs .int [] stop with
      | none => simp [iterationBindings, intReg, h1, h2] at h
      | some t2 =>
        cases h3 : state.regs .nat [] step with
        | none => simp [iterationBindings, intReg, natReg, h1, h2, h3] at h
        | some t3 =>
          by_cases hstep : t3.data PUnit.unit = 0
          · simp [iterationBindings, intReg, natReg, h1, h2, h3, guard, hstep] at h
          simp [iterationBindings, intReg, natReg, h1, h2, h3, guard, hstep] at h
          subst h
          rw [intBindings_run (hstep := hstep), LoopBounds.readBack, stepForRangeIntAux.forRangeInt_unfold]
          simp [h1, h2, h3]

private theorem VisitSim.of_eq {a : Agent} {s1 s2 : List Stmt}
    {visit : Prefix → Cursor → Option Advance} {p : Prefix} {pc : Cursor}
    (same : stepStmts s1 p.state = stepStmts s2 p.state)
    (h : (∀ p' k, visit p pc = some (.more p' k) → k = pc ∧ stepStmts s1 p.state = some p'.state) ∧
      (∀ p' g k, visit p pc = some (.cut p' g k) → CutRuns a s1 p.state p'.state g k.work)) :
    (∀ p' k, visit p pc = some (.more p' k) → k = pc ∧ stepStmts s2 p.state = some p'.state) ∧
      (∀ p' g k, visit p pc = some (.cut p' g k) → CutRuns a s2 p.state p'.state g k.work) :=
  ⟨fun p' k hv => let ⟨e, r⟩ := h.1 p' k hv; ⟨e, same ▸ r⟩,
    fun p' g k hv => CutRuns.congr same (h.2 p' g k hv)⟩

mutual
private theorem visitNodes_sim {args : LaunchArgs} (agree : LaneAgreement args) (nodes : List Node)
    {stmts : List Stmt} (read : Nodes.readBack nodes = some stmts) :
    VisitSim args.agent stmts (visitNodes args nodes) := by
  cases nodes with
  | nil =>
    simp only [Nodes.readBack, Option.some.injEq] at read
    subst read
    intro p pc _
    exact ⟨fun p' k h => by cases h; exact ⟨rfl, by simp⟩, fun p' g k h => by cases h⟩
  | cons node rest =>
    simp only [Nodes.readBack, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at read
    obtain ⟨s1, h1, s2, h2, rfl⟩ := read
    have simNode := visitNode_sim agree node h1
    have simRest := visitNodes_sim agree rest h2
    intro p pc hpc
    constructor
    · intro p' k h
      rw [visitNodes] at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      cases adv with
      | more p1 k1 =>
        obtain ⟨hk, run1⟩ := (simNode p pc hpc).1 p1 k1 hadv
        subst k1
        obtain ⟨rfl, run2⟩ := (simRest p1 pc hpc).1 p' k h
        exact ⟨rfl, stepStmts.append_some_iff.mpr ⟨_, run1, run2⟩⟩
      | cut => cases h
    · intro p' g k h
      rw [visitNodes] at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      cases adv with
      | more p1 k1 =>
        obtain ⟨hk, run1⟩ := (simNode p pc hpc).1 p1 k1 hadv
        subst k1
        exact CutRuns.prefix run1 ((simRest p1 pc hpc).2 p' g k h)
      | cut p1 g1 k1 =>
        cases h
        refine CutRuns.suffix ((simNode p pc hpc).2 _ _ _ hadv) ⟨s2, h2⟩ ?_
        intro q X b' h
        cases h with
        | code read' run rest =>
          rw [h2] at read'
          cases read'
          exact ⟨_, run, rest⟩
termination_by structural nodes

private theorem visitNode_sim {args : LaunchArgs} (agree : LaneAgreement args) (node : Node)
    {stmts : List Stmt} (read : node.readBack = some stmts) :
    VisitSim args.agent stmts (visitNode args node) := by
  intro p pc hpc
  cases node with
  | code code =>
    simp only [Node.readBack, Option.some.injEq] at read
    subst read
    constructor
    · intro p' k h
      rw [visitNode] at h
      obtain ⟨p1, h1, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
      exact ⟨rfl, prefix_run_state h1⟩
    · intro p' g k h
      rw [visitNode] at h
      obtain ⟨p1, h1, h⟩ := Option.bind_eq_some_iff.mp h
      cases h
  | site => simp [Node.readBack] at read
  | branch condition yes no =>
    simp only [Node.readBack, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at read
    obtain ⟨ys, hy, ns, hn, rfl⟩ := read
    cases hv : p.state.regs .bool [] condition with
    | none =>
      constructor
      · intro p' k h; rw [visitNode] at h; simp [hv] at h
      · intro p' g k h; rw [visitNode] at h; simp [hv] at h
    | some v =>
      have hvisit : visitNode args (.branch condition yes no) p pc =
          if v.data PUnit.unit then visitNodes args yes p pc else visitNodes args no p pc := by
        rw [visitNode]; simp [hv]
      have same : stepStmts [.ifThenElse (.ref .bool [] condition) ys ns] p.state =
          if v.data PUnit.unit then stepStmts ys p.state else stepStmts ns p.state := by
        rw [stepStmts_single, stepStmt]; simp [hv]
      rw [hvisit]
      by_cases hc : v.data PUnit.unit = Bool.true
      · simp only [hc, if_true] at same ⊢
        exact VisitSim.of_eq same.symm (visitNodes_sim agree yes hy p pc hpc)
      · simp only [hc, if_false, Bool.false_eq_true] at same ⊢
        exact VisitSim.of_eq same.symm (visitNodes_sim agree no hn p pc hpc)
  | atomic id numeric shape address value mask =>
    simp only [Node.readBack, Option.some.injEq] at read
    subst read
    cases hl : liftedLanes args id numeric shape address value mask p.state with
    | none =>
      constructor
      · intro p' k h; rw [visitNode] at h; simp [hl] at h
      · intro p' g k h; rw [visitNode] at h; simp [hl] at h
    | some lanes =>
      have hvisit : visitNode args (.atomic id numeric shape address value mask) p pc =
          visitSite p pc (lanes.map fun lane => .emit { head := lane }) := by
        rw [visitNode]; simp [hl]
      rw [hvisit]
      cases lanes with
      | nil =>
        have run := agree id numeric shape address value mask hl (.nil _)
        constructor
        · intro p' k h
          simp only [List.map_nil, visitSite, Option.some.injEq, Advance.more.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨rfl, by rw [stepStmts_single]; exact run⟩
        · intro p' g k h
          simp [visitSite] at h
      | cons e es =>
        have lanesOk := liftedLanes_lane hl
        constructor
        · intro p' k h
          simp [visitSite] at h
        · intro p' g k h
          simp only [List.map_cons, visitSite, Option.some.injEq, Advance.cut.injEq] at h
          obtain ⟨rfl, rfl, rfl⟩ := h
          refine ⟨⟨rfl, rfl, lanesOk e List.mem_cons_self⟩, ?_, ?_⟩
          · intro x hx
            obtain ⟨e', he', rfl⟩ := List.mem_map.mp hx
            exact ⟨rfl, rfl, lanesOk e' (List.mem_cons_of_mem _ he')⟩
          · intro m X b' fire rest
            obtain ⟨q, hq, hX⟩ := WorkRuns.split rest
            have run := agree id numeric shape address value mask hl (.lane fire hq)
            exact ⟨q, by rw [stepStmts_single]; exact run, hX⟩
  | loop index bounds body =>
    simp only [Node.readBack, Option.map_eq_some_iff] at read
    obtain ⟨bs, hb, rfl⟩ := read
    cases hi : iterationBindings p.state index bounds with
    | none =>
      constructor
      · intro p' k h; rw [visitNode] at h; simp [hi] at h
      · intro p' g k h; rw [visitNode] at h; simp [hi] at h
    | some indices =>
      have hvisit : visitNode args (.loop index bounds body) p pc =
          visitIterations (visitNodes args body) body indices p pc := by
        rw [visitNode]; simp [hi]
      have same : stepStmts (indices.flatMap (· :: bs)) p.state =
          stepStmts [bounds.readBack index bs] p.state := by
        rw [stepStmts_single]; exact iterationBindings_readBack hi bs
      rw [hvisit]
      exact VisitSim.of_eq same
        (visitIterations_sim hb (visitNodes_sim agree body hb) indices p pc hpc)
termination_by structural node
end

private theorem visitWork_sim {args : LaunchArgs} (agree : LaneAgreement args) :
    ∀ (w : List Work) {p : Prefix} {pc : Cursor} {cut : CutResult}, pc.work = [] →
      (∀ x ∈ w, x.ReadsBack args.agent) → visitWork args w p pc = some cut →
      (cut.next = none → WorkRuns args.agent w p.state cut.evaluated.state) ∧
      ∀ g rest, cut.next = some (g, rest) → (Work.emit g).ReadsBack args.agent ∧
        (∀ x ∈ rest.work, x.ReadsBack args.agent) ∧
        ∀ m b', g.head.LaneStep args.agent cut.evaluated.state m →
          WorkRuns args.agent rest.work m b' → WorkRuns args.agent w p.state b'
  | [], p, pc, cut, _, _, h => by
    rw [visitWork] at h
    cases h
    exact ⟨fun _ => .nil _, fun g rest hn => by cases hn⟩
  | task :: rest, p, pc, cut, hpc, hw, h => by
    have hrest : ∀ x ∈ rest, x.ReadsBack args.agent := fun x hx => hw x (List.mem_cons_of_mem _ hx)
    have htask := hw task List.mem_cons_self
    cases task with
    | code body =>
      obtain ⟨stmts, hs⟩ := htask
      rw [visitWork] at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      have sim := visitNodes_sim agree body hs p pc hpc
      cases adv with
      | more p1 k1 =>
        obtain ⟨hk, run⟩ := sim.1 p1 k1 hadv
        subst k1
        obtain ⟨hfin, hcut⟩ := visitWork_sim agree rest hpc hrest h
        exact ⟨fun hn => .code hs run (hfin hn), fun g r hn =>
          let ⟨a1, a2, a3⟩ := hcut g r hn
          ⟨a1, a2, fun m b' f wr => .code hs run (a3 m b' f wr)⟩⟩
      | cut p1 g1 k1 =>
        cases h
        obtain ⟨hg, hk, hrun⟩ := sim.2 p1 g1 k1 hadv
        refine ⟨(fun hn => by cases hn), fun g r hn => ?_⟩
        cases hn
        refine ⟨hg, fun x hx => ?_, fun m b' f wr => ?_⟩
        · rcases List.mem_append.mp hx with hx | hx
          exacts [hk x hx, hrest x hx]
        · obtain ⟨q, hq, hX⟩ := hrun m rest b' f wr
          exact .code hs hq hX
    | iterations bindings body =>
      obtain ⟨stmts, hs⟩ := htask
      rw [visitWork] at h
      obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
      have sim := visitIterations_sim hs (visitNodes_sim agree body hs) bindings p pc hpc
      cases adv with
      | more p1 k1 =>
        obtain ⟨hk, run⟩ := sim.1 p1 k1 hadv
        subst k1
        obtain ⟨hfin, hcut⟩ := visitWork_sim agree rest hpc hrest h
        exact ⟨fun hn => .iterations hs run (hfin hn), fun g r hn =>
          let ⟨a1, a2, a3⟩ := hcut g r hn
          ⟨a1, a2, fun m b' f wr => .iterations hs run (a3 m b' f wr)⟩⟩
      | cut p1 g1 k1 =>
        cases h
        obtain ⟨hg, hk, hrun⟩ := sim.2 p1 g1 k1 hadv
        refine ⟨(fun hn => by cases hn), fun g r hn => ?_⟩
        cases hn
        refine ⟨hg, fun x hx => ?_, fun m b' f wr => ?_⟩
        · rcases List.mem_append.mp hx with hx | hx
          exacts [hk x hx, hrest x hx]
        · obtain ⟨q, hq, hX⟩ := hrun m rest b' f wr
          exact .iterations hs hq hX
    | emit g =>
      rw [visitWork] at h
      cases h
      refine ⟨(fun hn => by cases hn), fun g' r hn => ?_⟩
      cases hn
      exact ⟨htask, hrest, fun m b' f wr => .lane f wr⟩
    | finishWait => exact htask.elim

/-- One preparation of a cursor whose remaining work reads back (#46, F2). A
preparation that finishes runs the read-back of the whole work to its
evaluated state. A preparation that cuts at a lane leaves work that reads back,
and the read-back of the original work runs from `b` to wherever the lane's
update, then the remaining work, lead. -/
theorem Cursor.prepare_workRuns {args : LaunchArgs} {pc : Cursor} {b : BlockState}
    {cut : CutResult} (agree : LaneAgreement args) (hret : pc.returned = none)
    (hwork : ∀ x ∈ pc.work, x.ReadsBack args.agent) (hp : pc.prepare args b = some cut) :
    (cut.next = none → WorkRuns args.agent pc.work b cut.evaluated.state) ∧
    ∀ g rest, cut.next = some (g, rest) → (Work.emit g).ReadsBack args.agent ∧
      (∀ x ∈ rest.work, x.ReadsBack args.agent) ∧
      ∀ m b', g.head.LaneStep args.agent cut.evaluated.state m →
        WorkRuns args.agent rest.work m b' → WorkRuns args.agent pc.work b b' := by
  unfold Cursor.prepare at hp
  obtain ⟨_, _, hp⟩ := Option.bind_eq_some_iff.mp hp
  have he : pc.enter b = some b ∨ pc.enter b = none := by
    unfold Cursor.enter
    rw [hret]
    cases pc.invalid <;> simp
  rcases he with he | he <;> simp only [he, Option.bind_eq_bind, Option.bind_some,
    Option.bind_none, reduceCtorEq] at hp
  exact visitWork_sim agree pc.work rfl hwork hp

#print axioms WorkRuns.split
#print axioms liftedLanes_lane
#print axioms Cursor.prepare_workRuns

/-! ### Register frame of the cut (#46, F3)

Cutting a kernel's body lifts the operands of base atomics, and the bounds and
conditions of the loops and branches around them, into registers named with a
prefix that no register of the body starts with (`liftRoot`, #758). The
read-back of the cut body therefore computes what the body computes, except on
those registers: memory, program ids, grid sizes, undefined-read values and
every other register agree, and one fails exactly when the other does.
`exec_of_readBack` composes with `seqRun_readBack` in
`VeriTile/Staging/Dist/TritonDistProgram.lean`. -/

private theorem mapM_evalOp_withRegs {s : BlockState} {r : RegFile} {d : TileDType} {sh : TileShape}
    {β : Type} (g : Tile d sh → Option β) :
    ∀ {l : List (Op d sh)}, (∀ x ∈ l, evalOp x {s with regs := r} = evalOp x s) →
      l.mapM (fun x => (evalOp x {s with regs := r}).bind g) = l.mapM (fun x => (evalOp x s).bind g)
  | [], _ => rfl
  | x :: l, h => by
    simp only [List.mapM_cons, h x List.mem_cons_self,
      mapM_evalOp_withRegs g (fun y hy => h y (List.mem_cons_of_mem _ hy))]

set_option maxHeartbeats 4000000 in
private theorem evalOp_withRegs_lt {s : BlockState} {r : RegFile} : ∀ (k : Nat) {d : TileDType}
    {sh : TileShape} (e : Op d sh), sizeOf e < k →
    (∀ n ∈ opRegs e, ∀ d' sh', r d' sh' n = s.regs d' sh' n) →
    evalOp e {s with regs := r} = evalOp e s
  | 0, _, _, _, hk, _ => absurd hk (Nat.not_lt_zero _)
  | k + 1, _, _, e, hk, h => by
    have ih := @evalOp_withRegs_lt s r k
    cases e with
    | ref _ _ name => simp only [evalOp]; exact h name (by simp [opRegs]) _ _
    | makeBlockPtrDynOffsets region base parent block strides offsets =>
      simp only [opRegs, List.mem_append, List.mem_flatMap, or_imp, forall_and, forall_exists_index,
        and_imp] at h
      simp at hk
      simp only [evalOp, Option.bind_eq_bind, ih base (by omega) h.1,
        mapM_evalOp_withRegs _ (fun x hx => ih x
          (by have := List.sizeOf_lt_of_mem hx; omega) (fun n hn => h.2 n x hx hn))]
    | makeBlockPtrDynMetadata region base parent block strides offsets =>
      simp only [opRegs, List.mem_append, List.mem_flatMap, or_imp, forall_and, forall_exists_index,
        and_imp] at h
      simp at hk
      simp only [evalOp, Option.bind_eq_bind, ih base (by omega) h.1.1,
        mapM_evalOp_withRegs _ (fun x hx => ih x
          (by have := List.sizeOf_lt_of_mem hx; omega) (fun n hn => h.1.2 n x hx hn)),
        mapM_evalOp_withRegs _ (fun x hx => ih x
          (by have := List.sizeOf_lt_of_mem hx; omega) (fun n hn => h.2 n x hx hn))]
    | advanceBlockPtrDyn ptr deltas =>
      simp only [opRegs, List.mem_append, List.mem_flatMap, or_imp, forall_and, forall_exists_index,
        and_imp] at h
      simp at hk
      simp only [evalOp, Option.bind_eq_bind, ih ptr (by omega) h.1,
        mapM_evalOp_withRegs _ (fun x hx => ih x
          (by have := List.sizeOf_lt_of_mem hx; omega) (fun n hn => h.2 n x hx hn))]
    | load dtype mem mask padding =>
      cases mem <;> cases mask <;>
      simp only [opRegs, List.mem_append, List.append_nil, or_imp, forall_and] at h <;>
      (try casesm* _ ∧ _) <;> simp at hk <;>
      simp (disch := first | assumption | omega) only [evalOp, ih] <;> rfl
    | _ =>
      simp only [opRegs, List.mem_append, List.not_mem_nil, or_imp, forall_and] at h
      (try casesm* _ ∧ _)
      (try simp at hk)
      simp (disch := first | assumption | omega) only [evalOp, ih]

/-- Evaluation reads only the registers its expression names (#46, F3). -/
theorem evalOp_withRegs {s : BlockState} {r : RegFile} {d : TileDType} {sh : TileShape} (e : Op d sh)
    (h : ∀ n ∈ opRegs e, ∀ d' sh', r d' sh' n = s.regs d' sh' n) :
    evalOp e {s with regs := r} = evalOp e s :=
  evalOp_withRegs_lt _ e (Nat.lt_succ_self _) h

/-- Block states that agree except on the registers whose names start with
`p` (#46, F3): every field other than the registers is equal, and so is every
register whose name does not start with `p`. -/
def AgreeOff (p : String) (s t : BlockState) : Prop :=
  t = { s with regs := t.regs } ∧
    ∀ dtype shape name, name.startsWith p = Bool.false → t.regs dtype shape name = s.regs dtype shape name

theorem AgreeOff.refl (p : String) (s : BlockState) : AgreeOff p s s := ⟨rfl, fun _ _ _ _ => rfl⟩

private theorem AgreeOff.evalOp {p : String} {s t : BlockState} (h : AgreeOff p s t)
    {d : TileDType} {sh : TileShape} (e : Op d sh) (hf : ∀ n ∈ opRegs e, n.startsWith p = Bool.false) :
    evalOp e t = evalOp e s := by
  rw [h.1]
  exact evalOp_withRegs e (fun n hn d' sh' => h.2 d' sh' n (hf n hn))

private theorem AgreeOff.setReg {p : String} {s t : BlockState} (h : AgreeOff p s t) (name : RegName)
    (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    AgreeOff p (s.setReg name d sh v) (t.setReg name d sh v) := by
  refine ⟨by rw [h.1]; rfl, fun d' sh' n hn => ?_⟩
  simp only [BlockState.setReg]
  split
  · rfl
  · exact h.2 d' sh' n hn

private theorem AgreeOff.setReg_lifted {p : String} {s t : BlockState} (h : AgreeOff p s t)
    {name : RegName} (hname : name.startsWith p = Bool.true) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    AgreeOff p s (t.setReg name d sh v) := by
  refine ⟨by rw [h.1]; rfl, fun d' sh' n hn => ?_⟩
  have hne : n ≠ name := by rintro rfl; rw [hn] at hname; exact Bool.false_ne_true hname
  rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]
  exact h.2 d' sh' n hn

private theorem AgreeOff.writeMemTyped {p : String} {s t : BlockState} (h : AgreeOff p s t)
    (d : TileDType) (region : RegionName) (offset : Nat) (v : TileCarrier d) :
    AgreeOff p (s.writeMemTyped d region offset v) (t.writeMemTyped d region offset v) := by
  obtain ⟨ht, hr⟩ := h
  rw [ht]
  cases d <;> exact ⟨rfl, hr⟩

private theorem AgreeOff.readMemValue {p : String} {s t : BlockState} (h : AgreeOff p s t)
    (d : TileDType) (region : RegionName) (offset : Nat) :
    t.readMemValue d region offset = s.readMemValue d region offset := by
  rw [h.1]; rfl

private theorem AgreeOff.foldl {p : String} {α : Type} {F G : BlockState → α → BlockState}
    (hFG : ∀ a b i, AgreeOff p a b → AgreeOff p (F a i) (G b i)) :
    ∀ (L : List α) {s t : BlockState}, AgreeOff p s t → AgreeOff p (L.foldl F s) (L.foldl G t)
  | [], _, _, h => h
  | i :: L, _, _, h => AgreeOff.foldl hFG L (hFG _ _ i h)

private theorem rel_bind_same {α β γ : Type} {R : β → γ → Prop} (x : Option α) {f : α → Option β}
    {g : α → Option γ} (h : ∀ a, Option.Rel R (f a) (g a)) : Option.Rel R (x.bind f) (x.bind g) := by
  cases x
  · exact .none
  · exact h _

/-- A base store or atomic changes only memory: from agreeing states its
memory fold gives agreeing states. -/
private theorem AgreeOff.memFold {p : String} {s t : BlockState} (h : AgreeOff p s t)
    {shape : TileShape} (dtype : TileDType) (active : TileIndex shape → Bool)
    (cell : TileIndex shape → RegionName × Nat) (value : BlockState → TileIndex shape → TileCarrier dtype)
    (hvalue : ∀ a b i, AgreeOff p a b → value b i = value a i) :
    AgreeOff p ((TileShape.allIndices shape).foldl (fun acc i =>
        if active i then acc.writeMemTyped dtype (cell i).1 (cell i).2 (value acc i) else acc) s)
      ((TileShape.allIndices shape).foldl (fun acc i =>
        if active i then acc.writeMemTyped dtype (cell i).1 (cell i).2 (value acc i) else acc) t) := by
  refine AgreeOff.foldl (fun a b i hab => ?_) _ h
  dsimp only
  rw [hvalue a b i hab]
  split
  · exact hab.writeMemTyped _ _ _ _
  · exact hab

private theorem AgreeOff.store {p : String} {s t : BlockState} (h : AgreeOff p s t) (d : TileDType) (sh : TileShape)
    (mem : MemAccess d sh) (val : Op d sh) (mask : MaskOpt d sh)
    (hf : ∀ n ∈ stmtRegs (.store d sh mem val mask), n.startsWith p = Bool.false) :
    Option.Rel (AgreeOff p) (stepStmt (.store d sh mem val mask) s) (stepStmt (.store d sh mem val mask) t) := by
  cases mem <;> cases mask <;>
    simp only [stmtRegs, accessRegs, maskRegs, List.mem_append, List.append_nil, or_imp, forall_and] at hf <;>
    (try casesm* _ ∧ _) <;>
    simp (disch := assumption) only [stepStmt, h.evalOp, Option.bind_eq_bind] <;>
    (repeat' (apply rel_bind_same; intro _)) <;>
    exact .some (h.memFold d _ (fun i => (_, _)) (fun _ i => _) (fun _ _ _ _ => rfl))

private theorem AgreeOff.atomicAdd {p : String} {s t : BlockState} (h : AgreeOff p s t) {d : TileDType} (num : NumericDType d) (sh : TileShape)
    (mem : MemAccess d sh) (val : Op d sh) (mask : MaskOpt d sh)
    (hf : ∀ n ∈ stmtRegs (.atomicAdd num sh mem val mask), n.startsWith p = Bool.false) :
    Option.Rel (AgreeOff p) (stepStmt (.atomicAdd num sh mem val mask) s) (stepStmt (.atomicAdd num sh mem val mask) t) := by
  cases mem <;> cases mask <;>
    simp only [stmtRegs, accessRegs, maskRegs, List.mem_append, List.append_nil, or_imp, forall_and] at hf <;>
    (try casesm* _ ∧ _) <;>
    simp (disch := assumption) only [stepStmt, h.evalOp, Option.bind_eq_bind] <;>
    (repeat' (apply rel_bind_same; intro _)) <;>
    exact .some (h.memFold d _ (fun i => (_, _)) (fun acc i => _) (fun a b i hab => by simp only [hab.readMemValue]))

private theorem rel_bind {α β γ δ : Type} {R : α → β → Prop} {R' : γ → δ → Prop} {x : Option α}
    {y : Option β} (hxy : Option.Rel R x y) {f : α → Option γ} {g : β → Option δ}
    (h : ∀ a b, R a b → Option.Rel R' (f a) (g b)) : Option.Rel R' (x.bind f) (y.bind g) := by
  cases hxy
  · exact h _ _ ‹_›
  · exact .none

private theorem rel_map {α β γ δ : Type} {R : α → β → Prop} {R' : γ → δ → Prop} {x : Option α}
    {y : Option β} (hxy : Option.Rel R x y) {f : α → γ} {g : β → δ}
    (h : ∀ a b, R a b → R' (f a) (g b)) : Option.Rel R' (x.map f) (y.map g) := by
  cases hxy
  · exact .some (h _ _ ‹_›)
  · exact .none

private theorem AgreeOff.atomicRMWAt {p : String} {s t : BlockState} (h : AgreeOff p s t) (op : RMWOp)
    (d : TileDType) (region : RegionName) (offset : Nat) (input : TileCarrier d)
    (extra : Option (TileCarrier d)) :
    Option.Rel (fun x y => AgreeOff p x.1 y.1 ∧ x.2 = y.2) (s.atomicRMWAt op d region offset input extra)
      (t.atomicRMWAt op d region offset input extra) := by
  obtain ⟨ht, hr⟩ := h
  rw [ht]
  simp only [BlockState.atomicRMWAt, Option.bind_eq_bind]
  apply rel_bind_same
  intro _
  exact .some ⟨⟨rfl, hr⟩, rfl⟩

private theorem AgreeOff.foldAtomicRMW {p : String} (op : RMWOp) {d : TileDType} {sh : TileShape}
    (regionFn : TileIndex sh → RegionName) (offsetFn : TileIndex sh → Nat)
    (inputFn : TileIndex sh → TileCarrier d) (extraFn : Option (TileIndex sh → TileCarrier d))
    (active : TileIndex sh → Bool) :
    ∀ (L : List (TileIndex sh)) {s t : BlockState} (retFn : TileIndex sh → TileCarrier d), AgreeOff p s t →
      Option.Rel (fun x y => AgreeOff p x.1 y.1 ∧ x.2 = y.2)
        (foldAtomicRMWIndices op regionFn offsetFn inputFn extraFn active L s retFn)
        (foldAtomicRMWIndices op regionFn offsetFn inputFn extraFn active L t retFn)
  | [], _, _, _, h => by simp only [foldAtomicRMWIndices]; exact .some ⟨h, rfl⟩
  | i :: L, s, t, retFn, h => by
    simp only [foldAtomicRMWIndices]
    split
    · have hrel := h.atomicRMWAt op d (regionFn i) (offsetFn i) (inputFn i) (extraFn.map fun f => f i)
      revert hrel
      generalize s.atomicRMWAt op d (regionFn i) (offsetFn i) (inputFn i) (extraFn.map fun f => f i) = x
      generalize t.atomicRMWAt op d (regionFn i) (offsetFn i) (inputFn i) (extraFn.map fun f => f i) = y
      intro hrel
      cases hrel with
      | none => exact .none
      | @some a b hab =>
        obtain ⟨s', ret, ev⟩ := a
        obtain ⟨t', ret', ev'⟩ := b
        obtain ⟨hst, heq⟩ := hab
        cases heq
        exact AgreeOff.foldAtomicRMW op regionFn offsetFn inputFn extraFn active L _ hst
    · exact AgreeOff.foldAtomicRMW op regionFn offsetFn inputFn extraFn active L _ h

private theorem AgreeOff.atomicRMW {p : String} {s t : BlockState} (h : AgreeOff p s t) (op : RMWOp)
    (d : TileDType) (sh : TileShape) (mem : MemAccess d sh) (input : Op d sh) (extra : Option (Op d sh))
    (mask : MaskOpt d sh) (dest : Option RegName)
    (hf : ∀ n ∈ stmtRegs (.atomicRMW op d sh mem input extra mask dest), n.startsWith p = Bool.false) :
    Option.Rel (AgreeOff p) (stepStmt (.atomicRMW op d sh mem input extra mask dest) s)
      (stepStmt (.atomicRMW op d sh mem input extra mask dest) t) := by
  have hp : t.pids = s.pids := by rw [h.1]
  simp only [stmtRegs, List.mem_append, or_imp, forall_and] at hf
  obtain ⟨⟨⟨⟨hmem, hin⟩, hextra⟩, hmask⟩, -⟩ := hf
  have hx : rmwExtras extra t = rmwExtras extra s := by
    cases extra with
    | none => rfl
    | some e => simp only [rmwExtras]; rw [h.evalOp e (fun n hn => hextra n (by simpa using hn))]
  have ha : rmwActive mask t = rmwActive mask s := by
    cases mask <;> simp only [rmwActive, maskRegs, List.mem_append, or_imp, forall_and] at hmask ⊢ <;>
      first | rw [h.evalOp _ hmask] | rw [h.evalOp _ hmask.1]
  simp only [stepStmt, stepAtomicRMW, stepAtomicRMWRaw, h.evalOp input hin, hx, ha, Option.bind_eq_bind]
  refine rel_map (R := AgreeOff p) ?_ (fun a b hab => ⟨by rw [hab.1, hp], hab.2⟩)
  apply rel_bind_same; intro _
  apply rel_bind_same; intro _
  apply rel_bind_same; intro _
  refine rel_bind (R := fun x y => AgreeOff p x.1 y.1 ∧ x.2 = y.2) ?_ ?_
  · cases mem <;> simp only [rmwDispatch, accessRegs] at hmem ⊢ <;> rw [h.evalOp _ hmem] <;>
      simp only [Option.bind_eq_bind] <;> apply rel_bind_same <;> intro _ <;>
      exact AgreeOff.foldAtomicRMW op _ _ _ _ _ _ _ h
  · rintro ⟨a1, a2⟩ ⟨b1, b2⟩ ⟨hab, rfl⟩
    cases dest with
    | none => exact .some hab
    | some name => exact .some (hab.setReg name d sh _)

private theorem forLoopAux_eq_forRangeAux (idx : RegName) (body : List Stmt) (n : Nat) :
    ∀ (i : Nat) (s : BlockState), stepForLoopAux idx i n body s = stepForRangeAux idx i n 1 body s := by
  intro i
  induction h : n - i generalizing i with
  | zero => intro s; rw [stepForLoopAux.step_ge (by omega), stepForRangeAux.step_ge (by omega) (by omega)]
  | succ k ih =>
    intro s
    rw [stepForLoopAux.step_lt (by omega), stepForRangeAux.step_lt (by omega) (by omega)]
    congr 1
    funext s'
    exact ih (i + 1) (by omega) s'

/-- Loop bodies that agree run agreeing ranges. -/
private theorem AgreeOff.forRangeAux {p : String} {idx : RegName} {body body' : List Stmt}
    (hb : ∀ {s t}, AgreeOff p s t → Option.Rel (AgreeOff p) (stepStmts body s) (stepStmts body' t))
    (cur stop step : Nat) :
    ∀ {s t}, AgreeOff p s t →
      Option.Rel (AgreeOff p) (stepForRangeAux idx cur stop step body s) (stepForRangeAux idx cur stop step body' t) := by
  intro s t h
  by_cases hz : step = 0
  · subst hz; simp only [stepForRangeAux.step_zero_step]; exact .none
  by_cases hc : cur < stop
  · rw [stepForRangeAux.step_lt hz hc, stepForRangeAux.step_lt hz hc]
    exact rel_bind (hb (h.setReg _ _ _ _)) (fun a b hab => AgreeOff.forRangeAux hb (cur + step) stop step hab)
  · rw [stepForRangeAux.step_ge hz (by omega), stepForRangeAux.step_ge hz (by omega)]
    exact .some h
termination_by stop - cur

private theorem AgreeOff.forRangeIntAux {p : String} {idx : RegName} {body body' : List Stmt}
    (hb : ∀ {s t}, AgreeOff p s t → Option.Rel (AgreeOff p) (stepStmts body s) (stepStmts body' t))
    (cur stop : Int) (step : Nat) :
    ∀ {s t}, AgreeOff p s t →
      Option.Rel (AgreeOff p) (stepForRangeIntAux idx cur stop step body s)
        (stepForRangeIntAux idx cur stop step body' t) := by
  intro s t h
  by_cases hz : step = 0
  · subst hz; simp only [stepForRangeIntAux.step_zero_step]; exact .none
  by_cases hc : cur < stop
  · rw [stepForRangeIntAux.step_lt hz hc, stepForRangeIntAux.step_lt hz hc]
    exact rel_bind (hb (h.setReg _ _ _ _)) (fun a b hab => AgreeOff.forRangeIntAux hb (cur + step) stop step hab)
  · rw [stepForRangeIntAux.step_ge hz (by omega), stepForRangeIntAux.step_ge hz (by omega)]
    exact .some h
termination_by (stop - cur).toNat

private theorem stepStmts_cons_bind (st : Stmt) (rest : List Stmt) (s : BlockState) :
    stepStmts (st :: rest) s = (stepStmt st s).bind (stepStmts rest) := by
  rw [stepStmts]; cases stepStmt st s <;> rfl

mutual
/-- The register frame of upstream statements (#46, F3): a statement whose
registers do not start with `p` maps agreeing states to agreeing results, and
fails on one exactly when it fails on the other. -/
private theorem AgreeOff.stepStmt {p : String} :
    (st : Stmt) → (∀ n ∈ stmtRegs st, n.startsWith p = Bool.false) →
      ∀ {s t}, AgreeOff p s t → Option.Rel (AgreeOff p) (VeriTile.Triton.stepStmt st s) (VeriTile.Triton.stepStmt st t)
  | .assign d sh name e, hf, s, t, h => by
    simp only [stmtRegs, List.mem_cons, forall_eq_or_imp] at hf
    simp only [VeriTile.Triton.stepStmt, h.evalOp e hf.2, Option.bind_eq_bind]
    exact rel_bind_same _ (fun v => .some (h.setReg name d sh v))
  | .store d sh mem val mask, hf, _, _, h => h.store d sh mem val mask hf
  | .atomicAdd num sh mem val mask, hf, _, _, h => h.atomicAdd num sh mem val mask hf
  | .atomicRMW op d sh mem input extra mask dest, hf, _, _, h => h.atomicRMW op d sh mem input extra mask dest hf
  | .forLoop idx n body, hf, _, _, h => by
    simp only [stmtRegs, List.mem_cons, forall_eq_or_imp] at hf
    simp only [stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux]
    exact AgreeOff.forRangeAux (fun h' => AgreeOff.stepStmts body hf.2 h') _ _ _ h
  | .forRange idx start stop step body, hf, _, _, h => by
    simp only [stmtRegs, List.mem_cons, forall_eq_or_imp] at hf
    simp only [stepForRangeAux.forRange_unfold]
    exact AgreeOff.forRangeAux (fun h' => AgreeOff.stepStmts body hf.2 h') _ _ _ h
  | .forRangeDyn idx start stop step body, hf, s, t, h => by
    have hm : ∀ {d sh} (e : Op d sh), (∀ n ∈ opRegs e, n ∈ stmtRegs (.forRangeDyn idx start stop step body)) →
        Triton.evalOp e t = Triton.evalOp e s := fun e he => h.evalOp e (fun n hn => hf n (he n hn))
    rw [stepForRangeAux.forRangeDyn_unfold, stepForRangeAux.forRangeDyn_unfold, hm start (fun n hn => by simp [stmtRegs, hn]),
      hm stop (fun n hn => by simp [stmtRegs, hn]), hm step (fun n hn => by simp [stmtRegs, hn])]
    exact rel_bind_same _ fun _ => rel_bind_same _ fun _ => rel_bind_same _ fun _ =>
      AgreeOff.forRangeAux (fun h' => AgreeOff.stepStmts body (fun n hn => hf n (by simp [stmtRegs, hn])) h') _ _ _ h
  | .forRangeInt idx start stop step body, hf, s, t, h => by
    have hm : ∀ {d sh} (e : Op d sh), (∀ n ∈ opRegs e, n ∈ stmtRegs (.forRangeInt idx start stop step body)) →
        Triton.evalOp e t = Triton.evalOp e s := fun e he => h.evalOp e (fun n hn => hf n (he n hn))
    rw [stepForRangeIntAux.forRangeInt_unfold, stepForRangeIntAux.forRangeInt_unfold, hm start (fun n hn => by simp [stmtRegs, hn]),
      hm stop (fun n hn => by simp [stmtRegs, hn]), hm step (fun n hn => by simp [stmtRegs, hn])]
    exact rel_bind_same _ fun _ => rel_bind_same _ fun _ => rel_bind_same _ fun _ =>
      AgreeOff.forRangeIntAux (fun h' => AgreeOff.stepStmts body (fun n hn => hf n (by simp [stmtRegs, hn])) h') _ _ _ h
  | .ifThen cond body, hf, s, t, h => by
    simp only [stmtRegs, List.mem_append, or_imp, forall_and] at hf
    simp only [VeriTile.Triton.stepStmt, h.evalOp cond hf.1, Option.bind_eq_bind]
    refine rel_bind_same _ fun c => ?_
    split
    · exact AgreeOff.stepStmts body hf.2 h
    · exact .some h
  | .ifThenElse cond yes no, hf, s, t, h => by
    simp only [stmtRegs, List.mem_append, or_imp, forall_and] at hf
    simp only [VeriTile.Triton.stepStmt, h.evalOp cond hf.1.1, Option.bind_eq_bind]
    refine rel_bind_same _ fun c => ?_
    split
    · exact AgreeOff.stepStmts yes hf.1.2 h
    · exact AgreeOff.stepStmts no hf.2 h

private theorem AgreeOff.stepStmts {p : String} :
    (body : List Stmt) → (∀ n ∈ stmtsRegs body, n.startsWith p = Bool.false) →
      ∀ {s t}, AgreeOff p s t → Option.Rel (AgreeOff p) (VeriTile.Triton.stepStmts body s)
        (VeriTile.Triton.stepStmts body t)
  | [], _, _, _, h => by simp only [stepStmts.nil]; exact .some h
  | st :: rest, hf, s, t, h => by
    simp only [stmtsRegs, List.mem_append, or_imp, forall_and] at hf
    rw [stepStmts_cons_bind, stepStmts_cons_bind]
    exact rel_bind (AgreeOff.stepStmt st hf.1 h) (fun _ _ hab => AgreeOff.stepStmts rest hf.2 hab)
end

open String.Slice.Pattern in
private theorem startsWith_iff_append (n p : String) (hp : p ≠ "") :
    n.startsWith p = Bool.true ↔ ∃ t, n = p ++ t := by
  have hpat : p.toSlice.isEmpty = Bool.false := by
    rw [String.isEmpty_toSlice]; exact Bool.eq_false_iff.2 (fun h => hp (String.isEmpty_iff.1 h))
  have L := Model.ForwardSliceSearcher.lawfulForwardPatternModel hpat
  have h1 : n.startsWith p = (ForwardPattern.dropPrefix? p.toSlice n.toSlice).isSome :=
    L.startsWith_eq n.toSlice
  rw [h1, Option.isSome_iff_exists]
  simp only [L.dropPrefix?_eq_some_iff, Model.ForwardSliceSearcher.isLongestMatch_iff hpat,
    String.copy_toSlice]
  constructor
  · rintro ⟨pos, hpos⟩
    refine ⟨(n.toSlice.sliceFrom pos).copy, ?_⟩
    have := pos.splits.eq_append
    rw [String.copy_toSlice, hpos] at this
    exact this
  · rintro ⟨t, rfl⟩
    exact ⟨_, (String.Pos.splits_append_rawEndPos (s := p) (t := t)).toSlice.copy_sliceTo_eq⟩

private theorem liftReg_startsWith (root role : String) :
    (liftReg root role).startsWith (liftReg root "") = Bool.true :=
  (startsWith_iff_append _ _ (by simp [liftReg])).2 ⟨role, by simp [liftReg]⟩

private theorem liftReg_ne {root a b : String} (h : a ≠ b) : liftReg root a ≠ liftReg root b := by
  simpa [liftReg] using h

example (root : String) : liftReg root "value" ≠ liftReg root "offset" := liftReg_ne (by decide)

private theorem liftRoot_toList (k : Nat) :
    (Nat.repeat (· ++ "_") k "__triton_dist_").toList = "__triton_dist_".toList ++ List.replicate k '_' := by
  induction k with
  | zero => simp [Nat.repeat]
  | succ k ih => simp [Nat.repeat, ih, List.replicate_succ']

/-- A name starts with the `lift_` prefix of at most one candidate root. -/
private theorem liftRoot_prefix_unique {n : String} {j k : Nat}
    (hj : n.startsWith (liftReg (Nat.repeat (· ++ "_") j "__triton_dist_") "") = Bool.true)
    (hk : n.startsWith (liftReg (Nat.repeat (· ++ "_") k "__triton_dist_") "") = Bool.true) : j = k := by
  obtain ⟨t1, rfl⟩ := (startsWith_iff_append _ _ (by simp [liftReg])).1 hj
  obtain ⟨t2, h⟩ := (startsWith_iff_append _ _ (by simp [liftReg])).1 hk
  have h' := congrArg String.toList h
  simp only [liftReg, String.toList_append, liftRoot_toList, List.append_assoc] at h'
  rcases Nat.lt_trichotomy j k with hlt | heq | hgt
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_lt hlt
    rw [show j + d + 1 = j + (d + 1) by omega, List.replicate_add, List.append_assoc] at h'
    simp [List.replicate_succ] at h'
  · exact heq
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_lt hgt
    rw [show k + d + 1 = k + (d + 1) by omega, List.replicate_add, List.append_assoc] at h'
    simp [List.replicate_succ] at h'

/-- One of the first `names.length + 1` roots is free: a name starts with the
prefix of at most one root. -/
private theorem liftRoot_exists_free (names : List RegName) :
    ∃ k < names.length + 1, ∀ n ∈ names,
      n.startsWith (liftReg (Nat.repeat (· ++ "_") k "__triton_dist_") "") = Bool.false := by
  by_contra hall
  simp only [not_exists, not_and, not_forall, Bool.not_eq_false] at hall
  choose m hm hstart using hall
  choose f hf using fun k : Fin (names.length + 1) => List.mem_iff_get.1 (hm k.1 k.2)
  obtain ⟨a, b, hab, he⟩ := Fintype.exists_ne_map_eq_of_card_lt f (by simp)
  apply hab
  have ha := hstart a.1 a.2
  have hb := hstart b.1 b.2
  rw [← hf a, he, hf b] at ha
  exact Fin.ext (liftRoot_prefix_unique ha hb)

/-- `liftRoot` is fresh: no name in `names` starts with its `lift_` prefix. -/
private theorem liftRoot_fresh (names : List RegName) :
    ∀ n ∈ names, n.startsWith (liftReg (liftRoot names) "") = Bool.false := by
  obtain ⟨k, hk, hfree⟩ := liftRoot_exists_free names
  have hsome : (((List.range (names.length + 1)).map fun k => Nat.repeat (· ++ "_") k "__triton_dist_").find?
      fun root => !names.any (·.startsWith (liftReg root ""))).isSome := by
    rw [List.find?_isSome]
    refine ⟨_, List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩, ?_⟩
    simpa [List.any_eq_false] using hfree
  obtain ⟨root, hroot⟩ := Option.isSome_iff_exists.1 hsome
  have hspec := List.find?_some hroot
  simp only [Bool.not_eq_eq_eq_not, Bool.not_true, List.any_eq_false] at hspec
  have hx : liftRoot names = root := by
    unfold liftRoot
    simp only [hroot, Option.getD_some]
  rw [hx]
  intro n hn
  simpa using hspec n hn

private theorem evalOp_setReg_lifted {p : String} {name : RegName} (hname : name.startsWith p = Bool.true)
    {d : TileDType} {sh : TileShape} (e : Op d sh) (hf : ∀ n ∈ opRegs e, n.startsWith p = Bool.false)
    (t : BlockState) (d' : TileDType) (sh' : TileShape) (v : Tile d' sh') :
    evalOp e (t.setReg name d' sh' v) = evalOp e t :=
  evalOp_withRegs (s := t) e fun n hn _ _ => BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by
    rintro rfl; rw [hf n hn] at hname; exact Bool.false_ne_true hname)

private theorem readBack_append :
    ∀ (a : List Node) {b : List Node} {sa sb : List Stmt}, Nodes.readBack a = some sa →
      Nodes.readBack b = some sb → Nodes.readBack (a ++ b) = some (sa ++ sb)
  | [], _, _, _, ha, hb => by simp only [Nodes.readBack, Option.some.injEq] at ha; subst ha; simpa using hb
  | x :: a, b, sa, sb, ha, hb => by
    simp only [Nodes.readBack, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at ha
    obtain ⟨sx, hx, sr, hr, rfl⟩ := ha
    simp [Nodes.readBack, hx, readBack_append a hr hb]

private theorem readBack_joinCode {a b : List Node} {sa sb : List Stmt} (ha : Nodes.readBack a = some sa)
    (hb : Nodes.readBack b = some sb) : Nodes.readBack (joinCode a b) = some (sa ++ sb) := by
  unfold joinCode
  split
  · simp only [Nodes.readBack, Node.readBack, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      Option.bind_eq_some_iff, Option.some.injEq, List.append_nil] at ha hb ⊢
    obtain ⟨sr, hr, rfl⟩ := hb
    subst ha
    simp [hr]
  · exact readBack_append _ ha hb

private theorem stepStmt_assign_bind (d : TileDType) (sh : TileShape) (name : RegName) (e : Op d sh)
    (s : BlockState) : stepStmt (.assign d sh name e) s = (evalOp e s).bind fun v => some (s.setReg name d sh v) := by
  simp only [stepStmt, Option.bind_eq_bind]

section
-- One simp set serves every lifted case; each case uses part of it.
set_option linter.unusedSimpArgs false

mutual
/-- The register frame of the cut, one statement (#46, F3). -/
private theorem cutStmt_frame (root : String) : (id : Nat) → (st : Stmt) →
    (∀ n ∈ stmtRegs st, n.startsWith (liftReg root "") = Bool.false) →
    ∃ stmts, Nodes.readBack (cutStmt root id st).1 = some stmts ∧
      ∀ {s t : BlockState}, AgreeOff (liftReg root "") s t →
        Option.Rel (AgreeOff (liftReg root "")) (stepStmt st s) (stepStmts stmts t)
  | id, .atomicAdd num sh mem val mask, hf => by
    cases mem with
    | blockPtr ptr bc =>
      refine ⟨_, rfl, fun h => ?_⟩
      rw [List.append_nil, stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    | region region off =>
      cases mask <;> refine ⟨_, rfl, fun {s t} h => ?_⟩ <;>
        simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
          [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def] <;>
        (repeat' (apply rel_bind_same; intro _)) <;>
        refine .some (AgreeOff.foldl (fun a b i hab => ?_) _ ?_) <;>
        first
          | (dsimp only; simp only [hab.readMemValue]; split
             · exact hab.writeMemTyped _ _ _ _
             · exact hab)
          | repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _))
    | ptr ptr =>
      cases mask <;> refine ⟨_, rfl, fun {s t} h => ?_⟩ <;>
        simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
          [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def] <;>
        (repeat' (apply rel_bind_same; intro _)) <;>
        refine .some (AgreeOff.foldl (fun a b i hab => ?_) _ ?_) <;>
        first
          | (dsimp only; simp only [hab.readMemValue]; split
             · exact hab.writeMemTyped _ _ _ _
             · exact hab)
          | repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _))
  | id, .forLoop index n body, hf => by
    obtain ⟨bs, hbs, hrun⟩ := cutStmts_frame root id body (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc : cutStmts root id body with ⟨nodes, next⟩
    rw [hc] at hbs
    by_cases hnext : next = id
    · refine ⟨[.forLoop index n body], by simp [cutStmt, hc, hnext, Nodes.readBack, Node.readBack],
        fun h => ?_⟩
      rw [stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    · refine ⟨[.assign .nat [] (liftReg root "stop") (.constNat n),
          LoopBounds.readBack index bs (.counted (liftReg root "stop"))],
        by simp [cutStmt, hc, hnext, Nodes.readBack, Node.readBack, hbs], fun {s t} h => ?_⟩
      simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
        [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def]
      exact AgreeOff.forRangeAux hrun _ _ _ (by repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _)))
  | id, .forRange index start stop step body, hf => by
    obtain ⟨bs, hbs, hrun⟩ := cutStmts_frame root id body (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc : cutStmts root id body with ⟨nodes, next⟩
    rw [hc] at hbs
    by_cases hnext : next = id
    · refine ⟨[.forRange index start stop step body],
        by simp [cutStmt, hc, hnext, Nodes.readBack, Node.readBack], fun h => ?_⟩
      rw [stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    · refine ⟨[.assign .nat [] (liftReg root "start") (.constNat start),
          .assign .nat [] (liftReg root "stop") (.constNat stop),
          .assign .nat [] (liftReg root "step") (.constNat step),
          LoopBounds.readBack index bs (.natRange (liftReg root "start") (liftReg root "stop") (liftReg root "step"))],
        by simp [cutStmt, hc, hnext, liftRange, Nodes.readBack, Node.readBack, hbs], fun {s t} h => ?_⟩
      simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
        [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def]
      exact AgreeOff.forRangeAux hrun _ _ _ (by repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _)))
  | id, .forRangeDyn index start stop step body, hf => by
    obtain ⟨bs, hbs, hrun⟩ := cutStmts_frame root id body (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc : cutStmts root id body with ⟨nodes, next⟩
    rw [hc] at hbs
    by_cases hnext : next = id
    · refine ⟨[.forRangeDyn index start stop step body],
        by simp [cutStmt, hc, hnext, Nodes.readBack, Node.readBack], fun h => ?_⟩
      rw [stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    · refine ⟨[.assign .nat [] (liftReg root "start") start,
          .assign .nat [] (liftReg root "stop") stop,
          .assign .nat [] (liftReg root "step") step,
          LoopBounds.readBack index bs (.natRange (liftReg root "start") (liftReg root "stop") (liftReg root "step"))],
        by simp [cutStmt, hc, hnext, liftRange, Nodes.readBack, Node.readBack, hbs], fun {s t} h => ?_⟩
      simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
        [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def]
      exact rel_bind_same _ fun _ => rel_bind_same _ fun _ => rel_bind_same _ fun _ =>
        AgreeOff.forRangeAux hrun _ _ _ (by repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _)))
  | id, .forRangeInt index start stop step body, hf => by
    obtain ⟨bs, hbs, hrun⟩ := cutStmts_frame root id body (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc : cutStmts root id body with ⟨nodes, next⟩
    rw [hc] at hbs
    by_cases hnext : next = id
    · refine ⟨[.forRangeInt index start stop step body],
        by simp [cutStmt, hc, hnext, Nodes.readBack, Node.readBack], fun h => ?_⟩
      rw [stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    · refine ⟨[.assign .int [] (liftReg root "start") start,
          .assign .int [] (liftReg root "stop") stop,
          .assign .nat [] (liftReg root "step") step,
          LoopBounds.readBack index bs (.intRange (liftReg root "start") (liftReg root "stop") (liftReg root "step"))],
        by simp [cutStmt, hc, hnext, liftRange, Nodes.readBack, Node.readBack, hbs], fun {s t} h => ?_⟩
      simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
        [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def]
      exact rel_bind_same _ fun _ => rel_bind_same _ fun _ => rel_bind_same _ fun _ =>
        AgreeOff.forRangeIntAux hrun _ _ _ (by repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _)))
  | id, .ifThen cond body, hf => by
    obtain ⟨bs, hbs, hrun⟩ := cutStmts_frame root id body (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc : cutStmts root id body with ⟨nodes, next⟩
    rw [hc] at hbs
    by_cases hnext : next = id
    · refine ⟨[.ifThen cond body], by simp [cutStmt, hc, hnext, Nodes.readBack, Node.readBack], fun h => ?_⟩
      rw [stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    · refine ⟨[.assign .bool [] (liftReg root "condition") cond,
          .ifThenElse (.ref .bool [] (liftReg root "condition")) bs []],
        by simp [cutStmt, hc, hnext, liftBranch, Nodes.readBack, Node.readBack, hbs], fun {s t} h => ?_⟩
      simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
        [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def]
      refine rel_bind_same _ fun c => ?_
      have h1 : AgreeOff (liftReg root "") s (t.setReg (liftReg root "condition") .bool [] c) := by repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _))
      split
      · exact hrun h1
      · exact .some h1
  | id, .ifThenElse cond yes no, hf => by
    obtain ⟨ys, hys, hruny⟩ := cutStmts_frame root id yes (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc : cutStmts root id yes with ⟨thenNodes, mid⟩
    rw [hc] at hys
    obtain ⟨ns, hns, hrunn⟩ := cutStmts_frame root mid no (fun x hx => hf x (by simp [stmtRegs, hx]))
    rcases hc' : cutStmts root mid no with ⟨elseNodes, next⟩
    rw [hc'] at hns
    by_cases hnext : next = id
    · refine ⟨[.ifThenElse cond yes no],
        by simp [cutStmt, hc, hc', hnext, Nodes.readBack, Node.readBack], fun h => ?_⟩
      rw [stepStmts_single]
      exact AgreeOff.stepStmt _ hf h
    · refine ⟨[.assign .bool [] (liftReg root "condition") cond,
          .ifThenElse (.ref .bool [] (liftReg root "condition")) ys ns],
        by simp [cutStmt, hc, hc', hnext, liftBranch, Nodes.readBack, Node.readBack, hys, hns],
        fun {s t} h => ?_⟩
      simp (disch := first | exact liftReg_startsWith _ _ | exact liftReg_ne (by decide) | (intro n hn; simp [opRegs] at hn; done) | (intro n hn; apply hf n; simp [stmtRegs, accessRegs, maskRegs, hn]; done)) only
        [stepStmts_cons_bind, stepStmts.nil, stepStmt_assign_bind, evalOp_setReg_lifted, h.evalOp,
        List.cons_append, List.nil_append, List.append_nil, Option.bind_some, Option.bind_eq_bind,
        Option.bind_assoc, Option.bind_fun_some, stepStmt, AtomicAddress.access, liftedMask, evalOp_ref,
        evalOp_constNat, Tile.scalar_data, BlockState.setReg_same, BlockState.setReg_ne_name,
        LoopBounds.readBack, stepForRangeAux.forRangeDyn_unfold, stepForRangeIntAux.forRangeInt_unfold,
        stepForRangeAux.forRange_unfold, stepForLoopAux.forLoop_unfold, forLoopAux_eq_forRangeAux,
        Option.bind_map, Option.map_some, Function.comp_def]
      refine rel_bind_same _ fun c => ?_
      have h1 : AgreeOff (liftReg root "") s (t.setReg (liftReg root "condition") .bool [] c) := by repeat' (first | assumption | apply AgreeOff.setReg_lifted _ (liftReg_startsWith _ _))
      split
      · exact hruny h1
      · exact hrunn h1
  | id, .assign .., hf | id, .store .., hf | id, .atomicRMW .., hf => by
    refine ⟨_, rfl, fun h => ?_⟩
    rw [List.append_nil, stepStmts_single]
    exact AgreeOff.stepStmt _ hf h

/-- The register frame of the cut, a statement list (#46, F3). -/
private theorem cutStmts_frame (root : String) : (id : Nat) → (body : List Stmt) →
    (∀ n ∈ stmtsRegs body, n.startsWith (liftReg root "") = Bool.false) →
    ∃ stmts, Nodes.readBack (cutStmts root id body).1 = some stmts ∧
      ∀ {s t : BlockState}, AgreeOff (liftReg root "") s t →
        Option.Rel (AgreeOff (liftReg root "")) (stepStmts body s) (stepStmts stmts t)
  | id, [], _ => ⟨[], rfl, fun h => by simp only [stepStmts.nil]; exact .some h⟩
  | id, st :: rest, hf => by
    obtain ⟨hs, hhs, hrs⟩ := cutStmt_frame root id st (fun x hx => hf x (by simp [stmtsRegs, hx]))
    rcases hc : cutStmt root id st with ⟨head, mid⟩
    rw [hc] at hhs
    obtain ⟨ts, hts, hrt⟩ := cutStmts_frame root mid rest (fun x hx => hf x (by simp [stmtsRegs, hx]))
    rcases hc' : cutStmts root mid rest with ⟨tail, next⟩
    rw [hc'] at hts
    refine ⟨hs ++ ts, by simp only [cutStmts, hc, hc']; exact readBack_joinCode hhs hts, fun h => ?_⟩
    rw [stepStmts_cons_bind, ProgramRewrite.append]
    exact rel_bind (hrs h) (fun _ _ hab => hrt hab)
end

end

/-- The prefix of the registers that cutting `k` lifts (#755, #758). -/
def liftPrefix (k : Kernel) : String := liftReg (liftRoot (stmtsRegs k.body)) ""

/-- The lifted prefix is fresh for `k` (#46, F4): no register that `k`'s body
names starts with it, so `AgreeOff (liftPrefix k)` fixes every such register.
A client discharges `hn` for a concrete kernel by `decide`. -/
theorem liftPrefix_fresh (k : Kernel) {n : RegName} (hn : n ∈ stmtsRegs k.body) :
    n.startsWith (liftPrefix k) = Bool.false :=
  liftRoot_fresh _ n hn

/-- Register frame of the cut (#46, F3). The cut body of `k` reads back, and
from states that agree except on the lifted registers, upstream `exec k` and
`stepStmts` of the read-back fail together or give states that again agree
except on the lifted registers. The prefix is fresh for `k` by construction
(`liftRoot_fresh`), so the statement has no freshness hypothesis. -/
theorem Body.ofKernel_readBack_frame (k : Kernel) :
    ∃ stmts, Nodes.readBack (Body.ofKernel k).nodes = some stmts ∧
      ∀ {s t : BlockState}, AgreeOff (liftPrefix k) s t →
        Option.Rel (AgreeOff (liftPrefix k)) (exec k s) (stepStmts stmts t) :=
  cutStmts_frame _ 0 k.body (liftRoot_fresh _)

/-- The direction F4 composes with `seqRun_readBack` (#46): a run of the
read-back of `k`'s cut body from block state `b` to `b'` is matched by upstream
`exec k` from `b`, whose result agrees with `b'` except on the lifted
registers. -/
theorem exec_of_readBack {k : Kernel} {stmts : List Stmt}
    (hread : Nodes.readBack (Body.ofKernel k).nodes = some stmts) {b b' : BlockState}
    (run : stepStmts stmts b = some b') :
    ∃ e, exec k b = some e ∧ AgreeOff (liftPrefix k) e b' := by
  obtain ⟨stmts', hread', hframe⟩ := Body.ofKernel_readBack_frame k
  rw [hread, Option.some.injEq] at hread'
  subst hread'
  have h := hframe (AgreeOff.refl _ b)
  rw [run] at h
  revert h
  generalize exec k b = x
  intro h
  cases h with
  | some h => exact ⟨_, rfl, h⟩

#print axioms evalOp_withRegs
#print axioms Body.ofKernel_readBack_frame
#print axioms exec_of_readBack
#print axioms liftPrefix_fresh

end VeriTile.Dist.Frontend.TritonDist
