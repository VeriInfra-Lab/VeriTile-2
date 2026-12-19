import bench.dist.tutorials.T07.K17
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! Concrete S3/S4 entry and first-wait evidence for the repaired K17 consumer.
The positive grid has 128 rows per rank. The 129-row source selector below
records the separate domain question on #163. -/
namespace VeriTile.Bench.T07.Concurrent
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 200000
set_option maxHeartbeats 4000000

namespace Footprint
/-- A certificate on the quoted scalar prologue: every statement leaves both
memory access sets empty, on every register state in which it executes. -/
def Empty (ss : List Stmt) := ∀ s, stmtsFoot ss s = (∅,∅)
def Silent (st : Stmt) := ∀ s, stmtFoot st s = (∅,∅)
theorem nil : Empty [] := by intro s; rw [stmtsFoot]
theorem cons (h : Silent a) (t : Empty rest) : Empty (a::rest) := by
  intro s; rw [stmtsFoot, h]; cases h : stepStmt a s <;> simp [Foot.seq]
  exact t _
theorem assign (h : ∀ s, opReads o s = ∅) : Silent (.assign _ _ name o) := by
  intro s; simp [stmtFoot,h]
theorem ifThen (h : ∀ s, opReads c s = ∅) (t : Empty body) : Silent (.ifThen c body) := by
  intro s; rw [stmtFoot,h]; cases hv : evalOp c s with
  | none => simp [Foot.seq]
  | some v => cases b : v.data PUnit.unit <;> simp [Foot.seq,b]
              exact t _
theorem ifElse (h : ∀ s, opReads c s = ∅) (y : Empty yes) (n : Empty no) : Silent (.ifThenElse c yes no) := by
  intro s; rw [stmtFoot,h]; cases hv : evalOp c s with
  | none => simp [Foot.seq]
  | some v => cases b : v.data PUnit.unit <;> simp [Foot.seq,b] <;> first | exact y _ | exact n _

def operand : Nat → Op d sh → Bool
  | 0, _ => Bool.false
  | _+1, .const _ | _+1, .constNat _ | _+1, .constInt _ | _+1, .constBool _ | _+1, .ref .. | _+1, .programId _ | _+1, .numPrograms _ | _+1, .ptrBase _ => Bool.true
  | n+1, .full _ a | n+1, .castNatToInt a | n+1, .castIntToNat a => operand n a
  | n+1, .ptrAdd _ a b | n+1, .add _ _ a b | n+1, .sub _ _ a b | n+1, .mul _ _ a b
  | n+1, .floorDiv _ _ a b | n+1, .lt _ _ a b | n+1, .eq _ _ a b | n+1, .mod _ _ a b
  | n+1, .bitXor _ a b | n+1, .le _ _ a b | n+1, .ne _ _ a b
  | n+1, .natRequire a b | n+1, .intRequire a b => operand n a && operand n b
  | n+1, .where c a b | n+1, .ite c a b => operand n c && operand n a && operand n b
  | _+1, .makeBlockPtr .. => Bool.true
  | n+1, .makeBlockPtrDynMetadata _ base _ _ strides offsets => operand n base && strides.all (operand n) && offsets.all (operand n)
  | _+1, _ => Bool.false
theorem operand_empty (n : Nat) (o : Op d sh) (cert : operand n o = Bool.true) (s : BlockState) : opReads o s = ∅ := by
  induction n generalizing d sh with
  | zero => cases cert
  | succ n ih =>
    cases o <;> simp_all [operand, opReads,List.all_eq_true]
def statement : Nat → Stmt → Bool
  | _+1, .assign _ _ _ op => operand 16 op
  | n+1, .ifThen c yes => operand 16 c && yes.all (statement n)
  | n+1, .ifThenElse c yes no => operand 16 c && yes.all (statement n) && no.all (statement n)
  | _, _ => Bool.false
theorem all_pure {test : Stmt → Bool} (ok : ∀ a, test a = Bool.true → Silent a)
    (ss : List Stmt) (check : ss.all test = Bool.true) : Empty ss := by
  induction ss with
  | nil => exact nil
  | cons a rest ih =>
    simp only [List.all_cons,Bool.and_eq_true] at check
    exact cons (ok _ check.1) (ih check.2)
theorem statement_empty (n : Nat) (st : Stmt) (check : statement n st = Bool.true) : Silent st := by
  induction n generalizing st with
  | zero => cases st <;> cases check
  | succ n ih =>
    cases st <;> simp only [statement, Bool.and_eq_true] at check
    all_goals first
      | exact assign (operand_empty _ _ check)
      | exact ifThen (operand_empty _ _ check.1) (all_pure ih _ check.2)
      | exact ifElse (operand_empty _ _ check.1.1) (all_pure ih _ check.1.2) (all_pure ih _ check.2)
      | contradiction


end Footprint

/-- Pinned unsplit repaired K17 on four PEs in two nodes. The client specializes
the source tile to 128 × 256 × 64 and interprets the host's first 132-CTA grid. -/
def kernel (rows k : Nat) := VeriTile.Bench.T07.repairedConsumer "A" "B" "C" "ready" "comm"
  (4*rows) 256 k 2 4 128 256 64 8 132 1 2 (by decide)
def args (pid : Nat) : LaunchArgs :=
  { agent := .cta ⟨2,[pid]⟩, numRanks := 4, symmetric := fun _ => Bool.true, waitReading := .eq
    order := fun _ _ => Equiv.refl _, wholeCta := Bool.true
    signalRegion := fun p => if p.region = "ready" ∧ p.offset < 4 then some (.nvshmem Bool.true) else none
    byteRange := fun _ p off n => if off.isNone && n == 8 && p.region == "ready" then some [p] else none }
/-- A nonzero FP16 output and nonzero FP16 inputs. The ready allocation has
already entered the NVSHMEM counting view with published value one. This
fixture assumes that initial publication and makes no producer-order claim. -/
def host (rows k : Nat) : DistState :=
  let reg := ({ (default : BlockState) with numPids := fun ax => if ax = 0 then 132 else 1 } : BlockState)
      |>.setReg "M" .int [] (Tile.scalar ((4*rows:Nat):Int))
      |>.setReg "N" .int [] (Tile.scalar (256:Int))
      |>.setReg "K" .int [] (Tile.scalar (k:Int))
  { (DistState.single reg) with
    numRanks:=4
    cell := fun p =>
      if p.region="ready" then .of .nat 1
      else .of .fp16 (some (if p.region="C" then 73 else 2)) }
def s (rows k pid : Nat) := (host rows k).view (args pid).agent
open private stepPrefixCode stepPrefixStmt stepPrefixStmt_eq from VeriTile.Dist.Frontend.TritonDist.Segments
/-- Evaluate conditional subtrees structurally. The equalities below identify
the result with the signed S3 evaluator on every input. -/
noncomputable def evalStage : Nat → Stmt → BlockState → Option BlockState
| 0, st, s => stepPrefixStmt st s
| d+1, .ifThen c yes, s => do
  let v ← evalOp c s
  if v.data PUnit.unit then yes.foldlM (fun t x => evalStage d x t) s else return s
| d+1, .ifThenElse c yes no, s => do
  let v ← evalOp c s
  (if v.data PUnit.unit then yes else no).foldlM (fun t x => evalStage d x t) s
| _+1, st, s => stepPrefixStmt st s

theorem fold_eq (step : Stmt → BlockState → Option BlockState)
    (eqn : ∀ x s, step x s=stepStmt x s) (ss : List Stmt) (s : BlockState) :
    ss.foldlM (fun t x => step x t) s = stepStmts ss s := by
  induction ss generalizing s with
  | nil => simp
  | cons a l ih =>
    simp only [List.foldlM_cons,stepStmts,eqn]
    cases e : stepStmt a s with
    | none => rfl
    | some t => simpa only [eqn] using ih t

theorem stage_eq (d : Nat) (st : Stmt) (s : BlockState) : evalStage d st s = stepStmt st s := by
  induction d generalizing st s with
  | zero => exact stepPrefixStmt_eq _ _
  | succ d ih =>
    cases st <;> try exact stepPrefixStmt_eq _ _
    all_goals
      rw [evalStage,stepStmt]
      simp only [fold_eq _ ih]
      all_goals congr 1
      all_goals funext v
      all_goals split <;> rfl


open private visitWork visitNodes visitNode visitIterations iterationBindings from VeriTile.Dist.Frontend.TritonDist.Segments
open private Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments
/-- Extract the prelude and the dynamic outer loop from the full quotation. -/
structure Pieces where
  pro : List Stmt
  idx : RegName
  bounds : LoopBounds
  iter : List Node
def pieces (rows k : Nat) : Pieces :=
  match (kernel rows k).nodes with
  | [.code pre,.loop idx bounds rest] => ⟨pre,idx,bounds,rest⟩
  | _ => ⟨[],"",.counted "",[]⟩
theorem exact_source (rows k) : (kernel rows k).nodes =
    [.code (pieces rows k).pro,.loop (pieces rows k).idx (pieces rows k).bounds (pieces rows k).iter] := by rfl
/-- Replay the extracted source statements, preserving the exact code for S4. -/
def fastPrefix (p : Prefix) (code : List Stmt) : Option Prefix := do
  guard (noAtomicStmts code)
  return ⟨← code.foldlM (fun t x => evalStage 3 x t) p.state,p.code++code⟩
theorem prefix_exact (p : Prefix) (code : List Stmt) : Prefix.run p code=fastPrefix p code := by
  unfold Prefix.run fastPrefix
  rw [fold_eq _ (stage_eq 3),stepPrefixCode_eq]
def pre (rows k pid : Nat) := fastPrefix ⟨s rows k pid,[]⟩ (pieces rows k).pro
def initialPC (b : Body) : Cursor := {b.start with work := [],returned:=none}
def st0 := (pre 128 0 1).get (by rfl')
theorem zero_bounds : iterationBindings st0.state (pieces 128 0).idx (pieces 128 0).bounds = some [] := by rfl'
/-- K=0 produces zero persistent iterations and no successor from actual entry. -/
theorem zero_cut : (kernel 128 0).start.prepare (args 1) (s 128 0 1) = some ⟨st0,none⟩ := by
  have prelude : Prefix.run ⟨s 128 0 1,[]⟩ (pieces 128 0).pro = some st0 := by rw [prefix_exact]; rfl'
  change visitWork (args 1) [.code (kernel 128 0).nodes] ⟨s 128 0 1,[]⟩ (initialPC (kernel 128 0)) = _
  rw [exact_source]
  simp only [visitWork,visitNodes,visitNode,prelude,zero_bounds,visitIterations,Bind.bind,Option.bind,Pure.pure]


structure Select where
  header : List Stmt
  cond : RegName
  select : List Stmt
  inner : Node
  work : List Stmt
def selectAt (p : Pieces) : Select :=
  match p.iter with
  | [.code h,.branch c [.code sel,inner] [],.code w] => ⟨h,c,sel,inner,w⟩
  | _ => ⟨[],"",[],.code [],[]⟩
def part := pieces 128 64
def work := selectAt part
theorem iter_eq : part.iter = [.code work.header,.branch work.cond [.code work.select,work.inner] [],
    .code work.work] := by rfl
def f0 := {state := s 128 64 1,code := [] : Prefix}
def take (p : Prefix) (ss : List Stmt) (h : (fastPrefix p ss).isSome) := (fastPrefix p ss).get h
def f1 := take f0 part.pro (by rfl')
def iter := Stmt.assign .int [] "_" (.constInt 0)
theorem bounds1 : iterationBindings f1.state part.idx part.bounds = some [iter] := by rfl'
def f2 := take f1 [iter] (by rfl')
def f3 := take f2 work.header (by rfl')
def f4 := take f3 work.select (by rfl')
theorem test : f3.state.regs .bool [] work.cond=some (Tile.scalar Bool.true) := by rfl'
open private Advance Advance.cut Advance.more from VeriTile.Dist.Frontend.TritonDist.Segments
def actualInner := visitNode (args 1) work.inner f4 (initialPC (kernel 128 64))
structure Stop where
  p : Prefix
  g : SiteGroup
  k : Cursor
def found : Option Stop := do
  let Advance.cut p g k ← actualInner | none
  return ⟨p,g,k⟩
def innerStop := found.get (by rfl')
theorem actual_stop : actualInner = some (Advance.cut innerStop.p innerStop.g innerStop.k) := by rfl'
def actualEvent := Event.wait (.word ⟨.global 2,"ready",3⟩) .eq 1 (.shmem .acquire)
theorem saw : innerStop.g.head.event = actualEvent := by rfl'
def firstCut := (kernel 128 64).start.prepare (args 1) (s 128 64 1)
/-- Starting at the first instruction reaches an actual return-carrying wait
cut after selection of the first tile. Only its remaining work stack is hidden. -/
theorem first_wait : ∃ w : List Work, firstCut = some ⟨innerStop.p,some (innerStop.g,{innerStop.k with work := innerStop.k.work ++ w})⟩ := by
  change ∃ w : List Work, visitWork (args 1) [.code (kernel 128 64).nodes] f0 (initialPC (kernel 128 64)) = some ⟨innerStop.p,some (innerStop.g,{innerStop.k with work := innerStop.k.work ++ w})⟩
  rw [exact_source]
  change ∃ w : List Work, visitWork _ [.code [.code part.pro,.loop part.idx part.bounds part.iter]] _ _ = some ⟨innerStop.p,some (innerStop.g,{innerStop.k with work := innerStop.k.work ++ w})⟩
  rw [iter_eq]
  have r1 : Prefix.run f0 part.pro = some f1 := by rw [prefix_exact]; rfl'
  have r2 : Prefix.run f1 [iter] = some f2 := by rw [prefix_exact]; rfl'
  have r3 : Prefix.run f2 work.header = some f3 := by rw [prefix_exact]; rfl'
  have r4 : Prefix.run f3 work.select = some f4 := by rw [prefix_exact]; rfl'

  have arrived := actual_stop
  unfold actualInner at arrived
  simp only [visitWork,visitNodes,visitNode,r1,bounds1,visitIterations,r2,r3,test,r4,arrived,
    Bind.bind,Option.bind,Pure.pure]
  simp only [Tile.scalar,ite_true,List.append_nil,List.append_assoc]
  exact ⟨_,rfl⟩

theorem first_code : Footprint.Empty innerStop.p.code := by
  apply Footprint.all_pure (Footprint.statement_empty 4)
  rfl'
theorem zero_code : Footprint.Empty st0.code := by
  apply Footprint.all_pure (Footprint.statement_empty 4)
  rfl'
theorem group_info : innerStop.g.tail = [] ∧ innerStop.g.head.store = none := by exact ⟨by rfl',by rfl'⟩
theorem tile_before_wait : (f4.state.regs .int [] "offs_am").map (·.data PUnit.unit) = some 384 ∧
    (f4.state.regs .int [] "offs_bn").map (·.data PUnit.unit) = some 0 := by exact ⟨by rfl',by rfl'⟩
#axiomsClean zero_cut
#axiomsClean first_wait

/-- Replay exactly the first code block already present on the returned source
cursor. This reads the captured return word before the A-descriptor guard. -/
def resumePrefix (pc : Cursor) (st : BlockState) : Option BlockState := do
  let .code [.code code] :: _ := pc.work | none
  stepStmts code (← pc.enter st)
def resumed (extra : List Work) (count : Nat) :=
  ({innerStop.k with work := innerStop.k.work ++ extra} : Cursor).resume innerStop.g [some (.of .nat count)]
def readiness (pc : Cursor) (state : BlockState) : Option Bool := do
  let st ← resumePrefix pc state
  let ready ← st.regs .bool [] "tile_ready"
  return ready.data PUnit.unit
/-- The actual source assignments produce true on the returned one. Replaying
the same assignments with a substituted zero sets the guard false. -/
theorem returned_ready (extra : List Work) :
    readiness (resumed extra 1) innerStop.p.state = some Bool.true ∧
    readiness (resumed extra 0) innerStop.p.state = some Bool.false := by
  constructor <;> unfold readiness resumePrefix
  all_goals simp only [← fold_eq _ (stage_eq 3)]
  all_goals rfl'

def actor := (args 1).agent
def slot : Addr := ⟨.global 2,"ready",3⟩
def emitted : Emission := ⟨actor,actualEvent,.noValue⟩
/-- Consumer grid for the pinned two-node case. All four rank starts are the
actual rank-specific quotations. This prefix exercises one of their CTAs. -/
def launch (k : Nat) (w : CellWrites) : Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  program a := agentProgram {args 1 with agent := a}
  start a := match a with
    | .cta ⟨r,[pid]⟩ =>
      if r < 4 ∧ pid < 132 then some (VeriTile.Bench.T07.repairedConsumer "A" "B" "C" "ready" "comm"
        512 256 k r 4 128 256 64 8 132 1 2 (by decide)).start else none
    | _ => none
  symm := (args 1).symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private theorem replay (k : Nat) (w : CellWrites) (b : Body) (c : CutResult)
    (prep : b.start.prepare (args 1) (s 128 k 1) = some c) :
    let seg := ((launch k w).program actor).segment b.start
    let replay := Segment.ofStmts actor c.evaluated.code
    let st := host 128 k
    seg.run st = some (st.setView actor c.evaluated.state) ∧
      seg.reads st = replay.reads st ∧ seg.writes st = replay.writes st := by
  let st := host 128 k
  let prepare := b.start.prepare (args 1) (s 128 k 1)
  have sr : (Segment.ofStmts actor c.evaluated.code).run st = some (st.setView actor c.evaluated.state) := by
    change (stepStmts _ _).map _ = _
    rw [Cursor.prepare_code_runs prep (show b.start.enter (s 128 k 1) = some _ by rfl)]
    rfl
  have dyn : (launch k w).program actor = agentProgram (args 1) := by rfl
  rw [dyn]
  have a : ((agentProgram (args 1)).segment b.start).run st =
      (prepare.bind fun cut => (Segment.ofStmts actor cut.evaluated.code).run st) := by rfl'
  have c₁ : ((agentProgram (args 1)).segment b.start).reads st =
      (match (generalizing := false) prepare, (some st : Option DistState) with
       | some cut, some start => (Segment.ofStmts actor cut.evaluated.code).reads start | _,_ => ∅) := by rfl'
  have c₂ : ((agentProgram (args 1)).segment b.start).writes st =
      (match (generalizing := false) prepare, (some st : Option DistState) with
       | some cut, some start => (Segment.ofStmts actor cut.evaluated.code).writes start | _,_ => ∅) := by rfl'
  simpa only [prepare,prep,Option.bind_some,sr] using And.intro a (And.intro c₁ c₂)

private theorem nextAt (k : Nat) (w : CellWrites) (b : Body) :
    ((launch k w).program actor).next b.start (host 128 k) =
      (match (b.start.prepare (args 1) (s 128 k 1)).bind (·.next) with
       | none => .finish
       | some (g,j) => .emitGroup (g.head.emission actor) (g.tail.map (·.emission actor)) (j.resume g)) := by rfl'

/-- Execute the prelude and the EQ1 acquire in the signed S4 scheduler. All
physical cells, including every other CTA's output, survive this prefix. -/
theorem first_run (w : CellWrites) : ∃ f,
    Run (launch 64 w) ((launch 64 w).initial (host 128 64)) [.agent actor,.agent actor] f ∧
    f.trace = [(actor,actualEvent)] ∧ (∀ p, f.mem.cell p = (host 128 64).cell p) ∧
    ∃ pc, f.pc actor = some (.ready pc) ∧ readiness pc (f.mem.view actor) = some Bool.true := by
  obtain ⟨work,ready⟩ := first_wait
  let b := kernel 128 64
  let j := {innerStop.k with work := innerStop.k.work ++ work}
  let c : CutResult := ⟨innerStop.p,some (innerStop.g,j)⟩
  let σ := host 128 64
  let l := launch 64 w
  let init := l.initial σ
  let seg := (l.program actor).segment b.start
  let mem := σ.setView actor innerStop.p.state
  have prep : b.start.prepare (args 1) (s 128 64 1) = some c := ready
  obtain ⟨sr,read,write⟩ := replay 64 w b c prep
  have foot : ∀ bs, stmtsFoot innerStop.p.code bs = (∅,∅) := first_code
  have hr : seg.reads σ = ∅ := by
    apply read.trans; ext p; simp [Segment.ofStmts,c,foot]
  have hw : seg.writes σ = ∅ := by
    apply write.trans; ext p; simp [Segment.ofStmts,c,foot]
  have segstep := step.segment (l := l) (s := init) (a := actor) (pc := b.start) (seg := seg)
    (by rfl) rfl (by rfl) (by
      intro p hp
      change p ∈ seg.reads σ ∪ seg.writes σ at hp
      rw [hr,hw] at hp
      exact False.elim (hp.elim id id)) sr
  have phys : ∀ p, mem.cell p = σ.cell p := by
    intro p
    apply (Segment.ofStmts_footprintSound ⟨2,[1]⟩ innerStop.p.code).frame σ mem _ p
    · simp [Segment.ofStmts, foot]
    · change (stepStmts _ _).map _ = _
      rw [Cursor.prepare_code_runs prep (show b.start.enter (s 128 64 1) = some _ by rfl)]
      rfl
  let mid : Machine := ⟨mem,[.segment actor (seg.reads σ) (seg.writes σ)],[]⟩
  have fire : Fire l mid emitted mem [] (some (.of .nat 1)) := by
    apply Fire.wait _ _ _ _ _ 1
    · change (mem.cell slot).readAs .nat = _
      rw [phys]; rfl
    · rfl
  have group : FireGroup l actor mid [emitted] ⟨mem,mid.history ++ [.issued actor emitted],[]⟩ [some (.of .nat 1)] := by
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · intro kind p mode h
      change (kind,p,mode) ∈ [(_,slot,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h
      rw [h.2.1]
      change AccessibleAt (args 1).symmetric actor slot
      decide
    · intro _ _ _ _; simp [mid,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]
    · simp [mid,PendingFence]
  have eqn : innerStop.g.head.emission actor = emitted := by rfl'
  have hn := nextAt 64 w b
  rw [prep] at hn
  simp only [Option.bind_some,c,group_info.1,List.map_nil,eqn] at hn
  refine ⟨_,.cons segstep (.cons (.fire (k := j.resume innerStop.g) ?_ ?_ group) (.nil _)),rfl,phys,(resumed work 1),?_,?_⟩
  · change Function.update init.pc actor (((l.program actor).next b.start σ).cursor) actor = _
    rw [Function.update_self,hn]; rfl
  · intro x h; simp only [List.mem_singleton] at h; subst x; rfl
  · simp only [Function.update_self]
    <;> rfl
  · have same : mem.view actor = innerStop.p.state := by
      apply DistState.view_setView_after_stepStmts (c := ⟨2,[1]⟩) rfl σ innerStop.p.code
      exact Cursor.prepare_code_runs prep (show b.start.enter (s 128 64 1) = some _ by rfl)
    change readiness (resumed work 1) (mem.view actor) = some Bool.true
    rw [same]
    exact (returned_ready work).1

/-- The same physical flag at zero cannot satisfy the source emission. Other
ready words keep their initial value one. -/
theorem zero_flag_blocks (w : CellWrites) :
    let mem := (host 128 64).putCell slot (.of .nat 0)
    ¬ ∃ post pending v, Fire (launch 64 w) ⟨mem,[],[]⟩ emitted post pending v := by
  dsimp only
  rintro ⟨m,q,v,h⟩
  cases h with
  | wait _ _ _ _ _ old read enabled =>
    have atZero : some 0 = some old := by
      change (((host 128 64).putCell slot (.of .nat 0)).cell slot).readAs .nat = some old at read
      simpa only [DistState.cell_putCell] using read
    cases Option.some.inj atZero
    exact (by decide : (0 : Nat) ≠ 1) enabled

/-- A zero-K launch returns from the actual source entry without storing C. -/
theorem zero_run (w : CellWrites) : ∃ f,
    Run (launch 0 w) ((launch 0 w).initial (host 128 0)) [.agent actor] f ∧
    f.pc actor = none ∧ f.trace = [] ∧
    (∀ p, f.mem.cell p = (host 128 0).cell p) := by
  let b := kernel 128 0
  let c : CutResult := ⟨st0,none⟩
  let σ := host 128 0
  let l := launch 0 w
  let init := l.initial σ
  let seg := (l.program actor).segment b.start
  let mem := σ.setView actor st0.state
  have prep : b.start.prepare (args 1) (s 128 0 1) = some c := zero_cut
  obtain ⟨sr,read,write⟩ := replay 0 w b c prep
  have foot : ∀ bs, stmtsFoot st0.code bs = (∅,∅) := zero_code
  have hr : seg.reads σ = ∅ := by
    apply read.trans; ext p; simp [Segment.ofStmts,c,foot]
  have hw : seg.writes σ = ∅ := by
    apply write.trans; ext p; simp [Segment.ofStmts,c,foot]
  have segstep := step.segment (l := l) (s := init) (a := actor) (pc := b.start) (seg := seg)
    (by rfl) rfl (by rfl) (by
      intro p hp
      change p ∈ seg.reads σ ∪ seg.writes σ at hp
      rw [hr,hw] at hp
      exact False.elim (hp.elim id id)) sr
  have hn := nextAt 0 w b
  rw [prep] at hn
  have raw : (Segment.ofStmts actor st0.code).run σ = some mem := by
    change (stepStmts _ _).map _ = _
    rw [Cursor.prepare_code_runs prep (show b.start.enter (s 128 0 1) = some _ by rfl)]
    rfl
  have phys (p : Addr) : mem.cell p = σ.cell p := by
    apply (Segment.ofStmts_footprintSound ⟨2,[1]⟩ st0.code).frame σ mem raw p
    simp [Segment.ofStmts,foot]
  refine ⟨_,.cons segstep (.nil _),?_,rfl,phys⟩
  change Function.update init.pc actor (((l.program actor).next b.start σ).cursor) actor = _
  rw [Function.update_self,hn]
  rfl
#axiomsClean first_run
#axiomsClean zero_flag_blocks
#axiomsClean zero_run


namespace Shape
/-- Select the three signed S3 slices that compute the first persistent tile.
The following cursor starts exactly at the resulting source wait loop. -/
def sectionCodes (rows : Nat) : List (List Stmt) :=
  match (kernel rows 64).nodes with
  | [.code pre,.loop _ _ [.code head,.branch _ (.code select :: _) [],_]] => [pre,head,select]
  | _ => []
def selectedState (rows pid : Nat) := (sectionCodes rows).foldlM
  (fun t part => part.foldlM (fun u cmd => evalStage 3 cmd u) t) (s rows 64 pid)
def result (rows pid : Nat) : Option (Int × Int × Int) := do
  let t ← selectedState rows pid
  let read (n : RegName) := (t.regs .int [] n).map (·.data PUnit.unit)
  return (← read "offs_am",← read "rank_beg",← read "rank_end")
theorem misaligned_selection : result 129 1 = some (640,4,3) := by rfl'
theorem aligned_selection : result 128 1 = some (384,3,3) := by rfl'

def waitLoop (rows : Nat) : List Node :=
  match (kernel rows 64).nodes with
  | [.code _,.loop _ _ [.code _,.branch _ (.code _ :: w :: _) [],_]] => [w]
  | _ => []
def waitCut (rows pid : Nat) : Option (Option Event) := do
  let st ← selectedState rows pid
  let pc : Cursor := { (kernel rows 64).start with work := [.code (waitLoop rows)] }
  let c ← pc.prepare (args pid) st
  return c.next.map (·.1.head.event)
theorem missing_wait : waitCut 129 1 = some none := by rfl'
theorem valid_wait : waitCut 129 0 = some (some (.wait (.word ⟨.global 2,"ready",3⟩) .eq 1 (.shmem .acquire))) := by rfl'
theorem mapped : [0,1,2,3,4].map (result 129) =
    [some (512,3,3),some (640,4,3),some (768,5,3),some (896,6,3),some (0,0,0)] := by rfl'

#axiomsClean mapped
#axiomsClean missing_wait
#axiomsClean valid_wait
end Shape
end
end VeriTile.Bench.T07.Concurrent
