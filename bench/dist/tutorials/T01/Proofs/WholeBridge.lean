import bench.dist.tutorials.T01.Proofs.SourceExit
import bench.dist.tutorials.T01.Proofs.PrefixExtension
import bench.dist.tutorials.T01.Proofs.HostSignals

/-! Whole-source bridge for the fixed T01 kernel (`hostLaunch rd physicalWriter`).
Every compiled S4 run from an admissible host launch state refines the role-local
`GridStep` protocol, keeps `pending = []`, reaches the exact terminal signal table
(`128` on slots 0–8, `126` on slots 9–31 on both PEs) whenever `Complete` holds,
certifies `OutputMatches 2` on every completed schedule, and satisfies signed
`CanCompleteFromEveryPrefix` under both `EQ` and `GE`. -/
namespace VeriTile.Bench.T01.Fixed.WholeBridge
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution ConsumerOutput SourceProgress SlotProtocol

open private intBindings iterationBindings intReg natReg stepPrefixCode visitWork visitNodes visitNode visitSite visitIterations
  Advance Advance.more Advance.cut Prefix.run lowerSite lowerDL lowerShmem lowerExtra
  operandNat scalarAddress operandAddress operandValue scalarNat readOperand pointerAddr writeCode
  scalarResult copyResult pointerResult CallSite.operandType CallSite.checkedReading operandName
  SignalStorage.agrees reordered shmemEventWork
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private lanes copied copied_lane copy ptr baseWord output natBlock natSlot natLane readback
  from bench.dist.tutorials.T01.Proofs.Output
open private fold_frame writeback_frame from bench.dist.tutorials.T01.Correct
open private prologueStmt prologueOp prologueOp_empty prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private appendRun from bench.dist.tutorials.T01.Proofs.HandoffExecution
open private along from bench.dist.tutorials.T01.Proofs.PrefixExtension
open private outside from bench.dist.tutorials.T01.Proofs.SourceExit

/-! ## Section 1: CTA roles, strided items, and discrete phase machine -/

def isProd (q : CTA) : Bool := decide (q.2.val < producers)

def rolePid (q : CTA) : Nat :=
  if q.2.val < producers then q.2.val else q.2.val - producers

def strideOf (q : CTA) : Nat :=
  if q.2.val < producers then producers else consumers

def iterCount (q : CTA) : Nat :=
  (inputItems - rolePid q + strideOf q - 1) / strideOf q

def itemOf (q : CTA) (j : Nat) : Nat :=
  rolePid q + j * strideOf q

def destRank (q : CTA) : Fin 2 :=
  if q.2.val < producers then ⟨(q.1.val + 1) % 2, Nat.mod_lt _ (by decide)⟩ else q.1

def ctaOf (q : CTA) : Cta := ⟨q.1.val, [q.2.val]⟩

theorem iterCount_pos (q : CTA) : 0 < iterCount q := by
  have h := q.2.isLt
  unfold iterCount rolePid strideOf inputItems producers consumers
  split <;> omega

theorem itemOf_lt_iff (q : CTA) (j : Nat) : itemOf q j < inputItems ↔ j < iterCount q := by
  have h := q.2.isLt
  unfold itemOf iterCount rolePid strideOf inputItems producers consumers
  split <;> omega

theorem itemOf_bound {q : CTA} {j : Nat} (hj : j < iterCount q) : itemOf q j < inputItems :=
  (itemOf_lt_iff q j).mpr hj

theorem itemOf_div_lt (q : CTA) {j : Nat} (hj : j < iterCount q) : itemOf q j / slots < 64 := by
  have h := itemOf_bound hj
  unfold inputItems slots at *; omega

def allBindings (q : CTA) : List Stmt :=
  intBindings "i" (rolePid q) inputItems (strideOf q)

private theorem castList (xs : List Nat) :
    (List.flatMap (fun (k : Nat) => [(k : Int)]) xs) = xs.map (fun (k : Nat) => (k : Int)) := by
  induction xs <;> simp_all

theorem allBindings_length (q : CTA) : (allBindings q).length = iterCount q := by
  have hq := q.2.isLt
  have hne : strideOf q ≠ 0 := by unfold strideOf producers consumers; split <;> omega
  have hcnt : ((inputItems - (rolePid q : Int)).toNat + strideOf q - 1) / strideOf q = iterCount q := by
    unfold iterCount rolePid strideOf inputItems producers consumers
    split <;> omega
  unfold allBindings intBindings
  simp only [hne, ite_false, hcnt, List.length_map]
  change (List.flatMap (fun (k : Nat) => [(k : Int)]) (List.range (iterCount q))).length = _
  rw [castList, List.length_map, List.length_range]

theorem allBindings_drop_lt (q : CTA) {j : Nat} (hj : j < iterCount q) :
    (allBindings q).drop j =
      Stmt.assign .int [] "i" (.constInt (itemOf q j : Int)) :: (allBindings q).drop (j + 1) := by
  have hlen : j < (allBindings q).length := by rw [allBindings_length]; exact hj
  rw [List.drop_eq_getElem_cons hlen]
  congr 1
  have hq := q.2.isLt
  have hne : strideOf q ≠ 0 := by unfold strideOf producers consumers; split <;> omega
  have hcnt : ((inputItems - (rolePid q : Int)).toNat + strideOf q - 1) / strideOf q = iterCount q := by
    unfold iterCount rolePid strideOf inputItems producers consumers
    split <;> omega
  unfold allBindings intBindings
  simp only [hne, ite_false, hcnt, List.getElem_map]
  apply congrArg (fun z : Int => Stmt.assign .int [] "i" (.constInt z))
  have hflat : (do let k ← List.range (iterCount q); pure (k : Int)) =
      (List.range (iterCount q)).map (fun k : Nat => (k : Int)) := by
    change List.flatMap (fun k : Nat => [(k : Int)]) (List.range (iterCount q)) = _
    exact castList _
  simp only [hflat, List.getElem_map, List.getElem_range]
  unfold itemOf
  push_cast
  rfl

theorem allBindings_drop_done (q : CTA) : (allBindings q).drop (iterCount q) = [] := by
  rw [List.drop_eq_nil_iff, allBindings_length]

/-- The 12 micro-states inside one loop iteration of a T01 CTA. -/
inductive StepKind where
  | waitWait | waitReady
  | arrWait | arrReady
  | phaseWait | phaseReady
  | shmemWait | shmemReady
  | sysWait | sysReady
  | setWait | setReady
deriving DecidableEq

def StepKind.ord : StepKind → Nat
  | .waitWait => 0
  | .waitReady => 1
  | .arrWait => 2
  | .arrReady => 3
  | .phaseWait => 4
  | .phaseReady => 5
  | .shmemWait => 6
  | .shmemReady => 7
  | .sysWait => 8
  | .sysReady => 9
  | .setWait => 10
  | .setReady => 11

/-- Discrete phase of one compiled T01 CTA. -/
inductive Phase where
  | entry
  | iter (j : Nat) (kind : StepKind)
  | done
deriving DecidableEq

/-- Exact remaining scheduler steps for CTA `q` from phase `ph` to `done`. -/
def remaining (q : CTA) : Phase → Nat
  | .entry => 12 * iterCount q + 1
  | .iter j k => 12 * (iterCount q - j - 1) + (12 - k.ord)
  | .done => 0

def Phase.valid (q : CTA) : Phase → Prop
  | .entry => True
  | .iter j _ => j < iterCount q
  | .done => True

/-- Number of `__syncthreads()` arrivals issued so far by CTA `q` in phase `ph`. -/
def arrivalsOf (q : CTA) : Phase → Nat
  | .entry => 0
  | .iter j k => if k.ord ≥ 3 then j + 1 else j
  | .done => iterCount q

/-! ## Section 2: Computable source AST decomposition for `(body 2 r).nodes` -/

def prodNodes (r : Nat) : List Node :=
  match (body 2 r).nodes with
  | [_, .branch _ [_, .loop _ _ pn] _] => pn
  | _ => []

def consNodes (r : Nat) : List Node :=
  match (body 2 r).nodes with
  | [_, .branch _ _ [_, .branch _ [_, .loop _ _ cn] []]] => cn
  | _ => []

def loopNodes (q : CTA) : List Node :=
  if isProd q then prodNodes q.1.val else consNodes q.1.val

private def dummySite : CallSite :=
  ⟨0, .handoff Bool.true, [], none, none, [], none, Bool.false, []⟩

private def nodeCodeAt (ns : List Node) (idx : Nat) : List Stmt :=
  match ns[idx]? with | some (.code cs) => cs | _ => []

private def nodeSiteAt (ns : List Node) (idx : Nat) : CallSite :=
  match ns[idx]? with | some (.site s) => s | _ => dummySite

-- Producer loop nodes (identical on rank 0 and rank 1)
private def pCode0 := nodeCodeAt (prodNodes 0) 0
private def pSite1 := nodeSiteAt (prodNodes 0) 1
private def pCode2 := nodeCodeAt (prodNodes 0) 2
private def pSite0 := nodeSiteAt (prodNodes 0) 3
private def pCode4 := nodeCodeAt (prodNodes 0) 4
private def pSite2 := nodeSiteAt (prodNodes 0) 5
private def pCode6 := nodeCodeAt (prodNodes 0) 6
private def pSite4 := nodeSiteAt (prodNodes 0) 7
private def pCode8 := nodeCodeAt (prodNodes 0) 8
private def pSite3 := nodeSiteAt (prodNodes 0) 9
private def pCode10 := nodeCodeAt (prodNodes 0) 10
private def pSite5 := nodeSiteAt (prodNodes 0) 11
private def pSite6 := nodeSiteAt (prodNodes 0) 12
private def pSite7 := nodeSiteAt (prodNodes 0) 13
private def pCode14 := nodeCodeAt (prodNodes 0) 14
private def pSite8 := nodeSiteAt (prodNodes 0) 15

private theorem prodNodes_eq (r : Fin 2) :
    prodNodes r.val =
      [.code pCode0, .site pSite1, .code pCode2, .site pSite0,
       .code pCode4, .site pSite2, .code pCode6, .site pSite4,
       .code pCode8, .site pSite3, .code pCode10, .site pSite5,
       .site pSite6, .site pSite7, .code pCode14, .site pSite8] := by
  fin_cases r <;> rfl'

-- Consumer loop nodes (identical on rank 0 and rank 1 except node 8's rank constant)
private def cCode0 := nodeCodeAt (consNodes 0) 0
private def cSite9 := nodeSiteAt (consNodes 0) 1
private def cCode2 := nodeCodeAt (consNodes 0) 2
private def cSite10 := nodeSiteAt (consNodes 0) 3
private def cCode4 := nodeCodeAt (consNodes 0) 4
private def cSite11 := nodeSiteAt (consNodes 0) 5
private def cSite12 := nodeSiteAt (consNodes 0) 6
private def cSite13 := nodeSiteAt (consNodes 0) 7
private def cCode8 (r : Nat) := nodeCodeAt (consNodes r) 8
private def cSite14 := nodeSiteAt (consNodes 0) 9

private theorem consNodes_eq (r : Fin 2) :
    consNodes r.val =
      [.code cCode0, .site cSite9, .code cCode2, .site cSite10,
       .code cCode4, .site cSite11, .site cSite12, .site cSite13,
       .code (cCode8 r.val), .site cSite14] := by
  fin_cases r <;> rfl'

-- Pure/noAtomic certificates for all code blocks
private theorem pCode0_pure : pCode0.all prologueStmt = Bool.true := by rfl'
private theorem pCode2_pure : pCode2.all prologueStmt = Bool.true := by rfl'
private theorem pCode4_pure : pCode4.all prologueStmt = Bool.true := by rfl'
private theorem pCode6_pure : pCode6.all prologueStmt = Bool.true := by rfl'
private theorem pCode8_pure : pCode8.all prologueStmt = Bool.true := by rfl'
private theorem pCode14_pure : pCode14.all prologueStmt = Bool.true := by rfl'
private theorem cCode0_pure : cCode0.all prologueStmt = Bool.true := by rfl'
private theorem cCode2_pure : cCode2.all prologueStmt = Bool.true := by rfl'
private theorem cCode8_pure (r : Fin 2) : (cCode8 r.val).all prologueStmt = Bool.true := by
  fin_cases r <;> rfl'

private theorem pCode0_noAt : noAtomicStmts pCode0 = Bool.true := by rfl'
private theorem pCode2_noAt : noAtomicStmts pCode2 = Bool.true := by rfl'
private theorem pCode4_noAt : noAtomicStmts pCode4 = Bool.true := by rfl'
private theorem pCode6_noAt : noAtomicStmts pCode6 = Bool.true := by rfl'
private theorem pCode8_noAt : noAtomicStmts pCode8 = Bool.true := by rfl'
private theorem pCode10_noAt : noAtomicStmts pCode10 = Bool.true := by rfl'
private theorem pCode14_noAt : noAtomicStmts pCode14 = Bool.true := by rfl'
private theorem cCode0_noAt : noAtomicStmts cCode0 = Bool.true := by rfl'
private theorem cCode2_noAt : noAtomicStmts cCode2 = Bool.true := by rfl'
private theorem cCode4_noAt : noAtomicStmts cCode4 = Bool.true := by rfl'
private theorem cCode8_noAt (r : Fin 2) : noAtomicStmts (cCode8 r.val) = Bool.true := by
  fin_cases r <;> rfl'

-- Exact statement specs for all code blocks
private def queueDivisor : Op .int [] :=
  let d := Op.castNatToInt (.constNat 32)
  .intRequire (.ne .int .nil d (.constInt 0)) d

private def slotOp : Op .int [] :=
  Op.truncMod .nil (.ref .int [] "i") queueDivisor
private def genOp : Op .int [] :=
  Op.truncDiv .nil (.ref .int [] "i") queueDivisor
private def sigBase : Op .ptr [] := .ptrBase ("signal" : RegionName)

private theorem pCode0_spec : pCode0 = [
    .assign .int [] "queue_offset" slotOp,
    .assign .int [] "queue_repeat" genOp,
    .assign .ptr [] "__triton_dist_site1_arg0" (.ptrAdd .nil sigBase (.constNat 0)),
    .assign .nat [] "__triton_dist_site1_arg1" (.ref .nat [] "peer_rank")
  ] := by rfl'

private theorem pCode2_spec : pCode2 = [
    .assign .ptr [] "__triton_dist_site0_arg0"
      (.ptrAdd .nil (.ref .ptr [] "__triton_dist_site1_result") (.castIntToNat (.ref .int [] "queue_offset"))),
    .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1),
    .assign .int [] "__triton_dist_site0_arg2" (.mul .int .nil (.ref .int [] "queue_repeat") (.constInt 2))
  ] := by rfl'

private theorem pCode4_spec : pCode4 = [
    .assign .nat [] "token" (.ref .nat [] "__triton_dist_site0_result"),
    .assign .ptr [] "__triton_dist_site2_arg0" (.ref .ptr [] "input_ptr")
  ] := by rfl'

private theorem pCode6_spec : pCode6 = [
    .assign .ptr [] "input_ptr" (.ref .ptr [] "__triton_dist_site2_result"),
    .assign .ptr [] "__triton_dist_site4_arg0" (.ptrAdd .nil (.ref .ptr [] "queue_ptr") (.constNat 0)),
    .assign .nat [] "__triton_dist_site4_arg1" (.ref .nat [] "peer_rank")
  ] := by rfl'

private theorem pCode8_spec : pCode8 = [
    .assign .ptr [] "__triton_dist_site3_arg0" (.ref .ptr [] "__triton_dist_site4_result")
  ] := by rfl'

private theorem pCode10_spec : pCode10 =
    .assign .ptr [] "remote_queue_ptr" (.ref .ptr [] "__triton_dist_site3_result") :: Output.send := by
  rfl'

private theorem pCode14_spec : pCode14 = [
    .assign .ptr [] "__triton_dist_site8_arg0"
      (.ptrAdd .nil sigBase (.castIntToNat (.ref .int [] "queue_offset"))),
    .assign .nat [] "__triton_dist_site8_arg1" (.ref .nat [] "peer_rank"),
    .assign .int [] "__triton_dist_site8_arg2"
      (.add .int .nil (.mul .int .nil (.ref .int [] "queue_repeat") (.constInt 2)) (.constInt 1))
  ] := by rfl'

private theorem cCode0_spec : cCode0 = [
    .assign .int [] "queue_offset" slotOp,
    .assign .int [] "queue_repeat" genOp,
    .assign .ptr [] "__triton_dist_site9_arg0"
      (.ptrAdd .nil sigBase (.castIntToNat (.ref .int [] "queue_offset"))),
    .assign .nat [] "__triton_dist_site9_arg1" (.constNat 1),
    .assign .int [] "__triton_dist_site9_arg2"
      (.add .int .nil (.mul .int .nil (.ref .int [] "queue_repeat") (.constInt 2)) (.constInt 1))
  ] := by rfl'

private theorem cCode2_spec : cCode2 = [
    .assign .nat [] "token" (.ref .nat [] "__triton_dist_site9_result"),
    .assign .ptr [] "__triton_dist_site10_arg0" (.ref .ptr [] "queue_ptr")
  ] := by rfl'

private theorem cCode4_spec : cCode4 =
    .assign .ptr [] "queue_ptr" (.ref .ptr [] "__triton_dist_site10_result") :: Output.receive := by
  rfl'

private theorem cCode8_spec (r : Fin 2) : cCode8 r.val = [
    .assign .ptr [] "__triton_dist_site14_arg0"
      (.ptrAdd .nil sigBase (.castIntToNat (.ref .int [] "queue_offset"))),
    .assign .nat [] "__triton_dist_site14_arg1" (.constNat r.val),
    .assign .int [] "__triton_dist_site14_arg2"
      (.add .int .nil (.mul .int .nil (.ref .int [] "queue_repeat") (.constInt 2)) (.constInt 2))
  ] := by fin_cases r <;> rfl'

/-! ## Section 3: Generic site lowering lemmas (parametric in item and state) -/

private theorem lower_dl_notify_gen (rd : DL.WaitReading) (r : Fin 2) (pid peer off val : Nat)
    (hpeer : peer < 2) (hval : val < 2^63) (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 a2 : Lean.Syntax) (n0 n1 n2 : RegName)
    (hcall : site.call = .dl (.notify a0 a1 a2 .intraNode .set))
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩)
    (ht1 : CallSite.operandType site a1 = some ⟨n1, .nat, []⟩)
    (ht2 : CallSite.operandType site a2 = some ⟨n2, .int, []⟩)
    (hstor : CallSite.checkedReading site (launchArgs rd 2 r pid).signalRegion ⟨.global peer, "signal", off⟩ = some (some .int64))
    (hr0 : s.regs .ptr [] n0 = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] n1 = some (Tile.scalar peer))
    (hr2 : s.regs .int [] n2 = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some (pc, [Work.emit { head := .mk (.bump ⟨.word ⟨.global peer, "signal", off⟩, .set, val, .atomic .sys .release⟩) none }]) := by
  have hneg : ¬ ((val : Int) < 0) := Int.not_lt.mpr (Int.natCast_nonneg val)
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) "signal" off = ⟨.global r.val, "signal", off⟩ := rfl
  have hacc : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, "signal", off⟩ := ⟨trivial, Or.inl rfl⟩
  have hsymm : VeriTile.Dist.symmAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      ⟨.global r.val, "signal", off⟩ peer = some ⟨.global peer, "signal", off⟩ := by
    simp [VeriTile.Dist.symmAt]
  have hnot : DL.notify (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      ⟨.global r.val, "signal", off⟩ peer val .intraNode .set =
      some (.bump ⟨.word ⟨.global peer, "signal", off⟩, .set, val, .atomic .sys .release⟩) := by
    simp [DL.notify, hsymm]
  have hstor' : CallSite.checkedReading site
      (fun p => if (p.region == { name := "signal" }) = Bool.true then some .int64 else none)
      ⟨.global peer, "signal", off⟩ = some (some .int64) := by
    simpa [launchArgs] using hstor
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, scalarAddress, operandAddress, operandValue, operandNat,
    readOperand, pointerAddr, scalarNat,
    ht0, ht1, ht2, hr0, hr1, hr2, Tile.scalar, TileShape.allIndices,
    List.head?, List.isEmpty, Option.bind_some, Option.map_some, MemCell.of, MemCell.readAs,
    dite_true, cast_eq, haddr, hneg, ite_false, Int.toNat_natCast, launchArgs, hpeer, guard, ite_true, hacc,
    hsymm, hnot, hstor', Option.join, id_eq, discard, Functor.mapConst, Function.comp_apply,
    VeriTile.Dist.Frontend.SignalRegion.typedOperand,
    VeriTile.Dist.Frontend.SignalRegion.Reading.limit, hval, bind, pure]
  rfl

private theorem lower_dl_wait_gen (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (regName : RegionName) (dst : Fin 2) (off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 a2 : Lean.Syntax) (n0 n1 n2 destName : RegName)
    (hcall : site.call = .dl (.wait a0 a1 a2 .sys .acquire))
    (hdest : site.dest = some ⟨destName, .nat, []⟩)
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩)
    (ht1 : CallSite.operandType site a1 = some ⟨n1, .nat, []⟩)
    (ht2 : CallSite.operandType site a2 = some ⟨n2, .int, []⟩)
    (haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) regName off = ⟨.global dst.val, "signal", off⟩)
    (hstor : CallSite.checkedReading site (launchArgs rd 2 r pid).signalRegion ⟨.global dst.val, "signal", off⟩ = some (some .int64))
    (hr0 : s.regs .ptr [] n0 = some (Tile.scalar (regName, off)))
    (hr1 : s.regs .nat [] n1 = some (Tile.scalar (1 : Nat)))
    (hr2 : s.regs .int [] n2 = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some (pc, [Work.emit { head := .mk (firstWait rd dst off val) none },
                 .finishWait site.id,
                 .code [.code [.assign .nat [] destName (.constNat site.id)]]]) := by
  have hneg : ¬ ((val : Int) < 0) := Int.not_lt.mpr (Int.natCast_nonneg val)
  have hacc : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global dst.val, "signal", off⟩ := ⟨trivial, Or.inr (by simp)⟩
  have hstor' : CallSite.checkedReading site
      (fun p => if (p.region == { name := "signal" }) = Bool.true then some .int64 else none)
      ⟨.global dst.val, "signal", off⟩ = some (some .int64) := by
    simpa [launchArgs] using hstor
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, scalarAddress, operandAddress, operandValue, operandNat,
    readOperand, pointerAddr, scalarNat,
    ht0, ht1, ht2, hr0, hr1, hr2, Tile.scalar, TileShape.allIndices,
    List.head?, List.isEmpty, Option.bind_some, Option.map_some, MemCell.of, MemCell.readAs,
    dite_true, cast_eq, haddr, hneg, ite_false, Int.toNat_natCast, launchArgs, guard, ite_true, hacc,
    hstor', Option.join, id_eq, discard, Functor.mapConst, Function.comp_apply,
    VeriTile.Dist.Frontend.SignalRegion.typedOperand,
    VeriTile.Dist.Frontend.SignalRegion.Reading.limit, hval,
    List.range_one, List.all_cons, List.all_nil, Nat.add_zero, Option.isSome_some,
    Bool.and_true, scalarResult, hdest, reordered, List.finRange_succ, List.finRange_zero,
    Equiv.refl_apply, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
    writeCode, DL.Wait.event, firstWait, waitCmp, bind, pure]
  cases rd <;> rfl

private theorem lower_dl_symmAt_gen (rd : DL.WaitReading) (r : Fin 2) (pid peer : Nat)
    (reg : RegionName) (hsym : reg = "signal" ∨ reg = "queue") (hpeer : peer < 2)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 : Lean.Syntax) (n0 n1 destName : RegName)
    (hcall : site.call = .dl (.symmAt a0 a1))
    (hdest : site.dest = some ⟨destName, .ptr, []⟩)
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩)
    (ht1 : CallSite.operandType site a1 = some ⟨n1, .nat, []⟩)
    (hr0 : s.regs .ptr [] n0 = some (Tile.scalar (reg, (0 : Nat))))
    (hr1 : s.regs .nat [] n1 = some (Tile.scalar peer)) :
    let remoteName := ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global peer) reg
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some (pc, [.code [.code [.assign .ptr [] destName (.ptrAdd .nil (.ptrBase remoteName) (.constNat 0))]]]) := by
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) reg 0 = ⟨.global r.val, reg, 0⟩ := by
    rcases hsym with rfl | rfl <;> rfl
  have hacc : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global r.val, reg, 0⟩ := ⟨trivial, Or.inl rfl⟩
  have haccPeer : AccessibleAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      (.cta ⟨r.val, [pid]⟩) ⟨.global peer, reg, 0⟩ := by
    rcases hsym with rfl | rfl <;> exact ⟨trivial, Or.inr (by simp)⟩
  have hsymm : VeriTile.Dist.symmAt (fun region => decide (region = { name := "signal" }) || decide (region = { name := "queue" }))
      ⟨.global r.val, reg, 0⟩ peer = some ⟨.global peer, reg, 0⟩ := by
    rcases hsym with rfl | rfl <;> simp [VeriTile.Dist.symmAt]
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, scalarAddress, operandAddress, operandValue, operandNat,
    readOperand, pointerAddr, scalarNat,
    ht0, ht1, hr0, hr1, Tile.scalar, TileShape.allIndices,
    List.head?, List.isEmpty, Option.bind_some, MemCell.of, MemCell.readAs,
    dite_true, cast_eq, haddr, launchArgs, hpeer, guard, ite_true, hacc, haccPeer, hsymm,
    pointerResult, hdest, writeCode, bind, pure]
  rfl

private theorem lower_dl_consumeToken_gen (rd : DL.WaitReading) (r : Fin 2) (pid wid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (a0 a1 : Lean.Syntax) (n0 destName : RegName)
    (hcall : site.call = .dl (.consumeToken a0 a1))
    (hws : site.waitSource = some wid)
    (hin : wid ∈ pc.waits)
    (hdest : site.dest = some ⟨destName, .ptr, []⟩)
    (ht0 : CallSite.operandType site a0 = some ⟨n0, .ptr, []⟩) :
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some (pc, [.code [.code [.assign .ptr [] destName (.ref .ptr [] n0)]]]) := by
  have hcont : pc.waits.contains wid = Bool.true := by simp [hin]
  simp only [lowerSite, hcall, lowerDL, DL.Call.lower, Option.bind_some, hws, Option.any_some, hcont,
    guard, ite_true, copyResult, hdest, ht0, writeCode, bind, pure]
  rfl

private theorem lower_barrier_gen (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (hcall : site.call = .extra .barrier) :
    let c : Cta := ⟨r.val, [pid]⟩
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase c 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) := by
  simp only [lowerSite, hcall, lowerExtra, launchArgs, guard, ite_true, Option.bind_some, bind, pure,
    LanguageExtra.Barrier.events, List.map_cons, List.map_nil, Nat.mul_one]
  rfl

private theorem lower_shmem_fence_gen (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (hcall : site.call = .shmem .fence) (hdest : site.dest = none) :
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some (pc, [Work.emit { head := .mk (.fence (.shmem .release)) none }]) := by
  simp only [lowerSite, hcall, lowerShmem, Shmem.Call.lower, Option.bind_some, shmemEventWork,
    hdest, bind, pure]
  rfl

private theorem lower_sys_fence_gen (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState) (site : CallSite)
    (hcall : site.call = .extra .membar) :
    lowerSite (launchArgs rd 2 r pid) pc s site =
      some (pc, [Work.emit { head := .mk (.fence .plain) none }]) := by
  simp only [lowerSite, hcall, lowerExtra, LanguageExtra.Call.lower, bind, pure]
  rfl

/-! ## Section 4: Concrete T01 site-lowering instances and canonical cursors -/

private def pSite1A0 : Lean.Syntax := match pSite1.call with | .dl (.symmAt a0 _) => a0 | _ => .missing
private def pSite1A1 : Lean.Syntax := match pSite1.call with | .dl (.symmAt _ a1) => a1 | _ => .missing
private theorem lower_pSite1 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site1_arg0" = some (Tile.scalar (("signal" : RegionName), (0 : Nat))))
    (hr1 : s.regs .nat [] "__triton_dist_site1_arg1" = some (Tile.scalar ((r.val + 1) % 2))) :
    let remoteName := ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global ((r.val + 1) % 2)) "signal"
    lowerSite (launchArgs rd 2 r pid) pc s pSite1 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site1_result"
        (.ptrAdd .nil (.ptrBase remoteName) (.constNat 0))]]]) := by
  apply lower_dl_symmAt_gen rd r pid ((r.val + 1) % 2) "signal" (Or.inl rfl) (Nat.mod_lt _ (by decide))
    pc s pSite1 pSite1A0 pSite1A1 "__triton_dist_site1_arg0" "__triton_dist_site1_arg1"
    "__triton_dist_site1_result" (by rfl') (by rfl') (by rfl') (by rfl') hr0 hr1

private def pSite0A0 : Lean.Syntax := match pSite0.call with | .dl (.wait a0 _ _ _ _) => a0 | _ => .missing
private def pSite0A1 : Lean.Syntax := match pSite0.call with | .dl (.wait _ a1 _ _ _) => a1 | _ => .missing
private def pSite0A2 : Lean.Syntax := match pSite0.call with | .dl (.wait _ _ a2 _ _) => a2 | _ => .missing
private theorem lower_pSite0 (rd : DL.WaitReading) (r : Fin 2) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site0_arg0" =
      some (Tile.scalar (ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global ((r.val + 1) % 2)) "signal", off)))
    (hr1 : s.regs .nat [] "__triton_dist_site0_arg1" = some (Tile.scalar (1 : Nat)))
    (hr2 : s.regs .int [] "__triton_dist_site0_arg2" = some (Tile.scalar (val : Int))) :
    let dst : Fin 2 := ⟨(r.val + 1) % 2, Nat.mod_lt _ (by decide)⟩
    lowerSite (launchArgs rd 2 r pid) pc s pSite0 =
      some (pc, [Work.emit { head := .mk (firstWait rd dst off val) none },
                 .finishWait 0,
                 .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]]) := by
  let dst : Fin 2 := ⟨(r.val + 1) % 2, Nat.mod_lt _ (by decide)⟩
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩)
      (ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global dst.val) "signal") off =
      ⟨.global dst.val, "signal", off⟩ :=
    ViewName.address_name (.cta ⟨r.val, [pid]⟩) ⟨.global dst.val, "signal", off⟩
      (ViewName.visible_global _ _ _ _)
  have hstor : CallSite.checkedReading pSite0 (launchArgs rd 2 r pid).signalRegion
      ⟨.global dst.val, "signal", off⟩ = some (some .int64) := by
    fin_cases r <;> rfl'
  exact lower_dl_wait_gen rd r pid _ dst off val hval pc s pSite0 pSite0A0 pSite0A1 pSite0A2
    "__triton_dist_site0_arg0" "__triton_dist_site0_arg1" "__triton_dist_site0_arg2"
    "__triton_dist_site0_result" (by rfl') (by rfl') (by rfl') (by rfl') (by rfl') haddr hstor hr0 hr1 hr2

private def pSite2A0 : Lean.Syntax := match pSite2.call with | .dl (.consumeToken a0 _) => a0 | _ => .missing
private def pSite2A1 : Lean.Syntax := match pSite2.call with | .dl (.consumeToken _ a1) => a1 | _ => .missing
private theorem lower_pSite2 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState) (hin : 0 ∈ pc.waits) :
    lowerSite (launchArgs rd 2 r pid) pc s pSite2 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site2_result"
        (.ref .ptr [] "__triton_dist_site2_arg0")]]]) :=
  lower_dl_consumeToken_gen rd r pid 0 pc s pSite2 pSite2A0 pSite2A1
    "__triton_dist_site2_arg0" "__triton_dist_site2_result" (by rfl') (by rfl') hin (by rfl') (by rfl')

private def pSite4A0 : Lean.Syntax := match pSite4.call with | .dl (.symmAt a0 _) => a0 | _ => .missing
private def pSite4A1 : Lean.Syntax := match pSite4.call with | .dl (.symmAt _ a1) => a1 | _ => .missing
private theorem lower_pSite4 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site4_arg0" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))))
    (hr1 : s.regs .nat [] "__triton_dist_site4_arg1" = some (Tile.scalar ((r.val + 1) % 2))) :
    let remoteName := ViewName.ofSpace (.cta ⟨r.val, [pid]⟩) (.global ((r.val + 1) % 2)) "queue"
    lowerSite (launchArgs rd 2 r pid) pc s pSite4 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site4_result"
        (.ptrAdd .nil (.ptrBase remoteName) (.constNat 0))]]]) :=
  lower_dl_symmAt_gen rd r pid ((r.val + 1) % 2) "queue" (Or.inr rfl) (Nat.mod_lt _ (by decide))
    pc s pSite4 pSite4A0 pSite4A1 "__triton_dist_site4_arg0" "__triton_dist_site4_arg1"
    "__triton_dist_site4_result" (by rfl') (by rfl') (by rfl') (by rfl') hr0 hr1

private def pSite3A0 : Lean.Syntax := match pSite3.call with | .dl (.consumeToken a0 _) => a0 | _ => .missing
private def pSite3A1 : Lean.Syntax := match pSite3.call with | .dl (.consumeToken _ a1) => a1 | _ => .missing
private theorem lower_pSite3 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState) (hin : 0 ∈ pc.waits) :
    lowerSite (launchArgs rd 2 r pid) pc s pSite3 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site3_result"
        (.ref .ptr [] "__triton_dist_site3_arg0")]]]) :=
  lower_dl_consumeToken_gen rd r pid 0 pc s pSite3 pSite3A0 pSite3A1
    "__triton_dist_site3_arg0" "__triton_dist_site3_result" (by rfl') (by rfl') hin (by rfl') (by rfl')

private theorem lower_pSite5 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat) (pc : Cursor) (s : BlockState) :
    let c : Cta := ⟨r.val, [pid]⟩
    lowerSite (launchArgs rd 2 r pid) pc s pSite5 =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase c 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) :=
  lower_barrier_gen rd r pid pc s pSite5 (by rfl')

private theorem lower_pSite6 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd 2 r pid) pc s pSite6 =
      some (pc, [Work.emit { head := .mk (.fence (.shmem .release)) none }]) :=
  lower_shmem_fence_gen rd r pid pc s pSite6 (by rfl') (by rfl')

private theorem lower_pSite7 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd 2 r pid) pc s pSite7 =
      some (pc, [Work.emit { head := .mk (.fence .plain) none }]) :=
  lower_sys_fence_gen rd r pid pc s pSite7 (by rfl')

private def pSite8A0 : Lean.Syntax := match pSite8.call with | .dl (.notify a0 _ _ _ _) => a0 | _ => .missing
private def pSite8A1 : Lean.Syntax := match pSite8.call with | .dl (.notify _ a1 _ _ _) => a1 | _ => .missing
private def pSite8A2 : Lean.Syntax := match pSite8.call with | .dl (.notify _ _ a2 _ _) => a2 | _ => .missing
private theorem lower_pSite8 (rd : DL.WaitReading) (r : Fin 2) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site8_arg0" = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] "__triton_dist_site8_arg1" = some (Tile.scalar ((r.val + 1) % 2)))
    (hr2 : s.regs .int [] "__triton_dist_site8_arg2" = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd 2 r pid) pc s pSite8 =
      some (pc, [Work.emit { head := .mk (.bump ⟨.word ⟨.global ((r.val + 1) % 2), "signal", off⟩, .set, val, .atomic .sys .release⟩) none }]) := by
  have hstor : CallSite.checkedReading pSite8 (launchArgs rd 2 r pid).signalRegion
      ⟨.global ((r.val + 1) % 2), "signal", off⟩ = some (some .int64) := by
    fin_cases r <;> rfl'
  exact lower_dl_notify_gen rd r pid ((r.val + 1) % 2) off val (Nat.mod_lt _ (by decide)) hval
    pc s pSite8 pSite8A0 pSite8A1 pSite8A2
    "__triton_dist_site8_arg0" "__triton_dist_site8_arg1" "__triton_dist_site8_arg2"
    (by rfl') (by rfl') (by rfl') (by rfl') hstor hr0 hr1 hr2

-- Consumer site instances
private def cSite9A0 : Lean.Syntax := match cSite9.call with | .dl (.wait a0 _ _ _ _) => a0 | _ => .missing
private def cSite9A1 : Lean.Syntax := match cSite9.call with | .dl (.wait _ a1 _ _ _) => a1 | _ => .missing
private def cSite9A2 : Lean.Syntax := match cSite9.call with | .dl (.wait _ _ a2 _ _) => a2 | _ => .missing
private theorem lower_cSite9 (rd : DL.WaitReading) (r : Fin 2) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site9_arg0" = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] "__triton_dist_site9_arg1" = some (Tile.scalar (1 : Nat)))
    (hr2 : s.regs .int [] "__triton_dist_site9_arg2" = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd 2 r pid) pc s cSite9 =
      some (pc, [Work.emit { head := .mk (firstWait rd r off val) none },
                 .finishWait 9,
                 .code [.code [.assign .nat [] "__triton_dist_site9_result" (.constNat 9)]]]) := by
  have haddr : ViewName.address (.cta ⟨r.val, [pid]⟩) "signal" off = ⟨.global r.val, "signal", off⟩ := rfl
  have hstor : CallSite.checkedReading cSite9 (launchArgs rd 2 r pid).signalRegion
      ⟨.global r.val, "signal", off⟩ = some (some .int64) := by
    fin_cases r <;> rfl'
  exact lower_dl_wait_gen rd r pid "signal" r off val hval pc s cSite9 cSite9A0 cSite9A1 cSite9A2
    "__triton_dist_site9_arg0" "__triton_dist_site9_arg1" "__triton_dist_site9_arg2"
    "__triton_dist_site9_result" (by rfl') (by rfl') (by rfl') (by rfl') (by rfl') haddr hstor hr0 hr1 hr2

private def cSite10A0 : Lean.Syntax := match cSite10.call with | .dl (.consumeToken a0 _) => a0 | _ => .missing
private def cSite10A1 : Lean.Syntax := match cSite10.call with | .dl (.consumeToken _ a1) => a1 | _ => .missing
private theorem lower_cSite10 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat)
    (pc : Cursor) (s : BlockState) (hin : 9 ∈ pc.waits) :
    lowerSite (launchArgs rd 2 r pid) pc s cSite10 =
      some (pc, [.code [.code [.assign .ptr [] "__triton_dist_site10_result"
        (.ref .ptr [] "__triton_dist_site10_arg0")]]]) :=
  lower_dl_consumeToken_gen rd r pid 9 pc s cSite10 cSite10A0 cSite10A1
    "__triton_dist_site10_arg0" "__triton_dist_site10_result" (by rfl') (by rfl') hin (by rfl') (by rfl')

private theorem lower_cSite11 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat) (pc : Cursor) (s : BlockState) :
    let c : Cta := ⟨r.val, [pid]⟩
    lowerSite (launchArgs rd 2 r pid) pc s cSite11 =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase c 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) :=
  lower_barrier_gen rd r pid pc s cSite11 (by rfl')

private theorem lower_cSite12 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd 2 r pid) pc s cSite12 =
      some (pc, [Work.emit { head := .mk (.fence (.shmem .release)) none }]) :=
  lower_shmem_fence_gen rd r pid pc s cSite12 (by rfl') (by rfl')

private theorem lower_cSite13 (rd : DL.WaitReading) (r : Fin 2) (pid : Nat) (pc : Cursor) (s : BlockState) :
    lowerSite (launchArgs rd 2 r pid) pc s cSite13 =
      some (pc, [Work.emit { head := .mk (.fence .plain) none }]) :=
  lower_sys_fence_gen rd r pid pc s cSite13 (by rfl')

private def cSite14A0 : Lean.Syntax := match cSite14.call with | .dl (.notify a0 _ _ _ _) => a0 | _ => .missing
private def cSite14A1 : Lean.Syntax := match cSite14.call with | .dl (.notify _ a1 _ _ _) => a1 | _ => .missing
private def cSite14A2 : Lean.Syntax := match cSite14.call with | .dl (.notify _ _ a2 _ _) => a2 | _ => .missing
private theorem lower_cSite14 (rd : DL.WaitReading) (r : Fin 2) (pid off val : Nat) (hval : val < 2^63)
    (pc : Cursor) (s : BlockState)
    (hr0 : s.regs .ptr [] "__triton_dist_site14_arg0" = some (Tile.scalar (("signal" : RegionName), off)))
    (hr1 : s.regs .nat [] "__triton_dist_site14_arg1" = some (Tile.scalar r.val))
    (hr2 : s.regs .int [] "__triton_dist_site14_arg2" = some (Tile.scalar (val : Int))) :
    lowerSite (launchArgs rd 2 r pid) pc s cSite14 =
      some (pc, [Work.emit { head := .mk (.bump ⟨.word ⟨.global r.val, "signal", off⟩, .set, val, .atomic .sys .release⟩) none }]) := by
  have hstor : CallSite.checkedReading cSite14 (launchArgs rd 2 r pid).signalRegion
      ⟨.global r.val, "signal", off⟩ = some (some .int64) := by
    fin_cases r <;> rfl'
  exact lower_dl_notify_gen rd r pid r.val off val r.isLt hval
    pc s cSite14 cSite14A0 cSite14A1 cSite14A2
    "__triton_dist_site14_arg0" "__triton_dist_site14_arg1" "__triton_dist_site14_arg2"
    (by rfl') (by rfl') (by rfl') (by rfl') hstor hr0 hr1 hr2

/-! ## Section 5: Canonical emissions, cursors, and live-register invariants -/

def waitSiteId (q : CTA) : Nat := if isProd q then 0 else 9
def tailWork (q : CTA) : List Work :=
  if isProd q then [.code [], .code []] else [.code [], .code [], .code []]
def waitBindWork (q : CTA) : Work :=
  if isProd q then .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]
  else .code [.code [.assign .nat [] "__triton_dist_site9_result" (.constNat 9)]]

def waitEv (rd : DL.WaitReading) (q : CTA) (j : Nat) : Emission :=
  let i := itemOf q j
  let val := if isProd q then 2 * (i / slots) else 2 * (i / slots) + 1
  ⟨ctaAgent q, firstWait rd (destRank q) (i % slots) val, .noValue⟩

def arrEv (q : CTA) : Emission :=
  ⟨ctaAgent q, .bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩

def phaseWaitEv (q : CTA) (phase : Nat) : Emission :=
  ⟨ctaAgent q, .wait (.phase (ctaOf q) 0) .ge phase (.atomic .cta .acquire), .noValue⟩

def shmemEv (q : CTA) : Emission :=
  ⟨ctaAgent q, .fence (.shmem .release), .noValue⟩

def sysEv (q : CTA) : Emission :=
  ⟨ctaAgent q, .fence .plain, .noValue⟩

def setEv (q : CTA) (j : Nat) : Emission :=
  let i := itemOf q j
  let val := if isProd q then 2 * (i / slots) + 1 else 2 * (i / slots) + 2
  ⟨ctaAgent q, .bump ⟨.word (sig (destRank q) (i % slots)), .set, val, .atomic .sys .release⟩, .noValue⟩

def afterWaitNodes (q : CTA) : List Node :=
  if isProd q then (prodNodes q.1.val).drop 4 else (consNodes q.1.val).drop 2
def afterBarrierNodes (q : CTA) : List Node :=
  if isProd q then (prodNodes q.1.val).drop 12 else (consNodes q.1.val).drop 6
def afterShmemNodes (q : CTA) : List Node :=
  if isProd q then (prodNodes q.1.val).drop 13 else (consNodes q.1.val).drop 7
def afterSysNodes (q : CTA) : List Node :=
  if isProd q then (prodNodes q.1.val).drop 14 else (consNodes q.1.val).drop 8

def curWaitReady (q : CTA) (j : Nat) : Cursor :=
  { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j
    waits := List.replicate j (waitSiteId q) }

def curArrReady (q : CTA) (j : Nat) : Cursor :=
  { work := [.emit { head := .mk (phaseWaitEv q (j + 1)).event none },
             .code (afterBarrierNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curPhaseReady (q : CTA) (j : Nat) : Cursor :=
  { work := [.code (afterBarrierNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curShmemReady (q : CTA) (j : Nat) : Cursor :=
  { work := [.code (afterShmemNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curSysReady (q : CTA) (j : Nat) : Cursor :=
  { work := [.code (afterSysNodes q),
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def curSetReady (q : CTA) (j : Nat) : Cursor :=
  { work := [.code [],
             .iterations ((allBindings q).drop (j + 1)) (loopNodes q)] ++ tailWork q
    ctaPhase := j + 1
    waits := List.replicate (j + 1) (waitSiteId q) }

def expectedPC (rd : DL.WaitReading) (q : CTA) : Phase → Option (Dist.Cursor Cursor)
  | .entry => some (.ready (body 2 q.1.val).start)
  | .iter j .waitWait => some (.waiting (waitEv rd q j) [] (fun _ => curWaitReady q j))
  | .iter j .waitReady => some (.ready (curWaitReady q j))
  | .iter j .arrWait => some (.waiting (arrEv q) [] (fun _ => curArrReady q j))
  | .iter j .arrReady => some (.ready (curArrReady q j))
  | .iter j .phaseWait => some (.waiting (phaseWaitEv q (j + 1)) [] (fun _ => curPhaseReady q j))
  | .iter j .phaseReady => some (.ready (curPhaseReady q j))
  | .iter j .shmemWait => some (.waiting (shmemEv q) [] (fun _ => curShmemReady q j))
  | .iter j .shmemReady => some (.ready (curShmemReady q j))
  | .iter j .sysWait => some (.waiting (sysEv q) [] (fun _ => curSysReady q j))
  | .iter j .sysReady => some (.ready (curSysReady q j))
  | .iter j .setWait => some (.waiting (setEv q j) [] (fun _ => curSetReady q j))
  | .iter j .setReady => some (.ready (curSetReady q j))
  | .done => none

def LiveBase (q : CTA) (b : BlockState) : Prop :=
  if isProd q then
    b.regs .nat [] "peer_rank" = some (Tile.scalar ((q.1.val + 1) % 2)) ∧
    b.regs .nat [128] "offs" = some lanes ∧
    b.regs .ptr [] "input_ptr" = some (Tile.scalar (("input" : RegionName), (0 : Nat))) ∧
    b.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat)))
  else
    b.regs .nat [128] "offs" = some lanes ∧
    b.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat)))

def LiveRegs (q : CTA) (j : Nat) (b : BlockState) : Prop :=
  LiveBase q b ∧
  b.regs .int [] "i" = some (Tile.scalar (itemOf q j : Int)) ∧
  b.regs .int [] "queue_offset" = some (Tile.scalar ((itemOf q j % 32 : Nat) : Int)) ∧
  b.regs .int [] "queue_repeat" = some (Tile.scalar ((itemOf q j / 32 : Nat) : Int))

def PhaseRegs (q : CTA) (ph : Phase) (s : DistState) : Prop :=
  match ph with
  | .entry => DistState.SameLocal (ctaAgent q) hostState s
  | .iter j _ => LiveRegs q j (s.view (ctaAgent q))
  | .done => True

/-! ## Section 6: Parametric segment evaluation for all 7 cut shapes -/

private theorem prefix_run_eq (p : Prefix) (cs : List Stmt) (s : BlockState)
    (hno : noAtomicStmts cs = Bool.true) (hrun : stepStmts cs p.state = some s) :
    Prefix.run p cs = some ⟨s, p.code ++ cs⟩ := by
  simp [Prefix.run, hno, stepPrefixCode_eq, hrun]

private theorem step_slot_gen (b : BlockState) (i : Nat)
    (hi : b.regs .int [] "i" = some (Tile.scalar (i : Int))) :
    stepStmts [.assign .int [] "queue_offset" slotOp, .assign .int [] "queue_repeat" genOp] b =
      some ((b.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
        "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))) := by
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hi, slotOp, genOp,
    queueDivisor, ComparableDType.ne, TileShape.allIndices,
    Op.truncMod, Op.truncDiv, Tile.scalar, Tile.bop, BlockState.setReg, IntegerExpr.sameShape,
    NumericDType.add, NumericDType.sub, NumericDType.mul, ComparableDType.lt,
    Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
    Int.not_lt.mpr (Int.natCast_nonneg i), ← Int.emod_def]

private theorem step_pCode0 (r : Fin 2) (i : Nat) (b : BlockState)
    (hpeer : b.regs .nat [] "peer_rank" = some (Tile.scalar ((r.val + 1) % 2)))
    (hi : b.regs .int [] "i" = some (Tile.scalar (i : Int))) :
    stepStmts pCode0 b = some
      ((((b.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
        "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
        "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), (0 : Nat)))).setReg
        "__triton_dist_site1_arg1" .nat [] (Tile.scalar ((r.val + 1) % 2))) := by
  rw [pCode0_spec]
  have h12 := step_slot_gen b i hi
  change stepStmts ([.assign .int [] "queue_offset" slotOp, .assign .int [] "queue_repeat" genOp] ++
    [.assign .ptr [] "__triton_dist_site1_arg0" (.ptrAdd .nil sigBase (.constNat 0)),
     .assign .nat [] "__triton_dist_site1_arg1" (.ref .nat [] "peer_rank")]) b = _
  rw [stepStmts.append_some h12]
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, hpeer, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex]

private theorem step_pCode2 (remoteSig : RegionName) (i : Nat) (b : BlockState)
    (hr1 : b.regs .ptr [] "__triton_dist_site1_result" = some (Tile.scalar (remoteSig, (0 : Nat))))
    (hoff : b.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)))
    (hrep : b.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int))) :
    stepStmts pCode2 b = some
      (((b.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (remoteSig, i % 32))).setReg
        "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat))).setReg
        "__triton_dist_site0_arg2" .int [] (Tile.scalar ((2 * (i / 32) : Nat) : Int))) := by
  rw [pCode2_spec]
  have hmul : ((i : Int) / 32) * 2 = 2 * ((i : Int) / 32) := Int.mul_comm _ _
  have hmod : ((i : Int) % 32).toNat = i % 32 := by omega
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hr1, hoff, hrep, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.bop, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex,
    hmul, hmod]

private theorem step_cCode0 (i : Nat) (b : BlockState)
    (hi : b.regs .int [] "i" = some (Tile.scalar (i : Int))) :
    stepStmts cCode0 b = some
      (((((b.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
        "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
        "__triton_dist_site9_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
        "__triton_dist_site9_arg1" .nat [] (Tile.scalar (1 : Nat))).setReg
        "__triton_dist_site9_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))) := by
  rw [cCode0_spec]
  have h12 := step_slot_gen b i hi
  change stepStmts ([.assign .int [] "queue_offset" slotOp, .assign .int [] "queue_repeat" genOp] ++
    [.assign .ptr [] "__triton_dist_site9_arg0" (.ptrAdd .nil sigBase (.castIntToNat (.ref .int [] "queue_offset"))),
     .assign .nat [] "__triton_dist_site9_arg1" (.constNat 1),
     .assign .int [] "__triton_dist_site9_arg2"
       (.add .int .nil (.mul .int .nil (.ref .int [] "queue_repeat") (.constInt 2)) (.constInt 1))]) b = _
  rw [stepStmts.append_some h12]
  have hmul : ((i : Int) / 32) * 2 = 2 * ((i : Int) / 32) := Int.mul_comm _ _
  have hmod : ((i : Int) % 32).toNat = i % 32 := by omega
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add,
    Broadcast.leftIndex, Broadcast.rightIndex, hmul, hmod]

private theorem step_pCode14 (r : Fin 2) (i : Nat) (b : BlockState)
    (hpeer : b.regs .nat [] "peer_rank" = some (Tile.scalar ((r.val + 1) % 2)))
    (hoff : b.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)))
    (hrep : b.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int))) :
    stepStmts pCode14 b = some
      (((b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
        "__triton_dist_site8_arg1" .nat [] (Tile.scalar ((r.val + 1) % 2))).setReg
        "__triton_dist_site8_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))) := by
  rw [pCode14_spec]
  have hmul : ((i : Int) / 32) * 2 = 2 * ((i : Int) / 32) := Int.mul_comm _ _
  have hmod : ((i : Int) % 32).toNat = i % 32 := by omega
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, hpeer, hoff, hrep, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add,
    Broadcast.leftIndex, Broadcast.rightIndex, hmul, hmod]

private theorem step_cCode8 (r : Fin 2) (i : Nat) (b : BlockState)
    (hoff : b.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)))
    (hrep : b.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int))) :
    stepStmts (cCode8 r.val) b = some
      (((b.setReg "__triton_dist_site14_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
        "__triton_dist_site14_arg1" .nat [] (Tile.scalar r.val)).setReg
        "__triton_dist_site14_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 2 : Nat) : Int))) := by
  rw [cCode8_spec r]
  have hmul : ((i : Int) / 32) * 2 = 2 * ((i : Int) / 32) := Int.mul_comm _ _
  have hmod : ((i : Int) % 32).toNat = i % 32 := by omega
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, hoff, hrep, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add,
    Broadcast.leftIndex, Broadcast.rightIndex, hmul, hmod]

private theorem setReg_ne (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh)
    (dt' : TileDType) (sh' : TileShape) (nm' : RegName) (hne : nm' ≠ nm) :
    (s.setReg nm dt sh v).regs dt' sh' nm' = s.regs dt' sh' nm' := by
  simp [BlockState.setReg, hne]

private theorem setReg_same (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) :
    (s.setReg nm dt sh v).regs dt sh nm = some v := by
  simp [BlockState.setReg]

private theorem visitNodes_code (args : LaunchArgs) (code : List Stmt) (rest : List Node)
    (p p' : Prefix) (pc : Cursor) (h : Prefix.run p code = some p') :
    visitNodes args (.code code :: rest) p pc = visitNodes args rest p' pc := by
  simp only [visitNodes, visitNode, h, Option.bind_some, bind, pure]

private theorem visitNodes_site_code (args : LaunchArgs) (site : CallSite) (rest : List Node)
    (p p' : Prefix) (pc pc' : Cursor) (stmts : List Stmt)
    (hlow : lowerSite args pc p.state site = some (pc', [.code [.code stmts]]))
    (hrun : Prefix.run p stmts = some p') :
    visitNodes args (.site site :: rest) p pc = visitNodes args rest p' pc' := by
  simp only [visitNodes, visitNode, hlow, visitSite, hrun, Option.bind_some, bind, pure]

private theorem visitNodes_site_emit (args : LaunchArgs) (site : CallSite) (rest : List Node)
    (p : Prefix) (pc pc' : Cursor) (g : SiteGroup) (more : List Work)
    (hlow : lowerSite args pc p.state site = some (pc', .emit g :: more)) :
    visitNodes args (.site site :: rest) p pc =
      some (Advance.cut p g { pc' with work := more ++ [.code rest] }) := by
  simp only [visitNodes, visitNode, hlow, visitSite, Option.bind_some, bind, pure]

private theorem visitNodes_branch_nil_true (args : LaunchArgs) (cond : RegName) (yes no : List Node)
    (p p' : Prefix) (pc pc' : Cursor) (g : SiteGroup)
    (hcond : p.state.regs .bool [] cond = some (Tile.scalar Bool.true))
    (hyes : visitNodes args yes p pc = some (Advance.cut p' g pc')) :
    visitNodes args [.branch cond yes no] p pc =
      some (Advance.cut p' g { pc' with work := pc'.work ++ [.code []] }) := by
  simp only [visitNodes, visitNode, hcond, Tile.scalar, ite_true, hyes, Option.bind_some, bind, pure]

private theorem visitNodes_branch_nil_false (args : LaunchArgs) (cond : RegName) (yes no : List Node)
    (p p' : Prefix) (pc pc' : Cursor) (g : SiteGroup)
    (hcond : p.state.regs .bool [] cond = some (Tile.scalar Bool.false))
    (hno : visitNodes args no p pc = some (Advance.cut p' g pc')) :
    visitNodes args [.branch cond yes no] p pc =
      some (Advance.cut p' g { pc' with work := pc'.work ++ [.code []] }) := by
  simp only [visitNodes, visitNode, hcond, Tile.scalar, Bool.false_eq_true, ite_false, hno, Option.bind_some, bind, pure]

private theorem visitNodes_loop_nil (args : LaunchArgs) (idx : RegName) (bounds : LoopBounds) (bdy : List Node)
    (p p' : Prefix) (pc pc' : Cursor) (g : SiteGroup) (bs : List Stmt)
    (hbinds : iterationBindings p.state idx bounds = some bs)
    (hiter : visitIterations (visitNodes args bdy) bdy bs p pc = some (Advance.cut p' g pc')) :
    visitNodes args [.loop idx bounds bdy] p pc =
      some (Advance.cut p' g { pc' with work := pc'.work ++ [.code []] }) := by
  simp only [visitNodes, visitNode, hbinds, hiter, Option.bind_some, bind, pure]

private theorem eval_iter_wait (rd : DL.WaitReading) (q : CTA) {j : Nat} (hj : j < iterCount q)
    (b : BlockState) (preCode : List Stmt) (base : LiveBase q b)
    (phase : Nat) (waits : List Nat) (rem : List Stmt) :
    let args := launchArgs rd 2 q.1.val q.2.val
    let pc : Cursor := { work := [], ctaPhase := phase, waits }
    let bindStmt := Stmt.assign .int [] "i" (.constInt (itemOf q j : Int))
    ∃ evalState added,
      visitIterations (visitNodes args (loopNodes q)) (loopNodes q) (bindStmt :: rem) ⟨b, preCode⟩ pc =
        some (Advance.cut ⟨evalState, preCode ++ added⟩
          { head := .mk (waitEv rd q j).event none }
          { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
                     .iterations rem (loopNodes q)],
            ctaPhase := phase, waits }) ∧
      added.all prologueStmt = Bool.true ∧
      LiveRegs q j evalState ∧ evalState.mem = b.mem := by
  let args := launchArgs rd 2 q.1.val q.2.val
  let pc : Cursor := { work := [], ctaPhase := phase, waits }
  let i := itemOf q j
  have hi_div : i / slots < 64 := itemOf_div_lt q hj
  have hbind : Prefix.run (⟨b, preCode⟩ : Prefix) [Stmt.assign .int [] "i" (.constInt (i : Int))] =
      some ⟨b.setReg "i" .int [] (Tile.scalar (i : Int)), preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ := by
    apply prefix_run_eq _ _ _ rfl
    simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, Tile.scalar]
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    rcases (by simpa [LiveBase, hp] using base) with ⟨hpeer, hoffs, hinp, hq⟩
    let b1 := b.setReg "i" .int [] (Tile.scalar (i : Int))
    have hs0 := step_pCode0 q.1 i b1 (by simp [b1, BlockState.setReg, hpeer]) (by simp [b1, BlockState.setReg])
    set b2 := (((b1.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
      "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
      "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), (0 : Nat)))).setReg
      "__triton_dist_site1_arg1" .nat [] (Tile.scalar ((q.1.val + 1) % 2))
    let remSig := ViewName.ofSpace (.cta ⟨q.1.val, [q.2.val]⟩) (.global ((q.1.val + 1) % 2)) "signal"
    let site1Stmt : Stmt := .assign .ptr [] "__triton_dist_site1_result" (.ptrAdd .nil (.ptrBase remSig) (.constNat 0))
    have hlow1 := lower_pSite1 rd q.1 q.2.val pc b2 (by simp [b2, BlockState.setReg]) (by simp [b2, BlockState.setReg])
    let b3 := b2.setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar (remSig, (0 : Nat)))
    have hs1 : stepStmts [site1Stmt] b2 = some b3 := by
      simp [-Tile.scalar_eta, site1Stmt, b3, stepStmts, stepStmt, evalOp, Tile.scalar, Tile.ptrAdd,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hs2 := step_pCode2 remSig i b3 (by simp [b3, BlockState.setReg])
      (by simp [b3, b2, BlockState.setReg]) (by simp [b3, b2, BlockState.setReg])
    set b4 := ((b3.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (remSig, i % 32))).setReg
      "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat))).setReg
      "__triton_dist_site0_arg2" .int [] (Tile.scalar ((2 * (i / 32) : Nat) : Int))
    have hlow0 := lower_pSite0 rd q.1 q.2.val (i % 32) (2 * (i / 32)) (by unfold slots at hi_div; omega) pc b4
      (by simp [b4, BlockState.setReg]; rfl) (by simp [b4, BlockState.setReg]) (by simp [b4, BlockState.setReg])
    let added := [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ pCode0 ++ [site1Stmt] ++ pCode2
    refine ⟨b4, added, ?_, ?_, ?_, ?_⟩
    · have hnodes : loopNodes q = prodNodes q.1.val := by simp [loopNodes, hp]
      have hdest : destRank q = ⟨(q.1.val + 1) % 2, Nat.mod_lt _ (by decide)⟩ := by simp [destRank, hlt]
      have hsplit : prodNodes q.1.val =
          .code pCode0 :: .site pSite1 :: .code pCode2 :: .site pSite0 :: afterWaitNodes q := by
        simp [afterWaitNodes, hp, prodNodes_eq q.1]
      have hr0 := prefix_run_eq ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ pCode0 b2 pCode0_noAt hs0
      have hr1 := prefix_run_eq ⟨b2, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ pCode0⟩ [site1Stmt] b3 rfl hs1
      have hr2 := prefix_run_eq ⟨b3, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ pCode0 ++ [site1Stmt]⟩ pCode2 b4 pCode2_noAt hs2
      have hbody : visitNodes args (prodNodes q.1.val) ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ pc =
          some (Advance.cut ⟨b4, preCode ++ added⟩
            { head := .mk (waitEv rd q j).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q)],
              ctaPhase := phase, waits }) := by
        rw [hsplit]
        dsimp only [b1, b3, i, site1Stmt, remSig, pc] at hr0 hr1 hr2 hlow1 hlow0 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr0]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow1 hr1]
        rw [visitNodes_code _ _ _ _ _ _ hr2]
        exact (visitNodes_site_emit args pSite0 (afterWaitNodes q)
          ⟨b4, preCode ++ [Stmt.assign .int [] "i" (.constInt (itemOf q j : Int))] ++ pCode0 ++ [site1Stmt] ++ pCode2⟩
          pc pc _ _ hlow0).trans (by
            simp [waitEv, hp, hdest, waitSiteId, waitBindWork, slots, i, pc, added, List.append_assoc])
      rw [visitIterations, hbind]; dsimp only [Option.bind_some, bind]
      rw [hnodes, hbody]
      rfl
    · simp [added, prologueStmt, prologueOp, pCode0_pure, pCode2_pure, site1Stmt]
    · have h4peer : b4.regs .nat [] "peer_rank" = some (Tile.scalar ((q.1.val + 1) % 2)) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hpeer
      have h4offs : b4.regs .nat [128] "offs" = some lanes := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hoffs
      have h4inp : b4.regs .ptr [] "input_ptr" = some (Tile.scalar (("input" : RegionName), (0 : Nat))) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hinp
      have h4q : b4.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hq
      have h4i : b4.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_same ..
      have h4off : b4.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
        dsimp only [b4, b3, b2]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_same ..
      have h4rep : b4.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int)) := by
        dsimp only [b4, b3, b2]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_same ..
      simpa [LiveRegs, LiveBase, hp, i] using ⟨⟨h4peer, h4offs, h4inp, h4q⟩, h4i, h4off, h4rep⟩
    · rfl
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    rcases (by simpa [LiveBase, hhp] using base) with ⟨hoffs, hq⟩
    let b1 := b.setReg "i" .int [] (Tile.scalar (i : Int))
    have hs0 := step_cCode0 i b1 (by simp [b1, BlockState.setReg])
    set b2 := ((((b1.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
      "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
      "__triton_dist_site9_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
      "__triton_dist_site9_arg1" .nat [] (Tile.scalar (1 : Nat))).setReg
      "__triton_dist_site9_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))
    have hlow9 := lower_cSite9 rd q.1 q.2.val (i % 32) (2 * (i / 32) + 1) (by unfold slots at hi_div; omega) pc b2
      (by simp [b2, BlockState.setReg]) (by simp [b2, BlockState.setReg]) (by simp [b2, BlockState.setReg])
    let added := [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ cCode0
    refine ⟨b2, added, ?_, ?_, ?_, ?_⟩
    · have hnodes : loopNodes q = consNodes q.1.val := by simp [loopNodes, hhp]
      have hdest : destRank q = q.1 := by simp [destRank, hge]
      have hsplit : consNodes q.1.val = .code cCode0 :: .site cSite9 :: afterWaitNodes q := by
        simp [afterWaitNodes, hhp, consNodes_eq q.1]
      have hr0 := prefix_run_eq ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ cCode0 b2 cCode0_noAt hs0
      have hbody : visitNodes args (consNodes q.1.val) ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ pc =
          some (Advance.cut ⟨b2, preCode ++ added⟩
            { head := .mk (waitEv rd q j).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q)],
              ctaPhase := phase, waits }) := by
        rw [hsplit]
        dsimp only [b1, i, pc] at hr0 hlow9 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr0]
        rw [visitNodes_site_emit _ _ _ _ _ _ _ _ hlow9]
        simp [waitEv, hhp, hdest, waitSiteId, waitBindWork, slots, i, added, List.append_assoc]
      rw [visitIterations, hbind]; dsimp only [Option.bind_some, bind]
      rw [hnodes, hbody]
      rfl
    · simp [added, prologueStmt, prologueOp, cCode0_pure]
    · have h2offs : b2.regs .nat [128] "offs" = some lanes := by
        simp [b2, b1, BlockState.setReg, hoffs]
      have h2q : b2.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) := by
        simp [b2, b1, BlockState.setReg, hq]
      have h2i : b2.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
        simp [b2, b1, BlockState.setReg]
      have h2off : b2.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
        simp [b2, BlockState.setReg]
      have h2rep : b2.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int)) := by
        simp [b2, BlockState.setReg]
      simpa [LiveRegs, LiveBase, hhp, i] using ⟨⟨h2offs, h2q⟩, h2i, h2off, h2rep⟩
    · rfl

-- Helper: trailing `.code []` list in `tailWork q` finishes cleanly with no code
private theorem visitWork_tailWork (args : LaunchArgs) (q : CTA) (p : Prefix) (pc : Cursor) :
    visitWork args (tailWork q) p pc = some ⟨p, none⟩ := by
  unfold tailWork
  split <;> simp [visitWork, visitNodes]

private def topCommon : List Stmt :=
  match (body 2 0).nodes with | .code cm :: _ => cm | _ => []
private def topProdPro (r : Nat) : List Stmt :=
  match (body 2 r).nodes with | [_, .branch _ (.code pr :: _) _] => pr | _ => []
private def topCond : List Stmt :=
  match (body 2 0).nodes with | [_, .branch _ _ (.code cd :: _)] => cd | _ => []
private def topConsPro : List Stmt :=
  match (body 2 0).nodes with | [_, .branch _ _ [_, .branch _ (.code cs :: _) []]] => cs | _ => []
private def topProdBounds : LoopBounds :=
  .intRange "__triton_dist_control_3_0_2_start" "__triton_dist_control_3_0_2_stop" "__triton_dist_control_3_0_2_step"
private def topConsBounds : LoopBounds :=
  .intRange "__triton_dist_control_3_1_0_0_2_start" "__triton_dist_control_3_1_0_0_2_stop" "__triton_dist_control_3_1_0_0_2_step"

private theorem body_nodes_eq (r : Fin 2) :
    (body 2 r.val).nodes =
      [.code topCommon,
       .branch "__triton_dist_control_3_condition"
         [.code (topProdPro r.val), .loop "i" topProdBounds (prodNodes r.val)]
         [.code topCond,
          .branch "__triton_dist_control_3_1_0_condition"
            [.code topConsPro, .loop "i" topConsBounds (consNodes r.val)] []]] := by
  fin_cases r <;> rfl'

private theorem topCommon_pure : topCommon.all prologueStmt = Bool.true := by rfl'
private theorem topProdPro_pure (r : Fin 2) : (topProdPro r.val).all prologueStmt = Bool.true := by fin_cases r <;> rfl'
private theorem topCond_pure : topCond.all prologueStmt = Bool.true := by rfl'
private theorem topConsPro_pure : topConsPro.all prologueStmt = Bool.true := by rfl'
private theorem topCommon_noAt : noAtomicStmts topCommon = Bool.true := by rfl'
private theorem topProdPro_noAt (r : Fin 2) : noAtomicStmts (topProdPro r.val) = Bool.true := by fin_cases r <;> rfl'
private theorem topCond_noAt : noAtomicStmts topCond = Bool.true := by rfl'
private theorem topConsPro_noAt : noAtomicStmts topConsPro = Bool.true := by rfl'

private theorem topCommon_spec : topCommon = [
    .assign .ptr [] "input_ptr" (.ptrAdd .nil (.ptrBase ("input" : RegionName)) (.constNat 0)),
    .assign .ptr [] "queue_ptr" (.ptrAdd .nil (.ptrBase ("queue" : RegionName)) (.constNat 0)),
    .assign .nat [] "pid" (.programId 0),
    .assign .bool [] "__triton_dist_control_3_condition"
      (.lt .nat .nil (.ref .nat [] "pid") (.constNat 16))
  ] := by rfl'

private theorem topProdPro_spec (r : Fin 2) : topProdPro r.val = [
    .assign .nat [] "peer_rank" (.mod .nat .nil (.constNat (r.val + 1)) (.constNat 2)),
    .assign .nat [128] "offs" (.arange 128),
    .assign .int [] "__triton_dist_control_3_0_2_start" (.castNatToInt (.ref .nat [] "pid")),
    .assign .int [] "__triton_dist_control_3_0_2_stop" (.ref .int [] "num_inputs"),
    .assign .nat [] "__triton_dist_control_3_0_2_step" (.constNat 16)
  ] := by fin_cases r <;> rfl'

private theorem topCond_spec : topCond = [
    .assign .bool [] "__triton_dist_control_3_1_0_condition"
      (.lt .nat .nil (.ref .nat [] "pid") (.constNat 20))
  ] := by rfl'

private theorem step_topCommon (b : BlockState) (pid : Nat) (hp : b.pids 0 = pid) :
    stepStmts topCommon b = some
      ((((b.setReg "input_ptr" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))).setReg
        "queue_ptr" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))).setReg
        "pid" .nat [] (Tile.scalar pid)).setReg
        "__triton_dist_control_3_condition" .bool [] (Tile.scalar (decide (pid < 16)))) := by
  rw [topCommon_spec]
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hp, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]

private theorem step_topProdPro (r : Fin 2) (pid : Nat) (b : BlockState)
    (hpid : b.regs .nat [] "pid" = some (Tile.scalar pid))
    (hnum : b.regs .int [] "num_inputs" = some (Tile.scalar (inputItems : Int))) :
    stepStmts (topProdPro r.val) b = some
      (((((b.setReg "peer_rank" .nat [] (Tile.scalar ((r.val + 1) % 2))).setReg
        "offs" .nat [128] lanes).setReg
        "__triton_dist_control_3_0_2_start" .int [] (Tile.scalar (pid : Int))).setReg
        "__triton_dist_control_3_0_2_stop" .int [] (Tile.scalar (inputItems : Int))).setReg
        "__triton_dist_control_3_0_2_step" .nat [] (Tile.scalar (16 : Nat))) := by
  rw [topProdPro_spec r]
  fin_cases r <;>
    simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hpid, hnum, BlockState.setReg,
      Tile.scalar, Tile.bop, IntegralDType.mod, Broadcast.leftIndex, Broadcast.rightIndex] <;>
    rfl

private theorem topConsPro_spec : topConsPro = [
    .assign .int [] "pid"
      (.intToSigned 32 (.sub .int .nil (.intToSigned 32 (.castNatToInt (.ref .nat [] "pid"))) (.constInt 16))),
    .assign .nat [128] "offs" (.arange 128),
    .assign .int [] "__triton_dist_control_3_1_0_0_2_start" (.ref .int [] "pid"),
    .assign .int [] "__triton_dist_control_3_1_0_0_2_stop" (.ref .int [] "num_inputs"),
    .assign .nat [] "__triton_dist_control_3_1_0_0_2_step" (.constNat 4)
  ] := by rfl'

private theorem step_topConsPro (c : Fin 4) (b : BlockState)
    (hpid : b.regs .nat [] "pid" = some (Tile.scalar (16 + c.val)))
    (hnum : b.regs .int [] "num_inputs" = some (Tile.scalar (inputItems : Int)))
    (hq : b.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat)))) :
    ∃ y, stepStmts topConsPro b = some y ∧
      y.regs .nat [128] "offs" = some lanes ∧
      y.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) ∧
      y.regs .int [] "__triton_dist_control_3_1_0_0_2_start" = some (Tile.scalar (c.val : Int)) ∧
      y.regs .int [] "__triton_dist_control_3_1_0_0_2_stop" = some (Tile.scalar (inputItems : Int)) ∧
      y.regs .nat [] "__triton_dist_control_3_1_0_0_2_step" = some (Tile.scalar (4 : Nat)) ∧
      y.mem = b.mem := by
  rw [topConsPro_spec]
  have hs : stepStmts [
      .assign .int [] "pid"
        (.intToSigned 32 (.sub .int .nil (.intToSigned 32 (.castNatToInt (.ref .nat [] "pid"))) (.constInt 16))),
      .assign .nat [128] "offs" (.arange 128),
      .assign .int [] "__triton_dist_control_3_1_0_0_2_start" (.ref .int [] "pid"),
      .assign .int [] "__triton_dist_control_3_1_0_0_2_stop" (.ref .int [] "num_inputs"),
      .assign .nat [] "__triton_dist_control_3_1_0_0_2_step" (.constNat 4)
    ] b = some (((((b.setReg "pid" .int [] (Tile.scalar (c.val : Int))).setReg
      "offs" .nat [128] lanes).setReg
      "__triton_dist_control_3_1_0_0_2_start" .int [] (Tile.scalar (c.val : Int))).setReg
      "__triton_dist_control_3_1_0_0_2_stop" .int [] (Tile.scalar (inputItems : Int))).setReg
      "__triton_dist_control_3_1_0_0_2_step" .nat [] (Tile.scalar (4 : Nat))) := by
    fin_cases c <;>
      simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hpid, hnum, BlockState.setReg,
        Tile.scalar, Tile.bop, NumericDType.sub, Broadcast.leftIndex, Broadcast.rightIndex] <;>
      rfl
  refine ⟨_, hs, ?_, ?_, ?_, ?_, ?_, rfl⟩
  all_goals simp [BlockState.setReg, hq]

private theorem prepare_simp_ready (pc : Cursor) (rd : DL.WaitReading) (q : CTA) (b : BlockState)
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false) :
    pc.prepare (launchArgs rd 2 q.1.val q.2.val) b =
      visitWork (launchArgs rd 2 q.1.val q.2.val) pc.work ⟨b, []⟩ { pc with work := [], returned := none } := by
  have hlt : q.1.val < 2 := q.1.isLt
  simp [Cursor.prepare, Cursor.enter, hret, hinv, hsimt, launchArgs, Agent.cta?, Agent.rankOf, hlt, guard]

/-- Seg 1 (Entry): from `(body 2 q.1).start` on any state locally agreeing with `hostState`,
the CTA runs pure prologue code, establishes `LiveRegs q 0`, and parks at `waitEv rd q 0`. -/
private theorem entry_prepare (rd : DL.WaitReading) (q : CTA) (s : DistState)
    (hlocal : DistState.SameLocal (ctaAgent q) hostState s) :
    let args := launchArgs rd 2 q.1.val q.2.val
    ∃ evalState code,
      (body 2 q.1.val).start.prepare args (s.view (ctaAgent q)) =
        some ⟨⟨evalState, code⟩, some ({ head := .mk (waitEv rd q 0).event none }, curWaitReady q 0)⟩ ∧
      code.all prologueStmt = Bool.true ∧
      LiveRegs q 0 evalState ∧ evalState.mem = (s.view (ctaAgent q)).mem := by
  dsimp only
  let a := ctaAgent q
  let args := launchArgs rd 2 q.1.val q.2.val
  let b := s.view a
  have hregs : b.regs = (hostState.view a).regs := (congrArg BlockState.regs hlocal).symm
  have hpids0 : b.pids 0 = q.2.val := rfl
  have hnum : b.regs .int [] "num_inputs" = some (Tile.scalar (inputItems : Int)) := by
    rw [hregs]; rfl
  have hcm := step_topCommon b q.2.val hpids0
  set b1 := (((b.setReg "input_ptr" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))).setReg
    "queue_ptr" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))).setReg
    "pid" .nat [] (Tile.scalar q.2.val)).setReg
    "__triton_dist_control_3_condition" .bool [] (Tile.scalar (decide (q.2.val < 16)))
  have hws : (body 2 q.1.val).wholeSimt = Bool.false := by rcases q with ⟨r, _⟩; fin_cases r <;> rfl'
  have hstart_prep : (body 2 q.1.val).start.prepare args b =
      visitWork args [.code (body 2 q.1.val).nodes] ⟨b, []⟩ { work := [] } := by
    simpa [Body.start, hws] using prepare_simp_ready (body 2 q.1.val).start rd q b rfl rfl hws
  change ∃ evalState code, (body 2 q.1.val).start.prepare args b = _ ∧ _
  rw [hstart_prep, body_nodes_eq q.1]
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    have hlt16 : q.2.val < 16 := hlt
    have hpr := step_topProdPro q.1 q.2.val b1 (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg, hnum])
    set b2 := ((((b1.setReg "peer_rank" .nat [] (Tile.scalar ((q.1.val + 1) % 2))).setReg
      "offs" .nat [128] lanes).setReg
      "__triton_dist_control_3_0_2_start" .int [] (Tile.scalar (q.2.val : Int))).setReg
      "__triton_dist_control_3_0_2_stop" .int [] (Tile.scalar (inputItems : Int))).setReg
      "__triton_dist_control_3_0_2_step" .nat [] (Tile.scalar (16 : Nat))
    have hlb : LiveBase q b2 := by
      simp [LiveBase, hp, b2, b1, BlockState.setReg]
    have hbinds : iterationBindings b2 "i" topProdBounds = some (allBindings q) := by
      simp [-Tile.scalar_eta, iterationBindings, topProdBounds, intReg, natReg, b2, BlockState.setReg,
        Tile.scalar, allBindings, rolePid, strideOf, producers, hlt16]
    obtain ⟨evalState, added, hiter, haddPure, hlive, hmem⟩ :=
      eval_iter_wait rd q (iterCount_pos q) b2 (topCommon ++ topProdPro q.1.val) hlb 0 [] ((allBindings q).drop 1)
    have hdrop0 := allBindings_drop_lt q (iterCount_pos q)
    rw [List.drop_zero] at hdrop0
    have hnodes : loopNodes q = prodNodes q.1.val := by simp [loopNodes, hp]
    refine ⟨evalState, (topCommon ++ topProdPro q.1.val) ++ added, ?_, ?_, hlive, hmem⟩
    · have hrcm := prefix_run_eq ⟨b, []⟩ topCommon b1 topCommon_noAt hcm
      have hrpr := prefix_run_eq ⟨b1, topCommon⟩ (topProdPro q.1.val) b2 (topProdPro_noAt q.1) hpr
      have hcond : b1.regs .bool [] "__triton_dist_control_3_condition" = some (Tile.scalar Bool.true) := by
        simp [b1, BlockState.setReg, hlt16]
      have hloop : visitNodes args [.loop "i" topProdBounds (prodNodes q.1.val)]
          ⟨b2, topCommon ++ topProdPro q.1.val⟩ { work := [] } =
          some (Advance.cut ⟨evalState, (topCommon ++ topProdPro q.1.val) ++ added⟩
            { head := .mk (waitEv rd q 0).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
                       .iterations ((allBindings q).drop 1) (loopNodes q)] ++ [.code []],
              ctaPhase := 0, waits := [] }) := by
        exact visitNodes_loop_nil args "i" topProdBounds (prodNodes q.1.val)
          ⟨b2, topCommon ++ topProdPro q.1.val⟩ _ { work := [] } _ _ (allBindings q) hbinds
          (by rw [hdrop0, ← hnodes]; exact hiter)
      have hbr := (visitNodes_code _ _ _ _ _ _ hrpr).trans hloop
      rw [visitWork, visitNodes_code _ _ _ _ _ _ (by simpa using hrcm),
          visitNodes_branch_nil_true _ _ _ _ _ _ _ _ _ hcond hbr]
      simp [curWaitReady, tailWork, hp, List.append_assoc]
    · simp [topCommon_pure, topProdPro_pure q.1, haddPure]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    have hge16 : ¬ (q.2.val < 16) := hge
    have hlt20 : q.2.val < 20 := q.2.isLt
    let c : Fin 4 := ⟨q.2.val - 16, by omega⟩
    have hcEq : 16 + c.val = q.2.val := by dsimp [c]; omega
    have hcd : stepStmts topCond b1 = some (b1.setReg "__triton_dist_control_3_1_0_condition" .bool [] (Tile.scalar Bool.true)) := by
      rw [topCond_spec]
      simp [-Tile.scalar_eta, stepStmts, stepStmt, b1, BlockState.setReg,
        Tile.scalar, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, hlt20]
    set b1' := b1.setReg "__triton_dist_control_3_1_0_condition" .bool [] (Tile.scalar Bool.true)
    obtain ⟨b2, hcs, hoffs, hq, hstart, hstop, hstep, hb2mem⟩ :=
      step_topConsPro c b1' (by simp [b1', b1, BlockState.setReg, hcEq])
        (by simp [b1', b1, BlockState.setReg, hnum]) (by simp [b1', b1, BlockState.setReg])
    have hlb : LiveBase q b2 := by simp [LiveBase, hhp, hoffs, hq]
    have hbinds : iterationBindings b2 "i" topConsBounds = some (allBindings q) := by
      simp [-Tile.scalar_eta, iterationBindings, topConsBounds, intReg, natReg, hstart, hstop, hstep,
        Tile.scalar, allBindings, rolePid, strideOf, producers, consumers, hge16, c]
    obtain ⟨evalState, added, hiter, haddPure, hlive, hmem⟩ :=
      eval_iter_wait rd q (iterCount_pos q) b2 (topCommon ++ topCond ++ topConsPro) hlb 0 [] ((allBindings q).drop 1)
    have hdrop0 := allBindings_drop_lt q (iterCount_pos q)
    rw [List.drop_zero] at hdrop0
    have hnodes : loopNodes q = consNodes q.1.val := by simp [loopNodes, hhp]
    refine ⟨evalState, (topCommon ++ topCond ++ topConsPro) ++ added, ?_, ?_, hlive, hmem.trans hb2mem⟩
    · have hrcm := prefix_run_eq ⟨b, []⟩ topCommon b1 topCommon_noAt hcm
      have hrcd := prefix_run_eq ⟨b1, topCommon⟩ topCond b1' topCond_noAt hcd
      have hrcs := prefix_run_eq ⟨b1', topCommon ++ topCond⟩ topConsPro b2 topConsPro_noAt hcs
      have hcond1 : b1.regs .bool [] "__triton_dist_control_3_condition" = some (Tile.scalar Bool.false) := by
        simp [b1, BlockState.setReg, hge16]
      have hcond2 : b1'.regs .bool [] "__triton_dist_control_3_1_0_condition" = some (Tile.scalar Bool.true) := by
        simp [b1', BlockState.setReg]
      have hloop : visitNodes args [.loop "i" topConsBounds (consNodes q.1.val)]
          ⟨b2, topCommon ++ topCond ++ topConsPro⟩ { work := [] } =
          some (Advance.cut ⟨evalState, (topCommon ++ topCond ++ topConsPro) ++ added⟩
            { head := .mk (waitEv rd q 0).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
                       .iterations ((allBindings q).drop 1) (loopNodes q)] ++ [.code []],
              ctaPhase := 0, waits := [] }) := by
        exact visitNodes_loop_nil args "i" topConsBounds (consNodes q.1.val)
          ⟨b2, topCommon ++ topCond ++ topConsPro⟩ _ { work := [] } _ _ (allBindings q) hbinds
          (by rw [hdrop0, ← hnodes]; exact hiter)
      have hbr2 := (visitNodes_code _ _ _ _ _ _ hrcs).trans hloop
      rw [visitWork, visitNodes_code _ _ _ _ _ _ (by simpa using hrcm),
          visitNodes_branch_nil_false _ _ _ _ _ _ _ _ _ hcond1
            ((visitNodes_code _ _ _ _ _ _ hrcd).trans
              (visitNodes_branch_nil_true _ _ _ _ _ _ _ _ _ hcond2 hbr2))]
      simp [curWaitReady, tailWork, hhp, List.append_assoc]
    · simp [topCommon_pure, topCond_pure, topConsPro_pure, haddPure]

-- Footprint helpers for the payload segment
private theorem skipHeader (pre rest : List Stmt) (s v : BlockState)
    (pis : pre.all prologueStmt = Bool.true) (hr : stepStmts pre s = some v) :
    stmtsFoot (pre ++ rest) s = stmtsFoot rest v := by
  induction pre generalizing s with
  | nil => simp at hr; cases hr; rfl
  | cons st xs ih =>
    simp only [List.all_cons, Bool.and_eq_true] at pis
    have empty : stmtFoot st s = (∅, ∅) := by
      have h := pis.1
      cases st <;> simp_all [prologueStmt, stmtFoot, prologueOp_empty]
    cases e : stepStmt st s with
    | none => simp [stepStmts, e] at hr
    | some mid =>
      have run : stepStmts xs mid = some v := by simpa [stepStmts, e] using hr
      simp [stmtsFoot, empty, e, ih mid pis.2 run, Foot.seq]

private theorem stepStmts_prologue_mem (pre : List Stmt) (s v : BlockState)
    (pis : pre.all prologueStmt = Bool.true) (hr : stepStmts pre s = some v) :
    v.mem = s.mem := by
  induction pre generalizing s with
  | nil => simp at hr; cases hr; rfl
  | cons st xs ih =>
    simp only [List.all_cons, Bool.and_eq_true] at pis
    cases st with
    | assign dt sh nm op =>
      simp only [stepStmts, stepStmt] at hr
      cases hev : evalOp op s with
      | none => simp [hev] at hr
      | some val =>
        simp only [hev] at hr
        exact (ih _ pis.2 hr).trans rfl
    | _ => simp [prologueStmt] at pis

private def lanesAtOff (r : RegionName) (base : Nat) : Set BlockCell :=
  { c | ∃ k : Fin 128, c = (r, base + k.val) }

set_option maxHeartbeats 1500000 in
/-- Seg 2 (Payload): from `curWaitReady q j` on any state with `LiveRegs q j`,
the CTA runs the quoted 128-lane copy (`send` or `receive`), cuts at `__syncthreads()` arrival,
preserves `LiveRegs q j`, touches only accessible addresses, and matches `sendPhysical`/`receivePhysical`
on every physical memory cell! -/
private theorem payload_prepare (rd : DL.WaitReading) (q : CTA) {j : Nat} (_hj : j < iterCount q)
    (s : DistState) (hgeo : s.numRanks = 2) (hlive : LiveRegs q j (s.view (ctaAgent q))) :
    let l := hostLaunch rd physicalWriter
    let a := ctaAgent q
    let pc := curWaitReady q j
    let seg := (l.program a).segment pc
    ∃ mem' : DistState,
      seg.run s = some mem' ∧
      (∀ p, p ∈ seg.reads s ∪ seg.writes s → AccessibleAt l.symm a p) ∧
      (l.program a).next pc s = .emitGroup (arrEv q) [] (fun _ => curArrReady q j) ∧
      LiveRegs q j (mem'.view a) ∧
      mem'.numRanks = 2 ∧
      (∀ other, other ≠ a → mem'.context other = s.context other) ∧
      (if isProd q then
         ∃ t, Output.sendPhysical q.1.val (destRank q).val s (itemOf q j) = some t ∧
           ∀ p, mem'.cell p = t.cell p
       else
         ∃ t, Output.receivePhysical (destRank q).val s (itemOf q j) = some t ∧
           ∀ p, mem'.cell p = t.cell p) ∧
      (if isProd q then
         (∀ p, p ∈ seg.reads s → ∃ k : Fin 128, p = ⟨.global q.1.val, "input", itemOf q j * 128 + k.val⟩) ∧
         (∀ p, p ∈ seg.writes s → ∃ k : Fin 128, p = ⟨.global (destRank q).val, "queue", itemOf q j % 32 * 128 + k.val⟩)
       else
         (∀ p, p ∈ seg.reads s → ∃ k : Fin 128, p = ⟨.global (destRank q).val, "queue", itemOf q j % 32 * 128 + k.val⟩) ∧
         (∀ p, p ∈ seg.writes s → ∃ k : Fin 128, p = ⟨.global (destRank q).val, "output", itemOf q j * 128 + k.val⟩)) := by
  let l := hostLaunch rd physicalWriter
  let a := ctaAgent q
  let args := launchArgs rd 2 q.1.val q.2.val
  let pc := curWaitReady q j
  let b := s.view a
  let i := itemOf q j
  have hlt2 : q.1.val < 2 := q.1.isLt
  have hprog : l.program a = agentProgram args := rfl
  have henter : enterDist args pc s = some s := rfl
  change LiveRegs q j b at hlive
  rcases hlive with ⟨hbase, hi, hoff, hrep⟩
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    have hdest : destRank q = ⟨(q.1.val + 1) % 2, Nat.mod_lt _ (by decide)⟩ := by simp [destRank, hlt]
    rcases (by simpa [LiveBase, hp] using hbase) with ⟨hpeer, hoffs, hinp, hq⟩
    let remQ := ViewName.ofSpace a (.global ((q.1.val + 1) % 2)) "queue"
    let site0Bind : Stmt := .assign .nat [] "__triton_dist_site0_result" (.constNat 0)
    let site2Stmt : Stmt := .assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")
    let site4Stmt : Stmt := .assign .ptr [] "__triton_dist_site4_result" (.ptrAdd .nil (.ptrBase remQ) (.constNat 0))
    let site3Stmt : Stmt := .assign .ptr [] "__triton_dist_site3_result" (.ref .ptr [] "__triton_dist_site3_arg0")
    let bindRemQ : Stmt := .assign .ptr [] "remote_queue_ptr" (.ref .ptr [] "__triton_dist_site3_result")
    let hdr : List Stmt := [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt] ++ pCode8 ++ [site3Stmt, bindRemQ]
    have hhdrPure : hdr.all prologueStmt = Bool.true := by
      simp [hdr, prologueStmt, prologueOp, pCode4_pure, pCode6_pure, pCode8_pure,
        site0Bind, site2Stmt, site4Stmt, site3Stmt, bindRemQ]
    -- Step through the pure header statements
    set b1 := b.setReg "__triton_dist_site0_result" .nat [] (Tile.scalar (0 : Nat))
    have hs_b1 : stepStmts [site0Bind] b = some b1 := by
      simp [-Tile.scalar_eta, site0Bind, b1, stepStmts, stepStmt, Tile.scalar]
    set b2 := (b1.setReg "token" .nat [] (Tile.scalar (0 : Nat))).setReg
      "__triton_dist_site2_arg0" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))
    have hs_b2 : stepStmts pCode4 b1 = some b2 := by
      rw [pCode4_spec]
      simp [-Tile.scalar_eta, b2, b1, stepStmts, stepStmt, hinp, BlockState.setReg, Tile.scalar]
    set b3 := b2.setReg "__triton_dist_site2_result" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))
    have hs_b3 : stepStmts [site2Stmt] b2 = some b3 := by
      simp [-Tile.scalar_eta, site2Stmt, b3, b2, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set b4 := ((b3.setReg "input_ptr" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))).setReg
      "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))).setReg
      "__triton_dist_site4_arg1" .nat [] (Tile.scalar ((q.1.val + 1) % 2))
    have hs_b4 : stepStmts pCode6 b3 = some b4 := by
      rw [pCode6_spec]
      simp [-Tile.scalar_eta, b4, b3, b2, b1, stepStmts, stepStmt, evalOp, hq, hpeer, BlockState.setReg,
        Tile.scalar, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex]
    set b5 := b4.setReg "__triton_dist_site4_result" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_b5 : stepStmts [site4Stmt] b4 = some b5 := by
      simp [-Tile.scalar_eta, site4Stmt, b5, stepStmts, stepStmt, evalOp, Tile.scalar, Tile.ptrAdd,
        Broadcast.leftIndex, Broadcast.rightIndex]
    set b6 := b5.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_b6 : stepStmts pCode8 b5 = some b6 := by
      rw [pCode8_spec]
      simp [-Tile.scalar_eta, b6, b5, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set b7 := b6.setReg "__triton_dist_site3_result" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_b7 : stepStmts [site3Stmt] b6 = some b7 := by
      simp [-Tile.scalar_eta, site3Stmt, b7, b6, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set mid := b7.setReg "remote_queue_ptr" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_mid : stepStmts [bindRemQ] b7 = some mid := by
      simp [-Tile.scalar_eta, bindRemQ, mid, b7, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    have hhdrRun : stepStmts hdr b = some mid := by
      have hhdrEq : hdr = [site0Bind] ++ (pCode4 ++ ([site2Stmt] ++ (pCode6 ++ ([site4Stmt] ++ (pCode8 ++ ([site3Stmt] ++ [bindRemQ])))))) := by
        simp [hdr]
      rw [hhdrEq, stepStmts.append_some hs_b1, stepStmts.append_some hs_b2, stepStmts.append_some hs_b3,
          stepStmts.append_some hs_b4, stepStmts.append_some hs_b5, stepStmts.append_some hs_b6]
      exact (stepStmts.append_some hs_b7).trans hs_mid
    -- Now step `Output.send` from `mid`
    have hmid_i : mid.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
      simp only [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
      exact hi
    have hmid_off : mid.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
      simp only [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
      exact hoff
    have hmid_offs : mid.regs .nat [128] "offs" = some lanes := by
      simp only [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
      exact hoffs
    have hmid_inp : mid.regs .ptr [] "input_ptr" = some (Tile.scalar (("input" : RegionName), (0 : Nat))) := by
      simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
    have hmid_rem : mid.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remQ, (0 : Nat))) := by
      simp [mid, BlockState.setReg]
    let afterCopy := copied mid "input" remQ (i * 128) (i % 32 * 128)
    have hsendRun : stepStmts Output.send mid = some afterCopy := by
      simp [-Tile.scalar_eta, Output.send, copy, ptr, baseWord, stepStmts, stepStmt, evalOp,
        hmid_i, hmid_off, hmid_offs, hmid_inp, hmid_rem, BlockState.setReg, Tile.scalar, afterCopy,
        copied, Tile.ptrAdd, Tile.bop, lanes, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, natBlock, natSlot]
    have hpCode10Run : stepStmts pCode10 b7 = some afterCopy := by
      rw [pCode10_spec]
      exact (stepStmts.append_some hs_mid).trans hsendRun
    -- Prove `pc.prepare args b`
    let pcBase : Cursor := { work := [], ctaPhase := j, waits := 0 :: List.replicate j 0 }
    have hwaits_mem : 0 ∈ pcBase.waits := by simp [pcBase]
    have hlow2 := lower_pSite2 rd q.1 q.2.val pcBase b2 hwaits_mem
    have hlow4 := lower_pSite4 rd q.1 q.2.val pcBase b4 (by simp [b4, BlockState.setReg]) (by simp [b4, BlockState.setReg])
    have hlow3 := lower_pSite3 rd q.1 q.2.val pcBase b6 hwaits_mem
    have hlow5 := lower_pSite5 rd q.1 q.2.val pcBase afterCopy
    have hprep : pc.prepare args b =
        some ⟨⟨afterCopy, hdr ++ Output.send⟩,
          some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      have hdrop4 : afterWaitNodes q =
          .code pCode4 :: .site pSite2 :: .code pCode6 :: .site pSite4 ::
           .code pCode8 :: .site pSite3 :: .code pCode10 :: .site pSite5 :: afterBarrierNodes q := by
        simp [afterWaitNodes, afterBarrierNodes, hp, prodNodes_eq q.1]
      have hprep0 : pc.prepare args b = visitWork args pc.work ⟨b, []⟩ { pc with work := [], returned := none } :=
        prepare_simp_ready pc rd q b rfl rfl rfl
      have hr1 := prefix_run_eq ⟨b, []⟩ [site0Bind] b1 rfl hs_b1
      have hr2 := prefix_run_eq ⟨b1, [site0Bind]⟩ pCode4 b2 pCode4_noAt hs_b2
      have hr3 := prefix_run_eq ⟨b2, [site0Bind] ++ pCode4⟩ [site2Stmt] b3 rfl hs_b3
      have hr4 := prefix_run_eq ⟨b3, [site0Bind] ++ pCode4 ++ [site2Stmt]⟩ pCode6 b4 pCode6_noAt hs_b4
      have hr5 := prefix_run_eq ⟨b4, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6⟩ [site4Stmt] b5 rfl hs_b5
      have hr6 := prefix_run_eq ⟨b5, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt]⟩ pCode8 b6 pCode8_noAt hs_b6
      have hr7 := prefix_run_eq ⟨b6, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt] ++ pCode8⟩ [site3Stmt] b7 rfl hs_b7
      have hr8 := prefix_run_eq ⟨b7, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt] ++ pCode8 ++ [site3Stmt]⟩ pCode10 afterCopy pCode10_noAt hpCode10Run
      have hnodesRun : visitNodes args (afterWaitNodes q) ⟨b1, [site0Bind]⟩ pcBase =
          some (Advance.cut ⟨afterCopy, hdr ++ Output.send⟩
            { head := .mk (arrEv q).event none }
            { work := [.emit { head := .mk (phaseWaitEv q (j + 1)).event none }, .code (afterBarrierNodes q)],
              ctaPhase := j + 1, waits := List.replicate (j + 1) (waitSiteId q) }) := by
        rw [hdrop4]
        dsimp only [pcBase, site0Bind, site2Stmt, site4Stmt, site3Stmt, remQ, a, ctaAgent, ctaOf] at hr2 hr3 hr4 hr5 hr6 hr7 hr8 hlow2 hlow4 hlow3 hlow5 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr2]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow2 hr3]
        rw [visitNodes_code _ _ _ _ _ _ hr4]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow4 hr5]
        rw [visitNodes_code _ _ _ _ _ _ hr6]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow3 hr7]
        rw [visitNodes_code _ _ _ _ _ _ hr8]
        rw [visitNodes_site_emit _ _ _ _ _ _ _ _ hlow5]
        simp [arrEv, phaseWaitEv, ctaOf, waitSiteId, hp, pCode10_spec, hdr,
          site0Bind, site2Stmt, site4Stmt, site3Stmt, bindRemQ, remQ, a, ctaAgent,
          List.replicate_succ, List.append_assoc]
      rw [hprep0]
      simp only [pc, curWaitReady, waitSiteId, waitBindWork, hp, ite_true, List.cons_append,
        visitWork]
      rw [visitNodes_code _ _ _ _ _ _ (by simpa [site0Bind] using hr1)]
      simp only [visitNodes, Option.bind_some, bind, pure, List.nil_append]
      dsimp only [pcBase] at hnodesRun
      rw [hnodesRun]
      simp [curArrReady]
    have hprepIn : prepareIn args pc s = some ⟨⟨afterCopy, hdr ++ Output.send⟩,
        some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      simp only [prepareIn, Agent.cta?, Option.isSome_some, hgeo, args, launchArgs,
        guard, ite_true, Option.bind_some, bind, pure]
      exact hprep
    -- Compute footprint of `hdr ++ Output.send`
    have hfoot : stmtsFoot (hdr ++ Output.send) b = (lanesAtOff "input" (i * 128), lanesAtOff remQ (i % 32 * 128)) := by
      rw [skipHeader hdr Output.send b mid hhdrPure hhdrRun]
      let loadOp : Op .real [128] := .load .real (ptr "input_ptr" "i") .none
      let loaded := mid.setReg "data" .real [128] ⟨fun k => mid.readMemValue .real "input" (i * 128 + k.1.val)⟩
      let storeStmt : Stmt := .store .real [128] (ptr "remote_queue_ptr" "queue_offset") (.ref .real [128] "data") .none
      have hloadFoot : stmtFoot (.assign .real [128] "data" loadOp) mid = (lanesAtOff "input" (i * 128), ∅) := by
        simp [-Tile.scalar_eta, stmtFoot, loadOp, ptr, baseWord, opReads, accessCells, MaskOpt.Active, evalOp,
          hmid_inp, hmid_i, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natBlock, lanesAtOff]
      have hloadStep : stepStmt (.assign .real [128] "data" loadOp) mid = some loaded := by
        simp [-Tile.scalar_eta, stepStmt, loadOp, ptr, baseWord, evalOp,
          hmid_inp, hmid_i, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natBlock, loaded]
      have hstoreFoot : stmtFoot storeStmt loaded = (∅, lanesAtOff remQ (i % 32 * 128)) := by
        simp [-Tile.scalar_eta, stmtFoot, storeStmt, memReads, maskReads, ptr, baseWord, opReads,
          accessCells, MaskOpt.Active, evalOp, loaded, hmid_rem, hmid_off, hmid_offs, BlockState.setReg,
          Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natSlot, lanesAtOff]
      change stmtsFoot [.assign .real [128] "data" loadOp, storeStmt] mid = _
      rw [stmtsFoot, hloadFoot, hloadStep]
      change Foot.seq (lanesAtOff "input" (i * 128), ∅) (stmtsFoot [storeStmt] loaded) = _
      rw [stmtsFoot, hstoreFoot]
      cases stepStmt storeStmt loaded <;> simp [stmtsFoot, Foot.seq]
    -- Show `afterCopy` matches `Output.sendPhysical` on every cell!
    let mem' := s.setView a afterCopy
    have hrunCode : stepStmts (hdr ++ Output.send) b = some afterCopy :=
      (stepStmts.append_some hhdrRun).trans hsendRun
    have hview' : mem'.view a = afterCopy :=
      DistState.view_setView_after_stepStmts (c := ctaOf q) rfl _ _ hrunCode
    have hmid_mem : mid.mem = b.mem := stepStmts_prologue_mem hdr b mid hhdrPure hhdrRun
    have hafterCopy_regs : ∀ (dt : TileDType) (sh : TileShape) (nm : RegName),
        nm ≠ "data" → afterCopy.regs dt sh nm = mid.regs dt sh nm := by
      intro dt sh nm hne
      have hfold : ∀ (xs : List (TileIndex [128])) (st : BlockState),
          (xs.foldl (fun acc (k : TileIndex [128]) =>
            acc.writeMemTyped .real remQ (i % 32 * 128 + k.1.val)
              (mid.readMemValue .real "input" (i * 128 + k.1.val))) st).regs = st.regs := by
        intro xs; induction xs with
        | nil => intro st; rfl
        | cons x xs ih => intro st; rw [List.foldl_cons, ih]; rfl
      dsimp only [afterCopy, copied]
      rw [hfold]
      simp [BlockState.setReg, hne]
    refine ⟨mem', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · change ((agentProgram args).segment pc).run s = some mem'
      simp only [agentProgram, hprepIn, henter, Option.bind_some, bind]
      rw [Segment.ofStmts_run_view]
      change (stepStmts (hdr ++ Output.send) b).map (s.setView a) = some mem'
      rw [hrunCode]; rfl
    · intro p hpMem
      change p ∈ ((agentProgram args).segment pc).reads s ∪ ((agentProgram args).segment pc).writes s at hpMem
      simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpMem
      rcases hpMem with ⟨c, hc, rfl⟩ | ⟨c, hc, rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.send) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a "input" (i * 128 + k.val))
        have haddr : ViewName.address a "input" (i * 128 + k.val) = ⟨.global q.1.val, "input", i * 128 + k.val⟩ := rfl
        rw [haddr]; exact ⟨trivial, Or.inl rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.send) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a remQ (i % 32 * 128 + k.val))
        have haddr : ViewName.address a remQ (i % 32 * 128 + k.val) = ⟨.global ((q.1.val + 1) % 2), "queue", i % 32 * 128 + k.val⟩ :=
          ViewName.address_name a _ (ViewName.visible_global _ _ _ _)
        rw [haddr]; exact ⟨trivial, Or.inr (by simp [l, hostLaunch, launchArgs])⟩
    · change (agentProgram args).next pc s = _
      simp only [agentProgram, hprepIn, Option.bind_some]
      rfl
    · rw [hview']
      simp only [LiveRegs, LiveBase, hp, ite_true]
      rw [hafterCopy_regs _ _ "peer_rank" (by decide), hafterCopy_regs _ _ "offs" (by decide),
          hafterCopy_regs _ _ "input_ptr" (by decide), hafterCopy_regs _ _ "queue_ptr" (by decide),
          hafterCopy_regs _ _ "i" (by decide), hafterCopy_regs _ _ "queue_offset" (by decide),
          hafterCopy_regs _ _ "queue_repeat" (by decide)]
      refine ⟨⟨?_, hmid_offs, hmid_inp, ?_⟩, hmid_i, hmid_off, ?_⟩
      · simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg, hpeer]
      · simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg, hq]
      · simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg, hrep]
    · exact hgeo
    · intro other hne
      dsimp only [mem']
      rw [DistState.setView_eq_setSubView]
      exact DistState.context_setSubView_ne s hne afterCopy
    · simp only [hp, ite_true, hdest]
      obtain ⟨t, hsend, _⟩ := Output.sendCell q.1.val ((q.1.val + 1) % 2) s i 0
      refine ⟨t, hsend, fun p => ?_⟩
      by_cases hhit : ∃ k : Fin 128, (⟨.global ((q.1.val + 1) % 2), "queue", i % 32 * 128 + k.val⟩ : Addr) = p
      · obtain ⟨k, rfl⟩ := hhit
        obtain ⟨t', hsend', hcell'⟩ := Output.sendCell q.1.val ((q.1.val + 1) % 2) s i k
        rw [hsend] at hsend'; cases hsend'
        rw [hcell']
        have haddr : ViewName.address a remQ (i % 32 * 128 + k.val) =
            ⟨.global ((q.1.val + 1) % 2), "queue", i % 32 * 128 + k.val⟩ :=
          ViewName.address_name a _ (ViewName.visible_global _ _ _ _)
        rw [← haddr]
        change (s.setView (.cta (ctaOf q)) afterCopy).cell (ViewName.address (.cta (ctaOf q)) remQ (i % 32 * 128 + k.val)) = _
        rw [readback, copied_lane mid "input" remQ (i * 128) (i % 32 * 128) (k, PUnit.unit)]
        simp only [BlockState.readMem, hmid_mem]
        rfl
      · push Not at hhit
        have hframeT := PayloadTrace.send_frame hsend p hhit
        rw [hframeT]
        apply (Segment.ofStmts_footprintSound (ctaOf q) (hdr ++ Output.send)).frame s mem'
        · rw [Segment.ofStmts_run_view]; change (stepStmts (hdr ++ Output.send) b).map (s.setView a) = some mem'
          rw [hrunCode]; rfl
        · simp only [Segment.ofStmts]
          rintro ⟨c, hc, rfl⟩
          change c ∈ (stmtsFoot (hdr ++ Output.send) b).2 at hc
          rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
          have haddr : ViewName.address (.cta (ctaOf q)) remQ (i % 32 * 128 + k.val) =
              ⟨.global ((q.1.val + 1) % 2), "queue", i % 32 * 128 + k.val⟩ :=
            ViewName.address_name (.cta (ctaOf q)) _ (ViewName.visible_global _ _ _ _)
          exact hhit k haddr.symm
    · simp only [hp, ite_true, hdest]
      refine ⟨?_, ?_⟩
      · intro p hpR
        change p ∈ ((agentProgram args).segment pc).reads s at hpR
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpR
        obtain ⟨c, hc, rfl⟩ := hpR
        change c ∈ (stmtsFoot (hdr ++ Output.send) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, (show ViewName.address a "input" (i * 128 + k.val) = ⟨.global q.1.val, "input", i * 128 + k.val⟩ from rfl)⟩
      · intro p hpW
        change p ∈ ((agentProgram args).segment pc).writes s at hpW
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpW
        obtain ⟨c, hc, rfl⟩ := hpW
        change c ∈ (stmtsFoot (hdr ++ Output.send) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, ViewName.address_name a (⟨.global ((q.1.val + 1) % 2), "queue", i % 32 * 128 + k.val⟩ : Addr) (ViewName.visible_global _ _ _ _)⟩
  · -- Consumer branch!
    have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    have hdest : destRank q = q.1 := by simp [destRank, hge]
    rcases (by simpa [LiveBase, hhp] using hbase) with ⟨hoffs, hq⟩
    let site9Bind : Stmt := .assign .nat [] "__triton_dist_site9_result" (.constNat 9)
    let site10Stmt : Stmt := .assign .ptr [] "__triton_dist_site10_result" (.ref .ptr [] "__triton_dist_site10_arg0")
    let bindQ : Stmt := .assign .ptr [] "queue_ptr" (.ref .ptr [] "__triton_dist_site10_result")
    let hdr : List Stmt := [site9Bind] ++ cCode2 ++ [site10Stmt, bindQ]
    have hhdrPure : hdr.all prologueStmt = Bool.true := by
      simp [hdr, prologueStmt, prologueOp, cCode2_pure, site9Bind, site10Stmt, bindQ]
    set b1 := b.setReg "__triton_dist_site9_result" .nat [] (Tile.scalar (9 : Nat))
    have hs_b1 : stepStmts [site9Bind] b = some b1 := by
      simp [-Tile.scalar_eta, site9Bind, b1, stepStmts, stepStmt, Tile.scalar]
    set b2 := (b1.setReg "token" .nat [] (Tile.scalar (9 : Nat))).setReg
      "__triton_dist_site10_arg0" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))
    have hs_b2 : stepStmts cCode2 b1 = some b2 := by
      rw [cCode2_spec]
      simp [-Tile.scalar_eta, b2, b1, stepStmts, stepStmt, hq, BlockState.setReg, Tile.scalar]
    set b3 := b2.setReg "__triton_dist_site10_result" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))
    have hs_b3 : stepStmts [site10Stmt] b2 = some b3 := by
      simp [-Tile.scalar_eta, site10Stmt, b3, b2, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set mid := b3.setReg "queue_ptr" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))
    have hs_mid : stepStmts [bindQ] b3 = some mid := by
      simp [-Tile.scalar_eta, bindQ, mid, b3, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    have hhdrRun : stepStmts hdr b = some mid := by
      have hhdrEq : hdr = [site9Bind] ++ (cCode2 ++ ([site10Stmt] ++ [bindQ])) := by simp [hdr]
      rw [hhdrEq, stepStmts.append_some hs_b1, stepStmts.append_some hs_b2]
      exact (stepStmts.append_some hs_b3).trans hs_mid
    have hmid_i : mid.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
      simp only [mid, b3, b2, b1, BlockState.setReg]
      exact hi
    have hmid_off : mid.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
      simp only [mid, b3, b2, b1, BlockState.setReg]
      exact hoff
    have hmid_offs : mid.regs .nat [128] "offs" = some lanes := by
      simp only [mid, b3, b2, b1, BlockState.setReg]
      exact hoffs
    have hmid_q : mid.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) := by
      simp [mid, BlockState.setReg]
    let afterCopy := copied mid "queue" "output" (i % 32 * 128) (i * 128)
    have hrecvRun : stepStmts Output.receive mid = some afterCopy := by
      simp [-Tile.scalar_eta, Output.receive, output, copy, ptr, baseWord, stepStmts, stepStmt, evalOp,
        hmid_i, hmid_off, hmid_offs, hmid_q, BlockState.setReg, Tile.scalar, afterCopy,
        copied, Tile.ptrAdd, Tile.bop, lanes, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, natSlot, natLane]
    have hcCode4Run : stepStmts cCode4 b3 = some afterCopy := by
      rw [cCode4_spec]
      exact (stepStmts.append_some hs_mid).trans hrecvRun
    let pcBase : Cursor := { work := [], ctaPhase := j, waits := 9 :: List.replicate j 9 }
    have hwaits_mem : 9 ∈ pcBase.waits := by simp [pcBase]
    have hlow10 := lower_cSite10 rd q.1 q.2.val pcBase b2 hwaits_mem
    have hlow11 := lower_cSite11 rd q.1 q.2.val pcBase afterCopy
    have hprep : pc.prepare args b =
        some ⟨⟨afterCopy, hdr ++ Output.receive⟩,
          some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      have hdrop2 : afterWaitNodes q =
          .code cCode2 :: .site cSite10 :: .code cCode4 :: .site cSite11 :: afterBarrierNodes q := by
        simp [afterWaitNodes, afterBarrierNodes, hhp, consNodes_eq q.1]
      have hprep0 : pc.prepare args b = visitWork args pc.work ⟨b, []⟩ { pc with work := [], returned := none } :=
        prepare_simp_ready pc rd q b rfl rfl rfl
      have hr1 := prefix_run_eq ⟨b, []⟩ [site9Bind] b1 rfl hs_b1
      have hr2 := prefix_run_eq ⟨b1, [site9Bind]⟩ cCode2 b2 cCode2_noAt hs_b2
      have hr3 := prefix_run_eq ⟨b2, [site9Bind] ++ cCode2⟩ [site10Stmt] b3 rfl hs_b3
      have hr4 := prefix_run_eq ⟨b3, [site9Bind] ++ cCode2 ++ [site10Stmt]⟩ cCode4 afterCopy cCode4_noAt hcCode4Run
      have hnodesRun : visitNodes args (afterWaitNodes q) ⟨b1, [site9Bind]⟩ pcBase =
          some (Advance.cut ⟨afterCopy, hdr ++ Output.receive⟩
            { head := .mk (arrEv q).event none }
            { work := [.emit { head := .mk (phaseWaitEv q (j + 1)).event none }, .code (afterBarrierNodes q)],
              ctaPhase := j + 1, waits := List.replicate (j + 1) (waitSiteId q) }) := by
        rw [hdrop2]
        dsimp only [pcBase, site9Bind, site10Stmt] at hr2 hr3 hr4 hlow10 hlow11 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr2]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow10 hr3]
        rw [visitNodes_code _ _ _ _ _ _ hr4]
        rw [visitNodes_site_emit _ _ _ _ _ _ _ _ hlow11]
        simp [arrEv, phaseWaitEv, ctaOf, waitSiteId, hhp, cCode4_spec, hdr,
          site9Bind, site10Stmt, bindQ, List.replicate_succ, List.append_assoc]
      rw [hprep0]
      simp only [pc, curWaitReady, waitSiteId, waitBindWork, hhp, Bool.false_eq_true, ite_false, List.cons_append,
        visitWork]
      rw [visitNodes_code _ _ _ _ _ _ (by simpa [site9Bind] using hr1)]
      simp only [visitNodes, Option.bind_some, bind, pure, List.nil_append]
      dsimp only [pcBase] at hnodesRun
      rw [hnodesRun]
      simp [curArrReady]
    have hprepIn : prepareIn args pc s = some ⟨⟨afterCopy, hdr ++ Output.receive⟩,
        some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      simp only [prepareIn, Agent.cta?, Option.isSome_some, hgeo, args, launchArgs,
        guard, ite_true, Option.bind_some, bind, pure]
      exact hprep
    have hfoot : stmtsFoot (hdr ++ Output.receive) b = (lanesAtOff "queue" (i % 32 * 128), lanesAtOff "output" (i * 128)) := by
      rw [skipHeader hdr Output.receive b mid hhdrPure hhdrRun]
      let loadOp : Op .real [128] := .load .real (ptr "queue_ptr" "queue_offset") .none
      let loaded := mid.setReg "data" .real [128] ⟨fun k => mid.readMemValue .real "queue" (i % 32 * 128 + k.1.val)⟩
      let storeStmt : Stmt := .store .real [128] output (.ref .real [128] "data") .none
      have hloadFoot : stmtFoot (.assign .real [128] "data" loadOp) mid = (lanesAtOff "queue" (i % 32 * 128), ∅) := by
        simp [-Tile.scalar_eta, stmtFoot, loadOp, ptr, baseWord, opReads, accessCells, MaskOpt.Active, evalOp,
          hmid_q, hmid_off, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natSlot, lanesAtOff]
      have hloadStep : stepStmt (.assign .real [128] "data" loadOp) mid = some loaded := by
        simp [-Tile.scalar_eta, stepStmt, loadOp, ptr, baseWord, evalOp,
          hmid_q, hmid_off, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natSlot, loaded]
      have hstoreFoot : stmtFoot storeStmt loaded = (∅, lanesAtOff "output" (i * 128)) := by
        simp [-Tile.scalar_eta, stmtFoot, storeStmt, memReads, maskReads, output, baseWord, opReads,
          accessCells, MaskOpt.Active, evalOp, loaded, hmid_i, hmid_offs, BlockState.setReg,
          Tile.bop, Tile.scalar, lanes, NumericDType.mul, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, natLane, lanesAtOff]
      change stmtsFoot [.assign .real [128] "data" loadOp, storeStmt] mid = _
      rw [stmtsFoot, hloadFoot, hloadStep]
      change Foot.seq (lanesAtOff "queue" (i % 32 * 128), ∅) (stmtsFoot [storeStmt] loaded) = _
      rw [stmtsFoot, hstoreFoot]
      cases stepStmt storeStmt loaded <;> simp [stmtsFoot, Foot.seq]
    let mem' := s.setView a afterCopy
    have hrunCode : stepStmts (hdr ++ Output.receive) b = some afterCopy :=
      (stepStmts.append_some hhdrRun).trans hrecvRun
    have hview' : mem'.view a = afterCopy :=
      DistState.view_setView_after_stepStmts (c := ctaOf q) rfl _ _ hrunCode
    have hmid_mem : mid.mem = b.mem := stepStmts_prologue_mem hdr b mid hhdrPure hhdrRun
    have hafterCopy_regs : ∀ (dt : TileDType) (sh : TileShape) (nm : RegName),
        nm ≠ "data" → afterCopy.regs dt sh nm = mid.regs dt sh nm := by
      intro dt sh nm hne
      have hfold : ∀ (xs : List (TileIndex [128])) (st : BlockState),
          (xs.foldl (fun acc (k : TileIndex [128]) =>
            acc.writeMemTyped .real "output" (i * 128 + k.1.val)
              (mid.readMemValue .real "queue" (i % 32 * 128 + k.1.val))) st).regs = st.regs := by
        intro xs; induction xs with
        | nil => intro st; rfl
        | cons x xs ih => intro st; rw [List.foldl_cons, ih]; rfl
      dsimp only [afterCopy, copied]
      rw [hfold]
      simp [BlockState.setReg, hne]
    refine ⟨mem', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · change ((agentProgram args).segment pc).run s = some mem'
      simp only [agentProgram, hprepIn, henter, Option.bind_some, bind]
      rw [Segment.ofStmts_run_view]
      change (stepStmts (hdr ++ Output.receive) b).map (s.setView a) = some mem'
      rw [hrunCode]; rfl
    · intro p hpMem
      change p ∈ ((agentProgram args).segment pc).reads s ∪ ((agentProgram args).segment pc).writes s at hpMem
      simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpMem
      rcases hpMem with ⟨c, hc, rfl⟩ | ⟨c, hc, rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.receive) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a "queue" (i % 32 * 128 + k.val))
        have haddr : ViewName.address a "queue" (i % 32 * 128 + k.val) = ⟨.global q.1.val, "queue", i % 32 * 128 + k.val⟩ := rfl
        rw [haddr]; exact ⟨trivial, Or.inl rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.receive) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a "output" (i * 128 + k.val))
        have haddr : ViewName.address a "output" (i * 128 + k.val) = ⟨.global q.1.val, "output", i * 128 + k.val⟩ := rfl
        rw [haddr]; exact ⟨trivial, Or.inl rfl⟩
    · change (agentProgram args).next pc s = _
      simp only [agentProgram, hprepIn, Option.bind_some]
      rfl
    · rw [hview']
      simp only [LiveRegs, LiveBase, hhp, Bool.false_eq_true, ite_false]
      rw [hafterCopy_regs _ _ "offs" (by decide), hafterCopy_regs _ _ "queue_ptr" (by decide),
          hafterCopy_regs _ _ "i" (by decide), hafterCopy_regs _ _ "queue_offset" (by decide),
          hafterCopy_regs _ _ "queue_repeat" (by decide)]
      refine ⟨⟨hmid_offs, hmid_q⟩, hmid_i, hmid_off, ?_⟩
      simp [mid, b3, b2, b1, BlockState.setReg, hrep]
    · exact hgeo
    · intro other hne
      dsimp only [mem']
      rw [DistState.setView_eq_setSubView]
      exact DistState.context_setSubView_ne s hne afterCopy
    · simp only [hhp, Bool.false_eq_true, ite_false, hdest]
      obtain ⟨t, hrecv, _⟩ := Output.receiveCell q.1.val s i 0
      refine ⟨t, hrecv, fun p => ?_⟩
      by_cases hhit : ∃ k : Fin 128, (⟨.global q.1.val, "output", i * 128 + k.val⟩ : Addr) = p
      · obtain ⟨k, rfl⟩ := hhit
        obtain ⟨t', hrecv', hcell'⟩ := Output.receiveCell q.1.val s i k
        rw [hrecv] at hrecv'; cases hrecv'
        rw [hcell']
        have haddr : ViewName.address (.cta (ctaOf q)) "output" (i * 128 + k.val) =
            ⟨.global q.1.val, "output", i * 128 + k.val⟩ := rfl
        rw [← haddr]
        change (s.setView (.cta (ctaOf q)) afterCopy).cell (ViewName.address (.cta (ctaOf q)) "output" (i * 128 + k.val)) = _
        rw [readback, copied_lane mid "queue" "output" (i % 32 * 128) (i * 128) (k, PUnit.unit)]
        simp only [BlockState.readMem, hmid_mem]
        rfl
      · push Not at hhit
        have hframeT := PayloadTrace.receive_frame hrecv p hhit
        rw [hframeT]
        apply (Segment.ofStmts_footprintSound (ctaOf q) (hdr ++ Output.receive)).frame s mem'
        · rw [Segment.ofStmts_run_view]; change (stepStmts (hdr ++ Output.receive) b).map (s.setView a) = some mem'
          rw [hrunCode]; rfl
        · simp only [Segment.ofStmts]
          rintro ⟨c, hc, rfl⟩
          change c ∈ (stmtsFoot (hdr ++ Output.receive) b).2 at hc
          rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
          have haddr : ViewName.address (.cta (ctaOf q)) "output" (i * 128 + k.val) =
              ⟨.global q.1.val, "output", i * 128 + k.val⟩ := rfl
          exact hhit k haddr.symm
    · simp only [hhp, Bool.false_eq_true, ite_false, hdest]
      refine ⟨?_, ?_⟩
      · intro p hpR
        change p ∈ ((agentProgram args).segment pc).reads s at hpR
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpR
        obtain ⟨c, hc, rfl⟩ := hpR
        change c ∈ (stmtsFoot (hdr ++ Output.receive) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, (show ViewName.address a "queue" (i % 32 * 128 + k.val) = ⟨.global q.1.val, "queue", i % 32 * 128 + k.val⟩ from rfl)⟩
      · intro p hpW
        change p ∈ ((agentProgram args).segment pc).writes s at hpW
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpW
        obtain ⟨c, hc, rfl⟩ := hpW
        change c ∈ (stmtsFoot (hdr ++ Output.receive) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, (show ViewName.address a "output" (i * 128 + k.val) = ⟨.global q.1.val, "output", i * 128 + k.val⟩ from rfl)⟩

/-- Segs 3, 4, 5 (Empty segments between barrier arrival, phase wait, shmem fence, and sys fence). -/
private theorem arrReady_prepare (rd : DL.WaitReading) (q : CTA) (j : Nat) (b : BlockState) :
    (curArrReady q j).prepare (launchArgs rd 2 q.1.val q.2.val) b =
      some ⟨⟨b, []⟩, some ({ head := .mk (phaseWaitEv q (j + 1)).event none }, curPhaseReady q j)⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  simp [curArrReady, curPhaseReady, visitWork]

private theorem phaseReady_prepare (rd : DL.WaitReading) (q : CTA) (j : Nat) (b : BlockState) :
    (curPhaseReady q j).prepare (launchArgs rd 2 q.1.val q.2.val) b =
      some ⟨⟨b, []⟩, some ({ head := .mk (shmemEv q).event none }, curShmemReady q j)⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  by_cases hp : isProd q = Bool.true
  · have hdrop12 : afterBarrierNodes q = [.site pSite6, .site pSite7, .code pCode14, .site pSite8] := by
      simp [afterBarrierNodes, hp, prodNodes_eq q.1]
    have hdrop13 : afterShmemNodes q = [.site pSite7, .code pCode14, .site pSite8] := by
      simp [afterShmemNodes, hp, prodNodes_eq q.1]
    simp [curPhaseReady, curShmemReady, visitWork, hdrop12, hdrop13, visitNodes, visitNode,
      lower_pSite6, visitSite, shmemEv]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hdrop6 : afterBarrierNodes q = [.site cSite12, .site cSite13, .code (cCode8 q.1.val), .site cSite14] := by
      simp [afterBarrierNodes, hhp, consNodes_eq q.1]
    have hdrop7 : afterShmemNodes q = [.site cSite13, .code (cCode8 q.1.val), .site cSite14] := by
      simp [afterShmemNodes, hhp, consNodes_eq q.1]
    simp [curPhaseReady, curShmemReady, visitWork, hdrop6, hdrop7, visitNodes, visitNode,
      lower_cSite12, visitSite, shmemEv]

private theorem shmemReady_prepare (rd : DL.WaitReading) (q : CTA) (j : Nat) (b : BlockState) :
    (curShmemReady q j).prepare (launchArgs rd 2 q.1.val q.2.val) b =
      some ⟨⟨b, []⟩, some ({ head := .mk (sysEv q).event none }, curSysReady q j)⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  by_cases hp : isProd q = Bool.true
  · have hdrop13 : afterShmemNodes q = [.site pSite7, .code pCode14, .site pSite8] := by
      simp [afterShmemNodes, hp, prodNodes_eq q.1]
    have hdrop14 : afterSysNodes q = [.code pCode14, .site pSite8] := by
      simp [afterSysNodes, hp, prodNodes_eq q.1]
    simp [curShmemReady, curSysReady, visitWork, hdrop13, hdrop14, visitNodes, visitNode,
      lower_pSite7, visitSite, sysEv]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hdrop7 : afterShmemNodes q = [.site cSite13, .code (cCode8 q.1.val), .site cSite14] := by
      simp [afterShmemNodes, hhp, consNodes_eq q.1]
    have hdrop8 : afterSysNodes q = [.code (cCode8 q.1.val), .site cSite14] := by
      simp [afterSysNodes, hhp, consNodes_eq q.1]
    simp [curShmemReady, curSysReady, visitWork, hdrop7, hdrop8, visitNodes, visitNode,
      lower_cSite13, visitSite, sysEv]

/-- Seg 6 (Notify setup): from `curSysReady q j` on any state with `LiveRegs q j`,
the CTA runs pure notify-operand code, preserves `LiveRegs q j`, and parks at `setEv q j`. -/
private theorem sysReady_prepare (rd : DL.WaitReading) (q : CTA) {j : Nat} (hj : j < iterCount q)
    (b : BlockState) (hlive : LiveRegs q j b) :
    ∃ evalState code,
      (curSysReady q j).prepare (launchArgs rd 2 q.1.val q.2.val) b =
        some ⟨⟨evalState, code⟩, some ({ head := .mk (setEv q j).event none }, curSetReady q j)⟩ ∧
      code.all prologueStmt = Bool.true ∧
      LiveRegs q j evalState ∧ evalState.mem = b.mem := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  have hi_div : itemOf q j / slots < 64 := itemOf_div_lt q hj
  rcases hlive with ⟨hbase, hi, hoff, hrep⟩
  let i := itemOf q j
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    have hdest : destRank q = ⟨(q.1.val + 1) % 2, Nat.mod_lt _ (by decide)⟩ := by simp [destRank, hlt]
    rcases (by simpa [LiveBase, hp] using hbase) with ⟨hpeer, hoffs, hinp, hq⟩
    have hs14 := step_pCode14 q.1 i b hpeer hoff hrep
    set b1 := ((b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
      "__triton_dist_site8_arg1" .nat [] (Tile.scalar ((q.1.val + 1) % 2))).setReg
      "__triton_dist_site8_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))
    let pcBase : Cursor := { work := [], ctaPhase := j + 1, waits := List.replicate (j + 1) 0 }
    have hlow8 := lower_pSite8 rd q.1 q.2.val (i % 32) (2 * (i / 32) + 1) (by unfold slots at hi_div; omega) pcBase b1
      (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg])
    have hdrop14 : afterSysNodes q = [.code pCode14, .site pSite8] := by
      simp [afterSysNodes, hp, prodNodes_eq q.1]
    refine ⟨b1, pCode14, ?_, pCode14_pure, ?_, rfl⟩
    · have hr14 := prefix_run_eq ⟨b, []⟩ pCode14 b1 pCode14_noAt hs14
      dsimp only [pcBase] at hlow8
      simp only [curSysReady, waitSiteId, hp, ite_true, List.cons_append,
        visitWork, hdrop14, visitNodes, visitNode, hr14, Option.bind_some, bind, pure,
        List.nil_append, hlow8, visitSite]
      simp [curSetReady, setEv, sig, hp, hdest, waitSiteId, slots, i]
    · simp only [LiveRegs, LiveBase, hp, ite_true, b1, BlockState.setReg, hpeer, hoffs, hinp, hq, hi, hoff, hrep, i]
      exact ⟨⟨rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl⟩
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    have hdest : destRank q = q.1 := by simp [destRank, hge]
    rcases (by simpa [LiveBase, hhp] using hbase) with ⟨hoffs, hq⟩
    have hs8 := step_cCode8 q.1 i b hoff hrep
    set b1 := ((b.setReg "__triton_dist_site14_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
      "__triton_dist_site14_arg1" .nat [] (Tile.scalar q.1.val)).setReg
      "__triton_dist_site14_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 2 : Nat) : Int))
    let pcBase : Cursor := { work := [], ctaPhase := j + 1, waits := List.replicate (j + 1) 9 }
    have hlow14 := lower_cSite14 rd q.1 q.2.val (i % 32) (2 * (i / 32) + 2) (by unfold slots at hi_div; omega) pcBase b1
      (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg])
    have hdrop8 : afterSysNodes q = [.code (cCode8 q.1.val), .site cSite14] := by
      simp [afterSysNodes, hhp, consNodes_eq q.1]
    refine ⟨b1, cCode8 q.1.val, ?_, cCode8_pure q.1, ?_, rfl⟩
    · have hr8 := prefix_run_eq ⟨b, []⟩ (cCode8 q.1.val) b1 (cCode8_noAt q.1) hs8
      dsimp only [pcBase] at hlow14
      simp only [curSysReady, waitSiteId, hhp, Bool.false_eq_true, ite_false, List.cons_append,
        visitWork, hdrop8, visitNodes, visitNode, hr8, Option.bind_some, bind, pure,
        List.nil_append, hlow14, visitSite]
      simp [curSetReady, setEv, sig, hhp, hdest, waitSiteId, slots, i]
    · simp only [LiveRegs, LiveBase, hhp, Bool.false_eq_true, ite_false, b1, BlockState.setReg, hoffs, hq, hi, hoff, hrep, i]
      exact ⟨⟨rfl, rfl⟩, rfl, rfl, rfl⟩

/-- Seg 7a (Next iteration): from `curSetReady q j` when `j + 1 < iterCount q`,
the CTA runs pure next-iteration setup, updates `LiveRegs` to `j + 1`, and parks at `waitEv rd q (j + 1)`. -/
private theorem setReady_prepare_next (rd : DL.WaitReading) (q : CTA) {j : Nat}
    (hnext : j + 1 < iterCount q) (b : BlockState) (hlive : LiveRegs q j b) :
    ∃ evalState code,
      (curSetReady q j).prepare (launchArgs rd 2 q.1.val q.2.val) b =
        some ⟨⟨evalState, code⟩, some ({ head := .mk (waitEv rd q (j + 1)).event none }, curWaitReady q (j + 1))⟩ ∧
      code.all prologueStmt = Bool.true ∧
      LiveRegs q (j + 1) evalState ∧ evalState.mem = b.mem := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  obtain ⟨evalState, added, hiter, hpure, hlive', hmem⟩ :=
    eval_iter_wait rd q hnext b [] hlive.1 (j + 1) (List.replicate (j + 1) (waitSiteId q)) ((allBindings q).drop (j + 2))
  refine ⟨evalState, added, ?_, hpure, hlive', hmem⟩
  have hdrop := allBindings_drop_lt q hnext
  simp only [curSetReady, List.cons_append, visitWork, visitNodes, Option.bind_some, bind, pure,
    hdrop, hiter, List.nil_append]
  rfl

/-- Seg 7b (Exit): from `curSetReady q j` on the last iteration (`j + 1 = iterCount q`),
the CTA executes empty code and finishes (`cut.next = none`). -/
private theorem setReady_prepare_done (rd : DL.WaitReading) (q : CTA) {j : Nat}
    (hlast : j + 1 = iterCount q) (b : BlockState) :
    (curSetReady q j).prepare (launchArgs rd 2 q.1.val q.2.val) b = some ⟨⟨b, []⟩, none⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  have hdrop : (allBindings q).drop (j + 1) = [] := by rw [hlast]; exact allBindings_drop_done q
  simp only [curSetReady, List.cons_append, visitWork, visitNodes, Option.bind_some, bind, pure,
    hdrop, visitIterations, List.nil_append, visitWork_tailWork]

/-! ## Section 7: Host initialization, slot-cursor projection, and phase transitions -/

/-- Admissible two-rank host launch state: two ranks, each of the 40 launched CTAs has the
same local entry registers/pids as `hostState`, and all 64 physical signal words start at
natural zero. -/
def HostInit (initial : DistState) : Prop :=
  initial.numRanks = 2 ∧
  (∀ q : CTA, DistState.SameLocal (ctaAgent q) hostState initial) ∧
  (∀ (d : Fin 2) (p : Fin slots), (initial.cell (sig d p)).readAs .nat = some 0)

theorem hostInit_hostState : HostInit hostState :=
  ⟨rfl, fun _ => rfl, fun d p => by fin_cases d <;> rfl⟩

/-- The unique producer CTA targeting slot `p` on destination rank `d`. -/
def prodCTA (d : Fin 2) (p : Fin slots) : CTA :=
  (⟨(d.val + 1) % 2, Nat.mod_lt _ (by decide)⟩,
   ⟨p.val % producers, Nat.lt_trans (Nat.mod_lt _ (by decide : 0 < producers)) (by decide : producers < producers + consumers)⟩)

/-- The unique consumer CTA serving slot `p` on destination rank `d`. -/
def consCTA (d : Fin 2) (p : Fin slots) : CTA :=
  (d, ⟨producers + p.val % consumers, by
    have h : p.val % consumers < consumers := Nat.mod_lt _ (by decide : 0 < consumers)
    unfold producers consumers at h ⊢; omega⟩)

private theorem prodCTA_isProd (d : Fin 2) (p : Fin slots) : isProd (prodCTA d p) = Bool.true := by
  simp [isProd, prodCTA, producers]
  omega

private theorem consCTA_isProd (d : Fin 2) (p : Fin slots) : isProd (consCTA d p) = Bool.false := by
  simp [isProd, consCTA, producers]

private theorem prodCTA_dest (d : Fin 2) (p : Fin slots) : destRank (prodCTA d p) = d := by
  apply Fin.ext
  have hd := d.isLt
  have hp : p.val % producers < producers := Nat.mod_lt _ (by decide)
  simp only [destRank, prodCTA, hp, ite_true]
  omega

private theorem consCTA_dest (d : Fin 2) (p : Fin slots) : destRank (consCTA d p) = d := by
  apply Fin.ext
  simp [destRank, consCTA, producers]

private theorem prodCTA_owns (d : Fin 2) (p : Fin slots) :
    p.val % strideOf (prodCTA d p) = rolePid (prodCTA d p) := by
  have hp : p.val % producers < producers := Nat.mod_lt _ (by decide)
  simp [strideOf, rolePid, prodCTA, hp]

private theorem consCTA_owns (d : Fin 2) (p : Fin slots) :
    p.val % strideOf (consCTA d p) = rolePid (consCTA d p) := by
  have hp : p.val % consumers < consumers := Nat.mod_lt _ (by decide)
  simp [strideOf, rolePid, consCTA, producers]

private theorem prodCTA_of_cta {q : CTA} (hp : isProd q = Bool.true) (j : Nat) :
    prodCTA (destRank q) ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ = q := by
  have hlt : q.2.val < producers := by simpa [isProd] using hp
  have hr : q.1.val < 2 := q.1.isLt
  rcases q with ⟨⟨r, hr⟩, ⟨pid, hpid⟩⟩
  simp only [prodCTA, destRank, itemOf, rolePid, strideOf, producers, slots] at hlt ⊢
  ext
  · simp [hlt]; omega
  · simp [hlt]

private theorem consCTA_of_cta {q : CTA} (hp : isProd q = Bool.false) (j : Nat) :
    consCTA (destRank q) ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩ = q := by
  have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hp
  have hlt : q.2.val < producers + consumers := q.2.isLt
  rcases q with ⟨⟨r, hr⟩, ⟨pid, hpid⟩⟩
  simp only [consCTA, destRank, itemOf, rolePid, strideOf, producers, consumers, slots] at hge hlt ⊢
  ext
  · simp [hge]
  · simp [hge]; omega

/-- Role-local cursor count projected for slot `p < 32` from CTA `q`'s discrete phase. -/
def slotCursor (q : CTA) (ph : Phase) (p : Nat) : Nat :=
  match ph with
  | .entry => 0
  | .done => 3 * (if p < 9 then 64 else 63)
  | .iter j k =>
    let i := itemOf q j
    let curSlot := i % 32
    let g := i / 32
    if p = curSlot then
      match k with
      | .waitWait => 3 * g
      | .waitReady => 3 * g + 1
      | .setReady => 3 * (g + 1)
      | _ => 3 * g + 2
    else
      3 * (if p < curSlot then g + 1 else g)

/-- Project the 40 CTA phases onto `SlotProtocol.Grid`. -/
def gridOf (ph : CTA → Phase) : Grid := fun (d, p) =>
  if h : p < slots then
    ⟨slotCursor (prodCTA d ⟨p, h⟩) (ph (prodCTA d ⟨p, h⟩)) p,
     slotCursor (consCTA d ⟨p, h⟩) (ph (consCTA d ⟨p, h⟩)) p⟩
  else ⟨0, 0⟩

private theorem gridOf_init : gridOf (fun _ => .entry) = fun _ => ⟨0, 0⟩ := by
  funext ⟨d, p⟩
  by_cases h : p < slots <;> simp [gridOf, slotCursor, h]

private theorem gridOf_done (ph : CTA → Phase) (hall : ∀ q, ph q = .done) (d : Fin 2) (p : Fin slots) :
    gridOf ph (d, p.val) = ⟨3 * (if p.val < 9 then 64 else 63), 3 * (if p.val < 9 then 64 else 63)⟩ := by
  simp [gridOf, p.isLt, hall, slotCursor]

private theorem slotCursor_entry_to_wait0 (q : CTA) {p : Nat} (hp : p < 32)
    (hown : p % strideOf q = rolePid q) :
    slotCursor q (.iter 0 .waitWait) p = slotCursor q .entry p := by
  have hq := q.2.isLt
  unfold rolePid strideOf producers consumers at hown
  unfold slotCursor itemOf rolePid strideOf producers consumers
  by_cases hlt : q.2.val < 16
  · simp only [hlt, ite_true] at hown ⊢
    split <;> (try split) <;> omega
  · simp only [hlt, ite_false] at hown ⊢
    split <;> (try split) <;> omega

private theorem slotCursor_setReady_to_next (q : CTA) {j : Nat} (_hnext : j + 1 < iterCount q)
    {p : Nat} (hp : p < 32) (hown : p % strideOf q = rolePid q) :
    slotCursor q (.iter (j + 1) .waitWait) p = slotCursor q (.iter j .setReady) p := by
  have hq := q.2.isLt
  unfold rolePid strideOf producers consumers at hown
  unfold slotCursor itemOf rolePid strideOf producers consumers
  by_cases hlt : q.2.val < 16
  · simp only [hlt, ite_true] at hown ⊢
    split <;> split <;> (try split) <;> (try split) <;> omega
  · simp only [hlt, ite_false] at hown ⊢
    split <;> split <;> (try split) <;> (try split) <;> omega

private theorem slotCursor_setReady_to_done (q : CTA) {j : Nat} (hlast : j + 1 = iterCount q)
    {p : Nat} (hp : p < 32) (hown : p % strideOf q = rolePid q) :
    slotCursor q .done p = slotCursor q (.iter j .setReady) p := by
  have hq := q.2.isLt
  have hcnt := hlast
  unfold iterCount rolePid strideOf inputItems producers consumers at hcnt
  unfold rolePid strideOf producers consumers at hown
  unfold slotCursor itemOf rolePid strideOf producers consumers
  by_cases hlt : q.2.val < 16
  · simp only [hlt, ite_true] at hcnt hown ⊢
    split <;> (try split) <;> (try split) <;> omega
  · simp only [hlt, ite_false] at hcnt hown ⊢
    split <;> (try split) <;> (try split) <;> omega

private theorem gridOf_update_same (ph : CTA → Phase) (q : CTA) (ph' : Phase)
    (hsame : ∀ p : Nat, p < 32 → p % strideOf q = rolePid q → slotCursor q ph' p = slotCursor q (ph q) p) :
    gridOf (Function.update ph q ph') = gridOf ph := by
  funext ⟨d, p⟩
  by_cases h : p < slots
  · simp only [gridOf, h, dite_true]
    have hp32 : p < 32 := h
    congr 1
    · by_cases eq : prodCTA d ⟨p, h⟩ = q
      · rw [eq, Function.update_self]; exact hsame p hp32 (eq ▸ prodCTA_owns d ⟨p, h⟩)
      · rw [Function.update_of_ne eq]
    · by_cases eq : consCTA d ⟨p, h⟩ = q
      · rw [eq, Function.update_self]; exact hsame p hp32 (eq ▸ consCTA_owns d ⟨p, h⟩)
      · rw [Function.update_of_ne eq]
  · simp [gridOf, h]

private theorem gridOf_update_atSlot_prod (ph : CTA → Phase) (q : CTA) (hp : isProd q = Bool.true)
    (j : Nat) (k1 k2 : StepKind) (hq : ph q = .iter j k1)
    (hadv : slotCursor q (.iter j k2) (itemOf q j % 32) = slotCursor q (.iter j k1) (itemOf q j % 32) + 1) :
    let d := destRank q
    let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    gridOf (Function.update ph q (.iter j k2)) =
      Function.update (gridOf ph) (d, pos.val) { gridOf ph (d, pos.val) with producer := (gridOf ph (d, pos.val)).producer + 1 } := by
  dsimp only
  let d := destRank q
  let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  funext ⟨r, p⟩
  by_cases hkey : (r, p) = (d, pos.val)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hkey
    have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
    have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ ≠ q := by
      intro eq; have h1 := consCTA_isProd d ⟨pos.val, h⟩; rw [eq, hp] at h1; cases h1
    have hkeyEq : (d, pos.val) = (destRank q, itemOf q j % slots) := rfl
    rw [hkeyEq, Function.update_self, ← hkeyEq]
    simp only [gridOf, pos.isLt, dite_true]
    rw [hpc pos.isLt, Function.update_self, Function.update_of_ne (hcc pos.isLt), hq]
    have h1 : slotCursor q (.iter j k2) pos.val = slotCursor q (.iter j k1) pos.val + 1 := hadv
    rw [h1]
  · rw [Function.update_of_ne hkey]
    by_cases h : p < slots
    · simp only [gridOf, h, dite_true]
      congr 1
      · by_cases eq : prodCTA r ⟨p, h⟩ = q
        · rw [eq, Function.update_self, hq]
          have hne : p ≠ itemOf q j % 32 := by
            intro hp_eq
            apply hkey
            have hrd : r = d := by rw [← prodCTA_dest r ⟨p, h⟩, eq]
            exact Prod.ext hrd hp_eq
          simp [slotCursor, hne]
        · rw [Function.update_of_ne eq]
      · have hne : consCTA r ⟨p, h⟩ ≠ q := by
          intro eq; have h1 := consCTA_isProd r ⟨p, h⟩; rw [eq, hp] at h1; cases h1
        rw [Function.update_of_ne hne]
    · simp [gridOf, h]

private theorem gridOf_update_atSlot_cons (ph : CTA → Phase) (q : CTA) (hp : isProd q = Bool.false)
    (j : Nat) (k1 k2 : StepKind) (hq : ph q = .iter j k1)
    (hadv : slotCursor q (.iter j k2) (itemOf q j % 32) = slotCursor q (.iter j k1) (itemOf q j % 32) + 1) :
    let d := destRank q
    let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
    gridOf (Function.update ph q (.iter j k2)) =
      Function.update (gridOf ph) (d, pos.val) { gridOf ph (d, pos.val) with consumer := (gridOf ph (d, pos.val)).consumer + 1 } := by
  dsimp only
  let d := destRank q
  let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
  funext ⟨r, p⟩
  by_cases hkey : (r, p) = (d, pos.val)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hkey
    have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hp j
    have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ ≠ q := by
      intro eq; have h1 := prodCTA_isProd d ⟨pos.val, h⟩; rw [eq, hp] at h1; cases h1
    have hkeyEq : (d, pos.val) = (destRank q, itemOf q j % slots) := rfl
    rw [hkeyEq, Function.update_self, ← hkeyEq]
    simp only [gridOf, pos.isLt, dite_true]
    rw [hcc pos.isLt, Function.update_self, Function.update_of_ne (hpc pos.isLt), hq]
    have h1 : slotCursor q (.iter j k2) pos.val = slotCursor q (.iter j k1) pos.val + 1 := hadv
    rw [h1]
  · rw [Function.update_of_ne hkey]
    by_cases h : p < slots
    · simp only [gridOf, h, dite_true]
      congr 1
      · have hne : prodCTA r ⟨p, h⟩ ≠ q := by
          intro eq; have h1 := prodCTA_isProd r ⟨p, h⟩; rw [eq, hp] at h1; cases h1
        rw [Function.update_of_ne hne]
      · by_cases eq : consCTA r ⟨p, h⟩ = q
        · rw [eq, Function.update_self, hq]
          have hne : p ≠ itemOf q j % 32 := by
            intro hp_eq
            apply hkey
            have hrd : r = d := by rw [← consCTA_dest r ⟨p, h⟩, eq]
            exact Prod.ext hrd hp_eq
          simp [slotCursor, hne]
        · rw [Function.update_of_ne eq]
    · simp [gridOf, h]

/-! ## Section 8: Global invariant `StateInv`, step simulation, and terminal output -/

/-- No transfer initiation has occurred in `tr`. -/
private def NoInitiate (tr : Trace) : Prop :=
  ∀ x ∈ tr, ∀ t : Transfer, x.2 ≠ .initiate t

private theorem not_inFlight_of_noInitiate {tr : Trace} (h : NoInitiate tr) (p : Addr) :
    ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hzero : tr.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simpa using h x hx t
  simp [Transfer.pending, hzero] at hpos

private theorem noInitiate_append_issued {tr : Trace} (h : NoInitiate tr) {e : Emission}
    (hne : ∀ t : Transfer, e.event ≠ .initiate t) :
    NoInitiate (tr ++ [(e.actor, e.event)]) := by
  intro x hx t
  rcases List.mem_append.mp hx with h1 | h2
  · exact h x h1 t
  · simp only [List.mem_singleton] at h2
    subst h2
    exact hne t

private theorem trace_append_segment (h : List Occurrence) (a : Agent) (r w : Set Addr) :
    (h ++ [Occurrence.segment a r w]).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  simp [List.filterMap_append, Occurrence.event?]

private theorem trace_append_issued (h : List Occurrence) (a : Agent) (e : Emission) :
    (h ++ [Occurrence.issued a e]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ [(e.actor, e.event)] := by
  simp [List.filterMap_append, Occurrence.event?]

private theorem counter_append_nonBump {init : Counter → Nat} {tr : Trace} {a : Agent} {ev : Event}
    (hb : ev.bump? = none) (c : Counter) :
    Counter.value init (tr ++ [(a, ev)]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, hb]

private theorem counter_append_bump_ne {init : Counter → Nat} {tr : Trace} {a : Agent} {b : Bump} {c : Counter}
    (hne : b.counter ≠ c) :
    Counter.value init (tr ++ [(a, .bump b)]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, Event.bump?, hne]

private theorem counter_append_bump_add {init : Counter → Nat} {tr : Trace} {a : Agent} {c : Counter}
    {amt : Nat} {m : Mode} :
    Counter.value init (tr ++ [(a, .bump ⟨c, .add, amt, m⟩)]) c = Counter.value init tr c + amt := by
  simp [Counter.value, List.foldl_append, Event.bump?, SignalOp.apply]

/-- Reusable pure-segment execution helper: when a ready cursor prepares with pure
register-only code (`prologueStmt`) and empty `enter`, its segment runs to `setView`,
frames every memory cell, preserves `numRanks` and all other agents' contexts, and
has empty read/write footprints. -/
private theorem pure_segment_info (rd : DL.WaitReading) (q : CTA) (pc : Cursor) (s : DistState)
    (hgeo : s.numRanks = 2) (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    (evalState : BlockState) (code : List Stmt) (nextOpt : Option (SiteGroup × Cursor))
    (hprep : pc.prepare (launchArgs rd 2 q.1.val q.2.val) (s.view (ctaAgent q)) = some ⟨⟨evalState, code⟩, nextOpt⟩)
    (hpure : code.all prologueStmt = Bool.true) :
    let l := hostLaunch rd physicalWriter
    let a := ctaAgent q
    let seg := (l.program a).segment pc
    let mem' := s.setView a evalState
    seg.run s = some mem' ∧
    seg.reads s = ∅ ∧ seg.writes s = ∅ ∧
    mem'.numRanks = 2 ∧
    (∀ p, mem'.cell p = s.cell p) ∧
    mem'.view a = evalState ∧
    (∀ other ≠ a, mem'.context other = s.context other) ∧
    ((l.program a).next pc s).cursor =
      match nextOpt with | none => none | some (g, k) => some (.waiting (g.head.emission a) (g.tail.map (SiteEvent.emission a)) (k.resume g)) := by
  dsimp only
  let l := hostLaunch rd physicalWriter
  let a := ctaAgent q
  let args := launchArgs rd 2 q.1.val q.2.val
  have hprog : l.program a = agentProgram args := rfl
  have henter : enterDist args pc s = some s := by
    simp [enterDist, hret]
  have hprepIn : prepareIn args pc s = some ⟨⟨evalState, code⟩, nextOpt⟩ := by
    simp only [prepareIn, Agent.cta?, Option.isSome_some, hgeo, args, launchArgs,
      guard, ite_true, Option.bind_some, bind, pure]
    exact hprep
  have hcodeRuns : stepStmts code (s.view a) = some evalState := by
    have hpcEnter : pc.enter (s.view a) = some (s.view a) := by simp [Cursor.enter, hret, hinv]
    exact Cursor.prepare_code_runs hprep hpcEnter
  have hfoot : stmtsFoot code (s.view a) = (∅, ∅) := prologue_empty code hpure (s.view a)
  have hrun : (Segment.ofStmts a code).run s = some (s.setView a evalState) := by
    rw [Segment.ofStmts_run_view, hcodeRuns]; rfl
  refine ⟨?_, ?_, ?_, hgeo, ?_, ?_, ?_, ?_⟩
  · change ((agentProgram args).segment pc).run s = _
    simp only [agentProgram, hprepIn, henter, Option.bind_some, bind]
    exact hrun
  · change ((agentProgram args).segment pc).reads s = ∅
    have hag : args.agent = a := rfl
    ext p
    simp [agentProgram, hprepIn, henter, hag, Segment.ofStmts, hfoot]
  · change ((agentProgram args).segment pc).writes s = ∅
    have hag : args.agent = a := rfl
    ext p
    simp [agentProgram, hprepIn, henter, hag, Segment.ofStmts, hfoot]
  · intro p
    apply (Segment.ofStmts_footprintSound (ctaOf q) code).frame s (s.setView a evalState) hrun
    simp only [Segment.ofStmts]
    change p ∉ {p | ∃ q_1 ∈ (stmtsFoot code (s.view a)).2, ViewName.address a q_1.1 q_1.2 = p}
    rw [hfoot]
    simp
  · exact DistState.view_setView_after_stepStmts (c := ctaOf q) rfl _ _ hcodeRuns
  · intro other hne
    rw [DistState.setView_eq_setSubView]
    exact DistState.context_setSubView_ne s hne evalState
  · change ((agentProgram args).next pc s).cursor = _
    simp only [agentProgram, hprepIn, Option.bind_some]
    cases nextOpt with
    | none => rfl
    | some pair => rfl

private theorem phaseRegs_of_context {q : CTA} {ph : Phase} {s t : DistState}
    (hctx : t.context (ctaAgent q) = s.context (ctaAgent q)) (h : PhaseRegs q ph s) :
    PhaseRegs q ph t := by
  have hregs : (t.view (ctaAgent q)).regs = (s.view (ctaAgent q)).regs := by
    change (t.context (ctaAgent q)).regs = (s.context (ctaAgent q)).regs
    exact congrArg (fun c => c.regs) hctx
  cases ph with
  | entry =>
    unfold PhaseRegs DistState.SameLocal at h ⊢
    have h1 : t.view (ctaAgent q) = { s.view (ctaAgent q) with mem := (t.view (ctaAgent q)).mem } := by
      apply BlockState.ext
      · intro _ _; rfl
      · intro _ _ _; change (t.context (ctaAgent q)).regs _ _ _ = (s.context (ctaAgent q)).regs _ _ _; rw [hctx]
      · intro _; rfl
      · intro _ _; change (t.context (ctaAgent q)).undef _ _ = (s.context (ctaAgent q)).undef _ _; rw [hctx]
      · intro _; change (t.context (ctaAgent q)).numPids _ = (s.context (ctaAgent q)).numPids _; rw [hctx]
    rw [h1, ← h]
  | iter j k =>
    rcases h with ⟨hbase, hi, hoff, hrep⟩
    refine ⟨?_, by rw [hregs]; exact hi, by rw [hregs]; exact hoff, by rw [hregs]; exact hrep⟩
    by_cases hp : isProd q = Bool.true
    · simp only [LiveBase, hp, ite_true] at hbase ⊢
      rcases hbase with ⟨h1, h2, h3, h4⟩
      exact ⟨by rw [hregs]; exact h1, by rw [hregs]; exact h2, by rw [hregs]; exact h3, by rw [hregs]; exact h4⟩
    · simp only [LiveBase, hp] at hbase ⊢
      rcases hbase with ⟨h1, h2⟩
      exact ⟨by rw [hregs]; exact h1, by rw [hregs]; exact h2⟩
  | done => trivial

private theorem ctaAgent_injective {q1 q2 : CTA} (h : ctaAgent q1 = ctaAgent q2) : q1 = q2 := by
  rcases q1 with ⟨⟨r1, hr1⟩, ⟨p1, hp1⟩⟩
  rcases q2 with ⟨⟨r2, hr2⟩, ⟨p2, hp2⟩⟩
  have heq : (⟨r1, [p1]⟩ : Cta) = ⟨r2, [p2]⟩ := Agent.cta.inj h
  have hr : r1 = r2 := congrArg Cta.rank heq
  have hp : [p1] = [p2] := congrArg Cta.pid heq
  exact Prod.ext (Fin.ext hr) (Fin.ext (List.cons.inj hp).1)

/-- Global invariant for every reachable S4 configuration of the fixed T01 host launch. -/
structure StateInv (rd : DL.WaitReading) (initial : DistState) (s : Config Cursor) (ph : CTA → Phase) : Prop where
  numRanks : s.mem.numRanks = 2
  pending : s.pending = []
  noInit : NoInitiate s.trace
  ctas : ∀ q : CTA, (ph q).valid q ∧ s.pc (ctaAgent q) = expectedPC rd q (ph q) ∧ PhaseRegs q (ph q) s.mem
  outsideNone : ∀ a : Agent, (∀ q : CTA, ctaAgent q ≠ a) → s.pc a = none
  phaseCounts : ∀ q : CTA, Counter.value (hostLaunch rd physicalWriter).initialCount s.trace (.phase (ctaOf q) 0) = arrivalsOf q (ph q)
  gridPath : Relation.ReflTransGen (GridStep (hostLaunch rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (s.mem, gridOf ph)

/-- Every state satisfying `StateInv` represents all 64 physical signal words by `gridOf ph`. -/
private theorem stateInv_represented {rd initial s ph} (hinit : HostInit initial)
    (inv : StateInv rd initial s ph) (d : Fin 2) (p : Fin slots) :
    Represented d p (s.mem, gridOf ph (d, p.val)) :=
  along inv.gridPath (fun r q => ⟨0, hinit.2.2 r q, Or.inl (by norm_num)⟩) d p

private theorem stateInv_init (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    StateInv rd initial ((hostLaunch rd physicalWriter).initial initial) (fun _ => .entry) where
  numRanks := hinit.1
  pending := rfl
  noInit := fun _ h _ => by cases h
  ctas := fun q => by
    refine ⟨trivial, ?_, hinit.2.1 q⟩
    change ((hostLaunch rd physicalWriter).start (ctaAgent q)).map Cursor.ready = _
    change (if q.1.val < 2 ∧ q.2.val < producers + consumers then some (body 2 q.1.val).start else none).map Cursor.ready = _
    rw [if_pos ⟨q.1.isLt, q.2.isLt⟩]; rfl
  outsideNone := fun a hother => by
    change ((hostLaunch rd physicalWriter).start a).map Cursor.ready = none
    rw [outside rd a hother]; rfl
  phaseCounts := fun q => rfl
  gridPath := by rw [gridOf_init]; exact .refl

/-- Helper: add one `EventStep.other` step onto an existing `GridStep` path. -/
private theorem gridPath_other {P} {l : Launch P} {rd : DL.WaitReading} {s0 s1 s2 : DistState} {g0 g1 : Grid}
    (path : Relation.ReflTransGen (GridStep l rd) (s0, g0) (s1, g1))
    (hframe : ∀ p, s2.cell p = s1.cell p) :
    Relation.ReflTransGen (GridStep l rd) (s0, g0) (s2, g1) := by
  have hst : GridStep l rd (s1, g1) (s2, Function.update g1 ((0 : Fin 2), (⟨0, by decide⟩ : Fin slots).val) (g1 ((0 : Fin 2), (⟨0, by decide⟩ : Fin slots).val))) :=
    GridStep.atSlot (0 : Fin 2) (⟨0, by decide⟩ : Fin slots) (EventStep.other hframe)
  rw [Function.update_eq_self] at hst
  exact path.tail hst

private theorem remaining_step_entry (q : CTA) :
    remaining q (.iter 0 .waitWait) + 1 = remaining q .entry := by
  have hpos := iterCount_pos q
  simp [remaining, StepKind.ord]; omega

private theorem remaining_step_next (q : CTA) {j : Nat} (hnext : j + 1 < iterCount q) :
    remaining q (.iter (j + 1) .waitWait) + 1 = remaining q (.iter j .setReady) := by
  simp [remaining, StepKind.ord]; omega

private theorem remaining_step_done (q : CTA) {j : Nat} (hlast : j + 1 = iterCount q) :
    remaining q .done + 1 = remaining q (.iter j .setReady) := by
  simp [remaining, StepKind.ord]; omega

/-- Shared `StateInv` update helper for any segment step of CTA `q`. -/
private theorem stateInv_of_segment {rd initial s ph} (inv : StateInv rd initial s ph)
    (q : CTA) (phNew : Phase) (mem' : DistState) (reads writes : Set Addr)
    (nextCur : Option (Dist.Cursor Cursor))
    (hnum' : mem'.numRanks = 2)
    (hval' : phNew.valid q)
    (hnextEq : nextCur = expectedPC rd q phNew)
    (hreg' : PhaseRegs q phNew mem')
    (hctx' : ∀ other ≠ ctaAgent q, mem'.context other = s.mem.context other)
    (harr' : arrivalsOf q phNew = arrivalsOf q (ph q))
    (hgrid : Relation.ReflTransGen (GridStep (hostLaunch rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (mem', gridOf (Function.update ph q phNew)))
    (hdec : remaining q phNew + 1 = remaining q (ph q)) :
    ∃ ph', StateInv rd initial
      ({ mem := mem', history := s.history ++ [Occurrence.segment (ctaAgent q) reads writes],
         pending := s.pending, pc := Function.update s.pc (ctaAgent q) nextCur } : Config Cursor) ph' ∧
      ∃ q0 : CTA, (∀ q' ≠ q0, ph' q' = ph q') ∧ remaining q0 (ph' q0) + 1 = remaining q0 (ph q0) := by
  let ph' := Function.update ph q phNew
  refine ⟨ph', ⟨hnum', inv.pending, ?_, ?_, ?_, ?_, hgrid⟩, q,
    fun q' hne => Function.update_of_ne hne .., by dsimp only [ph']; rw [Function.update_self]; exact hdec⟩
  · change NoInitiate ((s.history ++ [Occurrence.segment (ctaAgent q) reads writes]).filterMap Occurrence.event?)
    rw [trace_append_segment]
    exact inv.noInit
  · intro q'
    by_cases eq : q' = q
    · subst eq
      refine ⟨by dsimp only [ph']; rw [Function.update_self]; exact hval', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_self, Function.update_self]
        exact hnextEq
      · dsimp only [ph']
        rw [Function.update_self]
        exact hreg'
    · have hneA : ctaAgent q' ≠ ctaAgent q := fun h => eq (ctaAgent_injective h)
      obtain ⟨hv', hp', hr'⟩ := inv.ctas q'
      refine ⟨by dsimp only [ph']; rw [Function.update_of_ne eq]; exact hv', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_of_ne hneA, Function.update_of_ne eq]
        exact hp'
      · dsimp only [ph']
        rw [Function.update_of_ne eq]
        exact phaseRegs_of_context (hctx' (ctaAgent q') hneA) hr'
  · intro a' hother
    dsimp only
    rw [Function.update_of_ne (Ne.symm (hother q))]
    exact inv.outsideNone a' hother
  · intro q'
    change Counter.value (hostLaunch rd physicalWriter).initialCount
      ((s.history ++ [Occurrence.segment (ctaAgent q) reads writes]).filterMap Occurrence.event?) (.phase (ctaOf q') 0) = arrivalsOf q' (ph' q')
    rw [trace_append_segment]
    change Counter.value (hostLaunch rd physicalWriter).initialCount s.trace (.phase (ctaOf q') 0) = arrivalsOf q' (ph' q')
    rw [inv.phaseCounts q']
    by_cases eq : q' = q
    · subst eq; dsimp only [ph']; rw [Function.update_self]; exact harr'.symm
    · dsimp only [ph']; rw [Function.update_of_ne eq]

/-- Shared `StateInv` update helper for any singleton `fire` step of CTA `q`. -/
private theorem stateInv_of_fire {rd initial s ph} (inv : StateInv rd initial s ph)
    (q : CTA) (phNew : Phase) (e : Emission) (mem' : DistState) (nextCur : Cursor)
    (hnum' : mem'.numRanks = 2)
    (hctx' : ∀ a : Agent, mem'.context a = s.mem.context a)
    (hneInit : ∀ t : Transfer, e.event ≠ .initiate t)
    (hval' : phNew.valid q)
    (hnextEq : some (Dist.Cursor.ready nextCur) = expectedPC rd q phNew)
    (hreg' : PhaseRegs q phNew mem')
    (hcnt' : ∀ q' : CTA,
      Counter.value (hostLaunch rd physicalWriter).initialCount (s.trace ++ [(e.actor, e.event)]) (.phase (ctaOf q') 0) =
        arrivalsOf q' (Function.update ph q phNew q'))
    (hgrid : Relation.ReflTransGen (GridStep (hostLaunch rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (mem', gridOf (Function.update ph q phNew)))
    (hdec : remaining q phNew + 1 = remaining q (ph q)) :
    ∃ ph', StateInv rd initial
      ({ mem := mem', history := s.history ++ [.issued (ctaAgent q) e], pending := s.pending,
         pc := Function.update s.pc (ctaAgent q) (some (.ready nextCur)) } : Config Cursor) ph' ∧
      ∃ q0 : CTA, (∀ q' ≠ q0, ph' q' = ph q') ∧ remaining q0 (ph' q0) + 1 = remaining q0 (ph q0) := by
  let ph' := Function.update ph q phNew
  refine ⟨ph', ⟨hnum', inv.pending, ?_, ?_, ?_, ?_, hgrid⟩, q,
    fun q' hne => Function.update_of_ne hne .., by dsimp only [ph']; rw [Function.update_self]; exact hdec⟩
  · change NoInitiate ((s.history ++ [Occurrence.issued (ctaAgent q) e]).filterMap Occurrence.event?)
    rw [trace_append_issued]
    exact noInitiate_append_issued inv.noInit hneInit
  · intro q'
    by_cases eq : q' = q
    · subst eq
      refine ⟨by dsimp only [ph']; rw [Function.update_self]; exact hval', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_self, Function.update_self]
        exact hnextEq
      · dsimp only [ph']
        rw [Function.update_self]
        exact hreg'
    · have hneA : ctaAgent q' ≠ ctaAgent q := fun h => eq (ctaAgent_injective h)
      obtain ⟨hv', hp', hr'⟩ := inv.ctas q'
      refine ⟨by dsimp only [ph']; rw [Function.update_of_ne eq]; exact hv', ?_, ?_⟩
      · dsimp only [ph']
        rw [Function.update_of_ne hneA, Function.update_of_ne eq]
        exact hp'
      · dsimp only [ph']
        rw [Function.update_of_ne eq]
        exact phaseRegs_of_context (hctx' (ctaAgent q')) hr'
  · intro a' hother
    dsimp only
    rw [Function.update_of_ne (Ne.symm (hother q))]
    exact inv.outsideNone a' hother
  · intro q'
    change Counter.value (hostLaunch rd physicalWriter).initialCount
      ((s.history ++ [Occurrence.issued (ctaAgent q) e]).filterMap Occurrence.event?) (.phase (ctaOf q') 0) = arrivalsOf q' (ph' q')
    rw [trace_append_issued]
    exact hcnt' q'

/-- Every S4 step of `hostLaunch rd physicalWriter` preserves `StateInv` and strictly
decreases the discrete phase measure of the stepping CTA by 1. -/
private theorem stateInv_step {rd initial s c t ph} (inv : StateInv rd initial s ph)
    (hst : step (hostLaunch rd physicalWriter) s c t) :
    ∃ ph', StateInv rd initial t ph' ∧
      ∃ q : CTA, (∀ q' ≠ q, ph' q' = ph q') ∧ remaining q (ph' q) + 1 = remaining q (ph q) := by
  let l := hostLaunch rd physicalWriter
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pending] at hout
    cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode _ _ hok =>
    have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry =>
      rw [hph] at hatPC
      have hpcEq : pc = (body 2 q.1.val).start := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
      subst hpcEq
      have hloc : DistState.SameLocal (ctaAgent q) hostState s.mem := by simpa [PhaseRegs, hph] using hregq
      obtain ⟨evalState, code, hprep, hpure, hlive, _⟩ := entry_prepare rd q s.mem hloc
      obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
        pure_segment_info rd q (body 2 q.1.val).start s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
      subst hcode
      rw [hrun] at hok; cases hok
      have hgrid : gridOf (Function.update ph q (.iter 0 .waitWait)) = gridOf ph :=
        gridOf_update_same ph q (.iter 0 .waitWait) (fun p hp32 hown => by rw [hph]; exact slotCursor_entry_to_wait0 q hp32 hown)
      exact stateInv_of_segment inv q (.iter 0 .waitWait) _ _ _ _ hnum' (iterCount_pos q) hnext
        (by simp only [PhaseRegs, hview']; exact hlive) hctx'
        (by rw [hph]; simp [arrivalsOf, StepKind.ord])
        (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
        (by rw [hph]; exact remaining_step_entry q)
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      have hlive : LiveRegs q j (s.mem.view (ctaAgent q)) := by simpa [PhaseRegs, hph] using hregq
      rw [hph] at hatPC
      cases kind with
      | waitWait | arrWait | phaseWait | shmemWait | sysWait | setWait =>
        simp [expectedPC] at hatPC
      | waitReady =>
        have hpcEq : pc = curWaitReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        obtain ⟨mem', hrun, _, hnext, hlive', hnum', hctx', hphys, _⟩ := payload_prepare rd q hj s.mem inv.numRanks hlive
        subst hcode
        rw [hrun] at hok; cases hok
        have hgridStep : Relation.ReflTransGen (GridStep l rd) (initial, fun _ => ⟨0, 0⟩)
            (mem, gridOf (Function.update ph q (.iter j .arrWait))) := by
          let d := destRank q
          let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
          have hi_lt : itemOf q j < inputItems := itemOf_bound hj
          have hi_eq : (itemOf q j / 32) * 32 + pos.val = itemOf q j := by dsimp [pos, slots]; omega
          by_cases hp : isProd q = Bool.true
          · have hlt : q.2.val < producers := by simpa [isProd] using hp
            have hsrc : (d.val + 1) % 2 = q.1.val := by
              have hr := q.1.isLt; simp [d, destRank, hlt]; omega
            obtain ⟨tPhys, hsend, hframe⟩ := by simpa [hp] using hphys
            have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitReady .arrWait hph (by simp [slotCursor])
            have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
            have hcur : (gridOf ph (d, pos.val)).producer = 3 * (itemOf q j / 32) + 1 := by
              have hlt' : pos.val < slots := pos.isLt
              simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
              simp [pos, slots]
            have hdiv : (gridOf ph (d, pos.val)).producer / 3 = itemOf q j / 32 := by rw [hcur]; omega
            have hsend' : Output.sendPhysical ((d.val + 1) % 2) d.val s.mem (((gridOf ph (d, pos.val)).producer / 3) * 32 + pos.val) = some tPhys := by
              rw [hsrc, hdiv, hi_eq]; exact hsend
            have hstep1 : GridStep l rd (s.mem, gridOf ph) (tPhys, gridOf (Function.update ph q (.iter j .arrWait))) := by
              rw [hgridEq]
              exact GridStep.atSlot d pos (EventStep.send (by rw [hcur]; omega) (by rw [hdiv, hi_eq]; exact hi_lt) hsend')
            exact gridPath_other (inv.gridPath.tail hstep1) hframe
          · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
            have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
            have hdestEq : d.val = q.1.val := by simp [d, destRank, hge]
            obtain ⟨tPhys, hrecv, hframe⟩ := by simpa [hhp] using hphys
            have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitReady .arrWait hph (by simp [slotCursor])
            have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hhp j
            have hcur : (gridOf ph (d, pos.val)).consumer = 3 * (itemOf q j / 32) + 1 := by
              have hlt' : pos.val < slots := pos.isLt
              simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
              simp [pos, slots]
            have hdiv : (gridOf ph (d, pos.val)).consumer / 3 = itemOf q j / 32 := by rw [hcur]; omega
            have hrecv' : Output.receivePhysical d.val s.mem (((gridOf ph (d, pos.val)).consumer / 3) * 32 + pos.val) = some tPhys := by
              rw [hdiv, hi_eq]; exact hrecv
            have hstep1 : GridStep l rd (s.mem, gridOf ph) (tPhys, gridOf (Function.update ph q (.iter j .arrWait))) := by
              rw [hgridEq]
              exact GridStep.atSlot d pos (EventStep.receive (by rw [hcur]; omega) (by rw [hdiv, hi_eq]; exact hi_lt) hrecv')
            exact gridPath_other (inv.gridPath.tail hstep1) hframe
        exact stateInv_of_segment inv q (.iter j .arrWait) mem _ _ _ hnum' hj (congrArg Next.cursor hnext) hlive' hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord]) hgridStep
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | arrReady =>
        have hpcEq : pc = curArrReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        have hprep := arrReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curArrReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] _ hprep rfl
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .phaseWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .phaseWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive) hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | phaseReady =>
        have hpcEq : pc = curPhaseReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        have hprep := phaseReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curPhaseReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] _ hprep rfl
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .shmemWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .shmemWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive) hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | shmemReady =>
        have hpcEq : pc = curShmemReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        have hprep := shmemReady_prepare rd q j (s.mem.view (ctaAgent q))
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curShmemReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] _ hprep rfl
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .sysWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .sysWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive) hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | sysReady =>
        have hpcEq : pc = curSysReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        obtain ⟨evalState, code, hprep, hpure, hlive', _⟩ := sysReady_prepare rd q hj (s.mem.view (ctaAgent q)) hlive
        obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
          pure_segment_info rd q (curSysReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
        subst hcode; rw [hrun] at hok; cases hok
        have hgrid := gridOf_update_same ph q (.iter j .setWait) (fun p _ _ => by rw [hph]; simp [slotCursor])
        exact stateInv_of_segment inv q (.iter j .setWait) _ _ _ _ hnum' hj hnext
          (by simp only [PhaseRegs, hview']; exact hlive') hctx'
          (by rw [hph]; simp [arrivalsOf, StepKind.ord])
          (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
          (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | setReady =>
        have hpcEq : pc = curSetReady q j := Dist.Cursor.ready.inj (Option.some.inj hatPC.symm)
        subst hpcEq
        by_cases hnextIter : j + 1 < iterCount q
        · obtain ⟨evalState, code, hprep, hpure, hlive', _⟩ := setReady_prepare_next rd q hnextIter (s.mem.view (ctaAgent q)) hlive
          obtain ⟨hrun, _, _, hnum', hframe, hview', hctx', hnext⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl evalState code _ hprep hpure
          subst hcode; rw [hrun] at hok; cases hok
          have hgrid := gridOf_update_same ph q (.iter (j + 1) .waitWait) (fun p hp32 hown => by
            rw [hph]; exact slotCursor_setReady_to_next q hnextIter hp32 hown)
          exact stateInv_of_segment inv q (.iter (j + 1) .waitWait) _ _ _ _ hnum' hnextIter hnext
            (by simp only [PhaseRegs, hview']; exact hlive') hctx'
            (by rw [hph]; simp [arrivalsOf, StepKind.ord])
            (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
            (by rw [hph]; exact remaining_step_next q hnextIter)
        · have hlast : j + 1 = iterCount q := by omega
          have hprep := setReady_prepare_done rd q hlast (s.mem.view (ctaAgent q))
          obtain ⟨hrun, _, _, hnum', hframe, _, hctx', hnext⟩ :=
            pure_segment_info rd q (curSetReady q j) s.mem inv.numRanks rfl rfl (s.mem.view (ctaAgent q)) [] none hprep rfl
          subst hcode; rw [hrun] at hok; cases hok
          have hgrid := gridOf_update_same ph q .done (fun p hp32 hown => by
            rw [hph]; exact slotCursor_setReady_to_done q hlast hp32 hown)
          exact stateInv_of_segment inv q .done _ _ _ _ hnum' trivial hnext trivial hctx'
            (by rw [hph]; simp [arrivalsOf, StepKind.ord, hlast])
            (by rw [hgrid]; exact gridPath_other inv.gridPath hframe)
            (by rw [hph]; exact remaining_step_done q hlast)
  | @fire a h tail k final values hatPC _ hevents =>
    have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | entry | done => rw [hph] at hatPC; cases hatPC
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      rw [hph] at hatPC
      cases kind with
      | waitReady | arrReady | phaseReady | shmemReady | sysReady | setReady =>
        simp [expectedPC] at hatPC
      | waitWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              have hgridStep : Relation.ReflTransGen (GridStep l rd) (initial, fun _ => ⟨0, 0⟩)
                  (s.mem, gridOf (Function.update ph q (.iter j .waitReady))) := by
                let d := destRank q
                let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
                have hfire_orig : Fire l s.toMachine (waitEv rd q j) s.mem s.pending (some (.of .nat old)) :=
                  Fire.wait _ _ _ _ _ old hread henab
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitWait .waitReady hph (by simp [slotCursor])
                  have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
                  have hcur : (gridOf ph (d, pos.val)).producer = 3 * (itemOf q j / 32) := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨(d.val + 1) % 2, [pos.val % 16]⟩ := (congrArg ctaAgent (hpc pos.isLt)).symm
                  have hstep1 : GridStep l rd (s.mem, gridOf ph) (s.mem, gridOf (Function.update ph q (.iter j .waitReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.producerWait (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, some (.of .nat old), ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).producer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [waitEv, hp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitWait .waitReady hph (by simp [slotCursor])
                  have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hhp j
                  have hcur : (gridOf ph (d, pos.val)).consumer = 3 * (itemOf q j / 32) := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨d.val, [16 + pos.val % 4]⟩ := (congrArg ctaAgent (hcc pos.isLt)).symm
                  have hstep1 : GridStep l rd (s.mem, gridOf ph) (s.mem, gridOf (Function.update ph q (.iter j .waitReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.consumerWait (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, some (.of .nat old), ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).consumer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [waitEv, hhp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
              exact stateInv_of_fire inv q (.iter j .waitReady) (waitEv rd q j) s.mem (curWaitReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [waitEv, firstWait] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [waitEv, firstWait, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                hgridStep (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | arrWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old _ =>
              have hgrid := gridOf_update_same ph q (.iter j .arrReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .arrReady) (arrEv q) s.mem (curArrReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [arrEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  by_cases eq : q' = q
                  · subst eq
                    change Counter.value l.initialCount (s.trace ++ [(ctaAgent q', .bump ⟨.phase (ctaOf q') 0, .add, 1, .atomic .cta .release⟩)]) (.phase (ctaOf q') 0) = _
                    rw [counter_append_bump_add, inv.phaseCounts q']
                    simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · have hneC : Counter.phase (ctaOf q) 0 ≠ Counter.phase (ctaOf q') 0 := by
                      intro hc; have hcta : ctaOf q = ctaOf q' := (Counter.phase.inj hc).1
                      exact eq (ctaAgent_injective (congrArg Agent.cta hcta)).symm
                    change Counter.value l.initialCount (s.trace ++ [(ctaAgent q, .bump ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩)]) (.phase (ctaOf q') 0) = _
                    rw [counter_append_bump_ne hneC, inv.phaseCounts q']
                    simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | phaseWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ _ _ _ =>
              have hgrid := gridOf_update_same ph q (.iter j .phaseReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .phaseReady) (phaseWaitEv q (j + 1)) s.mem (curPhaseReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [phaseWaitEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [phaseWaitEv, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | shmemWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | fence _ _ =>
              have hgrid := gridOf_update_same ph q (.iter j .shmemReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .shmemReady) (shmemEv q) s.mem (curShmemReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [shmemEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [shmemEv, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | sysWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | fence _ _ =>
              have hgrid := gridOf_update_same ph q (.iter j .sysReady) (fun p _ _ => by rw [hph]; simp [slotCursor])
              exact stateInv_of_fire inv q (.iter j .sysReady) (sysEv q) s.mem (curSysReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [sysEv] at h) hj rfl
                (by simpa [PhaseRegs, hph] using hregq)
                (fun q' => by
                  rw [counter_append_nonBump (by simp [sysEv, Event.bump?]), inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                (by rw [hgrid]; exact inv.gridPath) (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)
      | setWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old hread =>
              let d := destRank q
              let pos : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let val := if isProd q then 2 * (itemOf q j / slots) + 1 else 2 * (itemOf q j / slots) + 2
              let mem' := s.mem.putCell (sig d pos.val) (.of .nat val)
              have hfire_orig : Fire l s.toMachine (setEv q j) mem' s.pending none :=
                Fire.bump _ _ old hread
              have hgridStep : Relation.ReflTransGen (GridStep l rd) (initial, fun _ => ⟨0, 0⟩)
                  (mem', gridOf (Function.update ph q (.iter j .setReady))) := by
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  have hpc (h : pos.val < slots) : prodCTA d ⟨pos.val, h⟩ = q := prodCTA_of_cta hp j
                  have hcur : (gridOf ph (d, pos.val)).producer = 3 * (itemOf q j / 32) + 2 := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨(d.val + 1) % 2, [pos.val % 16]⟩ := (congrArg ctaAgent (hpc pos.isLt)).symm
                  have hstep1 : GridStep l rd (s.mem, gridOf ph) (mem', gridOf (Function.update ph q (.iter j .setReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.publish (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, none, ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).producer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [setEv, hp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  have hcc (h : pos.val < slots) : consCTA d ⟨pos.val, h⟩ = q := consCTA_of_cta hhp j
                  have hcur : (gridOf ph (d, pos.val)).consumer = 3 * (itemOf q j / 32) + 2 := by
                    have hlt' : pos.val < slots := pos.isLt
                    simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
                    simp [pos, slots]
                  have hact : ctaAgent q = .cta ⟨d.val, [16 + pos.val % 4]⟩ := (congrArg ctaAgent (hcc pos.isLt)).symm
                  have hstep1 : GridStep l rd (s.mem, gridOf ph) (mem', gridOf (Function.update ph q (.iter j .setReady))) := by
                    rw [hgridEq]
                    apply GridStep.atSlot d pos
                    apply EventStep.retire (by rw [hcur]; omega)
                    refine ⟨s.history, s.pending, s.pending, none, ?_⟩
                    have hdiv : (gridOf ph (d, pos.val)).consumer / 3 = itemOf q j / 32 := by rw [hcur]; omega
                    rw [hdiv, ← hact]
                    simpa [setEv, hhp, d, pos, slots] using hfire_orig
                  exact inv.gridPath.tail hstep1
              exact stateInv_of_fire inv q (.iter j .setReady) (setEv q j) mem' (curSetReady q j)
                inv.numRanks (fun _ => rfl) (fun t h => by simp [setEv] at h) hj rfl
                (phaseRegs_of_context rfl (by simpa [PhaseRegs, hph] using hregq))
                (fun q' => by
                  have hneC : Counter.word (sig d pos.val) ≠ Counter.phase (ctaOf q') 0 := by intro h; cases h
                  change Counter.value l.initialCount (s.trace ++ [(ctaAgent q, .bump ⟨.word (sig d pos.val), .set, val, .atomic .sys .release⟩)]) (.phase (ctaOf q') 0) = _
                  rw [counter_append_bump_ne hneC, inv.phaseCounts q']
                  by_cases eq : q' = q
                  · subst eq; simp [Function.update_self, hph, arrivalsOf, StepKind.ord]
                  · simp [Function.update_of_ne eq])
                hgridStep (by rw [hph]; simp only [remaining, StepKind.ord]; try omega)

/-- Invariant preservation along any finite S4 run from an admissible host launch state. -/
private theorem stateInv_run (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    ∃ ph, StateInv rd initial f ph := by
  suffices aux : ∀ {s : Config Cursor} {cs : Schedule} {f : Config Cursor} {ph : CTA → Phase},
      StateInv rd initial s ph → Run (hostLaunch rd physicalWriter) s cs f → ∃ ph', StateInv rd initial f ph' from
    aux (stateInv_init rd hinit) run
  intro s cs f ph inv r
  induction r generalizing ph with
  | nil => exact ⟨ph, inv⟩
  | cons st _ ih =>
    obtain ⟨ph', inv', _⟩ := stateInv_step inv st
    exact ih inv'

/-- Whole-source grid bridge: every finite S4 run of the fixed T01 launch from any
admissible host state refines the role-local `SlotProtocol.GridStep` path and keeps
the pending transfer queue empty. -/
theorem whole_source_grid_bridge (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    ∃ csGrid : Grid,
      Relation.ReflTransGen (GridStep (hostLaunch rd physicalWriter) rd) (initial, fun _ => ⟨0, 0⟩) (f.mem, csGrid) ∧
      f.pending = [] := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  exact ⟨gridOf ph, inv.gridPath, inv.pending⟩

/-- Every completed S4 run of the fixed T01 launch from an admissible host state ends at
the exact terminal physical signal table (`128` on slots 0–8, `126` on slots 9–31 on both PEs). -/
theorem complete_terminal_words (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f)
    (hcomp : Complete f) (d : Fin 2) (p : Fin slots) :
    (f.mem.cell (sig d p)).readAs .nat = some (Generations.terminalValue p.val) := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  have hallDone : ∀ q : CTA, ph q = .done := by
    intro q
    have hnone := hcomp.1 (ctaAgent q)
    rw [(inv.ctas q).2.1] at hnone
    cases h : ph q with
    | done => rfl
    | entry => rw [h] at hnone; cases hnone
    | iter j k => rw [h] at hnone; cases k <;> simp [expectedPC] at hnone
  obtain ⟨w, hread, hord⟩ := stateInv_represented hinit inv d p
  rw [gridOf_done ph hallDone d p] at hord
  have hw : w = Generations.terminalValue p.val := by
    unfold Ordered at hord
    unfold Generations.terminalValue inputItems slots
    have hmod : 2025 % 32 = 9 := by decide
    rw [hmod]
    by_cases hp9 : p.val < 9
    · simp only [hp9, ite_true] at hord ⊢
      rcases hord with ⟨_, _, heq⟩ | ⟨_, hbad, _⟩ <;> omega
    · simp only [hp9, ite_false] at hord ⊢
      rcases hord with ⟨_, _, heq⟩ | ⟨_, hbad, _⟩ <;> omega
  rw [← hw]
  exact hread

/-- Signed (K-T01.2, #149). Whole-source output correctness: every completed S4 run of the
fixed T01 launch from any admissible finite-input host state produces
`OutputMatches 2 initial f.mem` under either `EQ` or `GE`. -/
theorem complete_output_matches (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    (finiteInput : ∀ (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane),
      ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr d i k) = .real v)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f)
    (hcomp : Complete f) :
    OutputMatches 2 initial f.mem := by
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit run
  exact output_of_terminal_words (hostLaunch rd physicalWriter) rd initial f.mem (gridOf ph)
    hinit.2.2 finiteInput inv.gridPath (fun d p => complete_terminal_words rd hinit run hcomp d p)

theorem finiteInput_hostState (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane) :
    ∃ v : ℝ, hostState.cell (PayloadTrace.inputAddr d i k) = .real v := by
  fin_cases d
  · exact ⟨29, rfl⟩
  · exact ⟨11, rfl⟩

/-- Signed (K-T01.2, #149). Whole-source output correctness specialized to the pinned
two-rank `hostState`. -/
theorem host_complete_output_matches (rd : DL.WaitReading) {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial hostState) cs f)
    (hcomp : Complete f) :
    OutputMatches 2 hostState f.mem :=
  complete_output_matches rd hostInit_hostState finiteInput_hostState run hcomp

/-- Checked FP32 readback on every rank, item, and lane of `typedFixture` for every
completed S4 run of the fixed T01 host launch. -/
theorem host_complete_fp32_output (rd : DL.WaitReading) {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial hostState) cs f)
    (hcomp : Complete f) (r : Fin 2) (i : Fin inputItems) (k : Fin tileWidth) :
    Output.fp32At? f.mem ⟨.global r.val, "output", i.val * tileWidth + k.val⟩ =
      some (typedFixture.cell ⟨.global ((r.val + 2 - 1) % 2), "input", i.val * tileWidth + k.val⟩) := by
  have hmatch := host_complete_output_matches rd run hcomp
  fin_cases r
  · exact Output.recover_output hmatch (0 : Fin 2) i k 29 rfl
  · exact Output.recover_output hmatch (1 : Fin 2) i k 11 rfl

/-! ## Section 9: All-prefix progress (`CanCompleteFromEveryPrefix`) and committed witness -/

private def totalRemaining (ph : CTA → Phase) : Nat :=
  ∑ q : CTA, remaining q (ph q)

private theorem totalRemaining_step {ph ph' : CTA → Phase} {q : CTA}
    (hother : ∀ q' ≠ q, ph' q' = ph q')
    (hdec : remaining q (ph' q) + 1 = remaining q (ph q)) :
    totalRemaining ph' + 1 = totalRemaining ph := by
  unfold totalRemaining
  have h1 := Finset.add_sum_erase Finset.univ (fun x => remaining x (ph' x)) (Finset.mem_univ q)
  have h2 := Finset.add_sum_erase Finset.univ (fun x => remaining x (ph x)) (Finset.mem_univ q)
  dsimp only at h1 h2
  have hsum : ∑ x ∈ Finset.univ.erase q, remaining x (ph' x) = ∑ x ∈ Finset.univ.erase q, remaining x (ph x) := by
    apply Finset.sum_congr rfl
    intro x hx
    rw [hother x (Finset.ne_of_mem_erase hx)]
  rw [← h1, ← h2, hsum]
  omega

/-- Helper: build a single `step.fire` from a singleton waiting cursor. -/
private theorem mk_fire_step {rd initial s ph} (inv : StateInv rd initial s ph)
    (q : CTA) (e : Emission) (k : List (Option MemCell) → Cursor)
    (hpc : s.pc (ctaAgent q) = some (.waiting e [] k))
    (hact : e.actor = ctaAgent q)
    (hacc : e.event.AccessibleBy (hostLaunch rd physicalWriter).symm (ctaAgent q))
    {mem : DistState} {v : Option MemCell}
    (hfire : Fire (hostLaunch rd physicalWriter) s.toMachine e mem s.pending v) :
    ∃ t, step (hostLaunch rd physicalWriter) s (.agent (ctaAgent q)) t := by
  refine ⟨⟨⟨mem, s.history ++ [.issued (ctaAgent q) e], s.pending⟩,
    Function.update s.pc (ctaAgent q) (some (.ready (k [v])))⟩, ?_⟩
  apply step.fire hpc
  · intro x hx
    obtain rfl := List.mem_singleton.mp hx
    rw [hact]; rfl
  · apply FireGroup.cons (hact ▸ hacc)
    · intro _ p _ _; exact not_inFlight_of_noInitiate inv.noInit p
    · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> (rw [inv.pending] at hold; cases hold)
    · exact hfire
    · exact FireGroup.nil _

/-- Helper: build a `step.segment` for any pure/empty ready cursor. -/
private theorem mk_pure_segment_step {rd initial s ph} (inv : StateInv rd initial s ph)
    (q : CTA) (pc : Cursor) (hpc : s.pc (ctaAgent q) = some (.ready pc))
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    (evalState : BlockState) (code : List Stmt) (nextOpt : Option (SiteGroup × Cursor))
    (hprep : pc.prepare (launchArgs rd 2 q.1.val q.2.val) (s.mem.view (ctaAgent q)) = some ⟨⟨evalState, code⟩, nextOpt⟩)
    (hpure : code.all prologueStmt = Bool.true) :
    ∃ t, step (hostLaunch rd physicalWriter) s (.agent (ctaAgent q)) t := by
  obtain ⟨hrun, hreads, hwrites, _, _, _, _, _⟩ :=
    pure_segment_info rd q pc s.mem inv.numRanks hret hinv evalState code nextOpt hprep hpure
  refine ⟨_, step.segment hpc rfl rfl ?_ hrun⟩
  intro p hpMem
  rw [hreads, hwrites] at hpMem
  simp at hpMem

/-- Any CTA in a non-done, non-`waitWait` phase can immediately take an S4 step. -/
private theorem step_of_nonWait {rd initial s ph} (inv : StateInv rd initial s ph)
    (q : CTA) (hnd : ph q ≠ .done) (hnw : ∀ j, ph q ≠ .iter j .waitWait) :
    ∃ t, step (hostLaunch rd physicalWriter) s (.agent (ctaAgent q)) t := by
  let l := hostLaunch rd physicalWriter
  obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
  cases hph : ph q with
  | done => exact False.elim (hnd hph)
  | entry =>
    rw [hph] at hpcq
    obtain ⟨evalState, code, hprep, hpure, _, _⟩ := entry_prepare rd q s.mem (by simpa [PhaseRegs, hph] using hregq)
    exact mk_pure_segment_step inv q (body 2 q.1.val).start hpcq rfl rfl evalState code _ hprep hpure
  | iter j kind =>
    have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
    have hlive : LiveRegs q j (s.mem.view (ctaAgent q)) := by simpa [PhaseRegs, hph] using hregq
    rw [hph] at hpcq
    cases kind with
    | waitWait => exact False.elim (hnw j hph)
    | waitReady =>
      obtain ⟨mem', hrun, hacc, _, _, _, _, _, _⟩ := payload_prepare rd q hj s.mem inv.numRanks hlive
      exact ⟨_, step.segment hpcq rfl rfl (fun p hpMem => ⟨hacc p hpMem, not_inFlight_of_noInitiate inv.noInit p⟩) hrun⟩
    | arrWait =>
      have hcnt : s.toMachine.count? l.initialCount (.phase (ctaOf q) 0) = some j := by
        change some (Counter.value l.initialCount s.trace (.phase (ctaOf q) 0)) = some j
        rw [inv.phaseCounts q, hph]; simp [arrivalsOf, StepKind.ord]
      have hfire : Fire l s.toMachine (arrEv q) s.mem s.pending none :=
        Fire.bump (ctaAgent q) ⟨.phase (ctaOf q) 0, .add, 1, .atomic .cta .release⟩ j (fun _ => hcnt)
      have hacc : (arrEv q).event.AccessibleBy l.symm (ctaAgent q) := by
        simp [arrEv, Event.AccessibleBy, Event.accesses, Bump.accesses]
      exact mk_fire_step inv q (arrEv q) (fun _ => curArrReady q j) hpcq rfl hacc hfire
    | arrReady =>
      have hprep := arrReady_prepare rd q j (s.mem.view (ctaAgent q))
      exact mk_pure_segment_step inv q (curArrReady q j) hpcq rfl rfl _ [] _ hprep rfl
    | phaseWait =>
      have hcnt : s.toMachine.count? l.initialCount (.phase (ctaOf q) 0) = some (j + 1) := by
        change some (Counter.value l.initialCount s.trace (.phase (ctaOf q) 0)) = some (j + 1)
        rw [inv.phaseCounts q, hph]; simp [arrivalsOf, StepKind.ord]
      have hfire : Fire l s.toMachine (phaseWaitEv q (j + 1)) s.mem s.pending none :=
        Fire.wait (ctaAgent q) (.phase (ctaOf q) 0) .ge (j + 1) (.atomic .cta .acquire) (j + 1) hcnt le_rfl
      have hacc : (phaseWaitEv q (j + 1)).event.AccessibleBy l.symm (ctaAgent q) := by
        simp [phaseWaitEv, Event.AccessibleBy, Event.accesses]
      exact mk_fire_step inv q (phaseWaitEv q (j + 1)) (fun _ => curPhaseReady q j) hpcq rfl hacc hfire
    | phaseReady =>
      have hprep := phaseReady_prepare rd q j (s.mem.view (ctaAgent q))
      exact mk_pure_segment_step inv q (curPhaseReady q j) hpcq rfl rfl _ [] _ hprep rfl
    | shmemWait =>
      have hfire : Fire l s.toMachine (shmemEv q) s.mem s.pending none :=
        Fire.fence (ctaAgent q) (.shmem .release)
      have hacc : (shmemEv q).event.AccessibleBy l.symm (ctaAgent q) := by
        simp [shmemEv, Event.AccessibleBy, Event.accesses]
      exact mk_fire_step inv q (shmemEv q) (fun _ => curShmemReady q j) hpcq rfl hacc hfire
    | shmemReady =>
      have hprep := shmemReady_prepare rd q j (s.mem.view (ctaAgent q))
      exact mk_pure_segment_step inv q (curShmemReady q j) hpcq rfl rfl _ [] _ hprep rfl
    | sysWait =>
      have hfire : Fire l s.toMachine (sysEv q) s.mem s.pending none :=
        Fire.fence (ctaAgent q) .plain
      have hacc : (sysEv q).event.AccessibleBy l.symm (ctaAgent q) := by
        simp [sysEv, Event.AccessibleBy, Event.accesses]
      exact mk_fire_step inv q (sysEv q) (fun _ => curSysReady q j) hpcq rfl hacc hfire
    | sysReady =>
      obtain ⟨evalState, code, hprep, hpure, _, _⟩ := sysReady_prepare rd q hj (s.mem.view (ctaAgent q)) hlive
      exact mk_pure_segment_step inv q (curSysReady q j) hpcq rfl rfl evalState code _ hprep hpure
    | setWait =>
      have hfire : Fire l s.toMachine (setEv q j)
          (s.mem.putCell (sig (destRank q) (itemOf q j % slots))
            (.of .nat (if isProd q then 2 * (itemOf q j / slots) + 1 else 2 * (itemOf q j / slots) + 2)))
          s.pending none :=
        Fire.bump (ctaAgent q) _ 0 (fun h => by cases h)
      have hacc : (setEv q j).event.AccessibleBy l.symm (ctaAgent q) := by
        intro _ _ _ hmem
        simp only [setEv, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
        obtain ⟨_, rfl, _⟩ := hmem
        refine ⟨trivial, Or.inr ?_⟩
        change (launchArgs rd 2 0 0).symmetric "signal" = Bool.true
        cases rd <;> rfl'
      exact mk_fire_step inv q (setEv q j) (fun _ => curSetReady q j) hpcq rfl hacc hfire
    | setReady =>
      by_cases hnextIter : j + 1 < iterCount q
      · obtain ⟨evalState, code, hprep, hpure, _, _⟩ := setReady_prepare_next rd q hnextIter (s.mem.view (ctaAgent q)) hlive
        exact mk_pure_segment_step inv q (curSetReady q j) hpcq rfl rfl evalState code _ hprep hpure
      · have hlast : j + 1 = iterCount q := by omega
        have hprep := setReady_prepare_done rd q hlast (s.mem.view (ctaAgent q))
        exact mk_pure_segment_step inv q (curSetReady q j) hpcq rfl rfl _ [] none hprep rfl

/-- Predicate: turn `k < 2 * inputItems` on destination rank `d` has not yet passed its wait. -/
private def UnfinishedTurn (d : Fin 2) (ph : CTA → Phase) (k : Nat) : Prop :=
  k < 2 * inputItems ∧
  if k % 2 = 0 then
    (gridOf ph (d, (k / 2) % 32)).producer ≤ 3 * ((k / 2) / 32)
  else
    (gridOf ph (d, (k / 2) % 32)).consumer ≤ 3 * ((k / 2) / 32)

/-- When all unfinished CTAs are parked at `waitWait`, the least unfinished turn on a
destination rank with an active CTA has an exact matching physical signal word and fires
under both `EQ` and `GE`. -/
private theorem step_of_allWaiting {rd initial s ph} (hinit : HostInit initial)
    (inv : StateInv rd initial s ph) (q0 : CTA) (j0 : Nat) (hq0 : ph q0 = .iter j0 .waitWait)
    (hallWait : ∀ q : CTA, ph q = .done ∨ ∃ j, ph q = .iter j .waitWait) :
    ∃ c t, step (hostLaunch rd physicalWriter) s c t := by
  classical
  let l := hostLaunch rd physicalWriter
  let d := destRank q0
  have hj0 : j0 < iterCount q0 := by simpa [Phase.valid, hq0] using (inv.ctas q0).1
  have hi0 : itemOf q0 j0 < inputItems := itemOf_bound hj0
  have hex : ∃ k, UnfinishedTurn d ph k := by
    let pos0 : Fin slots := ⟨itemOf q0 j0 % slots, Nat.mod_lt _ (by decide)⟩
    by_cases hp0 : isProd q0 = Bool.true
    · refine ⟨2 * itemOf q0 j0, by omega, ?_⟩
      have hpc0 (h : pos0.val < slots) : prodCTA d ⟨pos0.val, h⟩ = q0 := prodCTA_of_cta hp0 j0
      have hlt : pos0.val < slots := pos0.isLt
      simp only [show (2 * itemOf q0 j0) % 2 = 0 by omega, ite_true, show 2 * itemOf q0 j0 / 2 = itemOf q0 j0 by omega]
      change (gridOf ph (d, pos0.val)).producer ≤ 3 * (itemOf q0 j0 / 32)
      simp only [gridOf, hlt, dite_true, hpc0, hq0, slotCursor]
      simp [pos0, slots]
    · have hhp0 : isProd q0 = Bool.false := by cases h : isProd q0 <;> simp_all
      refine ⟨2 * itemOf q0 j0 + 1, by omega, ?_⟩
      have hcc0 (h : pos0.val < slots) : consCTA d ⟨pos0.val, h⟩ = q0 := consCTA_of_cta hhp0 j0
      have hlt : pos0.val < slots := pos0.isLt
      simp only [show ¬ ((2 * itemOf q0 j0 + 1) % 2 = 0) by omega, ite_false, show (2 * itemOf q0 j0 + 1) / 2 = itemOf q0 j0 by omega]
      change (gridOf ph (d, pos0.val)).consumer ≤ 3 * (itemOf q0 j0 / 32)
      simp only [gridOf, hlt, dite_true, hcc0, hq0, slotCursor]
      simp [pos0, slots]
  let k := Nat.find hex
  have hk_spec : UnfinishedTurn d ph k := Nat.find_spec hex
  have hk_min : ∀ k' < k, ¬ UnfinishedTurn d ph k' := fun k' hlt => Nat.find_min hex hlt
  have hk_lt : k < 2 * inputItems := hk_spec.1
  let i := k / 2
  have hi_lt : i < inputItems := by unfold inputItems at hk_lt ⊢; omega
  let pos : Fin slots := ⟨i % 32, Nat.mod_lt _ (by decide)⟩
  let g := i / 32
  have hg_lt : g < if pos.val < 9 then 64 else 63 := by
    dsimp [g, pos]; unfold inputItems at hi_lt; split <;> omega
  have hmod3 (q' : CTA) (p' : Nat) : slotCursor q' (ph q') p' % 3 = 0 := by
    rcases hallWait q' with hdone | ⟨j', hww⟩
    · rw [hdone]; simp only [slotCursor]; split <;> omega
    · rw [hww]; simp only [slotCursor]; split <;> omega
  obtain ⟨w, hreadW, hordW⟩ := stateInv_represented hinit inv d pos
  by_cases heven : k % 2 = 0
  · let q := prodCTA d pos
    have hp : isProd q = Bool.true := prodCTA_isProd d pos
    have hdestq : destRank q = d := prodCTA_dest d pos
    have hcur_le : slotCursor q (ph q) pos.val ≤ 3 * g := by
      have h1 := hk_spec.2
      simp only [heven, ite_true] at h1
      simpa [gridOf, pos.isLt, q, pos, g, i] using h1
    have hnd : ph q ≠ .done := by
      intro hd; rw [hd] at hcur_le; simp only [slotCursor] at hcur_le; omega
    obtain ⟨j, hjw⟩ : ∃ j, ph q = .iter j .waitWait := by
      rcases hallWait q with hd | h; exact False.elim (hnd hd); exact h
    have hj_lt : j < iterCount q := by simpa [Phase.valid, hjw] using (inv.ctas q).1
    have hiq_lt : itemOf q j < inputItems := itemOf_bound hj_lt
    -- Show `itemOf q j = i`
    have hiq_eq : itemOf q j = i := by
      have hle_i : itemOf q j ≤ i := by
        by_contra hgt
        rw [hjw] at hcur_le
        simp only [slotCursor] at hcur_le
        dsimp only [g, pos] at hcur_le ⊢
        split at hcur_le
        · omega
        · split at hcur_le <;> omega
      have hge_i : i ≤ itemOf q j := by
        by_contra hlt
        have hk'_lt : 2 * itemOf q j < k := by omega
        apply hk_min (2 * itemOf q j) hk'_lt
        refine ⟨by omega, ?_⟩
        simp only [show (2 * itemOf q j) % 2 = 0 by omega, ite_true, show 2 * itemOf q j / 2 = itemOf q j by omega]
        let pos' : Fin slots := ⟨itemOf q j % 32, Nat.mod_lt _ (by decide)⟩
        have hpc' : prodCTA d pos' = q := by rw [← hdestq]; exact prodCTA_of_cta hp j
        change (gridOf ph (d, pos'.val)).producer ≤ 3 * (itemOf q j / 32)
        simp only [gridOf, pos'.isLt, dite_true, hpc', hjw, slotCursor, pos', ite_true]
        exact le_rfl
      omega
    -- Show physical signal word `w = 2 * g`
    have hw_eq : w = 2 * g := by
      have hprod_cur : (gridOf ph (d, pos.val)).producer = 3 * g := by
        simp [gridOf, pos.isLt, q, hjw, slotCursor, hiq_eq, pos, g]
      have hcons_mod : (gridOf ph (d, pos.val)).consumer % 3 = 0 := by
        simpa [gridOf, pos.isLt] using hmod3 (consCTA d pos) pos.val
      change Ordered (gridOf ph (d, pos.val)) w at hordW
      unfold Ordered at hordW
      have h3g : 3 * g / 3 = g := Nat.mul_div_right g (by decide)
      by_cases hg0 : g = 0
      · rw [hprod_cur, h3g, hg0] at hordW
        rcases hordW with ⟨_, h1, h2⟩ | ⟨_, h1, _⟩
        · rw [← h1] at h2; rw [hg0]; exact h2
        · omega
      · have hk'_lt : 2 * (i - 32) + 1 < k := by dsimp [g] at hg0; omega
        have hnotU := hk_min (2 * (i - 32) + 1) hk'_lt
        have hcons_gt : 3 * (g - 1) < (gridOf ph (d, pos.val)).consumer := by
          by_contra hle
          apply hnotU
          refine ⟨by omega, ?_⟩
          simp only [show ¬ ((2 * (i - 32) + 1) % 2 = 0) by omega, ite_false,
            show (2 * (i - 32) + 1) / 2 = i - 32 by omega,
            show (i - 32) % 32 = pos.val by dsimp [pos, g] at hg0 ⊢; omega,
            show (i - 32) / 32 = g - 1 by dsimp [g] at hg0 ⊢; omega]
          omega
        have hcg : g ≤ (gridOf ph (d, pos.val)).consumer / 3 := by omega
        rw [hprod_cur, h3g] at hordW
        rcases hordW with ⟨_, h1, h2⟩ | ⟨_, h1, _⟩
        · rw [← h1] at h2; exact h2
        · omega
    have hpcq : s.pc (ctaAgent q) = some (.waiting (waitEv rd q j) [] (fun _ => curWaitReady q j)) := by
      rw [(inv.ctas q).2.1, hjw]; rfl
    have hread_wait : s.toMachine.count? l.initialCount (.word (sig (destRank q) (itemOf q j % slots))) = some (2 * g) := by
      change (s.mem.cell (sig (destRank q) (itemOf q j % slots))).readAs .nat = some (2 * g)
      rw [hdestq, hiq_eq, ← hw_eq]
      exact hreadW
    have hfire : Fire l s.toMachine (waitEv rd q j) s.mem s.pending (some (.of .nat (2 * g))) := by
      simp only [waitEv, hp, ite_true, firstWait]
      exact Fire.wait (ctaAgent q) (.word (sig (destRank q) (itemOf q j % slots))) (waitCmp rd)
        (2 * (itemOf q j / slots)) (.atomic .sys .acquire) (2 * g) hread_wait
        (by rw [hiq_eq]; cases rd <;> simp [waitCmp, Cmp.holds, g, slots])
    have hacc : (waitEv rd q j).event.AccessibleBy l.symm (ctaAgent q) := by
      intro _ _ _ hmem
      simp only [waitEv, firstWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
      obtain ⟨_, rfl, _⟩ := hmem
      refine ⟨trivial, Or.inr ?_⟩
      change (launchArgs rd 2 0 0).symmetric "signal" = Bool.true
      cases rd <;> rfl'
    obtain ⟨t, hst⟩ := mk_fire_step inv q (waitEv rd q j) (fun _ => curWaitReady q j) hpcq rfl hacc hfire
    exact ⟨_, t, hst⟩
  · -- Odd turn: consumer on `d`
    let q := consCTA d pos
    have hhp : isProd q = Bool.false := consCTA_isProd d pos
    have hdestq : destRank q = d := consCTA_dest d pos
    have hcur_le : slotCursor q (ph q) pos.val ≤ 3 * g := by
      have h1 := hk_spec.2
      simp only [heven, ite_false] at h1
      simpa [gridOf, pos.isLt, q, pos, g, i] using h1
    have hnd : ph q ≠ .done := by
      intro hd; rw [hd] at hcur_le; simp only [slotCursor] at hcur_le; omega
    obtain ⟨j, hjw⟩ : ∃ j, ph q = .iter j .waitWait := by
      rcases hallWait q with hd | h; exact False.elim (hnd hd); exact h
    have hj_lt : j < iterCount q := by simpa [Phase.valid, hjw] using (inv.ctas q).1
    have hiq_lt : itemOf q j < inputItems := itemOf_bound hj_lt
    have hiq_eq : itemOf q j = i := by
      have hle_i : itemOf q j ≤ i := by
        by_contra hgt
        rw [hjw] at hcur_le
        simp only [slotCursor] at hcur_le
        dsimp only [g, pos] at hcur_le ⊢
        split at hcur_le
        · omega
        · split at hcur_le <;> omega
      have hge_i : i ≤ itemOf q j := by
        by_contra hlt
        have hk'_lt : 2 * itemOf q j + 1 < k := by omega
        apply hk_min (2 * itemOf q j + 1) hk'_lt
        refine ⟨by omega, ?_⟩
        simp only [show ¬ ((2 * itemOf q j + 1) % 2 = 0) by omega, ite_false,
          show (2 * itemOf q j + 1) / 2 = itemOf q j by omega]
        let pos' : Fin slots := ⟨itemOf q j % 32, Nat.mod_lt _ (by decide)⟩
        have hcc' : consCTA d pos' = q := by rw [← hdestq]; exact consCTA_of_cta hhp j
        change (gridOf ph (d, pos'.val)).consumer ≤ 3 * (itemOf q j / 32)
        simp only [gridOf, pos'.isLt, dite_true, hcc', hjw, slotCursor, pos', ite_true]
        exact le_rfl
      omega
    have hw_eq : w = 2 * g + 1 := by
      have hcons_cur : (gridOf ph (d, pos.val)).consumer = 3 * g := by
        simp [gridOf, pos.isLt, q, hjw, slotCursor, hiq_eq, pos, g]
      have hprod_mod : (gridOf ph (d, pos.val)).producer % 3 = 0 := by
        simpa [gridOf, pos.isLt] using hmod3 (prodCTA d pos) pos.val
      have hk'_lt : 2 * i < k := by omega
      have hnotU := hk_min (2 * i) hk'_lt
      have hprod_gt : 3 * g < (gridOf ph (d, pos.val)).producer := by
        by_contra hle
        apply hnotU
        refine ⟨by omega, ?_⟩
        simp only [show (2 * i) % 2 = 0 by omega, ite_true, show 2 * i / 2 = i by omega]
        exact Nat.le_of_not_lt hle
      have h3g : 3 * g / 3 = g := Nat.mul_div_right g (by decide)
      have hpg : g + 1 ≤ (gridOf ph (d, pos.val)).producer / 3 := by omega
      change Ordered (gridOf ph (d, pos.val)) w at hordW
      unfold Ordered at hordW
      rw [hcons_cur, h3g] at hordW
      rcases hordW with ⟨_, h1, _⟩ | ⟨_, _, h2⟩
      · omega
      · exact h2
    have hpcq : s.pc (ctaAgent q) = some (.waiting (waitEv rd q j) [] (fun _ => curWaitReady q j)) := by
      rw [(inv.ctas q).2.1, hjw]; rfl
    have hread_wait : s.toMachine.count? l.initialCount (.word (sig (destRank q) (itemOf q j % slots))) = some (2 * g + 1) := by
      change (s.mem.cell (sig (destRank q) (itemOf q j % slots))).readAs .nat = some (2 * g + 1)
      rw [hdestq, hiq_eq, ← hw_eq]
      exact hreadW
    have hfire : Fire l s.toMachine (waitEv rd q j) s.mem s.pending (some (.of .nat (2 * g + 1))) := by
      simp only [waitEv, hhp, Bool.false_eq_true, ite_false, firstWait]
      exact Fire.wait (ctaAgent q) (.word (sig (destRank q) (itemOf q j % slots))) (waitCmp rd)
        (2 * (itemOf q j / slots) + 1) (.atomic .sys .acquire) (2 * g + 1) hread_wait
        (by rw [hiq_eq]; cases rd <;> simp [waitCmp, Cmp.holds, g, slots])
    have hacc : (waitEv rd q j).event.AccessibleBy l.symm (ctaAgent q) := by
      intro _ _ _ hmem
      simp only [waitEv, firstWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
      obtain ⟨_, rfl, _⟩ := hmem
      refine ⟨trivial, Or.inr ?_⟩
      change (launchArgs rd 2 0 0).symmetric "signal" = Bool.true
      cases rd <;> rfl'
    obtain ⟨t, hst⟩ := mk_fire_step inv q (waitEv rd q j) (fun _ => curWaitReady q j) hpcq rfl hacc hfire
    exact ⟨_, t, hst⟩

/-- From any state satisfying `StateInv`, a finite S4 continuation reaches `Complete`. -/
private theorem complete_from_stateInv {rd initial} (hinit : HostInit initial) :
    ∀ n (s : Config Cursor) (ph : CTA → Phase),
      StateInv rd initial s ph → totalRemaining ph = n →
      ∃ rest t, Run (hostLaunch rd physicalWriter) s rest t ∧ Complete t := by
  intro n
  induction n with
  | zero =>
    intro s ph inv hzero
    have hallDone : ∀ q : CTA, ph q = .done := by
      intro q
      have hrem0 : remaining q (ph q) = 0 := by
        have hle : remaining q (ph q) ≤ ∑ x : CTA, remaining x (ph x) :=
          Finset.single_le_sum (f := fun x : CTA => remaining x (ph x)) (fun x _ => Nat.zero_le _) (Finset.mem_univ q)
        have hzero' : ∑ x : CTA, remaining x (ph x) = 0 := hzero
        omega
      cases h : ph q with
      | done => rfl
      | entry => rw [h] at hrem0; simp [remaining] at hrem0
      | iter j k => rw [h] at hrem0; simp [remaining] at hrem0; cases k <;> simp [StepKind.ord] at hrem0
    refine ⟨[], s, .nil s, ?_, ?_⟩
    · intro a
      by_cases hex : ∃ q : CTA, ctaAgent q = a
      · obtain ⟨q, rfl⟩ := hex
        rw [(inv.ctas q).2.1, hallDone q]; rfl
      · exact inv.outsideNone a (fun q h => hex ⟨q, h⟩)
    · intro o ho; rw [inv.pending] at ho; cases ho
  | succ n ih =>
    intro s ph inv hn
    have hexAct : ∃ q : CTA, ph q ≠ .done := by
      by_contra hall
      push Not at hall
      have h0 : totalRemaining ph = 0 := by
        unfold totalRemaining
        apply Finset.sum_eq_zero
        intro q _; rw [hall q]; rfl
      omega
    have hstep : ∃ c s', step (hostLaunch rd physicalWriter) s c s' := by
      by_cases hnonW : ∃ q : CTA, ph q ≠ .done ∧ ∀ j, ph q ≠ .iter j .waitWait
      · obtain ⟨q, hnd, hnw⟩ := hnonW
        obtain ⟨t, hst⟩ := step_of_nonWait inv q hnd hnw
        exact ⟨.agent (ctaAgent q), t, hst⟩
      · push Not at hnonW
        obtain ⟨q0, hnd0⟩ := hexAct
        obtain ⟨j0, hj0⟩ := hnonW q0 hnd0
        have hallW : ∀ q : CTA, ph q = .done ∨ ∃ j, ph q = .iter j .waitWait := fun q =>
          if hd : ph q = .done then Or.inl hd else Or.inr (hnonW q hd)
        exact step_of_allWaiting hinit inv q0 j0 hj0 hallW
    obtain ⟨c, s', hst⟩ := hstep
    obtain ⟨ph', inv', q, hother, hdec⟩ := stateInv_step inv hst
    have hrem' : totalRemaining ph' = n := by
      have htot := totalRemaining_step hother hdec
      omega
    obtain ⟨rest, t, hrun, hcomp⟩ := ih s' ph' inv' hrem'
    exact ⟨c :: rest, t, .cons hst hrun, hcomp⟩

/-- Signed (K-T01.2, #149): T01 all-prefix progress. From every reachable prefix of
`hostLaunch rd physicalWriter` started at any admissible host state, a finite S4 continuation
reaches `Complete`. -/
theorem canComplete_of_hostInit (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    CanCompleteFromEveryPrefix (hostLaunch rd physicalWriter) initial := by
  intro pre s hpre
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit hpre
  exact complete_from_stateInv hinit (totalRemaining ph) s ph inv rfl

/-- Roster-level obligations discharged from `canComplete_of_hostInit` via `canComplete_iff_roster`. -/
theorem canRetireCTA_of_hostInit (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    (q : CTA) : CanRetireCTA rd initial q :=
  ((canComplete_iff_roster rd initial).mp (canComplete_of_hostInit rd hinit)).1 q

theorem canDrainAfterRoster_of_hostInit (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    CanDrainAfterRoster rd initial :=
  ((canComplete_iff_roster rd initial).mp (canComplete_of_hostInit rd hinit)).2

/-- All-prefix progress (the signed `CanCompleteFromEveryPrefix`) specialized to the pinned
two-rank `hostState`; a corollary of the signed `canComplete_of_hostInit`, not a signed row. -/
theorem host_canComplete (rd : DL.WaitReading) :
    CanCompleteFromEveryPrefix (hostLaunch rd physicalWriter) hostState :=
  canComplete_of_hostInit rd hostInit_hostState

/-- Committed non-trivial whole-source witness: on the full 2,025-item host input,
`hostLaunch rd physicalWriter` has a finite S4 run reaching `Complete`, ending at the exact
terminal signal table, satisfying `OutputMatches 2 hostState f.mem`, and yielding a
`SourceExit` instance for every one of the 40 CTAs. -/
theorem host_completes (rd : DL.WaitReading) :
    ∃ cs f,
      Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial hostState) cs f ∧
      Complete f ∧
      (∀ (d : Fin 2) (p : Fin slots), (f.mem.cell (sig d p)).readAs .nat = some (Generations.terminalValue p.val)) ∧
      OutputMatches 2 hostState f.mem ∧
      (∀ q : CTA, SourceExit rd hostState q cs f) := by
  obtain ⟨cs, f, hrun, hcomp⟩ := host_canComplete rd [] _ (.nil _)
  exact ⟨cs, f, hrun, hcomp,
    fun d p => complete_terminal_words rd hostInit_hostState hrun hcomp d p,
    host_complete_output_matches rd hrun hcomp,
    fun q => complete_source_exits rd hrun hcomp q⟩

#print_trust_assumptions whole_source_grid_bridge
#axiomsClean whole_source_grid_bridge
#print_trust_assumptions complete_terminal_words
#axiomsClean complete_terminal_words
#print_trust_assumptions complete_output_matches
#axiomsClean complete_output_matches
#print_trust_assumptions host_complete_output_matches
#axiomsClean host_complete_output_matches
#print_trust_assumptions host_complete_fp32_output
#axiomsClean host_complete_fp32_output
#print_trust_assumptions canComplete_of_hostInit
#axiomsClean canComplete_of_hostInit
#print_trust_assumptions host_canComplete
#axiomsClean host_canComplete
#print_trust_assumptions host_completes
#axiomsClean host_completes

end VeriTile.Bench.T01.Fixed.WholeBridge

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.WholeBridge.complete_output_matches ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch, VeriTile.Bench.T01.Fixed.OutputMatches,
   VeriTile.Bench.T01.Fixed.PayloadTrace.Item, VeriTile.Bench.T01.Fixed.PayloadTrace.Lane,
   VeriTile.Bench.T01.Fixed.PayloadTrace.inputAddr, VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.real]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.WholeBridge.host_complete_output_matches ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch, VeriTile.Bench.T01.Fixed.Execution.hostState,
   VeriTile.Bench.T01.Fixed.OutputMatches, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Frontend.TritonDist.DL.WaitReading, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Run, VeriTile.Dist.Schedule]

#stmtSurfaceSubset VeriTile.Bench.T01.Fixed.WholeBridge.canComplete_of_hostInit ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter,
   VeriTile.Bench.T01.Fixed.Execution.hostLaunch, VeriTile.Bench.T01.Fixed.WholeBridge.HostInit,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.DistState,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Frontend.TritonDist.DL.WaitReading]
