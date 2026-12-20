import bench.dist.tutorials.T05.Proofs.ActiveBarrier
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import Mathlib.Data.List.Perm.Subperm

/-! #1036 ([K-T05.4]): K11 (`barrier_all_intra_node_atomic_cas_block`, CO:154)
correctness theorem over the source-cursor launch in the T05 call shape:
one round from zeroed flags, one CTA of four warps (128 threads) per rank,
arbitrary rank count `n ≤ 128`.

Every lane `(r, t)` (`r : Fin n`, `t : Fin 128`) receives its rank's pre-K11
host-stream release, steps the actual quoted `barrierAt "flag" r r n` source
cursor through `agentProgramLocal (sourceArgs n r t)` (four source-cursor
groups on active lanes `t < n`, two CTA-barrier groups on inactive lanes
`n ≤ t < 128`), and then emits its per-lane post-K11 stream marker.

Proved over `k11BarrierLaunch n w`:
- Unconditional `SoundLaunch` (all seven fields, including M2 128-thread
  CTA phase-counter rosters).
- Data-race freedom (`DRF`) on every reachable prefix.
- No fault (`¬ Fault`) on every reachable prefix, hence `Safe`.
- Completion (`Completes`) via an explicit multi-wave schedule.
- Happens-before (`HB`) from every rank's pre-K11 event to every rank's
  post-K11 event on every lane (active and inactive) and every cell `p`.
- Every flag back at `0` on every complete run (`ImplementsAll`).
-/

namespace VeriTile.Bench.T05.BarrierSpec
open Lean Meta Elab Tactic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05 VeriTile.Bench.T05.RankedBarrier
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open scoped VeriTile.Dist.Frontend.TritonDist
open private laneArgs from bench.dist.tutorials.T05.Client
open private prepareLocal blockAgree_empty_of_sameLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private scalarAddr evalAddr from VeriTile.Dist.Frontend.TritonDist.LanguageExtra
open private CallSite.checkedReading CallSite.operandType operandName lowerDL scalarAddress
  operandAddress operandNat operandValue readOperand pointerAddr scalarNat pointerResult lowerExtra
  visitWork visitNode visitNodes visitSite lowerSite scalarResult writeCode Prefix.run
  stepPrefixCode stepPrefixStmt noAtomicStmt from VeriTile.Dist.Frontend.TritonDist.Segments
open private bumpMem from VeriTile.Dist.Exec

/-! ## 1. Pure-assign and read-free invariants for `barrierAt` -/

private def opReadFreeBool : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .negInf | .programId _ | .numPrograms _ | .ref _ _ _ | .arange _
  | .ptrBase _ | .makeBlockPtr _ _ _ _ _ _ => Bool.true
  | .broadcast e _ | .full _ e | .withPrecision _ _ e | .castFloat _ _ e
  | .castNatToInt e | .castIntToNat e | .castRealToInt8 e | .boolNot e
  | .natToReal e | .intToReal e => opReadFreeBool e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b | .floorDiv _ _ a b
  | .mod _ _ a b | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b
  | .ge _ _ a b | .ne _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .ptrAdd _ a b | .ptrSub _ a b
  | .natRequire a b | .intRequire a b => opReadFreeBool a && opReadFreeBool b
  | .where c a b | .ite c a b => opReadFreeBool c && opReadFreeBool a && opReadFreeBool b
  | .philox4x32 _ _ _ _ _ _ _ _ | .uniform32 _ | .rand _ _ _ | .randTensor _ _ _
  | .negFloat _ _ | .absFloat _ _ | .floatToInt _ _ _ _ | .floatToNat _ _ _ _
  | .decodeFloat8E5 _ _ | .divRN _ _ _ | .bitAnd _ _ _ | .bitOr _ _ _ | .bitXor _ _ _
  | .shiftLeft _ _ _ | .shiftRight _ _ _ | .exp _ | .libdeviceExp _ | .libdeviceLog _
  | .libdeviceExpm1 _ | .libdeviceTanh _ | .libdeviceLog1p _ | .exp2 _ | .log _ | .log2 _
  | .sigmoid _ | .sqrt _ | .sqrtRN _ | .rsqrt _ | .libdeviceRsqrt _ | .tanh _ | .sin _ | .cos _
  | .tan _ | .atan _ | .cosh _ | .sinh _ | .erf _ | .minPosInf _ | .max2 _ _ _
  | .maximumFloat _ _ _ _ | .minimumFloat _ _ _ _ | .pow _ _ _ | .libdevicePowi _ _ _
  | .reduceMin _ _ _ | .reduceMax _ _ _ | .reduceMaxNat _ _ _ | .reduceMaxInt _ _ _
  | .reduceSum _ _ _ | .reduceSumInt _ _ _ | .reduceSumBool _ _ _ | .reduceSumTyped _ _ _ _
  | .reduceMaxTyped _ _ _ _ | .scan _ _ _ _ | .argMax _ _ | .argMaxInt _ _
  | .argMaxTyped _ _ _ _ | .indexedMaxValue _ _ _ | .argMin _ _ | .sort _ _
  | .dot _ _ _ | .dotAcc _ _ _ _ _ _ _ | .dotTyped _ _ _ _ _ _ | .dotInt _ _ _
  | .transpose _ | .reshape _ _ | .remap _ _ _ | .join _ _ | .split _ _ | .expandDim _ _
  | .makeBlockPtrDyn _ _ _ _ _ _ | .makeBlockPtrDynOffsets _ _ _ _ _ _
  | .makeBlockPtrDynMetadata _ _ _ _ _ _ | .advanceBlockPtr _ _
  | .advanceBlockPtrDyn _ _ | .load _ _ _ _ => Bool.false

private theorem opReads_empty_of_bool :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
      opReadFreeBool e = Bool.true → ∀ s, opReads e s = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _ | _, _, .negInf, _, _
  | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _ | _, _, .ref _ _ _, _, _
  | _, _, .arange _, _, _ | _, _, .ptrBase _, _, _ | _, _, .makeBlockPtr _ _ _ _ _ _, _, _ => by
    simp only [opReads]
  | _, _, .broadcast x _, h, s | _, _, .full _ x, h, s | _, _, .withPrecision _ _ x, h, s
  | _, _, .castFloat _ _ x, h, s | _, _, .castNatToInt x, h, s | _, _, .castIntToNat x, h, s
  | _, _, .castRealToInt8 x, h, s | _, _, .boolNot x, h, s | _, _, .natToReal x, h, s
  | _, _, .intToReal x, h, s => by
    simp only [opReads]
    exact opReads_empty_of_bool x h s
  | _, _, .add _ _ a b, h, s | _, _, .sub _ _ a b, h, s | _, _, .mul _ _ a b, h, s
  | _, _, .div _ _ a b, h, s | _, _, .floorDiv _ _ a b, h, s | _, _, .mod _ _ a b, h, s
  | _, _, .lt _ _ a b, h, s | _, _, .le _ _ a b, h, s | _, _, .eq _ _ a b, h, s
  | _, _, .gt _ _ a b, h, s | _, _, .ge _ _ a b, h, s | _, _, .ne _ _ a b, h, s
  | _, _, .boolAnd _ a b, h, s | _, _, .boolOr _ a b, h, s
  | _, _, .ptrAdd _ a b, h, s | _, _, .ptrSub _ a b, h, s
  | _, _, .natRequire a b, h, s | _, _, .intRequire a b, h, s => by
    have ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
    simp only [opReads, opReads_empty_of_bool a ha s, opReads_empty_of_bool b hb s, Set.union_empty]
  | _, _, .where c a b, h, s | _, _, .ite c a b, h, s => by
    have ⟨hca, hb⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, ha⟩ := Bool.and_eq_true_iff.mp hca
    simp only [opReads, opReads_empty_of_bool c hc s, opReads_empty_of_bool a ha s,
      opReads_empty_of_bool b hb s, Set.union_empty]
  | _, _, .philox4x32 _ _ _ _ _ _ _ _, h, _ | _, _, .uniform32 _, h, _
  | _, _, .rand _ _ _, h, _ | _, _, .randTensor _ _ _, h, _
  | _, _, .negFloat _ _, h, _ | _, _, .absFloat _ _, h, _
  | _, _, .floatToInt _ _ _ _, h, _ | _, _, .floatToNat _ _ _ _, h, _
  | _, _, .decodeFloat8E5 _ _, h, _ | _, _, .divRN _ _ _, h, _
  | _, _, .bitAnd _ _ _, h, _ | _, _, .bitOr _ _ _, h, _ | _, _, .bitXor _ _ _, h, _
  | _, _, .shiftLeft _ _ _, h, _ | _, _, .shiftRight _ _ _, h, _
  | _, _, .exp _, h, _ | _, _, .libdeviceExp _, h, _ | _, _, .libdeviceLog _, h, _
  | _, _, .libdeviceExpm1 _, h, _ | _, _, .libdeviceTanh _, h, _ | _, _, .libdeviceLog1p _, h, _
  | _, _, .exp2 _, h, _ | _, _, .log _, h, _ | _, _, .log2 _, h, _
  | _, _, .sigmoid _, h, _ | _, _, .sqrt _, h, _ | _, _, .sqrtRN _, h, _ | _, _, .rsqrt _, h, _
  | _, _, .libdeviceRsqrt _, h, _ | _, _, .tanh _, h, _ | _, _, .sin _, h, _
  | _, _, .cos _, h, _ | _, _, .tan _, h, _ | _, _, .atan _, h, _
  | _, _, .cosh _, h, _ | _, _, .sinh _, h, _ | _, _, .erf _, h, _
  | _, _, .minPosInf _, h, _ | _, _, .max2 _ _ _, h, _
  | _, _, .maximumFloat _ _ _ _, h, _ | _, _, .minimumFloat _ _ _ _, h, _
  | _, _, .pow _ _ _, h, _ | _, _, .libdevicePowi _ _ _, h, _
  | _, _, .reduceMin _ _ _, h, _ | _, _, .reduceMax _ _ _, h, _
  | _, _, .reduceMaxNat _ _ _, h, _ | _, _, .reduceMaxInt _ _ _, h, _
  | _, _, .reduceSum _ _ _, h, _ | _, _, .reduceSumInt _ _ _, h, _ | _, _, .reduceSumBool _ _ _, h, _
  | _, _, .reduceSumTyped _ _ _ _, h, _ | _, _, .reduceMaxTyped _ _ _ _, h, _
  | _, _, .scan _ _ _ _, h, _ | _, _, .argMax _ _, h, _ | _, _, .argMaxInt _ _, h, _
  | _, _, .argMaxTyped _ _ _ _, h, _ | _, _, .indexedMaxValue _ _ _, h, _
  | _, _, .argMin _ _, h, _ | _, _, .sort _ _, h, _
  | _, _, .dot _ _ _, h, _ | _, _, .dotAcc _ _ _ _ _ _ _, h, _
  | _, _, .dotTyped _ _ _ _ _ _, h, _ | _, _, .dotInt _ _ _, h, _
  | _, _, .transpose _, h, _ | _, _, .reshape _ _, h, _ | _, _, .remap _ _ _, h, _
  | _, _, .join _ _, h, _ | _, _, .split _ _, h, _ | _, _, .expandDim _ _, h, _
  | _, _, .makeBlockPtrDyn _ _ _ _ _ _, h, _ | _, _, .makeBlockPtrDynOffsets _ _ _ _ _ _, h, _
  | _, _, .makeBlockPtrDynMetadata _ _ _ _ _ _, h, _ | _, _, .advanceBlockPtr _ _, h, _
  | _, _, .advanceBlockPtrDyn _ _, h, _ | _, _, .load _ _ _ _, h, _ => nomatch h

private def stmtPureBool : Stmt → Bool
  | .assign _ _ _ e => opReadFreeBool e
  | _ => Bool.false

private def stmtWriteFreeBool : Stmt → Bool
  | .assign _ _ _ _ => Bool.true
  | _ => Bool.false

private theorem stmtPure_of_bool {st : Stmt} (h : stmtPureBool st = Bool.true) :
    ∀ s, (stmtFoot st s).1 = ∅ := by
  cases st with
  | assign _ _ _ e => intro s; simp only [stmtFoot, opReads_empty_of_bool e h s]
  | _ => cases h

private theorem stmtsFoot_writes_empty_of_bool {code : List Stmt}
    (h : code.all stmtWriteFreeBool = Bool.true) (s : BlockState) :
    (stmtsFoot code s).2 = ∅ := by
  induction code generalizing s with
  | nil => simp [stmtsFoot]
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    unfold stmtsFoot
    cases st with
    | assign _ _ _ e =>
      cases stepStmt (.assign _ _ _ e) s with
      | none => simp [stmtFoot, Foot.seq]
      | some s' =>
        dsimp only
        rw [Foot.seq, stmtFoot, ih h.2 s']
        simp
    | _ => cases h.1

private theorem ofStmts_writes_empty_of_bool (a : Agent) {code : List Stmt}
    (h : code.all stmtWriteFreeBool = Bool.true) (σ : DistState) :
    (Segment.ofStmts a code).writes σ = ∅ := by
  ext p
  simp [Segment.ofStmts, stmtsFoot_writes_empty_of_bool h]

private def callReadFreeBool : Call → Bool
  | .dl _ | .simtParam _ | .extra .barrier | .extra (.compareExchangeSpin ..) => Bool.true
  | _ => Bool.false

private theorem callReadFree_of_bool {c : Call} (h : callReadFreeBool c = Bool.true) :
    c.ReadFree := by
  cases c with
  | dl _ | simtParam _ => trivial
  | extra ec =>
    cases ec with
    | barrier | compareExchangeSpin _ _ _ _ => trivial
    | _ => cases h
  | _ => cases h

mutual
private def nodeReadFreeBool : Node → Bool
  | .code stmts => stmts.all stmtPureBool
  | .site s => callReadFreeBool s.call
  | .loop _ _ body => nodesReadFreeBool body
  | .branch _ yes no => nodesReadFreeBool yes && nodesReadFreeBool no
  | .atomic .. => Bool.false

private def nodesReadFreeBool : List Node → Bool
  | [] => Bool.true
  | n :: rest => nodeReadFreeBool n && nodesReadFreeBool rest
end

mutual
private theorem nodeReadFree_of_bool {n : Node} (h : nodeReadFreeBool n = Bool.true) :
    n.ReadFree := by
  cases n with
  | code stmts => exact fun st hm => stmtPure_of_bool (List.all_eq_true.mp h st hm)
  | site s => exact callReadFree_of_bool h
  | loop _ _ body => exact nodesReadFree_of_bool h
  | branch _ yes no =>
    simp only [nodeReadFreeBool, Bool.and_eq_true] at h
    exact ⟨nodesReadFree_of_bool h.1, nodesReadFree_of_bool h.2⟩
  | atomic _ _ _ _ _ _ => cases h

private theorem nodesReadFree_of_bool {ns : List Node} (h : nodesReadFreeBool ns = Bool.true) :
    Nodes.ReadFree ns := by
  cases ns with
  | nil => trivial
  | cons n rest =>
    simp only [nodesReadFreeBool, Bool.and_eq_true] at h
    exact ⟨nodeReadFree_of_bool h.1, nodesReadFree_of_bool h.2⟩
end

theorem barrierAt_readFree (r n : Nat) : Nodes.ReadFree (barrierAt "flag" r r n).nodes :=
  nodesReadFree_of_bool (by rfl)

theorem barrierAt_atomicCasModes (r n : Nat) :
    Nodes.atomicCasModes (barrierAt "flag" r r n).nodes = Bool.true := by
  rfl

theorem sourceArgs_byteRangeRespects (n r t : Nat) :
    (sourceArgs n r t).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ (fun _ _ _ => none) (fun _ => rfl) ∅

/-! ## 2. Source-cursor K11 launch (`k11BarrierLaunch n w`) -/

abbrev BarrierGroup := Emission × List Emission

/-- Per-rank host-stream pre-K11 agent (`Agent.cta ⟨r, [1]⟩`, matching T05). -/
abbrev preAgent (r : Nat) : Agent := Stream.host r

/-- Per-lane K11 CTA thread agent (128 lanes = 4 warps on CTA `⟨r, [0]⟩`). -/
abbrev laneAgent (r t : Nat) : Agent := Stream.lane r t

/-- Pre-K11 release on rank `r`'s host stream. -/
def preEmission (r : Nat) : Emission :=
  give (preAgent r) (Stream.streamCounter r Bool.false) .gpu

/-- Stream-entry acquire on lane `(r, t)` before entering K11. -/
def entryEmission (r t : Nat) : Emission :=
  take (laneAgent r t) (Stream.streamCounter r Bool.false) .gpu 1

/-- Post-K11 per-lane completion marker emitted after K11 returns. -/
def postEmission (r t : Nat) : Emission :=
  give (laneAgent r t) (Stream.streamCounter r Bool.true) .gpu

/-- Cursors reachable from `(barrierAt "flag" r r n).start` under `agentProgramLocal`. -/
inductive K11CursorReachable (n r t : Nat) : Cursor → Prop where
  | start : K11CursorReachable n r t (barrierAt "flag" r r n).start
  | step {pc σ h tl k vs} :
      K11CursorReachable n r t pc →
      (agentProgramLocal (sourceArgs n r t)).next pc σ = .emitGroup h tl k →
      vs.length = tl.length + 1 →
      K11CursorReachable n r t (k vs)

theorem K11CursorReachable.validWork {n r t : Nat} {pc : Cursor}
    (hreach : K11CursorReachable n r t pc) : pc.ValidWork (sourceArgs n r t).agent := by
  induction hreach with
  | start => exact Body.start_validWork _ (barrierAt_atomicCasModes r n)
  | step _ hnext _ ih => exact (agentProgramLocal_next_validGroup ih hnext).2.2 _

theorem K11CursorReachable.readFree {n r t : Nat} {pc : Cursor}
    (hreach : K11CursorReachable n r t pc) : pc.ReadFree := by
  induction hreach with
  | start => exact Body.start_readFree (barrierAt_readFree r n)
  | step _ hnext _ ih => exact agentProgramLocal_next_readFree ih hnext _

/-- Program state of `k11BarrierLaunch n w`. -/
inductive K11BarrierState (n : Nat) where
  | pre (r : Fin n)
  | laneEntry (r : Fin n) (t : Fin 128)
  | laneCursor (r : Fin n) (t : Fin 128) (pc : Cursor) (reach : K11CursorReachable n r.val t.val pc)
  | done (a : Agent)

private def noopSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

private theorem noopSeg_footprintSound (a : Agent) : (noopSeg a).FootprintSound where
  frame _ _ h := by cases h; intro _ _; rfl
  confined _ _ h := by
    cases h
    exact ⟨⟨_, (DistState.setView_view _ _).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ _ _ h :=
    ⟨rfl, rfl, fun _ hs => by cases hs; exact ⟨_, rfl, ⟨fun _ hp => False.elim hp, h⟩⟩⟩

private noncomputable def k11BarrierProgram (n : Nat) (a : Agent) :
    AgentProgram (K11BarrierState n) :=
  match a with
  | .cta ⟨r, pid⟩ =>
    if h : r < n ∧ pid = [1] then
      { segment := fun _ => noopSeg (.cta ⟨r, pid⟩)
        next := fun st _ => match st with
          | .pre r' =>
            if r'.val = r then
              .emitGroup (preEmission r) [] (fun _ => .done (.cta ⟨r, pid⟩))
            else .finish
          | _ => .finish }
    else
      { segment := fun _ => { agent := .cta ⟨r, pid⟩, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | .thread ⟨r, pid⟩ 0 t =>
    if h : r < n ∧ pid = [0] ∧ t < 128 then
      { segment := fun st => match st with
          | .laneCursor r' t' pc _ =>
            if r'.val = r ∧ t'.val = t then
              (agentProgramLocal (sourceArgs n r t)).segment pc
            else noopSeg (.thread ⟨r, pid⟩ 0 t)
          | _ => noopSeg (.thread ⟨r, pid⟩ 0 t)
        next := fun st σ => match st with
          | .laneEntry r' t' =>
            if r'.val = r ∧ t'.val = t then
              .emitGroup (entryEmission r t) []
                (fun _ => .laneCursor ⟨r, h.1⟩ ⟨t, h.2.2⟩ (barrierAt "flag" r r n).start .start)
            else .finish
          | .laneCursor r' t' pc hreach =>
            if heq : r'.val = r ∧ t'.val = t then
              have hreach' : K11CursorReachable n r t pc := by
                rw [← heq.1, ← heq.2]; exact hreach
              match hn : (agentProgramLocal (sourceArgs n r t)).next pc σ with
              | .emitGroup hd tl k =>
                .emitGroup hd tl fun vs =>
                  if hlen : vs.length = tl.length + 1 then
                    .laneCursor ⟨r, h.1⟩ ⟨t, h.2.2⟩ (k vs) (.step hreach' hn hlen)
                  else .done (.thread ⟨r, pid⟩ 0 t)
              | .finish =>
                .emitGroup (postEmission r t) [] (fun _ => .done (.thread ⟨r, pid⟩ 0 t))
            else .finish
          | _ => .finish }
    else
      { segment := fun _ => { agent := .thread ⟨r, pid⟩ 0 t, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | other =>
    { segment := fun _ => { agent := other, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }

/-- The 128-thread (4-warp) K11 CTA roster on rank `r`, matching `checkedRoster n r`. -/
def k11CtaRoster (r : Nat) : List Agent :=
  (List.range 128).map (laneAgent r)

theorem k11CtaRoster_eq_checkedRoster (n : Nat) (r : Fin n) :
    ((barrierAt "flag" r r n).checkedThreadArgs
        { sourceArgs n r 0 with agent := .cta ⟨r, [0]⟩, wholeCta := Bool.true } 128).map
      (List.map LaunchArgs.agent) = .ok (k11CtaRoster r) := by
  rw [checkedRoster]
  simp [k11CtaRoster, Except.map, List.map_map, Function.comp_def, sourceArgs, laneArgs,
    laneAgent, Stream.lane]

/-- Source-cursor K11 launch in the T05 call shape: `n` ranks, one CTA of
128 threads (4 warps) per rank, one round from zeroed flags. Each lane runs the
actual quoted `barrierAt "flag" r r n` cursor via `agentProgramLocal (sourceArgs n r t)`
between its rank's pre-K11 host-stream release and its per-lane post-K11 marker. -/
noncomputable def k11BarrierLaunch (n : Nat) (w : CellWrites) : Launch (K11BarrierState n) where
  program := k11BarrierProgram n
  start a := match a with
    | .cta ⟨r, pid⟩ => if h : r < n ∧ pid = [1] then some (.pre ⟨r, h.1⟩) else none
    | .thread ⟨r, pid⟩ 0 t =>
      if h : r < n ∧ pid = [0] ∧ t < 128 then some (.laneEntry ⟨r, h.1⟩ ⟨t, h.2.2⟩) else none
    | _ => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨r, [0]⟩ 0 => if r < n then some (k11CtaRoster r) else none
    | _ => none
  cells := w

/-! ## 3. Exact source-cursor cut sequence (both emissions and pure-code check) -/

/-- Emission-level source cursor cutter that also certifies every prepared code
segment consists solely of register assignments (zero writes; read-freedom is
proved separately via `Cursor.ReadFree`). -/
noncomputable def cursorCuts (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List BarrierGroup)
  | 0 => do
    let ready ← pc.prepare args s
    guard (ready.evaluated.code.all stmtWriteFreeBool)
    guard ready.next.isNone
    return []
  | fuel + 1 => do
    let ready ← pc.prepare args s
    guard (ready.evaluated.code.all stmtWriteFreeBool)
    let (g, rest) ← ready.next
    guard g.readLane.isNone
    return (g.head.emission args.agent, g.tail.map (·.emission args.agent)) ::
      (← cursorCuts args rest ready.evaluated.state fuel)

/-- Expected K11 source-cursor groups for lane `(r, t)` in an `n`-rank launch. -/
def k11ExpectedGroups (n r t : Nat) : List BarrierGroup :=
  let a := laneAgent r t
  let ctaEvents : List BarrierGroup :=
    [(⟨a, .bump ⟨phase r, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
     (⟨a, .wait (phase r) .ge 128 (.atomic .cta .acquire), .noValue⟩, [])]
  if t < n then
    [(w0 r t, [s1 r t]), (w1 r t, [s0 r t])] ++ ctaEvents
  else
    ctaEvents

/-- Full per-lane group sequence: stream entry, K11 source cursor, post-K11 marker. -/
def laneFullGroups (n r t : Nat) : List BarrierGroup :=
  [(entryEmission r t, [])] ++ k11ExpectedGroups n r t ++ [(postEmission r t, [])]

private partial def exposeCutScrutinee (e : Expr) : MetaM Expr := do
  let w ← whnf e
  let head := w.getAppFn
  let arguments := w.getAppArgs
  let .const name _ := head | return w
  let major? ← do
    if let .recInfo ri ← getConstInfo name then pure (some ri.getMajorIdx)
    else if let some mi ← getMatcherInfo? name then pure (some mi.getFirstDiscrPos)
    else pure none
  let some i := major? | return w
  return mkAppN head (arguments.set! i (← exposeCutScrutinee arguments[i]!))

local elab "exposeK11SpecCut" : tactic => withMainContext do
  let_expr Eq _ lhs rhs := ← getMainTarget | throwError "expected a cursor equality"
  let reduced ← withTransparency .all (exposeCutScrutinee lhs)
  let goal ← (← getMainGoal).change (← mkEq reduced rhs)
  replaceMainGoal [goal]

private theorem quotedName' (k : Name) (name : String) (raw : Substring.Raw) :
    operandName (.node .none k #[.ident .none raw (.str .anonymous name) []]) = some name := rfl

private theorem scalarOperand' (s : BlockState) (name : RegName) (dtype : TileDType) (lane : Nat) :
    readOperand s ⟨name, dtype, []⟩ lane =
      (s.regs dtype [] name).map (fun v => MemCell.of dtype (v.data PUnit.unit)) := by
  unfold readOperand
  cases s.regs dtype [] name <;> rfl

private theorem homeFlag' (r t i : Nat) : ViewName.address (.thread ⟨r, [0]⟩ 0 t) "flag" i =
    ⟨.global r, "flag", i⟩ := by rfl'

private theorem peerFlag' (a : Agent) (q i : Nat) :
    ViewName.address a (ViewName.ofSpace a (.global q) "flag") i = ⟨.global q, "flag", i⟩ :=
  ViewName.address_name a _ (ViewName.visible_global a q "flag" i)

private theorem etaPeerFlag' (a : Agent) (q i : Nat) :
    ViewName.address a ⟨(ViewName.ofSpace a (.global q) "flag").name⟩ i =
      ⟨.global q, "flag", i⟩ := peerFlag' a q i

private theorem scalarLanes' : (TileShape.allIndices []).length = 1 := rfl

private theorem peerIndex' (t r : Nat) :
    (let q := Int.ofNat t + ((r : Int) - Int.ofNat r)
     if q < 0 then none else some q.toNat) = some t := by simp

local macro "runK11SpecCut" "[" active:term "," whole:term "," condition:term ","
    tileCondition:term "]" : tactic => `(tactic| (
  try simp only [Cursor.prepare, Body.start, ($whole), sourceArgs, laneArgs, Agent.cta?,
    Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
    Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter,
    pure_bind, bind_pure_comp, Function.comp_apply]
  try simp only [barrierAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and, if_true,
    List.cons_append, List.nil_append]
  iterate 2
    try simp (config := {maxSteps := 900000}) (disch := decide) only [($condition),
      ($tileCondition), visitWork, visitNodes, visitNode, visitSite, Prefix.run, lowerSite,
      scalarResult, writeCode, BlockState.setReg_same, BlockState.setReg_ne_name,
      Bool.false_eq_true, if_false, true_and, and_true, guard, if_true, Bool.not_false,
      noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Option.bind_some, Bind.bind,
      Option.bind, Functor.map, Option.map, Option.map_some, decide_true, Bool.true_and,
      Option.pure_def, evalOp]
    try simp only [lowerExtra, LanguageExtra.Call.lower, scalarAddr, evalAddr,
      CallSite.checkedReading, Option.join, Frontend.SignalRegion.typedOperand,
      Frontend.SignalRegion.Reading.limit, LanguageExtra.Barrier.events, zero_add, Nat.zero_lt_one,
      Fin.is_lt, true_and, and_true, guard, if_true, Bool.not_false, Bool.true_eq, decide_true,
      Option.pure_def, Bind.bind, Option.bind, List.map_cons, List.map_nil, List.nil_append,
      List.cons_append, Option.isNone_none]
    try simp only [lowerDL, DL.Call.lower, pointerResult, scalarAddress, operandAddress,
      operandNat, operandValue, scalarOperand', pointerAddr, scalarNat, guard, if_true, true_and,
      and_true, Option.pure_def, Bind.bind, Option.bind, Option.map, Functor.map, Option.map_some,
      symmAt, ($active), BlockState.setReg_same]
    try simp (config := {maxSteps := 800000}) (disch := decide) only [CallSite.operandType,
      quotedName', scalarLanes', ($active), symmAt, peerIndex', dif_pos, cast_eq, Region.cast,
      Tile.bop_data, NumericDType.add, NumericDType.sub, sub_self, add_zero, Tile.ptrAdd_data,
      Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, zero_add, homeFlag', peerFlag',
      etaPeerFlag', AccessibleAt, Accessible, or_true, String.reduceBEq, scalarOperand', MemCell.of,
      MemCell.readAs, List.find?, Option.bind, Bind.bind, Option.map, Functor.map, Option.pure_def,
      BlockState.setReg_same, BlockState.setReg_ne_name, List.isEmpty_nil, if_true, guard,
      true_and, and_true]
  try simp only [($tileCondition), scalarLanes', List.all_cons, List.all_nil, stmtWriteFreeBool,
    Bool.and_true, Bool.true_and, SiteEvent.emission, Option.map_none,
    Option.getD_none, guard, if_true, Option.pure_def, Bind.bind, Option.bind]
  exposeK11SpecCut))

set_option maxRecDepth 64000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
private theorem k11Cuts_active (n : Nat) (r : Fin n) (t : Fin 128) (active : t.val < n)
    (s₀ : BlockState) :
    cursorCuts (sourceArgs n r.val t.val) (barrierAt "flag" r.val r.val n).start s₀ 4 =
      some (k11ExpectedGroups n r.val t.val) := by
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar n)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => t.val⟩ ⟨fun _ => n⟩).data PUnit.unit =
        Bool.true := condition
  have whole : (barrierAt "flag" r.val r.val n).wholeSimt = Bool.true := by rfl'
  simp only [k11ExpectedGroups, active, if_true, List.cons_append, List.nil_append,
    w0, s1, w1, s0, VeriTile.Tests.E2ReadsFromDetermined.thr,
    VeriTile.Tests.E2ReadsFromDetermined.sysM, laneAgent, Stream.lane, phase, flag]
  iterate 4
    rw [cursorCuts]
    generalize contEq : cursorCuts = continuation
    runK11SpecCut [active, whole, condition, tileCondition]
    rw [← contEq]
    clear contEq continuation
  rw [cursorCuts]
  runK11SpecCut [active, whole, condition, tileCondition]
  rfl'

set_option maxRecDepth 64000 in
set_option maxHeartbeats 1000000 in
set_option linter.unusedSimpArgs false in
private theorem k11Cuts_inactive (n : Nat) (r : Fin n) (t : Fin 128) (inactive : ¬ t.val < n)
    (s₀ : BlockState) :
    cursorCuts (sourceArgs n r.val t.val) (barrierAt "flag" r.val r.val n).start s₀ 2 =
      some (k11ExpectedGroups n r.val t.val) := by
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar n)).data PUnit.unit =
        Bool.false := decide_eq_false inactive
  have whole : (barrierAt "flag" r.val r.val n).wholeSimt = Bool.true := by rfl'
  simp only [cursorCuts, Cursor.prepare, Body.start, whole, sourceArgs, laneArgs, Agent.cta?,
    Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
    Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter]
  simp only [barrierAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and,
    if_true, List.cons_append, List.nil_append]
  simp (config := {maxSteps := 900000}) (disch := decide) only [condition, visitWork,
    visitNodes, visitNode, visitSite, Prefix.run, lowerSite, scalarResult, writeCode,
    BlockState.setReg_same, BlockState.setReg_ne_name, Bool.false_eq_true, if_false, and_true,
    guard, if_true, noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Bind.bind,
    Option.bind, Option.map, Bool.true_and, Option.pure_def, evalOp]
  simp only [lowerExtra, LanguageExtra.Call.lower, LanguageExtra.Barrier.events, zero_add,
    Nat.zero_lt_one, Fin.is_lt, and_true, guard, if_true, Option.pure_def, Bind.bind,
    Option.bind, List.map_cons, List.map_nil, List.nil_append, List.cons_append,
    List.all_cons, List.all_nil, stmtWriteFreeBool, Bool.and_true, Bool.true_and,
    SiteEvent.emission, Option.map_none, Option.getD_none]
  simp only [k11ExpectedGroups, inactive, if_false, laneAgent, Stream.lane, phase]
  rfl'

/-- For every rank count `n`, every rank `r : Fin n`, every lane `t : Fin 128`
(active or inactive), and every initial local `BlockState` `s₀`, the actual quoted
`barrierAt` source cursor emits write-free segments and exactly `k11ExpectedGroups n r.val t.val`. -/
theorem k11Cuts_source (n : Nat) (r : Fin n) (t : Fin 128) (s₀ : BlockState) :
    cursorCuts (sourceArgs n r.val t.val) (barrierAt "flag" r.val r.val n).start s₀
      (if t.val < n then 4 else 2) = some (k11ExpectedGroups n r.val t.val) := by
  split
  · next h => exact k11Cuts_active n r t h s₀
  · next h => exact k11Cuts_inactive n r t h s₀

/-! ## 4. SoundLaunch, Reachability Invariant, and DRF -/

private theorem deadSeg_footprintSound (a : Agent) :
    ({ agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound where
  frame _ _ h := by cases h
  confined _ _ h := by cases h
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ h => by cases h⟩

private theorem preAgent_inj {r₁ r₂ : Nat} (h : preAgent r₁ = preAgent r₂) : r₁ = r₂ := by
  simp [preAgent, Stream.host] at h; exact h

private theorem laneAgent_inj {r₁ t₁ r₂ t₂ : Nat}
    (h : laneAgent r₁ t₁ = laneAgent r₂ t₂) : r₁ = r₂ ∧ t₁ = t₂ := by
  simp [laneAgent, Stream.lane] at h; exact h

private theorem preAgent_ne_laneAgent (r₁ r₂ t₂ : Nat) : preAgent r₁ ≠ laneAgent r₂ t₂ := by
  simp [preAgent, laneAgent, Stream.host, Stream.lane]

theorem k11BarrierLaunch_localNext (n : Nat) (w : CellWrites) :
    ∀ a, ((k11BarrierLaunch n w).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  dsimp only [k11BarrierLaunch, k11BarrierProgram] at hlocal ⊢
  cases a with
  | rank r => rfl
  | group c g => rfl
  | cta c =>
    rcases c with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [dif_pos h]
    · simp only [dif_neg h]
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases g with
    | succ g => rfl
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < 128
      · simp only [dif_pos h] at hlocal ⊢
        cases pc with
        | pre _ | laneEntry _ _ | done _ => rfl
        | laneCursor r' t' cur hreach =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [heq, and_self, ↓reduceIte, ↓reduceDIte] at hlocal ⊢
            have hreach' : K11CursorReachable n r t cur := by
              rw [← heq.1, ← heq.2]; exact hreach
            have hcongr :
                (agentProgramLocal (sourceArgs n r t)).next cur σ =
                  (agentProgramLocal (sourceArgs n r t)).next cur τ :=
              agentProgramLocal_next_congr_of_readFree
                (sourceArgs_byteRangeRespects n r t) hreach'.readFree
                (by simpa [sourceArgs, laneArgs, h.2.1] using hlocal)
            split
            · rename_i h1 t1 k1 hn1
              split
              · rename_i h2 t2 k2 hn2
                rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                obtain ⟨rfl, rfl, rfl⟩ := hn1
                rfl
              · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
            · rename_i hn1
              split
              · rename_i h2 t2 k2 hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
              · rfl
          · simp only [dif_neg heq]
      · simp only [dif_neg h]

theorem k11BarrierLaunch_footprints (n : Nat) (w : CellWrites) :
    ∀ a pc, (((k11BarrierLaunch n w).program a).segment pc).FootprintSound := by
  intro a pc
  dsimp only [k11BarrierLaunch, k11BarrierProgram]
  cases a with
  | rank r => exact deadSeg_footprintSound _
  | group c g => exact deadSeg_footprintSound _
  | cta c =>
    rcases c with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [dif_pos h]; exact noopSeg_footprintSound _
    · simp only [dif_neg h]; exact deadSeg_footprintSound _
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases g with
    | succ g => exact deadSeg_footprintSound _
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < 128
      · simp only [dif_pos h]
        cases pc with
        | pre _ | laneEntry _ _ | done _ => exact noopSeg_footprintSound _
        | laneCursor r' t' cur hreach =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [heq, and_self, ↓reduceIte]
            have hreach' : K11CursorReachable n r t cur := by
              rw [← heq.1, ← heq.2]; exact hreach
            exact agentProgramLocal_segment_footprintSound_of_readFree
              (c := ⟨r, [0]⟩) rfl (sourceArgs_byteRangeRespects n r t) hreach'.readFree
          · simp only [heq, ↓reduceIte]; exact noopSeg_footprintSound _
      · simp only [dif_neg h]; exact deadSeg_footprintSound _

theorem k11BarrierLaunch_pidLength (n : Nat) (w : CellWrites) :
    ∀ a c, ((k11BarrierLaunch n w).start a).isSome → a.cta? = some c →
      c.pid.length = (k11BarrierLaunch n w).gridRank c.rank := by
  intro a c hs hc
  dsimp only [k11BarrierLaunch] at hs ⊢
  cases a with
  | rank _ | group _ _ => cases hs
  | cta c' =>
    rcases c' with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [Agent.cta?, Option.some.injEq] at hc
      subst hc; simp [h.2]
    · simp only [dif_neg h] at hs; cases hs
  | thread c' g t =>
    rcases c' with ⟨r, pid⟩
    cases g with
    | succ _ => cases hs
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < 128
      · simp only [Agent.cta?, Option.some.injEq] at hc
        subst hc; simp [h.2.1]
      · simp only [dif_neg h] at hs; cases hs

theorem k11BarrierLaunch_groups (n : Nat) (w : CellWrites) :
    ∀ a pc s h t k, ((k11BarrierLaunch n w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s hd tl k hnext
  dsimp only [k11BarrierLaunch, k11BarrierProgram] at hnext
  cases a with
  | rank _ | group _ _ => cases hnext
  | cta c =>
    rcases c with ⟨r, pid⟩
    by_cases h : r < n ∧ pid = [1]
    · simp only [dif_pos h] at hnext
      cases pc with
      | pre r' =>
        by_cases heq : r'.val = r
        · simp only [heq, ↓reduceIte, Next.emitGroup.injEq] at hnext
          obtain ⟨rfl, rfl, -⟩ := hnext
          refine ⟨.inl rfl, fun x hx => ?_⟩
          simp only [List.mem_singleton] at hx; subst hx
          simp [preEmission, give, preAgent, Stream.host, h.2, Agent.within, Agent.cta?]
        · simp only [heq, ↓reduceIte] at hnext; cases hnext
      | laneEntry _ _ | laneCursor _ _ _ _ | done _ => cases hnext
    · simp only [dif_neg h] at hnext; cases hnext
  | thread c g t =>
    rcases c with ⟨r, pid⟩
    cases g with
    | succ _ => cases hnext
    | zero =>
      by_cases h : r < n ∧ pid = [0] ∧ t < 128
      · simp only [dif_pos h] at hnext
        cases pc with
        | pre _ | done _ => cases hnext
        | laneEntry r' t' =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [heq, and_self, ↓reduceIte, Next.emitGroup.injEq] at hnext
            obtain ⟨rfl, rfl, -⟩ := hnext
            refine ⟨.inl rfl, fun x hx => ?_⟩
            simp only [List.mem_singleton] at hx; subst hx
            simp [entryEmission, take, laneAgent, Stream.lane, h.2.1, Agent.within]
          · simp only [heq, ↓reduceIte] at hnext; cases hnext
        | laneCursor r' t' cur hreach =>
          by_cases heq : r'.val = r ∧ t'.val = t
          · simp only [dif_pos heq] at hnext
            have hreach' : K11CursorReachable n r t cur := by
              rw [← heq.1, ← heq.2]; exact hreach
            split at hnext
            · rename_i h' t' k' hn
              cases hnext
              obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup hreach'.validWork hn
              refine ⟨hcas, fun x hx => ?_⟩
              have hw := hwithin x hx
              simpa [sourceArgs, laneArgs, h.2.1] using hw
            · cases hnext
              refine ⟨.inl rfl, fun x hx => ?_⟩
              simp only [List.mem_singleton] at hx; subst hx
              simp [postEmission, give, laneAgent, Stream.lane, h.2.1, Agent.within]
          · simp only [dif_neg heq] at hnext; cases hnext
      · simp only [dif_neg h] at hnext; cases hnext

private def groupEntries (gs : List BarrierGroup) : Trace :=
  gs.flatMap fun (h, t) => (h :: t).map fun x => (x.actor, x.event)

private theorem blockAgree_trans {s t u : BlockState} (h₁ : BlockAgree ∅ s t)
    (h₂ : BlockAgree ∅ t u) : BlockAgree ∅ s u :=
  ⟨fun _ _ h => False.elim h, h₁.regs.trans h₂.regs, h₁.pids.trans h₂.pids,
    h₁.undef.trans h₂.undef, h₁.numPids.trans h₂.numPids⟩

private theorem prepare_agree {args : LaunchArgs} {pc : Cursor} {s t : BlockState}
    {cut : CutResult} (hbr : args.ByteRangeRespects ∅) (hrf : pc.ReadFree)
    (agree : BlockAgree ∅ s t) (h : pc.prepare args s = some cut) :
    ∃ cut', pc.prepare args t = some cut' ∧ cut'.next = cut.next ∧
      cut'.evaluated.code = cut.evaluated.code ∧
      BlockAgree ∅ cut.evaluated.state cut'.evaluated.state ∧ pc.enter t = some t := by
  have valid : pc.invalid = Bool.false := by
    unfold Cursor.prepare at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, he, _⟩ := Option.bind_eq_some_iff.mp h
    unfold Cursor.enter at he
    cases hi : pc.invalid <;> simp_all
  have enter : ∀ u, pc.enter u = some u := fun u => by simp [Cursor.enter, valid, hrf.1]
  obtain ⟨cut', h', hn, hc, ha⟩ := Cursor.prepare_frame hbr h (enter s) agree
    (by rw [(Cursor.prepare_readFree hrf h).1])
  exact ⟨cut', h', hn, hc, ha, enter t⟩

/-- Cursor resumption invariant for lane `(r, t)` at offset `k` within `k11ExpectedGroups n r t`. -/
private def CursorResumes (n : Nat) (r : Fin n) (t : Fin 128) (k : Nat)
    (σ : DistState) (pc : Cursor) : Prop :=
  ∃ s₀ fuel, BlockAgree ∅ s₀ (σ.view (laneAgent r.val t.val)) ∧
    cursorCuts (sourceArgs n r.val t.val) pc s₀ fuel =
      some ((k11ExpectedGroups n r.val t.val).drop k)

private def PreInv (n : Nat) (r : Fin n) (c : Config (K11BarrierState n)) : Prop :=
  ∃ j ≤ 1,
    c.trace.filter (fun y => decide (y.1 = preAgent r.val)) =
      groupEntries ([(preEmission r.val, [])].take j) ∧
    match c.pc (preAgent r.val) with
    | none => j = 1
    | some (.ready (.pre r')) => r' = r ∧ j = 0
    | some (.ready (.done a)) => a = preAgent r.val ∧ j = 1
    | some (.waiting h tl k) =>
        j = 0 ∧ h = preEmission r.val ∧ tl = [] ∧ ∀ vs, k vs = .done (preAgent r.val)
    | _ => False

private def LaneInv (n : Nat) (r : Fin n) (t : Fin 128) (c : Config (K11BarrierState n)) : Prop :=
  let L := laneFullGroups n r.val t.val
  ∃ j ≤ L.length,
    c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) = groupEntries (L.take j) ∧
    match c.pc (laneAgent r.val t.val) with
    | none => j = L.length
    | some (.ready (.laneEntry r' t')) => r' = r ∧ t' = t ∧ j = 0
    | some (.ready (.laneCursor r' t' pc _)) =>
        r' = r ∧ t' = t ∧ 1 ≤ j ∧ j < L.length ∧ CursorResumes n r t (j - 1) c.mem pc
    | some (.ready (.done a)) => a = laneAgent r.val t.val ∧ j = L.length
    | some (.waiting h tl k) =>
        L[j]? = some (h, tl) ∧
        (j = 0 → ∀ vs, k vs = .laneCursor r t (barrierAt "flag" r.val r.val n).start .start) ∧
        (1 ≤ j → j + 1 < L.length → ∀ vs : List (Option MemCell), vs.length = tl.length + 1 →
          ∃ pc hreach, k vs = .laneCursor r t pc hreach ∧ CursorResumes n r t j c.mem pc) ∧
        (j + 1 = L.length → ∀ vs, k vs = .done (laneAgent r.val t.val))
    | _ => False

/-- Complete inductive invariant on every reachable configuration of `k11BarrierLaunch n w`. -/
private structure K11BarrierInv (n : Nat) (c : Config (K11BarrierState n)) : Prop where
  pending : c.pending = []
  live : ∀ a, (c.pc a).isSome →
    (∃ r : Fin n, a = preAgent r.val) ∨ (∃ (r : Fin n) (t : Fin 128), a = laneAgent r.val t.val)
  histOwn : ∀ x ∈ c.history,
    (∀ a, x.program? = some a → x.owner = a) ∧
    (∀ a rd wr, x = .segment a rd wr → rd = ∅ ∧ wr = ∅) ∧
    (∀ a e, x = .issued a e → e.data = .noValue)
  histActor : ∀ x ∈ c.history,
    (∃ r : Fin n, x.program? = some (preAgent r.val)) ∨
    (∃ (r : Fin n) (t : Fin 128), x.program? = some (laneAgent r.val t.val))
  noInit : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  preInv : ∀ r : Fin n, PreInv n r c
  laneInv : ∀ (r : Fin n) (t : Fin 128), LaneInv n r t c

private theorem k11BarrierInv_quiet {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) : Quiet c.history := by
  intro ae hae t he
  obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
  exact inv.noInit o ho ae.1 t (by rwa [← he])

private theorem fireGroup_frame {P : Type} {l : Launch P} {a : Agent} {s f : Machine}
    {es : List Emission} {vs : List (Option MemCell)} (g : FireGroup l a s es f vs)
    (noInit : ∀ x ∈ es, ∀ t, x.event ≠ .initiate t) :
    f.history = s.history ++ es.map (.issued a) ∧ f.pending = s.pending ∧
      (∀ b, BlockAgree ∅ (s.mem.view b) (f.mem.view b)) ∧ vs.length = es.length := by
  induction g with
  | nil s => exact ⟨by simp, rfl, fun b => BlockState.AgreeOn.refl _ _, rfl⟩
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    obtain ⟨hh, hp, ha, hl⟩ := ih fun y hy => noInit y (.tail _ hy)
    have put : ∀ p u b, BlockAgree ∅ (s.mem.view b) ((l.cells.put s.mem p u).view b) :=
      fun p u b => blockAgree_empty_of_sameLocal (l.cells.local_frame _ _ _ b)
    have one : pending = s.pending ∧ ∀ b, BlockAgree ∅ (s.mem.view b) (mem.view b) := by
      cases fire with
      | load | fence | wait => exact ⟨rfl, fun b => BlockState.AgreeOn.refl _ _⟩
      | store | update | discardAdd => exact ⟨rfl, put _ _⟩
      | bump a b old _ =>
        refine ⟨rfl, ?_⟩
        unfold bumpMem
        split
        · exact put _ _
        · exact fun b => BlockState.AgreeOn.refl _ _
      | initiate a t _ => exact absurd rfl (noInit _ (.head _) t)
    exact ⟨by simp [hh], hp.trans one.1, fun b => blockAgree_trans (one.2 b) (ha b), by simp [hl]⟩

private theorem laneGroup_emission {n : Nat} {r : Fin n} {t : Fin 128} {g : BarrierGroup}
    (hg : g ∈ laneFullGroups n r.val t.val) :
    ∀ x ∈ g.1 :: g.2, x.actor = laneAgent r.val t.val ∧ x.data = .noValue ∧ ∀ tf, x.event ≠ .initiate tf := by
  intro x hx
  unfold laneFullGroups k11ExpectedGroups at hg
  by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
    List.mem_cons, List.not_mem_nil, or_false] at hg
  all_goals rcases hg with rfl | rfl | rfl | rfl | hg
  all_goals try (rcases hg with rfl | rfl)
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  all_goals rcases hx with rfl | rfl
  all_goals simp [entryEmission, postEmission, take, give, w0, s1, w1, s0,
    VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane]

private theorem preInv_frame {n : Nat} {r : Fin n} {c c' : Config (K11BarrierState n)}
    (inv : PreInv n r c)
    (hpc : c'.pc (preAgent r.val) = c.pc (preAgent r.val))
    (htr : c'.trace.filter (fun y => decide (y.1 = preAgent r.val)) =
      c.trace.filter (fun y => decide (y.1 = preAgent r.val))) :
    PreInv n r c' := by
  obtain ⟨j, hj, htr0, hst⟩ := inv
  exact ⟨j, hj, htr.trans htr0, by rwa [hpc]⟩

private theorem laneInv_frame {n : Nat} {r : Fin n} {t : Fin 128}
    {c c' : Config (K11BarrierState n)}
    (inv : LaneInv n r t c)
    (hpc : c'.pc (laneAgent r.val t.val) = c.pc (laneAgent r.val t.val))
    (htr : c'.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
      c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)))
    (agree : BlockAgree ∅ (c.mem.view (laneAgent r.val t.val)) (c'.mem.view (laneAgent r.val t.val))) :
    LaneInv n r t c' := by
  obtain ⟨j, hj, htr0, hst⟩ := inv
  have fr : ∀ {k pc}, CursorResumes n r t k c.mem pc → CursorResumes n r t k c'.mem pc :=
    fun ⟨s₀, fuel, ag, hc⟩ => ⟨s₀, fuel, blockAgree_trans ag agree, hc⟩
  refine ⟨j, hj, htr.trans htr0, ?_⟩
  rw [hpc]
  revert hst
  cases c.pc (laneAgent r.val t.val) with
  | none => exact id
  | some cur =>
    cases cur with
    | ready st =>
      cases st with
      | pre _ | laneEntry _ _ | done _ => exact id
      | laneCursor r' t' pc hreach =>
        exact fun ⟨h1, h2, h3, h4, hr⟩ => ⟨h1, h2, h3, h4, fr hr⟩
    | waiting h tl k =>
      exact fun ⟨hget, h0, hmid, hlast⟩ =>
        ⟨hget, h0, fun h1 h2 vs hl => by
          obtain ⟨pc, hr, hk, hres⟩ := hmid h1 h2 vs hl
          exact ⟨pc, hr, hk, fr hres⟩, hlast⟩

private theorem k11ExpectedGroups_length (n r t : Nat) :
    (k11ExpectedGroups n r t).length = if t < n then 4 else 2 := by
  unfold k11ExpectedGroups; split <;> rfl

private theorem laneFullGroups_length (n r t : Nat) :
    (laneFullGroups n r t).length = (k11ExpectedGroups n r t).length + 2 := by
  simp [laneFullGroups]

private theorem laneFullGroups_getElem_zero (n r t : Nat) :
    (laneFullGroups n r t)[0]? = some (entryEmission r t, []) := by
  simp [laneFullGroups]

private theorem laneFullGroups_getElem_mid (n r t j : Nat)
    (h1 : 1 ≤ j) (h2 : j < (k11ExpectedGroups n r t).length + 1) :
    (laneFullGroups n r t)[j]? = (k11ExpectedGroups n r t)[j - 1]? := by
  cases j with
  | zero => omega
  | succ k =>
    have hk : k < (k11ExpectedGroups n r t).length := by omega
    simp [laneFullGroups, List.getElem?_append_left hk]

private theorem laneFullGroups_getElem_last (n r t : Nat) :
    (laneFullGroups n r t)[(k11ExpectedGroups n r t).length + 1]? = some (postEmission r t, []) := by
  simp [laneFullGroups]

private theorem cursorCuts_fuel_eq {args : LaunchArgs} {pc : Cursor} {s₀ : BlockState}
    {fuel : Nat} {gs : List BarrierGroup}
    (h : cursorCuts args pc s₀ fuel = some gs) : gs.length = fuel := by
  induction fuel generalizing pc s₀ gs with
  | zero =>
    unfold cursorCuts at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; rfl
  | succ fuel ih =>
    unfold cursorCuts at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨_, _⟩, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨rest, hr, hret⟩ := Option.bind_eq_some_iff.mp h
    cases hret
    simp [ih hr]

private theorem k11BarrierInv_initial (n : Nat) (w : CellWrites) (σ : DistState) :
    K11BarrierInv n ((k11BarrierLaunch n w).initial σ) where
  pending := rfl
  live a ha := by
    dsimp only [Launch.initial, k11BarrierLaunch] at ha
    cases a with
    | rank _ | group _ _ => cases ha
    | cta c =>
      rcases c with ⟨r, pid⟩
      by_cases h : r < n ∧ pid = [1]
      · exact .inl ⟨⟨r, h.1⟩, by simp [preAgent, Stream.host, h.2]⟩
      · simp only [dif_neg h] at ha; cases ha
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases g with
      | succ _ => cases ha
      | zero =>
        by_cases h : r < n ∧ pid = [0] ∧ t < 128
        · exact .inr ⟨⟨r, h.1⟩, ⟨t, h.2.2⟩, by simp [laneAgent, Stream.lane, h.2.1]⟩
        · simp only [dif_neg h] at ha; cases ha
  histOwn _ hx := nomatch hx
  histActor _ hx := nomatch hx
  noInit _ hx := nomatch hx
  preInv r := by
    refine ⟨0, by omega, by simp [Launch.initial, Machine.trace, groupEntries], ?_⟩
    simp [Launch.initial, k11BarrierLaunch, preAgent, Stream.host, r.isLt]
  laneInv r t := by
    refine ⟨0, by omega, by simp [Launch.initial, Machine.trace, groupEntries], ?_⟩
    simp [Launch.initial, k11BarrierLaunch, laneAgent, Stream.lane, r.isLt, t.isLt]

private theorem k11BarrierProgram_laneCursor_next_finish {n : Nat} {w : CellWrites}
    {r : Fin n} {t : Fin 128} {cur : Cursor} {hreach : K11CursorReachable n r.val t.val cur}
    {σ : DistState}
    (hfin : (agentProgramLocal (sourceArgs n r.val t.val)).next cur σ = .finish) :
    ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).next (.laneCursor r t cur hreach) σ =
      .emitGroup (postEmission r.val t.val) [] (fun _ => .done (laneAgent r.val t.val)) := by
  simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt,
    and_self, ↓reduceDIte]
  split
  · rename_i hd tl k hn; rw [hfin] at hn; cases hn
  · rfl

private theorem k11BarrierProgram_laneCursor_next_emit {n : Nat} {w : CellWrites}
    {r : Fin n} {t : Fin 128} {cur : Cursor} {hreach : K11CursorReachable n r.val t.val cur}
    {σ : DistState} {hd : Emission} {tl : List Emission} {k : List (Option MemCell) → Cursor}
    (hemit : (agentProgramLocal (sourceArgs n r.val t.val)).next cur σ = .emitGroup hd tl k) :
    ∃ k', ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).next (.laneCursor r t cur hreach) σ =
      .emitGroup hd tl k' ∧
      ∀ vs (hl : vs.length = tl.length + 1),
        k' vs = .laneCursor r t (k vs) (.step hreach hemit hl) := by
  simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt,
    and_self, ↓reduceDIte]
  split
  · rename_i hd' tl' k' hn
    rw [hemit, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨_, rfl, fun vs hl => by simp [hl]⟩
  · rename_i hn; rw [hemit] at hn; cases hn

private theorem k11BarrierInv_step {n : Nat} {w : CellWrites}
    {c c' : Config (K11BarrierState n)} {ch : Choice}
    (inv : K11BarrierInv n c) (mv : step (k11BarrierLaunch n w) c ch c') :
    K11BarrierInv n c' := by
  cases mv with
  | @segment a st seg mem atPC code owner _ success =>
    have liveA := inv.live a (by simp [atPC])
    have segFootEmpty : seg.reads c.mem = ∅ ∧ seg.writes c.mem = ∅ := by
      rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
      · have hseg : seg = noopSeg (preAgent r₀.val) := by
          rw [code]; simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r₀.isLt]
        rw [hseg]; exact ⟨rfl, rfl⟩
      · obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.laneInv r₀ t₀
        rw [atPC] at hpc₀
        cases st with
        | pre _ => exact False.elim hpc₀
        | laneEntry _ _ | done _ =>
          have hseg : seg = noopSeg (laneAgent r₀.val t₀.val) := by
            rw [code]; simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r₀.isLt, t₀.isLt]
          rw [hseg]; exact ⟨rfl, rfl⟩
        | laneCursor r' t' cur hreach =>
          obtain ⟨rfl, rfl, h1, h2, s₀, fuel, agree, cuts⟩ := hpc₀
          have hprep_s0 : ∃ prep, cur.prepare (sourceArgs n r'.val t'.val) s₀ = some prep ∧
              prep.evaluated.code.all stmtWriteFreeBool = Bool.true := by
            cases fuel with
            | zero =>
              unfold cursorCuts at cuts
              obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
              obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
              exact ⟨prep, hp, by simpa [guard] using hwf⟩
            | succ f =>
              unfold cursorCuts at cuts
              obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
              obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
              exact ⟨prep, hp, by simpa [guard] using hwf⟩
          obtain ⟨prep, hprep, hwf⟩ := hprep_s0
          obtain ⟨prep', hprep', _, hcode, _, _⟩ :=
            prepare_agree (sourceArgs_byteRangeRespects n r'.val t'.val) hreach.readFree agree hprep
          have hent : enterDist (sourceArgs n r'.val t'.val) cur c.mem = some c.mem := by
            simp [enterDist, hreach.readFree.1]
          have hseg : seg = (agentProgramLocal (sourceArgs n r'.val t'.val)).segment cur := by
            rw [code]
            simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt, t'.isLt]
          rw [hseg]
          unfold agentProgramLocal; dsimp only
          have hpl : prepareLocal (sourceArgs n r'.val t'.val) cur c.mem = some prep' := hprep'
          rw [hpl, hent]
          dsimp only
          constructor
          · ext p
            have hrf := (Cursor.prepare_readFree hreach.readFree hprep').1
              (c.mem.view (sourceArgs n r'.val t'.val).agent)
            simp [Segment.ofStmts, hrf]
          · exact ofStmts_writes_empty_of_bool _ (hcode ▸ hwf) c.mem
    have memAgreeLane : ∀ (r : Fin n) (t : Fin 128), laneAgent r.val t.val ≠ a →
        BlockAgree ∅ (c.mem.view (laneAgent r.val t.val)) (mem.view (laneAgent r.val t.val)) := by
      intro r t hne
      obtain ⟨-, confined⟩ := (k11BarrierLaunch_footprints n w a st).confined c.mem mem (code ▸ success)
      apply blockAgree_empty_of_sameLocal
      apply confined (laneAgent r.val t.val)
      · rw [← code, owner]
        rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
        · simp [laneAgent, preAgent, Stream.lane, Stream.host, Agent.within, Agent.cta?]
        · simpa [laneAgent, Stream.lane, Agent.within] using hne
      · rw [← code, owner]
        rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
        · simp [laneAgent, preAgent, Stream.lane, Stream.host, Agent.within]
        · simpa [laneAgent, Stream.lane, Agent.within] using Ne.symm hne
    refine ⟨inv.pending, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxa : x = a
      · exact hxa ▸ liveA
      · exact inv.live x (by simpa [Function.update_of_ne hxa] using hx)
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histOwn x hx
      · simp only [List.mem_singleton] at hx; subst hx
        exact ⟨fun b hb => by simp [Occurrence.program?] at hb; exact hb,
          fun b rd wr h => by cases h; exact segFootEmpty,
          fun _ _ h => by cases h⟩
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.histActor x hx
      · simp only [List.mem_singleton] at hx; subst hx
        simpa [Occurrence.program?] using liveA
    · intro x hx b tf
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.noInit x hx b tf
      · simp only [List.mem_singleton] at hx; subst hx
        simp [Occurrence.event?]
    · intro r
      by_cases hsame : preAgent r.val = a
      · subst hsame
        obtain ⟨j, hj, htr, hpc⟩ := inv.preInv r
        rw [atPC] at hpc
        refine ⟨j, hj, by simpa [Machine.trace, Occurrence.event?] using htr, ?_⟩
        simp only [Function.update_self]
        cases st with
        | pre r' =>
          obtain ⟨rfl, rfl⟩ := hpc
          simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r'.isLt, Next.cursor]
        | done b =>
          obtain ⟨rfl, rfl⟩ := hpc
          simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt, Next.cursor]
        | laneEntry _ _ | laneCursor _ _ _ _ => exact False.elim hpc
      · exact preInv_frame (inv.preInv r) (by simp [Function.update_of_ne hsame])
          (by simp [Machine.trace, Occurrence.event?])
    · intro r t
      by_cases hsame : laneAgent r.val t.val = a
      · subst hsame
        obtain ⟨j, hj, htr, hpc⟩ := inv.laneInv r t
        rw [atPC] at hpc
        refine ⟨j, hj, by simpa [Machine.trace, Occurrence.event?] using htr, ?_⟩
        simp only [Function.update_self]
        cases st with
        | pre _ => exact False.elim hpc
        | laneEntry r' t' =>
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt, t'.isLt,
            and_self, ↓reduceDIte, ↓reduceIte, Next.cursor]
          refine ⟨laneFullGroups_getElem_zero n r'.val t'.val, fun _ _ => trivial, fun h1 => by omega,
            fun hlast => by simp only [laneFullGroups_length, k11ExpectedGroups_length] at hlast; split at hlast <;> omega⟩
        | done b =>
          obtain ⟨rfl, hjlen⟩ := hpc
          simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt,
            Next.cursor, hjlen]
        | laneCursor r' t' cur hreach =>
          obtain ⟨rfl, rfl, h1, h2, s₀, fuel, agree, cuts⟩ := hpc
          have hfuel := cursorCuts_fuel_eq cuts
          cases fuel with
          | zero =>
            unfold cursorCuts at cuts
            obtain ⟨prep, hprep, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, _, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, hnone, -⟩ := Option.bind_eq_some_iff.mp cuts
            have hnone' : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone)
            obtain ⟨prep', hprep', hn, _, _, _⟩ :=
              prepare_agree (sourceArgs_byteRangeRespects n r'.val t'.val) hreach.readFree agree hprep
            have hfin : (agentProgramLocal (sourceArgs n r'.val t'.val)).next cur c.mem = .finish := by
              unfold agentProgramLocal; dsimp only
              have hpl : prepareLocal (sourceArgs n r'.val t'.val) cur c.mem = some prep' := hprep'
              rw [hpl, Option.bind_some, hn, hnone']
            have hjlast : j = (k11ExpectedGroups n r'.val t'.val).length + 1 := by
              simp only [List.length_drop] at hfuel
              have := laneFullGroups_length n r'.val t'.val
              omega
            rw [k11BarrierProgram_laneCursor_next_finish hfin]
            simp only [Next.cursor]
            refine ⟨by rw [hjlast]; exact laneFullGroups_getElem_last n r'.val t'.val,
              fun h0 => by omega, fun _ hlt => by rw [laneFullGroups_length] at hlt; omega,
              fun _ _ => trivial⟩
          | succ fuel =>
            unfold cursorCuts at cuts
            obtain ⟨prep, hprep, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, _, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨⟨group, rest⟩, hnext, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨_, hread, cuts⟩ := Option.bind_eq_some_iff.mp cuts
            obtain ⟨tail, htail, hret⟩ := Option.bind_eq_some_iff.mp cuts
            have hdrop : (k11ExpectedGroups n r'.val t'.val).drop (j - 1) =
                (group.head.emission (sourceArgs n r'.val t'.val).agent,
                 group.tail.map (·.emission (sourceArgs n r'.val t'.val).agent)) :: tail :=
              (Option.some.inj hret).symm
            have hrl : group.readLane = none :=
              Option.isNone_iff_eq_none.mp (by simpa [guard] using hread)
            obtain ⟨prep', hprep', hn, hcode, agree', enter⟩ :=
              prepare_agree (sourceArgs_byteRangeRespects n r'.val t'.val) hreach.readFree agree hprep
            have hemit : (agentProgramLocal (sourceArgs n r'.val t'.val)).next cur c.mem =
                .emitGroup (group.head.emission (sourceArgs n r'.val t'.val).agent)
                  (group.tail.map (·.emission (sourceArgs n r'.val t'.val).agent))
                  (rest.resume group) := by
              unfold agentProgramLocal; dsimp only
              have hpl : prepareLocal (sourceArgs n r'.val t'.val) cur c.mem = some prep' := hprep'
              rw [hpl, Option.bind_some, hn, hnext]
            have hmem : mem.view (laneAgent r'.val t'.val) = prep'.evaluated.state := by
              rw [code] at success
              simp only [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt,
                t'.isLt, and_self, ↓reduceDIte, ↓reduceIte] at success
              have runs := Cursor.prepare_code_runs hprep' enter
              have hent : enterDist (sourceArgs n r'.val t'.val) cur c.mem = some c.mem := by
                simp [enterDist, hreach.readFree.1]
              unfold agentProgramLocal at success; dsimp only at success
              have hpl : prepareLocal (sourceArgs n r'.val t'.val) cur c.mem = some prep' := hprep'
              rw [hpl, hent] at success
              change (stepStmts prep'.evaluated.code (c.mem.view (laneAgent r'.val t'.val))).map
                (c.mem.setView (laneAgent r'.val t'.val)) = some mem at success
              rw [runs, Option.map_some, Option.some.injEq] at success
              rw [← success]
              exact DistState.view_setView_after_stepStmts (c := ⟨r'.val, [0]⟩) rfl c.mem _ runs
            have hjmid : j < (k11ExpectedGroups n r'.val t'.val).length + 1 := by
              simp only [List.length_drop] at hfuel; omega
            have hget : (laneFullGroups n r'.val t'.val)[j]? =
                some (group.head.emission (sourceArgs n r'.val t'.val).agent,
                      group.tail.map (·.emission (sourceArgs n r'.val t'.val).agent)) := by
              rw [laneFullGroups_getElem_mid n r'.val t'.val j h1 hjmid, ← List.head?_drop, hdrop]
              rfl
            obtain ⟨k', hk', hcont⟩ := k11BarrierProgram_laneCursor_next_emit (w := w) (hreach := hreach) hemit
            rw [hk']
            simp only [Next.cursor]
            refine ⟨hget, fun h0 => by omega, fun _ _ vs hl => ?_,
              fun hlast => by rw [laneFullGroups_length] at hlast; omega⟩
            have hl' : vs.length = (group.tail.map (·.emission (sourceArgs n r'.val t'.val).agent)).length + 1 := hl
            refine ⟨rest.resume group vs, .step hreach hemit hl', hcont vs hl', ?_⟩
            refine ⟨prep.evaluated.state, fuel, hmem ▸ agree', ?_⟩
            rw [show rest.resume group vs = rest by simp [Cursor.resume, hrl], htail]
            have hdrop_succ : (k11ExpectedGroups n r'.val t'.val).drop j = tail := by
              have h := congrArg List.tail hdrop
              simpa [show j - 1 + 1 = j by omega] using h
            rw [hdrop_succ]
      · exact laneInv_frame (inv.laneInv r t) (by simp [Function.update_of_ne hsame])
          (by simp [Machine.trace, Occurrence.event?]) (memAgreeLane r t hsame)
  | @fire a h tl k final vals atPC _ events =>
    have liveA := inv.live a (by simp [atPC])
    have hemis : ∀ x ∈ h :: tl, x.actor = a ∧ x.data = .noValue ∧ ∀ tf, x.event ≠ .initiate tf := by
      rcases liveA with ⟨r₀, rfl⟩ | ⟨r₀, t₀, rfl⟩
      · obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.preInv r₀
        rw [atPC] at hpc₀
        obtain ⟨rfl, rfl, rfl, _⟩ := hpc₀
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        exact ⟨rfl, rfl, by simp [preEmission, give]⟩
      · obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.laneInv r₀ t₀
        rw [atPC] at hpc₀
        exact laneGroup_emission (List.mem_of_getElem? hpc₀.1)
    obtain ⟨hh, hp, agree, hl⟩ := fireGroup_frame events (fun x hx => (hemis x hx).2.2)
    have htrace : final.trace = c.trace ++ (h :: tl).map fun x => (x.actor, x.event) := by
      simp [Machine.trace, hh, List.filterMap_map, Occurrence.event?]
    have hnewActor : ∀ y ∈ (h :: tl).map (fun x => (x.actor, x.event)), y.1 = a := by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      exact (hemis x hx).1
    refine ⟨hp.trans inv.pending, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro x hx
      by_cases hxa : x = a
      · exact hxa ▸ liveA
      · exact inv.live x (by simpa [Function.update_of_ne hxa] using hx)
    · intro x hx
      change x ∈ final.history at hx
      rw [hh, List.mem_append] at hx
      rcases hx with hx | hx
      · exact inv.histOwn x hx
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        exact ⟨fun b hb => by
            simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb
            exact (hemis e he).1,
          fun _ _ _ h => (by cases h),
          fun b e' h => by cases h; exact (hemis e he).2.1⟩
    · intro x hx
      change x ∈ final.history at hx
      rw [hh, List.mem_append] at hx
      rcases hx with hx | hx
      · exact inv.histActor x hx
      · obtain ⟨e, _, rfl⟩ := List.mem_map.mp hx
        simpa [Occurrence.program?] using liveA
    · intro x hx b tf
      change x ∈ final.history at hx
      rw [hh, List.mem_append] at hx
      rcases hx with hx | hx
      · exact inv.noInit x hx b tf
      · obtain ⟨e, he, rfl⟩ := List.mem_map.mp hx
        intro heq
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heq
        exact (hemis e he).2.2 tf heq.2
    · intro r
      by_cases hsame : preAgent r.val = a
      · subst hsame
        obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.preInv r
        rw [atPC] at hpc₀
        obtain ⟨rfl, rfl, rfl, hk⟩ := hpc₀
        refine ⟨1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [htrace, List.filter_append, htr₀,
            List.filter_eq_self.2 (fun y hy => decide_eq_true (hnewActor y hy))]
          simp [groupEntries]
        · simp [Function.update_self, hk]
      · refine preInv_frame (inv.preInv r) (by simp [Function.update_of_ne hsame]) ?_
        change final.trace.filter _ = _
        have hnone : ((h :: tl).map fun x => (x.actor, x.event)).filter
            (fun y => decide (y.1 = preAgent r.val)) = [] :=
          List.filter_eq_nil_iff.2 fun y hy hya =>
            hsame ((of_decide_eq_true hya).symm.trans (hnewActor y hy))
        rw [htrace, List.filter_append, hnone, List.append_nil]
    · intro r t
      by_cases hsame : laneAgent r.val t.val = a
      · subst hsame
        obtain ⟨j₀, hj₀, htr₀, hpc₀⟩ := inv.laneInv r t
        rw [atPC] at hpc₀
        obtain ⟨hget, h0, hmid, hlast⟩ := hpc₀
        have hjlt : j₀ < (laneFullGroups n r.val t.val).length :=
          (List.getElem?_eq_some_iff.mp hget).1
        refine ⟨j₀ + 1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [htrace, List.filter_append, htr₀,
            List.filter_eq_self.2 (fun y hy => decide_eq_true (hnewActor y hy)),
            List.take_add_one, hget]
          simp [groupEntries]
        · simp only [Function.update_self]
          by_cases hz : j₀ = 0
          · subst hz
            rw [h0 rfl]
            refine ⟨rfl, rfl, by omega, ?_, final.mem.view (laneAgent r.val t.val),
              if t.val < n then 4 else 2, BlockState.AgreeOn.refl _ _, ?_⟩
            · simp only [laneFullGroups_length, k11ExpectedGroups_length]; split <;> omega
            · simpa using k11Cuts_source n r t (final.mem.view (laneAgent r.val t.val))
          · by_cases hlt : j₀ + 1 < (laneFullGroups n r.val t.val).length
            · obtain ⟨pc, hreach, hk, s₀, fuel, ag, hc⟩ := hmid (by omega) hlt vals (by simpa using hl)
              rw [hk]
              exact ⟨rfl, rfl, by omega, hlt, s₀, fuel, blockAgree_trans ag (agree _), hc⟩
            · have hlast' : j₀ + 1 = (laneFullGroups n r.val t.val).length := by omega
              rw [hlast hlast']
              exact ⟨rfl, hlast'⟩
      · refine laneInv_frame (inv.laneInv r t) (by simp [Function.update_of_ne hsame]) ?_ (agree _)
        change final.trace.filter _ = _
        have hnone : ((h :: tl).map fun x => (x.actor, x.event)).filter
            (fun y => decide (y.1 = laneAgent r.val t.val)) = [] :=
          List.filter_eq_nil_iff.2 fun y hy hya =>
            hsame ((of_decide_eq_true hya).symm.trans (hnewActor y hy))
        rw [htrace, List.filter_append, hnone, List.append_nil]
  | @deliver pre post o =>
    rename_i outstanding _ _ _ _ _ _
    rw [inv.pending] at outstanding
    simp at outstanding

private theorem k11BarrierInv_run {n : Nat} {w : CellWrites} {s : DistState} {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f) :
    K11BarrierInv n f := by
  have go : ∀ {c d : Config (K11BarrierState n)} {cs},
      Run (k11BarrierLaunch n w) c cs d → K11BarrierInv n c → K11BarrierInv n d := by
    intro c d cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k11BarrierInv_step inv first)
  exact go run (k11BarrierInv_initial n w s)

private theorem k11CtaRoster_nodup (r : Nat) : (k11CtaRoster r).Nodup := by
  unfold k11CtaRoster
  apply List.Nodup.map
  · intro a b h; exact (laneAgent_inj h).2
  · exact List.nodup_range

private theorem k11CtaRoster_mem {r : Nat} {t : Fin 128} :
    laneAgent r t.val ∈ k11CtaRoster r := by
  unfold k11CtaRoster
  exact List.mem_map.mpr ⟨t.val, List.mem_range.mpr t.isLt, rfl⟩

private theorem k11CtaRoster_length (r : Nat) : (k11CtaRoster r).length = 128 := by
  simp [k11CtaRoster]

private theorem preTrace_discipline (n : Nat) (w : CellWrites) (r : Fin n) :
    RosterDiscipline (k11BarrierLaunch n w) (groupEntries [(preEmission r.val, [])]) := by
  intro pre x post hsplit c hbar
  have hx : x = (preAgent r.val, (preEmission r.val).event) := by
    have hm : x ∈ groupEntries [(preEmission r.val, [])] := by rw [hsplit]; simp
    simpa [groupEntries] using hm
  subst hx
  constructor
  · intro b hb hc
    simp [preEmission, give, Event.bump?] at hb
    subst hb; subst hc
    simp [Stream.streamCounter, Counter.IsBarrier] at hbar
  · intro cmp k m members hw _
    simp [preEmission, give] at hw

private theorem laneTrace_discipline (n : Nat) (w : CellWrites) (r : Fin n) (t : Fin 128) :
    RosterDiscipline (k11BarrierLaunch n w) (groupEntries (laneFullGroups n r.val t.val)) := by
  have hroster : (k11BarrierLaunch n w).roster (phase r.val) = some (k11CtaRoster r.val) := by
    simp [k11BarrierLaunch, phase, r.isLt]
  have hnodup := k11CtaRoster_nodup r.val
  have hmem : laneAgent r.val t.val ∈ k11CtaRoster r.val := k11CtaRoster_mem
  have hlen := k11CtaRoster_length r.val
  intro pre x post hsplit c hbar
  by_cases act : t.val < n
  · simp only [laneFullGroups, k11ExpectedGroups, act, ↓reduceIte, groupEntries,
      List.cons_append, List.nil_append, List.flatMap_cons, List.flatMap_nil,
      List.map_cons, List.map_nil, List.append_nil] at hsplit
    rcases pre with _ | ⟨a0, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [entryEmission, take, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [entryEmission, take] at hw; rcases hw with ⟨rfl, -⟩; simp [Stream.streamCounter, Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a1, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [w0, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [w0] at hw; rcases hw with ⟨rfl, -⟩; simp [Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a2, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [s1, Event.bump?] at hb; subst hb; subst hc; simp [Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [s1] at hw⟩
    rcases pre with _ | ⟨a3, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [w1, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [w1] at hw; rcases hw with ⟨rfl, -⟩; simp [Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a4, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [s0, Event.bump?] at hb; subst hb; subst hc; simp [Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [s0] at hw⟩
    rcases pre with _ | ⟨a5, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => by simp at hw⟩
      simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
      exact ⟨k11CtaRoster r.val, .atomic .cta .release, hroster, hnodup, rfl, hmem, rfl,
        .inl (by simp [Trace.arrivals, entryEmission, take, w0, s1, w1, s0, Event.bump?, phase, Stream.streamCounter])⟩
    rcases pre with _ | ⟨a6, pre⟩
    · cases hsplit
      refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp k m members hw hr => ?_⟩
      simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      rw [hroster, Option.some.injEq] at hr; subst hr
      refine ⟨hmem, rfl, ?_, ?_⟩
      · simp [Trace.arrivals, entryEmission, take, w0, s1, w1, s0, Event.bump?, phase, Stream.streamCounter]
      · simp [Trace.arrivals, entryEmission, take, w0, s1, w1, s0, Event.bump?, phase, Stream.streamCounter, hlen]
    rcases pre with _ | ⟨a7, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [postEmission, give, Event.bump?] at hb; subst hb; subst hc; simp [Stream.streamCounter, Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [postEmission, give] at hw⟩
    · simp at hsplit
  · simp only [laneFullGroups, k11ExpectedGroups, act, ↓reduceIte, groupEntries,
      List.cons_append, List.nil_append, List.flatMap_cons, List.flatMap_nil,
      List.map_cons, List.map_nil, List.append_nil] at hsplit
    rcases pre with _ | ⟨a0, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [entryEmission, take, Event.bump?] at hb,
        fun _ _ _ _ hw _ => by simp [entryEmission, take] at hw; rcases hw with ⟨rfl, -⟩; simp [Stream.streamCounter, Counter.IsBarrier] at hbar⟩
    rcases pre with _ | ⟨a1, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => by simp at hw⟩
      simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
      exact ⟨k11CtaRoster r.val, .atomic .cta .release, hroster, hnodup, rfl, hmem, rfl,
        .inl (by simp [Trace.arrivals, entryEmission, take, Event.bump?, phase, Stream.streamCounter])⟩
    rcases pre with _ | ⟨a2, pre⟩
    · cases hsplit
      refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp k m members hw hr => ?_⟩
      simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
      rw [hroster, Option.some.injEq] at hr; subst hr
      refine ⟨hmem, rfl, ?_, ?_⟩
      · simp [Trace.arrivals, entryEmission, take, Event.bump?, phase, Stream.streamCounter]
      · simp [Trace.arrivals, entryEmission, take, Event.bump?, phase, Stream.streamCounter, hlen]
    rcases pre with _ | ⟨a3, pre⟩
    · cases hsplit
      refine ⟨fun b hb hc => by simp [postEmission, give, Event.bump?] at hb; subst hb; subst hc; simp [Stream.streamCounter, Counter.IsBarrier] at hbar,
        fun _ _ _ _ hw _ => by simp [postEmission, give] at hw⟩
    · simp at hsplit

theorem k11BarrierLaunch_rosters (n : Nat) (w : CellWrites) :
    ∀ s sched f, Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f →
      RosterDiscipline (k11BarrierLaunch n w) f.trace := by
  intro s sched f run
  have inv := k11BarrierInv_run run
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases hpre : ∃ r : Fin n, x = preAgent r.val
  · obtain ⟨r, rfl⟩ := hpre
    obtain ⟨j, _, htr, -⟩ := inv.preInv r
    rw [htr]
    refine (preTrace_discipline n w r).of_prefix ⟨groupEntries ([(preEmission r.val, [])].drop j), ?_⟩
    rw [groupEntries, groupEntries, groupEntries, ← List.flatMap_append, List.take_append_drop]
  · by_cases hlane : ∃ (r : Fin n) (t : Fin 128), x = laneAgent r.val t.val
    · obtain ⟨r, t, rfl⟩ := hlane
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      rw [htr]
      refine (laneTrace_discipline n w r t).of_prefix ⟨groupEntries ((laneFullGroups n r.val t.val).drop j), ?_⟩
      rw [groupEntries, groupEntries, groupEntries, ← List.flatMap_append, List.take_append_drop]
    · rw [List.filter_eq_nil_iff.2 fun y hy hyx => ?_]
      · exact RosterDiscipline.of_quiet (by simp)
      · obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hy
        have hact := inv.histActor o ho
        have hown := (inv.histOwn o ho).1
        have hy1 : y.1 = o.owner := by
          cases o with
          | segment _ _ _ => simp [Occurrence.event?] at he
          | issued a e =>
            simp [Occurrence.event?] at he; rw [← he]; rfl
          | delivered a _ _ =>
            rcases hact with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
        rcases hact with ⟨r, hp⟩ | ⟨r, t, hp⟩
        · exact hpre ⟨r, (of_decide_eq_true hyx).symm.trans (hy1.trans (hown _ hp))⟩
        · exact hlane ⟨r, t, (of_decide_eq_true hyx).symm.trans (hy1.trans (hown _ hp))⟩

/-- **Unconditional `SoundLaunch` for the full 4-warp source-cursor K11 launch**
for every rank count `n` and `CellWrites` `w` (all seven fields). -/
theorem k11BarrierLaunch_sound (n : Nat) (w : CellWrites) :
    SoundLaunch (k11BarrierLaunch n w) where
  localNext := k11BarrierLaunch_localNext n w
  footprints := k11BarrierLaunch_footprints n w
  pidLength := k11BarrierLaunch_pidLength n w
  groups := k11BarrierLaunch_groups n w
  nestedPath := fun s sched f run x hx y hy a px py => by
    have inv := k11BarrierInv_run run
    rw [(inv.histOwn x hx).1 a px, (inv.histOwn y hy).1 a py]
    exact .inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  uniqueThreadPath := fun s sched f run x hx y hy c g t ox oy a b px py => by
    have inv := k11BarrierInv_run run
    have ha := (inv.histOwn x hx).1 a px
    have hb := (inv.histOwn y hy).1 b py
    rw [← ha, ← hb, ox, oy]
  rosters := k11BarrierLaunch_rosters n w

/-- Every access in a reachable history of `k11BarrierLaunch n w` is either a
system-scoped atomic on a `"flag"` word or a GPU-scoped same-rank atomic on a stream word. -/
private theorem k11_access_atomic {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) {x : Occurrence} (hx : x ∈ c.history)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) :
    (∃ o, m = .atomic .sys o ∧ p.region = "flag") ∨
    (∃ o, m = .atomic .gpu o ∧ p.region = "T05.stream.shadow" ∧ p.space = .global x.owner.rankOf) := by
  cases x with
  | segment a rd wr =>
    obtain ⟨rfl, rfl⟩ := (inv.histOwn _ hx).2.1 a rd wr rfl
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | delivered a _ _ =>
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    have hmemTr : (e.actor, e.event) ∈ c.trace :=
      List.mem_filterMap.mpr ⟨.issued a e, hx, rfl⟩
    have hown := (inv.histOwn _ hx).1 a rfl
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.preInv r
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent r.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hsub := List.take_subset j [(preEmission r.val, ([] : List Emission))]
      have hm : (e.actor, e.event) ∈ groupEntries [(preEmission r.val, ([] : List Emission))] := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, hsub hg, hxy⟩
      simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
        List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨hact, hev⟩ := hm
      change (k, p, m) ∈ e.event.accesses at hacc
      rw [hev] at hacc
      simp only [preEmission, give, Event.accesses, Bump.accesses, Stream.streamCounter,
        List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨-, rfl, rfl⟩ := hacc
      exact .inr ⟨.release, rfl, rfl,
        by simp [Occurrence.owner, hact, preEmission, give, preAgent, Stream.host, Stream.mark, Agent.rankOf]⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups n r.val t.val) := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
      change (k, p, m) ∈ e.event.accesses at hacc
      unfold laneFullGroups k11ExpectedGroups at hg
      by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hg
      all_goals rcases hg with rfl | rfl | rfl | rfl | hg
      all_goals try (rcases hg with rfl | rfl)
      all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
      all_goals (try rcases hxy with hxy | hxy)
      all_goals obtain ⟨hact, hev⟩ := hxy
      all_goals rw [hev] at hacc
      all_goals simp only [entryEmission, postEmission, take, give, w0, s1, w1, s0,
        Event.accesses, Bump.accesses, Stream.streamCounter, phase,
        List.mem_singleton, List.not_mem_nil, Prod.mk.injEq] at hacc
      all_goals first
        | (obtain ⟨-, rfl, rfl⟩ := hacc; exact .inl ⟨_, rfl, rfl⟩)
        | (obtain ⟨-, rfl, rfl⟩ := hacc; exact .inr ⟨_, rfl, rfl, by
            simp [Occurrence.owner, hact, entryEmission, postEmission, take, give,
              laneAgent, Stream.lane, Stream.mark, Agent.rankOf]⟩)

/-- **Data-race freedom (`DRF`)** for `k11BarrierLaunch n w` from any initial state `s`. -/
theorem k11BarrierLaunch_drf (n : Nat) (w : CellWrites) (s : DistState) :
    DRF (k11BarrierLaunch n w) s := by
  intro sched f run race
  obtain ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, hax, hay, _, hnotAtom, _⟩ := race
  have inv := k11BarrierInv_run run
  have h1 := k11_access_atomic inv (List.mem_of_getElem? hx) hax
  have h2 := k11_access_atomic inv (List.mem_of_getElem? hy) hay
  apply hnotAtom
  rcases h1 with ⟨o1, rfl, hreg1⟩ | ⟨o1, rfl, hreg1, hr1⟩
  · rcases h2 with ⟨o2, rfl, _⟩ | ⟨o2, rfl, hreg2, _⟩
    · exact ⟨trivial, trivial⟩
    · rw [hreg1] at hreg2; simp at hreg2
  · rcases h2 with ⟨o2, rfl, hreg2⟩ | ⟨o2, rfl, _, hr2⟩
    · rw [hreg1] at hreg2; simp at hreg2
    · have hrank : x.owner.rankOf = y.owner.rankOf := by
        have h := hr1.symm.trans hr2; simpa using h
      exact ⟨by simp [Scope.covers, hrank], by simp [Scope.covers, hrank]⟩

/-! ## 5. Initialization, Counter Tracking, NoFault, and Safe -/

/-- Initial memory condition for one round of K11 from zeroed flags and zeroed
host-stream handoff words. -/
structure K11Initial (n : Nat) (s : DistState) : Prop where
  flags : ∀ r t : Fin n, (s.cell (flag r.val t.val)).readAs .nat = some 0
  streams : ∀ (r : Fin n) (stg : Bool), (s.cell (Stream.mark r.val stg)).readAs .nat = some 0

private inductive K11Counter (n : Nat) : Counter → Prop where
  | flag (r t : Fin n) : K11Counter n (.word (flag r.val t.val))
  | stream (r : Fin n) (stg : Bool) : K11Counter n (Stream.streamCounter r.val stg)
  | phase (r : Fin n) : K11Counter n (phase r.val)

private def k11Recorded (c : Counter) (h : History) : Nat :=
  Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c

private def k11Tracked (l : Launch P) (m : Machine) (c : Counter) : Prop :=
  m.count? l.initialCount c = some (k11Recorded c m.history)

private def K11ReadyAt (c : Counter) (h : History) : Prop :=
  ∀ (j : Nat) (prog : Agent) (e : Emission) (cmp : Cmp) (target : Nat) (mode : Mode),
    h[j]? = some (.issued prog e) → e.event = .wait c cmp target mode →
      cmp.holds (k11Recorded c (h.take j)) target

private structure K11Clock (n : Nat) (w : CellWrites) (c : Counter)
    (cfg : Config (K11BarrierState n)) : Prop where
  now : k11Tracked (k11BarrierLaunch n w) cfg.toMachine c
  waits : K11ReadyAt c cfg.history

private theorem k11Recorded_snoc_none {c : Counter} {h : History} {x : Occurrence}
    (hx : x.event? = none) : k11Recorded c (h ++ [x]) = k11Recorded c h := by
  simp [k11Recorded, hx]

private theorem k11Recorded_snoc_wait {c : Counter} {h : History} {a b : Agent}
    {d : Counter} {cmp : Cmp} {k : Nat} {m : Mode} {v : AccessValue} :
    k11Recorded c (h ++ [.issued a ⟨b, .wait d cmp k m, v⟩]) = k11Recorded c h := by
  simp [k11Recorded, Occurrence.event?, Counter.value, Event.bump?]

private theorem k11Recorded_snoc_bump {c : Counter} {h : History} {a b : Agent}
    {bm : Bump} {v : AccessValue} :
    k11Recorded c (h ++ [.issued a ⟨b, .bump bm, v⟩]) =
      if bm.counter = c then bm.op.apply (k11Recorded c h) bm.amount else k11Recorded c h := by
  simp [k11Recorded, Occurrence.event?, Counter.value, Event.bump?]

private theorem k11Fire_preserves_tracked {n : Nat} {w : CellWrites} {a : Agent}
    {m final : Machine} {es : List Emission} {vs : List (Option MemCell)} {c : Counter}
    (fg : FireGroup (k11BarrierLaunch n w) a m es final vs)
    (hkind : ∀ x ∈ es, (∃ d cmp k md, x.event = .wait d cmp k md) ∨ ∃ b, x.event = .bump b)
    (htr : k11Tracked (k11BarrierLaunch n w) m c) :
    k11Tracked (k11BarrierLaunch n w) final c := by
  induction fg with
  | nil _ => exact htr
  | @cons s x mem pending v xs final vs _ _ _ fire rest ih =>
    have hkx := hkind x (List.mem_cons_self ..)
    have htr' : k11Tracked (k11BarrierLaunch n w) ⟨mem, s.history ++ [.issued a x], pending⟩ c := by
      rcases hkx with ⟨d, cmp, k, md, hev⟩ | ⟨b, hev⟩
      · cases fire with
        | wait _ _ _ _ _ old read _ =>
          cases c with
          | word p =>
            unfold k11Tracked Machine.count? at htr ⊢
            rw [k11Recorded_snoc_wait]; exact htr
          | phase _ _ | rendezvous _ | delivered _ => rfl
        | _ => simp at hev
      · cases fire with
        | bump _ b old read =>
          cases c with
          | word p =>
            unfold k11Tracked Machine.count? at htr ⊢
            rw [k11Recorded_snoc_bump]
            dsimp only [Machine.count?, k11BarrierLaunch] at htr ⊢
            by_cases hbc : b.counter = .word p
            · simp only [hbc, ↓reduceIte]
              unfold bumpMem
              rw [hbc]
              dsimp only
              rw [w.read_same]
              cases bop : b.op with
              | add =>
                have hold := read bop
                rw [hbc] at hold
                have heq : old = k11Recorded (.word p) s.history :=
                  Option.some.inj (hold.symm.trans htr)
                simp [SignalOp.apply, heq]
              | set => simp [SignalOp.apply]
            · simp only [hbc, ↓reduceIte]
              unfold bumpMem
              cases hbc' : b.counter with
              | word q =>
                have hqp : q ≠ p := fun h => hbc (by rw [hbc', h])
                dsimp only
                rw [w.read_other _ _ _ _ hqp.symm]
                exact htr
              | phase _ _ | rendezvous _ | delivered _ => exact htr
          | phase _ _ | rendezvous _ | delivered _ => rfl
        | discardAdd _ p k md old read =>
          cases c with
          | word q =>
            unfold k11Tracked Machine.count? at htr ⊢
            rw [k11Recorded_snoc_bump]
            dsimp only [k11BarrierLaunch] at htr ⊢
            by_cases hpq : p = q
            · subst hpq
              simp only [↓reduceIte, w.read_same]
              have heq : old = k11Recorded (.word p) s.history :=
                Option.some.inj (read.symm.trans htr)
              simp [SignalOp.apply, heq]
            · simp only [Counter.word.injEq, hpq, ↓reduceIte]
              rw [w.read_other _ _ _ _ (Ne.symm hpq)]
              exact htr
          | phase _ _ | rendezvous _ | delivered _ => rfl
        | _ => simp at hev
    exact ih (fun y hy => hkind y (List.mem_cons_of_mem _ hy)) htr'

private theorem k11Fire_preserves_clock {n : Nat} {w : CellWrites} {a : Agent}
    {m final : Machine} {es : List Emission} {vs : List (Option MemCell)} {c : Counter}
    (fg : FireGroup (k11BarrierLaunch n w) a m es final vs)
    (hkind : ∀ x ∈ es, (∃ d cmp k md, x.event = .wait d cmp k md) ∨ ∃ b, x.event = .bump b)
    (htr : k11Tracked (k11BarrierLaunch n w) m c)
    (hwt : K11ReadyAt c m.history) :
    k11Tracked (k11BarrierLaunch n w) final c ∧ K11ReadyAt c final.history := by
  induction fg with
  | nil _ => exact ⟨htr, hwt⟩
  | @cons s x mem pending v xs final vs hacc hfree hnf fire rest ih =>
    have hkx := hkind x (List.mem_cons_self ..)
    have hfg1 : FireGroup (k11BarrierLaunch n w) a s [x]
        ⟨mem, s.history ++ [.issued a x], pending⟩ [v] :=
      .cons hacc hfree hnf fire (.nil _)
    have htr' : k11Tracked (k11BarrierLaunch n w) ⟨mem, s.history ++ [.issued a x], pending⟩ c :=
      k11Fire_preserves_tracked hfg1 (fun y hy => by simp at hy; subst hy; exact hkx) htr
    have hwt' : K11ReadyAt c (s.history ++ [.issued a x]) := by
      intro j prog e cmp target mode atJ hev
      by_cases hj : j < s.history.length
      · rw [List.getElem?_append_left hj] at atJ
        rw [List.take_append_of_le_length (Nat.le_of_lt hj)]
        exact hwt j prog e cmp target mode atJ hev
      · have hj' : j = s.history.length := by
          have hlt := (List.getElem?_eq_some_iff.mp atJ).1
          simp only [List.length_append, List.length_singleton] at hlt; omega
        subst hj'
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at atJ
        simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.issued.injEq] at atJ
        obtain ⟨rfl, rfl⟩ := atJ
        rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
        cases fire with
        | wait _ c' _ _ _ old read enabled =>
          simp only [Event.wait.injEq] at hev
          obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
          have heq : old = k11Recorded c' s.history := Option.some.inj (read.symm.trans htr)
          rwa [← heq]
        | _ => simp at hev
    exact ih (fun y hy => hkind y (List.mem_cons_of_mem _ hy)) htr' hwt'

private theorem laneGroup_sync {n : Nat} {r : Fin n} {t : Fin 128} {g : BarrierGroup}
    (hg : g ∈ laneFullGroups n r.val t.val) :
    ∀ x ∈ g.1 :: g.2,
      x.actor = laneAgent r.val t.val ∧ x.data = .noValue ∧
      ((∃ c cmp k m, x.event = .wait c cmp k m ∧ K11Counter n c) ∨
       (∃ b, x.event = .bump b ∧ K11Counter n b.counter)) := by
  intro x hx
  unfold laneFullGroups k11ExpectedGroups at hg
  by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
    List.mem_cons, List.not_mem_nil, or_false] at hg
  all_goals rcases hg with rfl | rfl | rfl | rfl | hg
  all_goals try (rcases hg with rfl | rfl)
  all_goals simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  all_goals rcases hx with rfl | rfl
  all_goals first
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, .stream r Bool.false⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, .stream r Bool.true⟩⟩
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, .phase r⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, .phase r⟩⟩
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, .flag ⟨t.val, act⟩ r⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, .flag ⟨t.val, act⟩ r⟩⟩
    | exact ⟨rfl, rfl, .inl ⟨_, _, _, _, rfl, .flag r ⟨t.val, act⟩⟩⟩
    | exact ⟨rfl, rfl, .inr ⟨_, rfl, .flag r ⟨t.val, act⟩⟩⟩

private theorem k11Clock_initial {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {c : Counter} (hc : K11Counter n c) :
    K11Clock n w c ((k11BarrierLaunch n w).initial s) := by
  refine ⟨?_, fun j prog e cmp target mode atJ => by simp [Launch.initial] at atJ⟩
  cases hc with
  | flag r t => simpa [k11Tracked, Machine.count?, Launch.initial, k11Recorded] using init.flags r t
  | stream r stg => simpa [k11Tracked, Machine.count?, Launch.initial, k11Recorded] using init.streams r stg
  | phase r => rfl

private theorem k11Clock_step {n : Nat} {w : CellWrites}
    {cfg cfg' : Config (K11BarrierState n)} {ch : Choice} {c : Counter}
    (inv : K11BarrierInv n cfg) (clk : K11Clock n w c cfg)
    (mv : step (k11BarrierLaunch n w) cfg ch cfg') :
    K11Clock n w c cfg' := by
  have inv' := k11BarrierInv_step inv mv
  cases mv with
  | @segment a st seg mem atPC code owner _ success =>
    have hfoot : seg.reads cfg.mem = ∅ ∧ seg.writes cfg.mem = ∅ :=
      (inv'.histOwn _ (by simp)).2.1 a _ _ rfl
    have hcell : ∀ p, mem.cell p = cfg.mem.cell p := by
      intro p
      exact (k11BarrierLaunch_footprints n w a st).frame cfg.mem mem (code ▸ success) p
        (by rw [← code, hfoot.2]; exact Set.notMem_empty p)
    refine ⟨?_, ?_⟩
    · have hrec : k11Recorded c (cfg.history ++ [.segment a (seg.reads cfg.mem) (seg.writes cfg.mem)]) =
          k11Recorded c cfg.history := k11Recorded_snoc_none rfl
      have hnow := clk.now
      unfold k11Tracked Machine.count? at hnow ⊢
      rw [hrec]
      cases c with
      | word p => simpa [hcell p] using hnow
      | phase _ _ | rendezvous _ | delivered _ => simpa [Machine.trace, Occurrence.event?] using hnow
    · intro j prog e cmp target mode atJ hev
      by_cases hj : j < cfg.history.length
      · rw [List.getElem?_append_left hj] at atJ
        rw [List.take_append_of_le_length (Nat.le_of_lt hj)]
        exact clk.waits j prog e cmp target mode atJ hev
      · have hj' : j = cfg.history.length := by
          have hlt := (List.getElem?_eq_some_iff.mp atJ).1
          simp only [List.length_append, List.length_singleton] at hlt; omega
        subst hj'
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at atJ
        simp at atJ
  | @fire a h tl k final vals atPC _ events =>
    have hkind : ∀ x ∈ h :: tl, (∃ d cmp m md, x.event = .wait d cmp m md) ∨ ∃ b, x.event = .bump b := by
      rcases inv.live a (by simp [atPC]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
      · obtain ⟨_, _, _, hpc⟩ := inv.preInv r
        rw [atPC] at hpc
        obtain ⟨_, rfl, rfl, _⟩ := hpc
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        exact .inr ⟨_, rfl⟩
      · obtain ⟨_, _, _, hpc⟩ := inv.laneInv r t
        rw [atPC] at hpc
        intro x hx
        rcases (laneGroup_sync (List.mem_of_getElem? hpc.1) x hx).2.2 with ⟨d, cmp, m, md, h, _⟩ | ⟨b, h, _⟩
        · exact .inl ⟨d, cmp, m, md, h⟩
        · exact .inr ⟨b, h⟩
    obtain ⟨hn, hw⟩ := k11Fire_preserves_clock events hkind clk.now clk.waits
    exact ⟨hn, hw⟩
  | @deliver pre post o =>
    rename_i outstanding _ _ _ _ _ _
    rw [inv.pending] at outstanding; simp at outstanding

private theorem k11Clock_run {n : Nat} {w : CellWrites} {s : DistState} {sched f}
    (init : K11Initial n s)
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f)
    {c : Counter} (hc : K11Counter n c) :
    K11Clock n w c f := by
  have go : ∀ {cfg cfg' : Config (K11BarrierState n)} {cs},
      Run (k11BarrierLaunch n w) cfg cs cfg' → K11BarrierInv n cfg → K11Clock n w c cfg →
        K11Clock n w c cfg' := by
    intro cfg cfg' cs r
    induction r with
    | nil => intro _ clk; exact clk
    | cons first _ ih => intro inv clk; exact ih (k11BarrierInv_step inv first) (k11Clock_step inv clk first)
  exact go run (k11BarrierInv_initial n w s) (k11Clock_initial init hc)

private theorem k11_event_accessible {n : Nat} {a : Agent} {e : Emission}
    (he : e.actor = a ∧
      ((∃ c cmp k m, e.event = .wait c cmp k m ∧ K11Counter n c) ∨
       (∃ b, e.event = .bump b ∧ K11Counter n b.counter))) :
    e.event.AccessibleBy (fun _ => Bool.true) e.actor := by
  intro kd q md hit
  rcases he.2 with ⟨c, cmp, k, m, hev, hc⟩ | ⟨b, hev, hc⟩
  · rw [hev] at hit
    cases hc with
    | flag r t =>
      simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hit
      obtain ⟨-, rfl, -⟩ := hit
      exact ⟨trivial, .inr rfl⟩
    | stream r stg =>
      simp only [Event.accesses, Stream.streamCounter, List.mem_singleton, Prod.mk.injEq] at hit
      obtain ⟨-, rfl, -⟩ := hit
      exact ⟨trivial, .inr rfl⟩
    | phase r => simp [Event.accesses, phase] at hit
  · rw [hev] at hit
    cases b with | mk bc bop bamt bmd =>
    cases hc with
    | flag r t =>
      cases bop <;> simp only [Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hit
      all_goals obtain ⟨-, rfl, -⟩ := hit; exact ⟨trivial, .inr rfl⟩
    | stream r stg =>
      cases bop <;> simp only [Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hit
      all_goals obtain ⟨-, rfl, -⟩ := hit; exact ⟨trivial, .inr rfl⟩
    | phase r => simp [Event.accesses, Bump.accesses] at hit

private theorem k11_groupsProgress {n : Nat} {w : CellWrites} {a : Agent}
    (xs : List Emission) (m : Machine) (hp : m.pending = []) (hq : Quiet m.history)
    (hgood : ∀ x ∈ xs, x.actor = a ∧ x.data = .noValue ∧
      ((∃ c cmp k md, x.event = .wait c cmp k md ∧ K11Counter n c) ∨
       (∃ b, x.event = .bump b ∧ K11Counter n b.counter)))
    (htr : ∀ c, K11Counter n c → k11Tracked (k11BarrierLaunch n w) m c) :
    (∃ f vs, FireGroup (k11BarrierLaunch n w) a m xs f vs) ∨
      BlockedGroup (k11BarrierLaunch n w) a m xs := by
  induction xs generalizing m with
  | nil => exact .inl ⟨_, [], .nil _⟩
  | cons x tail ih =>
    have gx := hgood x (List.mem_cons_self ..)
    have hacc : x.event.AccessibleBy (k11BarrierLaunch n w).symm x.actor :=
      k11_event_accessible ⟨gx.1, gx.2.2⟩
    have hfree : ∀ k p md, (k, p, md) ∈ x.event.accesses → ¬ InFlight m.trace p :=
      fun _ p _ _ => quiet_free hq p
    have hnf : ¬ PendingFence m x := by simp [PendingFence, hp]
    have hnext : ∀ {mem v}, Fire (k11BarrierLaunch n w) m x mem m.pending v →
        (∃ f vs, FireGroup (k11BarrierLaunch n w) a m (x :: tail) f vs) ∨
          BlockedGroup (k11BarrierLaunch n w) a m (x :: tail) := by
      intro mem v fire
      let m' : Machine := ⟨mem, m.history ++ [.issued a x], m.pending⟩
      have hq' : Quiet m'.history := by
        intro ae hae tf he
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        rcases List.mem_append.mp ho with ho | ho
        · exact hq ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
        · simp only [List.mem_singleton] at ho; subst ho
          simp only [Occurrence.event?, Option.some.injEq] at heo
          rw [← heo] at he
          rcases gx.2.2 with ⟨_, _, _, _, hev, _⟩ | ⟨_, hev, _⟩ <;> rw [hev] at he <;> cases he
      have htr' : ∀ c, K11Counter n c → k11Tracked (k11BarrierLaunch n w) m' c := by
        intro c hc
        have hfg1 : FireGroup (k11BarrierLaunch n w) a m [x] m' [v] :=
          .cons hacc hfree hnf fire (.nil _)
        have hkx : ∀ y ∈ [x], (∃ d cmp k md, y.event = .wait d cmp k md) ∨ ∃ b, y.event = .bump b := by
          intro y hy; simp only [List.mem_singleton] at hy; subst hy
          rcases gx.2.2 with ⟨d, cmp, k, md, h, _⟩ | ⟨b, h, _⟩
          · exact .inl ⟨d, cmp, k, md, h⟩
          · exact .inr ⟨b, h⟩
        exact k11Fire_preserves_tracked hfg1 hkx (htr c hc)
      rcases ih m' hp hq' (fun y hy => hgood y (List.mem_cons_of_mem _ hy)) htr' with
        ⟨f, vs, exec⟩ | ⟨pre, b, post, mid, vs, elems, ran, blocked⟩
      · exact .inl ⟨f, v :: vs, .cons hacc hfree hnf fire exec⟩
      · exact .inr ⟨x :: pre, b, post, mid, v :: vs, by rw [elems]; rfl,
          .cons hacc hfree hnf fire ran, blocked⟩
    rcases x with ⟨actor, evt, tag⟩
    obtain ⟨rfl, rfl, hcase⟩ := gx
    rcases hcase with ⟨c, cmp, k, md, rfl, hc⟩ | ⟨b, rfl, hc⟩
    · have hread := htr c hc
      by_cases holds : cmp.holds (k11Recorded c m.history) k
      · exact hnext (.wait _ _ _ _ _ _ hread holds)
      · exact .inr ⟨[], _, tail, m, [], rfl, .nil _, hacc, hfree,
          .inr ⟨c, cmp, k, md, k11Recorded c m.history, rfl, rfl, hread, holds⟩⟩
    · exact hnext (.bump _ _ _ (fun _ => htr b.counter hc))

private theorem k11_ready_segment_runs {n : Nat} {w : CellWrites}
    {c : Config (K11BarrierState n)} (inv : K11BarrierInv n c)
    {a : Agent} {st : K11BarrierState n} (atPC : c.pc a = some (.ready st)) :
    ∃ next, step (k11BarrierLaunch n w) c (.agent a) next := by
  have hq := k11BarrierInv_quiet inv
  rcases inv.live a (by simp [atPC]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
  · have hseg : ((k11BarrierLaunch n w).program (preAgent r.val)).segment st =
        noopSeg (preAgent r.val) := by
      simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
    refine ⟨_, @step.segment _ (k11BarrierLaunch n w) c (preAgent r.val) st _ c.mem atPC
      rfl (by rw [hseg]; rfl) (fun p hp => by rw [hseg] at hp; simp [noopSeg] at hp)
      (by rw [hseg]; rfl)⟩
  · obtain ⟨j, hj, htr, hpc⟩ := inv.laneInv r t
    rw [atPC] at hpc
    cases st with
    | pre _ => exact False.elim hpc
    | laneEntry r' t' =>
      have hseg : ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).segment (.laneEntry r' t') =
          noopSeg (laneAgent r.val t.val) := by
        simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
      refine ⟨_, @step.segment _ (k11BarrierLaunch n w) c (laneAgent r.val t.val) _ _ c.mem atPC
        rfl (by rw [hseg]; rfl) (fun p hp => by rw [hseg] at hp; simp [noopSeg] at hp)
        (by rw [hseg]; rfl)⟩
    | done b =>
      have hseg : ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).segment (.done b) =
          noopSeg (laneAgent r.val t.val) := by
        simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
      refine ⟨_, @step.segment _ (k11BarrierLaunch n w) c (laneAgent r.val t.val) _ _ c.mem atPC
        rfl (by rw [hseg]; rfl) (fun p hp => by rw [hseg] at hp; simp [noopSeg] at hp)
        (by rw [hseg]; rfl)⟩
    | laneCursor r' t' cur hreach =>
      obtain ⟨rfl, rfl, h1, h2, s₀, fuel, agree, cuts⟩ := hpc
      have hprep_s0 : ∃ prep, cur.prepare (sourceArgs n r'.val t'.val) s₀ = some prep ∧
          prep.evaluated.code.all stmtWriteFreeBool = Bool.true := by
        cases fuel with
        | zero =>
          unfold cursorCuts at cuts
          obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
          obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
          exact ⟨prep, hp, by simpa [guard] using hwf⟩
        | succ f =>
          unfold cursorCuts at cuts
          obtain ⟨prep, hp, cuts⟩ := Option.bind_eq_some_iff.mp cuts
          obtain ⟨_, hwf, _⟩ := Option.bind_eq_some_iff.mp cuts
          exact ⟨prep, hp, by simpa [guard] using hwf⟩
      obtain ⟨prep, hprep, hwf⟩ := hprep_s0
      obtain ⟨prep', hprep', _, hcode, _, enter⟩ :=
        prepare_agree (sourceArgs_byteRangeRespects n r'.val t'.val) hreach.readFree agree hprep
      have runs := Cursor.prepare_code_runs hprep' enter
      have hent : enterDist (sourceArgs n r'.val t'.val) cur c.mem = some c.mem := by
        simp [enterDist, hreach.readFree.1]
      have hseg : ((k11BarrierLaunch n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach) =
          (agentProgramLocal (sourceArgs n r'.val t'.val)).segment cur := by
        simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r'.isLt, t'.isLt]
      have hrun : (((k11BarrierLaunch n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach)).run c.mem =
          some (c.mem.setView (laneAgent r'.val t'.val) prep'.evaluated.state) := by
        rw [hseg]; unfold agentProgramLocal; dsimp only
        have hpl : prepareLocal (sourceArgs n r'.val t'.val) cur c.mem = some prep' := hprep'
        rw [hpl, hent]
        change (stepStmts prep'.evaluated.code (c.mem.view (laneAgent r'.val t'.val))).map
          (c.mem.setView (laneAgent r'.val t'.val)) = _
        rw [runs]; rfl
      have hempty : (((k11BarrierLaunch n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach)).reads c.mem = ∅ ∧
          (((k11BarrierLaunch n w).program (laneAgent r'.val t'.val)).segment
          (.laneCursor r' t' cur hreach)).writes c.mem = ∅ := by
        rw [hseg]; unfold agentProgramLocal; dsimp only
        have hpl : prepareLocal (sourceArgs n r'.val t'.val) cur c.mem = some prep' := hprep'
        rw [hpl, hent]; dsimp only
        constructor
        · ext p
          have hrf := (Cursor.prepare_readFree hreach.readFree hprep').1
            (c.mem.view (sourceArgs n r'.val t'.val).agent)
          simp [Segment.ofStmts, hrf]
        · exact ofStmts_writes_empty_of_bool _ (hcode ▸ hwf) c.mem
      refine ⟨_, @step.segment _ (k11BarrierLaunch n w) c (laneAgent r'.val t'.val) _ _ _ atPC
        rfl (by rw [hseg]; rfl)
        (fun p hp => by rw [hempty.1, hempty.2] at hp; simp at hp) hrun⟩

/-- **Fault freedom (`¬ Fault`)** on every reachable prefix of `k11BarrierLaunch n w`
from any zero-initialized state `K11Initial n s`. -/
theorem k11BarrierLaunch_noFault (n : Nat) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f) :
    ¬ Fault (k11BarrierLaunch n w) f := by
  have inv := k11BarrierInv_run run
  rintro (⟨a, cur, atPC, stuck, notBlocked⟩ | ⟨o, ho, _⟩)
  · cases cur with
    | ready st => exact stuck (k11_ready_segment_runs inv atPC)
    | waiting h tl k =>
      have hgood : ∀ x ∈ h :: tl, x.actor = a ∧ x.data = .noValue ∧
          ((∃ c cmp m md, x.event = .wait c cmp m md ∧ K11Counter n c) ∨
           (∃ b, x.event = .bump b ∧ K11Counter n b.counter)) := by
        rcases inv.live a (by simp [atPC]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
        · obtain ⟨_, _, _, hpc⟩ := inv.preInv r
          rw [atPC] at hpc
          obtain ⟨_, rfl, rfl, _⟩ := hpc
          intro x hx; simp only [List.mem_singleton] at hx; subst hx
          exact ⟨rfl, rfl, .inr ⟨_, rfl, .stream r Bool.false⟩⟩
        · obtain ⟨_, _, _, hpc⟩ := inv.laneInv r t
          rw [atPC] at hpc
          exact laneGroup_sync (List.mem_of_getElem? hpc.1)
      have hown : ∀ x ∈ h :: tl, x.actor.within a := fun x hx => by
        rw [(hgood x hx).1]; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
      rcases k11_groupsProgress (h :: tl) f.toMachine inv.pending (k11BarrierInv_quiet inv)
          hgood (fun c hc => (k11Clock_run init run hc).now) with ⟨after, vs, exec⟩ | blocked
      · exact stuck ⟨_, .fire atPC hown exec⟩
      · exact notBlocked ⟨hown, blocked⟩
  · rw [inv.pending] at ho; cases ho

/-- **`Safe` (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`)** for `k11BarrierLaunch n w`. -/
theorem k11BarrierLaunch_safe (n : Nat) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) : Safe (k11BarrierLaunch n w) s :=
  ⟨k11BarrierLaunch_sound n w, k11BarrierLaunch_drf n w s,
    fun _ _ run => k11BarrierLaunch_noFault n w init run⟩

/-! ## 6. Happens-before and zeroed-flag postcondition -/

/-- CTA barrier arrival emission of lane `(r, t)` on rank `r`'s 128-thread CTA. -/
def ctaArriveEmission (r t : Nat) : Emission :=
  ⟨laneAgent r t, .bump ⟨phase r, .add, 1, .atomic .cta .release⟩, .noValue⟩

/-- CTA barrier exit wait emission of lane `(r, t)` on rank `r`'s 128-thread CTA. -/
def ctaExitEmission (r t : Nat) : Emission :=
  ⟨laneAgent r t, .wait (phase r) .ge 128 (.atomic .cta .acquire), .noValue⟩

private def issuedIdx (h : History) (a : Agent) (i : Nat) : Nat :=
  ((h.take i).filterMap Occurrence.event?).countP (fun y => decide (y.1 = a))

private theorem countP_filterMap_append {α β : Type} (f : α → Option β) (p : β → Bool)
    (l₁ l₂ : List α) :
    ((l₁ ++ l₂).filterMap f).countP p = (l₁.filterMap f).countP p + (l₂.filterMap f).countP p := by
  rw [List.filterMap_append, List.countP_append]

private theorem filter_getElem?_of_history {h : History} {a : Agent} {i : Nat} {e : Emission}
    (hi : h[i]? = some (.issued a e)) (hact : e.actor = a) :
    ((h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)))[issuedIdx h a i]? =
      some (a, e.event) := by
  induction h generalizing i with
  | nil => simp at hi
  | cons o rest ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
      simp [issuedIdx, Occurrence.event?, hact]
    | succ i =>
      simp only [List.getElem?_cons_succ] at hi
      have hih := ih hi
      cases o with
      | segment _ _ _ =>
        simpa [issuedIdx, Occurrence.event?] using hih
      | issued b e' =>
        by_cases hb : e'.actor = a
        · simpa [issuedIdx, Occurrence.event?, hb] using hih
        · simpa [issuedIdx, Occurrence.event?, hb] using hih
      | delivered b t st =>
        by_cases hb : b = a
        · simpa [issuedIdx, Occurrence.event?, hb] using hih
        · simpa [issuedIdx, Occurrence.event?, hb] using hih

private theorem issued_of_filter_getElem? {h : History} {a : Agent} {k : Nat} {ev : Event}
    (hactOnly : ∀ o ∈ h, o.event? = some (a, ev) → ∃ e, o = .issued a e ∧ e.actor = a ∧ e.event = ev)
    (hk : ((h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)))[k]? = some (a, ev)) :
    ∃ i e, h[i]? = some (.issued a e) ∧ e.actor = a ∧ e.event = ev ∧ issuedIdx h a i = k := by
  induction h generalizing k with
  | nil => simp at hk
  | cons o rest ih =>
    have hactRest : ∀ o' ∈ rest, o'.event? = some (a, ev) →
        ∃ e, o' = .issued a e ∧ e.actor = a ∧ e.event = ev :=
      fun o' ho' => hactOnly o' (List.mem_cons_of_mem _ ho')
    cases ho : o.event? with
    | none =>
      simp only [List.filterMap_cons, ho] at hk
      obtain ⟨i, e, hi, hact, hev, hidx⟩ := ih hactRest hk
      exact ⟨i + 1, e, hi, hact, hev, by simpa [issuedIdx, ho] using hidx⟩
    | some ae =>
      simp only [List.filterMap_cons, ho, List.filter_cons] at hk
      by_cases ha : ae.1 = a
      · simp only [ha, decide_true, ↓reduceIte] at hk
        cases k with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk
          have hoe : o.event? = some (a, ev) := by rw [ho, hk]
          obtain ⟨e, rfl, hact, hev⟩ := hactOnly o (List.mem_cons_self ..) hoe
          exact ⟨0, e, rfl, hact, hev, rfl⟩
        | succ k =>
          simp only [List.getElem?_cons_succ] at hk
          obtain ⟨i, e, hi, hact, hev, hidx⟩ := ih hactRest hk
          exact ⟨i + 1, e, hi, hact, hev, by simp only [issuedIdx] at hidx ⊢; simp [ho, ha, hidx]⟩
      · simp only [ha, decide_false, Bool.false_eq_true, ↓reduceIte] at hk
        obtain ⟨i, e, hi, hact, hev, hidx⟩ := ih hactRest hk
        exact ⟨i + 1, e, hi, hact, hev, by simp only [issuedIdx] at hidx ⊢; simp [ho, ha, hidx]⟩

private theorem issuedIdx_lt_of_lt {h : History} {a : Agent} {i j : Nat} {e₁ e₂ : Emission}
    (hi : h[i]? = some (.issued a e₁)) (hj : h[j]? = some (.issued a e₂))
    (ha₁ : e₁.actor = a) (_ha₂ : e₂.actor = a) (hlt : i < j) :
    issuedIdx h a i < issuedIdx h a j := by
  induction h generalizing i j with
  | nil => simp at hi
  | cons o rest ih =>
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
        simp only [issuedIdx, List.take_zero, List.filterMap_nil, List.countP_nil,
          List.take_succ_cons, List.filterMap_cons, Occurrence.event?, List.countP_cons,
          ha₁, decide_true, ↓reduceIte]
        omega
    | succ i =>
      cases j with
      | zero => omega
      | succ j =>
        simp only [List.getElem?_cons_succ] at hi hj
        have hih := ih hi hj (by omega)
        simp only [issuedIdx] at hih ⊢
        cases ho : o.event? with
        | none => simpa [ho] using hih
        | some ae =>
          by_cases hb : ae.1 = a <;> simp [ho, hb] <;> omega

private theorem lt_of_issuedIdx_lt {h : History} {a : Agent} {i j : Nat} {e₁ e₂ : Emission}
    (hi : h[i]? = some (.issued a e₁)) (hj : h[j]? = some (.issued a e₂))
    (ha₁ : e₁.actor = a) (ha₂ : e₂.actor = a)
    (hlt : issuedIdx h a i < issuedIdx h a j) : i < j := by
  by_contra hge
  rcases Nat.lt_or_eq_of_le (Nat.le_of_not_lt hge) with hji | rfl
  · have := issuedIdx_lt_of_lt hj hi ha₂ ha₁ hji; omega
  · omega

private theorem eq_of_issuedIdx_eq {h : History} {a : Agent} {i j : Nat} {e₁ e₂ : Emission}
    (hi : h[i]? = some (.issued a e₁)) (hj : h[j]? = some (.issued a e₂))
    (ha₁ : e₁.actor = a) (ha₂ : e₂.actor = a)
    (heq : issuedIdx h a i = issuedIdx h a j) : i = j := by
  rcases Nat.lt_trichotomy i j with hlt | rfl | hgt
  · have := issuedIdx_lt_of_lt hi hj ha₁ ha₂ hlt; omega
  · rfl
  · have := issuedIdx_lt_of_lt hj hi ha₂ ha₁ hgt; omega

private theorem prefix_getElem? {α : Type} {l₁ l₂ : List α} {k : Nat} {x : α}
    (hp : l₁ <+: l₂) (hk : l₁[k]? = some x) : l₂[k]? = some x := by
  obtain ⟨rest, rfl⟩ := hp
  have hlt := (List.getElem?_eq_some_iff.mp hk).1
  rwa [List.getElem?_append_left hlt]

private theorem groupEntries_take_prefix (gs : List BarrierGroup) (j : Nat) :
    groupEntries (gs.take j) <+: groupEntries gs := by
  refine ⟨groupEntries (gs.drop j), ?_⟩
  rw [groupEntries, groupEntries, groupEntries, ← List.flatMap_append, List.take_append_drop]

private def eventTag : Event → Nat
  | .wait (.word _) .ge _ _ => 1
  | .wait (.word _) .eq 0 _ => 2
  | .bump ⟨.word _, .set, 1, _⟩ => 3
  | .wait (.word _) .eq 1 _ => 4
  | .bump ⟨.word _, .set, 0, _⟩ => 5
  | .bump ⟨.phase _ _, .add, _, _⟩ => 6
  | .wait (.phase _ _) _ _ _ => 7
  | .bump ⟨.word _, .add, _, _⟩ => 8
  | _ => 0

private theorem laneFull_active_tags (n r t : Nat) (act : t < n) :
    (groupEntries (laneFullGroups n r t)).map (fun y => eventTag y.2) =
      [1, 2, 3, 4, 5, 6, 7, 8] := by
  simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, entryEmission, postEmission,
    take, give, w0, s1, w1, s0, eventTag, phase, Stream.streamCounter]

private theorem laneFull_inactive_tags (n r t : Nat) (inact : ¬ t < n) :
    (groupEntries (laneFullGroups n r t)).map (fun y => eventTag y.2) = [1, 6, 7, 8] := by
  simp [laneFullGroups, k11ExpectedGroups, inact, groupEntries, entryEmission, postEmission,
    take, give, eventTag, phase, Stream.streamCounter]

private theorem lane_issuedIdx_active {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) (t : Fin 128) (act : t.val < n)
    {i : Nat} {e : Emission} (hi : c.history[i]? = some (.issued (laneAgent r.val t.val) e)) :
    let k := issuedIdx c.history (laneAgent r.val t.val) i
    match eventTag e.event with
    | 1 => k = 0 | 2 => k = 1 | 3 => k = 2 | 4 => k = 3
    | 5 => k = 4 | 6 => k = 5 | 7 => k = 6 | 8 => k = 7 | _ => True := by
  have hact : e.actor = laneAgent r.val t.val :=
    (inv.histOwn _ (List.mem_of_getElem? hi)).1 _ rfl
  obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
  have hfg := filter_getElem?_of_history hi hact
  change (c.trace.filter _)[_]? = _ at hfg
  rw [htr] at hfg
  have hfull := prefix_getElem? (groupEntries_take_prefix (laneFullGroups n r.val t.val) j) hfg
  have hmap := congrArg (Option.map (fun y : Agent × Event => eventTag y.2)) hfull
  rw [← List.getElem?_map, laneFull_active_tags n r.val t.val act] at hmap
  generalize issuedIdx c.history (laneAgent r.val t.val) i = k at hmap ⊢
  have hlt : k < 8 := (List.getElem?_eq_some_iff.mp hmap).1
  interval_cases k <;>
    simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.map_some, Option.some.injEq] at hmap <;>
    rw [← hmap]

private theorem lane_issuedIdx_inactive {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) (t : Fin 128) (inact : ¬ t.val < n)
    {i : Nat} {e : Emission} (hi : c.history[i]? = some (.issued (laneAgent r.val t.val) e)) :
    let k := issuedIdx c.history (laneAgent r.val t.val) i
    match eventTag e.event with
    | 1 => k = 0 | 6 => k = 1 | 7 => k = 2 | 8 => k = 3 | _ => True := by
  have hact : e.actor = laneAgent r.val t.val :=
    (inv.histOwn _ (List.mem_of_getElem? hi)).1 _ rfl
  obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
  have hfg := filter_getElem?_of_history hi hact
  change (c.trace.filter _)[_]? = _ at hfg
  rw [htr] at hfg
  have hfull := prefix_getElem? (groupEntries_take_prefix (laneFullGroups n r.val t.val) j) hfg
  have hmap := congrArg (Option.map (fun y : Agent × Event => eventTag y.2)) hfull
  rw [← List.getElem?_map, laneFull_inactive_tags n r.val t.val inact] at hmap
  generalize issuedIdx c.history (laneAgent r.val t.val) i = k at hmap ⊢
  have hlt : k < 4 := (List.getElem?_eq_some_iff.mp hmap).1
  interval_cases k <;>
    simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.map_some, Option.some.injEq] at hmap <;>
    rw [← hmap]

private theorem k11_issued_of_event {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) {o : Occurrence} (ho : o ∈ c.history) {a : Agent} {ev : Event}
    (he : o.event? = some (a, ev)) :
    ∃ e, o = .issued a e ∧ e.actor = a ∧ e.event = ev ∧ e.data = .noValue := by
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at he
  | delivered _ _ _ =>
    rcases inv.histActor _ ho with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued prog e =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
    have hown := (inv.histOwn _ ho).1 prog rfl
    have hnv := (inv.histOwn _ ho).2.2 prog e rfl
    have hprog : prog = a := hown.symm.trans he.1
    subst hprog
    exact ⟨e, rfl, he.1, he.2, hnv⟩

private theorem emission_eq_of_fields {e₁ e₂ : Emission}
    (ha : e₁.actor = e₂.actor) (he : e₁.event = e₂.event) (hd : e₁.data = e₂.data) :
    e₁ = e₂ := by
  cases e₁; cases e₂; cases ha; cases he; cases hd; rfl

private theorem lane_earlier_issued {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) (t : Fin 128)
    {jIdx : Nat} {e₂ : Emission}
    (hj : c.history[jIdx]? = some (.issued (laneAgent r.val t.val) e₂))
    {k : Nat} {e₁ : Emission}
    (hact₁ : e₁.actor = laneAgent r.val t.val) (hnv₁ : e₁.data = .noValue)
    (hatk : (groupEntries (laneFullGroups n r.val t.val))[k]? = some (laneAgent r.val t.val, e₁.event))
    (hklt : k < issuedIdx c.history (laneAgent r.val t.val) jIdx) :
    ∃ iIdx < jIdx,
      c.history[iIdx]? = some (.issued (laneAgent r.val t.val) e₁) ∧
      issuedIdx c.history (laneAgent r.val t.val) iIdx = k := by
  have hact₂ : e₂.actor = laneAgent r.val t.val :=
    (inv.histOwn _ (List.mem_of_getElem? hj)).1 _ rfl
  obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
  have hfg := filter_getElem?_of_history hj hact₂
  have hlen : issuedIdx c.history (laneAgent r.val t.val) jIdx <
      ((c.history.filterMap Occurrence.event?).filter (fun y => decide (y.1 = laneAgent r.val t.val))).length :=
    (List.getElem?_eq_some_iff.mp hfg).1
  have hklen : k < ((c.history.filterMap Occurrence.event?).filter (fun y => decide (y.1 = laneAgent r.val t.val))).length :=
    lt_trans hklt hlen
  have hget := List.getElem?_eq_getElem hklen
  have hpref : (c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val))) <+:
      groupEntries (laneFullGroups n r.val t.val) := by
    rw [htr]; exact groupEntries_take_prefix _ j
  have hmatch := prefix_getElem? hpref hget
  rw [hatk, Option.some.injEq] at hmatch
  rw [← hmatch] at hget
  obtain ⟨iIdx, e', hi, ha', he', hidx'⟩ :=
    issued_of_filter_getElem?
      (fun o ho hoe => by
        obtain ⟨e, rfl, h1, h2, _⟩ := k11_issued_of_event inv ho hoe
        exact ⟨e, rfl, h1, h2⟩)
      hget
  have hnv' := (inv.histOwn _ (List.mem_of_getElem? hi)).2.2 _ _ rfl
  have heq : e' = e₁ := emission_eq_of_fields (ha'.trans hact₁.symm) he' (hnv'.trans hnv₁.symm)
  subst heq
  exact ⟨iIdx, lt_of_issuedIdx_lt hi hj ha' hact₂ (hidx'.trans_lt hklt), hi, hidx'⟩

private theorem lane_complete_issued {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (done : Complete c) (r : Fin n) (t : Fin 128)
    {k : Nat} {e : Emission}
    (hact : e.actor = laneAgent r.val t.val) (hnv : e.data = .noValue)
    (hatk : (groupEntries (laneFullGroups n r.val t.val))[k]? = some (laneAgent r.val t.val, e.event)) :
    ∃ iIdx, c.history[iIdx]? = some (.issued (laneAgent r.val t.val) e) ∧
      issuedIdx c.history (laneAgent r.val t.val) iIdx = k := by
  obtain ⟨j, _, htr, hpc⟩ := inv.laneInv r t
  rw [done.1 (laneAgent r.val t.val)] at hpc
  subst hpc
  rw [List.take_length] at htr
  have hk : ((c.history.filterMap Occurrence.event?).filter (fun y => decide (y.1 = laneAgent r.val t.val)))[k]? =
      some (laneAgent r.val t.val, e.event) := by
    change (c.trace.filter _)[k]? = _; rw [htr]; exact hatk
  obtain ⟨iIdx, e', hi, ha', he', hidx'⟩ :=
    issued_of_filter_getElem?
      (fun o ho hoe => by
        obtain ⟨e₀, rfl, h1, h2, _⟩ := k11_issued_of_event inv ho hoe
        exact ⟨e₀, rfl, h1, h2⟩)
      hk
  have hnv' := (inv.histOwn _ (List.mem_of_getElem? hi)).2.2 _ _ rfl
  have heq : e' = e := emission_eq_of_fields (ha'.trans hact.symm) he' (hnv'.trans hnv.symm)
  subst heq
  exact ⟨iIdx, hi, hidx'⟩

private def k11Signal (x : Occurrence) : Option Bump :=
  x.event?.bind fun ae => ae.2.bump?

private theorem k11Recorded_zero_of_no_bump {c : Counter} {h : History}
    (hnone : ∀ x ∈ h, ∀ b, k11Signal x = some b → b.counter ≠ c) :
    k11Recorded c h = 0 := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton h x ih =>
    have old := ih (fun y hy => hnone y (List.mem_append_left _ hy))
    cases he : x.event? with
    | none => simpa [k11Recorded, he] using old
    | some ae =>
      cases hb : ae.2.bump? with
      | none => simpa [k11Recorded, Counter.value, he, hb] using old
      | some b =>
        have diff := hnone x (by simp) b (by simp [k11Signal, he, hb])
        simpa [k11Recorded, Counter.value, he, hb, diff] using old

private theorem k11Recorded_prior_bump {c : Counter} {h : History} {j : Nat}
    (hne : k11Recorded c (h.take j) ≠ 0) :
    ∃ i < j, ∃ x b, h[i]? = some x ∧ k11Signal x = some b ∧ b.counter = c := by
  by_contra hmiss
  push Not at hmiss
  apply hne
  apply k11Recorded_zero_of_no_bump
  intro x hx b hsig
  obtain ⟨i, hi⟩ := List.getElem_of_mem hx
  have hlt : i < j := by
    have := hi.1; simp only [List.length_take] at this; omega
  have hget : h[i]? = some x := by
    have h1 : (h.take j)[i]? = some x := by rw [List.getElem?_eq_getElem hi.1, hi.2]
    rwa [List.getElem?_take_of_lt hlt] at h1
  exact hmiss i hlt x b hget hsig

private inductive K11WriteClass (n : Nat) : Occurrence → Bump → Prop where
  | pre (r : Fin n) :
      K11WriteClass n (.issued (preAgent r.val) (preEmission r.val))
        ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
  | send (r : Fin n) (t : Fin 128) (act : t.val < n) :
      K11WriteClass n (.issued (laneAgent r.val t.val) (s1 r.val t.val))
        ⟨.word (flag t.val r.val), .set, 1, .atomic .sys .release⟩
  | reset (r : Fin n) (t : Fin 128) (act : t.val < n) :
      K11WriteClass n (.issued (laneAgent r.val t.val) (s0 r.val t.val))
        ⟨.word (flag r.val t.val), .set, 0, .atomic .sys .relaxed⟩
  | cta (r : Fin n) (t : Fin 128) :
      K11WriteClass n (.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val))
        ⟨phase r.val, .add, 1, .atomic .cta .release⟩
  | post (r : Fin n) (t : Fin 128) :
      K11WriteClass n (.issued (laneAgent r.val t.val) (postEmission r.val t.val))
        ⟨Stream.streamCounter r.val Bool.true, .add, 1, .atomic .gpu .release⟩

private theorem k11_classify_bump {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) {x : Occurrence} (hx : x ∈ c.history) {b : Bump}
    (hsig : k11Signal x = some b) : K11WriteClass n x b := by
  cases x with
  | segment _ _ _ => simp [k11Signal, Occurrence.event?] at hsig
  | delivered _ _ _ =>
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    have hown := (inv.histOwn _ hx).1 a rfl
    have hnv := (inv.histOwn _ hx).2.2 a e rfl
    have hmemTr : (e.actor, e.event) ∈ c.trace := List.mem_filterMap.mpr ⟨.issued a e, hx, rfl⟩
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.preInv r
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent r.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hsub := List.take_subset j [(preEmission r.val, ([] : List Emission))]
      have hm : (e.actor, e.event) ∈ groupEntries [(preEmission r.val, ([] : List Emission))] := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, hsub hg, hxy⟩
      simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
        List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
      have heq : e = preEmission r.val := emission_eq_of_fields hm.1 hm.2 hnv
      subst heq
      simp only [k11Signal, Occurrence.event?, Option.bind_some, preEmission, give,
        Event.bump?, Option.some.injEq] at hsig
      subst hsig
      exact .pre r
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups n r.val t.val) := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
      unfold laneFullGroups k11ExpectedGroups at hg
      by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hg
      all_goals rcases hg with rfl | rfl | rfl | rfl | hg
      all_goals try (rcases hg with rfl | rfl)
      all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
      all_goals (try rcases hxy with hxy | hxy)
      all_goals obtain ⟨hact, hev⟩ := hxy
      all_goals simp only [k11Signal, Occurrence.event?, Option.bind_some, hev,
        entryEmission, postEmission, take, give, w0, s1, w1, s0, Event.bump?, Option.some.injEq] at hsig
      all_goals first
        | (cases hsig; done)
        | (subst hsig; first
          | (have heq : e = s1 r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .send r t act)
          | (have heq : e = s0 r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .reset r t act)
          | (have heq : e = ctaArriveEmission r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .cta r t)
          | (have heq : e = postEmission r.val t.val := emission_eq_of_fields hact hev hnv; rw [heq]; exact .post r t))

private theorem k11_write_is_bump {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) {x : Occurrence} (hx : x ∈ c.history)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) (hwr : k.writes = Bool.true) :
    ∃ b, k11Signal x = some b ∧ b.counter = .word p := by
  cases x with
  | segment a rd wr =>
    obtain ⟨rfl, rfl⟩ := (inv.histOwn _ hx).2.1 a rd wr rfl
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | delivered _ _ _ =>
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    have hown := (inv.histOwn _ hx).1 a rfl
    have hmemTr : (e.actor, e.event) ∈ c.trace := List.mem_filterMap.mpr ⟨.issued a e, hx, rfl⟩
    change (k, p, m) ∈ e.event.accesses at hacc
    rcases inv.histActor _ hx with ⟨r, hp⟩ | ⟨r, t, hp⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.preInv r
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent r.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries [(preEmission r.val, ([] : List Emission))] := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
        List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
      rw [hm.2] at hacc
      simp only [preEmission, give, Event.accesses, Bump.accesses, Stream.streamCounter,
        List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨-, rfl, -⟩ := hacc
      exact ⟨⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩,
        by simp [k11Signal, Occurrence.event?, hm.2, preEmission, give, Event.bump?], rfl⟩
    · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
      obtain ⟨j, _, htr, -⟩ := inv.laneInv r t
      have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) :=
        List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
      rw [htr] at hf
      have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups n r.val t.val) := by
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
        exact List.mem_flatMap.mpr ⟨g, List.take_subset j _ hg, hxy⟩
      obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
      unfold laneFullGroups k11ExpectedGroups at hg
      by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
        List.mem_cons, List.not_mem_nil, or_false] at hg
      all_goals rcases hg with rfl | rfl | rfl | rfl | hg
      all_goals try (rcases hg with rfl | rfl)
      all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
      all_goals (try rcases hxy with hxy | hxy)
      all_goals obtain ⟨hact, hev⟩ := hxy
      all_goals rw [hev] at hacc
      all_goals simp only [entryEmission, postEmission, take, give, w0, s1, w1, s0,
        Event.accesses, Bump.accesses, Stream.streamCounter, phase,
        List.mem_singleton, List.not_mem_nil, Prod.mk.injEq] at hacc
      all_goals obtain ⟨rfl, rfl, -⟩ := hacc
      all_goals first
        | (cases hwr; done)
        | (refine ⟨_, by simp only [k11Signal, Occurrence.event?, Option.bind_some, hev, s1, s0, postEmission, give, Event.bump?]; rfl, ?_⟩; rfl)

private theorem flag_inj' {r₁ t₁ r₂ t₂ : Nat} (h : flag r₁ t₁ = flag r₂ t₂) : r₁ = r₂ ∧ t₁ = t₂ := by
  simp [flag] at h; exact h

private theorem k11_streamOnlyAdds {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) (stg : Bool) (j : Nat) :
    ∀ x ∈ c.history.take j, x.onlyAddsTo (Stream.streamCounter r.val stg) := by
  intro x hx
  have hmem := List.mem_of_mem_take hx
  cases x with
  | segment a rd wr =>
    obtain ⟨rfl, rfl⟩ := (inv.histOwn _ hmem).2.1 a rd wr rfl
    intro _ _; exact Set.notMem_empty _
  | delivered _ _ _ =>
    rcases inv.histActor _ hmem with ⟨q, hp⟩ | ⟨q, t, hp⟩ <;> simp [Occurrence.program?] at hp
  | issued a e =>
    cases hsig : k11Signal (.issued a e) with
    | none =>
      have hown := (inv.histOwn _ hmem).1 a rfl
      have hmemTr : (e.actor, e.event) ∈ c.trace := List.mem_filterMap.mpr ⟨.issued a e, hmem, rfl⟩
      rcases inv.histActor _ hmem with ⟨q, hp⟩ | ⟨q, t, hp⟩
      · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        obtain ⟨j', _, htr, -⟩ := inv.preInv q
        have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = preAgent q.val)) :=
          List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
        rw [htr] at hf
        have hm : (e.actor, e.event) ∈ groupEntries [(preEmission q.val, ([] : List Emission))] := by
          obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
          exact List.mem_flatMap.mpr ⟨g, List.take_subset j' _ hg, hxy⟩
        simp only [groupEntries, List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil,
          List.append_nil, List.mem_singleton, Prod.mk.injEq] at hm
        simp [k11Signal, Occurrence.event?, hm.2, preEmission, give, Event.bump?] at hsig
      · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp
        obtain ⟨j', _, htr, -⟩ := inv.laneInv q t
        have hf : (e.actor, e.event) ∈ c.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val)) :=
          List.mem_filter.mpr ⟨hmemTr, decide_eq_true hown⟩
        rw [htr] at hf
        have hm : (e.actor, e.event) ∈ groupEntries (laneFullGroups n q.val t.val) := by
          obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hf
          exact List.mem_flatMap.mpr ⟨g, List.take_subset j' _ hg, hxy⟩
        obtain ⟨g, hg, hxy⟩ := List.mem_flatMap.mp hm
        unfold laneFullGroups k11ExpectedGroups at hg
        by_cases act : t.val < n <;> simp only [act, ↓reduceIte, List.cons_append, List.nil_append,
          List.mem_cons, List.not_mem_nil, or_false] at hg
        all_goals rcases hg with rfl | rfl | rfl | rfl | hg
        all_goals try (rcases hg with rfl | rfl)
        all_goals simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hxy
        all_goals (try rcases hxy with hxy | hxy)
        all_goals obtain ⟨_, hev⟩ := hxy
        all_goals simp only [k11Signal, Occurrence.event?, Option.bind_some, hev,
          entryEmission, postEmission, take, give, w0, s1, w1, s0, Event.bump?] at hsig
        all_goals try cases hsig
        all_goals change e.event.onlyAddsTo _
        all_goals rw [hev]
        all_goals simp [entryEmission, take, w0, w1, Event.onlyAddsTo]
    | some b =>
      cases k11_classify_bump inv hmem hsig with
      | pre q =>
        change (preEmission q.val).event.onlyAddsTo _
        simp [preEmission, give, Event.onlyAddsTo]
      | send q t _ =>
        change (s1 q.val t.val).event.onlyAddsTo _
        simp [s1, Event.onlyAddsTo, Stream.streamCounter, Stream.mark, flag]
      | reset q t _ =>
        change (s0 q.val t.val).event.onlyAddsTo _
        simp [s0, Event.onlyAddsTo, Stream.streamCounter, Stream.mark, flag]
      | cta q t =>
        change (ctaArriveEmission q.val t.val).event.onlyAddsTo _
        simp [ctaArriveEmission, Event.onlyAddsTo, Stream.streamCounter, phase]
      | post q t =>
        change (postEmission q.val t.val).event.onlyAddsTo _
        simp [postEmission, give, Event.onlyAddsTo]

private theorem k11BarrierLaunch_preHandoff {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f)
    (r : Fin n) (t : Fin 128) (j : Nat) (p : Addr)
    (atEntry : f.history[j]? = some (.issued (laneAgent r.val t.val) (entryEmission r.val t.val))) :
    ∃ i < j, f.history[i]? = some (.issued (preAgent r.val) (preEmission r.val)) ∧
      HB (k11BarrierLaunch n w) f.history p i j := by
  have inv := k11BarrierInv_run run
  have hready := (k11Clock_run init run (.stream r Bool.false)).waits j _ _ .ge 1 _ atEntry rfl
  change 1 ≤ k11Recorded (Stream.streamCounter r.val Bool.false) (f.history.take j) at hready
  obtain ⟨i, ilt, x, b, atI, hsig, hctr⟩ :=
    k11Recorded_prior_bump (Nat.ne_of_gt hready)
  cases k11_classify_bump inv (List.mem_of_getElem? atI) hsig with
  | pre q =>
    have hqr : q = r := Fin.ext (by simpa [Stream.streamCounter, Stream.mark] using hctr)
    subst hqr
    refine ⟨i, ilt, atI, ?_⟩
    exact Stream.streamEdge (a := preAgent q.val) (b := laneAgent q.val t.val) (n := 1)
      ilt rfl atI atEntry (k11_streamOnlyAdds inv q Bool.false j)
  | send _ _ _ | reset _ _ _ | cta _ _ | post _ _ =>
    simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr

private theorem k11BarrierLaunch_flagHandoff {n : Nat} (fits : n ≤ 128) {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f)
    (src dst : Fin n) (acq reset : Nat)
    (atAcq : f.history[acq]? = some (.issued (laneAgent dst.val src.val) (w1 dst.val src.val)))
    (atReset : f.history[reset]? = some (.issued (laneAgent dst.val src.val) (s0 dst.val src.val)))
    (after : acq < reset) :
    ∃ rel, f.history[rel]? = some (.issued (laneAgent src.val dst.val) (s1 src.val dst.val)) ∧
      WordRound f.history (flag dst.val src.val) (laneAgent src.val dst.val) (laneAgent dst.val src.val)
        rel acq reset := by
  have inv := k11BarrierInv_run run
  let srcL : Fin 128 := ⟨src.val, src.isLt.trans_le fits⟩
  let dstL : Fin 128 := ⟨dst.val, dst.isLt.trans_le fits⟩
  have huniqReset : ∀ {k}, f.history[k]? = some (.issued (laneAgent dst.val srcL.val) (s0 dst.val srcL.val)) →
      k = reset := by
    intro k hk
    have p1 : issuedIdx f.history (laneAgent dst.val srcL.val) k = 4 :=
      lane_issuedIdx_active inv dst srcL src.isLt hk
    have p2 : issuedIdx f.history (laneAgent dst.val srcL.val) reset = 4 :=
      lane_issuedIdx_active inv dst srcL src.isLt atReset
    exact eq_of_issuedIdx_eq hk atReset rfl rfl (p1.trans p2.symm)
  have hready := (k11Clock_run init run (.flag dst src)).waits acq _ _ .eq 1 _ atAcq rfl
  change k11Recorded (.word (flag dst.val src.val)) (f.history.take acq) = 1 at hready
  obtain ⟨rel, hrel_lt, x, b, atRel, hsig, hctr⟩ :=
    k11Recorded_prior_bump (by rw [hready]; decide)
  cases k11_classify_bump inv (List.mem_of_getElem? atRel) hsig with
  | send q t act =>
    obtain ⟨h1, h2⟩ := flag_inj' (Counter.word.inj hctr)
    have hq : q = src := Fin.ext h2
    have ht : t = dstL := Fin.ext h1
    subst hq; subst ht
    refine ⟨rel, atRel, by rw [atRel]; rfl, by rw [atAcq]; rfl, by rw [atReset]; rfl, hrel_lt, after, ?_⟩
    intro k z atK kd md hacc hwr
    obtain ⟨b', hsig', hctr'⟩ := k11_write_is_bump inv (List.mem_of_getElem? atK) hacc hwr
    cases k11_classify_bump inv (List.mem_of_getElem? atK) hsig' with
    | send q' t' act' =>
      obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr')
      have hq' : q' = q := Fin.ext e2
      have ht' : t' = dstL := Fin.ext e1
      subst hq'; subst ht'
      have p1 : issuedIdx f.history (laneAgent q'.val dstL.val) k = 2 :=
        lane_issuedIdx_active inv q' dstL dst.isLt atK
      have p2 : issuedIdx f.history (laneAgent q'.val dstL.val) rel = 2 :=
        lane_issuedIdx_active inv q' dstL dst.isLt atRel
      exact .inl (eq_of_issuedIdx_eq atK atRel rfl rfl (p1.trans p2.symm))
    | reset q' t' act' =>
      obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr')
      have hq' : q' = dst := Fin.ext e1
      have ht' : t' = srcL := Fin.ext e2
      subst hq'; subst ht'
      exact .inr (huniqReset atK)
    | pre _ | cta _ _ | post _ _ => simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr'
  | reset q t act =>
    obtain ⟨h1, h2⟩ := flag_inj' (Counter.word.inj hctr)
    have hq : q = dst := Fin.ext h1
    have ht : t = srcL := Fin.ext h2
    subst hq; subst ht
    have := huniqReset atRel; omega
  | pre _ | cta _ _ | post _ _ => simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr

private def isPhaseHit (r : Nat) (x : Occurrence) : Bool :=
  (k11Signal x).any fun b => decide (b.counter = phase r)

private theorem k11_phaseHit_classify {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) {x : Occurrence} (hx : x ∈ c.history)
    (hh : isPhaseHit r.val x = Bool.true) :
    ∃ t : Fin 128, x = .issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val) := by
  unfold isPhaseHit at hh
  cases hsig : k11Signal x with
  | none => simp [hsig] at hh
  | some b =>
    simp only [hsig, Option.any_some, decide_eq_true_eq] at hh
    cases k11_classify_bump inv hx hsig with
    | cta q t =>
      have hqr : q = r := Fin.ext (by simpa [phase] using hh)
      subst hqr; exact ⟨t, rfl⟩
    | pre _ | send _ _ _ | reset _ _ _ | post _ _ =>
      simp [phase, Stream.streamCounter] at hh

private theorem k11_phaseHits_nodup {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) :
    (c.history.filter (isPhaseHit r.val)).Nodup := by
  classical
  rw [List.nodup_iff_count_le_one]
  intro x
  by_cases hmem : x ∈ c.history.filter (isPhaseHit r.val)
  · obtain ⟨hx, hh⟩ := List.mem_filter.mp hmem
    obtain ⟨t, rfl⟩ := k11_phaseHit_classify inv r hx hh
    -- Any two indices with `ctaArriveEmission r t` are equal!
    have huniq : ∀ (i j : Nat),
        c.history[i]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) →
        c.history[j]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) → i = j := by
      intro i j hi hj
      by_cases act : t.val < n
      · have p1 : issuedIdx c.history (laneAgent r.val t.val) i = 5 := lane_issuedIdx_active inv r t act hi
        have p2 : issuedIdx c.history (laneAgent r.val t.val) j = 5 := lane_issuedIdx_active inv r t act hj
        exact eq_of_issuedIdx_eq hi hj rfl rfl (p1.trans p2.symm)
      · have p1 : issuedIdx c.history (laneAgent r.val t.val) i = 1 := lane_issuedIdx_inactive inv r t act hi
        have p2 : issuedIdx c.history (laneAgent r.val t.val) j = 1 := lane_issuedIdx_inactive inv r t act hj
        exact eq_of_issuedIdx_eq hi hj rfl rfl (p1.trans p2.symm)
    have hcle : c.history.count (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) ≤ 1 := by
      by_contra hgt
      have h2 : 2 ≤ c.history.count (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) := by omega
      have hfilt : 2 ≤ (c.history.filter (fun y => decide (y = Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)))).length := by
        simpa [List.count_eq_countP, List.countP_eq_length_filter, BEq.beq] using h2
      have : ∃ (i j : Nat), i < j ∧
          c.history[i]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) ∧
          c.history[j]? = some (Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) := by
        clear huniq h2 hmem hx hh
        generalize hhist : c.history = hist at hfilt ⊢
        clear hhist
        induction hist with
        | nil => simp at hfilt
        | cons a rest ih =>
          by_cases ha : a = Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)
          · subst ha
            simp only [List.filter_cons, decide_true, ↓reduceIte, List.length_cons] at hfilt
            have hpos : 0 < (rest.filter (fun y => decide (y = Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)))).length := by omega
            obtain ⟨y, hy⟩ := List.exists_mem_of_length_pos hpos
            obtain ⟨hyrest, hyeq⟩ := List.mem_filter.mp hy
            obtain ⟨k, hk⟩ := List.getElem_of_mem hyrest
            exact ⟨0, k + 1, by omega, rfl, by
              simp [List.getElem?_eq_getElem hk.1, hk.2, of_decide_eq_true hyeq]⟩
          · simp only [List.filter_cons, ha, decide_false, Bool.false_eq_true, ↓reduceIte] at hfilt
            obtain ⟨i, j, hij, hi, hj⟩ := ih hfilt
            exact ⟨i + 1, j + 1, by omega, hi, hj⟩
      obtain ⟨i, j, hij, hi, hj⟩ := this
      have := huniq i j hi hj; omega
    have hsub : (c.history.filter (isPhaseHit r.val)).count
        (.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) ≤
        c.history.count (.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)) :=
      List.Sublist.count_le _ (List.filter_sublist)
    exact hsub.trans hcle
  · simp [List.count_eq_zero_of_not_mem hmem]

private theorem k11Recorded_phase_eq_hits {n : Nat} {c : Config (K11BarrierState n)}
    (inv : K11BarrierInv n c) (r : Fin n) {h : History} (hsub : h ⊆ c.history) :
    k11Recorded (phase r.val) h = (h.filter (isPhaseHit r.val)).length := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton h x ih =>
    have hx := hsub (List.mem_append_right _ (List.mem_singleton_self x))
    have old := ih (fun _ hh => hsub (List.mem_append_left _ hh))
    by_cases hh : isPhaseHit r.val x = Bool.true
    · obtain ⟨t, rfl⟩ := k11_phaseHit_classify inv r hx hh
      simp only [List.filter_append, List.length_append, List.filter_cons, hh, ↓reduceIte,
        List.filter_nil, List.length_cons, List.length_nil]
      dsimp only [ctaArriveEmission]
      rw [k11Recorded_snoc_bump]
      simp [SignalOp.apply, old]
    · have hh' : isPhaseHit r.val x = Bool.false := Bool.eq_false_iff.mpr hh
      have hno : k11Recorded (phase r.val) (h ++ [x]) = k11Recorded (phase r.val) h := by
        cases he : x.event? with
        | none => simp [k11Recorded, he]
        | some ae =>
          cases hb : ae.2.bump? with
          | none => simp [k11Recorded, Counter.value, he, hb]
          | some b =>
            have hdiff : b.counter ≠ phase r.val := by
              intro hEq; apply hh
              simp [isPhaseHit, k11Signal, he, hb, hEq]
            simp [k11Recorded, Counter.value, he, hb, hdiff]
      rw [hno, old, List.filter_append]
      simp [hh']

private theorem k11BarrierLaunch_ctaRound {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f)
    (r : Fin n) (t₁ t₂ : Fin 128) (exit : Nat) (p : Addr)
    (atExit : f.history[exit]? = some (.issued (laneAgent r.val t₂.val) (ctaExitEmission r.val t₂.val))) :
    ∃ arrive, f.history[arrive]? = some (.issued (laneAgent r.val t₁.val) (ctaArriveEmission r.val t₁.val)) ∧
      RoundEdge (k11BarrierLaunch n w) f.history p arrive exit := by
  have inv := k11BarrierInv_run run
  have hready := (k11Clock_run init run (.phase r)).waits exit _ _ .ge 128 _ atExit rfl
  change 128 ≤ k11Recorded (phase r.val) (f.history.take exit) at hready
  rw [k11Recorded_phase_eq_hits inv r (List.take_subset _ _)] at hready
  let entries := (f.history.take exit).filter (isPhaseHit r.val)
  let table := (List.finRange 128).map (fun t : Fin 128 =>
    Occurrence.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val))
  have hsub : List.Subperm entries table := by
    apply List.Nodup.subperm
    · exact (k11_phaseHits_nodup inv r).sublist ((List.take_prefix exit f.history).filter _).sublist
    · intro x hx
      obtain ⟨hx, hh⟩ := List.mem_filter.mp hx
      obtain ⟨u, rfl⟩ := k11_phaseHit_classify inv r (List.mem_of_mem_take hx) hh
      exact List.mem_map.mpr ⟨u, List.mem_finRange _, rfl⟩
  have hperm := hsub.perm_of_length_le (by simpa [table, entries] using hready)
  have hmem_of : ∀ u : Fin 128, ∃ i < exit,
      f.history[i]? = some (.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val)) := by
    intro u
    have hmem := hperm.symm.subset
      (List.mem_map.mpr ⟨u, List.mem_finRange _, rfl⟩ :
        Occurrence.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val) ∈ table)
    obtain ⟨i, hi⟩ := List.getElem_of_mem (List.mem_filter.mp hmem).1
    have hlt : i < exit := by have := hi.1; simp only [List.length_take] at this; omega
    have hget : f.history[i]? = some (Occurrence.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val)) := by
      have h1 : (f.history.take exit)[i]? =
          some (Occurrence.issued (laneAgent r.val u.val) (ctaArriveEmission r.val u.val)) := by
        rw [List.getElem?_eq_getElem hi.1, hi.2]
      rwa [List.getElem?_take_of_lt hlt] at h1
    exact ⟨i, hlt, hget⟩
  obtain ⟨arrive, harr_lt, atArrive⟩ := hmem_of t₁
  refine ⟨arrive, atArrive, phase r.val, laneAgent r.val t₁.val, laneAgent r.val t₂.val,
    .atomic .cta .release, .atomic .cta .acquire, k11CtaRoster r.val, 1,
    trivial, by simp [k11BarrierLaunch, phase, r.isLt], k11CtaRoster_nodup r.val,
    k11CtaRoster_mem (r := r.val) (t := t₁), k11CtaRoster_mem (r := r.val) (t := t₂), rfl, Nat.zero_lt_one, harr_lt,
    by rw [atArrive]; rfl, by rw [atExit]; simp [ctaExitEmission, k11CtaRoster_length, Occurrence.event?],
    ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hctr
    have hae' : x.event? = some ae := Option.mem_def.mp hae
    have hb' : ae.2.bump? = some b := Option.mem_def.mp hb
    have hsig : k11Signal x = some b := by simp [k11Signal, hae', hb']
    cases k11_classify_bump inv (List.mem_of_mem_take hx) hsig with
    | cta q u =>
      have hqr : q = r := Fin.ext (by simpa [phase] using hctr)
      subst hqr
      simp only [Occurrence.event?, Option.some.injEq] at hae'; subst hae'
      exact ⟨k11CtaRoster_mem, rfl⟩
    | pre _ | send _ _ _ | reset _ _ _ | post _ _ => simp [phase, Stream.streamCounter] at hctr
  · constructor
    · dsimp only
      have htake : f.history.take (arrive + 1) =
          f.history.take arrive ++ [.issued (laneAgent r.val t₁.val) (ctaArriveEmission r.val t₁.val)] := by
        rw [List.take_add_one, atArrive]; rfl
      rw [htake, countP_filterMap_append]
      have hzero : ((f.history.take arrive).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = laneAgent r.val t₁.val ∧
            ae.2.bump? = some ⟨phase r.val, .add, 1, .atomic .cta .release⟩)) = 0 := by
        rw [List.countP_eq_zero]
        intro ae hae
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        intro hdec
        obtain ⟨h1, h2⟩ := of_decide_eq_true hdec
        have hsig : k11Signal o = some ⟨phase r.val, .add, 1, .atomic .cta .release⟩ := by
          simp [k11Signal, heo, h2]
        have hcls := k11_classify_bump inv (List.mem_of_mem_take ho) hsig
        generalize hb0 : ({ counter := phase r.val, op := .add, amount := 1, mode := .atomic .cta .release } : Bump) = b₀ at hcls
        cases hcls with
        | cta q u =>
          obtain ⟨i, hi⟩ := List.getElem_of_mem ho
          have hlt : i < arrive := by have := hi.1; simp only [List.length_take] at this; omega
          have hget : f.history[i]? = some (Occurrence.issued (laneAgent q.val u.val) (ctaArriveEmission q.val u.val)) := by
            have h' : (f.history.take arrive)[i]? =
                some (Occurrence.issued (laneAgent q.val u.val) (ctaArriveEmission q.val u.val)) := by
              rw [List.getElem?_eq_getElem hi.1, hi.2]
            rwa [List.getElem?_take_of_lt hlt] at h'
          simp only [Occurrence.event?, Option.some.injEq] at heo
          rw [← heo] at h1
          obtain ⟨hq, hu⟩ := laneAgent_inj h1
          have hqr : q = r := Fin.ext hq
          have hut : u = t₁ := Fin.ext hu
          subst hqr; subst hut
          by_cases act : u.val < n
          · have p1 : issuedIdx f.history (laneAgent q.val u.val) i = 5 := lane_issuedIdx_active inv q u act hget
            have p2 : issuedIdx f.history (laneAgent q.val u.val) arrive = 5 := lane_issuedIdx_active inv q u act atArrive
            have := eq_of_issuedIdx_eq hget atArrive rfl rfl (p1.trans p2.symm); omega
          · have p1 : issuedIdx f.history (laneAgent q.val u.val) i = 1 := lane_issuedIdx_inactive inv q u act hget
            have p2 : issuedIdx f.history (laneAgent q.val u.val) arrive = 1 := lane_issuedIdx_inactive inv q u act atArrive
            have := eq_of_issuedIdx_eq hget atArrive rfl rfl (p1.trans p2.symm); omega
        | pre _ | send _ _ _ | reset _ _ _ | post _ _ => simp [phase, Stream.streamCounter] at hb0
      rw [hzero]
      simp [ctaArriveEmission, Occurrence.event?, Event.bump?]
    · intro who hwho
      unfold k11CtaRoster at hwho
      obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hwho
      have hu' : u < 128 := List.mem_range.mp hu
      obtain ⟨i, ilt, atI⟩ := hmem_of ⟨u, hu'⟩
      have hmemTake : Occurrence.issued (laneAgent r.val u) (ctaArriveEmission r.val u) ∈ f.history.take exit := by
        have h1 : (f.history.take exit)[i]? =
            some (Occurrence.issued (laneAgent r.val u) (ctaArriveEmission r.val u)) := by
          rw [List.getElem?_take_of_lt ilt]; exact atI
        exact List.mem_of_getElem? h1
      have hmemEv : (laneAgent r.val u, (ctaArriveEmission r.val u).event) ∈ (f.history.take exit).filterMap Occurrence.event? :=
        List.mem_filterMap.mpr ⟨_, hmemTake, rfl⟩
      exact List.countP_pos_iff.mpr ⟨_, hmemEv, by simp [ctaArriveEmission, Event.bump?]⟩
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, laneAgent, Stream.lane, Agent.cta?]

private theorem k11_po {n : Nat} {w : CellWrites} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {e₁ e₂ : Emission} (hi : h[i]? = some (.issued a e₁))
    (hj : h[j]? = some (.issued a e₂)) (hlt : i < j) :
    HB (k11BarrierLaunch n w) h p i j :=
  .single ⟨_, _, hi, hj, hlt, .inl ⟨a, rfl, rfl⟩⟩

/-- **Happens-before across K11 (`HB`)**: on every reachable run of `k11BarrierLaunch n w`
from `K11Initial n s` (with `n ≤ 128`), for every pair of ranks `r₁ r₂ : Fin n`, every lane
`t₂ : Fin 128` (active or inactive), and every cell `p : Addr`, rank `r₁`'s pre-K11 event
happens-before rank `r₂` lane `t₂`'s post-K11 event. -/
theorem k11BarrierLaunch_hb (n : Nat) (fits : n ≤ 128) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f)
    (r₁ r₂ : Fin n) (t₂ : Fin 128) (p : Addr) {j : Nat}
    (atPost : f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val))) :
    ∃ i, f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
      HB (k11BarrierLaunch n w) f.history p i j := by
  have inv := k11BarrierInv_run run
  let r₁L : Fin 128 := ⟨r₁.val, r₁.isLt.trans_le fits⟩
  let r₂L : Fin 128 := ⟨r₂.val, r₂.isLt.trans_le fits⟩
  -- 1. Exit wait precedes postEmission on lane (r₂, t₂)
  obtain ⟨exit, hexit_lt, atExit⟩ :
      ∃ exit < j, f.history[exit]? = some (.issued (laneAgent r₂.val t₂.val) (ctaExitEmission r₂.val t₂.val)) := by
    by_cases act : t₂.val < n
    · have hpostPos : issuedIdx f.history (laneAgent r₂.val t₂.val) j = 7 :=
        lane_issuedIdx_active inv r₂ t₂ act atPost
      obtain ⟨exit, hlt, atE, _⟩ := lane_earlier_issued inv r₂ t₂ atPost (k := 6)
        (e₁ := ctaExitEmission r₂.val t₂.val) rfl rfl
        (by simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, ctaExitEmission])
        (by omega)
      exact ⟨exit, hlt, atE⟩
    · have hpostPos : issuedIdx f.history (laneAgent r₂.val t₂.val) j = 3 :=
        lane_issuedIdx_inactive inv r₂ t₂ act atPost
      obtain ⟨exit, hlt, atE, _⟩ := lane_earlier_issued inv r₂ t₂ atPost (k := 2)
        (e₁ := ctaExitEmission r₂.val t₂.val) rfl rfl
        (by simp [laneFullGroups, k11ExpectedGroups, act, groupEntries, ctaExitEmission])
        (by omega)
      exact ⟨exit, hlt, atE⟩
  -- 2. CTA round orders active lane (r₂, r₁)'s arrival before lane (r₂, t₂)'s exit
  obtain ⟨arrive, atArrive, hcta⟩ := k11BarrierLaunch_ctaRound init run r₂ r₁L t₂ exit p atExit
  have harrPos : issuedIdx f.history (laneAgent r₂.val r₁L.val) arrive = 5 :=
    lane_issuedIdx_active inv r₂ r₁L r₁.isLt atArrive
  -- 3. Acquire CAS (w1) and reset CAS (s0) precede arrival on lane (r₂, r₁)
  obtain ⟨acq, hacq_lt, atAcq, hacqPos⟩ := lane_earlier_issued inv r₂ r₁L atArrive (k := 3)
    (e₁ := w1 r₂.val r₁.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, r₁L, r₁.isLt, groupEntries, w1,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
    (by omega)
  obtain ⟨reset, _, atReset, hresetPos⟩ := lane_earlier_issued inv r₂ r₁L atArrive (k := 4)
    (e₁ := s0 r₂.val r₁.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, r₁L, r₁.isLt, groupEntries, s0,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
    (by omega)
  have hacq_reset : acq < reset :=
    lt_of_issuedIdx_lt atAcq atReset rfl rfl (by omega)
  -- 4. Flag CAS handoff from lane (r₁, r₂) to lane (r₂, r₁)
  obtain ⟨rel, atRel, hround⟩ := k11BarrierLaunch_flagHandoff fits init run r₁ r₂ acq reset atAcq atReset hacq_reset
  have hrelPos : issuedIdx f.history (laneAgent r₁.val r₂L.val) rel = 2 :=
    lane_issuedIdx_active inv r₁ r₂L r₂.isLt atRel
  -- 5. Stream entry precedes release CAS on lane (r₁, r₂)
  obtain ⟨entry, hentry_lt, atEntry, _⟩ := lane_earlier_issued inv r₁ r₂L atRel (k := 0)
    (e₁ := entryEmission r₁.val r₂.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, r₂L, r₂.isLt, groupEntries, entryEmission, take])
    (by omega)
  -- 6. Pre-K11 stream handoff on rank r₁
  obtain ⟨i, _, atPre, hpreHB⟩ := k11BarrierLaunch_preHandoff init run r₁ r₂L entry p atEntry
  -- 7. Compose all edges via WordRound.via_cta
  exact ⟨i, atPre,
    hround.via_cta (k11BarrierLaunch n w)
      (hpreHB.trans (k11_po atEntry atRel hentry_lt))
      (k11_po atAcq atArrive hacq_lt)
      hcta
      (k11_po atExit atPost hexit_lt)⟩

/-- **Every flag returns to `0` on every complete run** of `k11BarrierLaunch n w`
(one round from zeroed flags, `n ≤ 128`). -/
theorem k11BarrierLaunch_flags_zero (n : Nat) (fits : n ≤ 128) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) {sched f}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched f)
    (done : Complete f) (r t : Fin n) :
    (f.mem.cell (flag r.val t.val)).readAs .nat = some 0 := by
  have inv := k11BarrierInv_run run
  have hclk := (k11Clock_run init run (.flag r t)).now
  change (f.mem.cell (flag r.val t.val)).readAs .nat = some (k11Recorded (.word (flag r.val t.val)) f.history) at hclk
  rw [hclk]
  congr 1
  let tL : Fin 128 := ⟨t.val, t.isLt.trans_le fits⟩
  obtain ⟨acq, atAcq, hacqPos⟩ := lane_complete_issued inv done r tL (k := 3)
    (e := w1 r.val t.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, tL, t.isLt, groupEntries, w1,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
  obtain ⟨reset, atReset, hresetPos⟩ := lane_complete_issued inv done r tL (k := 4)
    (e := s0 r.val t.val) rfl rfl
    (by simp [laneFullGroups, k11ExpectedGroups, tL, t.isLt, groupEntries, s0,
      VeriTile.Tests.E2ReadsFromDetermined.thr, laneAgent, Stream.lane])
  have hacq_reset : acq < reset := lt_of_issuedIdx_lt atAcq atReset rfl rfl (by omega)
  obtain ⟨rel, atRel, hround⟩ :=
    k11BarrierLaunch_flagHandoff fits init run t r acq reset atAcq atReset hacq_reset
  have hreset_lt : reset < f.history.length := (List.getElem?_eq_some_iff.mp atReset).1
  have hsplit : f.history =
      (f.history.take reset ++ [.issued (laneAgent r.val t.val) (s0 r.val t.val)]) ++
        f.history.drop (reset + 1) := by
    conv_lhs => rw [← List.take_append_drop (reset + 1) f.history, List.take_add_one, atReset]
    rfl
  -- Show no bump after `reset` targets `flag r t`, and `s0 r t` sets it to 0
  have hdrop_no : ∀ x ∈ f.history.drop (reset + 1), ∀ b, k11Signal x = some b →
      b.counter ≠ .word (flag r.val t.val) := by
    intro x hx b hsig hctr
    obtain ⟨k, hk⟩ := List.getElem_of_mem hx
    have hidx : reset + 1 + k < f.history.length := by
      have := hk.1; simp only [List.length_drop] at this; omega
    have hget : f.history[reset + 1 + k]? = some x := by
      have h1 : (f.history.drop (reset + 1))[k]? = some x := by rw [List.getElem?_eq_getElem hk.1, hk.2]
      rwa [List.getElem?_drop] at h1
    -- Any bump on `.word (flag r t)` is a write access on `flag r t`, so by `hround.writers` its index is `rel` or `reset`
    have hwr_acc : ∃ kd md, x.access (flag r.val t.val) kd md ∧ kd.writes = Bool.true := by
      cases k11_classify_bump inv (List.mem_of_getElem? hget) hsig with
      | send q u _ =>
        obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr)
        exact ⟨.store, .atomic .sys .release,
          by simp [Occurrence.access, s1, Event.accesses, Bump.accesses, SignalOp.kind,
            VeriTile.Tests.E2ReadsFromDetermined.sysM, e1, e2], rfl⟩
      | reset q u _ =>
        obtain ⟨e1, e2⟩ := flag_inj' (Counter.word.inj hctr)
        exact ⟨.store, .atomic .sys .relaxed,
          by simp [Occurrence.access, s0, Event.accesses, Bump.accesses, SignalOp.kind,
            VeriTile.Tests.E2ReadsFromDetermined.sysM, e1, e2], rfl⟩
      | pre _ | cta _ _ | post _ _ => simp [Stream.streamCounter, Stream.mark, flag, phase] at hctr
    obtain ⟨kd, md, hacc, hwr⟩ := hwr_acc
    rcases hround.writers (reset + 1 + k) x hget kd md hacc hwr with hEq | hEq
    · have := hround.releaseBefore; have := hround.resetAfter; omega
    · omega
  have hfold_drop : ∀ (pre suf : History),
      (∀ x ∈ suf, ∀ b, k11Signal x = some b → b.counter ≠ .word (flag r.val t.val)) →
      k11Recorded (.word (flag r.val t.val)) (pre ++ suf) = k11Recorded (.word (flag r.val t.val)) pre := by
    intro pre suf hsuf
    induction suf using List.reverseRecOn with
    | nil => simp
    | append_singleton suf x ih =>
      rw [← List.append_assoc]
      have old := ih (fun y hy => hsuf y (List.mem_append_left _ hy))
      cases he : x.event? with
      | none => simpa [k11Recorded, he] using old
      | some ae =>
        cases hb : ae.2.bump? with
        | none => simpa [k11Recorded, Counter.value, he, hb] using old
        | some b =>
          have hdiff := hsuf x (by simp) b (by simp [k11Signal, he, hb])
          simpa [k11Recorded, Counter.value, he, hb, hdiff] using old
  rw [hsplit, hfold_drop _ _ hdrop_no]
  simp [s0, k11Recorded_snoc_bump, SignalOp.apply]

/-! ## 7. Completion (`Completes`) and Combined Headline Theorems -/

private theorem run_trans {P : Type} {l : Launch P} {c₁ c₂ c₃ : Config P} {s₁ s₂ : Schedule}
    (r₁ : Run l c₁ s₁ c₂) (r₂ : Run l c₂ s₂ c₃) : Run l c₁ (s₁ ++ s₂) c₃ := by
  induction r₁ with
  | nil => exact r₂
  | cons mv _ ih => exact .cons mv (ih r₂)

private theorem groupEntries_take_length_lt {gs : List BarrierGroup} {j₁ j₂ : Nat}
    (hlt : j₁ < j₂) (h₂ : j₂ ≤ gs.length) :
    (groupEntries (gs.take j₁)).length < (groupEntries (gs.take j₂)).length := by
  have hlen : ∀ k < gs.length,
      (groupEntries (gs.take k)).length < (groupEntries (gs.take (k + 1))).length := by
    intro k hk
    rw [List.take_add_one, List.getElem?_eq_getElem hk]
    simp only [Option.toList_some, groupEntries, List.flatMap_append, List.flatMap_cons,
      List.flatMap_nil, List.append_nil, List.length_append, List.length_map, List.length_cons]
    omega
  induction hlt with
  | refl => exact hlen j₁ (by omega)
  | @step m hlt ih => exact lt_trans (ih (by omega)) (hlen m (by omega))

private theorem groupEntries_take_inj {gs : List BarrierGroup} {j₁ j₂ : Nat}
    (h₁ : j₁ ≤ gs.length) (h₂ : j₂ ≤ gs.length)
    (heq : groupEntries (gs.take j₁) = groupEntries (gs.take j₂)) : j₁ = j₂ := by
  rcases Nat.lt_trichotomy j₁ j₂ with hlt | rfl | hgt
  · have := groupEntries_take_length_lt hlt h₂; rw [heq] at this; omega
  · rfl
  · have := groupEntries_take_length_lt hgt h₁; rw [heq] at this; omega

/-- Helper: advance a ready `preAgent r` (at `j = 0`) all the way to `none` in 3 steps,
bumping `Stream.streamCounter r false` by 1 and preserving all other `pc`s and counters. -/
private theorem k11_run_pre {n : Nat} {w : CellWrites} {s : DistState} (init : K11Initial n s)
    {sched : Schedule} {c : Config (K11BarrierState n)}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c)
    (r : Fin n) (hready : c.pc (preAgent r.val) = some (.ready (.pre r))) :
    ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
      c'.pc = Function.update c.pc (preAgent r.val) none ∧
      (∀ ctr, k11Recorded ctr c'.history =
        if ctr = Stream.streamCounter r.val Bool.false
        then k11Recorded ctr c.history + 1 else k11Recorded ctr c.history) ∧
      (∀ (q : Fin n) (t : Fin 128),
        c'.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val)) =
          c.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val))) := by
  have inv := k11BarrierInv_run run
  -- Step 1: ready (.pre r) -> waiting (preEmission r) [] (fun _ => .done (preAgent r))
  have hseg : ((k11BarrierLaunch n w).program (preAgent r.val)).segment (.pre r) =
      noopSeg (preAgent r.val) := by
    simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
  have mv1 : step (k11BarrierLaunch n w) c (.agent (preAgent r.val))
      { c with
        history := c.history ++ [.segment (preAgent r.val) ∅ ∅]
        pc := Function.update c.pc (preAgent r.val)
          (some (.waiting (preEmission r.val) [] (fun _ => .done (preAgent r.val)))) } := by
    have hnext : ((k11BarrierLaunch n w).program (preAgent r.val)).next (.pre r) c.mem =
        .emitGroup (preEmission r.val) [] (fun _ => .done (preAgent r.val)) := by
      simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
    simpa [hseg, noopSeg, hnext, Next.cursor] using
      @step.segment _ (k11BarrierLaunch n w) c (preAgent r.val) (.pre r) (noopSeg (preAgent r.val)) c.mem
        hready hseg.symm rfl (fun p hp => by simp [noopSeg] at hp) rfl
  let c₁ : Config (K11BarrierState n) :=
    { c with
      history := c.history ++ [.segment (preAgent r.val) ∅ ∅]
      pc := Function.update c.pc (preAgent r.val)
        (some (.waiting (preEmission r.val) [] (fun _ => .done (preAgent r.val)))) }
  have run1 := run_trans run (.cons mv1 (.nil _))
  have inv1 := k11BarrierInv_run run1
  have hclk1 := (k11Clock_run init run1 (.stream r Bool.false)).now
  -- Step 2: fire (preEmission r)
  have hacc : (preEmission r.val).event.AccessibleBy (k11BarrierLaunch n w).symm (preEmission r.val).actor :=
    k11_event_accessible (n := n) (a := preAgent r.val) ⟨rfl, .inr ⟨_, rfl, .stream r Bool.false⟩⟩
  have hfree : ∀ k p md, (k, p, md) ∈ (preEmission r.val).event.accesses → ¬ InFlight c₁.trace p :=
    fun _ p _ _ => quiet_free (k11BarrierInv_quiet inv1) p
  have hnf : ¬ PendingFence c₁.toMachine (preEmission r.val) := by simp [PendingFence, c₁, inv.pending]
  have hfire : Fire (k11BarrierLaunch n w) c₁.toMachine (preEmission r.val)
      (bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
        (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history))
      c₁.pending (some (.of .nat (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history))) :=
    .bump _ _ _ (fun _ => hclk1)
  have hfg : FireGroup (k11BarrierLaunch n w) (preAgent r.val) c₁.toMachine [preEmission r.val]
      ⟨bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
        (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history),
       c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)], c₁.pending⟩
      [some (.of .nat (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history))] :=
    .cons hacc hfree hnf hfire (.nil _)
  have hown : ∀ x ∈ [preEmission r.val], x.actor.within (preAgent r.val) := fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx
    simp [preEmission, give, preAgent, Stream.host, Agent.within, Agent.cta?]
  have mv2 : step (k11BarrierLaunch n w) c₁ (.agent (preAgent r.val))
      { toMachine := ⟨bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
          (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history),
          c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)], c₁.pending⟩
        pc := Function.update c₁.pc (preAgent r.val) (some (.ready (.done (preAgent r.val)))) } :=
    step.fire (k := fun _ => .done (preAgent r.val)) (by simp [c₁]) hown hfg
  let c₂ : Config (K11BarrierState n) :=
    { toMachine := ⟨bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
        (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history),
        c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)], c₁.pending⟩
      pc := Function.update c₁.pc (preAgent r.val) (some (.ready (.done (preAgent r.val)))) }
  -- Step 3: ready (.done (preAgent r)) -> none
  have hseg3 : ((k11BarrierLaunch n w).program (preAgent r.val)).segment (.done (preAgent r.val)) =
      noopSeg (preAgent r.val) := by
    simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
  have hnext3 : ((k11BarrierLaunch n w).program (preAgent r.val)).next (.done (preAgent r.val)) c₂.mem = .finish := by
    simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
  have mv3 : step (k11BarrierLaunch n w) c₂ (.agent (preAgent r.val))
      { c₂ with
        history := c₂.history ++ [.segment (preAgent r.val) ∅ ∅]
        pc := Function.update c₂.pc (preAgent r.val) none } := by
    simpa [hseg3, noopSeg, hnext3, Next.cursor] using
      @step.segment _ (k11BarrierLaunch n w) c₂ (preAgent r.val) (.done (preAgent r.val))
        (noopSeg (preAgent r.val)) c₂.mem (by simp [c₂]) hseg3.symm rfl
        (fun p hp => by simp [noopSeg] at hp) rfl
  refine ⟨[.agent (preAgent r.val), .agent (preAgent r.val), .agent (preAgent r.val)], _,
    .cons mv1 (.cons mv2 (.cons mv3 (.nil _))), ?_, ?_, ?_⟩
  · simp [c₂, c₁, Function.update_idem]
  · intro ctr
    change k11Recorded ctr (((c.history ++ [.segment (preAgent r.val) ∅ ∅]) ++
      [.issued (preAgent r.val) (preEmission r.val)]) ++ [.segment (preAgent r.val) ∅ ∅]) = _
    rw [k11Recorded_snoc_none rfl]
    dsimp only [preEmission, give]
    rw [k11Recorded_snoc_bump, k11Recorded_snoc_none rfl]
    by_cases hctr : ctr = Stream.streamCounter r.val Bool.false
    · simp [hctr, SignalOp.apply]
    · have hne : Stream.streamCounter r.val Bool.false ≠ ctr := Ne.symm hctr
      simp [hctr, hne]
  · intro q t
    have hne : preAgent r.val ≠ laneAgent q.val t.val := preAgent_ne_laneAgent r.val q.val t.val
    simp [c₂, c₁, Machine.trace, Occurrence.event?, preEmission, give, hne]

/-- Advance a ready lane `(r, t)` through one group `j` of `laneFullGroups n r t`
whose emissions can fire on the current counter state. -/
private theorem k11_advance_lane_group {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched : Schedule} {c : Config (K11BarrierState n)}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c)
    (r : Fin n) (t : Fin 128) (j : Nat) {hd : Emission} {tl : List Emission}
    (hready : ∃ st, c.pc (laneAgent r.val t.val) = some (.ready st))
    (htr : c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
      groupEntries ((laneFullGroups n r.val t.val).take j))
    (hget : (laneFullGroups n r.val t.val)[j]? = some (hd, tl))
    (hfireOk : ∀ (m : Machine), m.pending = [] → Quiet m.history →
      (∀ ctr, K11Counter n ctr → k11Tracked (k11BarrierLaunch n w) m ctr) →
      (∀ ctr, k11Recorded ctr m.history = k11Recorded ctr c.history) →
      ∃ f vs, FireGroup (k11BarrierLaunch n w) (laneAgent r.val t.val) m (hd :: tl) f vs) :
    ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
      (∃ st', c'.pc = Function.update c.pc (laneAgent r.val t.val) (some (.ready st'))) ∧
      c'.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
        groupEntries ((laneFullGroups n r.val t.val).take (j + 1)) ∧
      (∀ (q : Fin n) (u : Fin 128), laneAgent q.val u.val ≠ laneAgent r.val t.val →
        c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
          c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) ∧
      (∀ ctr, k11Recorded ctr c'.history =
        k11Recorded ctr (c.history ++ (hd :: tl).map (.issued (laneAgent r.val t.val)))) := by
  have inv := k11BarrierInv_run run
  obtain ⟨st, atPC⟩ := hready
  -- Step 1: ready -> waiting
  obtain ⟨c₁, mv1⟩ := k11_ready_segment_runs (w := w) inv atPC
  have run1 := run_trans run (.cons mv1 (.nil _))
  have inv1 := k11BarrierInv_run run1
  have hhjlt : j < (laneFullGroups n r.val t.val).length := (List.getElem?_eq_some_iff.mp hget).1
  -- Inspect mv1 to see c₁'s pc, history, trace
  cases mv1 with
  | fire atW _ _ => rw [atPC] at atW; cases atW
  | @segment _ pc' seg mem atPC1 code owner acc success =>
    let c₁ : Config (K11BarrierState n) :=
      { mem := mem
        history := c.history ++ [.segment (laneAgent r.val t.val) (seg.reads c.mem) (seg.writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (laneAgent r.val t.val)
          (((k11BarrierLaunch n w).program (laneAgent r.val t.val)).next pc' c.mem).cursor }
    have htr1_eq : c₁.trace = c.trace := by simp [c₁, Machine.trace, Occurrence.event?]
    have hrec1 : ∀ ctr, k11Recorded ctr c₁.history = k11Recorded ctr c.history := fun ctr =>
      k11Recorded_snoc_none rfl
    obtain ⟨j₁, hj₁le, htr1, hpc1⟩ := inv1.laneInv r t
    have hj1 : j₁ = j := by
      have : groupEntries ((laneFullGroups n r.val t.val).take j₁) =
          groupEntries ((laneFullGroups n r.val t.val).take j) := by
        rw [← htr1]; exact (congrArg (List.filter (fun y => decide (y.1 = laneAgent r.val t.val))) htr1_eq).trans htr
      exact groupEntries_take_inj hj₁le (Nat.le_of_lt hhjlt) this
    subst hj1
    -- Because pc' was ready at j < length, c₁.pc (laneAgent r t) must be waiting (hd, tl, k)!
    have hwait : ∃ k, c₁.pc (laneAgent r.val t.val) = some (.waiting hd tl k) := by
      have hpc1_eq : c₁.pc (laneAgent r.val t.val) = (((k11BarrierLaunch n w).program (laneAgent r.val t.val)).next pc' c.mem).cursor := by
        simp [c₁]
      cases hcur : c₁.pc (laneAgent r.val t.val) with
      | none =>
        change (match c₁.pc (laneAgent r.val t.val) with | _ => _) at hpc1
        rw [hcur] at hpc1; omega
      | some cur =>
        cases cur with
        | ready st' =>
          cases hnx : ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).next pc' c.mem <;>
            simp [hnx, Next.cursor] at hpc1_eq <;> rw [hpc1_eq] at hcur <;> cases hcur
        | waiting hd' tl' k' =>
          change (match c₁.pc (laneAgent r.val t.val) with | _ => _) at hpc1
          rw [hcur] at hpc1
          have hpair := hpc1.1
          rw [hget, Option.some.injEq, Prod.mk.injEq] at hpair
          obtain ⟨rfl, rfl⟩ := hpair
          exact ⟨k', rfl⟩
    obtain ⟨k, atWait⟩ := hwait
    -- Step 2: fire (hd :: tl)
    obtain ⟨final, vals, fg⟩ := hfireOk c₁.toMachine inv1.pending (k11BarrierInv_quiet inv1)
      (fun ctr hc => (k11Clock_run init run1 hc).now) hrec1
    have hemis := laneGroup_emission (List.mem_of_getElem? hget)
    have hown : ∀ x ∈ hd :: tl, x.actor.within (laneAgent r.val t.val) := fun x hx => by
      rw [(hemis x hx).1]; simp [laneAgent, Stream.lane, Agent.within]
    obtain ⟨hh, hp, _, _⟩ := fireGroup_frame fg (fun x hx => (hemis x hx).2.2)
    have mv2 : step (k11BarrierLaunch n w) c₁ (.agent (laneAgent r.val t.val))
        { toMachine := final, pc := Function.update c₁.pc (laneAgent r.val t.val) (some (.ready (k vals))) } :=
      .fire atWait hown fg
    refine ⟨[.agent (laneAgent r.val t.val), .agent (laneAgent r.val t.val)], _,
      .cons (.segment atPC1 code owner acc success) (.cons mv2 (.nil _)), ?_, ?_, ?_, ?_⟩
    · exact ⟨k vals, by simp [c₁, Function.update_idem]⟩
    · change final.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) = _
      have htr2 : final.trace = c.trace ++ (hd :: tl).map fun x => (x.actor, x.event) := by
        simp [Machine.trace, hh, c₁, List.filterMap_map, Occurrence.event?]
      rw [htr2, List.filter_append, htr,
        List.filter_eq_self.2 (fun y hy => by
          obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy; exact decide_eq_true (hemis x hx).1),
        List.take_add_one, hget]
      simp [groupEntries]
    · intro q u hne
      change final.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) = _
      have htr2 : final.trace = c.trace ++ (hd :: tl).map fun x => (x.actor, x.event) := by
        simp [Machine.trace, hh, c₁, List.filterMap_map, Occurrence.event?]
      have hnone : ((hd :: tl).map fun x => (x.actor, x.event)).filter
          (fun y => decide (y.1 = laneAgent q.val u.val)) = [] :=
        List.filter_eq_nil_iff.2 fun y hy hya => by
          obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
          exact hne ((of_decide_eq_true hya).symm.trans (hemis x hx).1)
      rw [htr2, List.filter_append, hnone, List.append_nil]
    · intro ctr
      change k11Recorded ctr final.history = _
      rw [hh]
      simp only [c₁, k11Recorded, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.append_nil]

private theorem k11_finish_lane {n : Nat} {w : CellWrites} {s : DistState}
    {sched : Schedule} {c : Config (K11BarrierState n)}
    (run : Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c)
    (r : Fin n) (t : Fin 128)
    (hready : ∃ st, c.pc (laneAgent r.val t.val) = some (.ready st))
    (htr : c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
      groupEntries (laneFullGroups n r.val t.val)) :
    ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
      c'.pc = Function.update c.pc (laneAgent r.val t.val) none ∧
      (∀ (q : Fin n) (u : Fin 128),
        c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
          c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) ∧
      (∀ ctr, k11Recorded ctr c'.history = k11Recorded ctr c.history) := by
  have inv := k11BarrierInv_run run
  obtain ⟨st, atPC⟩ := hready
  obtain ⟨j, hjle, htr0, hpc0⟩ := inv.laneInv r t
  have hjlen : j = (laneFullGroups n r.val t.val).length := by
    have : groupEntries ((laneFullGroups n r.val t.val).take j) =
        groupEntries ((laneFullGroups n r.val t.val).take (laneFullGroups n r.val t.val).length) := by
      rw [List.take_length, ← htr, htr0]
    exact groupEntries_take_inj hjle (Nat.le_refl _) this
  subst hjlen
  rw [atPC] at hpc0
  cases st with
  | pre _ => exact False.elim hpc0
  | laneEntry _ _ =>
    obtain ⟨_, _, h0⟩ := hpc0
    simp [laneFullGroups_length, k11ExpectedGroups_length] at h0
  | laneCursor _ _ _ _ => obtain ⟨_, _, _, hlt, _⟩ := hpc0; omega
  | done a =>
    obtain ⟨rfl, _⟩ := hpc0
    have hseg : ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).segment (.done (laneAgent r.val t.val)) =
        noopSeg (laneAgent r.val t.val) := by
      simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
    have hnext : ((k11BarrierLaunch n w).program (laneAgent r.val t.val)).next
        (.done (laneAgent r.val t.val)) c.mem = .finish := by
      simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
    have mv : step (k11BarrierLaunch n w) c (.agent (laneAgent r.val t.val))
        { c with
          history := c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅]
          pc := Function.update c.pc (laneAgent r.val t.val) none } := by
      simpa [hseg, noopSeg, hnext, Next.cursor] using
        @step.segment _ (k11BarrierLaunch n w) c (laneAgent r.val t.val)
          (.done (laneAgent r.val t.val)) (noopSeg (laneAgent r.val t.val)) c.mem
          atPC hseg.symm rfl (fun p hp => by simp [noopSeg] at hp) rfl
    exact ⟨[.agent (laneAgent r.val t.val)], _, .cons mv (.nil _), rfl,
      fun _ _ => by simp [Machine.trace, Occurrence.event?],
      fun ctr => k11Recorded_snoc_none rfl⟩

/-- Single bump firing helper for `k11_advance_lane_group`. -/
private theorem fireGroup_single_bump {n : Nat} {w : CellWrites} {a : Agent} {m : Machine}
    {b : Bump} (hp : m.pending = []) (hq : Quiet m.history) (hc : K11Counter n b.counter)
    (htr : ∀ ctr, K11Counter n ctr → k11Tracked (k11BarrierLaunch n w) m ctr) :
    ∃ f vs, FireGroup (k11BarrierLaunch n w) a m [⟨a, .bump b, .noValue⟩] f vs := by
  have hacc : (Event.bump b).AccessibleBy (k11BarrierLaunch n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := ⟨a, .bump b, .noValue⟩) ⟨rfl, .inr ⟨b, rfl, hc⟩⟩
  have hfree : ∀ k p md, (k, p, md) ∈ (Event.bump b).accesses → ¬ InFlight m.trace p :=
    fun _ p _ _ => quiet_free hq p
  have hnf : ¬ PendingFence m ⟨a, .bump b, .noValue⟩ := by simp [PendingFence, hp]
  exact ⟨_, _, .cons hacc hfree hnf (.bump _ _ _ (fun _ => htr b.counter hc)) (.nil _)⟩

/-- Single satisfied wait firing helper for `k11_advance_lane_group`. -/
private theorem fireGroup_single_wait {n : Nat} {w : CellWrites} {a : Agent} {m : Machine}
    {ctr : Counter} {cmp : Cmp} {k : Nat} {md : Mode}
    (hp : m.pending = []) (hq : Quiet m.history) (hc : K11Counter n ctr)
    (htr : ∀ c', K11Counter n c' → k11Tracked (k11BarrierLaunch n w) m c')
    (hok : cmp.holds (k11Recorded ctr m.history) k) :
    ∃ f vs, FireGroup (k11BarrierLaunch n w) a m [⟨a, .wait ctr cmp k md, .noValue⟩] f vs := by
  have hacc : (Event.wait ctr cmp k md).AccessibleBy (k11BarrierLaunch n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := ⟨a, .wait ctr cmp k md, .noValue⟩) ⟨rfl, .inl ⟨ctr, cmp, k, md, rfl, hc⟩⟩
  have hfree : ∀ k' p md', (k', p, md') ∈ (Event.wait ctr cmp k md).accesses → ¬ InFlight m.trace p :=
    fun _ p _ _ => quiet_free hq p
  have hnf : ¬ PendingFence m ⟨a, .wait ctr cmp k md, .noValue⟩ := by simp [PendingFence, hp]
  exact ⟨_, _, .cons hacc hfree hnf (.wait _ _ _ _ _ _ (htr ctr hc) hok) (.nil _)⟩

/-- Satisfied CAS pair firing helper for `k11_advance_lane_group`. -/
private theorem fireGroup_cas_pair {n : Nat} {w : CellWrites} {a : Agent} {m : Machine}
    {p : Addr} {exp nv : Nat} {md₁ md₂ : Mode}
    (hp : m.pending = []) (hq : Quiet m.history) (hc : K11Counter n (.word p))
    (htr : ∀ c', K11Counter n c' → k11Tracked (k11BarrierLaunch n w) m c')
    (hok : k11Recorded (.word p) m.history = exp) :
    ∃ f vs, FireGroup (k11BarrierLaunch n w) a m
      [⟨a, .wait (.word p) .eq exp md₁, .noValue⟩,
       ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩] f vs := by
  let e₁ : Emission := ⟨a, .wait (.word p) .eq exp md₁, .noValue⟩
  let e₂ : Emission := ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩
  have hacc₁ : e₁.event.AccessibleBy (k11BarrierLaunch n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := e₁) ⟨rfl, .inl ⟨.word p, .eq, exp, md₁, rfl, hc⟩⟩
  have hfree₁ : ∀ k' q md', (k', q, md') ∈ e₁.event.accesses → ¬ InFlight m.trace q :=
    fun _ q _ _ => quiet_free hq q
  have hnf₁ : ¬ PendingFence m e₁ := by simp [PendingFence, hp]
  have hf₁ : Fire (k11BarrierLaunch n w) m e₁ m.mem m.pending (some (.of .nat (k11Recorded (.word p) m.history))) :=
    .wait _ _ _ _ _ _ (htr (.word p) hc) hok
  let m₁ : Machine := ⟨m.mem, m.history ++ [.issued a e₁], m.pending⟩
  have hq₁ : Quiet m₁.history := by
    intro ae hae tf he
    obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
    rcases List.mem_append.mp ho with ho | ho
    · exact hq ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
    · simp only [List.mem_singleton] at ho; subst ho
      simp only [Occurrence.event?, Option.some.injEq] at heo
      rw [← heo] at he; cases he
  have hacc₂ : e₂.event.AccessibleBy (k11BarrierLaunch n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := e₂) ⟨rfl, .inr ⟨_, rfl, hc⟩⟩
  have hfree₂ : ∀ k' q md', (k', q, md') ∈ e₂.event.accesses → ¬ InFlight m₁.trace q :=
    fun _ q _ _ => quiet_free hq₁ q
  have hnf₂ : ¬ PendingFence m₁ e₂ := by simp [PendingFence, m₁, hp]
  have hf₂ : Fire (k11BarrierLaunch n w) m₁ e₂
      (bumpMem (k11BarrierLaunch n w).cells m₁.mem ⟨.word p, .set, nv, md₂⟩ 0) m₁.pending none :=
    .bump _ _ 0 (fun h => by cases h)
  exact ⟨_, _, .cons hacc₁ hfree₁ hnf₁ hf₁ (.cons hacc₂ hfree₂ hnf₂ hf₂ (.nil _))⟩

/-- Wave 1: finish all `preAgent r` (`r ∈ rs`). -/
private theorem k11_wave1 {n : Nat} {w : CellWrites} {s : DistState} (init : K11Initial n s)
    (rs : List (Fin n)) (hnodup : rs.Nodup) :
    ∀ {sched} {c : Config (K11BarrierState n)},
      Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c →
      (∀ r ∈ rs, c.pc (preAgent r.val) = some (.ready (.pre r))) →
      ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
        (∀ r ∈ rs, c'.pc (preAgent r.val) = none) ∧
        (∀ a, (∀ r ∈ rs, a ≠ preAgent r.val) → c'.pc a = c.pc a) ∧
        (∀ ctr, k11Recorded ctr c'.history =
          if ∃ r ∈ rs, ctr = Stream.streamCounter r.val Bool.false
          then k11Recorded ctr c.history + 1 else k11Recorded ctr c.history) ∧
        (∀ (q : Fin n) (t : Fin 128),
          c'.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val)) =
            c.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val))) := by
  induction rs with
  | nil =>
    intro sched c _ _
    exact ⟨[], c, .nil _, (fun _ h => by cases h), (fun _ _ => rfl), (fun _ => by simp), (fun _ _ => rfl)⟩
  | cons r rest ih =>
    intro sched c run hready
    obtain ⟨hnotmem, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨cs1, c1, r1, hpc1, hrec1, htr1⟩ := k11_run_pre init run r (hready r (List.mem_cons_self ..))
    have hready1 : ∀ r' ∈ rest, c1.pc (preAgent r'.val) = some (.ready (.pre r')) := fun r' hr' => by
      rw [hpc1, Function.update_of_ne (fun h => hnotmem (by have := Fin.ext (preAgent_inj h); subst this; exact hr'))]
      exact hready r' (List.mem_cons_of_mem _ hr')
    obtain ⟨cs2, c2, r2, hnone2, hother2, hrec2, htr2⟩ := ih hnd (run_trans run r1) hready1
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ?_, ?_, ?_, fun q t => (htr2 q t).trans (htr1 q t)⟩
    · intro r' hr'
      rcases List.mem_cons.mp hr' with rfl | hr'
      · rw [hother2 _ (fun r'' hr'' h => hnotmem (by have := Fin.ext (preAgent_inj h); subst this; exact hr'')), hpc1]
        simp
      · exact hnone2 r' hr'
    · intro a ha
      rw [hother2 a (fun r' hr' => ha r' (List.mem_cons_of_mem _ hr')), hpc1,
        Function.update_of_ne (ha r (List.mem_cons_self ..))]
    · intro ctr
      rw [hrec2 ctr, hrec1 ctr]
      by_cases h1 : ctr = Stream.streamCounter r.val Bool.false
      · have h2 : ¬ ∃ r' ∈ rest, ctr = Stream.streamCounter r'.val Bool.false := by
          rintro ⟨r', hr', heq⟩
          rw [h1] at heq
          have : r = r' := Fin.ext (by simpa [Stream.streamCounter, Stream.mark] using heq)
          exact hnotmem (this ▸ hr')
        rw [if_neg h2, if_pos h1, if_pos ⟨r, List.mem_cons_self .., h1⟩]
      · simp [h1]

/-- Generic wave over a nodup list of lanes `(r, t)` advancing each by 1 group. -/
private theorem k11_lane_wave {n : Nat} {w : CellWrites} {s : DistState}
    (jOf : Fin n → Fin 128 → Nat)
    (P : Config (K11BarrierState n) → List (Fin n × Fin 128) → Prop)
    (hstep : ∀ {sched c}, Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c →
      ∀ (r : Fin n) (t : Fin 128) (rest : List (Fin n × Fin 128)),
      (r, t) ∉ rest → P c ((r, t) :: rest) →
      (∃ st, c.pc (laneAgent r.val t.val) = some (.ready st)) →
      c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
        groupEntries ((laneFullGroups n r.val t.val).take (jOf r t)) →
      ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
        (∃ st', c'.pc = Function.update c.pc (laneAgent r.val t.val) (some (.ready st'))) ∧
        c'.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
          groupEntries ((laneFullGroups n r.val t.val).take (jOf r t + 1)) ∧
        (∀ (q : Fin n) (u : Fin 128), laneAgent q.val u.val ≠ laneAgent r.val t.val →
          c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
            c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) ∧
        P c' rest)
    (lanes : List (Fin n × Fin 128)) (hnodup : lanes.Nodup) :
    ∀ {sched} {c : Config (K11BarrierState n)},
      Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c →
      P c lanes →
      (∀ p ∈ lanes, ∃ st, c.pc (laneAgent p.1.val p.2.val) = some (.ready st)) →
      (∀ p ∈ lanes, c.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups n p.1.val p.2.val).take (jOf p.1 p.2))) →
      ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
        P c' [] ∧
        (∀ p ∈ lanes, ∃ st', c'.pc (laneAgent p.1.val p.2.val) = some (.ready st')) ∧
        (∀ a, (∀ p ∈ lanes, a ≠ laneAgent p.1.val p.2.val) → c'.pc a = c.pc a) ∧
        (∀ p ∈ lanes, c'.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
          groupEntries ((laneFullGroups n p.1.val p.2.val).take (jOf p.1 p.2 + 1))) ∧
        (∀ (q : Fin n) (u : Fin 128), (q, u) ∉ lanes →
          c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
            c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) := by
  induction lanes with
  | nil =>
    intro sched c _ hP _ _
    exact ⟨[], c, .nil _, hP, (fun _ h => by cases h), (fun _ _ => rfl), (fun _ h => by cases h), (fun _ _ _ => rfl)⟩
  | cons rt rest ih =>
    rcases rt with ⟨r, t⟩
    intro sched c run hP hready htr
    obtain ⟨hnm, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨cs1, c1, r1, ⟨st1, hpc1⟩, htr1_self, htr1_other, hP1⟩ :=
      hstep run r t rest hnm hP (hready (r, t) (List.mem_cons_self ..)) (htr (r, t) (List.mem_cons_self ..))
    have hne_rest : ∀ p ∈ rest, laneAgent p.1.val p.2.val ≠ laneAgent r.val t.val := fun p hp h => by
      obtain ⟨h1, h2⟩ := laneAgent_inj h
      exact hnm (by cases p; have : (r, t) = (_, _) := Prod.ext (Fin.ext h1.symm) (Fin.ext h2.symm); rwa [this])
    have hready1 : ∀ p ∈ rest, ∃ st, c1.pc (laneAgent p.1.val p.2.val) = some (.ready st) := fun p hp => by
      rw [hpc1, Function.update_of_ne (hne_rest p hp)]
      exact hready p (List.mem_cons_of_mem _ hp)
    have htr1 : ∀ p ∈ rest, c1.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups n p.1.val p.2.val).take (jOf p.1 p.2)) := fun p hp => by
      rw [htr1_other p.1 p.2 (hne_rest p hp)]
      exact htr p (List.mem_cons_of_mem _ hp)
    obtain ⟨cs2, c2, r2, hP2, hready2, hother2, htr2_in, htr2_out⟩ :=
      ih hnd (run_trans run r1) hP1 hready1 htr1
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, hP2, ?_, ?_, ?_, ?_⟩
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · rw [hother2 _ (fun p' hp' h => hne_rest p' hp' h.symm), hpc1]
        exact ⟨st1, by simp⟩
      · exact hready2 p hp
    · intro a ha
      rw [hother2 a (fun p hp => ha p (List.mem_cons_of_mem _ hp)), hpc1,
        Function.update_of_ne (ha (r, t) (List.mem_cons_self ..))]
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · rw [htr2_out r t hnm, htr1_self]
      · exact htr2_in p hp
    · intro q u hq
      have hne1 : laneAgent q.val u.val ≠ laneAgent r.val t.val := fun h => by
        obtain ⟨h1, h2⟩ := laneAgent_inj h
        exact hq (List.mem_cons.mpr (.inl (Prod.ext (Fin.ext h1) (Fin.ext h2))))
      rw [htr2_out q u (fun h => hq (List.mem_cons_of_mem _ h)), htr1_other q u hne1]

/-- Final wave: finish all ready lanes at `j = L.length` to `pc = none`. -/
private theorem k11_finish_wave {n : Nat} {w : CellWrites} {s : DistState}
    (lanes : List (Fin n × Fin 128)) (hnodup : lanes.Nodup) :
    ∀ {sched} {c : Config (K11BarrierState n)},
      Run (k11BarrierLaunch n w) ((k11BarrierLaunch n w).initial s) sched c →
      (∀ p ∈ lanes, ∃ st, c.pc (laneAgent p.1.val p.2.val) = some (.ready st)) →
      (∀ p ∈ lanes, c.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries (laneFullGroups n p.1.val p.2.val)) →
      ∃ cs c', Run (k11BarrierLaunch n w) c cs c' ∧
        (∀ p ∈ lanes, c'.pc (laneAgent p.1.val p.2.val) = none) ∧
        (∀ a, (∀ p ∈ lanes, a ≠ laneAgent p.1.val p.2.val) → c'.pc a = c.pc a) := by
  induction lanes with
  | nil =>
    intro sched c _ _ _
    exact ⟨[], c, .nil _, (fun _ h => by cases h), (fun _ _ => rfl)⟩
  | cons rt rest ih =>
    rcases rt with ⟨r, t⟩
    intro sched c run hready htr
    obtain ⟨hnm, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨cs1, c1, r1, hpc1, htr1, _⟩ :=
      k11_finish_lane run r t (hready (r, t) (List.mem_cons_self ..)) (htr (r, t) (List.mem_cons_self ..))
    have hne_rest : ∀ p ∈ rest, laneAgent p.1.val p.2.val ≠ laneAgent r.val t.val := fun p hp h => by
      obtain ⟨h1, h2⟩ := laneAgent_inj h
      exact hnm (by cases p; have : (r, t) = (_, _) := Prod.ext (Fin.ext h1.symm) (Fin.ext h2.symm); rwa [this])
    obtain ⟨cs2, c2, r2, hnone2, hother2⟩ :=
      ih hnd (run_trans run r1)
        (fun p hp => by rw [hpc1, Function.update_of_ne (hne_rest p hp)]; exact hready p (List.mem_cons_of_mem _ hp))
        (fun p hp => by rw [htr1 p.1 p.2]; exact htr p (List.mem_cons_of_mem _ hp))
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ?_, ?_⟩
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · rw [hother2 _ (fun p' hp' h => hne_rest p' hp' h.symm), hpc1]; simp
      · exact hnone2 p hp
    · intro a ha
      rw [hother2 a (fun p hp => ha p (List.mem_cons_of_mem _ hp)), hpc1,
        Function.update_of_ne (ha (r, t) (List.mem_cons_self ..))]

private def allLanes (n : Nat) : List (Fin n × Fin 128) :=
  (List.finRange n).flatMap fun r => (List.finRange 128).map fun t => (r, t)

private theorem allLanes_mem {n : Nat} (r : Fin n) (t : Fin 128) : (r, t) ∈ allLanes n :=
  List.mem_flatMap.mpr ⟨r, List.mem_finRange r, List.mem_map.mpr ⟨t, List.mem_finRange t, rfl⟩⟩

private theorem allLanes_nodup (n : Nat) : (allLanes n).Nodup := by
  unfold allLanes
  rw [List.nodup_flatMap]
  refine ⟨fun r _ => (List.nodup_finRange 128).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
  exact (List.nodup_finRange n).imp fun hne x hx₁ hx₂ => by
    obtain ⟨_, _, h1⟩ := List.mem_map.mp hx₁
    obtain ⟨_, _, h2⟩ := List.mem_map.mp hx₂
    exact hne (Prod.mk.inj (h1.trans h2.symm)).1

private def activeLanes (n : Nat) (fits : n ≤ 128) : List (Fin n × Fin 128) :=
  (List.finRange n).flatMap fun r => (List.finRange n).map fun t => (r, ⟨t.val, t.isLt.trans_le fits⟩)

private theorem activeLanes_mem {n : Nat} (fits : n ≤ 128) (r : Fin n) (t : Fin 128) :
    (r, t) ∈ activeLanes n fits ↔ t.val < n := by
  unfold activeLanes
  simp only [List.mem_flatMap, List.mem_finRange, true_and, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨_, t', rfl, rfl⟩; exact t'.isLt
  · intro ht; exact ⟨r, ⟨t.val, ht⟩, rfl, Fin.ext rfl⟩

private theorem activeLanes_nodup (n : Nat) (fits : n ≤ 128) : (activeLanes n fits).Nodup := by
  unfold activeLanes
  rw [List.nodup_flatMap]
  refine ⟨fun r _ => (List.nodup_finRange n).map (fun a b h => Fin.ext (congrArg (Fin.val : Fin 128 → Nat) (Prod.mk.inj h).2)), ?_⟩
  exact (List.nodup_finRange n).imp fun hne x hx₁ hx₂ => by
    obtain ⟨_, _, h1⟩ := List.mem_map.mp hx₁
    obtain ⟨_, _, h2⟩ := List.mem_map.mp hx₂
    exact hne (Prod.mk.inj (h1.trans h2.symm)).1

private theorem allLanes_countP_rank {n : Nat} (r : Fin n) :
    (allLanes n).countP (fun p => decide (p.1 = r)) = 128 := by
  unfold allLanes
  have hfm : ∀ (rs : List (Fin n)),
      (rs.flatMap fun q => (List.finRange 128).map fun t => (q, t)).countP
        (fun p => decide (p.1 = r)) =
      (rs.countP (fun q => decide (q = r))) * 128 := by
    intro rs
    induction rs with
    | nil => simp
    | cons q rest ih =>
      simp only [List.flatMap_cons, List.countP_append, List.countP_map, List.countP_cons, ih]
      by_cases hqr : q = r
      · subst hqr
        have hmap : ((List.finRange 128).countP (fun _ => Bool.true)) = 128 := by
          rw [List.countP_eq_length_filter, List.filter_eq_self.2 (fun _ _ => rfl), List.length_finRange]
        simp [Function.comp_def, hmap, Nat.add_mul, Nat.add_comm]
      · have hmap : ((List.finRange 128).countP (fun _ => Bool.false)) = 0 := by
          rw [List.countP_eq_length_filter, List.filter_eq_nil_iff.2 (fun _ _ => Bool.false_ne_true), List.length_nil]
        simp [Function.comp_def, hqr, hmap]
  rw [hfm]
  have h1 : (List.finRange n).countP (fun q => decide (q = r)) = 1 := by
    have hc : (List.finRange n).count r = 1 := by
      rw [List.Nodup.count (List.nodup_finRange n), if_pos (List.mem_finRange r)]
    simpa [List.count_eq_countP, BEq.beq] using hc
  omega

private theorem k11Recorded_snoc_cas (h : History) (a b : Agent) (p : Addr)
    (exp nv : Nat) (md₁ md₂ : Mode) (ctr : Counter) :
    k11Recorded ctr
      (h ++ [⟨b, .wait (.word p) .eq exp md₁, .noValue⟩,
             ⟨b, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩].map (.issued a)) =
      if ctr = .word p then nv else k11Recorded ctr h := by
  simp only [List.map_cons, List.map_nil]
  have heq : h ++ [.issued a ⟨b, .wait (.word p) .eq exp md₁, .noValue⟩,
                   .issued a ⟨b, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩] =
      (h ++ [.issued a ⟨b, .wait (.word p) .eq exp md₁, .noValue⟩]) ++
        [.issued a ⟨b, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩] := by simp
  rw [heq, k11Recorded_snoc_bump, k11Recorded_snoc_wait]
  by_cases hc : ctr = .word p
  · simp [hc, SignalOp.apply]
  · have hne : Counter.word p ≠ ctr := Ne.symm hc
    simp [hc, hne]

private theorem laneFullGroups_getElem_one_active {n r t : Nat} (hact : t < n) :
    (laneFullGroups n r t)[1]? = some (w0 r t, [s1 r t]) := by
  simp [laneFullGroups, k11ExpectedGroups, hact]

private theorem laneFullGroups_getElem_two_active {n r t : Nat} (hact : t < n) :
    (laneFullGroups n r t)[2]? = some (w1 r t, [s0 r t]) := by
  simp [laneFullGroups, k11ExpectedGroups, hact]

private theorem laneFullGroups_getElem_ctaArrive (n r t : Nat) :
    (laneFullGroups n r t)[if t < n then 3 else 1]? = some (ctaArriveEmission r t, []) := by
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact, ctaArriveEmission]

private theorem laneFullGroups_getElem_ctaExit (n r t : Nat) :
    (laneFullGroups n r t)[if t < n then 4 else 2]? = some (ctaExitEmission r t, []) := by
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact, ctaExitEmission]

private theorem laneFullGroups_getElem_post (n r t : Nat) :
    (laneFullGroups n r t)[if t < n then 5 else 3]? = some (postEmission r t, []) := by
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact]

private theorem laneFullGroups_take_post_done (n r t : Nat) :
    (laneFullGroups n r t).take ((if t < n then 5 else 3) + 1) = laneFullGroups n r t := by
  apply List.take_of_length_le
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact]

/-- **Completion (`Completes`)** of `k11BarrierLaunch n w` via an explicit 7-wave schedule
for every rank count `n ≤ 128` and every zero-initialized state `K11Initial n s`. -/
theorem k11BarrierLaunch_completes (n : Nat) (fits : n ≤ 128) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) : Completes (k11BarrierLaunch n w) s := by
  let l := k11BarrierLaunch n w
  let c0 := l.initial s
  have run0 : Run l c0 [] c0 := .nil c0
  -- Wave 1: all preAgent r finish; Stream.streamCounter r false = 1; flags and phases = 0
  obtain ⟨cs1, c1, r1, hpre1, hother1, hrec1, htr1⟩ :=
    k11_wave1 init (List.finRange n) (List.nodup_finRange n) run0 (fun r _ => by
      simp [c0, l, Launch.initial, k11BarrierLaunch, preAgent, Stream.host, r.isLt])
  have run1 := run_trans run0 r1
  have hlaneReady1 : ∀ p ∈ allLanes n, ∃ st, c1.pc (laneAgent p.1.val p.2.val) = some (.ready st) := fun p _ => by
    rw [hother1 _ (fun r _ => (preAgent_ne_laneAgent r.val p.1.val p.2.val).symm)]
    exact ⟨.laneEntry p.1 p.2, by simp [c0, l, Launch.initial, k11BarrierLaunch, laneAgent, Stream.lane, p.1.isLt, p.2.isLt]⟩
  have hlaneTr1 : ∀ p ∈ allLanes n,
      c1.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups n p.1.val p.2.val).take 0) := fun p _ => by
    rw [htr1 p.1 p.2]; simp [c0, Launch.initial, Machine.trace, groupEntries]
  have hrec1_stream : ∀ r : Fin n, k11Recorded (Stream.streamCounter r.val Bool.false) c1.history = 1 := fun r => by
    rw [hrec1, if_pos ⟨r, List.mem_finRange r, rfl⟩]; rfl
  have hrec1_flag : ∀ r t : Fin n, k11Recorded (.word (flag r.val t.val)) c1.history = 0 := fun r t => by
    rw [hrec1]
    have hno : ¬ ∃ q ∈ List.finRange n, Counter.word (flag r.val t.val) = Stream.streamCounter q.val Bool.false := by
      rintro ⟨q, _, h⟩; simp [Stream.streamCounter, Stream.mark, flag] at h
    rw [if_neg hno]; rfl
  have hrec1_phase : ∀ r : Fin n, k11Recorded (phase r.val) c1.history = 0 := fun r => by
    rw [hrec1]
    have hno : ¬ ∃ q ∈ List.finRange n, phase r.val = Stream.streamCounter q.val Bool.false := by
      rintro ⟨q, _, h⟩; simp [Stream.streamCounter, phase] at h
    rw [if_neg hno]; rfl
  -- Wave 2: all lanes take entryEmission (j = 0 -> 1); counters unchanged
  let P2 (c : Config (K11BarrierState n)) (_ : List (Fin n × Fin 128)) : Prop :=
    (∀ r : Fin n, k11Recorded (Stream.streamCounter r.val Bool.false) c.history = 1) ∧
    (∀ r t : Fin n, k11Recorded (.word (flag r.val t.val)) c.history = 0) ∧
    (∀ r : Fin n, k11Recorded (phase r.val) c.history = 0)
  obtain ⟨cs2, c2, r2, hP2, hready2, hother2, htr2, _⟩ :=
    k11_lane_wave (fun _ _ => 0) P2
      (fun run r t rest _ hP hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group init run r t 0 hrd htr (laneFullGroups_getElem_zero n r.val t.val)
            (fun m hp hq htrk hrm =>
              fireGroup_single_wait hp hq (.stream r Bool.false) htrk
                (by change 1 ≤ k11Recorded _ m.history; rw [hrm, hP.1 r]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o, ?_, ?_, ?_⟩
        · intro q; rw [hrec']; simpa [entryEmission, take, k11Recorded_snoc_wait] using hP.1 q
        · intro q u; rw [hrec']; simpa [entryEmission, take, k11Recorded_snoc_wait] using hP.2.1 q u
        · intro q; rw [hrec']; simpa [entryEmission, take, k11Recorded_snoc_wait] using hP.2.2 q)
      (allLanes n) (allLanes_nodup n) run1 ⟨hrec1_stream, hrec1_flag, hrec1_phase⟩ hlaneReady1 hlaneTr1
  have run2 := run_trans run1 r2
  have hpre2 : ∀ r : Fin n, c2.pc (preAgent r.val) = none := fun r => by
    rw [hother2 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre1 r (List.mem_finRange r)
  -- Wave 3: active lanes execute (w0 r t, [s1 r t]) (j = 1 -> 2), setting flag t r = 1
  let P3 (c : Config (K11BarrierState n)) (rem : List (Fin n × Fin 128)) : Prop :=
    (∀ p ∈ rem, p.2.val < n) ∧
    (∀ (r t : Fin n),
      k11Recorded (.word (flag t.val r.val)) c.history =
        if (r, ⟨t.val, t.isLt.trans_le fits⟩) ∈ rem then 0 else 1) ∧
    (∀ r : Fin n, k11Recorded (phase r.val) c.history = 0)
  obtain ⟨cs3, c3, r3, hP3, hready3_act, hother3, htr3_act, htr3_inact⟩ :=
    k11_lane_wave (fun _ _ => 1) P3
      (fun run r t rest hnm hP hrd htr => by
        have hact : t.val < n := hP.1 (r, t) (List.mem_cons_self ..)
        let t' : Fin n := ⟨t.val, hact⟩
        have ht_zero := hP.2.1 r t'
        simp only [t', List.mem_cons_self, ↓reduceIte] at ht_zero
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group init run r t 1 hrd htr (laneFullGroups_getElem_one_active hact)
            (fun m hp hq htrk hrm =>
              fireGroup_cas_pair hp hq (.flag t' r) htrk (by rw [hrm, ht_zero]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o,
          fun p hp => hP.1 p (List.mem_cons_of_mem _ hp), ?_, ?_⟩
        · intro q u
          rw [hrec']
          dsimp only [w0, s1]
          rw [k11Recorded_snoc_cas]
          by_cases hqu : Counter.word (flag u.val q.val) = Counter.word (flag t.val r.val)
          · obtain ⟨hu, hq⟩ := flag_inj' (Counter.word.inj hqu)
            have hq' : q = r := Fin.ext hq
            have hu' : (⟨u.val, u.isLt.trans_le fits⟩ : Fin 128) = t := Fin.ext hu
            subst hq'
            rw [if_pos hqu, hu', if_neg hnm]
          · rw [if_neg hqu, hP.2.1 q u]
            have hne : (q, (⟨u.val, u.isLt.trans_le fits⟩ : Fin 128)) ≠ (r, t) := by
              intro h; apply hqu
              have h1 := congrArg (fun x => x.1.val) h
              have h2 := congrArg (fun x => x.2.val) h
              dsimp at h1 h2; rw [h1, h2]
            simp [List.mem_cons, hne]
        · intro q
          rw [hrec']
          dsimp only [w0, s1]
          rw [k11Recorded_snoc_cas]
          have hne : phase q.val ≠ .word (flag t.val r.val) := by simp [phase]
          rw [if_neg hne, hP.2.2 q])
      (activeLanes n fits) (activeLanes_nodup n fits) run2
      ⟨fun p hp => (activeLanes_mem fits p.1 p.2).mp hp,
       fun r t => by simp [hP2.2.1 t r, activeLanes_mem fits r ⟨t.val, t.isLt.trans_le fits⟩, t.isLt],
       hP2.2.2⟩
      (fun p _ => hready2 p (allLanes_mem p.1 p.2))
      (fun p _ => htr2 p (allLanes_mem p.1 p.2))
  have run3 := run_trans run2 r3
  have hpre3 : ∀ r : Fin n, c3.pc (preAgent r.val) = none := fun r => by
    rw [hother3 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre2 r
  -- Wave 4: active lanes execute (w1 r t, [s0 r t]) (j = 2 -> 3), resetting flag r t = 0
  let P4 (c : Config (K11BarrierState n)) (rem : List (Fin n × Fin 128)) : Prop :=
    (∀ p ∈ rem, p.2.val < n) ∧
    (∀ (r t : Fin n),
      k11Recorded (.word (flag r.val t.val)) c.history =
        if (r, ⟨t.val, t.isLt.trans_le fits⟩) ∈ rem then 1 else 0) ∧
    (∀ r : Fin n, k11Recorded (phase r.val) c.history = 0)
  obtain ⟨cs4, c4, r4, hP4, hready4_act, hother4, htr4_act, htr4_inact⟩ :=
    k11_lane_wave (fun _ _ => 2) P4
      (fun run r t rest hnm hP hrd htr => by
        have hact : t.val < n := hP.1 (r, t) (List.mem_cons_self ..)
        let t' : Fin n := ⟨t.val, hact⟩
        have ht_one := hP.2.1 r t'
        simp only [t', List.mem_cons_self, ↓reduceIte] at ht_one
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group init run r t 2 hrd htr (laneFullGroups_getElem_two_active hact)
            (fun m hp hq htrk hrm =>
              fireGroup_cas_pair hp hq (.flag r t') htrk (by rw [hrm, ht_one]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o,
          fun p hp => hP.1 p (List.mem_cons_of_mem _ hp), ?_, ?_⟩
        · intro q u
          rw [hrec']
          dsimp only [w1, s0]
          rw [k11Recorded_snoc_cas]
          by_cases hqu : Counter.word (flag q.val u.val) = Counter.word (flag r.val t.val)
          · obtain ⟨hq, hu⟩ := flag_inj' (Counter.word.inj hqu)
            have hq' : q = r := Fin.ext hq
            have hu' : (⟨u.val, u.isLt.trans_le fits⟩ : Fin 128) = t := Fin.ext hu
            subst hq'
            rw [if_pos hqu, hu', if_neg hnm]
          · rw [if_neg hqu, hP.2.1 q u]
            have hne : (q, (⟨u.val, u.isLt.trans_le fits⟩ : Fin 128)) ≠ (r, t) := by
              intro h; apply hqu
              have h1 := congrArg (fun x => x.1.val) h
              have h2 := congrArg (fun x => x.2.val) h
              dsimp at h1 h2; rw [h1, h2]
            simp [List.mem_cons, hne]
        · intro q
          rw [hrec']
          dsimp only [w1, s0]
          rw [k11Recorded_snoc_cas]
          have hne : phase q.val ≠ .word (flag r.val t.val) := by simp [phase]
          rw [if_neg hne, hP.2.2 q])
      (activeLanes n fits) (activeLanes_nodup n fits) run3
      ⟨fun p hp => (activeLanes_mem fits p.1 p.2).mp hp,
       fun r t => by
         have h1 : k11Recorded (.word (flag r.val t.val)) c3.history = 1 := by
           simpa using hP3.2.1 t r
         simp [h1, activeLanes_mem fits r ⟨t.val, t.isLt.trans_le fits⟩, t.isLt],
       hP3.2.2⟩
      hready3_act htr3_act
  have run4 := run_trans run3 r4
  have hpre4 : ∀ r : Fin n, c4.pc (preAgent r.val) = none := fun r => by
    rw [hother4 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre3 r
  have hready4_all : ∀ p ∈ allLanes n, ∃ st, c4.pc (laneAgent p.1.val p.2.val) = some (.ready st) := fun p _ => by
    by_cases hact : p.2.val < n
    · exact hready4_act p ((activeLanes_mem fits p.1 p.2).mpr hact)
    · have hnotin : p ∉ activeLanes n fits := fun hm => hact ((activeLanes_mem fits p.1 p.2).mp hm)
      have hne_act : ∀ q ∈ activeLanes n fits, laneAgent p.1.val p.2.val ≠ laneAgent q.1.val q.2.val := by
        intro q hq heq
        obtain ⟨h1, h2⟩ := laneAgent_inj heq
        exact hnotin (by
          have : p = q := Prod.ext (Fin.ext h1) (Fin.ext h2)
          rwa [this])
      rw [hother4 _ hne_act, hother3 _ hne_act]
      exact hready2 p (allLanes_mem p.1 p.2)
  have htr4_all : ∀ p ∈ allLanes n,
      c4.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups n p.1.val p.2.val).take (if p.2.val < n then 3 else 1)) := fun p _ => by
    by_cases hact : p.2.val < n
    · simp only [hact, ↓reduceIte]
      exact htr4_act p ((activeLanes_mem fits p.1 p.2).mpr hact)
    · simp only [hact, ↓reduceIte]
      have hnotin : p ∉ activeLanes n fits := fun hm => hact ((activeLanes_mem fits p.1 p.2).mp hm)
      rw [htr4_inact p.1 p.2 hnotin, htr3_inact p.1 p.2 hnotin]
      exact htr2 p (allLanes_mem p.1 p.2)
  -- Wave 5: all lanes execute ctaArriveEmission (j = (3 or 1) -> (4 or 2)), raising each phase r to 128
  let P5 (c : Config (K11BarrierState n)) (rem : List (Fin n × Fin 128)) : Prop :=
    ∀ r : Fin n, k11Recorded (phase r.val) c.history + rem.countP (fun p => decide (p.1 = r)) = 128
  obtain ⟨cs5, c5, r5, hP5, hready5, hother5, htr5, _⟩ :=
    k11_lane_wave (fun _ t => if t.val < n then 3 else 1) P5
      (fun run r t rest _ hP hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group init run r t (if t.val < n then 3 else 1) hrd htr
            (laneFullGroups_getElem_ctaArrive n r.val t.val)
            (fun m hp hq htrk _ => fireGroup_single_bump hp hq (.phase r) htrk)
        refine ⟨cs', c', r', hpc', htr_s, htr_o, fun q => ?_⟩
        rw [hrec']
        dsimp only [ctaArriveEmission]
        simp only [List.map_cons, List.map_nil]
        rw [k11Recorded_snoc_bump]
        have hq := hP q
        simp only [List.countP_cons] at hq
        by_cases hqr : r = q
        · subst hqr
          simp only [↓reduceIte, SignalOp.apply, decide_true] at hq ⊢
          omega
        · have hne : phase r.val ≠ phase q.val := by
            intro h; exact hqr (Fin.ext (by simpa [phase] using h))
          simp only [hne, ↓reduceIte, hqr, decide_false, Bool.false_eq_true] at hq ⊢
          omega)
      (allLanes n) (allLanes_nodup n) run4
      (fun r => by rw [hP4.2.2 r, allLanes_countP_rank r, Nat.zero_add])
      hready4_all htr4_all
  have run5 := run_trans run4 r5
  have hpre5 : ∀ r : Fin n, c5.pc (preAgent r.val) = none := fun r => by
    rw [hother5 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre4 r
  have hphase5 : ∀ r : Fin n, k11Recorded (phase r.val) c5.history = 128 := fun r => by
    have := hP5 r; simp at this; exact this
  have htr5' : ∀ p ∈ allLanes n,
      c5.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups n p.1.val p.2.val).take (if p.2.val < n then 4 else 2)) := fun p hp => by
    have := htr5 p hp
    by_cases hact : p.2.val < n <;> simpa [hact] using this
  -- Wave 6: all lanes execute ctaExitEmission (j = (4 or 2) -> (5 or 3))
  let P6 (c : Config (K11BarrierState n)) (_ : List (Fin n × Fin 128)) : Prop :=
    ∀ r : Fin n, k11Recorded (phase r.val) c.history = 128
  obtain ⟨cs6, c6, r6, _, hready6, hother6, htr6, _⟩ :=
    k11_lane_wave (fun _ t => if t.val < n then 4 else 2) P6
      (fun run r t rest _ hP hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group init run r t (if t.val < n then 4 else 2) hrd htr
            (laneFullGroups_getElem_ctaExit n r.val t.val)
            (fun m hp hq htrk hrm =>
              fireGroup_single_wait hp hq (.phase r) htrk
                (by change 128 ≤ k11Recorded (phase r.val) m.history; rw [hrm, hP r]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o, fun q => ?_⟩
        rw [hrec']; simpa [ctaExitEmission, k11Recorded_snoc_wait] using hP q)
      (allLanes n) (allLanes_nodup n) run5 hphase5 hready5 htr5'
  have run6 := run_trans run5 r6
  have hpre6 : ∀ r : Fin n, c6.pc (preAgent r.val) = none := fun r => by
    rw [hother6 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre5 r
  have htr6' : ∀ p ∈ allLanes n,
      c6.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups n p.1.val p.2.val).take (if p.2.val < n then 5 else 3)) := fun p hp => by
    have := htr6 p hp
    by_cases hact : p.2.val < n <;> simpa [hact] using this
  -- Wave 7: all lanes execute postEmission (j = (5 or 3) -> full length), then finish to pc = none
  obtain ⟨cs7, c7, r7, _, hready7, hother7, htr7, _⟩ :=
    k11_lane_wave (fun _ t => if t.val < n then 5 else 3) (fun _ _ => True)
      (fun run r t rest _ _ hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, _⟩ :=
          k11_advance_lane_group init run r t (if t.val < n then 5 else 3) hrd htr
            (laneFullGroups_getElem_post n r.val t.val)
            (fun m hp hq htrk _ => fireGroup_single_bump hp hq (.stream r Bool.true) htrk)
        exact ⟨cs', c', r', hpc', htr_s, htr_o, trivial⟩)
      (allLanes n) (allLanes_nodup n) run6 trivial hready6 htr6'
  have run7 := run_trans run6 r7
  have hpre7 : ∀ r : Fin n, c7.pc (preAgent r.val) = none := fun r => by
    rw [hother7 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre6 r
  have htr7_full : ∀ p ∈ allLanes n,
      c7.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries (laneFullGroups n p.1.val p.2.val) := fun p hp => by
    rw [htr7 p hp, laneFullGroups_take_post_done]
  obtain ⟨cs8, c8, r8, hlane8, hother8⟩ :=
    k11_finish_wave (allLanes n) (allLanes_nodup n) run7 hready7 htr7_full
  have run8 := run_trans run7 r8
  have inv8 := k11BarrierInv_run run8
  have hcomplete : Complete c8 := by
    refine ⟨?_, fun o ho => by rw [inv8.pending] at ho; cases ho⟩
    intro a
    cases hpc : c8.pc a with
    | none => rfl
    | some cur =>
      rcases inv8.live a (by simp [hpc]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
      · have := hother8 (preAgent r.val) (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)
        rw [hpre7 r] at this; rw [this] at hpc; cases hpc
      · have := hlane8 (r, t) (allLanes_mem r t)
        rw [this] at hpc; cases hpc
  exact ⟨_, c8, run8, hcomplete, k11BarrierLaunch_drf n w s _ _ run8⟩

/-! ## 8. Combined Postcondition (`ImplementsAll`) and Axiom Hygiene -/

/-- Postcondition of the one-round K11 barrier launch over zero-initialized flags:
1. Every rank-pair flag `flag r t` (`r, t : Fin n`) is back at `0`.
2. For every sender rank `r₁`, every receiver rank `r₂`, every lane `t₂ : Fin 128`
   (both active `t₂ < n` and inactive `t₂ ≥ n`), and every cell `p`, rank `r₁`'s
   pre-K11 event and lane `(r₂, t₂)`'s post-K11 event both occur in `f.history` and
   satisfy `HB (k11BarrierLaunch n w) f.history p i j`. -/
def K11Post (n : Nat) (w : CellWrites) (f : Config (K11BarrierState n)) : Prop :=
  (∀ r t : Fin n, (f.mem.cell (flag r.val t.val)).readAs .nat = some 0) ∧
  (∀ (r₁ r₂ : Fin n) (t₂ : Fin 128) (p : Addr),
    ∃ i j,
      f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
      f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val)) ∧
      HB (k11BarrierLaunch n w) f.history p i j)

/-- **`ImplementsAll` for the K11 source-cursor launch** (T05 call shape: one round from
zeroed flags, one 4-warp / 128-thread CTA per rank, `n ≤ 128`). -/
theorem k11BarrierLaunch_implementsAll (n : Nat) (fits : n ≤ 128) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) :
    ImplementsAll (k11BarrierLaunch n w) s (K11Post n w) := by
  refine ⟨k11BarrierLaunch_safe n w init, fun sched f run done => ?_⟩
  refine ⟨fun r t => k11BarrierLaunch_flags_zero n fits w init run done r t, ?_⟩
  intro r₁ r₂ t₂ p
  have inv := k11BarrierInv_run run
  let postIdx : Nat := if t₂.val < n then 7 else 3
  have hpostGet : (groupEntries (laneFullGroups n r₂.val t₂.val))[postIdx]? =
      some (laneAgent r₂.val t₂.val, (postEmission r₂.val t₂.val).event) := by
    by_cases hact : t₂.val < n <;>
      simp [postIdx, laneFullGroups, k11ExpectedGroups, hact, groupEntries, postEmission, give]
  obtain ⟨j, atPost, _⟩ := lane_complete_issued inv done r₂ t₂ (k := postIdx)
    (e := postEmission r₂.val t₂.val) rfl rfl hpostGet
  obtain ⟨i, atPre, hhb⟩ := k11BarrierLaunch_hb n fits w init run r₁ r₂ t₂ p atPost
  exact ⟨i, j, atPre, atPost, hhb⟩

/-- Signed (K-T05.4, #1036). **Headline K11 barrier theorem** over the source-cursor launch (`agentProgramLocal` on
the pinned quoted `barrierAt` body, T05 call shape: one round from zeroed flags, one CTA
of four warps = 128 threads per rank, `n ≤ 128`): combines `ImplementsAll` (`SoundLaunch`,
`DRF`, `¬ Fault`, all-to-all pre→post `HB` across all 128 lanes, and every flag back at `0`)
with `Completes`. -/
theorem k11BarrierLaunch_correct (n : Nat) (fits : n ≤ 128) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) :
    ImplementsAll (k11BarrierLaunch n w) s (K11Post n w) ∧
    Completes (k11BarrierLaunch n w) s :=
  ⟨k11BarrierLaunch_implementsAll n fits w init, k11BarrierLaunch_completes n fits w init⟩

#axiomsClean k11BarrierLaunch_sound
#axiomsClean k11BarrierLaunch_drf
#axiomsClean k11BarrierLaunch_noFault
#axiomsClean k11BarrierLaunch_safe
#axiomsClean k11BarrierLaunch_hb
#axiomsClean k11BarrierLaunch_flags_zero
#axiomsClean k11BarrierLaunch_completes
#axiomsClean k11BarrierLaunch_implementsAll
#axiomsClean k11BarrierLaunch_correct

/-! ## 9. Quoted Mutated K11 Bodies and Source-Cursor Cut Certificates (for Negative Checks) -/

/-- Mutation 1 (delete acquire CAS): `barrierAt` with the second CAS loop removed. -/
def barrierNoAcquireAt (symm_flag_ptr : RegionName) (localRank rank ranks : Nat) : Body := triton {
  with dl.simt_exec_region() as (thread_idx, block_size) {
    local_rank = $(localRank)
    rank = $((rank : Int))
    local_world_size = $(ranks)
    local_rank_offset = rank - local_rank
    if thread_idx < local_world_size {
      remote_ptr = dl.symm_at(symm_flag_ptr + local_rank, thread_idx + local_rank_offset)
      while atomic_cas(remote_ptr, 0, 1, "sys", "release") != 0 { pass }
    }
    __syncthreads()
  }
}

/-- Mutation 2 (delete reset CAS): `barrierAt` with the acquire CAS writing `1`
back instead of `0` (keeps the acquire wait on `1`, drops the reset to `0`). -/
def barrierNoResetAt (symm_flag_ptr : RegionName) (localRank rank ranks : Nat) : Body := triton {
  with dl.simt_exec_region() as (thread_idx, block_size) {
    local_rank = $(localRank)
    rank = $((rank : Int))
    local_world_size = $(ranks)
    local_rank_offset = rank - local_rank
    if thread_idx < local_world_size {
      remote_ptr = dl.symm_at(symm_flag_ptr + local_rank, thread_idx + local_rank_offset)
      while atomic_cas(remote_ptr, 0, 1, "sys", "release") != 0 { pass }
    }
    if thread_idx < local_world_size {
      while (atomic_cas(symm_flag_ptr + thread_idx, 1, 1, "sys", "acquire") != 1) { pass }
    }
    __syncthreads()
  }
}

/-- Mutation 3 (delete CTA barrier): `barrierAt` with `__syncthreads()` removed. -/
def barrierNoCtaBarrierAt (symm_flag_ptr : RegionName) (localRank rank ranks : Nat) : Body := triton {
  with dl.simt_exec_region() as (thread_idx, block_size) {
    local_rank = $(localRank)
    rank = $((rank : Int))
    local_world_size = $(ranks)
    local_rank_offset = rank - local_rank
    if thread_idx < local_world_size {
      remote_ptr = dl.symm_at(symm_flag_ptr + local_rank, thread_idx + local_rank_offset)
      while atomic_cas(remote_ptr, 0, 1, "sys", "release") != 0 { pass }
    }
    if thread_idx < local_world_size {
      while (atomic_cas(symm_flag_ptr + thread_idx, 1, 0, "sys", "acquire") != 1) { pass }
    }
  }
}

/-- Write-1 emission replacing `s0 r t` in Mutation 2 (`barrierNoResetAt`). -/
def s1Self (r t : Nat) : Emission :=
  ⟨laneAgent r t, .bump ⟨.word (flag r t), .set, 1, .atomic .sys .relaxed⟩, .noValue⟩

def noAcquireGroups (r t : Nat) : List BarrierGroup :=
  let cta : List BarrierGroup := [(ctaArriveEmission r t, []), (ctaExitEmission r t, [])]
  if t < 2 then (w0 r t, [s1 r t]) :: cta else cta

def noResetGroups (r t : Nat) : List BarrierGroup :=
  let cta : List BarrierGroup := [(ctaArriveEmission r t, []), (ctaExitEmission r t, [])]
  if t < 2 then [(w0 r t, [s1 r t]), (w1 r t, [s1Self r t])] ++ cta else cta

def noCtaGroups (r t : Nat) : List BarrierGroup :=
  if t < 2 then [(w0 r t, [s1 r t]), (w1 r t, [s0 r t])] else []

theorem barrierNoAcquireAt_readFree (r : Nat) :
    Nodes.ReadFree (barrierNoAcquireAt "flag" r r 2).nodes :=
  nodesReadFree_of_bool rfl

theorem barrierNoResetAt_readFree (r : Nat) :
    Nodes.ReadFree (barrierNoResetAt "flag" r r 2).nodes :=
  nodesReadFree_of_bool rfl

theorem barrierNoCtaBarrierAt_readFree (r : Nat) :
    Nodes.ReadFree (barrierNoCtaBarrierAt "flag" r r 2).nodes :=
  nodesReadFree_of_bool rfl

local macro "runK11MutantCut" "[" active:term "," whole:term "," condition:term ","
    tileCondition:term "]" : tactic => `(tactic| (
  try simp only [Cursor.prepare, Body.start, ($whole), sourceArgs, laneArgs, Agent.cta?,
    Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
    Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter,
    pure_bind, bind_pure_comp, Function.comp_apply]
  try simp only [barrierNoAcquireAt, barrierNoResetAt, barrierNoCtaBarrierAt, cutNodes, cutNode,
    noAtomicStmts, noAtomicStmt, Bool.true_and, if_true, List.cons_append, List.nil_append]
  iterate 2
    try simp (config := {maxSteps := 900000}) (disch := decide) only [($condition),
      ($tileCondition), visitWork, visitNodes, visitNode, visitSite, Prefix.run, lowerSite,
      scalarResult, writeCode, BlockState.setReg_same, BlockState.setReg_ne_name,
      Bool.false_eq_true, if_false, true_and, and_true, guard, if_true, Bool.not_false,
      noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Option.bind_some, Bind.bind,
      Option.bind, Functor.map, Option.map, Option.map_some, decide_true, Bool.true_and,
      Option.pure_def, evalOp]
    try simp only [lowerExtra, LanguageExtra.Call.lower, scalarAddr, evalAddr,
      CallSite.checkedReading, Option.join, Frontend.SignalRegion.typedOperand,
      Frontend.SignalRegion.Reading.limit, LanguageExtra.Barrier.events, zero_add, Nat.zero_lt_one,
      Fin.is_lt, true_and, and_true, guard, if_true, Bool.not_false, Bool.true_eq, decide_true,
      Option.pure_def, Bind.bind, Option.bind, List.map_cons, List.map_nil, List.nil_append,
      List.cons_append, Option.isNone_none]
    try simp only [lowerDL, DL.Call.lower, pointerResult, scalarAddress, operandAddress,
      operandNat, operandValue, scalarOperand', pointerAddr, scalarNat, guard, if_true, true_and,
      and_true, Option.pure_def, Bind.bind, Option.bind, Option.map, Functor.map, Option.map_some,
      symmAt, ($active), BlockState.setReg_same]
    try simp (config := {maxSteps := 800000}) (disch := decide) only [CallSite.operandType,
      quotedName', scalarLanes', ($active), symmAt, peerIndex', dif_pos, cast_eq, Region.cast,
      Tile.bop_data, NumericDType.add, NumericDType.sub, sub_self, add_zero, Tile.ptrAdd_data,
      Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, zero_add, homeFlag', peerFlag',
      etaPeerFlag', AccessibleAt, Accessible, or_true, String.reduceBEq, scalarOperand', MemCell.of,
      MemCell.readAs, List.find?, Option.bind, Bind.bind, Option.map, Functor.map, Option.pure_def,
      BlockState.setReg_same, BlockState.setReg_ne_name, List.isEmpty_nil, if_true, guard,
      true_and, and_true]
  try simp only [($tileCondition), scalarLanes', List.all_cons, List.all_nil, stmtWriteFreeBool,
    Bool.and_true, Bool.true_and, SiteEvent.emission, Option.map_none,
    Option.getD_none, guard, if_true, Option.pure_def, Bind.bind, Option.bind]
  exposeK11SpecCut))

set_option maxRecDepth 64000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
theorem noAcquireCuts (r : Fin 2) (t : Fin 128) (s₀ : BlockState) :
    cursorCuts (sourceArgs 2 r.val t.val) (barrierNoAcquireAt "flag" r.val r.val 2).start s₀
      (noAcquireGroups r.val t.val).length = some (noAcquireGroups r.val t.val) := by
  have whole : (barrierNoAcquireAt "flag" r.val r.val 2).wholeSimt = Bool.true := by rfl'
  by_cases act : t.val < 2
  · have hlen : (noAcquireGroups r.val t.val).length = 3 := by simp [noAcquireGroups, act]
    rw [hlen]
    have condition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
          Bool.true := decide_eq_true act
    have tileCondition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => t.val⟩ ⟨fun _ => 2⟩).data PUnit.unit =
          Bool.true := condition
    simp only [noAcquireGroups, act, if_true,
      w0, s1, ctaArriveEmission, ctaExitEmission,
      VeriTile.Tests.E2ReadsFromDetermined.thr, VeriTile.Tests.E2ReadsFromDetermined.sysM,
      laneAgent, Stream.lane, phase, flag]
    iterate 3
      rw [cursorCuts]
      generalize contEq : cursorCuts = continuation
      runK11MutantCut [act, whole, condition, tileCondition]
      rw [← contEq]
      clear contEq continuation
    rw [cursorCuts]
    runK11MutantCut [act, whole, condition, tileCondition]
    rfl'
  · have hlen : (noAcquireGroups r.val t.val).length = 2 := by simp [noAcquireGroups, act]
    rw [hlen]
    have condition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
          Bool.false := decide_eq_false act
    simp only [cursorCuts, Cursor.prepare, Body.start, whole, sourceArgs, laneArgs, Agent.cta?,
      Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
      Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter]
    simp only [barrierNoAcquireAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and,
      if_true, List.cons_append, List.nil_append]
    simp (config := {maxSteps := 900000}) (disch := decide) only [condition, visitWork,
      visitNodes, visitNode, visitSite, Prefix.run, lowerSite, scalarResult, writeCode,
      BlockState.setReg_same, BlockState.setReg_ne_name, Bool.false_eq_true, if_false, and_true,
      guard, if_true, noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Bind.bind,
      Option.bind, Option.map, Bool.true_and, Option.pure_def, evalOp]
    simp only [lowerExtra, LanguageExtra.Call.lower, LanguageExtra.Barrier.events, zero_add,
      Nat.zero_lt_one, Fin.is_lt, and_true, guard, if_true, Option.pure_def, Bind.bind,
      Option.bind, List.map_cons, List.map_nil, List.nil_append, List.cons_append,
      List.all_cons, List.all_nil, stmtWriteFreeBool, Bool.and_true, Bool.true_and,
      SiteEvent.emission, Option.map_none, Option.getD_none]
    simp only [noAcquireGroups, act, if_false, ctaArriveEmission, ctaExitEmission,
      laneAgent, Stream.lane, phase]
    rfl'

set_option maxRecDepth 64000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
theorem noResetCuts (r : Fin 2) (t : Fin 128) (s₀ : BlockState) :
    cursorCuts (sourceArgs 2 r.val t.val) (barrierNoResetAt "flag" r.val r.val 2).start s₀
      (noResetGroups r.val t.val).length = some (noResetGroups r.val t.val) := by
  have whole : (barrierNoResetAt "flag" r.val r.val 2).wholeSimt = Bool.true := by rfl'
  by_cases act : t.val < 2
  · have hlen : (noResetGroups r.val t.val).length = 4 := by simp [noResetGroups, act]
    rw [hlen]
    have condition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
          Bool.true := decide_eq_true act
    have tileCondition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => t.val⟩ ⟨fun _ => 2⟩).data PUnit.unit =
          Bool.true := condition
    simp only [noResetGroups, act, if_true, List.cons_append, List.nil_append,
      w0, s1, w1, s1Self, ctaArriveEmission, ctaExitEmission,
      VeriTile.Tests.E2ReadsFromDetermined.thr, VeriTile.Tests.E2ReadsFromDetermined.sysM,
      laneAgent, Stream.lane, phase, flag]
    iterate 4
      rw [cursorCuts]
      generalize contEq : cursorCuts = continuation
      runK11MutantCut [act, whole, condition, tileCondition]
      rw [← contEq]
      clear contEq continuation
    rw [cursorCuts]
    runK11MutantCut [act, whole, condition, tileCondition]
    rfl'
  · have hlen : (noResetGroups r.val t.val).length = 2 := by simp [noResetGroups, act]
    rw [hlen]
    have condition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
          Bool.false := decide_eq_false act
    simp only [cursorCuts, Cursor.prepare, Body.start, whole, sourceArgs, laneArgs, Agent.cta?,
      Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
      Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter]
    simp only [barrierNoResetAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and,
      if_true, List.cons_append, List.nil_append]
    simp (config := {maxSteps := 900000}) (disch := decide) only [condition, visitWork,
      visitNodes, visitNode, visitSite, Prefix.run, lowerSite, scalarResult, writeCode,
      BlockState.setReg_same, BlockState.setReg_ne_name, Bool.false_eq_true, if_false, and_true,
      guard, if_true, noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Bind.bind,
      Option.bind, Option.map, Bool.true_and, Option.pure_def, evalOp]
    simp only [lowerExtra, LanguageExtra.Call.lower, LanguageExtra.Barrier.events, zero_add,
      Nat.zero_lt_one, Fin.is_lt, and_true, guard, if_true, Option.pure_def, Bind.bind,
      Option.bind, List.map_cons, List.map_nil, List.nil_append, List.cons_append,
      List.all_cons, List.all_nil, stmtWriteFreeBool, Bool.and_true, Bool.true_and,
      SiteEvent.emission, Option.map_none, Option.getD_none]
    simp only [noResetGroups, act, if_false, ctaArriveEmission, ctaExitEmission,
      laneAgent, Stream.lane, phase]
    rfl'

set_option maxRecDepth 64000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
theorem noCtaCuts (r : Fin 2) (t : Fin 128) (s₀ : BlockState) :
    cursorCuts (sourceArgs 2 r.val t.val) (barrierNoCtaBarrierAt "flag" r.val r.val 2).start s₀
      (noCtaGroups r.val t.val).length = some (noCtaGroups r.val t.val) := by
  have whole : (barrierNoCtaBarrierAt "flag" r.val r.val 2).wholeSimt = Bool.true := by rfl'
  by_cases act : t.val < 2
  · have hlen : (noCtaGroups r.val t.val).length = 2 := by simp [noCtaGroups, act]
    rw [hlen]
    have condition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
          Bool.true := decide_eq_true act
    have tileCondition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => t.val⟩ ⟨fun _ => 2⟩).data PUnit.unit =
          Bool.true := condition
    simp only [noCtaGroups, act, if_true,
      w0, s1, w1, s0,
      VeriTile.Tests.E2ReadsFromDetermined.thr, VeriTile.Tests.E2ReadsFromDetermined.sysM,
      laneAgent, Stream.lane, phase, flag]
    iterate 2
      rw [cursorCuts]
      generalize contEq : cursorCuts = continuation
      runK11MutantCut [act, whole, condition, tileCondition]
      rw [← contEq]
      clear contEq continuation
    rw [cursorCuts]
    runK11MutantCut [act, whole, condition, tileCondition]
    rfl'
  · have hlen : (noCtaGroups r.val t.val).length = 0 := by simp [noCtaGroups, act]
    rw [hlen]
    have condition :
        (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
          Bool.false := decide_eq_false act
    simp only [cursorCuts, Cursor.prepare, Body.start, whole, sourceArgs, laneArgs, Agent.cta?,
      Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
      Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter]
    simp only [barrierNoCtaBarrierAt, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and,
      if_true, List.cons_append, List.nil_append]
    simp (config := {maxSteps := 900000}) (disch := decide) only [condition, visitWork,
      visitNodes, visitNode, visitSite, Prefix.run, lowerSite, scalarResult, writeCode,
      BlockState.setReg_same, BlockState.setReg_ne_name, Bool.false_eq_true, if_false, and_true,
      guard, if_true, noAtomicStmts, noAtomicStmt, stepPrefixCode, stepPrefixStmt, Bind.bind,
      Option.bind, Option.map, Bool.true_and, Option.pure_def, evalOp]
    simp only [List.nil_append, List.cons_append, List.append_assoc, List.all_cons, List.all_nil,
      stmtWriteFreeBool, Bool.and_true, Bool.true_and, guard, if_true, Option.isNone_none,
      Option.pure_def, Bind.bind, Option.bind]
    simp only [noCtaGroups, act, if_false]

end VeriTile.Bench.T05.BarrierSpec

#stmtSurfaceSubset VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch_correct ⊆
  [VeriTile.Bench.T05.BarrierSpec.K11BarrierState, VeriTile.Bench.T05.BarrierSpec.K11Initial,
   VeriTile.Bench.T05.BarrierSpec.K11Post, VeriTile.Bench.T05.BarrierSpec.k11BarrierLaunch,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Completes, VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll]
