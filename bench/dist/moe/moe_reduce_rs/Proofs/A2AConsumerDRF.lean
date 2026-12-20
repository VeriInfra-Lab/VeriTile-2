-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: the footprints of the launch's segments along every run, toward its data-race freedom
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerCounter

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 2 (DRF),
first step: which cells the segments of `A2AConsumerSound.launch` read and write.

- `hseg_run`: on every run from launch registers and zero counters, every segment
  occurrence of the history is the footprint of a stage of its agent, on a state whose
  view satisfies that stage's invariant.
- `stage_foot_pure`: a lane's stages, and every consumer-CTA stage except the one after
  the chunk-ready wait, run only pure statements (kernel-checked), so they read and write
  no cell.
- `lane_occ_empty`, `cta_occ`: hence on every run each lane segment occurrence has empty
  footprints, and each CTA segment occurrence has empty footprints or is the stage after
  the chunk-ready wait (the loads of the input rows and the peer stores).

The producers' footprints, the CTA's peer-store stage, the history-position invariant
and `DRF` itself follow in later steps.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerDRF
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
noncomputable section

/-! ### Pure statements read and write no cell

`pureOp`, `pureStmt`, `opReads_of_pureOp` and `stmtsFoot_of_pure` are copied from the
D5 module `RepairedSourceConsumer`, where they are private. -/

def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .intRequire a b | .natRequire a b
  | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

def pureStmt : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

theorem opReads_of_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh),
      pureOp o = Bool.true → ∀ b, opReads o b = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _
  | _, _, .ref .., _, _ | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _
  | _, _, .ptrBase _, _, _ | _, _, .arange _, _, _ => by rw [opReads]
  | _, _, .boolNot a, h, b | _, _, .full _ a, h, b | _, _, .broadcast a _, h, b
  | _, _, .castNatToInt a, h, b | _, _, .castIntToNat a, h, b
  | _, _, .castFloat _ _ a, h, b | _, _, .withPrecision _ _ a, h, b
  | _, _, .expandDim _ a, h, b => by
    rw [opReads]; exact opReads_of_pureOp a h b
  | _, _, .eq _ _ a c, h, b | _, _, .ne _ _ a c, h, b | _, _, .le _ _ a c, h, b
  | _, _, .ge _ _ a c, h, b | _, _, .gt _ _ a c, h, b | _, _, .lt _ _ a c, h, b
  | _, _, .boolAnd _ a c, h, b | _, _, .boolOr _ a c, h, b | _, _, .ptrAdd _ a c, h, b
  | _, _, .add _ _ a c, h, b | _, _, .sub _ _ a c, h, b | _, _, .mul _ _ a c, h, b
  | _, _, .intRequire a c, h, b | _, _, .natRequire a c, h, b
  | _, _, .floorDiv _ _ a c, h, b | _, _, .mod _ _ a c, h, b => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp h
    rw [opReads, opReads_of_pureOp a ha b, opReads_of_pureOp c hc b, Set.empty_union]
  | _, _, .where c x y, h, b => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    rw [opReads, opReads_of_pureOp c hc b, opReads_of_pureOp x hx b, opReads_of_pureOp y hy b,
      Set.empty_union, Set.empty_union]
  | _, _, .negInf, h, _ | _, _, .rand .., h, _ | _, _, .randTensor .., h, _ | _, _, .philox4x32 .., h, _ | _, _, .uniform32 .., h, _ | _, _, .negFloat .., h, _
  | _, _, .absFloat .., h, _ | _, _, .floatToInt .., h, _ | _, _, .floatToNat .., h, _ | _, _, .castRealToInt8 .., h, _ | _, _, .decodeFloat8E5 .., h, _ | _, _, .div .., h, _
  | _, _, .divRN .., h, _ | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _ | _, _, .bitXor .., h, _ | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _
  | _, _, .exp .., h, _ | _, _, .libdeviceExp .., h, _ | _, _, .libdeviceLog .., h, _ | _, _, .libdeviceExpm1 .., h, _ | _, _, .libdeviceLog1p .., h, _ | _, _, .libdeviceTanh .., h, _
  | _, _, .exp2 .., h, _ | _, _, .log .., h, _ | _, _, .log2 .., h, _ | _, _, .sigmoid .., h, _ | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _
  | _, _, .libdeviceRsqrt .., h, _ | _, _, .tanh .., h, _ | _, _, .sin .., h, _ | _, _, .cos .., h, _ | _, _, .tan .., h, _ | _, _, .atan .., h, _
  | _, _, .cosh .., h, _ | _, _, .sinh .., h, _ | _, _, .erf .., h, _ | _, _, .minPosInf .., h, _ | _, _, .max2 .., h, _ | _, _, .maximumFloat .., h, _
  | _, _, .pow .., h, _ | _, _, .libdevicePowi .., h, _ | _, _, .ite .., h, _ | _, _, .reduceMin .., h, _ | _, _, .reduceMax .., h, _ | _, _, .reduceMaxNat .., h, _
  | _, _, .reduceMaxInt .., h, _ | _, _, .reduceSum .., h, _ | _, _, .reduceSumBool .., h, _ | _, _, .reduceSumTyped .., h, _ | _, _, .reduceMaxTyped .., h, _ | _, _, .scan .., h, _
  | _, _, .argMax .., h, _ | _, _, .argMaxInt .., h, _ | _, _, .indexedMaxValue .., h, _ | _, _, .argMaxTyped .., h, _ | _, _, .argMin .., h, _ | _, _, .sort .., h, _
  | _, _, .dot .., h, _ | _, _, .dotTyped .., h, _ | _, _, .dotAcc .., h, _ | _, _, .dotInt .., h, _ | _, _, .transpose .., h, _ | _, _, .reshape .., h, _
  | _, _, .remap .., h, _ | _, _, .join .., h, _ | _, _, .split .., h, _ | _, _, .ptrSub .., h, _ | _, _, .makeBlockPtr .., h, _ | _, _, .makeBlockPtrDyn .., h, _
  | _, _, .makeBlockPtrDynOffsets .., h, _ | _, _, .makeBlockPtrDynMetadata .., h, _ | _, _, .advanceBlockPtr .., h, _ | _, _, .advanceBlockPtrDyn .., h, _ | _, _, .load .., h, _ | _, _, .natToReal .., h, _
  | _, _, .intToReal .., h, _ | _, _, .minimumFloat .., h, _ => Bool.noConfusion h

theorem stmtsFoot_of_pure (code : List Stmt) (h : code.all pureStmt = Bool.true) :
    ∀ b, stmtsFoot code b = (∅, ∅) := by
  induction code with
  | nil => simp [stmtsFoot]
  | cons hd tl ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    have hhd (s : BlockState) : stmtFoot hd s = (∅, ∅) := by
      cases hd <;> simp_all [pureStmt, stmtFoot, opReads_of_pureOp]
    intro b
    rw [stmtsFoot, hhd]
    cases stepStmt hd b <;> simp [ih h.2, Foot.seq]


/-- A segment of `agentProgramLocal` whose cut runs only pure statements reads and
writes no cell. -/
theorem seg_foot_pure {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor}
    {σ : DistState} {cut : CutResult} (hp : pc.prepare args (σ.view args.agent) = some cut)
    (hpure : cut.evaluated.code.all pureStmt = Bool.true) :
    ((agentProgramLocal args).segment pc).reads σ = ∅ ∧
      ((agentProgramLocal args).segment pc).writes σ = ∅ := by
  have hc : prepareLocal args pc σ = some cut := by simpa [prepareLocal, ha] using hp
  have hf := stmtsFoot_of_pure _ hpure
  simp only [agentProgramLocal, hc]
  constructor <;> (cases enterDist args pc σ <;> simp [Segment.ofStmts, hf])

/-! ### Kernel-checked purity of the lane and CTA stages -/

theorem lane_pure (r t : Fin 2) (i : Nat) (hi : i ≤ 6) : (laneCode r t i).all pureStmt = Bool.true := by
  fin_cases r <;> fin_cases t <;> interval_cases i <;> kernel_rfl

theorem codeA_pure : codeA.all pureStmt = Bool.true := by kernel_rfl

theorem code4_pure : (nodeCode ctaNodes 4).all pureStmt = Bool.true := by kernel_rfl

/-- The stages that run only pure statements: every lane stage, and every CTA stage but
the one after the chunk-ready wait. -/
def PureStage : Who → PC → Prop
  | .lane _ _, _ => True
  | .cta _, .cta s => s ≠ .afterReady
  | _, _ => False

theorem cpc_pure (r : Nat) (s : CPC) (hs : s ≠ .afterReady) : (cpcCode r s).all pureStmt = Bool.true := by
  cases s
  · exact codeA_pure
  · exact (hs rfl).elim
  · rfl
  · exact code4_pure
  · rfl
  · rfl

/-- The segment of a pure stage, run under its invariant, reads and writes no cell. -/
theorem stage_foot_pure (keep : Bool) (x : Who) (p : PC) (σ : DistState)
    (hI : Inv keep x p (σ.view x.agent)) (hp : PureStage x p) :
    ((stagesOf keep x).program.segment p).reads σ = ∅ ∧
      ((stagesOf keep x).program.segment p).writes σ = ∅ := by
  have hgd := inv_guard hI
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  rw [← hag] at hgd
  have hR : ((stagesOf keep x).program.segment p).reads σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).reads σ := if_pos hgd
  have hW : ((stagesOf keep x).program.segment p).writes σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).writes σ := if_pos hgd
  rw [hR, hW]
  cases x <;> cases p <;> try first | exact hp.elim | exact hI.elim
  case cta.cta r s =>
    obtain ⟨s', hs', g⟩ := hgd
    cases hs'
    obtain ⟨cut, hc, hcode, -⟩ := cta_prepare r s _ g
    have hpure : cut.evaluated.code.all pureStmt = Bool.true := by rw [hcode]; exact cpc_pure r s hp
    exact seg_foot_pure (args := runArgs r) (c := ⟨r, [0]⟩) rfl hc hpure
  case lane.lane r t i =>
    obtain ⟨i', hi', g⟩ := hgd
    cases hi'
    obtain ⟨cut, hc, hcode, -⟩ := lane_prepare r t i _ g
    have hpure : cut.evaluated.code.all pureStmt = Bool.true := by rw [hcode]; exact lane_pure r t i g.1
    exact seg_foot_pure (args := laneArgs r t) (c := ⟨r, [0]⟩) rfl hc hpure

/-! ### Segment occurrences along every run -/

/-- A segment occurrence records the footprints of a stage of its agent, on a state whose
view satisfies that stage's invariant. -/
def SegOcc (keep : Bool) (o : Occurrence) : Prop :=
  ∀ a R W, o = .segment a R W → ∃ x p σ, Inv keep x p (σ.view x.agent) ∧ a = x.agent ∧
    R = ((stagesOf keep x).program.segment p).reads σ ∧ W = ((stagesOf keep x).program.segment p).writes σ

def HSeg (keep : Bool) (s : Config PC) : Prop := ∀ o ∈ s.history, SegOcc keep o

theorem fireGroup_history {l : Launch PC} {a : Agent} {m final : Machine} {xs : List Emission} {vs}
    (g : FireGroup l a m xs final vs) : final.history = m.history ++ xs.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih, List.append_assoc]

theorem hseg_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (hc : CInv keep s) (hs : HSeg keep s) (st : step (launch keep w) s ch u) :
    HSeg keep u := by
  obtain ⟨_, hdom, hpend, _, _⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | rfl
      · exact hx
      · exact (hc.2.2 x atPC).elim
    intro o ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hs o ho
    · rw [List.mem_singleton] at ho
      subst ho
      intro a R W e
      cases e
      refine ⟨x, p, s.mem, hI, rfl, ?_, ?_⟩ <;> rw [launch_program]
  | @fire a h t k final vs atPC owned events =>
    intro o ho
    change o ∈ final.history at ho
    rw [fireGroup_history events] at ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hs o ho
    · obtain ⟨e, -, rfl⟩ := List.mem_map.mp ho
      intro a R W h; cases h
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-- On every run from launch registers and zero counters, every segment occurrence of
the history records the footprints of a stage of its agent under that stage's invariant. This covers all runs and reaches past the CAS, phase, ready and grid waits, and is not vacuous there: `A2AConsumerComplete.a2a_completes` (on a concrete first-call state, `A2AConsumerComplete.firstCall_completes`) gives a finished run of this launch, from these premises with `ReadyClear` and `WordsZero`, in which every one of those waits fires (W1). -/
theorem hseg_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : HSeg keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → CInv keep s →
      HSeg keep s → HSeg keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ h => h
    | cons st _ ih =>
      exact fun hu hg hc hs => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st)
        (hseg_step hu hg hc hs st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart) (cinv_init keep w init hz)
    (fun o ho => by simp [Launch.initial] at ho)

/-- **Lane footprints.** On every run, every segment occurrence of a lane reads and writes
no cell. This covers all runs and reaches past the CAS, phase, ready and grid waits, and is not vacuous there: `A2AConsumerComplete.a2a_completes` (on a concrete first-call state, `A2AConsumerComplete.firstCall_completes`) gives a finished run of this launch, from these premises with `ReadyClear` and `WordsZero`, in which every one of those waits fires (W1). -/
theorem lane_occ_empty {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (r t : Fin 2) {R W : Set Addr}
    (ho : .segment (Who.lane r t).agent R W ∈ f.history) : R = ∅ ∧ W = ∅ := by
  obtain ⟨x, p, σ, hI, hx, rfl, rfl⟩ := hseg_run hstart hz run _ ho _ R W rfl
  obtain rfl := Who.agent_inj hx.symm
  exact stage_foot_pure keep _ p σ hI trivial

/-- **CTA footprints.** On every run, every segment occurrence of a consumer CTA reads and
writes no cell, or is its stage after the chunk-ready wait. This covers all runs and reaches past the CAS, phase, ready and grid waits, and is not vacuous there: `A2AConsumerComplete.a2a_completes` (on a concrete first-call state, `A2AConsumerComplete.firstCall_completes`) gives a finished run of this launch, from these premises with `ReadyClear` and `WordsZero`, in which every one of those waits fires (W1). -/
theorem cta_occ {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (r : Fin 2) {R W : Set Addr}
    (ho : .segment (Who.cta r).agent R W ∈ f.history) :
    (R = ∅ ∧ W = ∅) ∨ ∃ σ, Inv keep (.cta r) (.cta .afterReady) (σ.view (Who.cta r).agent) ∧
      R = ((stagesOf keep (.cta r)).program.segment (.cta .afterReady)).reads σ ∧
      W = ((stagesOf keep (.cta r)).program.segment (.cta .afterReady)).writes σ := by
  obtain ⟨x, p, σ, hI, hx, rfl, rfl⟩ := hseg_run hstart hz run _ ho _ R W rfl
  obtain rfl := Who.agent_inj hx.symm
  cases p with
  | cta s =>
    by_cases hs : s = .afterReady
    · subst hs; exact .inr ⟨σ, hI, rfl, rfl⟩
    · exact .inl (stage_foot_pure keep _ _ σ hI hs)
  | _ => exact hI.elim

#axiomsClean lane_pure
#axiomsClean stage_foot_pure
#axiomsClean hseg_run
#axiomsClean lane_occ_empty
#axiomsClean cta_occ
#print_trust_assumptions lane_occ_empty
#print_trust_assumptions cta_occ

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerDRF
