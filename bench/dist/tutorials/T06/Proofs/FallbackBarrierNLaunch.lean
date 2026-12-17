import bench.dist.tutorials.T06.Proofs.FallbackBarrier
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

/-! #1814: Symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) K15/K16 fallback barrier
launches, source-cursor cutting theorems, `2N`-word extent check / `N`-word host-OOB
finding, and unconditional `SoundLaunch` proofs, sitting **beside** the unchanged
signed fixed-configuration (`N = 2`) rows in `FallbackBarrier.lean` and
`K15CursorLaunch.lean`.

Scope:
- rank count `N : Nat` is symbolic (with explicit hypothesis `hN : 2 ≤ N` on the
  whole-launch theorems);
- one CTA per rank (`gridRank = 1`), `N` active lanes per CTA (`threadCount := N`),
  single node (`local_rank = rank`, `local_world_size = N`);
- executes the unrepaired pinned quoted `k15Body "flag" r r N target` (which inlines
  K16 twice: bank 0 on `[0, N)`, bank 1 on `[N, 2*N)`) directly via `agentProgramLocal`;
- single-round launch `k15CursorLaunchN N w` and two-round sequential launch
  `k15TwoRoundLaunchN N w segs` (targets `1` and `2` on CTA phase epochs `0` and `1`,
  flanked by arbitrary non-flag `FootprintSound` caller segments `preSeg`, `midSeg`,
  `postSeg`). -/

namespace VeriTile.Bench.T06.Proofs.FallbackBarrierN

open Lean Meta Elab Tactic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T06.Fallback
open VeriTile.Bench.T06.Proofs.FallbackBarrier
  (qualifyPhaseEvent qualifyPhaseEmission stmtsAssignOnly cutsAssignOnly SegmentAt)
open private prepareLocal blockAgree_empty_of_sameLocal enterDist
  from VeriTile.Staging.Dist.TritonDistProgram
open private k15Body launchArgs cuts from tests.lean.dist.TritonDistRegions
open private prepare_agree blockAgree_trans fireGroup_frame nodesReadFree_of_bool
  from tests.lean.dist.K15CursorLaunch
open private stmtsFoot_writes_empty_of_assignOnly from bench.dist.tutorials.T06.Proofs.FallbackBarrier
open private scalarAddr evalAddr from VeriTile.Dist.Frontend.TritonDist.LanguageExtra
open private CallSite.checkedReading CallSite.operandType operandName lowerDL scalarAddress
  operandAddress operandNat operandValue readOperand pointerAddr scalarNat pointerResult lowerExtra
  visitWork visitNode visitNodes visitSite lowerSite scalarResult writeCode Prefix.run
  stepPrefixCode stepPrefixStmt noAtomicStmt seedInactive from VeriTile.Dist.Frontend.TritonDist.Segments
open private DistState.cell_write_of_visible ViewName.spaceAt ViewName.tagOf
  ViewName.unpack ViewName.threadSpace from VeriTile.Dist.State
open private write setSubView_write from VeriTile.Dist.State
open private bumpMem from VeriTile.Dist.Exec
open private byteWidth natIndex Pointer.checkAlignment Pointer.advance Pointer.range
  Pointer.dereference eval ptrValue indexValue from VeriTile.Dist.Frontend.TritonExt.PointerCasts

/-! ## 1. Symbolic-`N` addresses, agents, rosters, and expected groups -/

/-- Active thread agent for rank `r : Fin N`, lane `l : Fin N` in the 1-CTA-per-rank
K15 launch. -/
abbrev laneAgentN {N : Nat} (r l : Fin N) : Agent :=
  .thread ⟨r.val, [0]⟩ 0 l.val

/-- Symmetric int32 flag cell at offset `i` on rank `r : Fin N`. -/
def flagAddrN {N : Nat} (r : Fin N) (i : Nat) : Addr :=
  ⟨.global r.val, "flag", i⟩

/-- CTA phase counter on rank `r : Fin N` at launch epoch `epoch`. -/
def phaseCounterN {N : Nat} (r : Fin N) (epoch : Nat) : Counter :=
  Counter.phase ⟨r.val, [0]⟩ epoch

/-- Documented `2N`-word flag precondition: all `2 * N` flag words on every rank
`r : Fin N` start at `0` in natural signal-word view. -/
def FlagsInitZeroN (N : Nat) (init : DistState) : Prop :=
  ∀ r : Fin N, ∀ k : Fin (2 * N), (init.cell (flagAddrN r k.val)).readAs .nat = some 0

/-- CTA phase-counter roster for rank `r : Fin N`: all `N` active lanes in index order. -/
def k15CtaRosterN (N : Nat) (r : Fin N) : List Agent :=
  (List.finRange N).map (laneAgentN r)

/-- Per-lane `LaunchArgs` for rank `r : Fin N`, lane `l : Fin N` in an `N`-rank launch. -/
def k15LaneArgsN (N : Nat) (r l : Fin N) : LaunchArgs :=
  { launchArgs (.cta ⟨r.val, [0]⟩) N with
    agent := laneAgentN r l
    wholeCta := Bool.false
    threadCount := N }

/-- Expected 8 singleton groups emitted by one K15 call (`k15Body "flag" r r N target`,
with K16 inlined on bank `[0, N)` then bank `[N, 2*N)`) on CTA phase `epoch`. -/
def k15RoundGroupsN (N epoch target : Nat) (r l : Fin N) :
    List (Emission × List Emission) :=
  let a := laneAgentN r l
  let ph := phaseCounterN r epoch
  let bank (base k : Nat) : List (Emission × List Emission) :=
    [(⟨a, .access .store (flagAddrN l (base + r.val)) (.atomic .sys .release),
        .store ⟨.nat, target⟩⟩, []),
     (⟨a, .wait (.word (flagAddrN r (base + l.val))) .eq target (.atomic .sys .acquire),
        .noValue⟩, []),
     (⟨a, .bump ⟨ph, .add, 1, .atomic .cta .release⟩, .noValue⟩, []),
     (⟨a, .wait ph .ge (N * k) (.atomic .cta .acquire), .noValue⟩, [])]
  bank 0 1 ++ bank N 2

/-- Expected 8 emissions (heads of the 8 singleton groups) of one K15 call. -/
def k15RoundEmN (N epoch target : Nat) (r l : Fin N) (k : Fin 8) : Emission :=
  (k15RoundGroupsN N epoch target r l)[k.val].1

/-- The 16 sequential emissions of lane `(r, l)` across round 1 (`0..7`, epoch `0`,
`target = 1`) and round 2 (`8..15`, epoch `1`, `target = 2`). -/
def k15TwoEmN (N : Nat) (r l : Fin N) (k : Fin 16) : Emission :=
  if h : k.val < 8 then k15RoundEmN N 0 1 r l ⟨k.val, h⟩
  else k15RoundEmN N 1 2 r l ⟨k.val - 8, by omega⟩

theorem laneAgentN_inj {N : Nat} {r l r' l' : Fin N}
    (h : laneAgentN r l = laneAgentN r' l') : r = r' ∧ l = l' := by
  injection h with h1 _ h3
  injection h1 with h4
  exact ⟨Fin.ext h4, Fin.ext h3⟩

theorem flagAddrN_inj {N : Nat} {r r' : Fin N} {i i' : Nat}
    (h : flagAddrN r i = flagAddrN r' i') : r = r' ∧ i = i' := by
  unfold flagAddrN at h
  injection h with hsp _ hi
  injection hsp with hr
  exact ⟨Fin.ext hr, hi⟩

theorem k15CtaRosterN_length (N : Nat) (r : Fin N) :
    (k15CtaRosterN N r).length = N := by
  simp [k15CtaRosterN]

theorem k15CtaRosterN_nodup (N : Nat) (r : Fin N) :
    (k15CtaRosterN N r).Nodup := by
  unfold k15CtaRosterN
  refine (List.nodup_finRange N).map ?_
  intro a b h
  exact (laneAgentN_inj h).2

theorem mem_k15CtaRosterN_iff {N : Nat} {r : Fin N} {a : Agent} :
    a ∈ k15CtaRosterN N r ↔ ∃ l : Fin N, a = laneAgentN r l := by
  simp only [k15CtaRosterN, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨l, rfl⟩; exact ⟨l, rfl⟩
  · rintro ⟨l, rfl⟩; exact ⟨l, rfl⟩

theorem k15RoundGroupsN_length (N epoch target : Nat) (r l : Fin N) :
    (k15RoundGroupsN N epoch target r l).length = 8 := rfl

theorem k15RoundGroupsN_snd_nil (N epoch target : Nat) (r l : Fin N) (k : Fin 8) :
    (k15RoundGroupsN N epoch target r l)[k.val].2 = [] := by
  fin_cases k <;> rfl

theorem k15RoundGroupsN_qualify (N epoch target : Nat) (r l : Fin N) :
    (k15RoundGroupsN N 0 target r l).map
      (fun g => (qualifyPhaseEmission epoch g.1, g.2.map (qualifyPhaseEmission epoch))) =
      k15RoundGroupsN N epoch target r l := by
  simp [k15RoundGroupsN, qualifyPhaseEmission, qualifyPhaseEvent, phaseCounterN]

theorem k15RoundEmN_qualify (N epoch target : Nat) (r l : Fin N) (k : Fin 8) :
    qualifyPhaseEmission epoch (k15RoundEmN N 0 target r l k) =
      k15RoundEmN N epoch target r l k := by
  fin_cases k <;> simp [k15RoundEmN, k15RoundGroupsN, qualifyPhaseEmission, qualifyPhaseEvent,
    phaseCounterN]

theorem k15RoundEmN_actor (N epoch target : Nat) (r l : Fin N) (k : Fin 8) :
    (k15RoundEmN N epoch target r l k).actor = laneAgentN r l := by
  fin_cases k <;> rfl

theorem k15TwoEmN_actor (N : Nat) (r l : Fin N) (k : Fin 16) :
    (k15TwoEmN N r l k).actor = laneAgentN r l := by
  unfold k15TwoEmN
  split
  · exact k15RoundEmN_actor ..
  · exact k15RoundEmN_actor ..

/-! ## 2. Symbolic `k15Body` properties: read-free, atomicCasModes, roster, and cuts -/

theorem k15BodyN_atomicCasModes (r N target : Nat) :
    Nodes.atomicCasModes (k15Body "flag" r r N target).nodes = Bool.true := rfl

theorem k15BodyN_readFree (r N target : Nat) :
    Nodes.ReadFree (k15Body "flag" r r N target).nodes :=
  nodesReadFree_of_bool (by rfl)

theorem k15LaneArgsN_byteRangeRespects (N : Nat) (r l : Fin N) :
    (k15LaneArgsN N r l).ByteRangeRespects ∅ :=
  LaunchArgs.byteRangeRespects_of_static _ (fun _ _ _ => none) (fun _ => rfl) ∅

/-- `Body.checkedThreadArgs` on `k15Body "flag" r r N target` accepts the `N`-thread
CTA roster for any `0 < N` and produces exactly `k15CtaRosterN N r`. -/
theorem k15CheckedRosterN (N : Nat) (hN : 0 < N) (r : Fin N) (target : Nat) :
    ((k15Body "flag" r.val r.val N target).checkedThreadArgs
        (launchArgs (.cta ⟨r.val, [0]⟩) N) N).map (List.map LaunchArgs.agent) =
      .ok (k15CtaRosterN N r) := by
  have hchk :
      (k15Body "flag" r.val r.val N target).checkedThreadArgs
        (launchArgs (.cta ⟨r.val, [0]⟩) N) N =
      .ok ((List.range N).map fun t =>
        { launchArgs (.cta ⟨r.val, [0]⟩) N with
          agent := .thread ⟨r.val, [0]⟩ 0 t
          wholeCta := Bool.false
          threadCount := N }) := by
    simp only [Body.checkedThreadArgs, launchArgs, hN, decide_true]
    cases h : decide (32 ≤ N) <;> rfl'
  rw [hchk]
  simp only [Except.map, List.map_map, Function.comp_def, k15CtaRosterN]
  congr 1
  apply List.ext_getElem
  · simp
  · intro i hi1 hi2
    simp [laneAgentN]

/-- `Body.threadArgs` on `k15Body "flag" r r N target` yields the `N`-lane roster
`k15LaneArgsN N r` for any `0 < N`. -/
theorem k15ThreadArgsN (N : Nat) (hN : 0 < N) (r : Fin N) (target : Nat) :
    (k15Body "flag" r.val r.val N target).threadArgs (launchArgs (.cta ⟨r.val, [0]⟩) N) N =
      some ((List.finRange N).map (k15LaneArgsN N r)) := by
  have hchk :
      (k15Body "flag" r.val r.val N target).checkedThreadArgs
        (launchArgs (.cta ⟨r.val, [0]⟩) N) N =
      .ok ((List.range N).map fun t =>
        { launchArgs (.cta ⟨r.val, [0]⟩) N with
          agent := .thread ⟨r.val, [0]⟩ 0 t
          wholeCta := Bool.false
          threadCount := N }) := by
    simp only [Body.checkedThreadArgs, launchArgs, hN, decide_true]
    cases h : decide (32 ≤ N) <;> rfl'
  unfold Body.threadArgs
  rw [hchk]
  simp only [Except.toOption, Option.some.injEq]
  apply List.ext_getElem
  · simp
  · intro i hi1 hi2
    simp [k15LaneArgsN, laneAgentN]

private partial def exposeK15CutScrutinee (e : Expr) : MetaM Expr := do
  let w ← whnf e
  let head := w.getAppFn
  let arguments := w.getAppArgs
  let .const name _ := head | return w
  let major? ← do
    if let .recInfo ri ← getConstInfo name then pure (some ri.getMajorIdx)
    else if let some mi ← getMatcherInfo? name then pure (some mi.getFirstDiscrPos)
    else pure none
  let some i := major? | return w
  return mkAppN head (arguments.set! i (← exposeK15CutScrutinee arguments[i]!))

local elab "exposeK15SpecCut" : tactic => withMainContext do
  let_expr Eq _ lhs rhs := ← getMainTarget | throwError "expected a cursor equality"
  let reduced ← withTransparency .all (exposeK15CutScrutinee lhs)
  let goal ← (← getMainGoal).change (← mkEq reduced rhs)
  replaceMainGoal [goal]

private theorem quotedName' (k : Name) (name : String) (raw : Substring.Raw) :
    operandName (.node .none k #[.ident .none raw (.str .anonymous name) []]) = some name := rfl

private theorem scalarOperand' (s : BlockState) (name : RegName) (dtype : TileDType) (lane : Nat) :
    readOperand s ⟨name, dtype, []⟩ lane =
      (s.regs dtype [] name).map (fun v => MemCell.of dtype (v.data PUnit.unit)) := by
  unfold readOperand
  cases s.regs dtype [] name <;> rfl

private theorem homeFlag' (r t i : Nat) :
    ViewName.address (.thread ⟨r, [0]⟩ 0 t) "flag" i = ⟨.global r, "flag", i⟩ := by rfl'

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

private theorem intOfNat_nonneg_check (n : Nat) :
    (if Int.ofNat n < 0 then none else some (Int.ofNat n).toNat) = some n := by simp

private theorem intOfNat_nonneg_check' (n : Nat) :
    (if (n : Int) < 0 then none else some (n : Int).toNat) = some n := by simp

private theorem castTile_refl' {d : TileDType} {sh : TileShape} (h1 : d = d) (h2 : sh = sh)
    (t : Tile d sh) : castTile h1 h2 t = t := rfl

private theorem cuts_step_both {args pc s fuel prep grp rest hd tail}
    (hprep : pc.prepare args s = some prep)
    (hnext : prep.next = some (grp, rest))
    (hrl : grp.readLane = none)
    (hcode : stmtsAssignOnly prep.evaluated.code = Bool.true)
    (hhd : (grp.head.emission args.agent, grp.tail.map (·.emission args.agent)) = hd)
    (htail : cuts args rest prep.evaluated.state fuel = some tail ∧
             cutsAssignOnly args rest prep.evaluated.state fuel = some Bool.true) :
    cuts args pc s (fuel + 1) = some (hd :: tail) ∧
    cutsAssignOnly args pc s (fuel + 1) = some Bool.true := by
  constructor
  · rw [cuts.eq_def]; simp [hprep, hnext, hrl, hhd, htail.1]
  · rw [cutsAssignOnly.eq_def]; simp [hprep, hnext, hrl, hcode, htail.2]

private theorem cuts_finish_both {args pc s prep}
    (hprep : pc.prepare args s = some prep)
    (hnone : prep.next = none)
    (hcode : stmtsAssignOnly prep.evaluated.code = Bool.true) :
    cuts args pc s 0 = some [] ∧ cutsAssignOnly args pc s 0 = some Bool.true := by
  constructor
  · rw [cuts.eq_def]; simp [hprep, hnone]
  · rw [cutsAssignOnly.eq_def]; simp [hprep, hnone, hcode]

local macro "solveK15Prepare" "[" active:term "," whole:term "," condition:term ","
    tileCondition:term "]" : tactic => `(tactic| (
  try simp only [Cursor.prepare, Body.start, ($whole), k15LaneArgsN, launchArgs, Agent.cta?,
    Agent.rankOf, Bool.not_true, Bool.true_and, Bool.and_true, Bool.false_or, Option.isSome_some,
    Fin.is_lt, decide_true, guard, Bool.not_false, if_true, Option.pure_def, Cursor.enter,
    pure_bind, bind_pure_comp, Function.comp_apply]
  try simp only [k15Body, cutNodes, cutNode, noAtomicStmts, noAtomicStmt, Bool.true_and, if_true,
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
      Fin.is_lt, true_and, and_true, guard, if_true, Bool.not_false, Bool.true_eq, Bool.or_true,
      seedInactive, decide_true, Option.pure_def, Bind.bind, Option.bind, List.map_cons,
      List.map_nil, List.nil_append, List.cons_append, Option.isNone_none, Nat.mul_one,
      List.reverse_cons, List.reverse_nil, List.size_toArray, List.length_cons, List.length_nil,
      List.getElem_toArray, List.getElem_cons_zero, Equiv.refl_apply, castTile_refl', cast_eq]
    try simp only [lowerDL, DL.Call.lower, pointerResult, scalarAddress, operandAddress,
      operandNat, operandValue, scalarOperand', pointerAddr, scalarNat, guard, if_true, true_and,
      and_true, Option.pure_def, Bind.bind, Option.bind, Option.map, Functor.map, Option.map_some,
      symmAt, ($active), BlockState.setReg_same, castTile_refl', cast_eq]
    try simp (config := {maxSteps := 800000}) (disch := decide) only [CallSite.operandType,
      quotedName', scalarLanes', ($active), symmAt, peerIndex', dif_pos, cast_eq, castTile_refl',
      Region.cast, Tile.bop_data, NumericDType.add, NumericDType.sub, sub_self, add_zero,
      Tile.ptrAdd_data, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex, zero_add,
      homeFlag', peerFlag', etaPeerFlag', AccessibleAt, Accessible, or_true, String.reduceBEq,
      scalarOperand', MemCell.of, MemCell.readAs, List.find?, Option.bind, Bind.bind, Option.map,
      Functor.map, Option.pure_def, BlockState.setReg_same, BlockState.setReg_ne_name,
      List.isEmpty_nil, if_true, guard, true_and, and_true, Nat.mul_one,
      List.reverse_cons, List.reverse_nil, List.size_toArray, List.length_cons, List.length_nil,
      List.getElem_toArray, List.getElem_cons_zero, Equiv.refl_apply]
  rfl))

set_option maxRecDepth 64000 in
set_option maxHeartbeats 3000000 in
set_option linter.unusedSimpArgs false in
private theorem k15CutsN_any_state_1 (N : Nat) (r l : Fin N) (s₀ : BlockState) :
    cuts (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 1).start s₀ 8 =
      some (k15RoundGroupsN N 0 1 r l) ∧
    cutsAssignOnly (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 1).start s₀ 8 =
      some Bool.true := by
  have active : l.val < N := l.isLt
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar l.val) (Tile.scalar N)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => l.val⟩ ⟨fun _ => N⟩).data PUnit.unit =
        Bool.true := condition
  have whole : (k15Body "flag" r.val r.val N 1).wholeSimt = Bool.true := by rfl'
  simp only [k15RoundGroupsN, laneAgentN, flagAddrN, phaseCounterN, List.cons_append,
    List.nil_append, zero_add, Nat.mul_one]
  iterate 8
    apply cuts_step_both
    · solveK15Prepare [active, whole, condition, tileCondition]
    · rfl
    · rfl
    · rfl
    · simp only [SiteEvent.emission, k15LaneArgsN, Option.map_some, Option.map_none,
        Option.getD_some, Option.getD_none, List.map_nil, List.map_cons, Nat.one_mul]
      try rfl
      try (congr 2; congr 1; omega)
  apply cuts_finish_both
  · solveK15Prepare [active, whole, condition, tileCondition]
  · rfl
  · rfl

set_option maxRecDepth 64000 in
set_option maxHeartbeats 3000000 in
set_option linter.unusedSimpArgs false in
private theorem k15CutsN_any_state_2 (N : Nat) (r l : Fin N) (s₀ : BlockState) :
    cuts (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 2).start s₀ 8 =
      some (k15RoundGroupsN N 0 2 r l) ∧
    cutsAssignOnly (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 2).start s₀ 8 =
      some Bool.true := by
  have active : l.val < N := l.isLt
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar l.val) (Tile.scalar N)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => l.val⟩ ⟨fun _ => N⟩).data PUnit.unit =
        Bool.true := condition
  have whole : (k15Body "flag" r.val r.val N 2).wholeSimt = Bool.true := by rfl'
  simp only [k15RoundGroupsN, laneAgentN, flagAddrN, phaseCounterN, List.cons_append,
    List.nil_append, zero_add, Nat.mul_one]
  iterate 8
    apply cuts_step_both
    · solveK15Prepare [active, whole, condition, tileCondition]
    · rfl
    · rfl
    · rfl
    · simp only [SiteEvent.emission, k15LaneArgsN, Option.map_some, Option.map_none,
        Option.getD_some, Option.getD_none, List.map_nil, List.map_cons, Nat.one_mul]
      try rfl
      try (congr 2; congr 1; omega)
  apply cuts_finish_both
  · solveK15Prepare [active, whole, condition, tileCondition]
  · rfl
  · rfl

/-- Symbolic source-cursor cutting theorem for `k15Body` at `target = 1` or `target = 2`:
for arbitrary rank count `N`, rank `r : Fin N`, lane `l : Fin N`, and arbitrary initial
`BlockState` `s₀`, `k15Body "flag" r r N target` cuts in 8 steps to
`k15RoundGroupsN N 0 target r l` with assignment-only (write-free) ordinary statements. -/
theorem k15CutsN_any_state (N : Nat) (r l : Fin N) {target : Nat}
    (ht : target = 1 ∨ target = 2) (s₀ : BlockState) :
    cuts (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N target).start s₀ 8 =
      some (k15RoundGroupsN N 0 target r l) ∧
    cutsAssignOnly (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N target).start s₀ 8 =
      some Bool.true := by
  rcases ht with rfl | rfl
  · exact k15CutsN_any_state_1 N r l s₀
  · exact k15CutsN_any_state_2 N r l s₀

private theorem prepare_bind_next_eq {args : LaunchArgs} {pc : Cursor} {s : BlockState}
    {p : CutResult} {nextC : Cursor}
    (h : pc.prepare args s = some p) (hn : p.next.map Prod.snd = some nextC) :
    (pc.prepare args s).bind (fun c => c.next.map Prod.snd) = some nextC := by
  rw [h]; exact hn

set_option maxRecDepth 64000 in
set_option maxHeartbeats 1500000 in
set_option linter.unusedSimpArgs false in
private theorem k15Start_next_1 (N : Nat) (r l : Fin N) :
    ∃ nextC, ∀ s : BlockState,
      ((k15Body "flag" r.val r.val N 1).start.prepare (k15LaneArgsN N r l) s).bind
        (fun c => c.next.map Prod.snd) = some nextC := by
  refine ⟨?_, fun s => ?_⟩
  swap
  have active : l.val < N := l.isLt
  have whole : (k15Body "flag" r.val r.val N 1).wholeSimt = Bool.true := by rfl'
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar l.val) (Tile.scalar N)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => l.val⟩ ⟨fun _ => N⟩).data PUnit.unit =
        Bool.true := condition
  apply prepare_bind_next_eq
  · solveK15Prepare [active, whole, condition, tileCondition]
  · simp only [Option.map_some]
    rfl

set_option maxRecDepth 64000 in
set_option maxHeartbeats 1500000 in
set_option linter.unusedSimpArgs false in
private theorem k15Start_next_2 (N : Nat) (r l : Fin N) :
    ∃ nextC, ∀ s : BlockState,
      ((k15Body "flag" r.val r.val N 2).start.prepare (k15LaneArgsN N r l) s).bind
        (fun c => c.next.map Prod.snd) = some nextC := by
  refine ⟨?_, fun s => ?_⟩
  swap
  have active : l.val < N := l.isLt
  have whole : (k15Body "flag" r.val r.val N 2).wholeSimt = Bool.true := by rfl'
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar l.val) (Tile.scalar N)).data PUnit.unit =
        Bool.true := decide_eq_true active
  have tileCondition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil ⟨fun _ => l.val⟩ ⟨fun _ => N⟩).data PUnit.unit =
        Bool.true := condition
  apply prepare_bind_next_eq
  · solveK15Prepare [active, whole, condition, tileCondition]
  · simp only [Option.map_some]
    rfl

/-- The first cut continuation of `k15Body "flag" r r N target` (`target = 1` or `2`)
is independent of the initial `BlockState`. -/
theorem k15Start_cont_indepN (N : Nat) (r l : Fin N) {target : Nat}
    (ht : target = 1 ∨ target = 2) (s₁ s₂ : BlockState) :
    ((k15Body "flag" r.val r.val N target).start.prepare (k15LaneArgsN N r l) s₁).bind
      (fun c => c.next.map Prod.snd) =
    ((k15Body "flag" r.val r.val N target).start.prepare (k15LaneArgsN N r l) s₂).bind
      (fun c => c.next.map Prod.snd) := by
  rcases ht with rfl | rfl
  · obtain ⟨c, hc⟩ := k15Start_next_1 N r l; rw [hc s₁, hc s₂]
  · obtain ⟨c, hc⟩ := k15Start_next_2 N r l; rw [hc s₁, hc s₂]

/-! ## 3. Symbolic `2N`-word pointer-extent check and T06 host `N`-word OOB finding -/

private theorem list_eraseDups_singleton {α : Type} [BEq α] (x : α) :
    [x].eraseDups = [x] := rfl

private theorem checkedWord_store_isOk (words : Nat) (sp : Space) (off : Nat)
    (a : Agent) (m : Mode) (v : AccessValue) :
    (Fallback.checkedWord words ⟨a, .access .store ⟨sp, "flag", off⟩ m, v⟩).isOk =
      decide (off < words) := by
  unfold Fallback.checkedWord
  have hmod : 4 * words % 4 = 0 := by omega
  have h4mod : 4 * off % 4 = 0 := by omega
  have hnn : ¬ ((off : Int) * 4 < 0) := by omega
  have hto : ((off : Int) * 4).toNat = 4 * off := by omega
  simp only [Frontend.TritonExt.PointerCasts.project,
    Frontend.TritonExt.PointerCasts.projectMulticast, list_eraseDups_singleton,
    List.map_cons, List.map_nil]
  by_cases hlt : off < words
  · have h1 : 4 * off ≤ 4 * words := by omega
    have h2 : 4 * off + 4 ≤ 4 * words := by omega
    simp [hmod, h4mod, hnn, hto, hlt, h1, h2,
      Bind.bind, Pure.pure, Except.bind, Except.pure,
      throw, throwThe, MonadExceptOf.throw,
      byteWidth, Pointer.checkAlignment, eval, Pointer.advance, natIndex,
      ptrValue, Pointer.dereference, Pointer.range, Except.isOk, Except.toBool]
  · by_cases heq : off = words
    · subst heq
      have h2 : ¬ (4 * off + 4 ≤ 4 * off) := by omega
      simp [hmod, hnn, hto, h2,
        Bind.bind, Pure.pure, Except.bind, Except.pure,
        throw, throwThe, MonadExceptOf.throw,
        byteWidth, Pointer.checkAlignment, eval, Pointer.advance, natIndex,
        ptrValue, Pointer.dereference, Pointer.range, Except.isOk, Except.toBool]
    · have h1 : ¬ (4 * off ≤ 4 * words) := by omega
      simp [hmod, hnn, hto, hlt, h1,
        Bind.bind, Pure.pure, Except.bind, Except.pure,
        throw, throwThe, MonadExceptOf.throw,
        byteWidth, Pointer.checkAlignment, eval, Pointer.advance, natIndex,
        ptrValue, Pointer.dereference, Pointer.range, Except.isOk, Except.toBool]

private theorem checkedWord_wait_isOk (words : Nat) (sp : Space) (off : Nat)
    (a : Agent) (cmp : Cmp) (t : Nat) (m : Mode) (v : AccessValue) :
    (Fallback.checkedWord words ⟨a, .wait (.word ⟨sp, "flag", off⟩) cmp t m, v⟩).isOk =
      decide (off < words) := by
  unfold Fallback.checkedWord
  have hmod : 4 * words % 4 = 0 := by omega
  have h4mod : 4 * off % 4 = 0 := by omega
  have hnn : ¬ ((off : Int) * 4 < 0) := by omega
  have hto : ((off : Int) * 4).toNat = 4 * off := by omega
  simp only [Frontend.TritonExt.PointerCasts.project,
    Frontend.TritonExt.PointerCasts.projectMulticast, list_eraseDups_singleton,
    List.map_cons, List.map_nil]
  by_cases hlt : off < words
  · have h1 : 4 * off ≤ 4 * words := by omega
    have h2 : 4 * off + 4 ≤ 4 * words := by omega
    simp [hmod, h4mod, hnn, hto, hlt, h1, h2,
      Bind.bind, Pure.pure, Except.bind, Except.pure,
      throw, throwThe, MonadExceptOf.throw,
      byteWidth, Pointer.checkAlignment, eval, Pointer.advance, natIndex,
      ptrValue, Pointer.dereference, Pointer.range, Except.isOk, Except.toBool]
  · by_cases heq : off = words
    · subst heq
      have h2 : ¬ (4 * off + 4 ≤ 4 * off) := by omega
      simp [hmod, hnn, hto, h2,
        Bind.bind, Pure.pure, Except.bind, Except.pure,
        throw, throwThe, MonadExceptOf.throw,
        byteWidth, Pointer.checkAlignment, eval, Pointer.advance, natIndex,
        ptrValue, Pointer.dereference, Pointer.range, Except.isOk, Except.toBool]
    · have h1 : ¬ (4 * off ≤ 4 * words) := by omega
      simp [hmod, hnn, hto, hlt, h1,
        Bind.bind, Pure.pure, Except.bind, Except.pure,
        throw, throwThe, MonadExceptOf.throw,
        byteWidth, Pointer.checkAlignment, eval, Pointer.advance, natIndex,
        ptrValue, Pointer.dereference, Pointer.range, Except.isOk, Except.toBool]

/-- Symbolic `2N`-word extent check: for every rank count `N : Nat`, every `epoch`,
`target`, and every `r, l : Fin N`, all four flag store/wait emissions in both banks
(`[0, N)` and `[N, 2*N)`) pass `Fallback.checkedWord (2 * N)`. -/
theorem k15RoundN_flags_within_2n_aux (N epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨0, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨1, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.true := by
  have hr := r.isLt
  have hl := l.isLt
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa [k15RoundEmN, k15RoundGroupsN, flagAddrN, show r.val < 2 * N by omega]
      using checkedWord_store_isOk (2 * N) (.global l.val) (0 + r.val) (laneAgentN r l)
        (.atomic .sys .release) (.store ⟨.nat, target⟩)
  · simpa [k15RoundEmN, k15RoundGroupsN, flagAddrN, show l.val < 2 * N by omega]
      using checkedWord_wait_isOk (2 * N) (.global r.val) (0 + l.val) (laneAgentN r l)
        .eq target (.atomic .sys .acquire) .noValue
  · simpa [k15RoundEmN, k15RoundGroupsN, flagAddrN, show N + r.val < 2 * N by omega]
      using checkedWord_store_isOk (2 * N) (.global l.val) (N + r.val) (laneAgentN r l)
        (.atomic .sys .release) (.store ⟨.nat, target⟩)
  · simpa [k15RoundEmN, k15RoundGroupsN, flagAddrN, show N + l.val < 2 * N by omega]
      using checkedWord_wait_isOk (2 * N) (.global r.val) (N + l.val) (laneAgentN r l)
        .eq target (.atomic .sys .acquire) .noValue

/-- Symbolic T06 host `N`-word allocation finding: for every rank count `N : Nat`,
every `epoch`, `target`, and every `r, l : Fin N`, both bank-1 flag accesses emitted by K15
(indices 4 and 5, offsets `N + r.val` and `N + l.val`) fail pointer-extent validation
against the T06 host's `N`-word allocation (`Fallback.checkedWord N`). -/
theorem k15RoundN_bank1_oob_host_n_aux (N epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.false ∧
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.false := by
  refine ⟨?_, ?_⟩
  · simpa [k15RoundEmN, k15RoundGroupsN, flagAddrN, show ¬ (N + r.val < N) by omega]
      using checkedWord_store_isOk N (.global l.val) (N + r.val) (laneAgentN r l)
        (.atomic .sys .release) (.store ⟨.nat, target⟩)
  · simpa [k15RoundEmN, k15RoundGroupsN, flagAddrN, show ¬ (N + l.val < N) by omega]
      using checkedWord_wait_isOk N (.global r.val) (N + l.val) (laneAgentN r l)
        .eq target (.atomic .sys .acquire) .noValue

/-! ## 4. Single-round symbolic-`N` cursor launch (`k15CursorLaunchN`) -/

/-- Cursors reachable from `(k15Body "flag" r r N 1).start` under `agentProgramLocal`. -/
inductive K15ReachableN (N : Nat) (r l : Fin N) : Cursor → Prop where
  | start : K15ReachableN N r l (k15Body "flag" r.val r.val N 1).start
  | step {pc σ h t k vs} :
      K15ReachableN N r l pc →
      (agentProgramLocal (k15LaneArgsN N r l)).next pc σ = .emitGroup h t k →
      vs.length = t.length + 1 →
      K15ReachableN N r l (k vs)

theorem K15ReachableN.validWork {N : Nat} {r l : Fin N} {pc : Cursor}
    (hreach : K15ReachableN N r l pc) : pc.ValidWork (laneAgentN r l) := by
  induction hreach with
  | start => exact Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 1)
  | step _ hnext _ ih => exact (agentProgramLocal_next_validGroup ih hnext).2.2 _

theorem K15ReachableN.readFree {N : Nat} {r l : Fin N} {pc : Cursor}
    (hreach : K15ReachableN N r l pc) : pc.ReadFree := by
  induction hreach with
  | start => exact Body.start_readFree (k15BodyN_readFree r.val N 1)
  | step _ hnext _ ih => exact agentProgramLocal_next_readFree ih hnext _

/-- Reachable cursor wrapper for the symbolic-`N` single-round K15 cursor launch. -/
structure K15StateN (N : Nat) where
  rank : Fin N
  lane : Fin N
  cursor : Cursor
  reach : K15ReachableN N rank lane cursor

theorem K15StateN.cursor_readFree {N : Nat} (s : K15StateN N) : s.cursor.ReadFree :=
  s.reach.readFree

private def emptySeg (a : Agent) : Segment :=
  { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }

private theorem emptySeg_footprintSound (a : Agent) : (emptySeg a).FootprintSound where
  frame _ _ h := nomatch h
  confined _ _ h := nomatch h
  reads_determine _ _ _ _ := ⟨rfl, rfl, fun _ h => nomatch h⟩

private noncomputable def k15CursorProgramN (N : Nat) (a : Agent) :
    AgentProgram (K15StateN N) :=
  match a with
  | .thread ⟨rv, [0]⟩ 0 lv =>
      if h : rv < N ∧ lv < N then
        let r : Fin N := ⟨rv, h.1⟩
        let l : Fin N := ⟨lv, h.2⟩
        let args := k15LaneArgsN N r l
        { segment := fun s => (agentProgramLocal args).segment s.cursor
          next := fun s σ =>
            if hrl : s.rank = r ∧ s.lane = l then
              match hn : (agentProgramLocal args).next s.cursor σ with
              | .finish => .finish
              | .emitGroup hd tl k =>
                  .emitGroup hd tl fun vs =>
                    if hlen : vs.length = tl.length + 1 then
                      ⟨r, l, k vs, .step (by rcases hrl with ⟨hr, hl⟩; rw [← hr, ← hl]; exact s.reach) hn hlen⟩
                    else
                      ⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩
            else .finish }
      else
        { segment := fun _ => emptySeg a, next := fun _ _ => .finish }
  | _ => { segment := fun _ => emptySeg a, next := fun _ _ => .finish }

/-- Symbolic-`N` single-round K15 cursor launch built directly from `agentProgramLocal`
over `k15Body "flag" r r N 1`, with `N` ranks, 1 CTA per rank, `N` active lanes per CTA,
and CTA phase rosters `k15CtaRosterN N r` matching `k15CheckedRosterN`. -/
noncomputable def k15CursorLaunchN (N : Nat) (w : CellWrites) : Launch (K15StateN N) where
  program := k15CursorProgramN N
  start a := match a with
    | .thread ⟨rv, [0]⟩ 0 lv =>
        if h : rv < N ∧ lv < N then
          some ⟨⟨rv, h.1⟩, ⟨lv, h.2⟩, (k15Body "flag" rv rv N 1).start, .start⟩
        else none
    | _ => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨rv, [0]⟩ 0 =>
        if h : rv < N then some (k15CtaRosterN N ⟨rv, h⟩) else none
    | _ => none
  cells := w

theorem k15CursorLaunchN_roster (N : Nat) (w : CellWrites) (r : Fin N) :
    (k15CursorLaunchN N w).roster (phaseCounterN r 0) = some (k15CtaRosterN N r) := by
  simp [k15CursorLaunchN, phaseCounterN, r.isLt]

theorem k15CursorLaunchN_segment (N : Nat) (w : CellWrites) (r l : Fin N) (s : K15StateN N) :
    ((k15CursorLaunchN N w).program (laneAgentN r l)).segment s =
      (agentProgramLocal (k15LaneArgsN N r l)).segment s.cursor := by
  simp [k15CursorLaunchN, k15CursorProgramN, laneAgentN, r.isLt, l.isLt]

theorem k15CursorLaunchN_next (N : Nat) (w : CellWrites) (r l : Fin N)
    (s : K15StateN N) (σ : DistState) (hr : s.rank = r) (hl : s.lane = l) :
    ((k15CursorLaunchN N w).program (laneAgentN r l)).next s σ =
      match hn : (agentProgramLocal (k15LaneArgsN N r l)).next s.cursor σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup hd tl fun vs =>
            if hlen : vs.length = tl.length + 1 then
              ⟨r, l, k vs, .step (by subst hr; subst hl; exact s.reach) hn hlen⟩
            else
              ⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩ := by
  simp [k15CursorLaunchN, k15CursorProgramN, laneAgentN, r.isLt, l.isLt, hr, hl]

theorem k15CursorLaunchN_next_finish (N : Nat) (w : CellWrites) (r l : Fin N)
    (s : K15StateN N) (σ : DistState) (hr : s.rank = r) (hl : s.lane = l)
    (hfin : (agentProgramLocal (k15LaneArgsN N r l)).next s.cursor σ = .finish) :
    ((k15CursorLaunchN N w).program (laneAgentN r l)).next s σ = .finish := by
  have hbase := k15CursorLaunchN_next N w r l s σ hr hl
  rw [hbase]
  split
  · rfl
  · rename_i _ _ _ hn; rw [hfin] at hn; cases hn

theorem k15CursorLaunchN_next_emit (N : Nat) (w : CellWrites) (r l : Fin N)
    (s : K15StateN N) (σ : DistState) (hr : s.rank = r) (hl : s.lane = l)
    (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hemit : (agentProgramLocal (k15LaneArgsN N r l)).next s.cursor σ = .emitGroup hd tl k) :
    ((k15CursorLaunchN N w).program (laneAgentN r l)).next s σ =
      .emitGroup hd tl fun vs =>
        if hlen : vs.length = tl.length + 1 then
          ⟨r, l, k vs, .step (by rw [← hr, ← hl]; exact s.reach) hemit hlen⟩
        else
          ⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩ := by
  have hbase := k15CursorLaunchN_next N w r l s σ hr hl
  rw [hbase]
  split
  · rename_i hn; rw [hemit] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hemit.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

theorem k15CursorLaunchN_start_lane (N : Nat) (w : CellWrites) (r l : Fin N) :
    (k15CursorLaunchN N w).start (laneAgentN r l) =
      some ⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩ := by
  simp [k15CursorLaunchN, laneAgentN, r.isLt, l.isLt]

theorem k15CursorLaunchN_start_lanes (N : Nat) (w : CellWrites) (a : Agent)
    (h : ((k15CursorLaunchN N w).start a).isSome) :
    ∃ r l : Fin N, a = laneAgentN r l := by
  unfold k15CursorLaunchN at h
  cases a with
  | rank _ | cta _ | group _ _ => simp at h
  | thread c g t =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => simp at h
          | cons p rest =>
              cases p with
              | succ _ => simp at h
              | zero =>
                  cases rest with
                  | cons _ _ => simp at h
                  | nil =>
                      cases g with
                      | succ _ => simp at h
                      | zero =>
                          dsimp only at h
                          split at h
                          · rename_i hlt; exact ⟨⟨rv, hlt.1⟩, ⟨t, hlt.2⟩, rfl⟩
                          · cases h

/-! ## 5. Single-round `SoundLaunch` obligations -/

theorem k15CursorLaunchN_localNext (N : Nat) (w : CellWrites) :
    ∀ a, ((k15CursorLaunchN N w).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  cases a with
  | rank _ | cta _ | group _ _ => rfl
  | thread c g t =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => rfl
          | cons p rest =>
              cases p with
              | succ _ => rfl
              | zero =>
                  cases rest with
                  | cons _ _ => rfl
                  | nil =>
                      cases g with
                      | succ _ => rfl
                      | zero =>
                          dsimp only [k15CursorLaunchN, k15CursorProgramN] at hlocal ⊢
                          split
                          · rename_i hlt
                            let r : Fin N := ⟨rv, hlt.1⟩
                            let l : Fin N := ⟨t, hlt.2⟩
                            have hlocal' : DistState.SameLocal (k15LaneArgsN N r l).agent σ τ := by
                              simpa [hlt, k15LaneArgsN, laneAgentN] using hlocal
                            by_cases hrl : pc.rank = r ∧ pc.lane = l
                            · have hcongr :
                                  (agentProgramLocal (k15LaneArgsN N r l)).next pc.cursor σ =
                                    (agentProgramLocal (k15LaneArgsN N r l)).next pc.cursor τ :=
                                agentProgramLocal_next_congr_of_readFree
                                  (k15LaneArgsN_byteRangeRespects N r l) pc.cursor_readFree hlocal'
                              dsimp only
                              rw [dif_pos hrl, dif_pos hrl]
                              split
                              · rename_i hn1
                                split
                                · rfl
                                · rename_i h2 t2 k2 hn2
                                  rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                              · rename_i h1 t1 k1 hn1
                                split
                                · rename_i hn2
                                  rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                · rename_i h2 t2 k2 hn2
                                  rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                  obtain ⟨rfl, rfl, rfl⟩ := hn1
                                  rfl
                            · dsimp only
                              rw [dif_neg hrl, dif_neg hrl]
                          · rfl

theorem k15CursorLaunchN_footprints (N : Nat) (w : CellWrites) :
    ∀ a pc, (((k15CursorLaunchN N w).program a).segment pc).FootprintSound := by
  intro a pc
  cases a with
  | rank _ | cta _ | group _ _ => exact emptySeg_footprintSound _
  | thread c g t =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => exact emptySeg_footprintSound _
          | cons p rest =>
              cases p with
              | succ _ => exact emptySeg_footprintSound _
              | zero =>
                  cases rest with
                  | cons _ _ => exact emptySeg_footprintSound _
                  | nil =>
                      cases g with
                      | succ _ => exact emptySeg_footprintSound _
                      | zero =>
                          dsimp only [k15CursorLaunchN, k15CursorProgramN]
                          split
                          · rename_i hlt
                            exact agentProgramLocal_segment_footprintSound_of_readFree
                              (c := ⟨rv, [0]⟩) rfl
                              (k15LaneArgsN_byteRangeRespects N ⟨rv, hlt.1⟩ ⟨t, hlt.2⟩)
                              pc.cursor_readFree
                          · exact emptySeg_footprintSound _

theorem k15CursorLaunchN_pidLength (N : Nat) (w : CellWrites) :
    ∀ a c, ((k15CursorLaunchN N w).start a).isSome → a.cta? = some c →
      c.pid.length = (k15CursorLaunchN N w).gridRank c.rank := by
  intro a c hstart hcta
  obtain ⟨r, l, rfl⟩ := k15CursorLaunchN_start_lanes N w a hstart
  simp only [Agent.cta?, Option.some.injEq] at hcta
  subst hcta
  rfl

theorem k15CursorLaunchN_groups (N : Nat) (w : CellWrites) :
    ∀ a pc s h t k, ((k15CursorLaunchN N w).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k hnext
  cases a with
  | rank _ | cta _ | group _ _ => cases hnext
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => cases hnext
          | cons p rest =>
              cases p with
              | succ _ => cases hnext
              | zero =>
                  cases rest with
                  | cons _ _ => cases hnext
                  | nil =>
                      cases g with
                      | succ _ => cases hnext
                      | zero =>
                          dsimp only [k15CursorLaunchN, k15CursorProgramN] at hnext
                          split at hnext
                          · rename_i hlt
                            let r : Fin N := ⟨rv, hlt.1⟩
                            let l : Fin N := ⟨lv, hlt.2⟩
                            dsimp only at hnext
                            by_cases hrl : pc.rank = r ∧ pc.lane = l
                            · rw [dif_pos hrl] at hnext
                              split at hnext
                              · cases hnext
                              · rename_i hd tl k' hn
                                cases hnext
                                have hvalid : pc.cursor.ValidWork (laneAgentN r l) := by
                                  rcases hrl with ⟨hr, hl⟩
                                  have := pc.reach.validWork
                                  rwa [hr, hl] at this
                                obtain ⟨hcas, hwithin, -⟩ :=
                                  agentProgramLocal_next_validGroup hvalid hn
                                exact ⟨hcas, hwithin⟩
                            · rw [dif_neg hrl] at hnext; cases hnext
                          · cases hnext

private theorem fireGroup_owner_gen {P} {l : Launch P} {a : Agent} {m final : Machine}
    {es : List Emission} {vals : List (Option MemCell)}
    (hthread : ∃ c g t, a = .thread c g t)
    (howned : ∀ x ∈ es, x.actor.within a)
    (hhist : ∀ x ∈ m.history, ∀ b, x.program? = some b → x.owner = b)
    (hfg : FireGroup l a m es final vals) :
    ∀ x ∈ final.history, ∀ b, x.program? = some b → x.owner = b := by
  induction hfg with
  | nil _ => exact hhist
  | @cons s x mem pending v xs final vs _ _ _ _ _ ih =>
      apply ih (fun y hy => howned y (List.mem_cons_of_mem _ hy))
      intro occ hocc b hb
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact hhist occ hpre b hb
      · simp only [List.mem_singleton] at hnew
        subst hnew
        simp only [Occurrence.program?, Option.some.injEq] at hb
        subst hb
        obtain ⟨c, g, t, rfl⟩ := hthread
        exact howned x (List.mem_cons_self ..)

private def K15RunOwnerInv {P} (N : Nat) (c : Config P) : Prop :=
  (∀ a, (c.pc a).isSome → ∃ r l : Fin N, a = laneAgentN r l) ∧
  (∀ x ∈ c.history, ∀ a, x.program? = some a → x.owner = a)

private theorem k15RunOwnerInv_step {P} {N : Nat} {l : Launch P}
    {c c' : Config P} {ch : Choice}
    (hinv : K15RunOwnerInv N c) (hstep : step l c ch c') :
    K15RunOwnerInv N c' := by
  obtain ⟨hdom, hhist⟩ := hinv
  cases hstep with
  | @segment a _ _ _ hpc _ _ _ _ =>
      have hlive := hdom a (by simp [hpc])
      refine ⟨fun b hb => ?_, fun occ hocc b hb => ?_⟩
      · by_cases hba : b = a
        · subst hba; exact hlive
        · exact hdom b (by simpa [Function.update, hba] using hb)
      · rcases List.mem_append.mp hocc with hpre | hnew
        · exact hhist occ hpre b hb
        · simp only [List.mem_singleton] at hnew; subst hnew
          simp only [Occurrence.program?, Option.some.injEq] at hb; subst hb; rfl
  | @fire a _ _ _ _ _ hpc howned hfg =>
      have hlive := hdom a (by simp [hpc])
      obtain ⟨r, la, ha⟩ := hlive
      refine ⟨fun b hb => ?_,
        fireGroup_owner_gen ⟨⟨r.val, [0]⟩, 0, la.val, ha⟩ howned hhist hfg⟩
      by_cases hba : b = a
      · subst hba; exact ⟨r, la, ha⟩
      · exact hdom b (by simpa [Function.update, hba] using hb)
  | deliver _ _ _ _ _ _ _ =>
      refine ⟨hdom, fun occ hocc b hb => ?_⟩
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact hhist occ hpre b hb
      · simp only [List.mem_singleton] at hnew; subst hnew; cases hb

private theorem k15RunOwnerInv_run {P} {N : Nat} {l : Launch P}
    (hstart : ∀ a, (l.start a).isSome → ∃ r l' : Fin N, a = laneAgentN r l')
    {s : DistState} {sched : Schedule} {f : Config P}
    (hrun : Run l (l.initial s) sched f) :
    ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a := by
  have hinv : ∀ {c d : Config P} {cs : Schedule},
      K15RunOwnerInv N c → Run l c cs d → K15RunOwnerInv N d := by
    intro c d cs hc hr
    induction hr with
    | nil _ => exact hc
    | cons hs _ ih => exact ih (k15RunOwnerInv_step hc hs)
  have h0 : K15RunOwnerInv N (l.initial s) :=
    ⟨fun a ha => hstart a (by simpa [Launch.initial] using ha), fun _ hx => nomatch hx⟩
  exact (hinv h0 hrun).2

theorem k15CursorLaunchN_nestedPath (N : Nat) (w : CellWrites) :
    ∀ s sched f, Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f hrun x hx y hy a px py
  have hx' := k15RunOwnerInv_run (k15CursorLaunchN_start_lanes N w) hrun x hx a px
  have hy' := k15RunOwnerInv_run (k15CursorLaunchN_start_lanes N w) hrun y hy a py
  left; rw [hx', hy']
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem k15CursorLaunchN_uniqueThreadPath (N : Nat) (w : CellWrites) :
    ∀ s sched f, Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f hrun x hx y hy c g t ox oy a b px py
  have hx' := k15RunOwnerInv_run (k15CursorLaunchN_start_lanes N w) hrun x hx a px
  have hy' := k15RunOwnerInv_run (k15CursorLaunchN_start_lanes N w) hrun y hy b py
  exact hx'.symm.trans (ox.trans (oy.symm.trans hy'))

/-! ### Shared cursor-step helper (`agentProgramLocal_step_of_cutsN`) -/

/-- Execute one `agentProgramLocal` segment step given a symbolic `cuts` + `cutsAssignOnly`
certificate. Proves memory cells are untouched, other agents' local views are preserved,
and the emitted group matches the head of the cut sequence. -/
theorem agentProgramLocal_step_of_cutsN {N : Nat} {r l : Fin N} {c : Cursor}
    {σ : DistState} {s₀ : BlockState} {n : Nat}
    {g : Emission × List Emission} {rest : List (Emission × List Emission)}
    (hrf : c.ReadFree)
    (hagree : BlockAgree ∅ s₀ (σ.view (laneAgentN r l)))
    (hcuts : cuts (k15LaneArgsN N r l) c s₀ n = some (g :: rest))
    (hassign : cutsAssignOnly (k15LaneArgsN N r l) c s₀ n = some Bool.true) :
    (∀ p, p ∈ ((agentProgramLocal (k15LaneArgsN N r l)).segment c).writes σ → False) ∧
    (∀ σ', ((agentProgramLocal (k15LaneArgsN N r l)).segment c).run σ = some σ' →
      (∀ p, σ'.cell p = σ.cell p) ∧
      (∀ (r' l' : Fin N), laneAgentN r' l' ≠ laneAgentN r l →
        DistState.SameLocal (laneAgentN r' l') σ σ') ∧
      ∃ k, (agentProgramLocal (k15LaneArgsN N r l)).next c σ = .emitGroup g.1 g.2 k ∧
        ∀ vs, ∃ s₁ n', BlockAgree ∅ s₁ (σ'.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) (k vs) s₁ n' = some rest ∧
          cutsAssignOnly (k15LaneArgsN N r l) (k vs) s₁ n' = some Bool.true) := by
  cases n with
  | zero =>
      unfold cuts at hcuts
      obtain ⟨_, _, hg⟩ := Option.bind_eq_some_iff.mp hcuts
      obtain ⟨_, _, hnil⟩ := Option.bind_eq_some_iff.mp hg
      cases hnil
  | succ n' =>
      unfold cuts at hcuts
      obtain ⟨prep, hprep, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
      obtain ⟨⟨grp, cont⟩, hnext, hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
      obtain ⟨_, hrl', hcuts⟩ := Option.bind_eq_some_iff.mp hcuts
      obtain ⟨tail, htail, hcons⟩ := Option.bind_eq_some_iff.mp hcuts
      injection hcons with hcons'; injection hcons' with hgEq hrestEq
      have hrl : grp.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hrl')
      unfold cutsAssignOnly at hassign
      simp only [Bind.bind, hprep, hnext, hrl', Option.bind_some, Option.bind_eq_some_iff] at hassign
      obtain ⟨tailB, htailB, hretB⟩ := hassign
      injection hretB with hretB'
      have ⟨hcodeA, htailTrue⟩ := Bool.and_eq_true_iff.mp hretB'
      have htailA : cutsAssignOnly (k15LaneArgsN N r l) cont prep.evaluated.state n' = some Bool.true := by
        rw [htailB, htailTrue]
      obtain ⟨prep', hprep', hnext', hcode', agree', enter⟩ :=
        prepare_agree (k15LaneArgsN_byteRangeRespects N r l) hrf hagree hprep
      have hpl : prepareLocal (k15LaneArgsN N r l) c σ = some prep' := hprep'
      have hent : enterDist (k15LaneArgsN N r l) c σ = some σ := by simp [enterDist, hrf.1]
      have hcodeA' : stmtsAssignOnly prep'.evaluated.code = Bool.true := hcode'.symm ▸ hcodeA
      have hwr : ((agentProgramLocal (k15LaneArgsN N r l)).segment c).writes σ = ∅ := by
        unfold agentProgramLocal; dsimp only
        rw [hpl, hent]
        ext p
        simp [Segment.ofStmts, stmtsFoot_writes_empty_of_assignOnly hcodeA']
      refine ⟨fun p hp => by rw [hwr] at hp; exact hp, fun σ' hrun => ?_⟩
      have hsound := agentProgramLocal_segment_footprintSound_of_readFree
        (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l) hrf
      have hmemCell : ∀ p, σ'.cell p = σ.cell p :=
        fun p => hsound.frame σ σ' hrun p (by rw [hwr]; exact id)
      have hotherLocal : ∀ (r' l' : Fin N), laneAgentN r' l' ≠ laneAgentN r l →
          DistState.SameLocal (laneAgentN r' l') σ σ' := by
        intro r' l' hne
        obtain ⟨-, conf⟩ := hsound.confined σ σ' hrun
        exact conf (laneAgentN r' l')
          (by simpa [agentProgramLocal, k15LaneArgsN, Agent.within] using hne)
          (by simpa [agentProgramLocal, k15LaneArgsN, Agent.within] using hne.symm)
      have hruns := Cursor.prepare_code_runs hprep' enter
      have hσ'Eq : σ' = σ.setView (laneAgentN r l) prep'.evaluated.state := by
        unfold agentProgramLocal at hrun; dsimp only at hrun
        rw [hpl, hent] at hrun
        change (stepStmts prep'.evaluated.code (σ.view (laneAgentN r l))).map
          (σ.setView (laneAgentN r l)) = some σ' at hrun
        rw [hruns, Option.map_some, Option.some.injEq] at hrun
        exact hrun.symm
      have hmemView : σ'.view (laneAgentN r l) = prep'.evaluated.state := by
        rw [hσ'Eq]
        exact DistState.view_setView_after_stepStmts (c := ⟨r.val, [0]⟩) rfl σ _ hruns
      have emit : (agentProgramLocal (k15LaneArgsN N r l)).next c σ =
          .emitGroup g.1 g.2 (cont.resume grp) := by
        unfold agentProgramLocal; dsimp only
        rw [hpl, Option.bind_some, hnext', hnext]
        simpa [k15LaneArgsN] using congrArg (fun p : Emission × List Emission =>
          Next.emitGroup p.1 p.2 (cont.resume grp)) hgEq
      refine ⟨hmemCell, hotherLocal, cont.resume grp, emit, fun vs => ?_⟩
      have hres : cont.resume grp vs = cont := by simp [Cursor.resume, hrl]
      exact ⟨prep.evaluated.state, n', hmemView ▸ agree',
        by rw [hres, ← hrestEq]; exact htail, by rw [hres]; exact htailA⟩

private theorem agentProgramLocal_finish_of_cuts0N {N : Nat} {r l : Fin N} {c : Cursor}
    {σ : DistState} {s₀ : BlockState}
    (hrf : c.ReadFree)
    (hagree : BlockAgree ∅ s₀ (σ.view (laneAgentN r l)))
    (hcuts : cuts (k15LaneArgsN N r l) c s₀ 0 = some [])
    (hassign : cutsAssignOnly (k15LaneArgsN N r l) c s₀ 0 = some Bool.true) :
    (∀ p, p ∈ ((agentProgramLocal (k15LaneArgsN N r l)).segment c).writes σ → False) ∧
    (∀ σ', ((agentProgramLocal (k15LaneArgsN N r l)).segment c).run σ = some σ' →
      (∀ p, σ'.cell p = σ.cell p) ∧
      (∀ (r' l' : Fin N), laneAgentN r' l' ≠ laneAgentN r l →
        DistState.SameLocal (laneAgentN r' l') σ σ')) ∧
    (agentProgramLocal (k15LaneArgsN N r l)).next c σ = .finish := by
  unfold cuts at hcuts
  obtain ⟨prep, hprep, hguard⟩ := Option.bind_eq_some_iff.mp hcuts
  obtain ⟨_, hnone', _⟩ := Option.bind_eq_some_iff.mp hguard
  have hnone : prep.next = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hnone')
  unfold cutsAssignOnly at hassign
  simp only [Bind.bind, hprep, hnone', Option.bind_some, Pure.pure,
    Option.some.injEq] at hassign
  obtain ⟨prep', hprep', hnext', hcode', -, -⟩ :=
    prepare_agree (k15LaneArgsN_byteRangeRespects N r l) hrf hagree hprep
  have hpl : prepareLocal (k15LaneArgsN N r l) c σ = some prep' := hprep'
  have hent : enterDist (k15LaneArgsN N r l) c σ = some σ := by simp [enterDist, hrf.1]
  have hcodeA' : stmtsAssignOnly prep'.evaluated.code = Bool.true := hcode'.symm ▸ hassign
  have hwr : ((agentProgramLocal (k15LaneArgsN N r l)).segment c).writes σ = ∅ := by
    unfold agentProgramLocal; dsimp only
    rw [hpl, hent]
    ext p
    simp [Segment.ofStmts, stmtsFoot_writes_empty_of_assignOnly hcodeA']
  refine ⟨fun p hp => by rw [hwr] at hp; exact hp, fun σ' hrun => ?_, ?_⟩
  · have hsound := agentProgramLocal_segment_footprintSound_of_readFree
      (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l) hrf
    refine ⟨fun p => hsound.frame σ σ' hrun p (by rw [hwr]; exact id), fun r' l' hne => ?_⟩
    obtain ⟨-, conf⟩ := hsound.confined σ σ' hrun
    exact conf (laneAgentN r' l')
      (by simpa [agentProgramLocal, k15LaneArgsN, Agent.within] using hne)
      (by simpa [agentProgramLocal, k15LaneArgsN, Agent.within] using hne.symm)
  · unfold agentProgramLocal; dsimp only
    rw [hpl, Option.bind_some, hnext', hnone]

/-! ### Single-round `rosters` (`RosterDiscipline`) -/

private def k15GroupEntriesN (gs : List (Emission × List Emission)) : Dist.Trace :=
  gs.flatMap fun g => (g.1 :: g.2).map fun x => (x.actor, x.event)

private theorem k15RoundGroupsN_emission {N epoch target : Nat} {r l : Fin N}
    {g : Emission × List Emission} (hg : g ∈ k15RoundGroupsN N epoch target r l) :
    ∀ x ∈ g.1 :: g.2, x.actor = laneAgentN r l ∧ ¬ ∃ t, x.event = .initiate t := by
  simp only [k15RoundGroupsN, List.cons_append, List.nil_append, List.mem_cons,
    List.not_mem_nil, or_false] at hg
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    (intro x hx; simp at hx; subst hx; exact ⟨rfl, fun ⟨_, h⟩ => by cases h⟩)

private theorem k15SingleRound_discipline {P} {l : Launch P} {N epoch target : Nat}
    {r la : Fin N}
    (hroster : l.roster (phaseCounterN r epoch) = some (k15CtaRosterN N r))
    (hinit : l.initialCount (phaseCounterN r epoch) = 0) :
    RosterDiscipline l (k15GroupEntriesN (k15RoundGroupsN N epoch target r la)) := by
  intro pre x post heq c hbar
  have hpreLt : pre.length < 8 := by
    have hlen := congrArg List.length heq
    simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.length_cons, List.length_nil, List.length_append] at hlen
    omega
  have hxEq : (k15GroupEntriesN (k15RoundGroupsN N epoch target r la))[pre.length]? = some x := by
    rw [heq]; simp
  have hpreEq : pre = (k15GroupEntriesN (k15RoundGroupsN N epoch target r la)).take pre.length := by
    rw [heq]; simp
  have hmem : laneAgentN r la ∈ k15CtaRosterN N r := mem_k15CtaRosterN_iff.mpr ⟨la, rfl⟩
  have hnd : (k15CtaRosterN N r).Nodup := k15CtaRosterN_nodup N r
  have hlenR : (k15CtaRosterN N r).length = N := k15CtaRosterN_length N r
  have hNpos : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le r.val) r.isLt
  obtain ⟨j, hj⟩ : ∃ j, pre.length = j := ⟨_, rfl⟩
  have hjLt : j < 8 := by omega
  rw [hj] at hxEq hpreEq
  interval_cases j
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, Option.some.injEq] at hxEq
    subst hxEq
    exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ _ hw _ => (by cases hw)⟩
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ _ hw _ => (by cases hw; simp [Counter.IsBarrier] at hbar)⟩
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => (by cases hw)⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
    refine ⟨k15CtaRosterN N r, .atomic .cta .release, hroster, hnd, hinit, hmem, rfl, Or.inl ?_⟩
    rw [hpreEq]
    simp [k15GroupEntriesN, k15RoundGroupsN, Trace.arrivals, Event.bump?]
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    refine ⟨fun _ hb _ => (by cases hb), fun cmp n m members hw hrm => ?_⟩
    cases hw
    rw [hroster, Option.some.injEq] at hrm; subst hrm
    have harr : Trace.arrivals pre (laneAgentN r la) (phaseCounterN r epoch) = 1 := by
      rw [hpreEq]
      simp [k15GroupEntriesN, k15RoundGroupsN, Trace.arrivals, Event.bump?]
    exact ⟨hmem, rfl, by rw [harr]; omega, by rw [harr, hlenR]; omega⟩
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ _ hw _ => (by cases hw)⟩
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ _ hw _ => (by cases hw; simp [Counter.IsBarrier] at hbar)⟩
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    refine ⟨fun b hb hc => ?_, fun _ _ _ _ hw _ => (by cases hw)⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc
    refine ⟨k15CtaRosterN N r, .atomic .cta .release, hroster, hnd, hinit, hmem, rfl, Or.inr ⟨.atomic .cta .acquire, ?_⟩⟩
    have harr : Trace.arrivals pre (laneAgentN r la) (phaseCounterN r epoch) = 1 := by
      rw [hpreEq]
      simp [k15GroupEntriesN, k15RoundGroupsN, Trace.arrivals, Event.bump?]
    rw [harr, hlenR, Nat.one_mul, hpreEq]
    simp [k15GroupEntriesN, k15RoundGroupsN]
  · simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hxEq
    subst hxEq
    refine ⟨fun _ hb _ => (by cases hb), fun cmp n m members hw hrm => ?_⟩
    cases hw
    rw [hroster, Option.some.injEq] at hrm; subst hrm
    have harr : Trace.arrivals pre (laneAgentN r la) (phaseCounterN r epoch) = 2 := by
      rw [hpreEq]
      simp [k15GroupEntriesN, k15RoundGroupsN, Trace.arrivals, Event.bump?]
    exact ⟨hmem, rfl, by rw [harr]; omega, by rw [harr, hlenR]; omega⟩

private def K15LaneRosterInvN (N : Nat) (r l : Fin N) (c : Config (K15StateN N)) : Prop :=
  ∃ j ≤ 8,
    c.trace.filter (fun y => decide (y.1 = laneAgentN r l)) =
      k15GroupEntriesN ((k15RoundGroupsN N 0 1 r l).take j) ∧
    match c.pc (laneAgentN r l) with
    | none => j = 8
    | some (.ready st) =>
        st.rank = r ∧ st.lane = l ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) st.cursor s₀ n = some ((k15RoundGroupsN N 0 1 r l).drop j) ∧
          cutsAssignOnly (k15LaneArgsN N r l) st.cursor s₀ n = some Bool.true
    | some (.waiting h t cont) =>
        ∃ hlt : j < 8, h = k15RoundEmN N 0 1 r l ⟨j, hlt⟩ ∧ t = [] ∧
        ∀ vs : List (Option MemCell), vs.length = 1 →
          (cont vs).rank = r ∧ (cont vs).lane = l ∧
          ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
            cuts (k15LaneArgsN N r l) (cont vs).cursor s₀ n =
              some ((k15RoundGroupsN N 0 1 r l).drop (j + 1)) ∧
            cutsAssignOnly (k15LaneArgsN N r l) (cont vs).cursor s₀ n = some Bool.true

private def K15RosterInvN (N : Nat) (c : Config (K15StateN N)) : Prop :=
  c.pending = [] ∧
  (∀ x, (c.pc x).isSome → ∃ r l : Fin N, x = laneAgentN r l) ∧
  (∀ y ∈ c.trace, ∃ r l : Fin N, y.1 = laneAgentN r l) ∧
  ∀ r l : Fin N, K15LaneRosterInvN N r l c

private theorem K15LaneRosterInvN.frame {N : Nat} {r l : Fin N} {c c' : Config (K15StateN N)}
    (inv : K15LaneRosterInvN N r l c)
    (hpc : c'.pc (laneAgentN r l) = c.pc (laneAgentN r l))
    (htr : c'.trace.filter (fun y => decide (y.1 = laneAgentN r l)) =
      c.trace.filter (fun y => decide (y.1 = laneAgentN r l)))
    (hbg : BlockAgree ∅ (c.mem.view (laneAgentN r l)) (c'.mem.view (laneAgentN r l))) :
    K15LaneRosterInvN N r l c' := by
  obtain ⟨j, hjLe, hjTr, hjPc⟩ := inv
  refine ⟨j, hjLe, htr.trans hjTr, ?_⟩
  rw [hpc]
  revert hjPc
  rcases c.pc (laneAgentN r l) with _ | st' | ⟨h', t', cont'⟩
  · exact id
  · exact fun ⟨hr, hl, s₁, m, ag, hc, ha⟩ =>
      ⟨hr, hl, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
  · exact fun ⟨hlt, hh, ht, hres⟩ =>
      ⟨hlt, hh, ht, fun vs hl => by
        obtain ⟨hr, hla, s₁, m, ag, hc, ha⟩ := hres vs hl
        exact ⟨hr, hla, s₁, m, blockAgree_trans ag hbg, hc, ha⟩⟩

private theorem k15RosterInvN_initial (N : Nat) (w : CellWrites) (σ : DistState) :
    K15RosterInvN N ((k15CursorLaunchN N w).initial σ) := by
  refine ⟨rfl, fun x hx => k15CursorLaunchN_start_lanes N w x (by simpa [Launch.initial] using hx),
    fun y hy => by simp [Launch.initial, Machine.trace] at hy, fun r l => ⟨0, by omega, ?_, ?_⟩⟩
  · simp [Launch.initial, Machine.trace, k15GroupEntriesN]
  · have hst : ((k15CursorLaunchN N w).initial σ).pc (laneAgentN r l) =
        some (.ready ⟨r, l, (k15Body "flag" r.val r.val N 1).start, .start⟩) := by
      simp [Launch.initial, k15CursorLaunchN_start_lane]
    rw [hst]
    obtain ⟨hcuts, hassign⟩ := k15CutsN_any_state N r l (Or.inl rfl) (σ.view (laneAgentN r l))
    exact ⟨rfl, rfl, σ.view (laneAgentN r l), 8, BlockState.AgreeOn.refl _ _, hcuts, hassign⟩

private theorem k15RosterInvN_step {N : Nat} {w : CellWrites}
    {c c' : Config (K15StateN N)} {ch : Choice}
    (inv : K15RosterInvN N c) (move : step (k15CursorLaunchN N w) c ch c') :
    K15RosterInvN N c' := by
  obtain ⟨pend, live, actors, lanes⟩ := inv
  cases move with
  | @segment a st seg mem atPC code owner _ success =>
      obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
      refine ⟨pend, fun x hx => ?_,
        fun y hy => actors y (by simpa [Machine.trace, Occurrence.event?] using hy), fun r l => ?_⟩
      · by_cases hxa : x = laneAgentN r₀ l₀
        · exact ⟨r₀, l₀, hxa⟩
        · exact live x (by simpa [Function.update_of_ne hxa] using hx)
      by_cases same : laneAgentN r l = laneAgentN r₀ l₀
      · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
        obtain ⟨j, hjLe, hjTr, hpc₀⟩ := lanes r l
        rw [atPC] at hpc₀
        obtain ⟨hr, hl, s₀, n, agree, hcut, hassign⟩ := hpc₀
        refine ⟨j, hjLe, by simpa [Machine.trace, Occurrence.event?] using hjTr, ?_⟩
        simp only [Function.update_self]
        rw [code, k15CursorLaunchN_segment] at success
        by_cases hj8 : j = 8
        · subst hj8
          have hdrop : (k15RoundGroupsN N 0 1 r l).drop 8 = [] := rfl
          rw [hdrop] at hcut
          cases n with
          | zero =>
              obtain ⟨-, -, hfin⟩ := agentProgramLocal_finish_of_cuts0N st.cursor_readFree agree hcut hassign
              rw [k15CursorLaunchN_next_finish N w r l st c.mem hr hl hfin]
              simp [Next.cursor]
          | succ n' =>
              unfold cuts at hcut
              obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
              obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
              obtain ⟨_, _, hcut⟩ := Option.bind_eq_some_iff.mp hcut
              obtain ⟨_, _, hnil⟩ := Option.bind_eq_some_iff.mp hcut
              cases hnil
        · have hjLt : j < 8 := by omega
          have hdrop : (k15RoundGroupsN N 0 1 r l).drop j =
              (k15RoundEmN N 0 1 r l ⟨j, hjLt⟩, []) :: (k15RoundGroupsN N 0 1 r l).drop (j + 1) := by
            rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; exact hjLt)]
            congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨j, hjLt⟩)
          rw [hdrop] at hcut
          obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN st.cursor_readFree agree hcut hassign
          obtain ⟨-, -, k, hnext, hcont⟩ := hstep mem success
          rw [k15CursorLaunchN_next_emit N w r l st c.mem hr hl _ _ k hnext]
          dsimp only [Next.cursor]
          refine ⟨hjLt, rfl, rfl, fun vs hlen => ?_⟩
          have hlen' : vs.length = ([] : List Emission).length + 1 := by simpa using hlen
          simp only [hlen', ↓reduceDIte]
          exact ⟨trivial, trivial, hcont vs⟩
      · obtain ⟨-, confined⟩ := (k15CursorLaunchN_footprints N w (laneAgentN r₀ l₀) st).confined
          c.mem mem (code ▸ success)
        have hloc := confined (laneAgentN r l)
          (by rw [← code, owner]; simpa [Agent.within] using same)
          (by rw [← code, owner]; simpa [Agent.within] using Ne.symm same)
        exact (lanes r l).frame (by simp [Function.update_of_ne same])
          (by simp [Machine.trace, Occurrence.event?]) (blockAgree_empty_of_sameLocal hloc)
  | @fire a h t cont final values atPC _ events =>
      obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
      obtain ⟨j₀, hj₀Le, htr₀, hpc₀⟩ := lanes r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hjLt, rfl, rfl, resumes⟩ := hpc₀
      have hj₀ : (k15RoundGroupsN N 0 1 r₀ l₀)[j₀]? = some (k15RoundEmN N 0 1 r₀ l₀ ⟨j₀, hjLt⟩, []) := by
        rw [List.getElem?_eq_getElem (by simp [k15RoundGroupsN_length]; exact hjLt)]
        congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r₀ l₀ ⟨j₀, hjLt⟩)
      have expected := k15RoundGroupsN_emission (List.mem_of_getElem? hj₀)
      obtain ⟨hh, hp, agree, hl⟩ := fireGroup_frame events fun x hx t heq => (expected x hx).2 ⟨t, heq⟩
      have trace : final.trace = c.trace ++ [((k15RoundEmN N 0 1 r₀ l₀ ⟨j₀, hjLt⟩).actor,
          (k15RoundEmN N 0 1 r₀ l₀ ⟨j₀, hjLt⟩).event)] := by
        simp [Machine.trace, hh, Occurrence.event?]
      have hact : (k15RoundEmN N 0 1 r₀ l₀ ⟨j₀, hjLt⟩).actor = laneAgentN r₀ l₀ :=
        k15RoundEmN_actor N 0 1 r₀ l₀ ⟨j₀, hjLt⟩
      refine ⟨hp.trans pend, fun x hx => ?_, fun y hy => ?_, fun r l => ?_⟩
      · by_cases hxa : x = laneAgentN r₀ l₀
        · exact ⟨r₀, l₀, hxa⟩
        · exact live x (by simpa [Function.update_of_ne hxa] using hx)
      · change y ∈ final.trace at hy
        rw [trace, List.mem_append] at hy
        rcases hy with hy | hy
        · exact actors y hy
        · simp only [List.mem_singleton] at hy; subst hy; exact ⟨r₀, l₀, hact⟩
      by_cases same : laneAgentN r l = laneAgentN r₀ l₀
      · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
        refine ⟨j₀ + 1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [trace, List.filter_append, htr₀, List.take_add_one, hj₀]
          simp [k15GroupEntriesN, hact]
        · simp only [Function.update_self]
          obtain ⟨hr, hl', s₁, m, ag, hc, ha⟩ := resumes values (by simpa using hl)
          exact ⟨hr, hl', s₁, m, blockAgree_trans ag (agree (laneAgentN r l)), hc, ha⟩
      · refine (lanes r l).frame (by simp [Function.update_of_ne same]) ?_ (agree _)
        change final.trace.filter _ = _
        have hne : decide ((k15RoundEmN N 0 1 r₀ l₀ ⟨j₀, hjLt⟩).actor = laneAgentN r l) = Bool.false :=
          decide_eq_false (by rw [hact]; exact Ne.symm same)
        rw [trace, List.filter_append]; simp [hne]
  | @deliver _ _ _ _ _ outstanding _ _ _ _ _ =>
      rw [pend] at outstanding; simp at outstanding

theorem k15CursorLaunchN_rosters (N : Nat) (w : CellWrites) :
    ∀ s sched f, Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial s) sched f →
      RosterDiscipline (k15CursorLaunchN N w) f.trace := by
  intro s sched f run
  have go : ∀ {c d : Config (K15StateN N)} {cs},
      Run (k15CursorLaunchN N w) c cs d → K15RosterInvN N c → K15RosterInvN N d := by
    intro c d cs hr
    induction hr with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k15RosterInvN_step inv first)
  obtain ⟨-, -, actors, lanes⟩ := go run (k15RosterInvN_initial N w s)
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases hx : ∃ r l : Fin N, x = laneAgentN r l
  · obtain ⟨r, l, rfl⟩ := hx
    obtain ⟨j, -, htr, -⟩ := lanes r l
    rw [htr]
    refine (k15SingleRound_discipline (epoch := 0) (target := 1) (r := r) (la := l)
      (k15CursorLaunchN_roster N w r)
      (by simp [k15CursorLaunchN, Launch.initialCount, phaseCounterN])).of_prefix
      ⟨k15GroupEntriesN ((k15RoundGroupsN N 0 1 r l).drop j), ?_⟩
    rw [k15GroupEntriesN, k15GroupEntriesN, k15GroupEntriesN,
      ← List.flatMap_append, List.take_append_drop]
  · rw [List.filter_eq_nil_iff.2 fun y hy hyx => hx (by
      obtain ⟨r, l, e⟩ := actors y hy
      exact ⟨r, l, (of_decide_eq_true hyx).symm.trans e⟩)]
    exact RosterDiscipline.of_quiet (by simp)

/-- Unconditional `SoundLaunch` for the symbolic-`N` single-round K15 cursor launch. -/
theorem k15CursorLaunchN_sound_aux (N : Nat) (w : CellWrites) :
    SoundLaunch (k15CursorLaunchN N w) where
  localNext := k15CursorLaunchN_localNext N w
  footprints := k15CursorLaunchN_footprints N w
  pidLength := k15CursorLaunchN_pidLength N w
  groups := k15CursorLaunchN_groups N w
  nestedPath := k15CursorLaunchN_nestedPath N w
  uniqueThreadPath := k15CursorLaunchN_uniqueThreadPath N w
  rosters := k15CursorLaunchN_rosters N w

/-! ## 6. Two-round symbolic-`N` caller segments and launch (`k15TwoRoundLaunchN`) -/

/-- Caller payload segments flanking the two sequential symbolic-`N` K15 barrier calls:
`preSeg` runs before round 1 (`target = 1`), `midSeg` runs between round 1 and
round 2 (`target = 2`), and `postSeg` runs after round 2 returns. -/
structure K15CallerSegmentsN (N : Nat) where
  preSeg : Fin N → Fin N → Segment
  midSeg : Fin N → Fin N → Segment
  postSeg : Fin N → Fin N → Segment
  preAgent : ∀ r l, (preSeg r l).agent = laneAgentN r l
  midAgent : ∀ r l, (midSeg r l).agent = laneAgentN r l
  postAgent : ∀ r l, (postSeg r l).agent = laneAgentN r l
  preSound : ∀ r l, (preSeg r l).FootprintSound
  midSound : ∀ r l, (midSeg r l).FootprintSound
  postSound : ∀ r l, (postSeg r l).FootprintSound
  preNoFlag : ∀ r l σ (r' : Fin N) k, flagAddrN r' k ∉ (preSeg r l).writes σ
  midNoFlag : ∀ r l σ (r' : Fin N) k, flagAddrN r' k ∉ (midSeg r l).writes σ
  postNoFlag : ∀ r l σ (r' : Fin N) k, flagAddrN r' k ∉ (postSeg r l).writes σ

/-- Totality & accessibility condition on caller segments needed for the symbolic-`N`
two-round completion theorem (`k15TwoRoundLaunchN_completes`): each caller segment
succeeds on every `DistState` and accesses only cells accessible under symmetric memory. -/
structure K15CallerSegmentsN.Total {N : Nat} (segs : K15CallerSegmentsN N) : Prop where
  preRun : ∀ r l σ, ∃ σ', (segs.preSeg r l).run σ = some σ'
  midRun : ∀ r l σ, ∃ σ', (segs.midSeg r l).run σ = some σ'
  postRun : ∀ r l σ, ∃ σ', (segs.postSeg r l).run σ = some σ'
  preAcc : ∀ r l σ p, p ∈ (segs.preSeg r l).reads σ ∪ (segs.preSeg r l).writes σ →
    AccessibleAt (fun _ => Bool.true) (laneAgentN r l) p
  midAcc : ∀ r l σ p, p ∈ (segs.midSeg r l).reads σ ∪ (segs.midSeg r l).writes σ →
    AccessibleAt (fun _ => Bool.true) (laneAgentN r l) p
  postAcc : ∀ r l σ p, p ∈ (segs.postSeg r l).reads σ ∪ (segs.postSeg r l).writes σ →
    AccessibleAt (fun _ => Bool.true) (laneAgentN r l) p

/-- Program state of a lane in the two-round sequential symbolic-`N` K15 cursor launch. -/
inductive K15TwoRoundStateN (N : Nat) where
  | pre (r l : Fin N)
  | round1 (r l : Fin N) (rem : Nat) (cursor : Cursor)
      (hrf : cursor.ReadFree) (hvw : cursor.ValidWork (laneAgentN r l))
  | mid (r l : Fin N)
  | round2 (r l : Fin N) (rem : Nat) (cursor : Cursor)
      (hrf : cursor.ReadFree) (hvw : cursor.ValidWork (laneAgentN r l))
  | post (r l : Fin N)

private noncomputable def seqCallerAndEntryN (s1 s2 : Segment) : Segment where
  agent := s1.agent
  run σ := (s1.run σ).bind s2.run
  reads := s1.reads
  writes := s1.writes

private noncomputable def k15TwoRoundProgramN (N : Nat) (segs : K15CallerSegmentsN N)
    (a : Agent) : AgentProgram (K15TwoRoundStateN N) :=
  match a with
  | .thread ⟨rv, [0]⟩ 0 lv =>
      if h : rv < N ∧ lv < N then
        let r : Fin N := ⟨rv, h.1⟩
        let l : Fin N := ⟨lv, h.2⟩
        let args := k15LaneArgsN N r l
        { segment := fun
            | .pre _ _ => seqCallerAndEntryN (segs.preSeg r l)
                ((agentProgramLocal args).segment (k15Body "flag" r.val r.val N 1).start)
            | .round1 _ _ _ c _ _ => (agentProgramLocal args).segment c
            | .mid _ _ => seqCallerAndEntryN (segs.midSeg r l)
                ((agentProgramLocal args).segment (k15Body "flag" r.val r.val N 2).start)
            | .round2 _ _ _ c _ _ => (agentProgramLocal args).segment c
            | .post _ _ => segs.postSeg r l
          next := fun st σ => match st with
            | .pre _ _ =>
                match hn : (agentProgramLocal args).next (k15Body "flag" r.val r.val N 1).start σ with
                | .finish => .finish
                | .emitGroup hd tl k =>
                    .emitGroup hd tl fun vs =>
                      .round1 r l 7 (k vs)
                        (agentProgramLocal_next_readFree
                          (Body.start_readFree (k15BodyN_readFree r.val N 1)) hn vs)
                        ((agentProgramLocal_next_validGroup
                          (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 1)) hn).2.2 vs)
            | .round1 r' l' rem c hrf hvw =>
                if hrl : r' = r ∧ l' = l then
                  match hn : (agentProgramLocal args).next c σ with
                  | .finish => .finish
                  | .emitGroup hd tl k =>
                      .emitGroup hd tl fun vs =>
                        if rem ≤ 1 then .mid r l
                        else .round1 r l (rem - 1) (k vs)
                          (agentProgramLocal_next_readFree hrf hn vs)
                          ((agentProgramLocal_next_validGroup
                            (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn).2.2 vs)
                else .finish
            | .mid _ _ =>
                match hn : (agentProgramLocal args).next (k15Body "flag" r.val r.val N 2).start σ with
                | .finish => .finish
                | .emitGroup hd tl k =>
                    .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
                      .round2 r l 7 (k vs)
                        (agentProgramLocal_next_readFree
                          (Body.start_readFree (k15BodyN_readFree r.val N 2)) hn vs)
                        ((agentProgramLocal_next_validGroup
                          (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 2)) hn).2.2 vs)
            | .round2 r' l' rem c hrf hvw =>
                if hrl : r' = r ∧ l' = l then
                  match hn : (agentProgramLocal args).next c σ with
                  | .finish => .finish
                  | .emitGroup hd tl k =>
                      .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
                        if rem ≤ 1 then .post r l
                        else .round2 r l (rem - 1) (k vs)
                          (agentProgramLocal_next_readFree hrf hn vs)
                          ((agentProgramLocal_next_validGroup
                            (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn).2.2 vs)
                else .finish
            | .post _ _ => .finish }
      else
        { segment := fun _ => emptySeg a, next := fun _ _ => .finish }
  | _ => { segment := fun _ => emptySeg a, next := fun _ _ => .finish }

/-- Symbolic-`N` two-round sequential K15 cursor launch: `N` ranks, 1 CTA/rank,
`N` active lanes/CTA, single node, running `preSeg` → K15 round 1 (`target = 1`, epoch 0)
→ `midSeg` → K15 round 2 (`target = 2`, epoch 1) → `postSeg`, with CTA phase rosters
`k15CtaRosterN N r` matching `k15CheckedRosterN`. -/
noncomputable def k15TwoRoundLaunchN (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    Launch (K15TwoRoundStateN N) where
  program := k15TwoRoundProgramN N segs
  start a := match a with
    | .thread ⟨rv, [0]⟩ 0 lv =>
        if h : rv < N ∧ lv < N then some (.pre ⟨rv, h.1⟩ ⟨lv, h.2⟩) else none
    | _ => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨rv, [0]⟩ 0 | .phase ⟨rv, [0]⟩ 1 =>
        if h : rv < N then some (k15CtaRosterN N ⟨rv, h⟩) else none
    | _ => none
  cells := w

theorem k15TwoRoundLaunchN_roster (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r : Fin N) (epoch : Fin 2) :
    (k15TwoRoundLaunchN N w segs).roster (phaseCounterN r epoch.val) =
      some (k15CtaRosterN N r) := by
  fin_cases epoch <;> simp [k15TwoRoundLaunchN, phaseCounterN, r.isLt]

theorem k15TwoRoundLaunchN_start_lane (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) :
    (k15TwoRoundLaunchN N w segs).start (laneAgentN r l) = some (.pre r l) := by
  simp [k15TwoRoundLaunchN, laneAgentN, r.isLt, l.isLt]

theorem k15TwoRoundLaunchN_start_lanes (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (a : Agent) (h : ((k15TwoRoundLaunchN N w segs).start a).isSome) :
    ∃ r l : Fin N, a = laneAgentN r l := by
  unfold k15TwoRoundLaunchN at h
  cases a with
  | rank _ | cta _ | group _ _ => simp at h
  | thread c g t =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => simp at h
          | cons p rest =>
              cases p with
              | succ _ => simp at h
              | zero =>
                  cases rest with
                  | cons _ _ => simp at h
                  | nil =>
                      cases g with
                      | succ _ => simp at h
                      | zero =>
                          dsimp only at h
                          split at h
                          · rename_i hlt; exact ⟨⟨rv, hlt.1⟩, ⟨t, hlt.2⟩, rfl⟩
                          · cases h

theorem k15TwoRoundLaunchN_prog (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) :
    ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).segment =
      (fun
        | .pre _ _ => seqCallerAndEntryN (segs.preSeg r l)
            ((agentProgramLocal (k15LaneArgsN N r l)).segment (k15Body "flag" r.val r.val N 1).start)
        | .round1 _ _ _ c _ _ => (agentProgramLocal (k15LaneArgsN N r l)).segment c
        | .mid _ _ => seqCallerAndEntryN (segs.midSeg r l)
            ((agentProgramLocal (k15LaneArgsN N r l)).segment (k15Body "flag" r.val r.val N 2).start)
        | .round2 _ _ _ c _ _ => (agentProgramLocal (k15LaneArgsN N r l)).segment c
        | .post _ _ => segs.postSeg r l) := by
  simp [k15TwoRoundLaunchN, k15TwoRoundProgramN, laneAgentN, r.isLt, l.isLt]

theorem k15TwoRoundLaunchN_next_pre_emit (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) (σ : DistState) (hd : Emission) (tl : List Emission)
    (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgsN N r l)).next
      (k15Body "flag" r.val r.val N 1).start σ = .emitGroup hd tl k) :
    ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.pre r l) σ =
      .emitGroup hd tl fun vs => .round1 r l 7 (k vs)
        (agentProgramLocal_next_readFree (Body.start_readFree (k15BodyN_readFree r.val N 1)) hnext vs)
        ((agentProgramLocal_next_validGroup
          (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 1)) hnext).2.2 vs) := by
  have hbase : ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.pre r l) σ =
      match hn : (agentProgramLocal (k15LaneArgsN N r l)).next
        (k15Body "flag" r.val r.val N 1).start σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup hd tl fun vs => .round1 r l 7 (k vs)
            (agentProgramLocal_next_readFree (Body.start_readFree (k15BodyN_readFree r.val N 1)) hn vs)
            ((agentProgramLocal_next_validGroup
              (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 1)) hn).2.2 vs) := by
    simp [k15TwoRoundLaunchN, k15TwoRoundProgramN, laneAgentN, r.isLt, l.isLt]
  rw [hbase]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

theorem k15TwoRoundLaunchN_next_round1_emit (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) (rem : Nat) (c : Cursor) (hrf : c.ReadFree)
    (hvw : c.ValidWork (laneAgentN r l)) (σ : DistState)
    (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgsN N r l)).next c σ = .emitGroup hd tl k) :
    ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.round1 r l rem c hrf hvw) σ =
      .emitGroup hd tl fun vs =>
        if rem ≤ 1 then .mid r l
        else .round1 r l (rem - 1) (k vs)
          (agentProgramLocal_next_readFree hrf hnext vs)
          ((agentProgramLocal_next_validGroup hvw hnext).2.2 vs) := by
  have hbase : ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next
      (.round1 r l rem c hrf hvw) σ =
      match hn : (agentProgramLocal (k15LaneArgsN N r l)).next c σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup hd tl fun vs =>
            if rem ≤ 1 then .mid r l
            else .round1 r l (rem - 1) (k vs)
              (agentProgramLocal_next_readFree hrf hn vs)
              ((agentProgramLocal_next_validGroup hvw hn).2.2 vs) := by
    simp [k15TwoRoundLaunchN, k15TwoRoundProgramN, laneAgentN, r.isLt, l.isLt]
  rw [hbase]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

theorem k15TwoRoundLaunchN_next_mid_emit (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) (σ : DistState) (hd : Emission) (tl : List Emission)
    (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgsN N r l)).next
      (k15Body "flag" r.val r.val N 2).start σ = .emitGroup hd tl k) :
    ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.mid r l) σ =
      .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
        .round2 r l 7 (k vs)
          (agentProgramLocal_next_readFree (Body.start_readFree (k15BodyN_readFree r.val N 2)) hnext vs)
          ((agentProgramLocal_next_validGroup
            (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 2)) hnext).2.2 vs) := by
  have hbase : ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.mid r l) σ =
      match hn : (agentProgramLocal (k15LaneArgsN N r l)).next
        (k15Body "flag" r.val r.val N 2).start σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
            .round2 r l 7 (k vs)
              (agentProgramLocal_next_readFree (Body.start_readFree (k15BodyN_readFree r.val N 2)) hn vs)
              ((agentProgramLocal_next_validGroup
                (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 2)) hn).2.2 vs) := by
    simp [k15TwoRoundLaunchN, k15TwoRoundProgramN, laneAgentN, r.isLt, l.isLt]
  rw [hbase]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

theorem k15TwoRoundLaunchN_next_round2_emit (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) (rem : Nat) (c : Cursor) (hrf : c.ReadFree)
    (hvw : c.ValidWork (laneAgentN r l)) (σ : DistState)
    (hd : Emission) (tl : List Emission) (k : List (Option MemCell) → Cursor)
    (hnext : (agentProgramLocal (k15LaneArgsN N r l)).next c σ = .emitGroup hd tl k) :
    ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.round2 r l rem c hrf hvw) σ =
      .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
        if rem ≤ 1 then .post r l
        else .round2 r l (rem - 1) (k vs)
          (agentProgramLocal_next_readFree hrf hnext vs)
          ((agentProgramLocal_next_validGroup hvw hnext).2.2 vs) := by
  have hbase : ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next
      (.round2 r l rem c hrf hvw) σ =
      match hn : (agentProgramLocal (k15LaneArgsN N r l)).next c σ with
      | .finish => .finish
      | .emitGroup hd tl k =>
          .emitGroup (qualifyPhaseEmission 1 hd) (tl.map (qualifyPhaseEmission 1)) fun vs =>
            if rem ≤ 1 then .post r l
            else .round2 r l (rem - 1) (k vs)
              (agentProgramLocal_next_readFree hrf hn vs)
              ((agentProgramLocal_next_validGroup hvw hn).2.2 vs) := by
    simp [k15TwoRoundLaunchN, k15TwoRoundProgramN, laneAgentN, r.isLt, l.isLt]
  rw [hbase]
  split
  · rename_i hn; rw [hnext] at hn; cases hn
  · rename_i hd' tl' k' hn
    have heq := hnext.symm.trans hn
    obtain ⟨rfl, rfl, rfl⟩ := Next.emitGroup.inj heq
    rfl

theorem k15TwoRoundLaunchN_next_post (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (r l : Fin N) (σ : DistState) :
    ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next (.post r l) σ = .finish := by
  simp [k15TwoRoundLaunchN, k15TwoRoundProgramN, laneAgentN, r.isLt, l.isLt]

/-- Stepping `seqCallerAndEntryN callerSeg (agentProgramLocal.segment (k15Body ... target).start)`
on `σ` preserves every flag cell, updates `mem` cell-for-cell to `callerSeg.run σ`, leaves other
agents' local views unchanged, and emits the first K15 group (`k15RoundEmN N 0 target r l 0`). -/
private theorem sameLocal_transN {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  exact h1'.trans h2

theorem k15Start_entry_stepN {N : Nat} {r l : Fin N} {target : Nat}
    (ht : target = 1 ∨ target = 2)
    {callerSeg : Segment} {σ mem : DistState}
    (hsound : callerSeg.FootprintSound)
    (hagent : callerSeg.agent = laneAgentN r l)
    (hnoFlag : ∀ σ' (r' : Fin N) k, flagAddrN r' k ∉ callerSeg.writes σ')
    (hrun : (seqCallerAndEntryN callerSeg
      ((agentProgramLocal (k15LaneArgsN N r l)).segment
        (k15Body "flag" r.val r.val N target).start)).run σ = some mem) :
    (∃ σ₁, callerSeg.run σ = some σ₁ ∧ ∀ p, mem.cell p = σ₁.cell p) ∧
    (∀ (r' : Fin N) k, mem.cell (flagAddrN r' k) = σ.cell (flagAddrN r' k)) ∧
    (∀ (r' l' : Fin N), laneAgentN r' l' ≠ laneAgentN r l →
      DistState.SameLocal (laneAgentN r' l') σ mem) ∧
    ∃ k, (agentProgramLocal (k15LaneArgsN N r l)).next
        (k15Body "flag" r.val r.val N target).start σ =
      .emitGroup (k15RoundEmN N 0 target r l ⟨0, by omega⟩) [] k ∧
      ∀ vs, ∃ s₁ n', BlockAgree ∅ s₁ (mem.view (laneAgentN r l)) ∧
        cuts (k15LaneArgsN N r l) (k vs) s₁ n' = some ((k15RoundGroupsN N 0 target r l).drop 1) ∧
        cutsAssignOnly (k15LaneArgsN N r l) (k vs) s₁ n' = some Bool.true := by
  obtain ⟨mem₁, hrun1, hrun2⟩ := Option.bind_eq_some_iff.mp hrun
  have hrf : (k15Body "flag" r.val r.val N target).start.ReadFree :=
    Body.start_readFree (k15BodyN_readFree r.val N target)
  have hcuts1 := k15CutsN_any_state N r l ht (mem₁.view (laneAgentN r l))
  have hcutsσ := k15CutsN_any_state N r l ht (σ.view (laneAgentN r l))
  have hcons : k15RoundGroupsN N 0 target r l =
      (k15RoundEmN N 0 target r l ⟨0, by omega⟩, []) :: (k15RoundGroupsN N 0 target r l).drop 1 := rfl
  rw [hcons] at hcuts1 hcutsσ
  obtain ⟨-, hstep1⟩ := agentProgramLocal_step_of_cutsN hrf (BlockState.AgreeOn.refl _ _) hcuts1.1 hcuts1.2
  obtain ⟨hmemCell2, hloc2, k₁, hnext1, hcont1⟩ := hstep1 mem hrun2
  unfold cuts at hcutsσ
  obtain ⟨prepσ, hprepσ, hcutsσ'⟩ := Option.bind_eq_some_iff.mp hcutsσ.1
  obtain ⟨⟨grpσ, contσ⟩, hnextσ, hcutsσ'⟩ := Option.bind_eq_some_iff.mp hcutsσ'
  obtain ⟨_, hreadσ, hcutsσ'⟩ := Option.bind_eq_some_iff.mp hcutsσ'
  obtain ⟨_, _, hretσ⟩ := Option.bind_eq_some_iff.mp hcutsσ'
  have hrlσ : grpσ.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hreadσ)
  have hgEqσ : (grpσ.head.emission (laneAgentN r l), grpσ.tail.map (·.emission (laneAgentN r l))) =
      (k15RoundEmN N 0 target r l ⟨0, by omega⟩, []) := by
    simpa [k15LaneArgsN] using congrArg List.head? (Option.some.inj hretσ)
  have hnextLocalσ : (agentProgramLocal (k15LaneArgsN N r l)).next
      (k15Body "flag" r.val r.val N target).start σ =
      .emitGroup (k15RoundEmN N 0 target r l ⟨0, by omega⟩) [] (contσ.resume grpσ) := by
    unfold agentProgramLocal; dsimp only
    have hpl : prepareLocal (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N target).start σ =
        some prepσ := hprepσ
    rw [hpl, Option.bind_some, hnextσ]
    simpa [k15LaneArgsN] using congrArg (fun p : Emission × List Emission =>
      Next.emitGroup p.1 p.2 (contσ.resume grpσ)) hgEqσ
  have hcontEq : ∀ vs, (contσ.resume grpσ) vs = k₁ vs := by
    intro vs
    unfold cuts at hcuts1
    obtain ⟨prep1, hprep1, hcuts1'⟩ := Option.bind_eq_some_iff.mp hcuts1.1
    obtain ⟨⟨grp1, cont1⟩, hnext1', hcuts1'⟩ := Option.bind_eq_some_iff.mp hcuts1'
    obtain ⟨_, hread1, _⟩ := Option.bind_eq_some_iff.mp hcuts1'
    have hrl1 : grp1.readLane = none := Option.isNone_iff_eq_none.mp (by simpa [guard] using hread1)
    have hk1Eq : k₁ = cont1.resume grp1 := by
      unfold agentProgramLocal at hnext1; dsimp only at hnext1
      have hpl1 : prepareLocal (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N target).start mem₁ =
          some prep1 := hprep1
      rw [hpl1, Option.bind_some, hnext1'] at hnext1
      exact (Next.emitGroup.inj hnext1).2.2.symm
    have hind := k15Start_cont_indepN N r l ht (σ.view (laneAgentN r l)) (mem₁.view (laneAgentN r l))
    rw [hprepσ, hprep1, Option.bind_some, Option.bind_some, hnextσ, hnext1'] at hind
    simp only [Option.map_some, Option.some.injEq] at hind
    rw [hk1Eq, show contσ.resume grpσ vs = contσ by simp [Cursor.resume, hrlσ],
      show cont1.resume grp1 vs = cont1 by simp [Cursor.resume, hrl1], hind]
  refine ⟨⟨mem₁, hrun1, hmemCell2⟩, fun r' k => ?_, fun r' l' hne => ?_,
    contσ.resume grpσ, hnextLocalσ, fun vs => ?_⟩
  · rw [hmemCell2]
    exact hsound.frame σ mem₁ hrun1 (flagAddrN r' k) (hnoFlag σ r' k)
  · have hloc1 := (hsound.confined σ mem₁ hrun1).2 (laneAgentN r' l')
      (by rw [hagent]; simpa [Agent.within] using hne)
      (by rw [hagent]; simpa [Agent.within] using hne.symm)
    exact sameLocal_transN hloc1 (hloc2 r' l' hne)
  · rw [hcontEq vs]
    exact hcont1 vs

/-! ## 7. Two-round `SoundLaunch` obligations -/

private theorem setView_setViewN {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (b₁ b₂ : BlockState) :
    (σ.setView a b₁).setView a b₂ = σ.setView a b₂ := by
  rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
    DistState.setView_eq_setSubView, setSubView_write ha, setSubView_write ha, setSubView_write ha]
  cases σ with
  | mk nr cell ctx =>
      unfold write; dsimp only; congr 1
      · funext p; by_cases hp : ViewName.Visible a p <;> simp [hp]
      · funext t; by_cases ht : t = a
        · subst ht; simp [Function.update]
        · simp [Function.update, ht]

private theorem agentProgramLocal_segment_reads_emptyN {N : Nat} (r l : Fin N) {c : Cursor}
    (hrf : c.ReadFree) (σ : DistState) :
    ((agentProgramLocal (k15LaneArgsN N r l)).segment c).reads σ = ∅ := by
  have hent : enterDist (k15LaneArgsN N r l) c σ = some σ := by simp [enterDist, hrf.1]
  dsimp only [agentProgramLocal]; rw [hent]
  cases hprep : prepareLocal (k15LaneArgsN N r l) c σ with
  | none => rfl
  | some prep =>
      have hp : c.prepare (k15LaneArgsN N r l) (σ.view (laneAgentN r l)) = some prep := hprep
      have hreads := (Cursor.prepare_readFree hrf hp).1 (σ.view (laneAgentN r l))
      ext p; simp [Segment.ofStmts, k15LaneArgsN, hreads]

private theorem k15Start_entry_writes_emptyN {N : Nat} (r l : Fin N) {target : Nat}
    (ht : target = 1 ∨ target = 2) (σ : DistState) :
    ((agentProgramLocal (k15LaneArgsN N r l)).segment
      (k15Body "flag" r.val r.val N target).start).writes σ = ∅ := by
  have hrf : (k15Body "flag" r.val r.val N target).start.ReadFree :=
    Body.start_readFree (k15BodyN_readFree r.val N target)
  have hcuts := k15CutsN_any_state N r l ht (σ.view (laneAgentN r l))
  have hcons : k15RoundGroupsN N 0 target r l =
      (k15RoundEmN N 0 target r l ⟨0, by omega⟩, []) :: (k15RoundGroupsN N 0 target r l).drop 1 := rfl
  rw [hcons] at hcuts
  ext p
  exact ⟨(agentProgramLocal_step_of_cutsN hrf (BlockState.AgreeOn.refl _ _) hcuts.1 hcuts.2).1 p, False.elim⟩

private theorem seqCallerAndEntryN_footprintSound {s1 s2 : Segment} {c : Cta}
    (hs1 : s1.FootprintSound) (hs2 : s2.FootprintSound)
    (hagent : s2.agent = s1.agent) (hcta : s1.agent.cta? = some c)
    (hreads2 : ∀ σ, s2.reads σ = ∅) (hwrites2 : ∀ σ, s2.writes σ = ∅) :
    (seqCallerAndEntryN s1 s2).FootprintSound where
  frame σ σ' hrun p hp := by
    obtain ⟨σ₁, h1, h2⟩ := Option.bind_eq_some_iff.mp hrun
    exact (hs2.frame σ₁ σ' h2 p (by rw [hwrites2]; simp)).trans (hs1.frame σ σ₁ h1 p hp)
  confined σ σ' hrun := by
    obtain ⟨σ₁, h1, h2⟩ := Option.bind_eq_some_iff.mp hrun
    obtain ⟨⟨b₁, hb₁⟩, hloc₁⟩ := hs1.confined σ σ₁ h1
    obtain ⟨⟨b₂, hb₂⟩, hloc₂⟩ := hs2.confined σ₁ σ' h2
    rw [hagent] at hb₂ hloc₂
    exact ⟨⟨b₂, by dsimp only [seqCallerAndEntryN]; rw [hb₂, hb₁, setView_setViewN hcta]⟩,
      fun a h1a h2a => sameLocal_transN (hloc₁ a h1a h2a) (hloc₂ a h1a h2a)⟩
  reads_determine σ₁ σ₂ hagr hloc := by
    obtain ⟨hr1, hw1, hrun1⟩ := hs1.reads_determine σ₁ σ₂ hagr hloc
    refine ⟨hr1, hw1, fun σ₁' hbind => ?_⟩
    obtain ⟨τ₁, ht1, ht1'⟩ := Option.bind_eq_some_iff.mp hbind
    obtain ⟨τ₂, ht2, hagrτ, hlocτ⟩ := hrun1 τ₁ ht1
    obtain ⟨_, _, hrun2⟩ := hs2.reads_determine τ₁ τ₂
      (fun p hp => by rw [hreads2] at hp; exact False.elim hp)
      (by rw [hagent]; exact hlocτ)
    obtain ⟨σ₂', ht2', _, hloc'⟩ := hrun2 σ₁' ht1'
    refine ⟨σ₂', by simp [seqCallerAndEntryN, ht2, ht2'], ?_,
      by dsimp only [seqCallerAndEntryN]; rw [← hagent]; exact hloc'⟩
    intro p hp
    rw [hs2.frame τ₁ σ₁' ht1' p (by rw [hwrites2]; simp),
        hs2.frame τ₂ σ₂' ht2' p (by rw [hwrites2]; simp)]
    exact hagrτ p hp

private theorem qualifyPhaseEmission_casGroupN (epoch : Nat) {h : Emission} {t : List Emission}
    (hcas : CASGroup h t) :
    CASGroup (qualifyPhaseEmission epoch h) (t.map (qualifyPhaseEmission epoch)) := by
  rcases hcas with rfl | ⟨a, p, expected, next, scope, rOrd, wOrd, rfl, rfl, hr, hw⟩
  · exact .inl rfl
  · exact .inr ⟨a, p, expected, next, scope, rOrd, wOrd, rfl, rfl, hr, hw⟩

theorem k15TwoRoundLaunchN_localNext (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ a, ((k15TwoRoundLaunchN N w segs).program a).NextLocal := by
  intro a pc σ τ _ hlocal
  cases a with
  | rank _ | cta _ | group _ _ => rfl
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => rfl
          | cons p ps =>
              cases p with
              | succ _ => rfl
              | zero =>
                  cases ps with
                  | cons _ _ => rfl
                  | nil =>
                      cases g with
                      | succ _ => rfl
                      | zero =>
                          dsimp only [k15TwoRoundLaunchN, k15TwoRoundProgramN] at hlocal ⊢
                          split
                          · rename_i h
                            simp only [dif_pos h] at hlocal
                            let r : Fin N := ⟨rv, h.1⟩
                            let l : Fin N := ⟨lv, h.2⟩
                            cases pc with
                            | pre _ _ =>
                                dsimp only [seqCallerAndEntryN] at hlocal
                                rw [segs.preAgent r l] at hlocal
                                have hcongr := agentProgramLocal_next_congr_of_readFree
                                  (k15LaneArgsN_byteRangeRespects N r l)
                                  (Body.start_readFree (k15BodyN_readFree r.val N 1)) hlocal
                                dsimp only
                                split
                                · rename_i hn1
                                  split
                                  · rfl
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                · rename_i h1 t1 k1 hn1
                                  split
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                  · rename_i h2 t2 k2 hn2
                                    rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                    obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl
                            | round1 r' l' rem cur hrf hvw =>
                                dsimp only at hlocal ⊢
                                by_cases hrl : r' = r ∧ l' = l
                                · rw [dif_pos hrl, dif_pos hrl]
                                  have hcongr := agentProgramLocal_next_congr_of_readFree
                                    (k15LaneArgsN_byteRangeRespects N r l) hrf hlocal
                                  by_cases hrem : rem ≤ 1 <;> (
                                    simp only [hrem, ↓reduceIte]
                                    split
                                    · rename_i hn1
                                      split
                                      · rfl
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                    · rename_i h1 t1 k1 hn1
                                      split
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                      · rename_i h2 t2 k2 hn2
                                        rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                        obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl)
                                · rw [dif_neg hrl, dif_neg hrl]
                            | mid _ _ =>
                                dsimp only [seqCallerAndEntryN] at hlocal
                                rw [segs.midAgent r l] at hlocal
                                have hcongr := agentProgramLocal_next_congr_of_readFree
                                  (k15LaneArgsN_byteRangeRespects N r l)
                                  (Body.start_readFree (k15BodyN_readFree r.val N 2)) hlocal
                                dsimp only
                                split
                                · rename_i hn1
                                  split
                                  · rfl
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                · rename_i h1 t1 k1 hn1
                                  split
                                  · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                  · rename_i h2 t2 k2 hn2
                                    rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                    obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl
                            | round2 r' l' rem cur hrf hvw =>
                                dsimp only at hlocal ⊢
                                by_cases hrl : r' = r ∧ l' = l
                                · rw [dif_pos hrl, dif_pos hrl]
                                  have hcongr := agentProgramLocal_next_congr_of_readFree
                                    (k15LaneArgsN_byteRangeRespects N r l) hrf hlocal
                                  by_cases hrem : rem ≤ 1 <;> (
                                    simp only [hrem, ↓reduceIte]
                                    split
                                    · rename_i hn1
                                      split
                                      · rfl
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                    · rename_i h1 t1 k1 hn1
                                      split
                                      · rename_i hn2; rw [hcongr] at hn1; rw [hn1] at hn2; cases hn2
                                      · rename_i h2 t2 k2 hn2
                                        rw [hcongr, hn2, Next.emitGroup.injEq] at hn1
                                        obtain ⟨rfl, rfl, rfl⟩ := hn1; rfl)
                                · rw [dif_neg hrl, dif_neg hrl]
                            | post _ _ => rfl
                          · rfl

theorem k15TwoRoundLaunchN_footprints (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ a pc, (((k15TwoRoundLaunchN N w segs).program a).segment pc).FootprintSound := by
  intro a pc
  cases a with
  | rank _ | cta _ | group _ _ => exact emptySeg_footprintSound _
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => exact emptySeg_footprintSound _
          | cons p ps =>
              cases p with
              | succ _ => exact emptySeg_footprintSound _
              | zero =>
                  cases ps with
                  | cons _ _ => exact emptySeg_footprintSound _
                  | nil =>
                      cases g with
                      | succ _ => exact emptySeg_footprintSound _
                      | zero =>
                          dsimp only [k15TwoRoundLaunchN, k15TwoRoundProgramN]
                          split
                          · rename_i h
                            let r : Fin N := ⟨rv, h.1⟩
                            let l : Fin N := ⟨lv, h.2⟩
                            cases pc with
                            | pre _ _ =>
                                exact seqCallerAndEntryN_footprintSound (c := ⟨r.val, [0]⟩)
                                  (segs.preSound r l)
                                  (agentProgramLocal_segment_footprintSound_of_readFree
                                    (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l)
                                    (Body.start_readFree (k15BodyN_readFree r.val N 1)))
                                  (by rw [segs.preAgent r l]; rfl)
                                  (by rw [segs.preAgent r l]; rfl)
                                  (agentProgramLocal_segment_reads_emptyN r l
                                    (Body.start_readFree (k15BodyN_readFree r.val N 1)))
                                  (k15Start_entry_writes_emptyN r l (Or.inl rfl))
                            | round1 _ _ _ cur hrf _ =>
                                exact agentProgramLocal_segment_footprintSound_of_readFree
                                  (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l) hrf
                            | mid _ _ =>
                                exact seqCallerAndEntryN_footprintSound (c := ⟨r.val, [0]⟩)
                                  (segs.midSound r l)
                                  (agentProgramLocal_segment_footprintSound_of_readFree
                                    (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l)
                                    (Body.start_readFree (k15BodyN_readFree r.val N 2)))
                                  (by rw [segs.midAgent r l]; rfl)
                                  (by rw [segs.midAgent r l]; rfl)
                                  (agentProgramLocal_segment_reads_emptyN r l
                                    (Body.start_readFree (k15BodyN_readFree r.val N 2)))
                                  (k15Start_entry_writes_emptyN r l (Or.inr rfl))
                            | round2 _ _ _ cur hrf _ =>
                                exact agentProgramLocal_segment_footprintSound_of_readFree
                                  (c := ⟨r.val, [0]⟩) rfl (k15LaneArgsN_byteRangeRespects N r l) hrf
                            | post _ _ => exact segs.postSound r l
                          · exact emptySeg_footprintSound _

theorem k15TwoRoundLaunchN_pidLength (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ a c, ((k15TwoRoundLaunchN N w segs).start a).isSome → a.cta? = some c →
      c.pid.length = (k15TwoRoundLaunchN N w segs).gridRank c.rank := by
  intro a c hstart hcta
  obtain ⟨r, l, rfl⟩ := k15TwoRoundLaunchN_start_lanes N w segs a hstart
  simp only [Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl

theorem k15TwoRoundLaunchN_groups (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ a pc s h t k, ((k15TwoRoundLaunchN N w segs).program a).next pc s = .emitGroup h t k →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a pc s h t k hnext
  cases a with
  | rank _ | cta _ | group _ _ => cases hnext
  | thread c g lv =>
      cases c with
      | mk rv pid =>
          cases pid with
          | nil => cases hnext
          | cons p ps =>
              cases p with
              | succ _ => cases hnext
              | zero =>
                  cases ps with
                  | cons _ _ => cases hnext
                  | nil =>
                      cases g with
                      | succ _ => cases hnext
                      | zero =>
                          dsimp only [k15TwoRoundLaunchN, k15TwoRoundProgramN] at hnext
                          split at hnext
                          · rename_i hlt
                            let r : Fin N := ⟨rv, hlt.1⟩
                            let l : Fin N := ⟨lv, hlt.2⟩
                            cases pc with
                            | pre _ _ =>
                                dsimp only at hnext
                                split at hnext
                                · cases hnext
                                · rename_i hd tl k' hn; cases hnext
                                  obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                    (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 1)) hn
                                  exact ⟨hcas, hwithin⟩
                            | round1 r' l' rem cur hrf hvw =>
                                dsimp only at hnext
                                by_cases hrl : r' = r ∧ l' = l
                                · rw [dif_pos hrl] at hnext
                                  split at hnext
                                  · cases hnext
                                  · rename_i hd tl k' hn; cases hnext
                                    obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                      (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn
                                    exact ⟨hcas, hwithin⟩
                                · rw [dif_neg hrl] at hnext; cases hnext
                            | mid _ _ =>
                                dsimp only at hnext
                                split at hnext
                                · cases hnext
                                · rename_i hd tl k' hn; cases hnext
                                  obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                    (Body.start_validWork _ (k15BodyN_atomicCasModes r.val N 2)) hn
                                  refine ⟨qualifyPhaseEmission_casGroupN 1 hcas, fun x hx => ?_⟩
                                  rcases List.mem_cons.mp hx with rfl | hx'
                                  · exact hwithin hd (List.mem_cons_self ..)
                                  · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx'
                                    exact hwithin y (List.mem_cons_of_mem _ hy)
                            | round2 r' l' rem cur hrf hvw =>
                                dsimp only at hnext
                                by_cases hrl : r' = r ∧ l' = l
                                · rw [dif_pos hrl] at hnext
                                  split at hnext
                                  · cases hnext
                                  · rename_i hd tl k' hn; cases hnext
                                    obtain ⟨hcas, hwithin, -⟩ := agentProgramLocal_next_validGroup
                                      (by rcases hrl with ⟨rfl, rfl⟩; exact hvw) hn
                                    refine ⟨qualifyPhaseEmission_casGroupN 1 hcas, fun x hx => ?_⟩
                                    rcases List.mem_cons.mp hx with rfl | hx'
                                    · exact hwithin hd (List.mem_cons_self ..)
                                    · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx'
                                      exact hwithin y (List.mem_cons_of_mem _ hy)
                                · rw [dif_neg hrl] at hnext; cases hnext
                            | post _ _ => cases hnext
                          · cases hnext

theorem k15TwoRoundLaunchN_nestedPath (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ s sched f, Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f hrun x hx y hy a px py
  have hx' := k15RunOwnerInv_run (k15TwoRoundLaunchN_start_lanes N w segs) hrun x hx a px
  have hy' := k15RunOwnerInv_run (k15TwoRoundLaunchN_start_lanes N w segs) hrun y hy a py
  left; rw [hx', hy']
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem k15TwoRoundLaunchN_uniqueThreadPath (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ s sched f, Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f hrun x hx y hy c g t ox oy a b px py
  have hx' := k15RunOwnerInv_run (k15TwoRoundLaunchN_start_lanes N w segs) hrun x hx a px
  have hy' := k15RunOwnerInv_run (k15TwoRoundLaunchN_start_lanes N w segs) hrun y hy b py
  exact hx'.symm.trans (ox.trans (oy.symm.trans hy'))

private def k15TwoExpectedN (N : Nat) (r l : Fin N) : List (Emission × List Emission) :=
  k15RoundGroupsN N 0 1 r l ++ k15RoundGroupsN N 1 2 r l

private theorem k15TwoExpectedN_getElem? {N : Nat} (r l : Fin N) (j : Nat) (hj : j < 16) :
    (k15TwoExpectedN N r l)[j]? = some (k15TwoEmN N r l ⟨j, hj⟩, []) := by
  unfold k15TwoExpectedN k15TwoEmN
  by_cases h8 : j < 8
  · rw [List.getElem?_append_left (by simp [k15RoundGroupsN_length]; exact h8)]
    rw [List.getElem?_eq_getElem (by simp [k15RoundGroupsN_length]; exact h8)]
    simp only [h8, ↓reduceDIte]
    congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨j, h8⟩)
  · rw [List.getElem?_append_right (by simp [k15RoundGroupsN_length]; omega)]
    rw [List.getElem?_eq_getElem (by simp [k15RoundGroupsN_length]; omega)]
    simp only [h8, ↓reduceDIte, k15RoundGroupsN_length]
    congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 1 2 r l ⟨j - 8, by omega⟩)

private theorem k15TwoExpectedN_emission {N : Nat} {r l : Fin N}
    {g : Emission × List Emission} (hg : g ∈ k15TwoExpectedN N r l) :
    ∀ x ∈ g.1 :: g.2, x.actor = laneAgentN r l ∧ ¬ ∃ t, x.event = .initiate t := by
  rcases List.mem_append.mp hg with h1 | h2
  · exact k15RoundGroupsN_emission h1
  · exact k15RoundGroupsN_emission h2

private theorem rosterDiscipline_append_disjoint {P} {l : Launch P} {tr1 tr2 : Dist.Trace}
    {c1 c2 : Counter}
    (h1 : RosterDiscipline l tr1) (h2 : RosterDiscipline l tr2)
    (hne : c1 ≠ c2)
    (honly1 : ∀ y ∈ tr1, ∀ c, c.IsBarrier →
      (∀ b, y.2.bump? = some b → b.counter = c → c = c1) ∧
      (∀ cmp n m, y.2 = .wait c cmp n m → c = c1))
    (honly2 : ∀ y ∈ tr2, ∀ c, c.IsBarrier →
      (∀ b, y.2.bump? = some b → b.counter = c → c = c2) ∧
      (∀ cmp n m, y.2 = .wait c cmp n m → c = c2)) :
    RosterDiscipline l (tr1 ++ tr2) := by
  intro pre x post heq c hbar
  by_cases hle : pre.length < tr1.length
  · have htr1 : tr1 = pre ++ x :: (tr1.drop (pre.length + 1)) := by
      have htake : tr1.take pre.length = pre := by
        have h := congrArg (List.take pre.length) heq
        rw [List.take_append_of_le_length (Nat.le_of_lt hle), List.take_left] at h
        exact h
      have hx : tr1[pre.length]? = some x := by
        have h := congrArg (fun xs => xs[pre.length]?) heq
        dsimp only at h
        rw [List.getElem?_append_left hle, List.getElem?_append_right (le_refl _),
          Nat.sub_self, List.getElem?_cons_zero] at h
        exact h
      have hx' : tr1[pre.length] = x := by
        rw [List.getElem?_eq_getElem hle, Option.some.injEq] at hx; exact hx
      conv_lhs => rw [← List.take_append_drop pre.length tr1]
      rw [htake, List.drop_eq_getElem_cons hle, hx']
    exact h1 pre x (tr1.drop (pre.length + 1)) htr1 c hbar
  · have hge : tr1.length ≤ pre.length := Nat.le_of_not_lt hle
    let pre2 := pre.drop tr1.length
    have hpreEq : pre = tr1 ++ pre2 := by
      have htake : pre.take tr1.length = tr1 := by
        have h := congrArg (List.take tr1.length) heq
        rw [List.take_left, List.take_append_of_le_length hge] at h
        exact h.symm
      rw [← htake, List.take_append_drop]
    have htr2 : tr2 = pre2 ++ x :: post := by
      rw [hpreEq, List.append_assoc] at heq
      exact List.append_cancel_left heq
    have hxMem2 : x ∈ tr2 := by rw [htr2]; simp
    have h2' := h2 pre2 x post htr2 c hbar
    have harr0 : ∀ a, c = c2 → Trace.arrivals tr1 a c = 0 := by
      intro a hc2
      unfold Trace.arrivals
      rw [List.countP_eq_zero]
      intro y hy
      simp only [decide_eq_true_eq, not_and]
      intro _ hb
      cases hyb : y.2.bump? with
      | none => simp [hyb] at hb
      | some b =>
          simp only [hyb, Option.map_some, Option.some.injEq] at hb
          have hc1 : c = c1 := (honly1 y hy c hbar).1 b hyb hb
          exact hne (hc1.symm.trans hc2)
    constructor
    · intro b hb hbc
      have hc2 : c = c2 := (honly2 x hxMem2 c hbar).1 b hb hbc
      obtain ⟨members, m, hros, hnd, hinit, hmem, hbeq, hwait⟩ := h2'.1 b hb hbc
      refine ⟨members, m, hros, hnd, hinit, hmem, hbeq, ?_⟩
      have harrEq : Trace.arrivals pre x.1 c = Trace.arrivals pre2 x.1 c := by
        rw [hpreEq]; unfold Trace.arrivals; rw [List.countP_append]
        have hz : Trace.arrivals tr1 x.1 c = 0 := harr0 x.1 hc2
        unfold Trace.arrivals at hz; omega
      rw [harrEq]
      rcases hwait with h0 | ⟨m', hm'⟩
      · exact Or.inl h0
      · exact Or.inr ⟨m', by rw [hpreEq]; exact List.mem_append_right _ hm'⟩
    · intro cmp n m members hw hros
      have hc2 : c = c2 := (honly2 x hxMem2 c hbar).2 cmp n m hw
      have harrEq : Trace.arrivals pre x.1 c = Trace.arrivals pre2 x.1 c := by
        rw [hpreEq]; unfold Trace.arrivals; rw [List.countP_append]
        have hz : Trace.arrivals tr1 x.1 c = 0 := harr0 x.1 hc2
        unfold Trace.arrivals at hz; omega
      rw [harrEq]
      exact h2'.2 cmp n m members hw hros

private theorem k15TwoExpectedN_discipline (N : Nat) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (r l : Fin N) :
    RosterDiscipline (k15TwoRoundLaunchN N w segs)
      (k15GroupEntriesN (k15TwoExpectedN N r l)) := by
  have h1 := k15SingleRound_discipline (l := k15TwoRoundLaunchN N w segs) (epoch := 0) (target := 1)
    (r := r) (la := l) (k15TwoRoundLaunchN_roster N w segs r ⟨0, by omega⟩)
    (by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
  have h2 := k15SingleRound_discipline (l := k15TwoRoundLaunchN N w segs) (epoch := 1) (target := 2)
    (r := r) (la := l) (k15TwoRoundLaunchN_roster N w segs r ⟨1, by omega⟩)
    (by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
  have happ : k15GroupEntriesN (k15TwoExpectedN N r l) =
      k15GroupEntriesN (k15RoundGroupsN N 0 1 r l) ++
      k15GroupEntriesN (k15RoundGroupsN N 1 2 r l) := by
    simp [k15GroupEntriesN, k15TwoExpectedN]
  rw [happ]
  refine rosterDiscipline_append_disjoint (c1 := phaseCounterN r 0) (c2 := phaseCounterN r 1)
    h1 h2 (by simp [phaseCounterN]) ?_ ?_
  · intro y hy c hbar
    simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.mem_cons, List.not_mem_nil, or_false] at hy
    rcases hy with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; simp [Counter.IsBarrier] at hbar)⟩
    · exact ⟨fun b hb hc => (by simp [Event.bump?] at hb; subst hb; exact hc.symm), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; rfl)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; simp [Counter.IsBarrier] at hbar)⟩
    · exact ⟨fun b hb hc => (by simp [Event.bump?] at hb; subst hb; exact hc.symm), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; rfl)⟩
  · intro y hy c hbar
    simp only [k15GroupEntriesN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.append_nil,
      List.mem_cons, List.not_mem_nil, or_false] at hy
    rcases hy with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; simp [Counter.IsBarrier] at hbar)⟩
    · exact ⟨fun b hb hc => (by simp [Event.bump?] at hb; subst hb; exact hc.symm), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; rfl)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; simp [Counter.IsBarrier] at hbar)⟩
    · exact ⟨fun b hb hc => (by simp [Event.bump?] at hb; subst hb; exact hc.symm), fun _ _ _ hw => (by cases hw)⟩
    · exact ⟨fun _ hb _ => (by cases hb), fun _ _ _ hw => (by cases hw; rfl)⟩

private def K15TwoLaneRosterInvN (N : Nat) (r l : Fin N) (c : Config (K15TwoRoundStateN N)) : Prop :=
  ∃ j ≤ 16,
    c.trace.filter (fun y => decide (y.1 = laneAgentN r l)) =
      k15GroupEntriesN ((k15TwoExpectedN N r l).take j) ∧
    match c.pc (laneAgentN r l) with
    | none => j = 16
    | some (.ready (.pre r' l')) => r' = r ∧ l' = l ∧ j = 0
    | some (.ready (.round1 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 1 ≤ j ∧ j ≤ 7 ∧ rem = 8 - j ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) cur s₀ n = some ((k15RoundGroupsN N 0 1 r l).drop j) ∧
          cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
    | some (.ready (.mid r' l')) => r' = r ∧ l' = l ∧ j = 8
    | some (.ready (.round2 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 9 ≤ j ∧ j ≤ 15 ∧ rem = 16 - j ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) cur s₀ n = some ((k15RoundGroupsN N 0 2 r l).drop (j - 8)) ∧
          cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
    | some (.ready (.post r' l')) => r' = r ∧ l' = l ∧ j = 16
    | some (.waiting h t cont) =>
        ∃ hlt : j < 16, h = k15TwoEmN N r l ⟨j, hlt⟩ ∧ t = [] ∧
        ∀ vs : List (Option MemCell), vs.length = 1 →
          match cont vs with
          | .pre _ _ => False
          | .round1 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ j ≤ 6 ∧ rem = 8 - (j + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
                cuts (k15LaneArgsN N r l) cur s₀ n = some ((k15RoundGroupsN N 0 1 r l).drop (j + 1)) ∧
                cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
          | .mid r' l' => r' = r ∧ l' = l ∧ j = 7
          | .round2 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ 8 ≤ j ∧ j ≤ 14 ∧ rem = 16 - (j + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
                cuts (k15LaneArgsN N r l) cur s₀ n =
                  some ((k15RoundGroupsN N 0 2 r l).drop (j + 1 - 8)) ∧
                cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
          | .post r' l' => r' = r ∧ l' = l ∧ j = 15

private def K15TwoRosterInvN (N : Nat) (c : Config (K15TwoRoundStateN N)) : Prop :=
  c.pending = [] ∧
  (∀ x, (c.pc x).isSome → ∃ r l : Fin N, x = laneAgentN r l) ∧
  (∀ y ∈ c.trace, ∃ r l : Fin N, y.1 = laneAgentN r l) ∧
  ∀ r l : Fin N, K15TwoLaneRosterInvN N r l c

private theorem K15TwoLaneRosterInvN.frame {N : Nat} {r l : Fin N}
    {c c' : Config (K15TwoRoundStateN N)}
    (inv : K15TwoLaneRosterInvN N r l c)
    (hpc : c'.pc (laneAgentN r l) = c.pc (laneAgentN r l))
    (htr : c'.trace.filter (fun y => decide (y.1 = laneAgentN r l)) =
      c.trace.filter (fun y => decide (y.1 = laneAgentN r l)))
    (hbg : BlockAgree ∅ (c.mem.view (laneAgentN r l)) (c'.mem.view (laneAgentN r l))) :
    K15TwoLaneRosterInvN N r l c' := by
  obtain ⟨j, hjLe, hjTr, hjPc⟩ := inv
  refine ⟨j, hjLe, htr.trans hjTr, ?_⟩
  rw [hpc]
  revert hjPc
  rcases c.pc (laneAgentN r l) with _ | st' | ⟨h', t', cont'⟩
  · exact id
  · cases st' with
    | pre _ _ => exact id
    | round1 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | mid _ _ => exact id
    | round2 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | post _ _ => exact id
  · intro ⟨hlt, hh, ht, hres⟩
    refine ⟨hlt, hh, ht, fun vs hl => ?_⟩
    have hr := hres vs hl
    revert hr
    cases cont' vs with
    | pre _ _ => exact id
    | round1 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | mid _ _ => exact id
    | round2 _ _ _ _ _ _ =>
        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
    | post _ _ => exact id

private theorem k15TwoRosterInvN_initial (N : Nat) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (σ : DistState) :
    K15TwoRosterInvN N ((k15TwoRoundLaunchN N w segs).initial σ) := by
  refine ⟨rfl,
    fun x hx => k15TwoRoundLaunchN_start_lanes N w segs x (by simpa [Launch.initial] using hx),
    fun y hy => by simp [Launch.initial, Machine.trace] at hy, fun r l => ⟨0, by omega, ?_, ?_⟩⟩
  · simp [Launch.initial, Machine.trace, k15GroupEntriesN]
  · simp [Launch.initial, k15TwoRoundLaunchN_start_lane]

private theorem k15TwoRosterInvN_step {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {c c' : Config (K15TwoRoundStateN N)} {ch : Choice}
    (inv : K15TwoRosterInvN N c) (move : step (k15TwoRoundLaunchN N w segs) c ch c') :
    K15TwoRosterInvN N c' := by
  obtain ⟨pend, live, actors, lanes⟩ := inv
  cases move with
  | @segment a st seg mem atPC code owner _ success =>
      obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
      refine ⟨pend, fun x hx => ?_,
        fun y hy => actors y (by simpa [Machine.trace, Occurrence.event?] using hy), fun r l => ?_⟩
      · by_cases hxa : x = laneAgentN r₀ l₀
        · exact ⟨r₀, l₀, hxa⟩
        · exact live x (by simpa [Function.update_of_ne hxa] using hx)
      by_cases same : laneAgentN r l = laneAgentN r₀ l₀
      · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
        obtain ⟨j, hjLe, hjTr, hpc₀⟩ := lanes r l
        rw [atPC] at hpc₀
        refine ⟨j, hjLe, by simpa [Machine.trace, Occurrence.event?] using hjTr, ?_⟩
        simp only [Function.update_self]
        cases st with
        | pre r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf0⟩; subst r'; subst l'
            rw [code, k15TwoRoundLaunchN_prog] at success
            obtain ⟨-, -, -, k, hnext, hcont⟩ := k15Start_entry_stepN (Or.inl rfl)
              (segs.preSound r l) (segs.preAgent r l) (segs.preNoFlag r l) success
            rw [k15TwoRoundLaunchN_next_pre_emit N w segs r l c.mem _ _ _ hnext]
            dsimp only [Next.cursor]
            refine ⟨by omega, by simp [k15TwoEmN, hf0], rfl, fun vs _ => ?_⟩
            exact ⟨rfl, rfl, by omega, by omega, by simpa [hf0] using hcont vs⟩
        | round1 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroupsN N 0 1 r l).drop j =
                (k15RoundEmN N 0 1 r l ⟨j, by omega⟩, []) ::
                  (k15RoundGroupsN N 0 1 r l).drop (j + 1) := by
              rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
              congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨j, by omega⟩)
            rw [hdrop] at hcut
            obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN hrf agree hcut hassign
            rw [code, k15TwoRoundLaunchN_prog] at success
            obtain ⟨-, -, k, hnext, hcont⟩ := hstep mem success
            rw [k15TwoRoundLaunchN_next_round1_emit N w segs r l rem cur hrf hvw c.mem _ _ _ hnext]
            dsimp only [Next.cursor]
            refine ⟨by omega, by simp [k15TwoEmN, show j < 8 by omega], rfl, fun vs _ => ?_⟩
            by_cases h7 : j = 7
            · have hrem1 : rem ≤ 1 := by omega
              simp only [hrem1, ↓reduceIte]
              exact ⟨trivial, trivial, h7⟩
            · have hremGt : ¬ (rem ≤ 1) := by omega
              simp only [hremGt, ↓reduceIte]
              exact ⟨trivial, trivial, by omega, by omega, hcont vs⟩
        | mid r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf8⟩; subst r'; subst l'
            rw [code, k15TwoRoundLaunchN_prog] at success
            obtain ⟨-, -, -, k, hnext, hcont⟩ := k15Start_entry_stepN (Or.inr rfl)
              (segs.midSound r l) (segs.midAgent r l) (segs.midNoFlag r l) success
            rw [k15TwoRoundLaunchN_next_mid_emit N w segs r l c.mem _ _ _ hnext]
            simp only [List.map_nil, Next.cursor]
            refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
            · simp only [k15TwoEmN, hf8, show ¬ (8 < 8) by omega, ↓reduceDIte]
              exact k15RoundEmN_qualify N 1 2 r l ⟨0, by omega⟩
            · exact ⟨trivial, trivial, by omega, by omega, by omega, by simpa [hf8] using hcont vs⟩
        | round2 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroupsN N 0 2 r l).drop (j - 8) =
                (k15RoundEmN N 0 2 r l ⟨j - 8, by omega⟩, []) ::
                  (k15RoundGroupsN N 0 2 r l).drop (j + 1 - 8) := by
              rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
              have hidxEq : j - 8 + 1 = j + 1 - 8 := by omega
              rw [hidxEq]
              congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 2 r l ⟨j - 8, by omega⟩)
            rw [hdrop] at hcut
            obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN hrf agree hcut hassign
            rw [code, k15TwoRoundLaunchN_prog] at success
            obtain ⟨-, -, k, hnext, hcont⟩ := hstep mem success
            rw [k15TwoRoundLaunchN_next_round2_emit N w segs r l rem cur hrf hvw c.mem _ _ _ hnext]
            simp only [List.map_nil, Next.cursor]
            refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
            · simp only [k15TwoEmN, show ¬ (j < 8) by omega, ↓reduceDIte]
              exact k15RoundEmN_qualify N 1 2 r l ⟨j - 8, by omega⟩
            · by_cases h15 : j = 15
              · have hrem1 : rem ≤ 1 := by omega
                simp only [hrem1, ↓reduceIte]
                exact ⟨trivial, trivial, h15⟩
              · have hremGt : ¬ (rem ≤ 1) := by omega
                simp only [hremGt, ↓reduceIte]
                exact ⟨trivial, trivial, by omega, by omega, by omega, hcont vs⟩
        | post r' l' =>
            rcases hpc₀ with ⟨hr', hl', hf16⟩; subst r'; subst l'
            rw [k15TwoRoundLaunchN_next_post]; simp [Next.cursor, hf16]
      · obtain ⟨-, confined⟩ := (k15TwoRoundLaunchN_footprints N w segs (laneAgentN r₀ l₀) st).confined
          c.mem mem (code ▸ success)
        have hloc := confined (laneAgentN r l)
          (by rw [← code, owner]; simpa [Agent.within] using same)
          (by rw [← code, owner]; simpa [Agent.within] using Ne.symm same)
        exact (lanes r l).frame (by simp [Function.update_of_ne same])
          (by simp [Machine.trace, Occurrence.event?]) (blockAgree_empty_of_sameLocal hloc)
  | @fire a h t cont final values atPC _ events =>
      obtain ⟨r₀, l₀, rfl⟩ := live a (by simp [atPC])
      obtain ⟨j₀, hj₀Le, htr₀, hpc₀⟩ := lanes r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hjLt, rfl, rfl, resumes⟩ := hpc₀
      have hj₀ : (k15TwoExpectedN N r₀ l₀)[j₀]? = some (k15TwoEmN N r₀ l₀ ⟨j₀, hjLt⟩, []) :=
        k15TwoExpectedN_getElem? r₀ l₀ j₀ hjLt
      have expected := k15TwoExpectedN_emission (List.mem_of_getElem? hj₀)
      obtain ⟨hh, hp, agree, hl⟩ := fireGroup_frame events fun x hx t heq => (expected x hx).2 ⟨t, heq⟩
      have trace : final.trace = c.trace ++ [((k15TwoEmN N r₀ l₀ ⟨j₀, hjLt⟩).actor,
          (k15TwoEmN N r₀ l₀ ⟨j₀, hjLt⟩).event)] := by
        simp [Machine.trace, hh, Occurrence.event?]
      have hact : (k15TwoEmN N r₀ l₀ ⟨j₀, hjLt⟩).actor = laneAgentN r₀ l₀ :=
        k15TwoEmN_actor N r₀ l₀ ⟨j₀, hjLt⟩
      refine ⟨hp.trans pend, fun x hx => ?_, fun y hy => ?_, fun r l => ?_⟩
      · by_cases hxa : x = laneAgentN r₀ l₀
        · exact ⟨r₀, l₀, hxa⟩
        · exact live x (by simpa [Function.update_of_ne hxa] using hx)
      · change y ∈ final.trace at hy
        rw [trace, List.mem_append] at hy
        rcases hy with hy | hy
        · exact actors y hy
        · simp only [List.mem_singleton] at hy; subst hy; exact ⟨r₀, l₀, hact⟩
      by_cases same : laneAgentN r l = laneAgentN r₀ l₀
      · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
        refine ⟨j₀ + 1, by omega, ?_, ?_⟩
        · change final.trace.filter _ = _
          rw [trace, List.filter_append, htr₀, List.take_add_one, hj₀]
          simp [k15GroupEntriesN, hact]
        · simp only [Function.update_self]
          have hbg := agree (laneAgentN r l)
          have hr := resumes values (by simpa using hl)
          revert hr
          cases cont values with
          | pre _ _ => exact False.elim
          | round1 _ _ _ _ _ _ =>
              intro ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩
              exact ⟨h1, h2, by omega, by omega, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
          | mid _ _ =>
              intro ⟨h1, h2, h7⟩
              exact ⟨h1, h2, by omega⟩
          | round2 _ _ _ _ _ _ =>
              intro ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩
              exact ⟨h1, h2, by omega, by omega, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
          | post _ _ =>
              intro ⟨h1, h2, h15⟩
              exact ⟨h1, h2, by omega⟩
      · refine (lanes r l).frame (by simp [Function.update_of_ne same]) ?_ (agree _)
        change final.trace.filter _ = _
        have hne : decide ((k15TwoEmN N r₀ l₀ ⟨j₀, hjLt⟩).actor = laneAgentN r l) = Bool.false :=
          decide_eq_false (by rw [hact]; exact Ne.symm same)
        rw [trace, List.filter_append]; simp [hne]
  | @deliver _ _ _ _ _ outstanding _ _ _ _ _ =>
      rw [pend] at outstanding; simp at outstanding

theorem k15TwoRoundLaunchN_rosters (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    ∀ s sched f, Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial s) sched f →
      RosterDiscipline (k15TwoRoundLaunchN N w segs) f.trace := by
  intro s sched f run
  have go : ∀ {c d : Config (K15TwoRoundStateN N)} {cs},
      Run (k15TwoRoundLaunchN N w segs) c cs d → K15TwoRosterInvN N c → K15TwoRosterInvN N d := by
    intro c d cs hr
    induction hr with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k15TwoRosterInvN_step inv first)
  obtain ⟨-, -, actors, lanes⟩ := go run (k15TwoRosterInvN_initial N w segs s)
  refine RosterDiscipline.of_actors fun x => ?_
  by_cases hx : ∃ r l : Fin N, x = laneAgentN r l
  · obtain ⟨r, l, rfl⟩ := hx
    obtain ⟨j, -, htr, -⟩ := lanes r l
    rw [htr]
    refine (k15TwoExpectedN_discipline N w segs r l).of_prefix
      ⟨k15GroupEntriesN ((k15TwoExpectedN N r l).drop j), ?_⟩
    rw [k15GroupEntriesN, k15GroupEntriesN, k15GroupEntriesN,
      ← List.flatMap_append, List.take_append_drop]
  · rw [List.filter_eq_nil_iff.2 fun y hy hyx => hx (by
      obtain ⟨r, l, e⟩ := actors y hy
      exact ⟨r, l, (of_decide_eq_true hyx).symm.trans e⟩)]
    exact RosterDiscipline.of_quiet (by simp)

/-- Unconditional `SoundLaunch` for the symbolic-`N` two-round sequential K15 cursor launch. -/
theorem k15TwoRoundLaunchN_sound_aux (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N) :
    SoundLaunch (k15TwoRoundLaunchN N w segs) where
  localNext := k15TwoRoundLaunchN_localNext N w segs
  footprints := k15TwoRoundLaunchN_footprints N w segs
  pidLength := k15TwoRoundLaunchN_pidLength N w segs
  groups := k15TwoRoundLaunchN_groups N w segs
  nestedPath := k15TwoRoundLaunchN_nestedPath N w segs
  uniqueThreadPath := k15TwoRoundLaunchN_uniqueThreadPath N w segs
  rosters := k15TwoRoundLaunchN_rosters N w segs

/-! ## 7. Public single-cell segment helpers (zero `open private` for public clients) -/

private theorem putCell_sameLocalN (a : Agent) (σ : DistState) (p : Addr) (v : MemCell) :
    DistState.SameLocal a σ (σ.putCell p v) := by
  unfold DistState.SameLocal DistState.view
  cases a <;> rfl

private theorem putCell_sameLocal_congrN (a : Agent) {σ₁ σ₂ : DistState}
    (hloc : DistState.SameLocal a σ₁ σ₂) (p₁ p₂ : Addr) (v₁ v₂ : MemCell) :
    DistState.SameLocal a (σ₁.putCell p₁ v₁) (σ₂.putCell p₂ v₂) := by
  unfold DistState.SameLocal at hloc ⊢
  have heq1 : (σ₁.putCell p₁ v₁).view a = { σ₁.view a with mem := ((σ₁.putCell p₁ v₁).view a).mem } := by
    cases a <;> rfl
  have heq2 : (σ₂.putCell p₂ v₂).view a = { σ₂.view a with mem := ((σ₂.putCell p₂ v₂).view a).mem } := by
    cases a <;> rfl
  rw [heq1, heq2]
  exact congrArg (fun b => { b with mem := ((σ₂.putCell p₂ v₂).view a).mem }) hloc

private theorem putCell_eq_setViewN {N : Nat} (r l : Fin N) (σ : DistState) (p : Addr) (v : MemCell)
    (hvis : ViewName.Visible (laneAgentN r l) p) :
    σ.putCell p v = σ.setView (laneAgentN r l) ((σ.putCell p v).view (laneAgentN r l)) := by
  have hsub : (laneAgentN r l).cta? = some ⟨r.val, [0]⟩ := rfl
  have hEq := (σ.putCell p v).setView_view (laneAgentN r l)
  cases σ with
  | mk nr cell ctx =>
      have hcells : (DistState.putCell ⟨nr, cell, ctx⟩ p v).cell =
          (DistState.setView ⟨nr, cell, ctx⟩ (laneAgentN r l)
            ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgentN r l))).cell := by
        funext q
        by_cases hq : ViewName.Visible (laneAgentN r l) q
        · have h2 : (DistState.setView ⟨nr, cell, ctx⟩ (laneAgentN r l)
              ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgentN r l))).cell q =
              ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgentN r l)).mem
                (ViewName.name (laneAgentN r l) q hq) q.offset := by
            rw [DistState.setView_eq_setSubView]
            exact DistState.cell_write_of_visible _ (laneAgentN r l) _ q hq
          rw [h2, DistState.view_eq_subView, DistState.subView_mem_visible _ hsub q hq]
        · have hne : q ≠ p := fun heq => hq (heq ▸ hvis)
          rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_not_visible _ _ _ _ hq]
          exact DistState.cell_putCell_ne ⟨nr, cell, ctx⟩ hne v
      have hctx : (DistState.putCell ⟨nr, cell, ctx⟩ p v).context =
          (DistState.setView ⟨nr, cell, ctx⟩ (laneAgentN r l)
            ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgentN r l))).context := by
        funext t
        by_cases ht : t = laneAgentN r l
        · subst ht
          have h1 := congrArg (fun d => d.context (laneAgentN r l)) hEq
          simpa [DistState.putCell] using h1.symm
        · rw [DistState.setView_eq_setSubView, DistState.context_setSubView_ne _ ht]; rfl
      cases h1 : DistState.setView ⟨nr, cell, ctx⟩ (laneAgentN r l)
          ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgentN r l)) with
      | mk nr' cell' ctx' =>
          have hnr : nr' = nr := by
            have := congrArg DistState.numRanks h1
            simpa [DistState.setView_eq_setSubView, DistState.setSubView, laneAgentN] using this.symm
          have hcell' : (DistState.putCell ⟨nr, cell, ctx⟩ p v).cell = cell' := by
            simpa [h1] using hcells
          have hctx' : (DistState.putCell ⟨nr, cell, ctx⟩ p v).context = ctx' := by
            simpa [h1] using hctx
          subst hnr
          dsimp only [DistState.putCell] at hcell' hctx' ⊢
          rw [hcell', hctx']

/-- Public `FootprintSound` builder for a constant global-cell write segment on `laneAgentN r l`. -/
def writeConstSegN {N : Nat} (r l : Fin N) (dst : Addr) (v : MemCell) : Segment where
  agent := laneAgentN r l
  reads _ := ∅
  writes _ := {dst}
  run σ := some (σ.putCell dst v)

theorem writeConstSegN_sound {N : Nat} (r l : Fin N) (dst : Addr) (v : MemCell)
    (hglob : ∃ g, dst.space = .global g) :
    (writeConstSegN r l dst v).FootprintSound where
  frame σ σ' hrun p hp := by
    simp only [writeConstSegN, Option.some.injEq] at hrun; subst hrun
    exact DistState.cell_putCell_ne σ (fun heq => hp (by simp [writeConstSegN, heq])) _
  confined σ σ' hrun := by
    simp only [writeConstSegN, Option.some.injEq] at hrun; subst hrun
    obtain ⟨g, hg⟩ := hglob
    have hvis : ViewName.Visible (laneAgentN r l) dst := by
      cases dst with
      | mk sp reg off =>
          dsimp only at hg; subst hg
          exact ViewName.visible_global (laneAgentN r l) g reg off
    exact ⟨⟨_, putCell_eq_setViewN r l σ dst v hvis⟩, fun a _ _ => putCell_sameLocalN a σ _ _⟩
  reads_determine σ₁ σ₂ _ hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [writeConstSegN, Option.some.injEq] at hrun; subst hrun
    refine ⟨σ₂.putCell dst v, rfl, fun p hp => ?_, putCell_sameLocal_congrN (laneAgentN r l) hloc _ _ _ _⟩
    simp only [writeConstSegN, Set.mem_singleton_iff] at hp; subst hp
    rw [DistState.cell_putCell, DistState.cell_putCell]

/-- Public `FootprintSound` builder for a single-cell copy segment (`dst := mem[src]`). -/
def copyCellSegN {N : Nat} (r l : Fin N) (src dst : Addr) : Segment where
  agent := laneAgentN r l
  reads _ := {src}
  writes _ := {dst}
  run σ := some (σ.putCell dst (σ.cell src))

theorem copyCellSegN_sound {N : Nat} (r l : Fin N) (src dst : Addr)
    (hglob : ∃ g, dst.space = .global g) :
    (copyCellSegN r l src dst).FootprintSound where
  frame σ σ' hrun p hp := by
    simp only [copyCellSegN, Option.some.injEq] at hrun; subst hrun
    exact DistState.cell_putCell_ne σ (fun heq => hp (by simp [copyCellSegN, heq])) _
  confined σ σ' hrun := by
    simp only [copyCellSegN, Option.some.injEq] at hrun; subst hrun
    obtain ⟨g, hg⟩ := hglob
    have hvis : ViewName.Visible (laneAgentN r l) dst := by
      cases dst with
      | mk sp reg off =>
          dsimp only at hg; subst hg
          exact ViewName.visible_global (laneAgentN r l) g reg off
    exact ⟨⟨_, putCell_eq_setViewN r l σ dst _ hvis⟩, fun a _ _ => putCell_sameLocalN a σ _ _⟩
  reads_determine σ₁ σ₂ hagr hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [copyCellSegN, Option.some.injEq] at hrun; subst hrun
    refine ⟨σ₂.putCell dst (σ₂.cell src), rfl, fun p hp => ?_,
      putCell_sameLocal_congrN (laneAgentN r l) hloc _ _ _ _⟩
    simp only [copyCellSegN, Set.mem_singleton_iff] at hp; subst hp
    rw [DistState.cell_putCell, DistState.cell_putCell]
    exact hagr src (by simp [copyCellSegN])

/-- Public `FootprintSound` builder for a read-only observation segment (`reads {src}`, `writes ∅`). -/
def readOnlySegN {N : Nat} (r l : Fin N) (src : Addr) : Segment where
  agent := laneAgentN r l
  reads _ := {src}
  writes _ := ∅
  run σ := some σ

theorem readOnlySegN_sound {N : Nat} (r l : Fin N) (src : Addr) :
    (readOnlySegN r l src).FootprintSound where
  frame σ σ' hrun _ _ := by
    simp only [readOnlySegN, Option.some.injEq] at hrun; subst hrun; rfl
  confined σ σ' hrun := by
    simp only [readOnlySegN, Option.some.injEq] at hrun; subst hrun
    exact ⟨⟨σ.view (laneAgentN r l), (DistState.setView_view σ (laneAgentN r l)).symm⟩,
      fun a _ _ => by unfold DistState.SameLocal; rfl⟩
  reads_determine σ₁ σ₂ _ hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [readOnlySegN, Option.some.injEq] at hrun; subst hrun
    exact ⟨σ₂, rfl, fun _ hp => by simp [readOnlySegN] at hp, hloc⟩

end VeriTile.Bench.T06.Proofs.FallbackBarrierN
