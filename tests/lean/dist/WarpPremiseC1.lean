-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:44-142; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py:43-51
-- Licence: MIT
-- Changes: opt-in CUDA warp premise tests (#1137, c1'): refusal controls at both checkedThreadArgs and regionPrograms, default M7 invariance, frontend-lowered store;shfl;load Requirement 3 race negative, frontend-lowered 5-stage Hillis-Steele quoted-body witness + wrong-premise negative, overflowing BitVec 32 witness, and model-level 1024-lane D2 two-level scan witnesses.
import VeriTile.Dist.Frontend.TritonExt.WarpPremise
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Staging.Dist.ProtocolSpec
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit

/-! #1137 (option c1′): opt-in CUDA warp premise tests, refusal controls,
frontend-lowered Requirement 3 negative example, overflowing `BitVec 32`
witness, and model-level 1024-lane (`num_warps = 32`) D2 two-level scan witnesses.

Default M7 lowering (`LaunchArgs.warpPremise = none`) is unchanged. -/

namespace VeriTile.Tests.WarpPremiseC1
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private project from VeriTile.Dist.State
open scoped BigOperators

private def sig : CallSignature := { pointers := [("p", .i32)] }
private def cta : Cta := ⟨0, [0]⟩
private def warpMessage : String :=
  "TritonDist: group-zero projection of 32 or more lanes cannot issue a warp-scoped operation"
private def div32Message : String :=
  "TritonDist: CUDA warp premise requires a lane count divisible by 32"

private def zeroOracle : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun _ _ _ _ => 0

private def baseArgs (a : Agent) (wholeCta : Bool) (threadCount : Nat := 0)
    (wp : Option WarpPremiseOracle := none) : LaunchArgs where
  agent := a
  numRanks := 1
  symmetric := fun _ => Bool.true
  wholeCta := wholeCta
  threadCount := threadCount
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  handoffWords := some ⟨Frontend.RegionHandoff.perCta, Frontend.RegionHandoff.perCta_separated⟩
  warpPremise := wp

/-! ## 1. Default M7 lowering unchanged (`warpPremise = none`) -/

private def laneIdBody (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    lid = laneid()
    st(p + lane, lid)
  }
}

private def shuffleBody (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    s = __shfl_up_sync_i32(0xFFFFFFFF, lane, 1)
    st(p + lane, s)
  }
}

private def signalWarpBody (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    if lane == 0 {
      libshmem_device.putmem_signal_nbi_warp(p, p, 8, p, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    }
  }
}

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
/-- Under default M7 (`warpPremise = none`), `laneid()` has no projection. -/
theorem default_laneid_stops :
    ((laneIdBody "p").start.prepare (baseArgs (.thread cta 0 0) Bool.false 32 none) default).isNone
      = Bool.true := by rfl'

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
/-- Under default M7 (`warpPremise = none`), `__shfl_up_sync_i32` has no projection
even at 2 lanes, and 32 lanes are refused at `Body.checkedThreadArgs`. -/
theorem default_shuffle_stops_and_refused :
    ((shuffleBody "p").start.prepare (baseArgs (.thread cta 0 0) Bool.false 2 none) default).isNone
      = Bool.true ∧
    ((shuffleBody "p").checkedThreadArgs (baseArgs (.cta cta) Bool.true 0 none) 32).map List.length
      = .error warpMessage := ⟨by rfl', by rfl'⟩

/-! ## 2. Refusal controls at BOTH sites (`checkedThreadArgs` and `regionPrograms`) -/

set_option maxRecDepth 8000 in
/-- Site 1 (`Body.checkedThreadArgs`): opt-in `warpPremise` admits 32 and 1024 lanes
for `laneid` and shuffles, while STILL refusing `signalWarp` at 32 lanes and refusing
lane counts not divisible by 32 (3, 31, 33). -/
theorem checkedThreadArgs_controls :
    (((shuffleBody "p").checkedThreadArgs
        (baseArgs (.cta cta) Bool.true 0 (some zeroOracle)) 32).map List.length = .ok 32) ∧
    (((shuffleBody "p").checkedThreadArgs
        (baseArgs (.cta cta) Bool.true 0 (some zeroOracle)) 1024).map List.length = .ok 1024) ∧
    (((signalWarpBody "p").checkedThreadArgs
        (baseArgs (.cta cta) Bool.true 0 (some zeroOracle)) 32).map List.length = .error warpMessage) ∧
    (((shuffleBody "p").checkedThreadArgs
        (baseArgs (.cta cta) Bool.true 0 (some zeroOracle)) 33).map List.length = .error div32Message) ∧
    (((shuffleBody "p").checkedThreadArgs
        (baseArgs (.cta cta) Bool.true 0 (some zeroOracle)) 3).map List.length = .error div32Message) ∧
    (((laneIdBody "p").checkedThreadArgs
        (baseArgs (.cta cta) Bool.true 0 (some zeroOracle)) 31).map List.length = .error div32Message) :=
  ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

set_option maxRecDepth 16000 in
/-- Group index `≠ 0` (`.thread cta 1 0`) remains refused by `Cursor.prepare` even with
`warpPremise := some zeroOracle`. -/
theorem group_nonzero_still_refused :
    ((laneIdBody "p").start.prepare (baseArgs (.thread cta 1 0) Bool.false 32 (some zeroOracle)) default).isNone
      = Bool.true := by rfl'

/-- A14 (`Body.forRoles`) body with a CTA arm and a SIMT region arm issuing `laneid`
and `__shfl_up_sync_i32` (same A14 path as D2). -/
private def a14ShuffleBody (p : RegionName) : Body :=
  with_triton_signature sig in triton {
    st(p, $((0 : Int)))
    with dl.simt_exec_region() as (lane, size) {
      lid = laneid()
      s = __shfl_up_sync_i32(0xFFFFFFFF, tl.cast(lid, tl.int32), 1)
      st(p + lane, s)
    }
  }

/-- A14 body containing `putmem_signal_nbi_warp` (`signalWarp`). -/
private def a14SignalWarpBody (p : RegionName) : Body := triton {
  st(p, $((0 : Nat)))
  with dl.simt_exec_region() as (lane, size) {
    if lane == 0 {
      libshmem_device.putmem_signal_nbi_warp(p, p, 8, p, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    }
  }
}

private def a14Initial : DistState where
  numRanks := 1
  cell _ := .of .nat 0
  context _ := ⟨(default : BlockState).regs, (default : BlockState).undef, (default : BlockState).numPids⟩

private def globalCells : Set Addr := {p | ∃ r, p.space = .global r}

private theorem a14WordsValid :
    Frontend.RegionHandoff.perCta.Valid a14Initial globalCells ∅ where
  toSeparated := Frontend.RegionHandoff.perCta_separated
  fresh := by intro c p hp; rcases hp with rfl | rfl <;> simp [Frontend.RegionHandoff.perCta, globalCells]
  zero := by intro c p hp; rfl

private noncomputable def a14RosterLen (b : Body) (count : Nat)
    (wp : Option WarpPremiseOracle) : Option Nat :=
  (b.regionPrograms (baseArgs (.cta cta) Bool.true 0 wp) count a14Initial globalCells ∅
    Frontend.RegionHandoff.perCta a14WordsValid (fun _ _ _ _ => ⟨rfl, rfl⟩)).map List.length

set_option maxRecDepth 16000 in
set_option maxHeartbeats 6000000 in
/-- Site 2 (`Body.regionPrograms`, A14 path): default `none` refuses 32 lanes with shuffle;
opt-in `some` admits 32 and 1024 lanes (`cta` + `count` lanes), while STILL refusing
`signalWarp` at 32 lanes and refusing non-multiple-of-32 lane count (33). -/
theorem regionPrograms_controls :
    a14RosterLen (a14ShuffleBody "p") 32 none = none ∧
    a14RosterLen (a14ShuffleBody "p") 32 (some zeroOracle) = some 33 ∧
    a14RosterLen (a14ShuffleBody "p") 1024 (some zeroOracle) = some 1025 ∧
    a14RosterLen (a14ShuffleBody "p") 33 (some zeroOracle) = none ∧
    a14RosterLen (a14SignalWarpBody "p") 32 (some zeroOracle) = none :=
  ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-! ## 3. Frontend-lowered Requirement 3 negative: `store; shfl; load` has a DataRace / ¬ DRF -/

/-- Quoted Triton-distributed `Body` implementing `store; shfl_up; load` across
lanes 0 and 1 inside a 32-lane SIMT region. Both lanes execute the actual
`__shfl_up_sync_i32` call under uniform warp control; lane 0 issues `st(p, 7)`
(atomic relaxed) before the shuffle and lane 1 issues `ld_acquire(p, "gpu")`
(plain load under W1) after the shuffle. -/
private def shuffleRaceBody (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    if lane == 0 {
      st(p, $((7 : Int)))
    }
    s = __shfl_up_sync_i32(0xFFFFFFFF, lane, 1)
    if lane == 1 {
      v = ld_acquire(p, "gpu")
    }
  }
}

/-- Reference `WarpPremiseOracle` with `laneId = t % 32` and stride-1 shuffle
values for `inp t = t` (proved to satisfy `CudaShflUpOracleStep` below): lane 1
genuinely receives lane 0's value (`0`) from the shuffle. -/
private def raceShflOracle : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun _ _ t _ => if 1 ≤ t % 32 then Int.ofNat (t - 1) else Int.ofNat t

theorem raceShflOracle_satisfies_shflUp (site step : Nat) :
    CudaShflUpOracleStep 1 site step 1 (fun t => Int.ofNat t) raceShflOracle := by
  intro w hw l hl
  have hw0 : w = 0 := by omega
  subst hw0
  simp only [raceShflOracle, zero_mul, zero_add]
  rw [Nat.mod_eq_of_lt hl]

private def raceAddr : Addr := ⟨.global 0, "p", 0⟩

private def raceInitState : DistState where
  numRanks := 1
  cell _ := .of .int 0
  context _ := ⟨(default : BlockState).regs, (default : BlockState).undef, (default : BlockState).numPids⟩

private def raceCellWrites : CellWrites := Protocol.Examples.writes

private def raceLaneArgs (oracle : WarpPremiseOracle) (t : Nat) : LaunchArgs :=
  baseArgs (.thread cta 0 t) Bool.false 32 (some oracle)

/-- Hand-built 32-lane `Launch Cursor` using the same per-lane `LaunchArgs` as
`Body.checkedThreadArgs` on `shuffleRaceBody "p"` under `warpPremise := some oracle`,
invoking `TritonDist.agentProgram` directly. -/
private noncomputable def raceLaunch (oracle : WarpPremiseOracle) : Launch Cursor where
  program a := match a with
    | .thread _ 0 t => agentProgram (raceLaneArgs oracle t)
    | _ => agentProgram (raceLaneArgs oracle 0)
  start a := match a with
    | .thread c 0 t => if c == cta && t < 32 then some (shuffleRaceBody "p").start else none
    | _ => none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := raceCellWrites

private theorem accessible_viewName_symmAll (a : Agent) (n : RegionName) (i : Nat) :
    AccessibleAt (fun _ => Bool.true) a (ViewName.address a n i) := by
  unfold AccessibleAt
  constructor
  · exact (ViewName.visible_iff_accessible a (ViewName.address a n i)).mp (ViewName.visible_address a n i)
  · cases hsp : (ViewName.address a n i).space <;> simp

private theorem not_inFlight_of_no_initiate {tr : VeriTile.Dist.Trace}
    (hno : ∀ x ∈ tr, ∀ t, x.2 ≠ Event.initiate t) (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hzero : tr.countP (fun x => decide (x.2 = Event.initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp [hno x hx t]
  unfold Transfer.pending at hpos
  simp only [hzero, Nat.zero_sub] at hpos
  omega

private theorem segStep {L : Launch Cursor} {s : Config Cursor} {a : Agent} {args : LaunchArgs}
    {pc : Cursor} {cut : CutResult}
    (hprog : L.program a = agentProgram args)
    (hsymm : L.symm = fun _ => Bool.true)
    (hat : s.pc a = some (.ready pc))
    (hagent : args.agent = a)
    (hcta : a.cta?.isSome = Bool.true)
    (hnum : s.mem.numRanks = args.numRanks)
    (hret : pc.returned = none)
    (hinv : pc.invalid = Bool.false)
    (hprep : pc.prepare args (s.mem.view a) = some cut)
    (hno : ∀ x ∈ s.toMachine.trace, ∀ t, x.2 ≠ .initiate t) :
    step L s (.agent a)
      { s with
        mem := s.mem.setView a cut.evaluated.state
        history := s.history ++ [.segment a (((agentProgram args).segment pc).reads s.mem)
          (((agentProgram args).segment pc).writes s.mem)]
        pc := Function.update s.pc a
          (match cut.next with
           | none => none
           | some (g, rest) =>
             some (.waiting (g.head.emission a) (g.tail.map (·.emission a)) (rest.resume g))) } := by
  have hprepIn : prepareIn args pc s.mem = some cut := by
    simp [prepareIn, hagent, hcta, hnum, hprep]
  have henterD : enterDist args pc s.mem = some s.mem := by
    simp [enterDist, hret]
  have henter : pc.enter (s.mem.view a) = some (s.mem.view a) := by
    simp [Cursor.enter, hinv, hret]
  have hrun : stepStmts cut.evaluated.code (s.mem.view a) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hprep henter
  have hseg : step L s (.agent a)
      { s with
        mem := s.mem.setView a cut.evaluated.state
        history := s.history ++ [.segment a (((L.program a).segment pc).reads s.mem)
          (((L.program a).segment pc).writes s.mem)]
        pc := Function.update s.pc a (((L.program a).next pc s.mem).cursor) } := by
    refine step.segment hat rfl (by simp [hprog, agentProgram, hagent]) ?_ ?_
    · intro p hp
      refine ⟨?_, not_inFlight_of_no_initiate hno p⟩
      rw [hsymm]
      simp only [hprog, agentProgram, hprepIn, henterD, Set.mem_union] at hp
      rcases hp with hr | hw
      · obtain ⟨q, _, rfl⟩ := hr
        rw [hagent]; exact accessible_viewName_symmAll a q.1 q.2
      · obtain ⟨q, _, rfl⟩ := hw
        rw [hagent]; exact accessible_viewName_symmAll a q.1 q.2
    · rw [hprog]
      dsimp only [agentProgram]
      rw [hprepIn, henterD]
      simp only [Bind.bind, Option.bind, hagent, Segment.ofStmts_run_view, hrun, Option.map]
  have hnextEq : (((L.program a).next pc s.mem).cursor) =
      match cut.next with
      | none => none
      | some (g, rest) =>
        some (.waiting (g.head.emission a) (g.tail.map (·.emission a)) (rest.resume g)) := by
    rw [hprog]
    dsimp only [agentProgram]
    rw [hprepIn]
    simp only [Option.bind_some, hagent]
    cases cut.next <;> rfl
  rw [hnextEq, hprog] at hseg
  exact hseg

private def raceStoreEm : Emission :=
  ⟨.thread cta 0 0, .access .store raceAddr (.atomic .gpu .relaxed), .store ⟨.int, 7⟩⟩

private def raceLoadEm : Emission :=
  ⟨.thread cta 0 1, .access .load raceAddr .plain, .noValue⟩

private theorem directHB_stays_in_lane0 (L : Launch Cursor)
    (hroster : ∀ c, L.roster c = none)
    {r0 w0 r1 w1 r2 w2 : Set Addr} {p : Addr} {i j : Nat}
    (h : History)
    (hh : h = [.segment (.thread cta 0 0) r0 w0,
               .issued (.thread cta 0 0) raceStoreEm,
               .segment (.thread cta 0 0) r1 w1,
               .segment (.thread cta 0 1) r2 w2,
               .issued (.thread cta 0 1) raceLoadEm])
    (hi : i < 3) (hdirect : DirectHB L h p i j) : j < 3 := by
  obtain ⟨x, y, hx, hy, _, hcase⟩ := hdirect
  subst hh
  rcases hcase with hpo | hround | hdeliver | hsync | hcount | hm6 | hquiet
  · obtain ⟨a, haX, haY⟩ := hpo
    have hownX : a = .thread cta 0 0 := by
      match i, hi, hx with
      | 0, _, hx => cases hx; simp [Occurrence.program?] at haX; exact haX.symm
      | 1, _, hx => cases hx; simp [Occurrence.program?] at haX; exact haX.symm
      | 2, _, hx => cases hx; simp [Occurrence.program?] at haX; exact haX.symm
    by_contra hge
    have hlen : j < 5 := by
      by_contra h5
      have h5' : 5 ≤ j := Nat.le_of_not_lt h5
      rw [List.getElem?_eq_none (by simpa using h5')] at hy
      cases hy
    have hj : j = 3 ∨ j = 4 := by omega
    rcases hj with rfl | rfl
    · cases hy; simp [Occurrence.program?] at haY; rw [hownX] at haY; exact absurd haY (by decide)
    · cases hy; simp [Occurrence.program?] at haY; rw [hownX] at haY; exact absurd haY (by decide)
  · obtain ⟨c, _, _, _, _, _, _, _, hr, _⟩ := hround
    rw [hroster c] at hr; cases hr
  · obtain ⟨_, _, hinit, _⟩ := hdeliver
    match i, hi, hx with
    | 0, _, hx => cases hx; simp [Occurrence.event?] at hinit
    | 1, _, hx => cases hx; simp [Occurrence.event?, raceStoreEm] at hinit
    | 2, _, hx => cases hx; simp [Occurrence.event?] at hinit
  · obtain ⟨a, b, _, _, haEv, _, _, _, hsyncEdge⟩ := hsync
    match i, hi, hx with
    | 0, _, hx => cases hx; simp [Occurrence.event?] at haEv
    | 1, _, hx =>
      cases hx; simp [Occurrence.event?, raceStoreEm] at haEv
      subst haEv
      obtain ⟨c, m, m', hrel, _, hpairs⟩ := hsyncEdge
      simp [Event.releaseOf?] at hrel
      obtain ⟨_, rfl, rfl⟩ := hrel
      cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hpairs
    | 2, _, hx => cases hx; simp [Occurrence.event?] at haEv
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcount
    match i, hi, hx with
    | 0, _, hx => cases hx; simp [Occurrence.event?] at hsrc
    | 1, _, hx =>
      cases hx; simp [Occurrence.event?, raceStoreEm] at hsrc
      obtain ⟨_, rfl⟩ := hsrc
      simp [Event.bump?] at hbump
    | 2, _, hx => cases hx; simp [Occurrence.event?] at hsrc
  · obtain ⟨_, _, _, hd⟩ := hm6.delivered
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;> simp at hd
  · obtain ⟨_, _, _, hd⟩ := hquiet.delivered
    have : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases this with rfl | rfl | rfl <;> simp at hd

private theorem race_hb_stays_in_lane0 (L : Launch Cursor)
    (hroster : ∀ c, L.roster c = none)
    {r0 w0 r1 w1 r2 w2 : Set Addr} {p : Addr} {i j : Nat}
    (h : History)
    (hh : h = [.segment (.thread cta 0 0) r0 w0,
               .issued (.thread cta 0 0) raceStoreEm,
               .segment (.thread cta 0 0) r1 w1,
               .segment (.thread cta 0 1) r2 w2,
               .issued (.thread cta 0 1) raceLoadEm])
    (hi : i < 3) (hb : HB L h p i j) : j < 3 := by
  induction hb with
  | single hdirect => exact directHB_stays_in_lane0 L hroster h hh hi hdirect
  | tail _ hdirect ih => exact directHB_stays_in_lane0 L hroster h hh ih hdirect

private def opPureBool : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .negInf | .programId _ | .numPrograms _ | .ref _ _ _ | .arange _
  | .ptrBase _ | .makeBlockPtr _ _ _ _ _ _ => Bool.true
  | .broadcast e _ | .full _ e | .withPrecision _ _ e | .castFloat _ _ e
  | .castNatToInt e | .castIntToNat e | .castRealToInt8 e | .boolNot e
  | .natToReal e | .intToReal e => opPureBool e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b | .floorDiv _ _ a b
  | .mod _ _ a b | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b
  | .ge _ _ a b | .ne _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .ptrAdd _ a b | .ptrSub _ a b => opPureBool a && opPureBool b
  | .where c a b | .ite c a b => opPureBool c && opPureBool a && opPureBool b
  | _ => Bool.false

private theorem opReads_empty_of_pure :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
      opPureBool e = Bool.true → ∀ s, opReads e s = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _ | _, _, .negInf, _, _
  | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _ | _, _, .ref _ _ _, _, _
  | _, _, .arange _, _, _ | _, _, .ptrBase _, _, _ | _, _, .makeBlockPtr _ _ _ _ _ _, _, _ => by
    simp only [opReads]
  | _, _, .broadcast x _, h, s | _, _, .full _ x, h, s | _, _, .withPrecision _ _ x, h, s
  | _, _, .castFloat _ _ x, h, s | _, _, .castNatToInt x, h, s | _, _, .castIntToNat x, h, s
  | _, _, .castRealToInt8 x, h, s | _, _, .boolNot x, h, s | _, _, .natToReal x, h, s
  | _, _, .intToReal x, h, s => by
    simp only [opReads]; exact opReads_empty_of_pure x h s
  | _, _, .add _ _ a b, h, s | _, _, .sub _ _ a b, h, s | _, _, .mul _ _ a b, h, s
  | _, _, .div _ _ a b, h, s | _, _, .floorDiv _ _ a b, h, s | _, _, .mod _ _ a b, h, s
  | _, _, .lt _ _ a b, h, s | _, _, .le _ _ a b, h, s | _, _, .eq _ _ a b, h, s
  | _, _, .gt _ _ a b, h, s | _, _, .ge _ _ a b, h, s | _, _, .ne _ _ a b, h, s
  | _, _, .boolAnd _ a b, h, s | _, _, .boolOr _ a b, h, s
  | _, _, .ptrAdd _ a b, h, s | _, _, .ptrSub _ a b, h, s => by
    have ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
    simp only [opReads, opReads_empty_of_pure a ha s, opReads_empty_of_pure b hb s, Set.union_empty]
  | _, _, .where c a b, h, s | _, _, .ite c a b, h, s => by
    have ⟨hca, hb⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, ha⟩ := Bool.and_eq_true_iff.mp hca
    simp only [opReads, opReads_empty_of_pure c hc s, opReads_empty_of_pure a ha s,
      opReads_empty_of_pure b hb s, Set.union_empty]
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
  | _, _, .sigmoid _, h, _ | _, _, .sqrt _, h, _ | _, _, .rsqrt _, h, _
  | _, _, .libdeviceRsqrt _, h, _ | _, _, .tanh _, h, _ | _, _, .sin _, h, _ | _, _, .cos _, h, _
  | _, _, .tan _, h, _ | _, _, .atan _, h, _ | _, _, .cosh _, h, _ | _, _, .sinh _, h, _
  | _, _, .erf _, h, _ | _, _, .minPosInf _, h, _ | _, _, .max2 _ _ _, h, _
  | _, _, .maximumFloat _ _ _ _, h, _ | _, _, .minimumFloat _ _ _ _, h, _
  | _, _, .pow _ _ _, h, _ | _, _, .libdevicePowi _ _ _, h, _
  | _, _, .reduceMin _ _ _, h, _ | _, _, .reduceMax _ _ _, h, _
  | _, _, .reduceMaxNat _ _ _, h, _ | _, _, .reduceMaxInt _ _ _, h, _
  | _, _, .reduceSum _ _ _, h, _ | _, _, .reduceSumBool _ _ _, h, _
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
  | _, _, .advanceBlockPtrDyn _ _, h, _ | _, _, .load _ _ _ _, h, _ => by
    cases h

private def stmtPureBool : Stmt → Bool
  | .assign _ _ _ e => opPureBool e
  | _ => Bool.false

private def stmtsPureBool : List Stmt → Bool
  | [] => Bool.true
  | st :: rest => stmtPureBool st && stmtsPureBool rest

private theorem stmtsPure_preserves_meta (code : List Stmt) (h : stmtsPureBool code = Bool.true) :
    ∀ s s', stepStmts code s = some s' →
      s'.pids = s.pids ∧ s'.undef = s.undef ∧ s'.numPids = s.numPids := by
  induction code with
  | nil => intro s s' hs; simp only [stepStmts] at hs; cases hs; exact ⟨rfl, rfl, rfl⟩
  | cons st rest ih =>
    have ⟨hst, hrest⟩ := Bool.and_eq_true_iff.mp h
    intro s s' hs
    cases st with
    | assign d sh r e =>
      simp only [stepStmts] at hs
      cases hstep : stepStmt (.assign d sh r e) s with
      | none => simp [hstep] at hs
      | some m =>
        simp only [hstep] at hs
        simp only [stepStmt] at hstep
        cases hev : evalOp e s with
        | none => simp [hev] at hstep
        | some v =>
          simp [hev] at hstep
          subst hstep
          have h1 := ih hrest _ s' hs
          simpa [BlockState.setReg] using h1
    | _ => simp [stmtPureBool] at hst

private theorem stmtsFoot_reads_empty_of_pure (code : List Stmt) (h : stmtsPureBool code = Bool.true) :
    ∀ s, (stmtsFoot code s).1 = ∅ := by
  induction code with
  | nil => intro s; simp [stmtsFoot]
  | cons st rest ih =>
    have ⟨hst, hrest⟩ := Bool.and_eq_true_iff.mp h
    intro s
    cases st with
    | assign d sh r e =>
      simp only [stmtsFoot, stmtFoot, opReads_empty_of_pure e hst s]
      cases hstep : stepStmt (.assign d sh r e) s with
      | none => simp [Foot.seq]
      | some s' => simp [Foot.seq, ih hrest s']
    | _ => simp [stmtPureBool] at hst

set_option maxRecDepth 24000 in
set_option maxHeartbeats 8000000 in
/-- Frontend-lowered Requirement 3 negative example (#1137 c1′, #7438503808 item 2):
under `warpPremise := some raceShflOracle` (which satisfies `CudaShflUpOracleStep`),
running the actual compiled `shuffleRaceBody "p"` through `agentProgram` at 32 lanes
executes lane 0's `st(p, 7)`, lane 0's lowered `__shfl_up_sync_i32` (emitting ZERO
events and finishing), lane 1's lowered `__shfl_up_sync_i32` (emitting ZERO events),
and lane 1's `ld_acquire(p, "gpu")`. The resulting 5-step `Run` exhibits a `DataRace`
between lane 0's store and lane 1's plain load, proving `¬ DRF` on the lowered body. -/
theorem frontend_lowered_shuffle_no_memory_ordering :
    (∃ sched final, Run (raceLaunch raceShflOracle) ((raceLaunch raceShflOracle).initial raceInitState)
        sched final ∧ DataRace (raceLaunch raceShflOracle) final.history) ∧
    ¬ DRF (raceLaunch raceShflOracle) raceInitState := by
  let L := raceLaunch raceShflOracle
  let a0 : Agent := .thread cta 0 0
  let a1 : Agent := .thread cta 0 1
  let args0 := raceLaneArgs raceShflOracle 0
  let args1 := raceLaneArgs raceShflOracle 1
  have hbr0 : args0.ByteRangeRespects ∅ :=
    LaunchArgs.byteRangeRespects_of_static args0 (fun _ _ _ => none) (fun _ => rfl) ∅
  have hbr1 : args1.ByteRangeRespects ∅ :=
    LaunchArgs.byteRangeRespects_of_static args1 (fun _ _ _ => none) (fun _ => rfl) ∅
  -- Cut 1 for lane 0: prepares to the store emission `raceStoreEm`
  have hprep0_1_some :
      ((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).isSome = Bool.true := by rfl'
  obtain ⟨cut0_1, hcut0_1⟩ := Option.isSome_iff_exists.mp hprep0_1_some
  have hnext0_1_some :
      (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind (·.next)).isSome
        = Bool.true := by rfl'
  rw [hcut0_1, Option.bind_some] at hnext0_1_some
  obtain ⟨⟨grp0, rest0⟩, hnext0_1⟩ := Option.isSome_iff_exists.mp hnext0_1_some
  have hgrp0_head : grp0.head.emission a0 = raceStoreEm := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind (·.next)).map
        (fun x => x.1.head.emission a0) = some raceStoreEm := by rfl'
    simpa [hcut0_1, hnext0_1] using h
  have hgrp0_tail : grp0.tail = [] := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind (·.next)).map
        (fun x => x.1.tail) = some [] := by rfl'
    simpa [hcut0_1, hnext0_1] using h
  -- Cut 2 for lane 0 (evaluated on `cut0_1.evaluated.state`): executes lowered shuffle, `next = none`
  let pc0_2 := rest0.resume grp0 [none]
  have hpc0_2_ret : pc0_2.returned = none := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind (·.next)).map
        (fun x => (x.2.resume x.1 [none]).returned) = some none := by rfl'
    simpa [hcut0_1, hnext0_1, pc0_2] using h
  have hpc0_2_inv : pc0_2.invalid = Bool.false := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind (·.next)).map
        (fun x => (x.2.resume x.1 [none]).invalid) = some Bool.false := by rfl'
    simpa [hcut0_1, hnext0_1, pc0_2] using h
  have hprep0_2_base_some : (pc0_2.prepare args0 cut0_1.evaluated.state).isSome = Bool.true := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind fun c =>
        c.next.bind fun x => (x.2.resume x.1 [none]).prepare args0 c.evaluated.state).isSome
        = Bool.true := by rfl'
    simpa [hcut0_1, hnext0_1, pc0_2] using h
  obtain ⟨cut0_2_base, hcut0_2_base⟩ := Option.isSome_iff_exists.mp hprep0_2_base_some
  have hcut0_2_base_next : cut0_2_base.next = none := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind fun c =>
        c.next.bind fun x => (x.2.resume x.1 [none]).prepare args0 c.evaluated.state).map
        (fun c2 => c2.next.isNone) = some Bool.true := by rfl'
    have h' : cut0_2_base.next.isNone = Bool.true := by
      simpa [hcut0_1, hnext0_1, pc0_2, hcut0_2_base] using h
    exact Option.isNone_iff_eq_none.mp h'
  have hcut0_2_base_pure : stmtsPureBool cut0_2_base.evaluated.code = Bool.true := by
    have h : (((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).bind fun c =>
        c.next.bind fun x => (x.2.resume x.1 [none]).prepare args0 c.evaluated.state).map
        (fun c2 => stmtsPureBool c2.evaluated.code) = some Bool.true := by rfl'
    simpa [hcut0_1, hnext0_1, pc0_2, hcut0_2_base] using h
  -- Cut 1 for lane 1 (evaluated on `raceInitState.view a1`): executes lowered shuffle, emits `raceLoadEm`
  have hprep1_1_base_some :
      ((shuffleRaceBody "p").start.prepare args1 (raceInitState.view a1)).isSome = Bool.true := by rfl'
  obtain ⟨cut1_1_base, hcut1_1_base⟩ := Option.isSome_iff_exists.mp hprep1_1_base_some
  have hnext1_1_some :
      (((shuffleRaceBody "p").start.prepare args1 (raceInitState.view a1)).bind (·.next)).isSome
        = Bool.true := by rfl'
  rw [hcut1_1_base, Option.bind_some] at hnext1_1_some
  obtain ⟨⟨grp1, rest1⟩, hnext1_1⟩ := Option.isSome_iff_exists.mp hnext1_1_some
  have hgrp1_head : grp1.head.emission a1 = raceLoadEm := by
    have h : (((shuffleRaceBody "p").start.prepare args1 (raceInitState.view a1)).bind (·.next)).map
        (fun x => x.1.head.emission a1) = some raceLoadEm := by rfl'
    simpa [hcut1_1_base, hnext1_1] using h
  have hgrp1_tail : grp1.tail = [] := by
    have h : (((shuffleRaceBody "p").start.prepare args1 (raceInitState.view a1)).bind (·.next)).map
        (fun x => x.1.tail) = some [] := by rfl'
    simpa [hcut1_1_base, hnext1_1] using h
  have hcut1_1_base_pure : stmtsPureBool cut1_1_base.evaluated.code = Bool.true := by
    have h : ((shuffleRaceBody "p").start.prepare args1 (raceInitState.view a1)).map
        (fun c => stmtsPureBool c.evaluated.code) = some Bool.true := by rfl'
    simpa [hcut1_1_base] using h
  -- Step 1: lane 0 runs Cut 1 segment
  let s0 := L.initial raceInitState
  have hstep1 := segStep (L := L) (s := s0) (a := a0) (args := args0)
    (pc := (shuffleRaceBody "p").start) (cut := cut0_1)
    rfl rfl (by simp [s0, L, Launch.initial, raceLaunch, a0]) rfl rfl rfl rfl rfl hcut0_1
    (by simp [s0, L, Launch.initial, Machine.trace])
  simp only [hnext0_1, hgrp0_head, hgrp0_tail, List.map_nil] at hstep1
  set s1 : Config Cursor := { s0 with
    mem := raceInitState.setView a0 cut0_1.evaluated.state
    history := s0.history ++ [Occurrence.segment a0 (((agentProgram args0).segment (shuffleRaceBody "p").start).reads raceInitState)
      (((agentProgram args0).segment (shuffleRaceBody "p").start).writes raceInitState)]
    pc := Function.update s0.pc a0 (some (.waiting raceStoreEm [] (rest0.resume grp0))) }
  -- Step 2: lane 0 fires `raceStoreEm`
  have hfg2 : FireGroup L a0 s1.toMachine [raceStoreEm]
      { mem := raceCellWrites.put s1.mem raceAddr ⟨.int, 7⟩
        history := s1.history ++ [.issued a0 raceStoreEm]
        pending := [] } [none] := by
    refine FireGroup.cons ?_ ?_ ?_ (Fire.store a0 raceAddr (.atomic .gpu .relaxed) ⟨.int, 7⟩) (FireGroup.nil _)
    · intro k p m hacc
      simp [raceStoreEm, Event.accesses] at hacc
      obtain ⟨_, rfl, _⟩ := hacc
      simp [AccessibleAt, Accessible, raceAddr, L, raceLaunch]
    · intro k p m _; exact not_inFlight_of_no_initiate (by
        intro x hx t
        simp [s1, s0, L, Launch.initial, Machine.trace, Occurrence.event?] at hx) p
    · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> simp [s1, s0, L, Launch.initial] at hold
  have hstep2 : step L s1 (.agent a0)
      { mem := raceCellWrites.put s1.mem raceAddr ⟨.int, 7⟩
        history := s1.history ++ [.issued a0 raceStoreEm]
        pending := []
        pc := Function.update s1.pc a0 (some (.ready pc0_2)) } :=
    step.fire (k := rest0.resume grp0) (by simp [s1])
      (by intro x hx; simp at hx; subst hx; simp [raceStoreEm, a0, Agent.within]) hfg2
  set s2 : Config Cursor :=
    { mem := raceCellWrites.put s1.mem raceAddr ⟨.int, 7⟩
      history := s1.history ++ [.issued a0 raceStoreEm]
      pending := []
      pc := Function.update s1.pc a0 (some (.ready pc0_2)) }
  -- Frame lane 0 Cut 2 from `cut0_1.evaluated.state` to `s2.mem.view a0`
  have hs1_sub : s1.mem.subView a0 =
      { cut0_1.evaluated.state with
        pids := DistState.programIds cta.pid
        undef := (raceInitState.context a0).undef
        numPids := (raceInitState.context a0).numPids } := by
    simpa [s1, DistState.setView] using
      DistState.subView_setSubView raceInitState (a := a0) (c := cta) rfl cut0_1.evaluated.state
  have hcut0_1_pure : stmtsPureBool cut0_1.evaluated.code = Bool.true := by
    have h : ((shuffleRaceBody "p").start.prepare args0 (raceInitState.view a0)).map
        (fun c => stmtsPureBool c.evaluated.code) = some Bool.true := by rfl'
    simpa [hcut0_1] using h
  have hcut0_1_meta :
      cut0_1.evaluated.state.pids = DistState.programIds cta.pid ∧
      cut0_1.evaluated.state.undef = (raceInitState.context a0).undef ∧
      cut0_1.evaluated.state.numPids = (raceInitState.context a0).numPids := by
    have hrun0 := Cursor.prepare_code_runs hcut0_1 rfl
    simpa [DistState.view, DistState.subView, a0, project] using
      stmtsPure_preserves_meta cut0_1.evaluated.code hcut0_1_pure _ _ hrun0
  have hagree0_2 : BlockAgree ∅ cut0_1.evaluated.state (s2.mem.view a0) := by
    have hview2 : (s2.mem.view a0).regs = (s1.mem.subView a0).regs ∧
        (s2.mem.view a0).pids = (s1.mem.subView a0).pids ∧
        (s2.mem.view a0).undef = (s1.mem.subView a0).undef ∧
        (s2.mem.view a0).numPids = (s1.mem.subView a0).numPids := by
      simp [s2, raceCellWrites, Protocol.Examples.writes, DistState.putCell, DistState.view,
        DistState.subView, a0]
      exact ⟨rfl, rfl, rfl, rfl⟩
    refine ⟨fun _ _ h => False.elim h, ?_, ?_, ?_, ?_⟩
    · rw [hview2.1, hs1_sub]
    · rw [hview2.2.1, hs1_sub]; exact hcut0_1_meta.1
    · rw [hview2.2.2.1, hs1_sub]; exact hcut0_1_meta.2.1
    · rw [hview2.2.2.2, hs1_sub]; exact hcut0_1_meta.2.2
  have henter0_2 : pc0_2.enter cut0_1.evaluated.state = some cut0_1.evaluated.state := by
    simp [Cursor.enter, hpc0_2_inv, hpc0_2_ret]
  obtain ⟨cut0_2, hcut0_2, hcut0_2_next_eq, _, _⟩ :=
    Cursor.prepare_frame hbr0 hcut0_2_base henter0_2 hagree0_2
      (by rw [stmtsFoot_reads_empty_of_pure _ hcut0_2_base_pure])
  have hcut0_2_next : cut0_2.next = none := hcut0_2_next_eq.trans hcut0_2_base_next
  -- Step 3: lane 0 runs Cut 2 segment (lowered `__shfl_up_sync_i32`, emits ZERO events, finishes)
  have hs2_numRanks : s2.mem.numRanks = 1 := rfl
  have hstep3 := segStep (L := L) (s := s2) (a := a0) (args := args0)
    (pc := pc0_2) (cut := cut0_2)
    rfl rfl (by simp [s2]) rfl rfl hs2_numRanks
    hpc0_2_ret hpc0_2_inv hcut0_2
    (by intro x hx t
        simp [s2, s1, s0, L, Launch.initial, Machine.trace, Occurrence.event?, raceStoreEm] at hx
        rcases hx with ⟨rfl, rfl⟩
        simp)
  simp only [hcut0_2_next] at hstep3
  set s3 : Config Cursor :=
    { s2 with
      mem := s2.mem.setView a0 cut0_2.evaluated.state
      history := s2.history ++ [Occurrence.segment a0 (((agentProgram args0).segment pc0_2).reads s2.mem)
        (((agentProgram args0).segment pc0_2).writes s2.mem)]
      pc := Function.update s2.pc a0 none }
  -- Frame lane 1 Cut 1 from `raceInitState.view a1` to `s3.mem.view a1`
  have ha1ne0 : a1 ≠ a0 := by decide
  have hs3_ctx1 : s3.mem.context a1 = raceInitState.context a1 := by
    have hc3 : (s2.mem.setSubView a0 cut0_2.evaluated.state).context a1 = s2.mem.context a1 :=
      DistState.context_setSubView_ne s2.mem ha1ne0 cut0_2.evaluated.state
    have hc2 : s2.mem.context a1 = s1.mem.context a1 := rfl
    have hc1 : (raceInitState.setSubView a0 cut0_1.evaluated.state).context a1 = raceInitState.context a1 :=
      DistState.context_setSubView_ne raceInitState ha1ne0 cut0_1.evaluated.state
    exact hc3.trans (hc2.trans hc1)
  have hagree1_1 : BlockAgree ∅ (raceInitState.view a1) (s3.mem.view a1) := by
    refine ⟨fun _ _ h => False.elim h, ?_, ?_, ?_, ?_⟩
    · simp only [DistState.view, DistState.subView, a1, Agent.cta?, project]
      exact congrArg AgentContext.regs hs3_ctx1.symm
    · rfl
    · simp only [DistState.view, DistState.subView, a1, Agent.cta?, project]
      exact congrArg AgentContext.undef hs3_ctx1.symm
    · simp only [DistState.view, DistState.subView, a1, Agent.cta?, project]
      exact congrArg AgentContext.numPids hs3_ctx1.symm
  obtain ⟨cut1_1, hcut1_1, hcut1_1_next_eq, _, _⟩ :=
    Cursor.prepare_frame hbr1 hcut1_1_base rfl hagree1_1
      (by rw [stmtsFoot_reads_empty_of_pure _ hcut1_1_base_pure])
  have hcut1_1_next : cut1_1.next = some (grp1, rest1) := hcut1_1_next_eq.trans hnext1_1
  -- Step 4: lane 1 runs Cut 1 segment (lowered `__shfl_up_sync_i32`, emits ZERO events, prepares `raceLoadEm`)
  have hs3_numRanks : s3.mem.numRanks = 1 := rfl
  have hstep4 := segStep (L := L) (s := s3) (a := a1) (args := args1)
    (pc := (shuffleRaceBody "p").start) (cut := cut1_1)
    rfl rfl (by simp [s3, s2, s1, s0, L, Launch.initial, raceLaunch, a1, ha1ne0])
    rfl rfl hs3_numRanks
    rfl rfl hcut1_1
    (by intro x hx t
        simp [s3, s2, s1, s0, L, Launch.initial, Machine.trace, Occurrence.event?, raceStoreEm] at hx
        rcases hx with ⟨rfl, rfl⟩
        simp)
  simp only [hcut1_1_next, hgrp1_head, hgrp1_tail, List.map_nil] at hstep4
  set s4 : Config Cursor :=
    { s3 with
      mem := s3.mem.setView a1 cut1_1.evaluated.state
      history := s3.history ++ [Occurrence.segment a1 (((agentProgram args1).segment (shuffleRaceBody "p").start).reads s3.mem)
        (((agentProgram args1).segment (shuffleRaceBody "p").start).writes s3.mem)]
      pc := Function.update s3.pc a1 (some (.waiting raceLoadEm [] (rest1.resume grp1))) }
  -- Step 5: lane 1 fires `raceLoadEm` (plain load)
  have hfg5 : FireGroup L a1 s4.toMachine [raceLoadEm]
      { mem := s4.mem
        history := s4.history ++ [.issued a1 raceLoadEm]
        pending := [] } [some (s4.mem.cell raceAddr)] := by
    refine FireGroup.cons ?_ ?_ ?_ (Fire.load a1 raceAddr .plain) (FireGroup.nil _)
    · intro k p m hacc
      simp [raceLoadEm, Event.accesses] at hacc
      obtain ⟨_, rfl, _⟩ := hacc
      simp [AccessibleAt, Accessible, raceAddr, L, raceLaunch]
    · intro k p m _
      exact not_inFlight_of_no_initiate
        (by intro x hx t
            simp [s4, s3, s2, s1, s0, L, Launch.initial, Machine.trace, Occurrence.event?, raceStoreEm] at hx
            rcases hx with ⟨rfl, rfl⟩
            simp) p
    · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> simp [s4, s3, s2] at hold
  have hstep5 : step L s4 (.agent a1)
      { mem := s4.mem
        history := s4.history ++ [.issued a1 raceLoadEm]
        pending := []
        pc := Function.update s4.pc a1 (some (.ready (rest1.resume grp1 [some (s4.mem.cell raceAddr)]))) } :=
    step.fire (k := rest1.resume grp1) (by simp [s4])
      (by intro x hx; simp at hx; subst hx; simp [raceLoadEm, a1, Agent.within]) hfg5
  set s5 : Config Cursor :=
    { mem := s4.mem
      history := s4.history ++ [.issued a1 raceLoadEm]
      pending := []
      pc := Function.update s4.pc a1 (some (.ready (rest1.resume grp1 [some (s4.mem.cell raceAddr)]))) }
  have hrun : Run L s0 [.agent a0, .agent a0, .agent a0, .agent a1, .agent a1] s5 :=
    .cons hstep1 (.cons hstep2 (.cons hstep3 (.cons hstep4 (.cons hstep5 (.nil _)))))
  have hhist : s5.history =
      [.segment a0 (((agentProgram args0).segment (shuffleRaceBody "p").start).reads raceInitState)
         (((agentProgram args0).segment (shuffleRaceBody "p").start).writes raceInitState),
       .issued a0 raceStoreEm,
       .segment a0 (((agentProgram args0).segment pc0_2).reads s2.mem)
         (((agentProgram args0).segment pc0_2).writes s2.mem),
       .segment a1 (((agentProgram args1).segment (shuffleRaceBody "p").start).reads s3.mem)
         (((agentProgram args1).segment (shuffleRaceBody "p").start).writes s3.mem),
       .issued a1 raceLoadEm] := by
    simp [s5, s4, s3, s2, s1, s0, L, Launch.initial]
  have hrace : DataRace L s5.history := by
    refine ⟨1, 4, .issued a0 raceStoreEm, .issued a1 raceLoadEm, raceAddr,
      .store, .load, .atomic .gpu .relaxed, .plain, by decide, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [hhist]
    · simp [hhist]
    · simp [Occurrence.access, raceStoreEm, Event.accesses]
    · simp [Occurrence.access, raceLoadEm, Event.accesses]
    · exact Or.inl rfl
    · simp [Mode.AtomicFor]
    · intro hhb
      have hlt3 := race_hb_stays_in_lane0 L (fun _ => rfl) s5.history hhist (by decide) hhb
      omega
  exact ⟨⟨_, s5, hrun, hrace⟩, fun hdrf => hdrf _ s5 hrun hrace⟩

/-! ## 4. Frontend-lowered `laneid` + 5-stage Hillis-Steele witness + wrong-premise negative -/

/-- Quoted Triton-distributed `Body` calling `laneid()` and all five
`__shfl_up_sync_i32` Hillis-Steele stages (strides 1, 2, 4, 8, 16) inside a
32-lane SIMT region, then storing the inclusive prefix result at `p + lid`. -/
private def frontendScanBody (p : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    lid = laneid()
    value = tl.cast(lid + 1, tl.int32)
    v1 = __shfl_up_sync_i32(0xFFFFFFFF, value, 1)
    value = tl.where(lid >= 1, value + v1, value)
    v2 = __shfl_up_sync_i32(0xFFFFFFFF, value, 2)
    value = tl.where(lid >= 2, value + v2, value)
    v4 = __shfl_up_sync_i32(0xFFFFFFFF, value, 4)
    value = tl.where(lid >= 4, value + v4, value)
    v8 = __shfl_up_sync_i32(0xFFFFFFFF, value, 8)
    value = tl.where(lid >= 8, value + v8, value)
    v16 = __shfl_up_sync_i32(0xFFFFFFFF, value, 16)
    value = tl.where(lid >= 16, value + v16, value)
    st(p + lid, value)
  }
}

/-- Exact `WarpPremiseOracle` for `frontendScanBody` on a 32-lane warp with input
`value(l) = l + 1`: at step `s ∈ {1..5}` (stride `2^(s-1)`), returns the exact
Hillis-Steele neighbor value before step `s`. -/
private def scanStepValue (s l : Nat) : Int :=
  match s with
  | 0 => Int.ofNat (l + 1)
  | s' + 1 =>
    let d := 2 ^ s'
    if d ≤ l then scanStepValue s' l + scanStepValue s' (l - d)
    else scanStepValue s' l

private def frontendExactOracle : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun _ _ t step =>
    let l := t % 32
    let s := step - 1
    let d := 2 ^ s
    if d ≤ l then scanStepValue s (l - d) else scanStepValue s l

private noncomputable def frontendScanStore (oracle : WarpPremiseOracle) (lane : Nat) :
    Option (Event × Option MemCell) := do
  let roster ← (frontendScanBody "p").threadArgs
    (baseArgs (.cta cta) Bool.true 0 (some oracle)) 32
  let a ← roster[lane]?
  let cut ← (frontendScanBody "p").start.prepare a default
  let (grp, _) ← cut.next
  return (grp.head.event, grp.head.store)

set_option maxRecDepth 24000 in
set_option maxHeartbeats 8000000 in
/-- Under `frontendExactOracle`, the frontend-lowered `laneid()` + `warp_prefix_sum_kernel`
body lowers all 6 warp calls with zero events and stores the exact inclusive prefix
sums `1, 3, 6, ..., 528` (e.g., lanes 0, 1, 2, 31). -/
theorem frontend_scan_optIn_witness :
    frontendScanStore frontendExactOracle 0 =
      some (.access .store ⟨.global 0, "p", 0⟩ (.atomic .gpu .relaxed), some ⟨.int, 1⟩) ∧
    frontendScanStore frontendExactOracle 1 =
      some (.access .store ⟨.global 0, "p", 1⟩ (.atomic .gpu .relaxed), some ⟨.int, 3⟩) ∧
    frontendScanStore frontendExactOracle 2 =
      some (.access .store ⟨.global 0, "p", 2⟩ (.atomic .gpu .relaxed), some ⟨.int, 6⟩) ∧
    frontendScanStore frontendExactOracle 31 =
      some (.access .store ⟨.global 0, "p", 31⟩ (.atomic .gpu .relaxed), some ⟨.int, 528⟩) :=
  ⟨by rfl', by rfl', by rfl', by rfl'⟩

set_option maxRecDepth 24000 in
set_option maxHeartbeats 8000000 in
/-- Wrong-premise negative example on the SAME frontend-lowered `Body`: with
`zeroOracle` (which returns `0` on every shuffle instead of lane 0's value `1`),
lowering still succeeds, but lane 1 stores `2 ≠ 3` (breaking the inclusive-prefix
conclusion). -/
theorem frontend_scan_wrong_premise_breaks :
    frontendScanStore zeroOracle 1 =
      some (.access .store ⟨.global 0, "p", 1⟩ (.atomic .gpu .relaxed), some ⟨.int, 2⟩) := by
  rfl'

/-! ## 5. Overflowing `BitVec 32` witness (#7438503808 item 4) -/

/-- All 32 lanes carry `2^31` (`0x80000000#32`). Under `BitVec 32` addition,
the exact 32-lane inclusive prefix wraps around: lane 0 = `0x80000000#32`,
lane 1 = `0#32`, lane 2 = `0x80000000#32`, and lane 31 = `0#32`. -/
theorem overflowing_bitvec32_witness :
    ∃ out : WarpVec (BitVec 32),
      LoopRun (min ((32 : Int) * 2) 32)
        (warpStep (exactShflUp (α := BitVec 32)) allActive) 1
        (fun _ => BitVec.ofNat 32 (2 ^ 31)) out ∧
      out ⟨0, by decide⟩ = BitVec.ofNat 32 (2 ^ 31) ∧
      out ⟨1, by decide⟩ = 0#32 ∧
      out ⟨2, by decide⟩ = BitVec.ofNat 32 (2 ^ 31) ∧
      out ⟨31, by decide⟩ = 0#32 := by
  obtain ⟨out, hrun⟩ := warp_loopRun_exists ((32 : Int) * 2)
    (exactShflUp (α := BitVec 32)) allActive (fun _ => BitVec.ofNat 32 (2 ^ 31))
  have hpref := warp_loopRun_inclusivePrefix 32 (le_refl 32)
    (exactShflUp (α := BitVec 32)) allActive
    (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ => BitVec.ofNat 32 (2 ^ 31)) out hrun
  refine ⟨out, hrun, ?_, ?_, ?_, ?_⟩
  · rw [hpref ⟨0, by decide⟩ (by decide)]; decide
  · rw [hpref ⟨1, by decide⟩ (by decide)]; decide
  · rw [hpref ⟨2, by decide⟩ (by decide)]; decide
  · rw [hpref ⟨31, by decide⟩ (by decide)]; decide

/-! ## 6. Model-level 1024-lane (`num_warps = 32`) D2 two-level scan witnesses -/

private theorem sum_range_succ_int (n : Nat) :
    2 * ∑ m ∈ Finset.range n, ((m : Int) + 1) = (n : Int) * ((n : Int) + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, mul_add, ih]
    push_cast
    ring

/-- Non-vacuous model-level 1024-lane (`num_warps = 32`) D2 exclusive-offset
witness over `D2ScanRun`/`D2ScanIter` at `nsplits = 1050` (2 iterations: iteration 0
covers elements `0..1023`, iteration 1 covers `1024..1049`) with `split m = (m : Int) + 1`. -/
theorem d2_1024_exclusive_witness :
    ∃ pFinal resFinal : Nat → Int,
      D2ScanRun 1050 32 Bool.true (fun m => (m : Int) + 1)
        (fun _ _ => exactShflUp) (fun _ _ => allActive)
        (fun _ => exactShflUp) (fun _ => allActive)
        (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv
          (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv 1050 32) 32) pFinal resFinal ∧
      resFinal 0 = 0 ∧
      resFinal 32 = 528 ∧
      resFinal 1024 = 524800 ∧
      resFinal 1049 = 550725 := by
  obtain ⟨pFinal, resFinal, hrun⟩ := d2_scan_run_exists 1050 32 Bool.true
    (fun m => (m : Int) + 1)
    (fun _ _ => exactShflUp) (fun _ _ => allActive)
    (fun _ => exactShflUp) (fun _ => allActive)
    (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv
      (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv 1050 32) 32)
  have hPrem : D2ScanPremises (α := Int) 1050 32
      (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv
        (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv 1050 32) 32)
      (fun _ _ => exactShflUp) (fun _ _ => allActive)
      (fun _ => exactShflUp) (fun _ => allActive) := {
    geometry := ⟨by decide, by decide⟩
    warpsBound := le_refl 32
    phase1Uniform := fun _ _ _ _ _ _ _ => rfl
    phase1ShflUp := fun _ _ _ _ _ _ _ _ => rfl
    phase2Uniform := fun _ _ _ _ _ => rfl
    phase2ShflUp := fun _ _ _ _ _ _ => rfl
  }
  have hcorr := d2_scan_1024_exclusive_correct 1050 (fun m => (m : Int) + 1)
    (fun _ _ => exactShflUp) (fun _ _ => allActive)
    (fun _ => exactShflUp) (fun _ => allActive)
    hPrem pFinal resFinal hrun
  refine ⟨pFinal, resFinal, hrun, ?_, ?_, ?_, ?_⟩
  · rw [hcorr 0 (by decide)]; dsimp only; have h := sum_range_succ_int 0; omega
  · rw [hcorr 32 (by decide)]; dsimp only; have h := sum_range_succ_int 32; omega
  · rw [hcorr 1024 (by decide)]; dsimp only; have h := sum_range_succ_int 1024; omega
  · rw [hcorr 1049 (by decide)]; dsimp only; have h := sum_range_succ_int 1049; omega

/-- Concrete `MAJOR_ALIGN = 8` model-level single-step witness (`k = 2`) for
`d2_majorAlign_shflSync_correct`, plus a wrong-`shfl_sync` negative example. -/
theorem d2_majorAlign_shflSync_witness :
    let cur : WarpVec Int := fun l => Int.ofNat (l.val + 1) * 3
    let next := majorAlignShflStep 8 exactShflSync (fun _ _ => Bool.true) ⟨2, by decide⟩ cur
    next ⟨2, by decide⟩ = 16 ∧
    next ⟨3, by decide⟩ = 19 ∧
    next ⟨1, by decide⟩ = 6 ∧
    (majorAlignShflStep 8 (fun _ _ _ => 0) (fun _ _ => Bool.true) ⟨2, by decide⟩ cur) ⟨2, by decide⟩
      = 17 := by
  refine ⟨by decide, by decide, by decide, by decide⟩

/-- Pins the lower-lane retention half of `CudaShflUpPremise` (A16 clause 2):
under `CudaShflUpPremise 32 oracle`, at stride `i = 1`, lane `0` (`0 < 1`)
receives its own value `cur 0 = 1`. Mutating `CudaShflUpPremise` to wrap around
for `l < i` (review mutation M4) makes this theorem fail. -/
theorem shflUp_lower_lane_keeps_own_value
    (oracle : Nat → WarpVec Int → Fin 32 → Int)
    (hPrem : CudaShflUpPremise 32 oracle) :
    oracle 1 (fun l => (l.val : Int) + 1) ⟨0, by decide⟩ = 1 := by
  rw [hPrem 1 (by decide) (fun l => (l.val : Int) + 1) ⟨0, by decide⟩]
  decide

/-- Negative counterpart to `shflUp_lower_lane_keeps_own_value`: a wrap-around
shuffle oracle returns lane 31's value (`32 ≠ 1`) at lane 0 for stride 1 and
therefore violates `CudaShflUpPremise 32`. -/
theorem shflUp_wrapAround_violates_premise :
    ¬ CudaShflUpPremise (α := Int) 32
        (fun i cur l => cur ⟨(l.val + 32 - i % 32) % 32, Nat.mod_lt _ (by decide)⟩) := by
  intro hPrem
  have h0 := shflUp_lower_lane_keeps_own_value _ hPrem
  norm_num at h0

#axiomsClean default_laneid_stops
#axiomsClean default_shuffle_stops_and_refused
#axiomsClean checkedThreadArgs_controls
#axiomsClean group_nonzero_still_refused
#axiomsClean regionPrograms_controls
#axiomsClean raceShflOracle_satisfies_shflUp
#axiomsClean frontend_lowered_shuffle_no_memory_ordering
#axiomsClean frontend_scan_optIn_witness
#axiomsClean frontend_scan_wrong_premise_breaks
#axiomsClean overflowing_bitvec32_witness
#axiomsClean d2_1024_exclusive_witness
#axiomsClean d2_majorAlign_shflSync_witness
#axiomsClean warp_loopRun_inclusivePrefix
#axiomsClean d2_scan_majorAlign1_correct
#axiomsClean d2_scan_1024_exclusive_correct
#axiomsClean d2_majorAlign_shflSync_correct
#axiomsClean shflUp_lower_lane_keeps_own_value
#axiomsClean shflUp_wrapAround_violates_premise

end VeriTile.Tests.WarpPremiseC1
