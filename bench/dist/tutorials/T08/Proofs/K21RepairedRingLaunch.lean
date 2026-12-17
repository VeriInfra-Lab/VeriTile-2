import bench.dist.tutorials.T08.K21RepairedRing
import bench.dist.GuardedFootprint
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-!
# Tutorial 08: Launch & `SoundLaunch` for Our Own Newly Written Single-CTA Fused Ring, Not the Upstream Form (#1859)

Builds the single 36-actor `Dist.Launch` (`repairedRingLaunch`) for **our own newly written
single-CTA fused ring, not the upstream form** (`bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`,
not part of pinned `Triton-distributed@7908e4ea`), sitting **beside** the unchanged signed
T08 model rows (`179–185`, `RingHandoffLaunch.lean` / `RingHandoff.lean`):

- **32 repaired K19 post-GEMM producer CTAs (`prod r s q`):** store each rank/segment/column
  BF16 element directly into the flat `"in"` buffer (`flatInAddr r s q`), execute GPU
  `acq_rel` counter increment on `cntAddr r s`, and the second arriver (`old = 1`) sets
  `inFlagAddr r s := 1` with GPU `release`.
- **4 single-CTA fused ring consumer CTAs (`ring r`):** execute the verbatim compiled
  `K21RepairedRing.compiledRingBody` (`ring_reduce_scatter_fused_kernel`) directly via
  `agentProgramLocal (ringArgs r)` across all 15 `Cursor.prepare` cuts (`RingStage`),
  including both CTA-local `__syncthreads()` phase barriers on `.phase (ringCta r) 0`
  with single-CTA rosters `some [ring r]`, all 3 NBI `putmem_signal_nbi_block` transfers
  (`flatRingTransfer r h`), and all 3 compiled K21 BF16 reduction cuts (`k21InPlaceStmts`
  and `k21OutStmts`) on flat `"in"`/`"red"`/`"out"` buffers.
- **Reach:** `reach := .ownRank` (zero ML1 `.atomic .sys` sites, zero `CountingEdge`s,
  zero trust assumptions).

This module defines the launch and proves unconditional `SoundLaunch` (including full
two-round `RosterDiscipline` for the CTA-local `__syncthreads()` phase barriers).
All-schedule invariants, `DRF`, `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`,
`Completes`, `ImplementsAll`, S7 `gemmReduceScatter`, and load-bearing must-fail
negative controls live in `K21RepairedRingInv.lean` and `K21RepairedRingProofs.lean`.
-/

namespace VeriTile.Bench.T08.K21RepairedRingLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open VeriTile.Bench.Dist.GuardedFootprint
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram

noncomputable section

/-! ## Flat-buffer address injectivity, disjointness, and frame predicate -/

theorem flatInAddr_inj {r1 s1 r2 s2 : Fin 4} {q1 q2 : Bool}
    (h : flatInAddr r1 s1 q1 = flatInAddr r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> cases q1 <;> cases q2 <;>
    simp [flatInAddr, colOff] at h ⊢

theorem flatRedAddr_inj {r1 s1 r2 s2 : Fin 4} {q1 q2 : Bool}
    (h : flatRedAddr r1 s1 q1 = flatRedAddr r2 s2 q2) : r1 = r2 ∧ s1 = s2 ∧ q1 = q2 := by
  fin_cases r1 <;> fin_cases r2 <;> fin_cases s1 <;> fin_cases s2 <;> cases q1 <;> cases q2 <;>
    simp [flatRedAddr, colOff] at h ⊢

theorem flatInAddr_ne_flatRedAddr (r1 s1 r2 s2 : Fin 4) (q1 q2 : Bool) :
    flatInAddr r1 s1 q1 ≠ flatRedAddr r2 s2 q2 := by
  intro h; exact (by decide : ("in" : RegionName) ≠ "red") (congrArg Addr.region h)

theorem flatInAddr_ne_outAddr (r1 s1 r2 : Fin 4) (q1 q2 : Bool) :
    flatInAddr r1 s1 q1 ≠ outAddr r2 q2 := by
  intro h; exact (by decide : ("in" : RegionName) ≠ outReg) (congrArg Addr.region h)

theorem flatInAddr_ne_cntAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    flatInAddr r1 s1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact (by decide : ("in" : RegionName) ≠ "cnt") (congrArg Addr.region h)

theorem flatInAddr_ne_inFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    flatInAddr r1 s1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact (by decide : ("in" : RegionName) ≠ "in_flag") (congrArg Addr.region h)

theorem flatInAddr_ne_redFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    flatInAddr r1 s1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : ("in" : RegionName) ≠ "red_flag") (congrArg Addr.region h)

theorem flatRedAddr_ne_outAddr (r1 s1 r2 : Fin 4) (q1 q2 : Bool) :
    flatRedAddr r1 s1 q1 ≠ outAddr r2 q2 := by
  intro h; exact (by decide : ("red" : RegionName) ≠ outReg) (congrArg Addr.region h)

theorem flatRedAddr_ne_cntAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    flatRedAddr r1 s1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact (by decide : ("red" : RegionName) ≠ "cnt") (congrArg Addr.region h)

theorem flatRedAddr_ne_inFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    flatRedAddr r1 s1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact (by decide : ("red" : RegionName) ≠ "in_flag") (congrArg Addr.region h)

theorem flatRedAddr_ne_redFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    flatRedAddr r1 s1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : ("red" : RegionName) ≠ "red_flag") (congrArg Addr.region h)

theorem flatRingTransfer_inj {r1 r2 : Fin 4} {h1 h2 : Fin 3}
    (heq : flatRingTransfer r1 h1 = flatRingTransfer r2 h2) : r1 = r2 ∧ h1 = h2 := by
  have hdst := congrArg Transfer.dst heq
  simp only [flatRingTransfer, List.cons.injEq] at hdst
  obtain ⟨hr, hs, _⟩ := flatRedAddr_inj hdst.1
  have hrEq : r1 = r2 := by rw [← fromRank_toRank r1, ← fromRank_toRank r2, hr]
  subst hrEq
  have hst := congrArg (stageOf r1) hs
  rw [stageOf_segOf, stageOf_segOf] at hst
  exact ⟨rfl, Fin.ext (by simpa using congrArg Fin.val hst)⟩

/-- Every physical cell that can be written during `repairedRingLaunch w vals`. -/
def WrittenByRepairedRing (p : Addr) : Prop :=
  (∃ r s q, p = flatInAddr r s q) ∨
  (∃ r s q, p = flatRedAddr r s q) ∨
  (∃ r q, p = outAddr r q) ∨
  (∃ r s, p = cntAddr r s) ∨
  (∃ r s, p = inFlagAddr r s) ∨
  (∃ r s, p = redFlagAddr r s)

theorem viewAddr_prod_flatIn (r s : Fin 4) (q : Bool) (i : Nat) :
    ViewName.address (prod r s q) "in" i = ⟨.global r.val, "in", i⟩ := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem viewAddr_ring_in (r : Fin 4) (i : Nat) :
    ViewName.address (ring r) "in" i = ⟨.global r.val, "in", i⟩ := by
  fin_cases r <;> rfl

theorem viewAddr_ring_red (r : Fin 4) (i : Nat) :
    ViewName.address (ring r) "red" i = ⟨.global r.val, "red", i⟩ := by
  fin_cases r <;> rfl

theorem viewAddr_ring_out (r : Fin 4) (i : Nat) :
    ViewName.address (ring r) "out" i = ⟨.global r.val, "out", i⟩ := by
  fin_cases r <;> rfl

/-! ## Program counter, producer program, and compiled ring consumer program -/

/-- Program counter across all 36 actors in `repairedRingLaunch`. -/
inductive RPC where
  | prodStore
  | prodSet
  | prodStop
  | ring (st : RingStage)
  deriving DecidableEq

/-- Failing empty segment owned by `a` (for unreachable PCs). -/
def failSeg (a : Agent) : Segment where
  agent := a
  run _ := none
  reads _ := ∅
  writes _ := ∅

/-- Producer single-cell BF16 store into the flat `"in"` buffer (`flatInAddr r s q`). -/
def flatProdStoreSeg (r s : Fin 4) (q : Bool) (v : ℝ) : Segment :=
  Segment.ofStmts (prod r s q)
    [.store .bf16 [] (.region (.cast ("in" : RegionName)) (.constNat (2 * s.val + colOff q))) (.constFloat .bf16 v) .none]

theorem flatProdStoreSeg_footprintSound (r s : Fin 4) (q : Bool) (v : ℝ) :
    (flatProdStoreSeg r s q v).FootprintSound :=
  Segment.ofStmts_footprintSound (prodCta r s q) _

theorem flatProdStoreSeg_run (r s : Fin 4) (q : Bool) (v : ℝ) (σ : DistState) :
    ∃ σ', (flatProdStoreSeg r s q v).run σ = some σ' ∧
      (flatProdStoreSeg r s q v).reads σ = ∅ ∧
      (flatProdStoreSeg r s q v).writes σ = {flatInAddr r s q} ∧
      σ'.cell (flatInAddr r s q) = .of .bf16 (some v) ∧
      (∀ p, p ≠ flatInAddr r s q → σ'.cell p = σ.cell p) ∧
      (∀ a', a' ≠ prod r s q → DistState.SameLocal a' σ σ') := by
  let off : Nat := 2 * s.val + colOff q
  let st : Stmt := .store .bf16 [] (.region (.cast ("in" : RegionName)) (.constNat off)) (.constFloat .bf16 v) .none
  let s0 := σ.view (prod r s q)
  let s1 := s0.writeMemTyped .bf16 "in" off (some v)
  have hcf : evalOp (.constFloat FloatDType.bf16 v) s0 =
      some (Tile.scalar (dtype := .bf16) (some v)) := by
    rw [evalOp]; rfl
  have hst : stepStmt st s0 = some s1 := by
    dsimp only [st]
    unfold stepStmt
    simp only [Bind.bind, Option.bind]
    erw [hcf]
    simp only [evalOp_constNat, TileShape.allIndices, List.foldl]
    rfl
  have hrunStmts : stepStmts [st] s0 = some s1 :=
    (stepStmts.cons_some hst).trans stepStmts.nil
  have hfoot : stmtsFoot [st] s0 = (∅, {(⟨"in"⟩, off)}) := by
    simp only [stmtsFoot, hst, Foot.seq, Set.union_empty]
    dsimp only [st]
    apply Prod.ext
    · simp [stmtFoot, memReads, opReads, maskReads]; rw [opReads.eq_def]
    · ext ⟨reg, o⟩
      simp only [stmtFoot, accessCells, evalOp_constNat, Option.some.injEq, exists_eq_left',
        Set.mem_setOf_eq, MaskOpt.Active, Set.mem_singleton_iff, Prod.mk.injEq]
      constructor
      · rintro ⟨⟨⟩, _, rfl, rfl⟩; exact ⟨rfl, rfl⟩
      · rintro ⟨rfl, rfl⟩; exact ⟨(), trivial, rfl, rfl⟩
  let σ' := σ.setView (prod r s q) s1
  have hrun : (flatProdStoreSeg r s q v).run σ = some σ' := by
    rw [flatProdStoreSeg, Segment.ofStmts_run_view]; exact congrArg (Option.map _) hrunStmts
  have hreads : (flatProdStoreSeg r s q v).reads σ = ∅ := by
    ext p
    change (∃ c ∈ (stmtsFoot [st] s0).1, ViewName.address (prod r s q) c.1 c.2 = p) ↔ p ∈ (∅ : Set Addr)
    rw [hfoot]; simp
  have hwrites : (flatProdStoreSeg r s q v).writes σ = {flatInAddr r s q} := by
    ext p
    change (∃ c ∈ (stmtsFoot [st] s0).2, ViewName.address (prod r s q) c.1 c.2 = p) ↔
      p ∈ ({flatInAddr r s q} : Set Addr)
    rw [hfoot]
    simp only [Set.mem_singleton_iff]
    constructor
    · rintro ⟨c, hc, rfl⟩; subst hc; exact viewAddr_prod_flatIn r s q off
    · rintro rfl; exact ⟨(⟨"in"⟩, off), rfl, viewAddr_prod_flatIn r s q off⟩
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_⟩
  · have hset := DistState.cell_setSubView_of_visible σ (a := prod r s q) (c := prodCta r s q) rfl s1
      (ViewName.address (prod r s q) "in" off)
      (ViewName.visible_address (prod r s q) "in" off)
    dsimp only [σ']
    rw [DistState.setView_eq_setSubView,
      show flatInAddr r s q = ViewName.address (prod r s q) "in" off from (viewAddr_prod_flatIn r s q off).symm,
      hset, ViewName.name_address, viewAddr_prod_flatIn]
    simp [s1, BlockState.writeMemTyped, BlockState.writeMemAs]; rfl
  · intro p hne
    exact (flatProdStoreSeg_footprintSound r s q v).frame σ σ' hrun p (by rw [hwrites]; simp [hne])
  · intro a' hne
    exact DistState.sameLocal_setView_ne σ hne s1

/-- Producer continuation after the `acq_rel` counter RMW. -/
def flatProdAfterRmw (vals : List (Option MemCell)) : RPC :=
  match vals with
  | [some (.of .nat 1)] => .prodSet
  | _ => .prodStop

/-- Repaired K19 producer CTA program writing directly into the flat `"in"` buffer. -/
def flatProdProg (vals : Fin 4 → Fin 4 → Bool → ℝ) (r s : Fin 4) (q : Bool) : AgentProgram RPC where
  segment
    | .prodStore => flatProdStoreSeg r s q (vals r s q)
    | _ => idleSeg (prod r s q)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit r s q) [] flatProdAfterRmw
    | .prodSet, _ => .emitGroup (prodSetEmit r s q) [] (fun _ => .prodStop)
    | _, _ => .finish

open Classical in
/-- Single-CTA fused ring consumer program for rank `r : Fin 4`: executes the verbatim
compiled `K21RepairedRing.compiledRingBody` (`ring_reduce_scatter_fused_kernel`) directly
through `agentProgramLocal (ringArgs r)` on every cut `ringCursor r st` under the purely
local (`MemFree`) register guard `ringStageGuard r st`. -/
def repairedRingProg (r : Fin 4) : AgentProgram RPC :=
  let ap := agentProgramLocal (ringArgs r)
  { segment := fun pc =>
      match pc with
      | .ring st =>
          { agent := ring r
            run := fun σ => if ringStageGuard r st (σ.view (ring r)) then (ap.segment (ringCursor r st)).run σ else none
            reads := fun σ => if ringStageGuard r st (σ.view (ring r)) then (ap.segment (ringCursor r st)).reads σ else ∅
            writes := fun σ => if ringStageGuard r st (σ.view (ring r)) then (ap.segment (ringCursor r st)).writes σ else ∅ }
      | _ => failSeg (ring r)
    next := fun pc σ =>
      match pc with
      | .ring st =>
          if ringStageGuard r st (σ.view (ring r)) then
            match ap.next (ringCursor r st) σ with
            | .finish => .finish
            | .emitGroup h t _ => .emitGroup h t (fun _ => .ring st.next)
          else .finish
      | _ => .finish }

/-- Idle program for any agent outside the 36 active CTAs. -/
def unusedRPCProg (a : Agent) : AgentProgram RPC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Barrier roster for the CTA-local `__syncthreads()` phase counters `.phase (ringCta r) 0`:
each ring consumer CTA `ring r` is the sole whole-CTA participant of its own phase counter. -/
def ringRoster : Counter → Option (List Agent)
  | .phase ⟨r, [0]⟩ 0 => if h : r < 4 then some [ring ⟨r, h⟩] else none
  | _ => none

theorem ringRoster_ring (r : Fin 4) :
    ringRoster (.phase (ringCta r) 0) = some [ring r] := by
  fin_cases r <;> rfl

/-- The 36-actor `Dist.Launch` combining the 32 repaired K19 flat-buffer producers
and the 4 verbatim-compiled `compiledRingBody` (`ring_reduce_scatter_fused_kernel`)
single-CTA fused ring consumers under `reach := .ownRank` and `symm := isFlatSymm`. -/
def repairedRingLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch RPC where
  program a :=
    match prodLookup a with
    | some (r, s, q) => flatProdProg vals r s q
    | none =>
      match ringLookup a with
      | some r => repairedRingProg r
      | none => unusedRPCProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match ringLookup a with
      | some _ => some (.ring .s0WaitIn)
      | none => none
  symm := isFlatSymm
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster := ringRoster
  cells := w

/-- Launch-register precondition for all 4 single-CTA fused ring consumers
(`grid = (1,)`, `rank = r`, `num_ranks = 4`, `N = 2` on a clean initial register file). -/
def RepairedRingEnv (s : DistState) : Prop :=
  ∀ r : Fin 4, RingInitEnv r (s.view (ring r))

theorem launch_start_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (repairedRingLaunch w vals).start (prod r s q) = some .prodStore := by
  simp [repairedRingLaunch, prodLookup_prod]

theorem launch_start_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (r : Fin 4) :
    (repairedRingLaunch w vals).start (ring r) = some (.ring .s0WaitIn) := by
  simp [repairedRingLaunch, prodLookup_ring, ringLookup_ring]

theorem launch_start_other (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (a : Agent)
    (hP : ∀ r s q, a ≠ prod r s q) (hR : ∀ r, a ≠ ring r) :
    (repairedRingLaunch w vals).start a = none := by
  simp only [repairedRingLaunch]
  cases hp : prodLookup a with
  | some t => exact (hP t.1 t.2.1 t.2.2 (prodLookup_eq_some hp)).elim
  | none =>
    cases hr : ringLookup a with
    | some r => exact (hR r (ringLookup_eq_some hr)).elim
    | none => rfl

theorem launch_prog_prod (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (r s : Fin 4) (q : Bool) :
    (repairedRingLaunch w vals).program (prod r s q) = flatProdProg vals r s q := by
  simp [repairedRingLaunch, prodLookup_prod]

theorem launch_prog_ring (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (r : Fin 4) :
    (repairedRingLaunch w vals).program (ring r) = repairedRingProg r := by
  simp only [repairedRingLaunch, prodLookup_ring, ringLookup_ring]

/-! ## Exact per-cut `next` and `segment` execution lemmas for `repairedRingProg` -/

private theorem enterDist_ring (r : Fin 4) (st : RingStage) (σ : DistState) :
    enterDist (ringArgs r) (ringCursor r st) σ = some σ := by
  unfold enterDist
  have hret : (ringCursor r st).returned = none := by
    have h1 : (ringCursor r .s0Put).returned = none := by fin_cases r <;> rfl'
    have h2 : (ringCursor r .s1WaitIn).returned = none := by fin_cases r <;> rfl'
    have h3 : (ringCursor r .s1WaitRed).returned = none := by fin_cases r <;> rfl'
    cases st <;> first | rfl | exact h1 | exact h2 | exact h3
  simp [hret]

private theorem prepareLocal_ring (r : Fin 4) (st : RingStage) (σ : DistState) {cut : CutResult}
    (hprep : (ringCursor r st).prepare (ringArgs r) (σ.view (ring r)) = some cut) :
    prepareLocal (ringArgs r) (ringCursor r st) σ = some cut := by
  unfold prepareLocal
  exact hprep

theorem repairedRingProg_next_eq (r : Fin 4) (st : RingStage) (σ : DistState)
    (hg : ringStageGuard r st (σ.view (ring r))) :
    (repairedRingProg r).next (.ring st) σ =
      match ringStageEmit r st with
      | some e => .emitGroup e [] (fun _ => .ring st.next)
      | none => .finish := by
  obtain ⟨cut, hprep, hnext, _, _⟩ := ringCursor_prepare r st (σ.view (ring r)) hg
  have hpl : prepareLocal (ringArgs r) (ringCursor r st) σ = some cut :=
    prepareLocal_ring r st σ hprep
  simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, Option.bind_some, hnext]
  cases st <;> rfl

theorem repairedRingProg_next_not_guard (r : Fin 4) (st : RingStage) (σ : DistState)
    (hg : ¬ ringStageGuard r st (σ.view (ring r))) :
    (repairedRingProg r).next (.ring st) σ = .finish := by
  simp [repairedRingProg, if_neg hg]

private theorem distState_view_mem_ring_in (r : Fin 4) (σ : DistState) (off : Nat) :
    (σ.view (ring r)).mem "in" off = σ.cell ⟨.global r.val, "in", off⟩ := by
  have h := DistState.subView_mem_visible σ (a := ring r) (c := ringCta r) rfl
    (ViewName.address (ring r) "in" off) (ViewName.visible_address (ring r) "in" off)
  rw [← DistState.view_eq_subView, ViewName.name_address, viewAddr_ring_in] at h
  exact h

private theorem distState_view_mem_ring_red (r : Fin 4) (σ : DistState) (off : Nat) :
    (σ.view (ring r)).mem "red" off = σ.cell ⟨.global r.val, "red", off⟩ := by
  have h := DistState.subView_mem_visible σ (a := ring r) (c := ringCta r) rfl
    (ViewName.address (ring r) "red" off) (ViewName.visible_address (ring r) "red" off)
  rw [← DistState.view_eq_subView, ViewName.name_address, viewAddr_ring_red] at h
  exact h

private theorem setView_cell_ring_red (r : Fin 4) (σ : DistState) (b : BlockState) (off : Nat) :
    (σ.setView (ring r) b).cell ⟨.global r.val, "red", off⟩ = b.mem "red" off := by
  have hset := DistState.cell_setSubView_of_visible σ (a := ring r) (c := ringCta r) rfl b
    (ViewName.address (ring r) "red" off) (ViewName.visible_address (ring r) "red" off)
  rw [DistState.setView_eq_setSubView, ← viewAddr_ring_red r off, hset, ViewName.name_address]
  rfl

private theorem setView_cell_ring_out (r : Fin 4) (σ : DistState) (b : BlockState) (off : Nat) :
    (σ.setView (ring r) b).cell ⟨.global r.val, "out", off⟩ = b.mem "out" off := by
  have hset := DistState.cell_setSubView_of_visible σ (a := ring r) (c := ringCta r) rfl b
    (ViewName.address (ring r) "out" off) (ViewName.visible_address (ring r) "out" off)
  rw [DistState.setView_eq_setSubView, ← viewAddr_ring_out r off, hset, ViewName.name_address]
  rfl

private theorem setView_view_ring_of_code (r : Fin 4) (σ : DistState) {code : List Stmt} {b' : BlockState}
    (hstep : stepStmts code (σ.view (ring r)) = some b') :
    (σ.setView (ring r) b').view (ring r) = b' :=
  DistState.view_setView_after_stepStmts (a := ring r) (c := ringCta r) rfl σ code hstep

/-- Non-K21 compiled cuts execute with empty read/write footprints, preserve every physical cell,
advance `ringStageGuard`, and preserve `SameLocal` for all other agents. -/
theorem repairedRingProg_nonK21_run (r : Fin 4) (st : RingStage) (σ : DistState)
    (hNonK21 : st ≠ .s1K21SyncBump ∧ st ≠ .s2K21SyncBump ∧ st ≠ .s3K21Out)
    (hg : ringStageGuard r st (σ.view (ring r))) :
    ∃ σ', ((repairedRingProg r).segment (.ring st)).run σ = some σ' ∧
      ((repairedRingProg r).segment (.ring st)).reads σ = ∅ ∧
      ((repairedRingProg r).segment (.ring st)).writes σ = ∅ ∧
      (∀ p, σ'.cell p = σ.cell p) ∧
      ringStageGuard r st.next (σ'.view (ring r)) ∧
      (∀ a', a' ≠ ring r → DistState.SameLocal a' σ σ') := by
  obtain ⟨cut, hprep, _, hg', hspec⟩ := ringCursor_prepare r st (σ.view (ring r)) hg
  have hmf : cut.evaluated.state.mem = (σ.view (ring r)).mem ∧
      stmtsFoot cut.evaluated.code (σ.view (ring r)) = (∅, ∅) := by
    cases st <;> simp only [ne_eq, not_true_eq_false, false_and, and_false] at hNonK21 <;> exact hspec
  have hpl : prepareLocal (ringArgs r) (ringCursor r st) σ = some cut :=
    prepareLocal_ring r st σ hprep
  have hed : enterDist (ringArgs r) (ringCursor r st) σ = some σ := enterDist_ring r st σ
  have hcode : stepStmts cut.evaluated.code (σ.view (ring r)) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hprep (ringCursor_enter r st (σ.view (ring r)))
  let σ' := σ.setView (ring r) cut.evaluated.state
  have hrun : ((repairedRingProg r).segment (.ring st)).run σ = some σ' := by
    have hag : (ringArgs r).agent = ring r := rfl
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, bind, Option.bind_some,
      Segment.ofStmts_run_view, hag, hcode]
    rfl
  have hreads : ((repairedRingProg r).segment (.ring st)).reads σ = ∅ := by
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).1 = ∅
    rw [hmf.2]; simp
  have hwrites : ((repairedRingProg r).segment (.ring st)).writes σ = ∅ := by
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2 = ∅
    rw [hmf.2]; simp
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_⟩
  · intro p
    exact cell_setView_of_same_mem (a := ring r) (c := ringCta r) rfl σ hmf.1 p
  · rw [setView_view_ring_of_code r σ hcode]; exact hg'
  · intro a' hne; exact DistState.sameLocal_setView_ne σ hne cut.evaluated.state

/-- Compiled stage-1/2 K21 in-place cut (`s1K21SyncBump` for `k = 0`, `s2K21SyncBump` for `k = 1`):
exact read/write footprints, exact `a0 + b0, a1 + b1` stores to `flatRedAddr r seg`, frame,
preserved `ringStageGuard`, and `SameLocal` for all other agents. -/
theorem repairedRingProg_k21InPlace_run (r : Fin 4) (k : Fin 2) (σ : DistState)
    (a0 a1 b0 b1 : ℝ)
    (hg : ringStageGuard r (if k.val = 0 then .s1K21SyncBump else .s2K21SyncBump) (σ.view (ring r)))
    (ha0 : σ.cell (flatInAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = .of .bf16 (some a0))
    (ha1 : σ.cell (flatInAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = .of .bf16 (some a1))
    (hb0 : σ.cell (flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = .of .bf16 (some b0))
    (hb1 : σ.cell (flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = .of .bf16 (some b1)) :
    let st := if k.val = 0 then RingStage.s1K21SyncBump else .s2K21SyncBump
    let seg := segOf r ⟨k.val + 1, by omega⟩
    ∃ σ', ((repairedRingProg r).segment (.ring st)).run σ = some σ' ∧
      ((repairedRingProg r).segment (.ring st)).reads σ =
        {flatInAddr r seg Bool.false, flatInAddr r seg Bool.true,
         flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} ∧
      ((repairedRingProg r).segment (.ring st)).writes σ =
        {flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} ∧
      σ'.cell (flatRedAddr r seg Bool.false) = .of .bf16 (some (a0 + b0)) ∧
      σ'.cell (flatRedAddr r seg Bool.true) = .of .bf16 (some (a1 + b1)) ∧
      (∀ p, p ≠ flatRedAddr r seg Bool.false → p ≠ flatRedAddr r seg Bool.true → σ'.cell p = σ.cell p) ∧
      ringStageGuard r st.next (σ'.view (ring r)) ∧
      (∀ a', a' ≠ ring r → DistState.SameLocal a' σ σ') := by
  intro st seg
  obtain ⟨cut, hprep, _, hg', hspec⟩ := ringCursor_prepare r st (σ.view (ring r)) hg
  have hspec' : stmtsFoot cut.evaluated.code (σ.view (ring r)) =
      ({(⟨"in"⟩, 2 * seg.val), (⟨"in"⟩, 2 * seg.val + 1), (⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)},
       {(⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)}) ∧
      cut.evaluated.state.mem "red" (2 * seg.val) =
        .of .bf16 (some (readBf16Real (σ.view (ring r)) "in" (2 * seg.val) +
          readBf16Real (σ.view (ring r)) "red" (2 * seg.val))) ∧
      cut.evaluated.state.mem "red" (2 * seg.val + 1) =
        .of .bf16 (some (readBf16Real (σ.view (ring r)) "in" (2 * seg.val + 1) +
          readBf16Real (σ.view (ring r)) "red" (2 * seg.val + 1))) ∧
      (∀ (reg : RegionName) (off : Nat), (reg, off) ≠ (⟨"red"⟩, 2 * seg.val) → (reg, off) ≠ (⟨"red"⟩, 2 * seg.val + 1) →
        cut.evaluated.state.mem reg off = (σ.view (ring r)).mem reg off) := by
    fin_cases k <;> exact hspec
  obtain ⟨hfoot, hm0, hm1, _⟩ := hspec'
  have hra0 : readBf16Real (σ.view (ring r)) "in" (2 * seg.val) = a0 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_in]; exact ha0)
  have hra1 : readBf16Real (σ.view (ring r)) "in" (2 * seg.val + 1) = a1 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_in]; exact ha1)
  have hrb0 : readBf16Real (σ.view (ring r)) "red" (2 * seg.val) = b0 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_red]; exact hb0)
  have hrb1 : readBf16Real (σ.view (ring r)) "red" (2 * seg.val + 1) = b1 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_red]; exact hb1)
  have hpl : prepareLocal (ringArgs r) (ringCursor r st) σ = some cut :=
    prepareLocal_ring r st σ hprep
  have hed : enterDist (ringArgs r) (ringCursor r st) σ = some σ := enterDist_ring r st σ
  have hcode : stepStmts cut.evaluated.code (σ.view (ring r)) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hprep (ringCursor_enter r st (σ.view (ring r)))
  let σ' := σ.setView (ring r) cut.evaluated.state
  have hrun : ((repairedRingProg r).segment (.ring st)).run σ = some σ' := by
    have hag : (ringArgs r).agent = ring r := rfl
    have hg' : ringStageGuard r st (σ.view (ring r)) := hg
    simp only [repairedRingProg, if_pos hg', agentProgramLocal, hpl, hed, bind, Option.bind_some,
      Segment.ofStmts_run_view, hag, hcode]
    rfl
  have hreads : ((repairedRingProg r).segment (.ring st)).reads σ =
      {flatInAddr r seg Bool.false, flatInAddr r seg Bool.true,
       flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} := by
    have hg' : ringStageGuard r st (σ.view (ring r)) := hg
    simp only [repairedRingProg, if_pos hg', agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).1 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_in, viewAddr_ring_red]
    rfl
  have hwrites : ((repairedRingProg r).segment (.ring st)).writes σ =
      {flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} := by
    have hg' : ringStageGuard r st (σ.view (ring r)) := hg
    simp only [repairedRingProg, if_pos hg', agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_red]
    rfl
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_, ?_, ?_⟩
  · change (σ.setView (ring r) cut.evaluated.state).cell ⟨.global r.val, "red", 2 * seg.val⟩ = _
    rw [setView_cell_ring_red, hm0, hra0, hrb0]
  · change (σ.setView (ring r) cut.evaluated.state).cell ⟨.global r.val, "red", 2 * seg.val + 1⟩ = _
    rw [setView_cell_ring_red, hm1, hra1, hrb1]
  · intro p hne0 hne1
    have hfr := (Segment.ofStmts_footprintSound (ringCta r) cut.evaluated.code).frame σ σ'
      (by rw [Segment.ofStmts_run_view]; exact congrArg (Option.map _) hcode) p
    apply hfr
    change p ∉ (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_red, Set.mem_insert_iff,
      Set.mem_singleton_iff, not_or]
    exact ⟨hne0, hne1⟩
  · rw [setView_view_ring_of_code r σ hcode]; exact hg'
  · intro a' hne; exact DistState.sameLocal_setView_ne σ hne cut.evaluated.state

/-- Compiled stage-3 K21 out-of-place cut (`s3K21Out`): exact read/write footprints,
exact `a0 + b0, a1 + b1` stores to `outAddr r`, frame, and `SameLocal` for all other agents. -/
theorem repairedRingProg_k21Out_run (r : Fin 4) (σ : DistState)
    (a0 a1 b0 b1 : ℝ)
    (hg : ringStageGuard r .s3K21Out (σ.view (ring r)))
    (ha0 : σ.cell (flatInAddr r r Bool.false) = .of .bf16 (some a0))
    (ha1 : σ.cell (flatInAddr r r Bool.true) = .of .bf16 (some a1))
    (hb0 : σ.cell (flatRedAddr r r Bool.false) = .of .bf16 (some b0))
    (hb1 : σ.cell (flatRedAddr r r Bool.true) = .of .bf16 (some b1)) :
    ∃ σ', ((repairedRingProg r).segment (.ring .s3K21Out)).run σ = some σ' ∧
      ((repairedRingProg r).segment (.ring .s3K21Out)).reads σ =
        {flatInAddr r r Bool.false, flatInAddr r r Bool.true,
         flatRedAddr r r Bool.false, flatRedAddr r r Bool.true} ∧
      ((repairedRingProg r).segment (.ring .s3K21Out)).writes σ =
        {outAddr r Bool.false, outAddr r Bool.true} ∧
      σ'.cell (outAddr r Bool.false) = .of .bf16 (some (a0 + b0)) ∧
      σ'.cell (outAddr r Bool.true) = .of .bf16 (some (a1 + b1)) ∧
      (∀ p, p ≠ outAddr r Bool.false → p ≠ outAddr r Bool.true → σ'.cell p = σ.cell p) ∧
      (∀ a', a' ≠ ring r → DistState.SameLocal a' σ σ') := by
  obtain ⟨cut, hprep, _, _, hfoot, hm0, hm1, _⟩ := ringCursor_prepare r .s3K21Out (σ.view (ring r)) hg
  have hra0 : readBf16Real (σ.view (ring r)) "in" (2 * r.val) = a0 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_in]; exact ha0)
  have hra1 : readBf16Real (σ.view (ring r)) "in" (2 * r.val + 1) = a1 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_in]; exact ha1)
  have hrb0 : readBf16Real (σ.view (ring r)) "red" (2 * r.val) = b0 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_red]; exact hb0)
  have hrb1 : readBf16Real (σ.view (ring r)) "red" (2 * r.val + 1) = b1 :=
    readBf16Real_of_mem (by rw [distState_view_mem_ring_red]; exact hb1)
  have hpl : prepareLocal (ringArgs r) (ringCursor r .s3K21Out) σ = some cut :=
    prepareLocal_ring r .s3K21Out σ hprep
  have hed : enterDist (ringArgs r) (ringCursor r .s3K21Out) σ = some σ := enterDist_ring r .s3K21Out σ
  have hcode : stepStmts cut.evaluated.code (σ.view (ring r)) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hprep (ringCursor_enter r .s3K21Out (σ.view (ring r)))
  let σ' := σ.setView (ring r) cut.evaluated.state
  have hrun : ((repairedRingProg r).segment (.ring .s3K21Out)).run σ = some σ' := by
    have hag : (ringArgs r).agent = ring r := rfl
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, bind, Option.bind_some,
      Segment.ofStmts_run_view, hag, hcode]
    rfl
  have hreads : ((repairedRingProg r).segment (.ring .s3K21Out)).reads σ =
      {flatInAddr r r Bool.false, flatInAddr r r Bool.true,
       flatRedAddr r r Bool.false, flatRedAddr r r Bool.true} := by
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).1 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_in, viewAddr_ring_red]
    rfl
  have hwrites : ((repairedRingProg r).segment (.ring .s3K21Out)).writes σ =
      {outAddr r Bool.false, outAddr r Bool.true} := by
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_out]
    rfl
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_, ?_⟩
  · change (σ.setView (ring r) cut.evaluated.state).cell ⟨.global r.val, "out", 0⟩ = _
    rw [setView_cell_ring_out, hm0, hra0, hrb0]
  · change (σ.setView (ring r) cut.evaluated.state).cell ⟨.global r.val, "out", 1⟩ = _
    rw [setView_cell_ring_out, hm1, hra1, hrb1]
  · intro p hne0 hne1
    have hfr := (Segment.ofStmts_footprintSound (ringCta r) cut.evaluated.code).frame σ σ'
      (by rw [Segment.ofStmts_run_view]; exact congrArg (Option.map _) hcode) p
    apply hfr
    change p ∉ (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_out, Set.mem_insert_iff,
      Set.mem_singleton_iff, not_or]
    exact ⟨hne0, hne1⟩
  · intro a' hne; exact DistState.sameLocal_setView_ne σ hne cut.evaluated.state

/-- Compiled stage-1/2 K21 in-place cut over arbitrary memory (`ha0..hb1` not required). -/
theorem repairedRingProg_k21InPlace_run_any (r : Fin 4) (k : Fin 2) (σ : DistState)
    (hg : ringStageGuard r (if k.val = 0 then .s1K21SyncBump else .s2K21SyncBump) (σ.view (ring r))) :
    let st := if k.val = 0 then RingStage.s1K21SyncBump else .s2K21SyncBump
    let seg := segOf r ⟨k.val + 1, by omega⟩
    ∃ σ', ((repairedRingProg r).segment (.ring st)).run σ = some σ' ∧
      ((repairedRingProg r).segment (.ring st)).reads σ =
        {flatInAddr r seg Bool.false, flatInAddr r seg Bool.true,
         flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} ∧
      ((repairedRingProg r).segment (.ring st)).writes σ =
        {flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} ∧
      (∀ p, p ≠ flatRedAddr r seg Bool.false → p ≠ flatRedAddr r seg Bool.true → σ'.cell p = σ.cell p) ∧
      ringStageGuard r st.next (σ'.view (ring r)) ∧
      (∀ a', a' ≠ ring r → DistState.SameLocal a' σ σ') := by
  intro st seg
  obtain ⟨cut, hprep, _, hg', hspec⟩ := ringCursor_prepare r st (σ.view (ring r)) hg
  have hfoot : stmtsFoot cut.evaluated.code (σ.view (ring r)) =
      ({(⟨"in"⟩, 2 * seg.val), (⟨"in"⟩, 2 * seg.val + 1), (⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)},
       {(⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)}) := by
    fin_cases k <;> exact hspec.1
  have hpl : prepareLocal (ringArgs r) (ringCursor r st) σ = some cut :=
    prepareLocal_ring r st σ hprep
  have hed : enterDist (ringArgs r) (ringCursor r st) σ = some σ := enterDist_ring r st σ
  have hcode : stepStmts cut.evaluated.code (σ.view (ring r)) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hprep (ringCursor_enter r st (σ.view (ring r)))
  let σ' := σ.setView (ring r) cut.evaluated.state
  have hrun : ((repairedRingProg r).segment (.ring st)).run σ = some σ' := by
    have hag : (ringArgs r).agent = ring r := rfl
    have hg' : ringStageGuard r st (σ.view (ring r)) := hg
    simp only [repairedRingProg, if_pos hg', agentProgramLocal, hpl, hed, bind, Option.bind_some,
      Segment.ofStmts_run_view, hag, hcode]
    rfl
  have hreads : ((repairedRingProg r).segment (.ring st)).reads σ =
      {flatInAddr r seg Bool.false, flatInAddr r seg Bool.true,
       flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} := by
    have hg' : ringStageGuard r st (σ.view (ring r)) := hg
    simp only [repairedRingProg, if_pos hg', agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).1 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_in, viewAddr_ring_red]
    rfl
  have hwrites : ((repairedRingProg r).segment (.ring st)).writes σ =
      {flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} := by
    have hg' : ringStageGuard r st (σ.view (ring r)) := hg
    simp only [repairedRingProg, if_pos hg', agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_red]
    rfl
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_, ?_⟩
  · intro p hne0 hne1
    have hfr := (Segment.ofStmts_footprintSound (ringCta r) cut.evaluated.code).frame σ σ'
      (by rw [Segment.ofStmts_run_view]; exact congrArg (Option.map _) hcode) p
    apply hfr
    change p ∉ (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_red, Set.mem_insert_iff,
      Set.mem_singleton_iff, not_or]
    exact ⟨hne0, hne1⟩
  · rw [setView_view_ring_of_code r σ hcode]; exact hg'
  · intro a' hne; exact DistState.sameLocal_setView_ne σ hne cut.evaluated.state

/-- Compiled stage-3 K21 out-of-place cut over arbitrary memory. -/
theorem repairedRingProg_k21Out_run_any (r : Fin 4) (σ : DistState)
    (hg : ringStageGuard r .s3K21Out (σ.view (ring r))) :
    ∃ σ', ((repairedRingProg r).segment (.ring .s3K21Out)).run σ = some σ' ∧
      ((repairedRingProg r).segment (.ring .s3K21Out)).reads σ =
        {flatInAddr r r Bool.false, flatInAddr r r Bool.true,
         flatRedAddr r r Bool.false, flatRedAddr r r Bool.true} ∧
      ((repairedRingProg r).segment (.ring .s3K21Out)).writes σ =
        {outAddr r Bool.false, outAddr r Bool.true} ∧
      (∀ p, p ≠ outAddr r Bool.false → p ≠ outAddr r Bool.true → σ'.cell p = σ.cell p) ∧
      (∀ a', a' ≠ ring r → DistState.SameLocal a' σ σ') := by
  obtain ⟨cut, hprep, _, _, hfoot, _, _, _⟩ := ringCursor_prepare r .s3K21Out (σ.view (ring r)) hg
  have hpl : prepareLocal (ringArgs r) (ringCursor r .s3K21Out) σ = some cut :=
    prepareLocal_ring r .s3K21Out σ hprep
  have hed : enterDist (ringArgs r) (ringCursor r .s3K21Out) σ = some σ := enterDist_ring r .s3K21Out σ
  have hcode : stepStmts cut.evaluated.code (σ.view (ring r)) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hprep (ringCursor_enter r .s3K21Out (σ.view (ring r)))
  let σ' := σ.setView (ring r) cut.evaluated.state
  have hrun : ((repairedRingProg r).segment (.ring .s3K21Out)).run σ = some σ' := by
    have hag : (ringArgs r).agent = ring r := rfl
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, bind, Option.bind_some,
      Segment.ofStmts_run_view, hag, hcode]
    rfl
  have hreads : ((repairedRingProg r).segment (.ring .s3K21Out)).reads σ =
      {flatInAddr r r Bool.false, flatInAddr r r Bool.true,
       flatRedAddr r r Bool.false, flatRedAddr r r Bool.true} := by
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).1 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_in, viewAddr_ring_red]
    rfl
  have hwrites : ((repairedRingProg r).segment (.ring .s3K21Out)).writes σ =
      {outAddr r Bool.false, outAddr r Bool.true} := by
    simp only [repairedRingProg, if_pos hg, agentProgramLocal, hpl, hed, Segment.ofStmts]
    change (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2 = _
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_out]
    rfl
  refine ⟨σ', hrun, hreads, hwrites, ?_, ?_⟩
  · intro p hne0 hne1
    have hfr := (Segment.ofStmts_footprintSound (ringCta r) cut.evaluated.code).frame σ σ'
      (by rw [Segment.ofStmts_run_view]; exact congrArg (Option.map _) hcode) p
    apply hfr
    change p ∉ (fun x : BlockCell => ViewName.address (ring r) x.1 x.2) '' (stmtsFoot cut.evaluated.code (σ.view (ring r))).2
    rw [hfoot]
    simp only [Set.image_insert_eq, Set.image_singleton, viewAddr_ring_out, Set.mem_insert_iff,
      Set.mem_singleton_iff, not_or]
    exact ⟨hne0, hne1⟩
  · intro a' hne; exact DistState.sameLocal_setView_ne σ hne cut.evaluated.state

/-! ## Unconditional `SoundLaunch` (including 2-round `__syncthreads()` `RosterDiscipline`) -/

/-- Exact barrier-arrival count and round-1 wait observation implied by `ring r`'s cursor. -/
private def stageArrivals : RingStage → Nat
  | .s0WaitIn | .s0Put | .s1WaitIn | .s1WaitRed | .s1K21SyncBump => 0
  | .s1SyncWait | .s1Put | .s2WaitIn | .s2WaitRed | .s2K21SyncBump => 1
  | .s2SyncWait | .s2Put | .s3WaitIn | .s3WaitRed | .s3K21Out => 2

private def stagePassedWait1 : RingStage → Bool
  | .s0WaitIn | .s0Put | .s1WaitIn | .s1WaitRed | .s1K21SyncBump | .s1SyncWait => Bool.false
  | _ => Bool.true

private structure BarrierStateInv (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (c : Config RPC) : Prop where
  ownerEq : ∀ occ ∈ c.history, ∀ a, occ.program? = some a → occ.owner = a
  waitingSelf : ∀ a e es k, c.pc a = some (.waiting e es k) →
    es = [] ∧ e.actor = a ∧
    (∀ r, a = ring r → ∃ st, ringStageEmit r st = some e ∧ k = (fun _ => .ring st.next) ∧
      Trace.arrivals c.trace (ring r) (.phase (ringCta r) 0) = stageArrivals st ∧
      (stagePassedWait1 st = Bool.true →
        (ring r, (syncWaitEmit r 1).event) ∈ c.trace)) ∧
    ((∀ r, a ≠ ring r) →
      (∀ b, e.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ ctr cmp n m, e.event = .wait ctr cmp n m → ¬ ctr.IsBarrier) ∧
      (∀ tr b, e.event = .initiate tr → tr.completion = some b → ¬ b.counter.IsBarrier))
  readyRing : ∀ r st, c.pc (ring r) = some (.ready (.ring st)) →
    Trace.arrivals c.trace (ring r) (.phase (ringCta r) 0) = stageArrivals st ∧
    (stagePassedWait1 st = Bool.true → (ring r, (syncWaitEmit r 1).event) ∈ c.trace)
  pendingNoBar : ∀ o ∈ c.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier
  rosterOk : RosterDiscipline (repairedRingLaunch w vals) c.trace

private theorem trace_arrivals_append_one (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c + if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

private theorem rosterDiscipline_append_one {P} {l : Launch P} {tr : Trace} {x : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post with
  | nil =>
    have hpre : pre = tr ∧ y = x := by
      have hlen : tr.length = pre.length := by
        have := congrArg List.length heq; simp at this; exact this
      have hpair := List.append_inj heq hlen
      exact ⟨hpair.1.symm, (List.cons.inj hpair.2).1.symm⟩
    rw [hpre.1, hpre.2]
    exact hnew c hc
  | cons z zs =>
    have hsplit : tr = pre ++ y :: (z :: zs).dropLast := by
      have hne : (z :: zs) ≠ [] := List.cons_ne_nil _ _
      have hlast := List.dropLast_append_getLast hne
      have hEq2 : tr ++ [x] = (pre ++ y :: (z :: zs).dropLast) ++ [(z :: zs).getLast hne] := by
        calc tr ++ [x] = pre ++ y :: (z :: zs) := heq
          _ = pre ++ y :: ((z :: zs).dropLast ++ [(z :: zs).getLast hne]) := by rw [hlast]
          _ = (pre ++ y :: (z :: zs).dropLast) ++ [(z :: zs).getLast hne] := by simp [List.append_assoc]
      have hlen : tr.length = (pre ++ y :: (z :: zs).dropLast).length := by
        have := congrArg List.length hEq2
        simp only [List.length_append, List.length_singleton] at this ⊢
        exact Nat.add_right_cancel this
      exact (List.append_inj hEq2 hlen).1
    exact hprev pre y (z :: zs).dropLast hsplit c hc

private theorem ring_emits_no_other_barrier (r : Fin 4) (st : RingStage) (e : Emission)
    (he : ringStageEmit r st = some e) :
    (∀ b, e.event.bump? = some b → b.counter.IsBarrier →
      b.counter = .phase (ringCta r) 0 ∧ (st = .s1K21SyncBump ∨ st = .s2K21SyncBump) ∧ e = syncBumpEmit r) ∧
    (∀ c cmp n m, e.event = .wait c cmp n m → c.IsBarrier →
      c = .phase (ringCta r) 0 ∧ ((st = .s1SyncWait ∧ n = 1) ∨ (st = .s2SyncWait ∧ n = 2)) ∧
      cmp = .ge ∧ m = .atomic .cta .acquire) := by
  cases st with
  | s0WaitIn | s1WaitIn | s2WaitIn | s3WaitIn =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    refine ⟨fun b hb _ => by simp [waitInEmit, Event.bump?] at hb,
      fun c cmp n m hw hbar => by
        simp [waitInEmit] at hw; rcases hw with ⟨rfl, _, _, _⟩; exact False.elim hbar⟩
  | s1WaitRed | s2WaitRed | s3WaitRed =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    refine ⟨fun b hb _ => by simp [waitRedEmit, Event.bump?] at hb,
      fun c cmp n m hw hbar => by
        simp [waitRedEmit] at hw; rcases hw with ⟨rfl, _, _, _⟩; exact False.elim hbar⟩
  | s0Put | s1Put | s2Put =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    exact ⟨fun b hb _ => by simp [flatPutEmit, Event.bump?] at hb,
      fun c cmp n m hw _ => by simp [flatPutEmit] at hw⟩
  | s1K21SyncBump =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    exact ⟨fun b hb _ => by simp [syncBumpEmit, Event.bump?] at hb; subst hb; exact ⟨rfl, Or.inl rfl, rfl⟩,
      fun c cmp n m hw _ => by simp [syncBumpEmit] at hw⟩
  | s2K21SyncBump =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    exact ⟨fun b hb _ => by simp [syncBumpEmit, Event.bump?] at hb; subst hb; exact ⟨rfl, Or.inr rfl, rfl⟩,
      fun c cmp n m hw _ => by simp [syncBumpEmit] at hw⟩
  | s1SyncWait =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    exact ⟨fun b hb _ => by simp [syncWaitEmit, Event.bump?] at hb,
      fun c cmp n m hw _ => by
        simp [syncWaitEmit] at hw; rcases hw with ⟨rfl, rfl, h1, rfl⟩; exact ⟨rfl, Or.inl ⟨rfl, h1.symm⟩, rfl, rfl⟩⟩
  | s2SyncWait =>
    simp only [ringStageEmit, Option.some.injEq] at he; subst he
    exact ⟨fun b hb _ => by simp [syncWaitEmit, Event.bump?] at hb,
      fun c cmp n m hw _ => by
        simp [syncWaitEmit] at hw; rcases hw with ⟨rfl, rfl, h2, rfl⟩; exact ⟨rfl, Or.inr ⟨rfl, h2.symm⟩, rfl, rfl⟩⟩
  | s3K21Out => simp [ringStageEmit] at he

private theorem phase_counter_inj {r1 r2 : Fin 4}
    (h : Counter.phase (ringCta r1) 0 = Counter.phase (ringCta r2) 0) : r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> simp [ringCta] at h ⊢

private theorem barrierStateInv_run {w vals s sched f}
    (run : Run (repairedRingLaunch w vals) ((repairedRingLaunch w vals).initial s) sched f) :
    BarrierStateInv w vals f := by
  have hInit : BarrierStateInv w vals ((repairedRingLaunch w vals).initial s) := {
    ownerEq := fun _ hm => by simp [Launch.initial] at hm
    waitingSelf := fun a e es k hpc => by
      simp only [Launch.initial, Option.map_eq_some_iff] at hpc
      obtain ⟨_, _, hEq⟩ := hpc; cases hEq
    readyRing := fun r st hpc => by
      simp only [Launch.initial, launch_start_ring, Option.map_some, Option.some.injEq,
        Dist.Cursor.ready.injEq, RPC.ring.injEq] at hpc
      subst hpc
      exact ⟨by simp [Trace.arrivals, Machine.trace, Launch.initial, stageArrivals],
        fun h => by simp [stagePassedWait1] at h⟩
    pendingNoBar := fun _ ho => by simp [Launch.initial] at ho
    rosterOk := fun pre x post heq => by
      simp [Machine.trace, Launch.initial] at heq
  }
  have go {c1 c2 cs} (h : BarrierStateInv w vals c1)
      (r : Run (repairedRingLaunch w vals) c1 cs c2) : BarrierStateInv w vals c2 := by
    induction r with
    | nil => exact h
    | @cons c1 _ _ _ _ stp _ ih =>
      apply ih
      cases stp with
      | @segment a0 pc0 seg0 mem0 atPC code owner _ _ =>
        have htr : ({ c1 with
          mem := mem0,
          history := c1.history ++ [.segment a0 (seg0.reads c1.mem) (seg0.writes c1.mem)],
          pc := Function.update c1.pc a0 (((repairedRingLaunch w vals).program a0).next pc0 c1.mem).cursor } : Config RPC).trace =
          c1.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        refine {
          ownerEq := fun occ hm a hp => by
            rcases List.mem_append.mp hm with hm | hm
            · exact h.ownerEq occ hm a hp
            · rw [List.mem_singleton.mp hm] at hp ⊢
              simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; rfl
          waitingSelf := fun a e es k hpc => by
            rw [htr]
            by_cases ha : a = a0
            · subst ha
              simp only [Function.update_self] at hpc
              simp only [repairedRingLaunch] at hpc
              cases hp1 : prodLookup a with
              | some t =>
                rw [hp1] at hpc
                have hEq := prodLookup_eq_some hp1; subst hEq
                cases pc0 <;> simp [flatProdProg, Next.cursor] at hpc
                · obtain ⟨rfl, rfl, _⟩ := hpc
                  refine ⟨rfl, rfl, fun r hr => (prod_ne_ring _ _ r _ hr).elim, fun _ => ?_⟩
                  exact ⟨fun b hb => by simp [prodRmwEmit, Event.bump?] at hb,
                    fun _ _ _ _ hw => by simp [prodRmwEmit] at hw,
                    fun _ _ hi _ => by simp [prodRmwEmit] at hi⟩
                · obtain ⟨rfl, rfl, _⟩ := hpc
                  refine ⟨rfl, rfl, fun r hr => (prod_ne_ring _ _ r _ hr).elim, fun _ => ?_⟩
                  exact ⟨fun b hb => by simp [prodSetEmit, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                    fun _ _ _ _ hw => by simp [prodSetEmit] at hw,
                    fun _ _ hi _ => by simp [prodSetEmit] at hi⟩
              | none =>
                rw [hp1] at hpc
                cases hr1 : ringLookup a with
                | some r =>
                  rw [hr1] at hpc
                  have hEq := ringLookup_eq_some hr1; subst hEq
                  cases pc0 with
                  | ring st =>
                    by_cases hg : ringStageGuard r st (c1.mem.view (ring r))
                    · rw [repairedRingProg_next_eq r st c1.mem hg] at hpc
                      cases he : ringStageEmit r st with
                      | none => rw [he] at hpc; simp [Next.cursor] at hpc
                      | some em =>
                        rw [he] at hpc
                        simp only [Next.cursor, Option.some.injEq, Dist.Cursor.waiting.injEq] at hpc
                        obtain ⟨rfl, rfl, rfl⟩ := hpc
                        have hact : em.actor = ring r := by
                          cases st <;> simp [ringStageEmit] at he <;> cases he <;> rfl
                        have hrr := h.readyRing r st atPC
                        refine ⟨rfl, hact, fun r' hr' => ?_, fun hne => (hne r rfl).elim⟩
                        obtain rfl := ring_inj hr'
                        exact ⟨st, he, rfl, hrr.1, hrr.2⟩
                    · rw [repairedRingProg_next_not_guard r st c1.mem hg] at hpc
                      simp [Next.cursor] at hpc
                  | _ => simp [repairedRingProg, Next.cursor] at hpc
                | none => rw [hr1] at hpc; simp [unusedRPCProg, Next.cursor] at hpc
            · simp only [Function.update_of_ne ha] at hpc
              exact h.waitingSelf a e es k hpc
          readyRing := fun r st hpc => by
            rw [htr]
            by_cases ha : ring r = a0
            · subst ha
              simp only [Function.update_self] at hpc
              simp only [launch_prog_ring] at hpc
              cases pc0 with
              | ring st0 =>
                by_cases hg : ringStageGuard r st0 (c1.mem.view (ring r))
                · rw [repairedRingProg_next_eq r st0 c1.mem hg] at hpc
                  cases he : ringStageEmit r st0 with
                  | none => rw [he] at hpc; simp [Next.cursor] at hpc
                  | some em => rw [he] at hpc; simp [Next.cursor] at hpc
                · rw [repairedRingProg_next_not_guard r st0 c1.mem hg] at hpc; simp [Next.cursor] at hpc
              | _ => simp [repairedRingProg, Next.cursor] at hpc
            · simp only [Function.update_of_ne ha] at hpc
              exact h.readyRing r st hpc
          pendingNoBar := h.pendingNoBar
          rosterOk := by rw [htr]; exact h.rosterOk
        }
      | @fire a0 e0 es0 k0 m1 vs atPC _ events =>
        obtain ⟨rfl, hact0, hring0, hother0⟩ := h.waitingSelf a0 e0 es0 k0 atPC
        cases events with
        | @cons _ _ mem1 pend1 _ _ _ _ _ _ _ hfire rest =>
          cases rest with
          | nil =>
            let m1 : Machine := ⟨mem1, c1.history ++ [.issued a0 e0], pend1⟩
            have hhist : m1.history = c1.history ++ [.issued a0 e0] := rfl
            have htr : m1.trace = c1.trace ++ [(e0.actor, e0.event)] := by
              simp [Machine.trace, hhist, List.filterMap_append, Occurrence.event?]
            have hinitNoBar : ∀ tr b, e0.event = .initiate tr → tr.completion = some b → ¬ b.counter.IsBarrier := by
              intro tr b hi hc
              by_cases hr : ∃ r, a0 = ring r
              · obtain ⟨r, rfl⟩ := hr
                obtain ⟨st, he, _, _, _⟩ := hring0 r rfl
                cases st <;> simp [ringStageEmit] at he <;> cases he <;>
                  simp [waitInEmit, waitRedEmit, flatPutEmit, syncBumpEmit, syncWaitEmit] at hi
                all_goals (subst hi; simp [flatRingTransfer] at hc; subst hc; simp [Counter.IsBarrier])
              · exact (hother0 (fun r hEq => hr ⟨r, hEq⟩)).2.2 tr b hi hc
            have hpendNoBar : ∀ o ∈ m1.pending, ∀ b, o.transfer.completion = some b → ¬ b.counter.IsBarrier := by
              intro o ho b hb
              cases hfire with
              | initiate _ tr _ =>
                rcases List.mem_cons.mp ho with hsing | hprev
                · rw [hsing] at hb
                  exact hinitNoBar tr b rfl hb
                · exact h.pendingNoBar o hprev b hb
              | _ => exact h.pendingNoBar o ho b hb
            have hrost : RosterDiscipline (repairedRingLaunch w vals) m1.trace := by
              rw [htr]
              apply rosterDiscipline_append_one h.rosterOk
              intro c hc
              by_cases hr : ∃ r, a0 = ring r
              · obtain ⟨r, rfl⟩ := hr
                obtain ⟨st, he, _, harr, hpw1⟩ := hring0 r rfl
                obtain ⟨hbump, hwait⟩ := ring_emits_no_other_barrier r st e0 he
                refine ⟨fun b hb hbc => ?_, fun cmp n m members hw hros => ?_⟩
                · obtain ⟨hctr, hst, rfl⟩ := hbump b hb (hbc ▸ hc)
                  subst hbc
                  rw [hctr]
                  refine ⟨[ring r], .atomic .cta .release, by simpa [repairedRingLaunch] using ringRoster_ring r, by simp, by simp [Launch.initialCount, repairedRingLaunch], by simp [syncBumpEmit], ?_, ?_⟩
                  · simp [syncBumpEmit, Event.bump?] at hb; subst hb; rfl
                  · rw [hact0]
                    rcases hst with rfl | rfl
                    · exact Or.inl harr
                    · right
                      refine ⟨.atomic .cta .acquire, ?_⟩
                      have harr1 : Trace.arrivals c1.trace (ring r) (.phase (ringCta r) 0) = 1 := harr
                      rw [harr1]; simpa [syncWaitEmit] using hpw1 rfl
                · obtain ⟨hctr, hst, rfl, rfl⟩ := hwait c cmp n m hw hc
                  rw [hctr] at hros ⊢
                  simp only [repairedRingLaunch, ringRoster_ring] at hros
                  cases hros
                  rw [hact0]
                  rcases hst with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
                  · exact ⟨by simp, rfl, by rw [harr]; decide, by simp [harr, stageArrivals]⟩
                  · exact ⟨by simp, rfl, by rw [harr]; decide, by simp [harr, stageArrivals]⟩
              · have hne : ∀ r, a0 ≠ ring r := fun r hEq => hr ⟨r, hEq⟩
                obtain ⟨hnb, hnw, _⟩ := hother0 hne
                exact ⟨fun b hb hbc => (hnb b hb (hbc ▸ hc)).elim,
                  fun cmp n m _ hw _ => (hnw c cmp n m hw hc).elim⟩
            have hArrOther : ∀ r, a0 ≠ ring r →
                Trace.arrivals m1.trace (ring r) (.phase (ringCta r) 0) =
                  Trace.arrivals c1.trace (ring r) (.phase (ringCta r) 0) := by
              intro r hne
              rw [htr, trace_arrivals_append_one, hact0]
              simp [hne]
            refine {
              ownerEq := fun occ hm a hp => by
                rw [hhist] at hm
                rcases List.mem_append.mp hm with hm | hm
                · exact h.ownerEq occ hm a hp
                · rw [List.mem_singleton.mp hm] at hp ⊢
                  simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; exact hact0
              waitingSelf := fun a e es k hpc => by
                by_cases ha : a = a0
                · subst ha; simp [Function.update_self] at hpc
                · simp only [Function.update_of_ne ha] at hpc
                  obtain ⟨hes, hae, hwr, hwo⟩ := h.waitingSelf a e es k hpc
                  refine ⟨hes, hae, fun r hr => ?_, hwo⟩
                  obtain ⟨st, he, hk, harr, hpw1⟩ := hwr r hr
                  refine ⟨st, he, hk, ?_, fun h1 => ?_⟩
                  · rw [hArrOther r (fun hEq => ha (hr.trans hEq.symm))]; exact harr
                  · rw [htr]; exact List.mem_append_left _ (hpw1 h1)
              readyRing := fun r st hpc => by
                by_cases ha : ring r = a0
                · subst ha
                  simp only [Function.update_self, Option.some.injEq, Dist.Cursor.ready.injEq] at hpc
                  obtain ⟨st0, he0, hk0, harr0, hpw10⟩ := hring0 r rfl
                  rw [hk0] at hpc
                  cases hpc
                  rw [htr, trace_arrivals_append_one, hact0]
                  cases st0 <;> simp [ringStageEmit] at he0 <;> cases he0 <;>
                    simp [RingStage.next, stageArrivals, stagePassedWait1,
                      waitInEmit, waitRedEmit, flatPutEmit, syncBumpEmit, syncWaitEmit,
                      Event.bump?, harr0]
                  all_goals try exact (by simpa [syncWaitEmit] using hpw10 rfl)
                · simp only [Function.update_of_ne ha] at hpc
                  obtain ⟨harr, hpw1⟩ := h.readyRing r st hpc
                  exact ⟨by rw [hArrOther r (Ne.symm ha)]; exact harr,
                    fun h1 => by rw [htr]; exact List.mem_append_left _ (hpw1 h1)⟩
              pendingNoBar := hpendNoBar
              rosterOk := hrost
            }
      | @deliver pre post o _ _ hpend _ _ _ _ _ _ =>
        have hho : o ∈ c1.pending := by rw [hpend]; simp
        have hnoBar : ∀ b, (Event.complete o.transfer).bump? = some b → ¬ b.counter.IsBarrier := by
          intro b hb; exact h.pendingNoBar o hho b hb
        have htr : ∀ m' : DistState, ({ c1 with
          mem := m',
          history := c1.history ++ [.delivered o.owner o.transfer o.start],
          pending := pre ++ post } : Config RPC).trace =
            c1.trace ++ [(o.owner, .complete o.transfer)] := fun _ => by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        have hArrSame : ∀ r,
            Trace.arrivals (c1.trace ++ [(o.owner, .complete o.transfer)]) (ring r) (.phase (ringCta r) 0) =
              Trace.arrivals c1.trace (ring r) (.phase (ringCta r) 0) := by
          intro r
          rw [trace_arrivals_append_one]
          have hnb : (Event.complete o.transfer).bump?.map Bump.counter ≠ some (.phase (ringCta r) 0) := by
            intro hEq
            cases hb : (Event.complete o.transfer).bump? with
            | none => simp [hb] at hEq
            | some b =>
              simp only [hb, Option.map_some, Option.some.injEq] at hEq
              exact hnoBar b hb (by rw [hEq]; trivial)
          simp [hnb]
        refine {
          ownerEq := fun occ hm a hp => by
            rcases List.mem_append.mp hm with hm | hm
            · exact h.ownerEq occ hm a hp
            · rw [List.mem_singleton.mp hm] at hp; simp [Occurrence.program?] at hp
          waitingSelf := fun a e es k hpc => by
            obtain ⟨hes, hae, hwr, hwo⟩ := h.waitingSelf a e es k hpc
            refine ⟨hes, hae, fun r hr => ?_, hwo⟩
            obtain ⟨st, he, hk, harr, hpw1⟩ := hwr r hr
            refine ⟨st, he, hk, ?_, fun h1 => ?_⟩
            · rw [htr, hArrSame r]; exact harr
            · rw [htr]; exact List.mem_append_left _ (hpw1 h1)
          readyRing := fun r st hpc => by
            obtain ⟨harr, hpw1⟩ := h.readyRing r st hpc
            exact ⟨by rw [htr, hArrSame r]; exact harr,
              fun h1 => by rw [htr]; exact List.mem_append_left _ (hpw1 h1)⟩
          pendingNoBar := fun o' ho' b hb =>
            h.pendingNoBar o' (by rw [hpend]; exact (List.mem_append.mp ho').elim (List.mem_append_left _) (fun h2 => List.mem_append_right _ (List.mem_cons_of_mem _ h2))) b hb
          rosterOk := by
            rw [htr]
            apply rosterDiscipline_append_one h.rosterOk
            intro c hc
            exact ⟨fun b hb hbc => (hnoBar b hb (hbc ▸ hc)).elim,
              fun _ _ _ _ hw _ => by cases hw⟩
        }
  exact go hInit run

private theorem sameLocal_ringGuard (r : Fin 4) (st : RingStage) (σ₁ σ₂ : DistState)
    (hl : DistState.SameLocal (ring r) σ₁ σ₂) :
    ringStageGuard r st (σ₁.view (ring r)) ↔ ringStageGuard r st (σ₂.view (ring r)) :=
  ringStageGuard_memFree r st
    (by simpa using congrArg BlockState.regs hl)
    (by simpa using congrArg BlockState.pids hl)
    (by simpa using congrArg BlockState.numPids hl)

/-- Unconditional `SoundLaunch` for the 36-actor `repairedRingLaunch w vals` (`reach := .ownRank`),
including `FootprintSound` of all 15 verbatim-compiled `compiledRingBody` cuts and two-round
`RosterDiscipline` for both CTA-local `__syncthreads()` phase barriers. Zero trust assumptions. -/
theorem repairedRing_sound_launch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    SoundLaunch (repairedRingLaunch w vals) := by
  refine {
    localNext := fun a pc σ τ _ hloc => by
      simp only [repairedRingLaunch] at hloc ⊢
      cases hp : prodLookup a with
      | some _ => cases pc <;> rfl
      | none =>
        cases hr : ringLookup a with
        | some r =>
          have hEq := ringLookup_eq_some hr; subst hEq
          cases pc with
          | ring st =>
            have hloc' : DistState.SameLocal (ring r) σ τ := by
              rw [hp, hr] at hloc
              simpa [repairedRingProg] using hloc
            by_cases hg : ringStageGuard r st (σ.view (ring r))
            · have hg' : ringStageGuard r st (τ.view (ring r)) := (sameLocal_ringGuard r st σ τ hloc').mp hg
              rw [repairedRingProg_next_eq r st σ hg, repairedRingProg_next_eq r st τ hg']
            · have hg' : ¬ ringStageGuard r st (τ.view (ring r)) :=
                fun h2 => hg ((sameLocal_ringGuard r st σ τ hloc').mpr h2)
              rw [repairedRingProg_next_not_guard r st σ hg, repairedRingProg_next_not_guard r st τ hg']
          | _ => rfl
        | none => rfl
    footprints := fun a pc => by
      simp only [repairedRingLaunch]
      cases hp : prodLookup a with
      | some t =>
        rcases t with ⟨r, s, q⟩
        cases pc with
        | prodStore => exact flatProdStoreSeg_footprintSound r s q (vals r s q)
        | _ => exact idleSeg_footprintSound (prod r s q)
      | none =>
        cases hr : ringLookup a with
        | some r =>
          cases pc with
          | ring st =>
            exact guarded_agentProgramLocal_footprintSound (args := ringArgs r) (c := ringCta r)
              (pc := ringCursor r st) (G := ringStageGuard r st) rfl (ringArgs_byteRangeRespects r)
              (sameLocal_ringGuard r st)
              (fun σ hg => by obtain ⟨cut, hprep, _⟩ := ringCursor_prepare r st (σ.view (ring r)) hg; exact ⟨cut, hprep⟩)
              (fun σ _ => ⟨σ.view (ring r), ringCursor_enter r st (σ.view (ring r)), by
                change enterDist (ringArgs r) (ringCursor r st) σ = some (σ.setView (ring r) (σ.view (ring r)))
                rw [enterDist_ring, DistState.setView_view]⟩)
          | _ => exact emptySegment_footprintSound (ring r)
        | none => exact idleSeg_footprintSound a
    pidLength := fun a c hstart hcta => by
      simp only [repairedRingLaunch] at hstart ⊢
      cases hp : prodLookup a with
      | some t =>
        have hEq := prodLookup_eq_some hp; subst hEq
        simp only [prod, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
      | none =>
        rw [hp] at hstart
        cases hr : ringLookup a with
        | some r =>
          have hEq := ringLookup_eq_some hr; subst hEq
          simp only [ring, Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
        | none => rw [hr] at hstart; cases hstart
    groups := fun a pc σ h t k hnext => by
      simp only [repairedRingLaunch] at hnext
      cases hp : prodLookup a with
      | some u =>
        rw [hp] at hnext
        have hEq := prodLookup_eq_some hp; subst hEq
        cases pc <;> simp [flatProdProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; exact agent_within_refl _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; exact agent_within_refl _⟩
      | none =>
        rw [hp] at hnext
        cases hr : ringLookup a with
        | some r =>
          rw [hr] at hnext
          have hEq := ringLookup_eq_some hr; subst hEq
          cases pc with
          | ring st =>
            by_cases hg : ringStageGuard r st (σ.view (ring r))
            · rw [repairedRingProg_next_eq r st σ hg] at hnext
              cases he : ringStageEmit r st with
              | none => rw [he] at hnext; cases hnext
              | some em =>
                rw [he] at hnext
                simp only [Next.emitGroup.injEq] at hnext
                obtain ⟨rfl, rfl, _⟩ := hnext
                have hact : em.actor = ring r := by
                  cases st <;> simp [ringStageEmit] at he <;> cases he <;> rfl
                exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; rw [hact]; exact agent_within_refl _⟩
            · rw [repairedRingProg_next_not_guard r st σ hg] at hnext; cases hnext
          | _ => simp [repairedRingProg] at hnext
        | none => rw [hr] at hnext; cases pc <;> simp [unusedRPCProg] at hnext
    nestedPath := fun _ _ _ run x hx y hy a hpx hpy => by
      have hown := (barrierStateInv_run run).ownerEq
      rw [hown x hx a hpx, hown y hy a hpy]; exact Or.inl (agent_within_refl a)
    uniqueThreadPath := fun _ _ _ run x hx y hy c g t hox hoy a b hpx hpy => by
      have hown := (barrierStateInv_run run).ownerEq
      have h1 := hown x hx a hpx; have h2 := hown y hy b hpy
      rw [hox] at h1; rw [hoy] at h2; exact h1.symm.trans h2
    rosters := fun _ _ _ run => (barrierStateInv_run run).rosterOk
  }

#axiomsClean repairedRing_sound_launch

/--
info: Trust assumptions used by repairedRing_sound_launch:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_sound_launch

end
end VeriTile.Bench.T08.K21RepairedRingLaunch

