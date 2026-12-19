import bench.equiv.moe_reduce_rs.Equiv
import bench.tilelang.moe.moe_reduce_rs_proof.Negative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.17 (`#196`): Negative Controls for `Triton-distributed D4 ≡ TileScale moe_reduce_rs`

Four must-fail negative controls showing the equivalence and safety statements genuinely reject
synchronization, mapping, and reduction-order defects:

1. **Device-scope downgrade (`scopeDowngrade_breaks_safe_crossFrontend`):**
   Downgrading TileScale's cross-rank scope from `.sys` to `.gpu` fails static S5
   `scopeConsistent`, breaks `DRF` / `Safe`, and refutes safe cross-frontend equivalence against
   Triton-distributed Distributed.
2. **Wrong rank/chunk mapping (`wrongChunk_not_distEquiv`, `wrongChunk_not_crossFrontendEquiv`):**
   Swapping rank `0` and rank `1` chunks (`swappedVals`) breaks both raw `DistEquiv` and
   `DistCrossFrontendEquiv` whenever rank `0`'s chunk-0 and chunk-1 sums differ.
3. **Missing cross-rank peer wait (`missingWait_not_distEquiv`, `missingWait_not_crossFrontendEquiv`):**
   Dropping `consWaitPeer` from TileScale (`tsLaunchNoWait`) admits a complete run where rank `0`
   executes `consFinalReduce` before rank `1` scatters, reading rank `1`'s zeroed `symm_reduced_topk`
   slot and refuting raw `DistEquiv` and `DistCrossFrontendEquiv` directly whenever rank `1`'s
   contribution to rank `0`'s token is nonzero.
4. **BF16 reduction-order separation (`bf16_reductionOrder_separates`):**
   Kernel-checked proof (`decide +kernel`) that software nearest-even BF16 addition is
   non-associative (`((256 + 1) + 1) = 256 ≠ 258 = (256 + (1 + 1))`), motivating explicit
   reduction-order agreement (`sharedRankOrder` / `Proof.tsSlotOrder`).
-/

namespace VeriTile.Bench.Equiv.MoeReduceRS

open VeriTile VeriTile.Triton VeriTile.Triton.FP VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.TileScale.MoeReduceRS
open scoped BigOperators

noncomputable section

/-! ## 1. Negative Control 1: Device-Scope Downgrade (`sys → gpu`) Breaks Safe Equivalence -/

/-- Downgrading TileScale's cross-rank `symm_ready` handshake from `.sys` to `.gpu` fails static
S5 `scopeConsistent`, breaks `DRF`, and refutes safe cross-frontend equivalence with
Triton-distributed D4, for every `reachD, reachTS`, `wD, wTS`, `vals`, and `SharedClearedFlags s₀`. -/
theorem scopeDowngrade_breaks_safe_crossFrontend (reachD reachTS : ShmemReach)
    (wD wTS : CellWrites) (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀) :
    scopeConsistent reachTS (Proof.tsReliances .gpu .gpu) = Bool.false ∧
    ¬ DRF (Proof.tsLaunch .gpu Bool.true reachTS wTS vals) s₀ ∧
    ¬ (Safe (Distributed.launch Bool.true reachD wD vals) s₀ ∧
       Safe (Proof.tsLaunch .gpu Bool.true reachTS wTS vals) s₀ ∧
       DistCrossFrontendEquiv (tritonDistMoEProjection reachD wD)
         (tileScaleMoEProjection .gpu Bool.true reachTS wTS) vals vals s₀) := by
  refine ⟨Proof.tsScopeConsistent_gpu_fails reachTS |>.1,
    Proof.ts_scope_downgrade_not_drf reachTS wTS vals s₀ hClr.2,
    fun h => Proof.ts_scope_downgrade_not_safe reachTS wTS vals s₀ hClr.2 h.2.1⟩

/-! ## 2. Negative Control 2: Wrong Rank/Chunk Mapping Breaks Raw `DistEquiv` & `DistCrossFrontendEquiv` -/

/-- Swap token chunks `0 ↔ 1` (models a wrong rank/chunk mapping where rank `r` reduces
`otherRank r`'s token chunk). -/
def swappedVals (vals : MoEInput) : MoEInput :=
  fun src tok slot col => vals src (Proof.otherRank tok) slot col

/-- Wrong rank/chunk mapping breaks raw `DistEquiv` against Triton-distributed D4 whenever
rank `0`'s true output at column `0` differs from rank `1`'s true output at column `0`. -/
theorem wrongChunk_not_distEquiv (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀)
    (hDiff :
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder vals 0 (0, 0) ≠
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder (swappedVals vals) 0 (0, 0)) :
    ¬ DistEquiv (Distributed.launch Bool.true reachD wD vals)
        (Proof.tsLaunch .sys Bool.true reachTS wTS (swappedVals vals)) s₀ observeSharedOutputs := by
  intro hEq
  obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := Distributed.d4_completes reachD wD vals s₀ hClr.1
  have hOutD : CompleteOutput (Distributed.launch Bool.true reachD wD vals) s₀ observeSharedOutputs
      (observeSharedOutputs fD.mem.cell) := ⟨schedD, fD, hRunD, hDoneD, rfl⟩
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, hObsEq⟩ := (hEq _).mp hOutD
  have hCell00 : fTS.mem.cell (Proof.outAddr 0 0) = fD.mem.cell (Distributed.outAddr 0 0) :=
    congrFun hObsEq ⟨0, by decide⟩
  have hPostD := (Distributed.d4_post hClr.1 hRunD hDoneD).1 0 0
  have hPostTS := (Proof.ts_post hClr.2 hRunTS hDoneTS).1 0 0
  rw [hPostTS, hPostD] at hCell00
  have hValEq :
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder (swappedVals vals) 0 (0, 0) =
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder vals 0 (0, 0) := by
    have h := congrArg bf16RealVal hCell00
    simp [bf16RealVal, Proof.readBF16Real?, MemCell.readAs, MemCell.of] at h
    exact h
  exact hDiff hValEq.symm

/-- Wrong rank/chunk mapping breaks V2.2 `DistCrossFrontendEquiv` directly. -/
theorem wrongChunk_not_crossFrontendEquiv (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀)
    (hDiff :
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder vals 0 (0, 0) ≠
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder (swappedVals vals) 0 (0, 0)) :
    ¬ DistCrossFrontendEquiv (tritonDistMoEProjection reachD wD)
        (tileScaleMoEProjection .sys Bool.true reachTS wTS) vals (swappedVals vals) s₀ := by
  intro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hEq⟩
  simp [tritonDistMoEProjection, tileScaleMoEProjection] at hl₁ hl₂
  subst hl₁; subst hl₂
  exact wrongChunk_not_distEquiv reachD reachTS wD wTS vals s₀ hClr hDiff hEq

/-! ## 3. Negative Control 3: Dropped Cross-Rank Peer Wait Breaks Raw `DistEquiv` & `DistCrossFrontendEquiv` -/

/-- Defective TileScale consumer program that drops `consWaitPeer` and proceeds directly from
`consScatter` → `consPubReadyEmit` → `consFinalReduce` without waiting for the peer rank's scatter. -/
def consProgNoWait (r : Fin 2) : AgentProgram Proof.PC where
  segment
    | .consWaitFlag => Proof.idleSeg (Proof.tsCons r)
    | .consScatter => Proof.consScatterSeg r
    | .consWaitPeer => Proof.idleSeg (Proof.tsCons r)
    | .consFinalReduce => Proof.consFinalReduceSeg r
    | _ => Proof.idleSeg (Proof.tsCons r)
  next
    | .consWaitFlag, _ => .emitGroup (Proof.consWaitFlagEmit r) [] (fun _ => .consScatter)
    | .consScatter, _ => .emitGroup (Proof.consPubReadyEmit .sys r) [] (fun _ => .consFinalReduce)
    | .consWaitPeer, _ => .finish
    | .consFinalReduce, _ => .finish
    | _, _ => .finish

/-- Defective TileScale launch with `consWaitPeer` dropped from every consumer rank. -/
def tsLaunchNoWait (reach : ShmemReach) (w : CellWrites) (vals : MoEInput) : Launch Proof.PC where
  program a :=
    match Proof.prodLookup a with
    | some (r, s) => Proof.prodProg Bool.true r s vals
    | none =>
      match Proof.consLookup a with
      | some r => consProgNoWait r
      | none => Proof.otherProg a
  start a :=
    match Proof.prodLookup a with
    | some _ => some .prodStore
    | none =>
      match Proof.consLookup a with
      | some _ => some .consWaitFlag
      | none => none
  symm := Proof.isSymm
  reach := reach
  gridRank := fun _ => 2
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

/-- Frontend semantics adapter for the dropped-wait TileScale launch. -/
def tileScaleNoWaitFrontend (reach : ShmemReach) (w : CellWrites) :
    DistFrontendSemantics MoEInput where
  outputs _ := sharedOutAddrs
  complete vals s mem :=
    ∃ sched final,
      Run (tsLaunchNoWait reach w vals) ((tsLaunchNoWait reach w vals).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` for the dropped-wait TileScale launch. -/
def tileScaleNoWaitProjection (reach : ShmemReach) (w : CellWrites) :
    DistSegmentProjection (P := Proof.PC) (tileScaleNoWaitFrontend reach w) where
  lower vals := some (tsLaunchNoWait reach w vals)
  adequate vals l hl s mem := by cases hl; exact Iff.rfl

private theorem nw_prog_prod (reach w vals r s) :
    (tsLaunchNoWait reach w vals).program (Proof.tsProd r s) = Proof.prodProg Bool.true r s vals := by
  simp [tsLaunchNoWait, Proof.prodLookup_prod]

private theorem nw_prog_cons (reach w vals r) :
    (tsLaunchNoWait reach w vals).program (Proof.tsCons r) = consProgNoWait r := by
  simp [tsLaunchNoWait, Proof.prodLookup_cons, Proof.consLookup_cons]

private theorem nw_start_prod (reach w vals r s) :
    (tsLaunchNoWait reach w vals).start (Proof.tsProd r s) = some .prodStore := by
  simp [tsLaunchNoWait, Proof.prodLookup_prod]

private theorem nw_start_cons (reach w vals r) :
    (tsLaunchNoWait reach w vals).start (Proof.tsCons r) = some .consWaitFlag := by
  simp [tsLaunchNoWait, Proof.prodLookup_cons, Proof.consLookup_cons]

private theorem nw_start_other (reach w vals a)
    (hp : ∀ r s, a ≠ Proof.tsProd r s) (hc : ∀ r, a ≠ Proof.tsCons r) :
    (tsLaunchNoWait reach w vals).start a = none :=
  Proof.tsLaunch_start_other .sys Bool.true reach w vals a hp hc

private theorem nw_run_append {P : Type} {l : Launch P} {c0 c1 c2 : Config P}
    {s1 s2 : Schedule} (h1 : Run l c0 s1 c1) (h2 : Run l c1 s2 c2) :
    Run l c0 (s1 ++ s2) c2 := by
  induction h1 with
  | nil _ => exact h2
  | cons hs _ ih => exact .cons hs (ih h2)

private theorem nw_not_inFlight {h : List Occurrence}
    (hNo : ∀ x ∈ h, ∀ t, x.event? ≠ some (x.owner, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro y hy
    rw [List.mem_filterMap] at hy
    obtain ⟨x, hx, hxe⟩ := hy
    have howner : y.1 = x.owner := by
      cases x <;> simp [Occurrence.event?, Occurrence.owner] at hxe ⊢
      · exact (congrArg Prod.fst hxe).symm
      · exact (congrArg Prod.fst hxe).symm
    intro heq
    have hye : y = (x.owner, .initiate t) := Prod.ext howner (by simpa using heq)
    rw [hye] at hxe
    exact hNo x hx t hxe
  simp [Transfer.pending, hzero] at hpos

private theorem nw_acc_local {a : Agent} {p : Addr} {r : Fin 2}
    (hSpace : p.space = .global r.val) (hRank : a.rankOf = r.val) :
    AccessibleAt Proof.isSymm a p := by
  simp [AccessibleAt, Accessible, hSpace, hRank]

private theorem nw_acc_symm (a : Agent) (d src c : Fin 2) :
    AccessibleAt Proof.isSymm a (Proof.symmAddr d src c) := by
  simp [AccessibleAt, Accessible, Proof.symmAddr, Proof.isSymm]

private theorem nw_acc_symmReady (a : Agent) (d src : Fin 2) :
    AccessibleAt Proof.isSymm a (Proof.symmReadyAddr d src) := by
  simp [AccessibleAt, Accessible, Proof.symmReadyAddr, Proof.isSymm]

private theorem nw_within_self (c : Cta) : Agent.within (.cta c) (.cta c) := rfl

private theorem nw_count?_word {l : Launch Proof.PC} {m : Machine} {p : Addr} {n : Nat}
    (h : m.mem.cell p = .of .nat n) : m.count? l.initialCount (.word p) = some n := by
  dsimp [Machine.count?]; rw [h]; rfl

private theorem nw_readBF16_of (x : ℝ) : Proof.readBF16Real? (.of .bf16 (some x)) = some x := by
  simp [Proof.readBF16Real?, MemCell.readAs, MemCell.of]

private theorem nw_applyWrites_not_mem (s : DistState) (ws : List (Addr × MemCell)) {p : Addr}
    (h : p ∉ ws.map Prod.fst) : (Proof.applyWrites s ws).cell p = s.cell p :=
  Proof.applyWrites_cell_not_mem s ws h

private theorem nw_fin2 (x : Fin 2) : x = 0 ∨ x = 1 := by fin_cases x <;> simp

/-- Helper: execute ONE rank `r` all the way to completion (`prod r 0`, `prod r 1`, `cons r` all
at `pc = none`) inside `tsLaunchNoWait`, reading whatever BF16 values `peerS col` are currently
in `symmAddr r (otherRank r) col` when `cons r` runs `consFinalReduce` without waiting! -/
private theorem nw_run_rank_complete {reach : ShmemReach} {w : CellWrites} {vals : MoEInput}
    {c0 : Config Proof.PC} {r : Fin 2} {peerS : Fin 2 → ℝ}
    (hPend : c0.pending = [])
    (hNo : ∀ x ∈ c0.history, ∀ t, x.event? ≠ some (x.owner, .initiate t))
    (hP0 : c0.pc (Proof.tsProd r 0) = some (.ready .prodStore))
    (hP1 : c0.pc (Proof.tsProd r 1) = some (.ready .prodStore))
    (hC : c0.pc (Proof.tsCons r) = some (.ready .consWaitFlag))
    (hCnt : c0.mem.cell (Proof.cntAddr r) = .of .nat 0)
    (hPeer : ∀ col : Fin 2,
      c0.mem.cell (Proof.symmAddr r (Proof.otherRank r) col) = .of .bf16 (some (peerS col))) :
    ∃ sched cEnd,
      Run (tsLaunchNoWait reach w vals) c0 sched cEnd ∧
      cEnd.pending = [] ∧
      (∀ x ∈ cEnd.history, ∀ t, x.event? ≠ some (x.owner, .initiate t)) ∧
      cEnd.pc (Proof.tsProd r 0) = none ∧
      cEnd.pc (Proof.tsProd r 1) = none ∧
      cEnd.pc (Proof.tsCons r) = none ∧
      (∀ a, a ≠ Proof.tsProd r 0 → a ≠ Proof.tsProd r 1 → a ≠ Proof.tsCons r → cEnd.pc a = c0.pc a) ∧
      (∀ dst col : Fin 2,
        cEnd.mem.cell (Proof.symmAddr dst r col) =
          .of .bf16 (some (Proof.tsSlotOrder.eval (fun slot => vals r dst slot col)))) ∧
      (∀ col : Fin 2,
        cEnd.mem.cell (Proof.outAddr r col) =
          .of .bf16 (some ((Proof.tsRankOrder r (0, col)).eval
            (fun src => if src = r then Proof.tsSlotOrder.eval (fun slot => vals r r slot col)
              else peerS col)))) ∧
      (∀ p : Addr,
        p.region ≠ "gemm_out" → p ≠ Proof.cntAddr r → p ≠ Proof.flagAddr r →
        (∀ d c, p ≠ Proof.symmAddr d r c) → p ≠ Proof.symmReadyAddr (Proof.otherRank r) r →
        (∀ c, p ≠ Proof.outAddr r c) → cEnd.mem.cell p = c0.mem.cell p) := by
  let l := tsLaunchNoWait reach w vals
  -- Step 1: prod r 0 store
  have hS1 : step l c0 (.agent (Proof.tsProd r 0))
      { c0 with
        mem := Proof.applyWrites c0.mem
          [(Proof.gemmAddr r 0 0 0, .of .bf16 (some (vals r 0 0 0))),
           (Proof.gemmAddr r 0 0 1, .of .bf16 (some (vals r 0 0 1))),
           (Proof.gemmAddr r 1 0 0, .of .bf16 (some (vals r 1 0 0))),
           (Proof.gemmAddr r 1 0 1, .of .bf16 (some (vals r 1 0 1)))]
        history := c0.history ++ [.segment (Proof.tsProd r 0) ∅ { p | p ∈ Proof.prodWriteAddrs r 0 }]
        pc := Function.update c0.pc (Proof.tsProd r 0)
          (some (.waiting (Proof.prodRmwEmit Bool.true r 0) [] Proof.prodAfterRmw)) } := by
    have hs := step.segment (l := l) (a := Proof.tsProd r 0) (pc := Proof.PC.prodStore)
      (seg := Proof.prodStoreSeg r 0 vals) hP0 (by rw [nw_prog_prod]; rfl) rfl (by
        intro p hp
        simp only [Proof.prodStoreSeg, Proof.globalPartialSeg, Set.mem_union, Set.mem_empty_iff_false,
          Set.mem_setOf_eq, false_or, Proof.prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with rfl | rfl | rfl | rfl <;>
          exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo _⟩) rfl
    simpa [l, nw_prog_prod, Proof.prodProg, Proof.prodStoreSeg, Proof.globalPartialSeg, Next.cursor] using hs
  set c1 : Config Proof.PC := { c0 with
    mem := Proof.applyWrites c0.mem
      [(Proof.gemmAddr r 0 0 0, .of .bf16 (some (vals r 0 0 0))),
       (Proof.gemmAddr r 0 0 1, .of .bf16 (some (vals r 0 0 1))),
       (Proof.gemmAddr r 1 0 0, .of .bf16 (some (vals r 1 0 0))),
       (Proof.gemmAddr r 1 0 1, .of .bf16 (some (vals r 1 0 1)))]
    history := c0.history ++ [.segment (Proof.tsProd r 0) ∅ { p | p ∈ Proof.prodWriteAddrs r 0 }]
    pc := Function.update c0.pc (Proof.tsProd r 0)
      (some (.waiting (Proof.prodRmwEmit Bool.true r 0) [] Proof.prodAfterRmw)) }
  have hNo1 : ∀ x ∈ c1.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c1, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo x ho t; simp [Occurrence.event?]
  have hCnt1 : c1.mem.cell (Proof.cntAddr r) = .of .nat 0 := by
    rw [show c1.mem.cell (Proof.cntAddr r) = c0.mem.cell (Proof.cntAddr r) from
      nw_applyWrites_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h | h | h | h <;> (have := congrArg Addr.region h; simp [Proof.cntAddr, Proof.gemmAddr] at this))]
    exact hCnt
  -- Step 2: prod r 0 RMW (0 -> 1, loser -> prodFinish)
  have hS2 : step l c1 (.agent (Proof.tsProd r 0))
      { mem := w.put c1.mem (Proof.cntAddr r) (Proof.addOne (c1.mem.cell (Proof.cntAddr r)))
        history := c1.history ++ [.issued (Proof.tsProd r 0) (Proof.prodRmwEmit Bool.true r 0)]
        pending := []
        pc := Function.update c1.pc (Proof.tsProd r 0) (some (.ready .prodFinish)) } := by
    have hFG : FireGroup l (Proof.tsProd r 0) c1.toMachine [Proof.prodRmwEmit Bool.true r 0]
        ⟨w.put c1.mem (Proof.cntAddr r) (Proof.addOne (c1.mem.cell (Proof.cntAddr r))),
         c1.history ++ [.issued (Proof.tsProd r 0) (Proof.prodRmwEmit Bool.true r 0)], []⟩
        [some (c1.mem.cell (Proof.cntAddr r))] := by
      rw [show c1.toMachine = ⟨c1.mem, c1.history, []⟩ from by
        change (⟨c1.mem, c1.history, c0.pending⟩ : Machine) = _; rw [hPend]]
      exact FireGroup.cons
        (by intro k p m hm; simp [Proof.prodRmwEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact nw_acc_local (r := r) rfl rfl)
        (fun k p m _ => nw_not_inFlight hNo1 p)
        (by simp [PendingFence]) (Fire.update _ _ _ _) (FireGroup.nil _)
    have hs := step.fire (l := l) (k := Proof.prodAfterRmw) (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact nw_within_self _) hFG
    have hLoser : Proof.prodAfterRmw [some (c1.mem.cell (Proof.cntAddr r))] = .prodFinish := by rw [hCnt1]; rfl
    simpa [hLoser] using hs
  set c2 : Config Proof.PC := {
    mem := w.put c1.mem (Proof.cntAddr r) (Proof.addOne (c1.mem.cell (Proof.cntAddr r)))
    history := c1.history ++ [.issued (Proof.tsProd r 0) (Proof.prodRmwEmit Bool.true r 0)]
    pending := []
    pc := Function.update c1.pc (Proof.tsProd r 0) (some (.ready .prodFinish)) }
  have hNo2 : ∀ x ∈ c2.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c2, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo1 x ho t; simp [Occurrence.event?, Proof.prodRmwEmit]
  -- Step 3: prod r 0 finish -> none
  have hS3 : step l c2 (.agent (Proof.tsProd r 0))
      { c2 with
        history := c2.history ++ [.segment (Proof.tsProd r 0) ∅ ∅]
        pc := Function.update c2.pc (Proof.tsProd r 0) none } := by
    have hs := step.segment (l := l) (a := Proof.tsProd r 0) (pc := Proof.PC.prodFinish)
      (seg := Proof.idleSeg (Proof.tsProd r 0)) (mem := c2.mem) (by simp [c2])
      (by rw [nw_prog_prod]; rfl) rfl (by intro p hp; simp [Proof.idleSeg] at hp) rfl
    simpa [l, nw_prog_prod, Proof.prodProg, Proof.idleSeg, Next.cursor] using hs
  set c3 : Config Proof.PC := { c2 with
    history := c2.history ++ [.segment (Proof.tsProd r 0) ∅ ∅]
    pc := Function.update c2.pc (Proof.tsProd r 0) none }
  have hNo3 : ∀ x ∈ c3.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c3, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo2 x ho t; simp [Occurrence.event?]
  -- Step 4: prod r 1 store
  have hNe01 : Proof.tsProd r 1 ≠ Proof.tsProd r 0 := fun e => by cases (Proof.tsProd_inj e).2
  have hS4 : step l c3 (.agent (Proof.tsProd r 1))
      { c3 with
        mem := Proof.applyWrites c3.mem
          [(Proof.gemmAddr r 0 1 0, .of .bf16 (some (vals r 0 1 0))),
           (Proof.gemmAddr r 0 1 1, .of .bf16 (some (vals r 0 1 1))),
           (Proof.gemmAddr r 1 1 0, .of .bf16 (some (vals r 1 1 0))),
           (Proof.gemmAddr r 1 1 1, .of .bf16 (some (vals r 1 1 1)))]
        history := c3.history ++ [.segment (Proof.tsProd r 1) ∅ { p | p ∈ Proof.prodWriteAddrs r 1 }]
        pc := Function.update c3.pc (Proof.tsProd r 1)
          (some (.waiting (Proof.prodRmwEmit Bool.true r 1) [] Proof.prodAfterRmw)) } := by
    have hpc1 : c3.pc (Proof.tsProd r 1) = some (.ready .prodStore) := by
      simp [c3, c2, c1, Function.update_of_ne hNe01, hP1]
    have hs := step.segment (l := l) (a := Proof.tsProd r 1) (pc := Proof.PC.prodStore)
      (seg := Proof.prodStoreSeg r 1 vals) hpc1 (by rw [nw_prog_prod]; rfl) rfl (by
        intro p hp
        simp only [Proof.prodStoreSeg, Proof.globalPartialSeg, Set.mem_union, Set.mem_empty_iff_false,
          Set.mem_setOf_eq, false_or, Proof.prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with rfl | rfl | rfl | rfl <;>
          exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo3 _⟩) rfl
    simpa [l, nw_prog_prod, Proof.prodProg, Proof.prodStoreSeg, Proof.globalPartialSeg, Next.cursor] using hs
  set c4 : Config Proof.PC := { c3 with
    mem := Proof.applyWrites c3.mem
      [(Proof.gemmAddr r 0 1 0, .of .bf16 (some (vals r 0 1 0))),
       (Proof.gemmAddr r 0 1 1, .of .bf16 (some (vals r 0 1 1))),
       (Proof.gemmAddr r 1 1 0, .of .bf16 (some (vals r 1 1 0))),
       (Proof.gemmAddr r 1 1 1, .of .bf16 (some (vals r 1 1 1)))]
    history := c3.history ++ [.segment (Proof.tsProd r 1) ∅ { p | p ∈ Proof.prodWriteAddrs r 1 }]
    pc := Function.update c3.pc (Proof.tsProd r 1)
      (some (.waiting (Proof.prodRmwEmit Bool.true r 1) [] Proof.prodAfterRmw)) }
  have hNo4 : ∀ x ∈ c4.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c4, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo3 x ho t; simp [Occurrence.event?]
  have hCnt4 : c4.mem.cell (Proof.cntAddr r) = .of .nat 1 := by
    rw [show c4.mem.cell (Proof.cntAddr r) = c3.mem.cell (Proof.cntAddr r) from
      nw_applyWrites_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h | h | h | h <;> (have := congrArg Addr.region h; simp [Proof.cntAddr, Proof.gemmAddr] at this))]
    dsimp only [c3, c2]; rw [w.read_same, hCnt1]; rfl
  -- Step 5: prod r 1 RMW (1 -> 2, winner -> prodFlag)
  have hS5 : step l c4 (.agent (Proof.tsProd r 1))
      { mem := w.put c4.mem (Proof.cntAddr r) (Proof.addOne (c4.mem.cell (Proof.cntAddr r)))
        history := c4.history ++ [.issued (Proof.tsProd r 1) (Proof.prodRmwEmit Bool.true r 1)]
        pending := []
        pc := Function.update c4.pc (Proof.tsProd r 1) (some (.ready .prodFlag)) } := by
    have hFG : FireGroup l (Proof.tsProd r 1) c4.toMachine [Proof.prodRmwEmit Bool.true r 1]
        ⟨w.put c4.mem (Proof.cntAddr r) (Proof.addOne (c4.mem.cell (Proof.cntAddr r))),
         c4.history ++ [.issued (Proof.tsProd r 1) (Proof.prodRmwEmit Bool.true r 1)], []⟩
        [some (c4.mem.cell (Proof.cntAddr r))] :=
      FireGroup.cons
        (by intro k p m hm; simp [Proof.prodRmwEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact nw_acc_local (r := r) rfl rfl)
        (fun k p m _ => nw_not_inFlight hNo4 p)
        (by simp [c4, c3, c2, PendingFence]) (Fire.update _ _ _ _) (FireGroup.nil _)
    have hs := step.fire (l := l) (k := Proof.prodAfterRmw) (by simp [c4]) (by intro x hx; simp at hx; subst hx; exact nw_within_self _) hFG
    have hWin : Proof.prodAfterRmw [some (c4.mem.cell (Proof.cntAddr r))] = .prodFlag := by rw [hCnt4]; rfl
    simpa [hWin] using hs
  set c5 : Config Proof.PC := {
    mem := w.put c4.mem (Proof.cntAddr r) (Proof.addOne (c4.mem.cell (Proof.cntAddr r)))
    history := c4.history ++ [.issued (Proof.tsProd r 1) (Proof.prodRmwEmit Bool.true r 1)]
    pending := []
    pc := Function.update c4.pc (Proof.tsProd r 1) (some (.ready .prodFlag)) }
  have hNo5 : ∀ x ∈ c5.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c5, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo4 x ho t; simp [Occurrence.event?, Proof.prodRmwEmit]
  -- Step 6: prod r 1 flagIdle
  have hS6 : step l c5 (.agent (Proof.tsProd r 1))
      { c5 with
        history := c5.history ++ [.segment (Proof.tsProd r 1) ∅ ∅]
        pc := Function.update c5.pc (Proof.tsProd r 1) (some (.waiting (Proof.prodFlagEmit r 1) [] (fun _ => .prodReset))) } := by
    have hs := step.segment (l := l) (a := Proof.tsProd r 1) (pc := Proof.PC.prodFlag)
      (seg := Proof.idleSeg (Proof.tsProd r 1)) (mem := c5.mem) (by simp [c5])
      (by rw [nw_prog_prod]; rfl) rfl (by intro p hp; simp [Proof.idleSeg] at hp) rfl
    simpa [l, nw_prog_prod, Proof.prodProg, Proof.idleSeg, Next.cursor] using hs
  set c6 : Config Proof.PC := { c5 with
    history := c5.history ++ [.segment (Proof.tsProd r 1) ∅ ∅]
    pc := Function.update c5.pc (Proof.tsProd r 1) (some (.waiting (Proof.prodFlagEmit r 1) [] (fun _ => .prodReset))) }
  have hNo6 : ∀ x ∈ c6.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c6, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo5 x ho t; simp [Occurrence.event?]
  -- Step 7: prod r 1 flagEmit
  have hS7 : step l c6 (.agent (Proof.tsProd r 1))
      { mem := w.put c6.mem (Proof.flagAddr r) (.of .nat 1)
        history := c6.history ++ [.issued (Proof.tsProd r 1) (Proof.prodFlagEmit r 1)]
        pending := []
        pc := Function.update c6.pc (Proof.tsProd r 1) (some (.ready .prodReset)) } := by
    have hFG : FireGroup l (Proof.tsProd r 1) c6.toMachine [Proof.prodFlagEmit r 1]
        ⟨w.put c6.mem (Proof.flagAddr r) (.of .nat 1),
         c6.history ++ [.issued (Proof.tsProd r 1) (Proof.prodFlagEmit r 1)], []⟩ [none] :=
      FireGroup.cons
        (by intro k p m hm; simp [Proof.prodFlagEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact nw_acc_local (r := r) rfl rfl)
        (fun k p m _ => nw_not_inFlight hNo6 p)
        (by simp [c6, c5, PendingFence]) (Fire.store _ _ _ _) (FireGroup.nil _)
    exact step.fire (l := l) (k := fun _ => .prodReset) (by simp [c6]) (by intro x hx; simp at hx; subst hx; exact nw_within_self _) hFG
  set c7 : Config Proof.PC := {
    mem := w.put c6.mem (Proof.flagAddr r) (.of .nat 1)
    history := c6.history ++ [.issued (Proof.tsProd r 1) (Proof.prodFlagEmit r 1)]
    pending := []
    pc := Function.update c6.pc (Proof.tsProd r 1) (some (.ready .prodReset)) }
  have hNo7 : ∀ x ∈ c7.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c7, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo6 x ho t; simp [Occurrence.event?, Proof.prodFlagEmit]
  -- Step 8: prod r 1 resetIdle
  have hS8 : step l c7 (.agent (Proof.tsProd r 1))
      { c7 with
        history := c7.history ++ [.segment (Proof.tsProd r 1) ∅ ∅]
        pc := Function.update c7.pc (Proof.tsProd r 1) (some (.waiting (Proof.prodResetEmit r 1) [] (fun _ => .prodFinish))) } := by
    have hs := step.segment (l := l) (a := Proof.tsProd r 1) (pc := Proof.PC.prodReset)
      (seg := Proof.idleSeg (Proof.tsProd r 1)) (mem := c7.mem) (by simp [c7])
      (by rw [nw_prog_prod]; rfl) rfl (by intro p hp; simp [Proof.idleSeg] at hp) rfl
    simpa [l, nw_prog_prod, Proof.prodProg, Proof.idleSeg, Next.cursor] using hs
  set c8 : Config Proof.PC := { c7 with
    history := c7.history ++ [.segment (Proof.tsProd r 1) ∅ ∅]
    pc := Function.update c7.pc (Proof.tsProd r 1) (some (.waiting (Proof.prodResetEmit r 1) [] (fun _ => .prodFinish))) }
  have hNo8 : ∀ x ∈ c8.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c8, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo7 x ho t; simp [Occurrence.event?]
  -- Step 9: prod r 1 resetEmit
  have hS9 : step l c8 (.agent (Proof.tsProd r 1))
      { mem := w.put c8.mem (Proof.cntAddr r) (.of .nat 0)
        history := c8.history ++ [.issued (Proof.tsProd r 1) (Proof.prodResetEmit r 1)]
        pending := []
        pc := Function.update c8.pc (Proof.tsProd r 1) (some (.ready .prodFinish)) } := by
    have hFG : FireGroup l (Proof.tsProd r 1) c8.toMachine [Proof.prodResetEmit r 1]
        ⟨w.put c8.mem (Proof.cntAddr r) (.of .nat 0),
         c8.history ++ [.issued (Proof.tsProd r 1) (Proof.prodResetEmit r 1)], []⟩ [none] :=
      FireGroup.cons
        (by intro k p m hm; simp [Proof.prodResetEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact nw_acc_local (r := r) rfl rfl)
        (fun k p m _ => nw_not_inFlight hNo8 p)
        (by simp [c8, c7, PendingFence]) (Fire.store _ _ _ _) (FireGroup.nil _)
    exact step.fire (l := l) (k := fun _ => .prodFinish) (by simp [c8]) (by intro x hx; simp at hx; subst hx; exact nw_within_self _) hFG
  set c9 : Config Proof.PC := {
    mem := w.put c8.mem (Proof.cntAddr r) (.of .nat 0)
    history := c8.history ++ [.issued (Proof.tsProd r 1) (Proof.prodResetEmit r 1)]
    pending := []
    pc := Function.update c8.pc (Proof.tsProd r 1) (some (.ready .prodFinish)) }
  have hNo9 : ∀ x ∈ c9.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c9, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo8 x ho t; simp [Occurrence.event?, Proof.prodResetEmit]
  -- Step 10: prod r 1 finish -> none
  have hS10 : step l c9 (.agent (Proof.tsProd r 1))
      { c9 with
        history := c9.history ++ [.segment (Proof.tsProd r 1) ∅ ∅]
        pc := Function.update c9.pc (Proof.tsProd r 1) none } := by
    have hs := step.segment (l := l) (a := Proof.tsProd r 1) (pc := Proof.PC.prodFinish)
      (seg := Proof.idleSeg (Proof.tsProd r 1)) (mem := c9.mem) (by simp [c9])
      (by rw [nw_prog_prod]; rfl) rfl (by intro p hp; simp [Proof.idleSeg] at hp) rfl
    simpa [l, nw_prog_prod, Proof.prodProg, Proof.idleSeg, Next.cursor] using hs
  set c10 : Config Proof.PC := { c9 with
    history := c9.history ++ [.segment (Proof.tsProd r 1) ∅ ∅]
    pc := Function.update c9.pc (Proof.tsProd r 1) none }
  have hNo10 : ∀ x ∈ c10.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c10, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo9 x ho t; simp [Occurrence.event?]
  -- Step 11: cons r waitFlagIdle
  have hS11 : step l c10 (.agent (Proof.tsCons r))
      { c10 with
        history := c10.history ++ [.segment (Proof.tsCons r) ∅ ∅]
        pc := Function.update c10.pc (Proof.tsCons r)
          (some (.waiting (Proof.consWaitFlagEmit r) [] (fun _ => .consScatter))) } := by
    have hpcC : c10.pc (Proof.tsCons r) = some (.ready .consWaitFlag) := by
      simp [c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        Function.update_of_ne (Proof.tsProd_ne_tsCons r 1 r).symm,
        Function.update_of_ne (Proof.tsProd_ne_tsCons r 0 r).symm, hC]
    have hs := step.segment (l := l) (a := Proof.tsCons r) (pc := Proof.PC.consWaitFlag)
      (seg := Proof.idleSeg (Proof.tsCons r)) (mem := c10.mem) hpcC
      (by rw [nw_prog_cons]; rfl) rfl (by intro p hp; simp [Proof.idleSeg] at hp) rfl
    simpa [l, nw_prog_cons, consProgNoWait, Proof.idleSeg, Next.cursor] using hs
  set c11 : Config Proof.PC := { c10 with
    history := c10.history ++ [.segment (Proof.tsCons r) ∅ ∅]
    pc := Function.update c10.pc (Proof.tsCons r)
      (some (.waiting (Proof.consWaitFlagEmit r) [] (fun _ => .consScatter))) }
  have hNo11 : ∀ x ∈ c11.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c11, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo10 x ho t; simp [Occurrence.event?]
  -- Step 12: cons r waitFlagEmit
  have hFlag11 : c11.mem.cell (Proof.flagAddr r) = .of .nat 1 := by
    change (w.put (w.put c6.mem (Proof.flagAddr r) (.of .nat 1)) (Proof.cntAddr r) _).cell (Proof.flagAddr r) = _
    rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [Proof.flagAddr, Proof.cntAddr] at this),
        w.read_same]
  have hS12 : step l c11 (.agent (Proof.tsCons r))
      { mem := c11.mem
        history := c11.history ++ [.issued (Proof.tsCons r) (Proof.consWaitFlagEmit r)]
        pending := []
        pc := Function.update c11.pc (Proof.tsCons r) (some (.ready .consScatter)) } := by
    have hFG : FireGroup l (Proof.tsCons r) c11.toMachine [Proof.consWaitFlagEmit r]
        ⟨c11.mem, c11.history ++ [.issued (Proof.tsCons r) (Proof.consWaitFlagEmit r)], []⟩
        [some (.of .nat 1)] :=
      FireGroup.cons
        (by intro k p m hm; simp [Proof.consWaitFlagEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact nw_acc_local (r := r) rfl rfl)
        (fun k p m _ => nw_not_inFlight hNo11 p)
        (by simp [c11, c10, c9, PendingFence]) (Fire.wait _ _ _ _ _ 1 (nw_count?_word hFlag11) rfl) (FireGroup.nil _)
    exact step.fire (l := l) (k := fun _ => .consScatter) (by simp [c11]) (by intro x hx; simp at hx; subst hx; exact nw_within_self _) hFG
  set c12 : Config Proof.PC := {
    mem := c11.mem
    history := c11.history ++ [.issued (Proof.tsCons r) (Proof.consWaitFlagEmit r)]
    pending := []
    pc := Function.update c11.pc (Proof.tsCons r) (some (.ready .consScatter)) }
  have hNo12 : ∀ x ∈ c12.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c12, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo11 x ho t; simp [Occurrence.event?, Proof.consWaitFlagEmit]
  -- Step 13: cons r scatter (skips consWaitPeer -> emits consPubReadyEmit -> consFinalReduce!)
  have hGemm12 : ∀ tok slot col : Fin 2,
      c12.mem.cell (Proof.gemmAddr r tok slot col) = .of .bf16 (some (vals r tok slot col)) := by
    intro tok slot col
    have hneF : Proof.gemmAddr r tok slot col ≠ Proof.flagAddr r := fun e => by have := congrArg Addr.region e; simp [Proof.gemmAddr, Proof.flagAddr] at this
    have hneC : Proof.gemmAddr r tok slot col ≠ Proof.cntAddr r := fun e => by have := congrArg Addr.region e; simp [Proof.gemmAddr, Proof.cntAddr] at this
    change (w.put (w.put (w.put c4.mem (Proof.cntAddr r) _) (Proof.flagAddr r) _) (Proof.cntAddr r) _).cell _ = _
    rw [w.read_other _ _ _ _ hneC, w.read_other _ _ _ _ hneF, w.read_other _ _ _ _ hneC]
    rcases nw_fin2 slot with rfl | rfl
    · rw [show c4.mem.cell (Proof.gemmAddr r tok 0 col) = c3.mem.cell (Proof.gemmAddr r tok 0 col) from
        nw_applyWrites_not_mem _ _ (by
          intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with h | h | h | h <;> cases (Proof.gemmAddr_inj h).2.2.1)]
      change (w.put c1.mem (Proof.cntAddr r) _).cell _ = _
      rw [w.read_other _ _ _ _ hneC]
      change ((((c0.mem.putCell (Proof.gemmAddr r 0 0 0) _).putCell (Proof.gemmAddr r 0 0 1) _).putCell
        (Proof.gemmAddr r 1 0 0) _).putCell (Proof.gemmAddr r 1 0 1) _).cell (Proof.gemmAddr r tok 0 col) = _
      rcases nw_fin2 tok with rfl | rfl <;> rcases nw_fin2 col with rfl | rfl
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.2.2),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.2.2), DistState.cell_putCell]
      · rw [DistState.cell_putCell]
    · change ((((c3.mem.putCell (Proof.gemmAddr r 0 1 0) _).putCell (Proof.gemmAddr r 0 1 1) _).putCell
        (Proof.gemmAddr r 1 1 0) _).putCell (Proof.gemmAddr r 1 1 1) _).cell (Proof.gemmAddr r tok 1 col) = _
      rcases nw_fin2 tok with rfl | rfl <;> rcases nw_fin2 col with rfl | rfl
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.2.2),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.1),
            DistState.cell_putCell]
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.gemmAddr_inj e).2.2.2), DistState.cell_putCell]
      · rw [DistState.cell_putCell]
  have hS13 : step l c12 (.agent (Proof.tsCons r))
      { c12 with
        mem := Proof.applyWrites c12.mem
          [(Proof.symmAddr 0 r 0, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 0 0 0, vals r 0 1 0]))),
           (Proof.symmAddr 0 r 1, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 0 0 1, vals r 0 1 1]))),
           (Proof.symmAddr 1 r 0, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 1 0 0, vals r 1 1 0]))),
           (Proof.symmAddr 1 r 1, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 1 0 1, vals r 1 1 1])))]
        history := c12.history ++ [.segment (Proof.tsCons r) { p | p ∈ Proof.consScatterReadAddrs r } { p | p ∈ Proof.consScatterWriteAddrs r }]
        pc := Function.update c12.pc (Proof.tsCons r)
          (some (.waiting (Proof.consPubReadyEmit .sys r) [] (fun _ => .consFinalReduce))) } := by
    have hrun : (Proof.consScatterSeg r).run c12.mem = some (Proof.applyWrites c12.mem
        [(Proof.symmAddr 0 r 0, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 0 0 0, vals r 0 1 0]))),
         (Proof.symmAddr 0 r 1, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 0 0 1, vals r 0 1 1]))),
         (Proof.symmAddr 1 r 0, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 1 0 0, vals r 1 1 0]))),
         (Proof.symmAddr 1 r 1, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 1 0 1, vals r 1 1 1])))]) := by
      unfold Proof.consScatterSeg Proof.globalPartialSeg Proof.consScatterReadAddrs
      simp only [List.map_cons, List.map_nil, hGemm12, nw_readBF16_of, Option.map_some]
    have hs := step.segment (l := l) (a := Proof.tsCons r) (pc := Proof.PC.consScatter)
      (seg := Proof.consScatterSeg r) (by simp [c12]) (by rw [nw_prog_cons]; rfl) rfl (by
        intro p hp
        simp only [Proof.consScatterSeg, Proof.globalPartialSeg, Set.mem_union, Set.mem_setOf_eq,
          Proof.consScatterReadAddrs, Proof.consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) | (rfl | rfl | rfl | rfl)
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo12 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo12 _⟩) hrun
    simpa [l, nw_prog_cons, consProgNoWait, Next.cursor] using hs
  set c13 : Config Proof.PC := { c12 with
    mem := Proof.applyWrites c12.mem
      [(Proof.symmAddr 0 r 0, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 0 0 0, vals r 0 1 0]))),
       (Proof.symmAddr 0 r 1, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 0 0 1, vals r 0 1 1]))),
       (Proof.symmAddr 1 r 0, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 1 0 0, vals r 1 1 0]))),
       (Proof.symmAddr 1 r 1, .of .bf16 (some (Proof.tsSlotOrder.eval ![vals r 1 0 1, vals r 1 1 1])))]
    history := c12.history ++ [.segment (Proof.tsCons r) { p | p ∈ Proof.consScatterReadAddrs r } { p | p ∈ Proof.consScatterWriteAddrs r }]
    pc := Function.update c12.pc (Proof.tsCons r)
      (some (.waiting (Proof.consPubReadyEmit .sys r) [] (fun _ => .consFinalReduce))) }
  have hNo13 : ∀ x ∈ c13.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c13, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo12 x ho t; simp [Occurrence.event?]
  -- Step 14: cons r pubReadyEmit -> consFinalReduce directly!
  have hS14 : step l c13 (.agent (Proof.tsCons r))
      { mem := w.put c13.mem (Proof.symmReadyAddr (Proof.otherRank r) r) (.of .nat 1)
        history := c13.history ++ [.issued (Proof.tsCons r) (Proof.consPubReadyEmit .sys r)]
        pending := []
        pc := Function.update c13.pc (Proof.tsCons r) (some (.ready .consFinalReduce)) } := by
    have hFG : FireGroup l (Proof.tsCons r) c13.toMachine [Proof.consPubReadyEmit .sys r]
        ⟨w.put c13.mem (Proof.symmReadyAddr (Proof.otherRank r) r) (.of .nat 1),
         c13.history ++ [.issued (Proof.tsCons r) (Proof.consPubReadyEmit .sys r)], []⟩ [none] :=
      FireGroup.cons
        (by intro k p m hm; simp [Proof.consPubReadyEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact nw_acc_symmReady _ _ _)
        (fun k p m _ => nw_not_inFlight hNo13 p)
        (by simp [c13, c12, PendingFence]) (Fire.store _ _ _ _) (FireGroup.nil _)
    exact step.fire (l := l) (k := fun _ => .consFinalReduce) (by simp [c13]) (by intro x hx; simp at hx; subst hx; exact nw_within_self _) hFG
  set c14 : Config Proof.PC := {
    mem := w.put c13.mem (Proof.symmReadyAddr (Proof.otherRank r) r) (.of .nat 1)
    history := c13.history ++ [.issued (Proof.tsCons r) (Proof.consPubReadyEmit .sys r)]
    pending := []
    pc := Function.update c13.pc (Proof.tsCons r) (some (.ready .consFinalReduce)) }
  have hNo14 : ∀ x ∈ c14.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c14, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo13 x ho t; simp [Occurrence.event?, Proof.consPubReadyEmit]
  -- Helper frame from c0 to c14 for non-rank-r-written cells
  have hFrame14 : ∀ p : Addr,
      p.region ≠ "gemm_out" → p ≠ Proof.cntAddr r → p ≠ Proof.flagAddr r →
      (∀ d c, p ≠ Proof.symmAddr d r c) → p ≠ Proof.symmReadyAddr (Proof.otherRank r) r →
      c14.mem.cell p = c0.mem.cell p := by
    intro p hpG hpC hpF hpS hpSR
    change (w.put c13.mem (Proof.symmReadyAddr (Proof.otherRank r) r) _).cell p = _
    rw [w.read_other _ _ _ _ hpSR]
    rw [show c13.mem.cell p = c12.mem.cell p from
      nw_applyWrites_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h | h | h | h
        · exact hpS 0 0 h
        · exact hpS 0 1 h
        · exact hpS 1 0 h
        · exact hpS 1 1 h)]
    change (w.put (w.put (w.put c4.mem (Proof.cntAddr r) _) (Proof.flagAddr r) _) (Proof.cntAddr r) _).cell p = _
    rw [w.read_other _ _ _ _ hpC, w.read_other _ _ _ _ hpF, w.read_other _ _ _ _ hpC]
    rw [show c4.mem.cell p = c3.mem.cell p from
      nw_applyWrites_not_mem _ _ (by
        intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h | h | h | h <;> exact hpG (by rw [h]; rfl))]
    change (w.put c1.mem (Proof.cntAddr r) _).cell p = _
    rw [w.read_other _ _ _ _ hpC]
    exact nw_applyWrites_not_mem _ _ (by
      intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with h | h | h | h <;> exact hpG (by rw [h]; rfl))
  have hSymm14_own : ∀ dst col : Fin 2,
      c14.mem.cell (Proof.symmAddr dst r col) =
        .of .bf16 (some (Proof.tsSlotOrder.eval (fun slot => vals r dst slot col))) := by
    intro dst col
    change (w.put c13.mem (Proof.symmReadyAddr (Proof.otherRank r) r) _).cell (Proof.symmAddr dst r col) = _
    rw [w.read_other _ _ _ _ (fun e => by have := congrArg Addr.region e; simp [Proof.symmAddr, Proof.symmReadyAddr] at this)]
    change ((((c12.mem.putCell (Proof.symmAddr 0 r 0) _).putCell (Proof.symmAddr 0 r 1) _).putCell
      (Proof.symmAddr 1 r 0) _).putCell (Proof.symmAddr 1 r 1) _).cell (Proof.symmAddr dst r col) = _
    rcases nw_fin2 dst with rfl | rfl <;> rcases nw_fin2 col with rfl | rfl
    · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.symmAddr_inj e).1),
          DistState.cell_putCell_ne _ (fun e => by cases (Proof.symmAddr_inj e).1),
          DistState.cell_putCell_ne _ (fun e => by cases (Proof.symmAddr_inj e).2.2),
          DistState.cell_putCell]; rfl
    · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.symmAddr_inj e).1),
          DistState.cell_putCell_ne _ (fun e => by cases (Proof.symmAddr_inj e).1),
          DistState.cell_putCell]; rfl
    · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.symmAddr_inj e).2.2),
          DistState.cell_putCell]; rfl
    · rw [DistState.cell_putCell]; rfl
  let s14 : Fin 2 → Fin 2 → ℝ := fun src col =>
    if src = r then Proof.tsSlotOrder.eval (fun slot => vals r r slot col) else peerS col
  have hSymm14 : ∀ src col : Fin 2, c14.mem.cell (Proof.symmAddr r src col) = .of .bf16 (some (s14 src col)) := by
    intro src col
    by_cases hs : src = r
    · rw [hs]; simp only [s14, ↓reduceIte]; exact hSymm14_own r col
    · simp only [s14, hs, ↓reduceIte]
      have hsOth : src = Proof.otherRank r := (Proof.otherRank_of_ne (Ne.symm hs)).symm
      subst hsOth
      rw [hFrame14 (Proof.symmAddr r (Proof.otherRank r) col)
        (by simp [Proof.symmAddr])
        (fun e => by have := congrArg Addr.region e; simp [Proof.symmAddr, Proof.cntAddr] at this)
        (fun e => by have := congrArg Addr.region e; simp [Proof.symmAddr, Proof.flagAddr] at this)
        (fun d c e => Proof.otherRank_ne r (Proof.symmAddr_inj e).2.1)
        (fun e => by have := congrArg Addr.region e; simp [Proof.symmAddr, Proof.symmReadyAddr] at this)]
      exact hPeer col
  -- Step 15: cons r finalReduce -> none!
  have hS15 : step l c14 (.agent (Proof.tsCons r))
      { c14 with
        mem := Proof.applyWrites c14.mem
          [(Proof.outAddr r 0, .of .bf16 (some ((Proof.tsRankOrder r (0, 0)).eval ![s14 0 0, s14 1 0]))),
           (Proof.outAddr r 1, .of .bf16 (some ((Proof.tsRankOrder r (0, 1)).eval ![s14 0 1, s14 1 1])))]
        history := c14.history ++ [.segment (Proof.tsCons r) { p | p ∈ Proof.consFinalReadAddrs r } { p | p ∈ Proof.consFinalWriteAddrs r }]
        pc := Function.update c14.pc (Proof.tsCons r) none } := by
    have hrun : (Proof.consFinalReduceSeg r).run c14.mem = some (Proof.applyWrites c14.mem
        [(Proof.outAddr r 0, .of .bf16 (some ((Proof.tsRankOrder r (0, 0)).eval ![s14 0 0, s14 1 0]))),
         (Proof.outAddr r 1, .of .bf16 (some ((Proof.tsRankOrder r (0, 1)).eval ![s14 0 1, s14 1 1])))]) := by
      unfold Proof.consFinalReduceSeg Proof.globalPartialSeg Proof.consFinalReadAddrs
      simp only [List.map_cons, List.map_nil, hSymm14, nw_readBF16_of, Option.map_some]
    have hs := step.segment (l := l) (a := Proof.tsCons r) (pc := Proof.PC.consFinalReduce)
      (seg := Proof.consFinalReduceSeg r) (by simp [c14]) (by rw [nw_prog_cons]; rfl) rfl (by
        intro p hp
        simp only [Proof.consFinalReduceSeg, Proof.globalPartialSeg, Set.mem_union, Set.mem_setOf_eq,
          Proof.consFinalReadAddrs, Proof.consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
        rcases hp with (rfl | rfl | rfl | rfl) | (rfl | rfl)
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo14 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo14 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo14 _⟩
        · exact ⟨nw_acc_symm _ _ _ _, nw_not_inFlight hNo14 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo14 _⟩
        · exact ⟨nw_acc_local (r := r) rfl rfl, nw_not_inFlight hNo14 _⟩) hrun
    simpa [l, nw_prog_cons, consProgNoWait, Next.cursor] using hs
  set c15 : Config Proof.PC := { c14 with
    mem := Proof.applyWrites c14.mem
      [(Proof.outAddr r 0, .of .bf16 (some ((Proof.tsRankOrder r (0, 0)).eval ![s14 0 0, s14 1 0]))),
       (Proof.outAddr r 1, .of .bf16 (some ((Proof.tsRankOrder r (0, 1)).eval ![s14 0 1, s14 1 1])))]
    history := c14.history ++ [.segment (Proof.tsCons r) { p | p ∈ Proof.consFinalReadAddrs r } { p | p ∈ Proof.consFinalWriteAddrs r }]
    pc := Function.update c14.pc (Proof.tsCons r) none }
  have hNo15 : ∀ x ∈ c15.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp only [c15, List.mem_append, List.mem_singleton] at hx
    rcases hx with ho | rfl; exact hNo14 x ho t; simp [Occurrence.event?]
  refine ⟨_, c15,
    .cons hS1 (.cons hS2 (.cons hS3 (.cons hS4 (.cons hS5
      (.cons hS6 (.cons hS7 (.cons hS8 (.cons hS9 (.cons hS10
        (.cons hS11 (.cons hS12 (.cons hS13 (.cons hS14 (.cons hS15 (.nil c15))))))))))))))),
    rfl, hNo15,
    by simp [c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3,
         Function.update_of_ne (Proof.tsProd_ne_tsCons r 0 r),
         Function.update_of_ne hNe01.symm],
    by simp [c15, c14, c13, c12, c11, c10,
         Function.update_of_ne (Proof.tsProd_ne_tsCons r 1 r)],
    by simp [c15],
    fun a ha0 ha1 haC => by
      simp [c15, c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1,
        Function.update_of_ne ha0, Function.update_of_ne ha1, Function.update_of_ne haC],
    fun dst col => by
      rw [show c15.mem.cell (Proof.symmAddr dst r col) = c14.mem.cell (Proof.symmAddr dst r col) from
        nw_applyWrites_not_mem _ _ (by
          intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with h | h <;> (have := congrArg Addr.region h; simp [Proof.symmAddr, Proof.outAddr] at this))]
      exact hSymm14_own dst col,
    fun col => by
      change ((c14.mem.putCell (Proof.outAddr r 0) _).putCell (Proof.outAddr r 1) _).cell (Proof.outAddr r col) = _
      rcases nw_fin2 col with rfl | rfl
      · rw [DistState.cell_putCell_ne _ (fun e => by cases (Proof.outAddr_inj e).2), DistState.cell_putCell]; rfl
      · rw [DistState.cell_putCell]; rfl,
    fun p hpG hpC hpF hpS hpSR hpO => by
      rw [show c15.mem.cell p = c14.mem.cell p from
        nw_applyWrites_not_mem _ _ (by
          intro hm; simp only [List.map, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with h | h
          · exact hpO 0 h
          · exact hpO 1 h)]
      exact hFrame14 p hpG hpC hpF hpS hpSR⟩

/-- Dropping `consWaitPeer` from TileScale (`tsLaunchNoWait`) breaks raw `DistEquiv` against
Triton-distributed D4 whenever `symm_reduced_topk` starts zeroed (`0 : ℝ`) and rank `1`'s
contribution to rank `0`'s token (`vals 1 0 0 0 + vals 1 0 1 0`) is nonzero. -/
theorem missingWait_not_distEquiv (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀)
    (hZeroSymm : ∀ col : Fin 2, s₀.cell (Proof.symmAddr 0 1 col) = .of .bf16 (some 0))
    (hNonZero : vals 1 0 0 0 + vals 1 0 1 0 ≠ 0) :
    ¬ DistEquiv (Distributed.launch Bool.true reachD wD vals)
        (tsLaunchNoWait reachTS wTS vals) s₀ observeSharedOutputs := by
  intro hEq
  let l := tsLaunchNoWait reachTS wTS vals
  let c0 := l.initial s₀
  -- Phase 1: run rank 0 completely BEFORE rank 1 runs (reads zeroed symmAddr 0 1 col!)
  obtain ⟨sched0, c15, hRun0, hPend15, hNo15, hP00_15, hP01_15, hC0_15, hPcOther15,
      hSymm15_r0, hOut15_r0, hFrame15⟩ :=
    nw_run_rank_complete (reach := reachTS) (w := wTS) (vals := vals) (c0 := c0) (r := 0)
      (peerS := fun _ => 0) rfl (by intro x hx; cases hx)
      (by simp [c0, l, Launch.initial, nw_start_prod])
      (by simp [c0, l, Launch.initial, nw_start_prod])
      (by simp [c0, l, Launch.initial, nw_start_cons])
      (hClr.2.cntZero 0)
      (fun col => hZeroSymm col)
  -- Phase 2: run rank 1 completely to reach a Complete configuration!
  have hCnt1_15 : c15.mem.cell (Proof.cntAddr 1) = .of .nat 0 := by
    rw [hFrame15 (Proof.cntAddr 1) (by simp [Proof.cntAddr])
      (fun e => by cases Proof.cntAddr_inj e)
      (fun e => by have := congrArg Addr.region e; simp [Proof.cntAddr, Proof.flagAddr] at this)
      (fun d c e => by have := congrArg Addr.region e; simp [Proof.cntAddr, Proof.symmAddr] at this)
      (fun e => by have := congrArg Addr.region e; simp [Proof.cntAddr, Proof.symmReadyAddr] at this)
      (fun c e => by have := congrArg Addr.region e; simp [Proof.cntAddr, Proof.outAddr] at this)]
    exact hClr.2.cntZero 1
  obtain ⟨sched1, c30, hRun1, hPend30, _, hP10_30, hP11_30, hC1_30, hPcOther30,
      _, _, hFrame30⟩ :=
    nw_run_rank_complete (reach := reachTS) (w := wTS) (vals := vals) (c0 := c15) (r := 1)
      (peerS := fun col => Proof.tsSlotOrder.eval (fun slot => vals 0 1 slot col))
      hPend15 hNo15
      (by rw [hPcOther15 _ (fun e => by cases (Proof.tsProd_inj e).1) (fun e => by cases (Proof.tsProd_inj e).1)
            (Proof.tsProd_ne_tsCons 1 0 0)]; simp [c0, l, Launch.initial, nw_start_prod])
      (by rw [hPcOther15 _ (fun e => by cases (Proof.tsProd_inj e).1) (fun e => by cases (Proof.tsProd_inj e).1)
            (Proof.tsProd_ne_tsCons 1 1 0)]; simp [c0, l, Launch.initial, nw_start_prod])
      (by rw [hPcOther15 _ (Proof.tsProd_ne_tsCons 0 0 1).symm (Proof.tsProd_ne_tsCons 0 1 1).symm
            (fun e => by cases Proof.tsCons_inj e)]; simp [c0, l, Launch.initial, nw_start_cons])
      hCnt1_15
      (fun col => hSymm15_r0 1 col)
  have hRun30 : Run l c0 (sched0 ++ sched1) c30 := nw_run_append hRun0 hRun1
  have hDone30 : Complete c30 := by
    refine ⟨fun a => ?_, by rw [hPend30]; intro _ h; cases h⟩
    by_cases hp : ∃ r s, a = Proof.tsProd r s
    · obtain ⟨r, s, rfl⟩ := hp
      rcases nw_fin2 r with rfl | rfl <;> rcases nw_fin2 s with rfl | rfl
      · rw [hPcOther30 _ (fun e => by cases (Proof.tsProd_inj e).1) (fun e => by cases (Proof.tsProd_inj e).1)
            (Proof.tsProd_ne_tsCons 0 0 1)]; exact hP00_15
      · rw [hPcOther30 _ (fun e => by cases (Proof.tsProd_inj e).1) (fun e => by cases (Proof.tsProd_inj e).1)
            (Proof.tsProd_ne_tsCons 0 1 1)]; exact hP01_15
      · exact hP10_30
      · exact hP11_30
    · by_cases hc : ∃ r, a = Proof.tsCons r
      · obtain ⟨r, rfl⟩ := hc
        rcases nw_fin2 r with rfl | rfl
        · rw [hPcOther30 _ (Proof.tsProd_ne_tsCons 1 0 0).symm (Proof.tsProd_ne_tsCons 1 1 0).symm
              (fun e => by cases Proof.tsCons_inj e)]; exact hC0_15
        · exact hC1_30
      · rw [hPcOther30 a (fun e => hp ⟨1, 0, e⟩) (fun e => hp ⟨1, 1, e⟩) (fun e => hc ⟨1, e⟩),
            hPcOther15 a (fun e => hp ⟨0, 0, e⟩) (fun e => hp ⟨0, 1, e⟩) (fun e => hc ⟨0, e⟩)]
        simp [c0, l, Launch.initial, nw_start_other reachTS wTS vals a (fun r s e => hp ⟨r, s, e⟩) (fun r e => hc ⟨r, e⟩)]
  -- By DistEquiv, D4 must have a complete run producing c30's outputs!
  obtain ⟨schedD, fD, hRunD, hDoneD, hObsEq⟩ :=
    (hEq (observeSharedOutputs c30.mem.cell)).mpr ⟨sched0 ++ sched1, c30, hRun30, hDone30, rfl⟩
  have hCell00 : fD.mem.cell (Distributed.outAddr 0 0) = c30.mem.cell (Proof.outAddr 0 0) :=
    congrFun hObsEq ⟨0, by decide⟩
  have hPostD := (Distributed.d4_post hClr.1 hRunD hDoneD).1 0 0
  have hOut00_30 : c30.mem.cell (Proof.outAddr 0 0) = c15.mem.cell (Proof.outAddr 0 0) :=
    hFrame30 (Proof.outAddr 0 0) (by simp [Proof.outAddr])
      (fun e => by have := congrArg Addr.region e; simp [Proof.outAddr, Proof.cntAddr] at this)
      (fun e => by have := congrArg Addr.region e; simp [Proof.outAddr, Proof.flagAddr] at this)
      (fun d c e => by have := congrArg Addr.region e; simp [Proof.outAddr, Proof.symmAddr] at this)
      (fun e => by have := congrArg Addr.region e; simp [Proof.outAddr, Proof.symmReadyAddr] at this)
      (fun c e => by cases (Proof.outAddr_inj e).1)
  rw [hPostD, hOut00_30, hOut15_r0 0] at hCell00
  have hValEq := congrArg bf16RealVal hCell00
  simp [bf16RealVal, Proof.readBF16Real?, MemCell.readAs, MemCell.of] at hValEq
  unfold VeriTile.Bench.MoeReduceRS.Reference.output at hValEq
  rw [reduceScatter_twoRanks] at hValEq
  simp [Proof.tsRankOrder, Proof.tsSlotOrder, ReduceOrder.eval, Fin.sum_univ_two, finProdFinEquiv] at hValEq
  exact hNonZero hValEq

/-- Dropping `consWaitPeer` breaks V2.2 `DistCrossFrontendEquiv` directly. -/
theorem missingWait_not_crossFrontendEquiv (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀)
    (hZeroSymm : ∀ col : Fin 2, s₀.cell (Proof.symmAddr 0 1 col) = .of .bf16 (some 0))
    (hNonZero : vals 1 0 0 0 + vals 1 0 1 0 ≠ 0) :
    ¬ DistCrossFrontendEquiv (tritonDistMoEProjection reachD wD)
        (tileScaleNoWaitProjection reachTS wTS) vals vals s₀ := by
  intro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hEq⟩
  simp [tritonDistMoEProjection, tileScaleNoWaitProjection] at hl₁ hl₂
  subst hl₁; subst hl₂
  exact missingWait_not_distEquiv reachD reachTS wD wTS vals s₀ hClr hZeroSymm hNonZero hEq

/-! ## 4. Negative Control 4: BF16 Reduction-Order Separation -/

/-- Software nearest-even BF16 words for `256` and `1`:
`((256 + 1) + 1)` rounds to `256`, while `(256 + (1 + 1))` evaluates to `258`, proving that
reduction order is an observable distinction in finite-precision BF16 arithmetic. -/
theorem bf16_reductionOrder_separates :
    let w256 := FP.round .bf16 .ieeeValue (256 : Rat) Bool.false
    let w1 := FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
    (FP.add .ieeeValue (FP.add .ieeeValue w256 w1) w1).toRat? = some (256 : Rat) ∧
    (FP.add .ieeeValue w256 (FP.add .ieeeValue w1 w1)).toRat? = some (258 : Rat) ∧
    FP.add .ieeeValue (FP.add .ieeeValue w256 w1) w1 ≠
      FP.add .ieeeValue w256 (FP.add .ieeeValue w1 w1) := by
  decide +kernel

#axiomsClean scopeDowngrade_breaks_safe_crossFrontend
#axiomsClean wrongChunk_not_distEquiv
#axiomsClean wrongChunk_not_crossFrontendEquiv
#axiomsClean missingWait_not_distEquiv
#axiomsClean missingWait_not_crossFrontendEquiv
#axiomsClean bf16_reductionOrder_separates

/--
info: Trust assumptions used by scopeDowngrade_breaks_safe_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions scopeDowngrade_breaks_safe_crossFrontend

/--
info: Trust assumptions used by wrongChunk_not_crossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions wrongChunk_not_crossFrontendEquiv

/--
info: Trust assumptions used by missingWait_not_crossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions missingWait_not_crossFrontendEquiv

/--
info: Trust assumptions used by bf16_reductionOrder_separates:
  none
-/
#guard_msgs in
#print_trust_assumptions bf16_reductionOrder_separates

end
end VeriTile.Bench.Equiv.MoeReduceRS
