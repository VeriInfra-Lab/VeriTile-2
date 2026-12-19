import bench.tilelang.moe.moe_reduce_ar.InvStep
import bench.dist.moe.moe_reduce_ar.Proofs.Reference
import VeriTile.Dist.FiniteRuns
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.22 (`#287`): TileScale `moe_reduce_ar` — Universal S4 + S7 Correctness Proofs (`Proofs.lean`)

Proves the complete all-schedules distributed S4 + S7 correctness judgment for the 6-actor
TileScale `moe_reduce_ar` launch `tsLaunch .sys true reach w vals` under `ClearedTSFlags s₀`,
for arbitrary `reach : ShmemReach`, arbitrary `w : CellWrites`, and arbitrary real post-GEMM
inputs `vals : Inputs` (`Fin 2 → Fin 2 → Fin 2 → ℝ`):

1. `ts_drf`: Data-race freedom on every reachable prefix (zero `CountingEdge`s).
2. `ts_no_fault` & `ts_safe`: Fault freedom and `Safe` on every reachable prefix.
3. `ts_run_length_le`: Closed-form finite-run step bound (`sched.length ≤ 42`) without fairness.
4. `ts_can_complete_from_every_prefix` & `ts_completes`: Universal progress and completion.
5. `TSPost`, `ts_post`, `ts_implements_all`, `ts_moe_reduce_ar`: Every completed run writes
   `VeriTile.Bench.MoeReduceAR.Reference.output tsRankOrder (toRefRows vals) r (0, col)`
   with the **explicit canonical ascending reduction order**
   `tsRankOrder = fun _ _ => .add (.input 0) (.input 1)` (`tsSlotOrder = .add (.input 0) (.input 1)`
   for local top-k slots), guarantees rank-invariance across destination ranks (`outAddr 0 col = outAddr 1 col`),
   self-resets `cntAddr r = 0`, and preserves every non-TS cell.
6. `ts_bf16_exact_coordinate`: Exact nearest-even BF16 arithmetic corollary matching
   `Reference.exact_bf16_coordinate`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceAR.Proof

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR
open scoped BigOperators

noncomputable section

/-! ## 1. `ts_drf`: All-Schedules Data-Race Freedom -/

private theorem mode_atomic_same_rank {a b : Agent} {s s' : Scope} {o o' : MemOrder}
    (hr : a.rankOf = b.rankOf)
    (hs : s = .gpu ∨ s = .sys) (hs' : s' = .gpu ∨ s' = .sys) :
    Mode.AtomicFor a b (.atomic s o) (.atomic s' o') := by
  refine ⟨?_, ?_⟩
  · rcases hs with rfl | rfl
    · simpa [Scope.covers] using hr
    · trivial
  · rcases hs' with rfl | rfl
    · simpa [Scope.covers] using hr
    · trivial

private theorem mode_atomic_sys (a b : Agent) (o o' : MemOrder) :
    Mode.AtomicFor a b (.atomic .sys o) (.atomic .sys o') :=
  ⟨trivial, trivial⟩

/-- Classification of every access that can appear in an `OccKind ph x`. -/
private inductive OccAccessClass (x : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop
  | gemmStore (r s col : Fin 2)
      (hp : p = gemmAddr r s col) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (tsProd r s) ∅ { q | q ∈ prodWriteAddrs r s })
  | gemmLoad (r s col : Fin 2)
      (hp : p = gemmAddr r s col) (hk : k = .load) (hm : m = .plain)
      (hx : x = .segment (tsCons r) { q | q ∈ consLocalReadAddrs r } { q | q ∈ consLocalWriteAddrs r })
  | cntAtomic (r : Fin 2) (o : MemOrder)
      (hp : p = cntAddr r) (hm : m = .atomic .gpu o) (hr : x.owner.rankOf = r.val)
  | flagAtomic (r : Fin 2) (o : MemOrder)
      (hp : p = flagAddr r) (hm : m = .atomic .gpu o) (hr : x.owner.rankOf = r.val)
  | reduceStore (src col : Fin 2)
      (hp : p = reduceAddr src col) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (tsCons src) { q | q ∈ consLocalReadAddrs src } { q | q ∈ consLocalWriteAddrs src })
  | reduceLoad (src dst col : Fin 2)
      (hp : p = reduceAddr src col) (hk : k = .load) (hm : m = .plain)
      (hx : x = .segment (tsCons dst) { q | q ∈ consAllReduceReadAddrs } { q | q ∈ consAllReduceWriteAddrs dst })
  | topkDoneAtomic (dst src : Fin 2) (o : MemOrder)
      (hp : p = topkDoneAddr dst src) (hm : m = .atomic .sys o)
  | outStore (r col : Fin 2)
      (hp : p = outAddr r col) (hk : k = .store) (hm : m = .plain)
      (hx : x = .segment (tsCons r) { q | q ∈ consAllReduceReadAddrs } { q | q ∈ consAllReduceWriteAddrs r })

private theorem occ_access_classify {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x)
    {p : Addr} {k : AccessKind} {m : Mode} (hacc : x.access p k m) :
    OccAccessClass x p k m := by
  cases hk with
  | idle _ => cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | prodStore r s _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
    rcases hacc with rfl | rfl
    · exact .gemmStore r s 0 rfl rfl rfl rfl
    · exact .gemmStore r s 1 rfl rfl rfl rfl
  | prodRmw r s _ =>
    simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .cntAtomic r .acqRel rfl rfl rfl
  | prodFlag r s _ =>
    simp [Occurrence.access, prodFlagEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .flagAtomic r .release rfl rfl rfl
  | prodReset r s _ =>
    simp [Occurrence.access, prodResetEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .cntAtomic r .relaxed rfl rfl rfl
  | consWaitFlag r _ =>
    simp [Occurrence.access, consWaitFlagEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .flagAtomic r .acquire rfl rfl rfl
  | consLocalReduce r _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · simp only [consLocalReadAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
      rcases hacc with rfl | rfl | rfl | rfl
      · exact .gemmLoad r 0 0 rfl rfl rfl rfl
      · exact .gemmLoad r 1 0 rfl rfl rfl rfl
      · exact .gemmLoad r 0 1 rfl rfl rfl rfl
      · exact .gemmLoad r 1 1 rfl rfl rfl rfl
    · simp only [consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
      rcases hacc with rfl | rfl
      · exact .reduceStore r 0 rfl rfl rfl rfl
      · exact .reduceStore r 1 rfl rfl rfl rfl
  | consPubReady r _ =>
    simp [Occurrence.access, consPubReadyEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .topkDoneAtomic (otherRank r) r .release rfl rfl
  | consWaitPeer r _ =>
    simp [Occurrence.access, consWaitPeerEmit, Event.accesses] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .topkDoneAtomic r (otherRank r) .acquire rfl rfl
  | consAllReduce r _ =>
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · simp only [consAllReduceReadAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
      rcases hacc with rfl | rfl | rfl | rfl
      · exact .reduceLoad 0 r 0 rfl rfl rfl rfl
      · exact .reduceLoad 1 r 0 rfl rfl rfl rfl
      · exact .reduceLoad 0 r 1 rfl rfl rfl rfl
      · exact .reduceLoad 1 r 1 rfl rfl rfl rfl
    · simp only [consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hacc
      rcases hacc with rfl | rfl
      · exact .outStore r 0 rfl rfl rfl rfl
      · exact .outStore r 1 rfl rfl rfl rfl

/-- Every pair of conflicting accesses in a reachable history of `tsLaunch .sys true reach w vals`
is either mutually atomic or ordered by `TSHB` (hence signed `HB`). -/
theorem ts_no_race_of_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : TSInvAt vals s₀ ph c) :
    ¬ DataRace (tsLaunch .sys Bool.true reach w vals) c.history := by
  intro ⟨i, j, x, y, p, k, k', m, m', hlt, hx, hy, haccX, haccY, hw, hNotAt, hNotHB⟩
  have hcx := occ_access_classify (hInv.hist_kind i x hx) haccX
  have hcy := occ_access_classify (hInv.hist_kind j y hy) haccY
  have hSameProg : ∀ a, x.program? = some a → y.program? = some a → False := fun a hpx hpy =>
    hNotHB (TSHB.toHB (.po hlt hx hy hpx hpy) p)
  cases hcx with
  | gemmStore r1 s1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | gemmStore r2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, _⟩ := gemmAddr_inj (hp1.symm.trans hp2)
      exact hSameProg (tsProd r1 s1) rfl rfl
    | gemmLoad r2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, _⟩ := gemmAddr_inj (hp1.symm.trans hp2)
      exact hNotHB (TSHB.toHB (hInv.hb_store_localReduce r1 s1 i j hx hy) p)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | gemmLoad r1 s1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | gemmStore r2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, rfl, _⟩ := gemmAddr_inj (hp1.symm.trans hp2)
      have hji := (hInv.hb_store_localReduce r1 s1 j i hy hx).lt; omega
    | gemmLoad r2 s2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2; simp [AccessKind.writes] at hw
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | cntAtomic r1 o1 hp1 hm1 hr1 =>
    subst hm1
    cases hcy with
    | cntAtomic r2 o2 hp2 hm2 hr2 =>
      subst hm2
      have hrEq : r1 = r2 := cntAddr_inj (hp1.symm.trans hp2)
      subst hrEq
      exact hNotAt (mode_atomic_same_rank (hr1.trans hr2.symm) (Or.inl rfl) (Or.inl rfl))
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | flagAtomic r1 o1 hp1 hm1 hr1 =>
    subst hm1
    cases hcy with
    | flagAtomic r2 o2 hp2 hm2 hr2 =>
      subst hm2
      have hrEq : r1 = r2 := flagAddr_inj (hp1.symm.trans hp2)
      subst hrEq
      exact hNotAt (mode_atomic_same_rank (hr1.trans hr2.symm) (Or.inl rfl) (Or.inl rfl))
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | reduceStore src1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | reduceStore src2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, _⟩ := reduceAddr_inj (hp1.symm.trans hp2)
      exact hSameProg (tsCons src1) rfl rfl
    | reduceLoad src2 dst2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, _⟩ := reduceAddr_inj (hp1.symm.trans hp2)
      exact hNotHB (TSHB.toHB (hInv.hb_localReduce_allReduce src1 dst2 i j hx hy) p)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | reduceLoad src1 dst1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | reduceStore src2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, _⟩ := reduceAddr_inj (hp1.symm.trans hp2)
      have hji := (hInv.hb_localReduce_allReduce src1 dst1 j i hy hx).lt; omega
    | reduceLoad src2 dst2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2; simp [AccessKind.writes] at hw
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | topkDoneAtomic d1 src1 o1 hp1 hm1 =>
    subst hm1
    cases hcy with
    | topkDoneAtomic d2 src2 o2 hp2 hm2 =>
      subst hm2
      exact hNotAt (mode_atomic_sys _ _ o1 o2)
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg
  | outStore r1 c1 hp1 hk1 hm1 hx1 =>
    subst hk1 hm1 hx1
    cases hcy with
    | outStore r2 c2 hp2 hk2 hm2 hy2 =>
      subst hk2 hm2 hy2
      obtain ⟨rfl, _⟩ := outAddr_inj (hp1.symm.trans hp2)
      exact hSameProg (tsCons r1) rfl rfl
    | _ =>
      have hreg := congrArg Addr.region (hp1.symm.trans (by assumption))
      simp [gemmAddr, cntAddr, flagAddr, reduceAddr, topkDoneAddr, outAddr] at hreg

/-- Universal data-race freedom (`DRF`) of `tsLaunch .sys true reach w vals`. -/
theorem ts_drf (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    DRF (tsLaunch .sys Bool.true reach w vals) s₀ := by
  intro sched f hRun
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  exact ts_no_race_of_inv hInv

/-! ## 2. `ts_no_fault` and `ts_safe`: Fault Freedom and Safety -/

private theorem occKind_no_initiate {ph : PhaseState} {x : Occurrence} (hk : OccKind ph x) :
    ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
  cases hk <;> intro t <;> simp [Occurrence.event?, prodRmwEmit, prodFlagEmit, prodResetEmit,
    consWaitFlagEmit, consPubReadyEmit, consWaitPeerEmit]

private theorem not_inFlight_of_no_initiate {h : List Occurrence}
    (hNo : ∀ x ∈ h, ∀ t, x.event? ≠ some (x.owner, .initiate t))
    (p : Addr) : ¬ InFlight (h.filterMap Occurrence.event?) p := by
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

private theorem not_inFlight_of_inv {vals s₀ ph c} (hInv : TSInvAt vals s₀ ph c) (p : Addr) :
    ¬ InFlight c.toMachine.trace p :=
  not_inFlight_of_no_initiate (fun x hx => by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    exact occKind_no_initiate (hInv.hist_kind i _ (List.getElem?_eq_getElem hi))) p

private theorem not_pendingFence_of_pending_nil {m : Machine} (hNil : m.pending = [])
    (x : Emission) : ¬ PendingFence m x := by
  simp [PendingFence, hNil]

private theorem acc_local {a : Agent} {p : Addr} {r : Fin 2}
    (hr : a.rankOf = r.val) (hp : p.space = .global r.val) :
    AccessibleAt isSymm a p := by
  simp [AccessibleAt, Accessible, hp, hr]

private theorem acc_reduce_addr (a : Agent) (src col : Fin 2) :
    AccessibleAt isSymm a (reduceAddr src col) := by
  simp [AccessibleAt, Accessible, reduceAddr, isSymm]

private theorem acc_topkDone_addr (a : Agent) (d src : Fin 2) :
    AccessibleAt isSymm a (topkDoneAddr d src) := by
  simp [AccessibleAt, Accessible, topkDoneAddr, isSymm]

private theorem acc_out_addr (a : Agent) (r col : Fin 2) :
    AccessibleAt isSymm a (outAddr r col) := by
  simp [AccessibleAt, Accessible, outAddr, isSymm]

private theorem count?_word_of (l : Launch PC) (m : Machine) (p : Addr) (n : Nat)
    (h : m.mem.cell p = .of .nat n) :
    m.count? l.initialCount (.word p) = some n := by
  dsimp [Machine.count?]; rw [h]; rfl

private theorem agent_within_self_cta (c : Cta) : Agent.within (.cta c) (.cta c) := rfl

private theorem step_idle_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {c : Config PC}
    {a : Agent} {pc : PC}
    (hat : c.pc a = some (.ready pc))
    (hseg : ((tsLaunch .sys Bool.true reach w vals).program a).segment pc = idleSeg a) :
    ∃ next, step (tsLaunch .sys Bool.true reach w vals) c (.agent a) next := by
  refine ⟨_, step.segment (a := a) (pc := pc) (seg := idleSeg a) (mem := c.mem)
    hat hseg.symm rfl ?_ rfl⟩
  intro p hp; simp [idleSeg] at hp

private theorem prod_step_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : TSInvAt vals s₀ ph c)
    (r s : Fin 2) (hNotDone : (ph.stP r s).isDone = Bool.false) :
    ∃ next, step (tsLaunch .sys Bool.true reach w vals) c (.agent (tsProd r s)) next := by
  have hat := hInv.pc_prod r s
  cases hp : ph.stP r s
  · -- p0_store
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    refine ⟨_, step.segment (a := tsProd r s) (pc := .prodStore)
      (seg := prodStoreSeg r s vals) hat (by simp [tsLaunch_prog_prod, prodProg]) rfl ?_ rfl⟩
    intro p hpMem
    simp only [prodStoreSeg, globalPartialSeg, Set.mem_union, Set.mem_empty_iff_false,
      Set.mem_setOf_eq, false_or, prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hpMem
    rcases hpMem with rfl | rfl <;>
      exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
  · -- p1_rmw
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hFG : FireGroup (tsLaunch .sys Bool.true reach w vals) (tsProd r s) c.toMachine
        [prodRmwEmit Bool.true r s] _ _ :=
      FireGroup.cons
        (by intro k p m hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.update _ _ _ _)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- p2_loserFin
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    exact step_idle_exists hat (by simp [tsLaunch_prog_prod, prodProg])
  · rw [hp] at hNotDone; cases hNotDone
  · -- p4_winFlag
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    exact step_idle_exists hat (by simp [tsLaunch_prog_prod, prodProg])
  · -- p5_winFlagEmit
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hFG : FireGroup (tsLaunch .sys Bool.true reach w vals) (tsProd r s) c.toMachine
        [prodFlagEmit r s] _ _ :=
      FireGroup.cons
        (by intro k p m hm; simp [prodFlagEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.store _ _ _ _)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- p6_winReset
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    exact step_idle_exists hat (by simp [tsLaunch_prog_prod, prodProg])
  · -- p7_winResetEmit
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    have hFG : FireGroup (tsLaunch .sys Bool.true reach w vals) (tsProd r s) c.toMachine
        [prodResetEmit r s] _ _ :=
      FireGroup.cons
        (by intro k p m hm; simp [prodResetEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.store _ _ _ _)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- p8_winFin
    rw [hp] at hat; dsimp [ProdPhase.cursor] at hat
    exact step_idle_exists hat (by simp [tsLaunch_prog_prod, prodProg])
  · rw [hp] at hNotDone; cases hNotDone

private theorem cons_step_exists {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : TSInvAt vals s₀ ph c)
    (r : Fin 2) (hNotDone : ph.stC r ≠ .c7_done)
    (hFlagReady : ph.stC r = .c1_waitFlagEmit →
      ((ph.stP r 0).isPostFlag || (ph.stP r 1).isPostFlag) = Bool.true)
    (hPeerReady : ph.stC r = .c5_waitPeerEmit → (ph.stC (otherRank r)).isPostPubReady = Bool.true) :
    ∃ next, step (tsLaunch .sys Bool.true reach w vals) c (.agent (tsCons r)) next := by
  have hat := hInv.pc_cons r
  cases hc : ph.stC r
  · -- c0_waitFlag
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    exact step_idle_exists hat (by simp [tsLaunch_prog_cons, consProg])
  · -- c1_waitFlagEmit
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hF := hFlagReady hc
    have hRead : c.toMachine.count? (tsLaunch .sys Bool.true reach w vals).initialCount (.word (flagAddr r)) = some 1 :=
      count?_word_of _ _ _ _ (by rw [hInv.mem_flag r, hF]; rfl)
    have hFG : FireGroup (tsLaunch .sys Bool.true reach w vals) (tsCons r) c.toMachine
        [consWaitFlagEmit r] _ _ :=
      FireGroup.cons
        (by intro k p m hm; simp [consWaitFlagEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local (r := r) rfl rfl)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 1 hRead rfl)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- c2_localReduce
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hFlag := hInv.cons_waitFlag_requires_flag r (by simp [hc, ConsPhase.isPostWaitFlag])
    have hPostStore : ∀ s : Fin 2, (ph.stP r s).isPostStore = Bool.true := by
      intro s
      rcases hFlag with h0 | h1
      · have hw0 : (ph.stP r 0).isWinner = Bool.true := by
          cases h : ph.stP r 0 <;> simp [h, ProdPhase.isPostFlag, ProdPhase.isWinner] at h0 ⊢
        have hl1 := hInv.prod_win_other_loser r 0 hw0
        rcases fin2_cases s with rfl | rfl
        · cases h : ph.stP r 0 <;> simp [h, ProdPhase.isWinner, ProdPhase.isPostStore] at hw0 ⊢
        · have hl1' : (ph.stP r 1).isLoser = Bool.true := by simpa [otherRank] using hl1
          cases h : ph.stP r 1 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostStore] at hl1' ⊢
      · have hw1 : (ph.stP r 1).isWinner = Bool.true := by
          cases h : ph.stP r 1 <;> simp [h, ProdPhase.isPostFlag, ProdPhase.isWinner] at h1 ⊢
        have hl0 := hInv.prod_win_other_loser r 1 hw1
        rcases fin2_cases s with rfl | rfl
        · have hl0' : (ph.stP r 0).isLoser = Bool.true := by simpa [otherRank] using hl0
          cases h : ph.stP r 0 <;> simp [h, ProdPhase.isLoser, ProdPhase.isPostStore] at hl0' ⊢
        · cases h : ph.stP r 1 <;> simp [h, ProdPhase.isWinner, ProdPhase.isPostStore] at hw1 ⊢
    have hrun : ∃ mem', (consLocalReduceSeg r).run c.mem = some mem' := by
      unfold consLocalReduceSeg globalPartialSeg consLocalReadAddrs
      simp only [List.map_cons, List.map_nil,
        hInv.mem_gemm r 0 0 (hPostStore 0), hInv.mem_gemm r 1 0 (hPostStore 1),
        hInv.mem_gemm r 0 1 (hPostStore 0), hInv.mem_gemm r 1 1 (hPostStore 1),
        readBF16Real?_of, Option.map_some]
      exact ⟨_, rfl⟩
    obtain ⟨mem', hrun'⟩ := hrun
    refine ⟨_, step.segment (a := tsCons r) (pc := .consLocalReduce)
      (seg := consLocalReduceSeg r) hat (by simp [tsLaunch_prog_cons, consProg]) rfl ?_ hrun'⟩
    intro p hpMem
    simp only [consLocalReduceSeg, globalPartialSeg, Set.mem_union, Set.mem_setOf_eq,
      consLocalReadAddrs, consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hpMem
    rcases hpMem with (rfl | rfl | rfl | rfl) | (rfl | rfl)
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_local (r := r) rfl rfl, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_reduce_addr _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_reduce_addr _ _ _, not_inFlight_of_inv hInv _⟩
  · -- c3_pubReadyEmit
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hFG : FireGroup (tsLaunch .sys Bool.true reach w vals) (tsCons r) c.toMachine
        [consPubReadyEmit .sys r] _ _ :=
      FireGroup.cons
        (by intro k p m hm; simp [consPubReadyEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_topkDone_addr _ _ _)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.store _ _ _ _)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- c4_waitPeer
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    exact step_idle_exists hat (by simp [tsLaunch_prog_cons, consProg])
  · -- c5_waitPeerEmit
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hP := hPeerReady hc
    have hRead : c.toMachine.count? (tsLaunch .sys Bool.true reach w vals).initialCount
        (.word (topkDoneAddr r (otherRank r))) = some 1 :=
      count?_word_of _ _ _ _ (by
        have hs := hInv.mem_topkDone_off (otherRank r)
        rw [otherRank_invol, hP] at hs; exact hs)
    have hFG : FireGroup (tsLaunch .sys Bool.true reach w vals) (tsCons r) c.toMachine
        [consWaitPeerEmit .sys r] _ _ :=
      FireGroup.cons
        (by intro k p m hm; simp [consWaitPeerEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_topkDone_addr _ _ _)
        (fun k p m _ => not_inFlight_of_inv hInv p)
        (not_pendingFence_of_pending_nil hInv.pending_nil _)
        (Fire.wait _ _ _ _ _ 1 hRead rfl)
        (FireGroup.nil _)
    exact ⟨_, step.fire hat (by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _) hFG⟩
  · -- c6_allReduce
    rw [hc] at hat; dsimp [ConsPhase.cursor] at hat
    have hPeerPub := hInv.cons_waitPeer_requires_peerPub r (by simp [hc, ConsPhase.isPostWaitPeer])
    have hPeerLocR : (ph.stC (otherRank r)).isPostLocalReduce = Bool.true := by
      cases h : ph.stC (otherRank r) <;> simp [h, ConsPhase.isPostPubReady, ConsPhase.isPostLocalReduce] at hPeerPub ⊢
    have hAllLocR : ∀ src : Fin 2, (ph.stC src).isPostLocalReduce = Bool.true := fun src => by
      by_cases hs : src = r
      · subst hs; simp [hc, ConsPhase.isPostLocalReduce]
      · rw [← otherRank_of_ne (Ne.symm hs)]; exact hPeerLocR
    have hrun : ∃ mem', (consAllReduceSeg r).run c.mem = some mem' := by
      unfold consAllReduceSeg globalPartialSeg consAllReduceReadAddrs
      simp only [List.map_cons, List.map_nil,
        hInv.mem_reduce 0 0 (hAllLocR 0), hInv.mem_reduce 1 0 (hAllLocR 1),
        hInv.mem_reduce 0 1 (hAllLocR 0), hInv.mem_reduce 1 1 (hAllLocR 1),
        readBF16Real?_of, Option.map_some]
      exact ⟨_, rfl⟩
    obtain ⟨mem', hrun'⟩ := hrun
    refine ⟨_, step.segment (a := tsCons r) (pc := .consAllReduce)
      (seg := consAllReduceSeg r) hat (by simp [tsLaunch_prog_cons, consProg]) rfl ?_ hrun'⟩
    intro p hpMem
    simp only [consAllReduceSeg, globalPartialSeg, Set.mem_union, Set.mem_setOf_eq,
      consAllReduceReadAddrs, consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hpMem
    rcases hpMem with (rfl | rfl | rfl | rfl) | (rfl | rfl)
    · exact ⟨acc_reduce_addr _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_reduce_addr _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_reduce_addr _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_reduce_addr _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_out_addr _ _ _, not_inFlight_of_inv hInv _⟩
    · exact ⟨acc_out_addr _ _ _, not_inFlight_of_inv hInv _⟩
  · exact (hNotDone hc).elim

theorem ts_no_fault_of_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : TSInvAt vals s₀ ph c) :
    ¬ Fault (tsLaunch .sys Bool.true reach w vals) c := by
  rintro (⟨a, cursor, hat, hNoStep, hBad⟩ | ⟨o, hMem, _⟩)
  · by_cases hp : ∃ r s, a = tsProd r s
    · obtain ⟨r, s, rfl⟩ := hp
      have hNotDone : (ph.stP r s).isDone = Bool.false := by
        rw [hInv.pc_prod r s] at hat
        cases h : ph.stP r s <;> simp [h, ProdPhase.cursor, ProdPhase.isDone] at hat ⊢
      exact hNoStep (prod_step_exists hInv r s hNotDone)
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r, rfl⟩ := hc
        have hNotDone : ph.stC r ≠ .c7_done := by
          rw [hInv.pc_cons r] at hat; intro h; rw [h] at hat; cases hat
        by_cases hWF : ph.stC r = .c1_waitFlagEmit ∧
            ((ph.stP r 0).isPostFlag || (ph.stP r 1).isPostFlag) = Bool.false
        · obtain ⟨hEq, hFalse⟩ := hWF
          rw [hInv.pc_cons r, hEq] at hat; cases hat
          apply hBad
          refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _,
            [], consWaitFlagEmit r, [], c.toMachine, [], rfl, FireGroup.nil _, ?_,
            fun k p m _ => not_inFlight_of_inv hInv p, Or.inr ?_⟩
          · intro k p m hm; simp [consWaitFlagEmit, Event.accesses] at hm
            obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local (r := r) rfl rfl
          · exact ⟨.word (flagAddr r), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl,
              count?_word_of _ _ _ _ (by rw [hInv.mem_flag r, hFalse]; rfl), by simp [Cmp.holds]⟩
        · by_cases hWP : ph.stC r = .c5_waitPeerEmit ∧ (ph.stC (otherRank r)).isPostPubReady = Bool.false
          · obtain ⟨hEq, hFalse⟩ := hWP
            rw [hInv.pc_cons r, hEq] at hat; cases hat
            apply hBad
            refine ⟨by intro x hx; simp at hx; subst hx; exact agent_within_self_cta _,
              [], consWaitPeerEmit .sys r, [], c.toMachine, [], rfl, FireGroup.nil _, ?_,
              fun k p m _ => not_inFlight_of_inv hInv p, Or.inr ?_⟩
            · intro k p m hm; simp [consWaitPeerEmit, Event.accesses] at hm
              obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_topkDone_addr _ _ _
            · exact ⟨.word (topkDoneAddr r (otherRank r)), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl,
                count?_word_of _ _ _ _ (by
                  have hs := hInv.mem_topkDone_off (otherRank r)
                  rw [otherRank_invol, hFalse] at hs; exact hs), by simp [Cmp.holds]⟩
          · exact hNoStep (cons_step_exists hInv r hNotDone
              (fun hEq => by cases hf : ((ph.stP r 0).isPostFlag || (ph.stP r 1).isPostFlag); exact (hWF ⟨hEq, hf⟩).elim; rfl)
              (fun hEq => by cases hp' : (ph.stC (otherRank r)).isPostPubReady; exact (hWP ⟨hEq, hp'⟩).elim; rfl))
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  · rw [hInv.pending_nil] at hMem; cases hMem

/-- Fault freedom on every reachable configuration. -/
theorem ts_no_fault (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ∀ sched final, Run (tsLaunch .sys Bool.true reach w vals)
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) sched final →
      ¬ Fault (tsLaunch .sys Bool.true reach w vals) final := by
  intro sched final hRun
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  exact ts_no_fault_of_inv hInv

/-- Full signed S4 `Safe` judgment (`SoundLaunch ∧ DRF ∧ NoFault`). -/
theorem ts_safe (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    Safe (tsLaunch .sys Bool.true reach w vals) s₀ :=
  ⟨ts_sound_launch .sys Bool.true reach w vals,
   ts_drf reach w vals s₀ hClr,
   ts_no_fault reach w vals s₀ hClr⟩

/-! ## 3. Measure, Closed-Form Step Bound (`≤ 42`), and `CanCompleteFromEveryPrefix` -/

private theorem prodPhase_rem_eq_of_cursor_eq {r s : Fin 2} {p q : ProdPhase}
    (h : p.cursor r s = q.cursor r s) : p.rem = q.rem := by
  cases p <;> cases q <;> simp [ProdPhase.cursor, ProdPhase.rem, prodRmwEmit, prodFlagEmit, prodResetEmit] at h ⊢

private theorem consPhase_eq_of_cursor_eq {r : Fin 2} {p q : ConsPhase}
    (h : p.cursor r = q.cursor r) : p = q := by
  cases p <;> cases q <;> simp [ConsPhase.cursor, consWaitFlagEmit, consPubReadyEmit, consWaitPeerEmit] at h ⊢

def phaseMeasure (ph : PhaseState) : Nat :=
  (∑ r : Fin 2, ∑ s : Fin 2, (ph.stP r s).rem) + (∑ r : Fin 2, (ph.stC r).rem)

private theorem phaseMeasure_init : phaseMeasure initPhase = 42 := by
  simp [phaseMeasure, initPhase, ProdPhase.rem, ConsPhase.rem]

private theorem phaseMeasure_lt_of_le_and_lt {ph ph' : PhaseState}
    (hP : ∀ r s, (ph'.stP r s).rem ≤ (ph.stP r s).rem)
    (hC : ∀ r, (ph'.stC r).rem ≤ (ph.stC r).rem)
    (hStrict : (∃ r s, (ph'.stP r s).rem < (ph.stP r s).rem) ∨
               (∃ r, (ph'.stC r).rem < (ph.stC r).rem)) :
    phaseMeasure ph' < phaseMeasure ph := by
  have h00 := hP 0 0; have h01 := hP 0 1; have h10 := hP 1 0; have h11 := hP 1 1
  have hc0 := hC 0; have hc1 := hC 1
  unfold phaseMeasure
  simp only [Fin.sum_univ_two]
  rcases hStrict with ⟨r, s, hlt⟩ | ⟨r, hlt⟩
  · rcases fin2_cases r with rfl | rfl <;> rcases fin2_cases s with rfl | rfl <;> omega
  · rcases fin2_cases r with rfl | rfl <;> omega

private theorem inv_step_dec {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c next : Config PC} {act : Choice}
    (hInv : TSInvAt vals s₀ ph c)
    (hStep : step (tsLaunch .sys Bool.true reach w vals) c act next) :
    ∃ ph', TSInvAt vals s₀ ph' next ∧ phaseMeasure ph' < phaseMeasure ph := by
  obtain ⟨ph', hInv'⟩ := inv_step hInv hStep
  refine ⟨ph', hInv', ?_⟩
  have hOtherP : ∀ (a : Agent) (hPc : ∀ b, b ≠ a → next.pc b = c.pc b) (r s : Fin 2),
      tsProd r s ≠ a → (ph'.stP r s).rem = (ph.stP r s).rem := by
    intro a hPc r s hne
    have h := hPc (tsProd r s) hne
    rw [hInv'.pc_prod, hInv.pc_prod] at h
    exact prodPhase_rem_eq_of_cursor_eq h
  have hOtherC : ∀ (a : Agent) (hPc : ∀ b, b ≠ a → next.pc b = c.pc b) (r : Fin 2),
      tsCons r ≠ a → (ph'.stC r).rem = (ph.stC r).rem := by
    intro a hPc r hne
    have h := hPc (tsCons r) hne
    rw [hInv'.pc_cons, hInv.pc_cons] at h
    rw [consPhase_eq_of_cursor_eq h]
  cases hStep with
  | @segment a pc seg mem hat _ _ _ _ =>
    have hPcOther : ∀ b, b ≠ a → ({ c with
        mem := mem, history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)],
        pc := Function.update c.pc a (((tsLaunch .sys Bool.true reach w vals).program a).next pc c.mem).cursor } : Config PC).pc b = c.pc b :=
      fun b hne => Function.update_of_ne hne _ _
    have hPcSelf : ({ c with
        mem := mem, history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)],
        pc := Function.update c.pc a (((tsLaunch .sys Bool.true reach w vals).program a).next pc c.mem).cursor } : Config PC).pc a =
        (((tsLaunch .sys Bool.true reach w vals).program a).next pc c.mem).cursor :=
      Function.update_self a _ _
    by_cases hp : ∃ r s, a = tsProd r s
    · obtain ⟨r, s, rfl⟩ := hp
      have hlt : (ph'.stP r s).rem < (ph.stP r s).rem := by
        rw [hInv.pc_prod] at hat; rw [hInv'.pc_prod] at hPcSelf
        cases h1 : ph.stP r s <;> rw [h1] at hat <;> simp [ProdPhase.cursor] at hat
        all_goals
          subst hat; simp [tsLaunch_prog_prod, prodProg, Next.cursor] at hPcSelf
          cases h2 : ph'.stP r s <;> rw [h2] at hPcSelf <;>
            simp [ProdPhase.cursor, prodRmwEmit, prodFlagEmit, prodResetEmit] at hPcSelf <;> decide
      exact phaseMeasure_lt_of_le_and_lt
        (fun r' s' => by
          by_cases heq : tsProd r' s' = tsProd r s
          · obtain ⟨rfl, rfl⟩ := tsProd_inj heq; exact Nat.le_of_lt hlt
          · exact Nat.le_of_eq (hOtherP _ hPcOther r' s' heq))
        (fun r' => Nat.le_of_eq (hOtherC _ hPcOther r' (tsProd_ne_tsCons r s r').symm))
        (Or.inl ⟨r, s, hlt⟩)
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r, rfl⟩ := hc
        have hlt : (ph'.stC r).rem < (ph.stC r).rem := by
          rw [hInv.pc_cons] at hat; rw [hInv'.pc_cons] at hPcSelf
          cases h1 : ph.stC r <;> rw [h1] at hat <;> simp [ConsPhase.cursor] at hat
          all_goals
            subst hat; simp [tsLaunch_prog_cons, consProg, Next.cursor] at hPcSelf
            cases h2 : ph'.stC r <;> rw [h2] at hPcSelf <;>
              (simp [ConsPhase.cursor, consWaitFlagEmit, consPubReadyEmit, consWaitPeerEmit] at hPcSelf; try decide)
        exact phaseMeasure_lt_of_le_and_lt
          (fun r' s' => Nat.le_of_eq (hOtherP _ hPcOther r' s' (tsProd_ne_tsCons r' s' r)))
          (fun r' => by
            by_cases heq : tsCons r' = tsCons r
            · obtain rfl := tsCons_inj heq; exact Nat.le_of_lt hlt
            · exact Nat.le_of_eq (hOtherC _ hPcOther r' heq))
          (Or.inr ⟨r, hlt⟩)
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  | @fire a h t k final values hat _ _ =>
    have hPcOther : ∀ b, b ≠ a → ({ final with pc := Function.update c.pc a (some (.ready (k values))) } : Config PC).pc b = c.pc b :=
      fun b hne => Function.update_of_ne hne _ _
    have hPcSelf : ({ final with pc := Function.update c.pc a (some (.ready (k values))) } : Config PC).pc a =
        some (.ready (k values)) :=
      Function.update_self a _ _
    by_cases hp : ∃ r s, a = tsProd r s
    · obtain ⟨r, s, rfl⟩ := hp
      have hlt : (ph'.stP r s).rem < (ph.stP r s).rem := by
        rw [hInv.pc_prod] at hat; rw [hInv'.pc_prod] at hPcSelf
        cases h1 : ph.stP r s <;> rw [h1] at hat <;> simp [ProdPhase.cursor] at hat
        · obtain ⟨_, _, rfl⟩ := hat
          cases h2 : ph'.stP r s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor] at hPcSelf
          · exfalso; unfold prodAfterRmw at hPcSelf
            split at hPcSelf
            · split at hPcSelf <;> cases hPcSelf
            · cases hPcSelf
          · decide
          · decide
          · exfalso; unfold prodAfterRmw at hPcSelf
            split at hPcSelf
            · split at hPcSelf <;> cases hPcSelf
            · cases hPcSelf
          · decide
        · obtain ⟨_, _, rfl⟩ := hat
          cases h2 : ph'.stP r s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor] at hPcSelf
          decide
        · obtain ⟨_, _, rfl⟩ := hat
          cases h2 : ph'.stP r s <;> rw [h2] at hPcSelf <;> simp [ProdPhase.cursor] at hPcSelf <;> decide
      exact phaseMeasure_lt_of_le_and_lt
        (fun r' s' => by
          by_cases heq : tsProd r' s' = tsProd r s
          · obtain ⟨rfl, rfl⟩ := tsProd_inj heq; exact Nat.le_of_lt hlt
          · exact Nat.le_of_eq (hOtherP _ hPcOther r' s' heq))
        (fun r' => Nat.le_of_eq (hOtherC _ hPcOther r' (tsProd_ne_tsCons r s r').symm))
        (Or.inl ⟨r, s, hlt⟩)
    · by_cases hc : ∃ r, a = tsCons r
      · obtain ⟨r, rfl⟩ := hc
        have hlt : (ph'.stC r).rem < (ph.stC r).rem := by
          rw [hInv.pc_cons] at hat; rw [hInv'.pc_cons] at hPcSelf
          cases h1 : ph.stC r <;> rw [h1] at hat <;> simp [ConsPhase.cursor] at hat
          all_goals
            obtain ⟨_, _, rfl⟩ := hat
            cases h2 : ph'.stC r <;> rw [h2] at hPcSelf <;> simp [ConsPhase.cursor] at hPcSelf
            decide
        exact phaseMeasure_lt_of_le_and_lt
          (fun r' s' => Nat.le_of_eq (hOtherP _ hPcOther r' s' (tsProd_ne_tsCons r' s' r)))
          (fun r' => by
            by_cases heq : tsCons r' = tsCons r
            · obtain rfl := tsCons_inj heq; exact Nat.le_of_lt hlt
            · exact Nat.le_of_eq (hOtherC _ hPcOther r' heq))
          (Or.inr ⟨r, hlt⟩)
      · rw [hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)] at hat
        cases hat
  | deliver hOut =>
    rw [hInv.pending_nil] at hOut
    exact (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _) hOut.symm).elim

/-- Closed-form finite-run step bound (no fairness assumption needed): every reachable prefix
of `tsLaunch .sys true reach w vals` from `ClearedTSFlags s₀` has length `≤ 42`. -/
theorem ts_run_length_le (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) {sched : Schedule} {f : Config PC}
    (hRun : Run (tsLaunch .sys Bool.true reach w vals)
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) sched f) :
    sched.length ≤ 42 := by
  let I : Config PC → Nat → Prop := fun c k => ∃ ph, TSInvAt vals s₀ ph c ∧ phaseMeasure ph = k
  have hInit : I ((tsLaunch .sys Bool.true reach w vals).initial s₀) 42 :=
    ⟨initPhase, init_inv hClr, phaseMeasure_init⟩
  refine hRun.length_le_of_decreasing I ?_ hInit
  rintro c k act next ⟨ph, hInv, rfl⟩ hStep
  obtain ⟨ph', hInv', hlt⟩ := inv_step_dec hInv hStep
  exact ⟨phaseMeasure ph', hlt, ph', hInv', rfl⟩

private theorem complete_or_step {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    {ph : PhaseState} {c : Config PC} (hInv : TSInvAt vals s₀ ph c) :
    Complete c ∨ ∃ act next, step (tsLaunch .sys Bool.true reach w vals) c act next := by
  by_cases hP : ∃ r s, (ph.stP r s).isDone = Bool.false
  · obtain ⟨r, s, hnd⟩ := hP
    obtain ⟨next, hStep⟩ := prod_step_exists hInv r s hnd
    exact Or.inr ⟨.agent (tsProd r s), next, hStep⟩
  · have hAllP : ∀ r s, ph.stP r s = .p3_loserDone ∨ ph.stP r s = .p9_winDone := by
      intro r s
      have hDone : (ph.stP r s).isDone = Bool.true := by
        cases h : (ph.stP r s).isDone
        · exact (hP ⟨r, s, h⟩).elim
        · rfl
      cases hp : ph.stP r s <;> simp [hp, ProdPhase.isDone] at hDone ⊢
    have hAllFlag : ∀ r, ((ph.stP r 0).isPostFlag || (ph.stP r 1).isPostFlag) = Bool.true := by
      intro r
      rcases hAllP r 0 with h0 | h0 <;> rcases hAllP r 1 with h1 | h1
      · exfalso; exact hInv.prod_not_both_loser r ⟨by simp [h0, ProdPhase.isLoser], by simp [h1, ProdPhase.isLoser]⟩
      · simp [h1, ProdPhase.isPostFlag]
      · simp [h0, ProdPhase.isPostFlag]
      · simp [h0, ProdPhase.isPostFlag]
    by_cases hCpre : ∃ r, (ph.stC r).isPostPubReady = Bool.false
    · obtain ⟨r, hpre⟩ := hCpre
      have hnd : ph.stC r ≠ .c7_done := by intro h; rw [h] at hpre; cases hpre
      have hNotWP : ph.stC r ≠ .c5_waitPeerEmit := by intro h; rw [h] at hpre; cases hpre
      obtain ⟨next, hStep⟩ := cons_step_exists hInv r hnd (fun _ => hAllFlag r) (fun h => (hNotWP h).elim)
      exact Or.inr ⟨.agent (tsCons r), next, hStep⟩
    · have hAllPub : ∀ r, (ph.stC r).isPostPubReady = Bool.true := by
        intro r; cases h : (ph.stC r).isPostPubReady; exact (hCpre ⟨r, h⟩).elim; rfl
      by_cases hC : ∃ r, ph.stC r ≠ .c7_done
      · obtain ⟨r, hnd⟩ := hC
        obtain ⟨next, hStep⟩ := cons_step_exists hInv r hnd (fun _ => hAllFlag r) (fun _ => hAllPub (otherRank r))
        exact Or.inr ⟨.agent (tsCons r), next, hStep⟩
      · have hAllC : ∀ r, ph.stC r = .c7_done := fun r => by by_contra h; exact hC ⟨r, h⟩
        left
        refine ⟨fun a => ?_, fun o ho => by rw [hInv.pending_nil] at ho; cases ho⟩
        by_cases hp : ∃ r s, a = tsProd r s
        · obtain ⟨r, s, rfl⟩ := hp
          rw [hInv.pc_prod]
          rcases hAllP r s with h | h <;> rw [h] <;> rfl
        · by_cases hc : ∃ r, a = tsCons r
          · obtain ⟨r, rfl⟩ := hc
            rw [hInv.pc_cons, hAllC r]; rfl
          · exact hInv.pc_other a (fun r s h => hp ⟨r, s, h⟩) (fun r h => hc ⟨r, h⟩)

private theorem can_complete_of_inv_aux {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState} :
    ∀ n : Nat, ∀ ph c, phaseMeasure ph ≤ n → TSInvAt vals s₀ ph c →
      ∃ rest g, Run (tsLaunch .sys Bool.true reach w vals) c rest g ∧ Complete g
  | 0, ph, c, hle, hInv => by
    rcases complete_or_step (reach := reach) (w := w) hInv with hDone | ⟨act, next, hStep⟩
    · exact ⟨[], c, .nil c, hDone⟩
    · obtain ⟨ph', _, hlt⟩ := inv_step_dec (reach := reach) (w := w) hInv hStep
      omega
  | n + 1, ph, c, hle, hInv => by
    rcases complete_or_step (reach := reach) (w := w) hInv with hDone | ⟨act, next, hStep⟩
    · exact ⟨[], c, .nil c, hDone⟩
    · obtain ⟨ph', hInv', hlt⟩ := inv_step_dec (reach := reach) (w := w) hInv hStep
      obtain ⟨rest, g, hRun, hDone⟩ := can_complete_of_inv_aux n ph' next (by omega) hInv'
      exact ⟨act :: rest, g, .cons hStep hRun, hDone⟩

/-- Universal progress (`CanCompleteFromEveryPrefix`): every reachable prefix admits a finite
continuation to `Complete`. -/
theorem ts_can_complete_from_every_prefix (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    CanCompleteFromEveryPrefix (tsLaunch .sys Bool.true reach w vals) s₀ := by
  intro sched f hRun
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  exact can_complete_of_inv_aux (phaseMeasure ph) ph f (Nat.le_refl _) hInv

/-- Completion witness (`Completes`): there exists a complete, race-free run. -/
theorem ts_completes (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    Completes (tsLaunch .sys Bool.true reach w vals) s₀ := by
  obtain ⟨sched, final, hRun, hDone⟩ :=
    ts_can_complete_from_every_prefix reach w vals s₀ hClr [] _ (.nil _)
  exact ⟨sched, final, hRun, hDone, ts_drf reach w vals s₀ hClr sched final hRun⟩

/-! ## 4. Explicit Reduction-Order Postcondition, `ImplementsAll`, and BF16 Exactness -/

/-- Exact postcondition of a completed TileScale `moe_reduce_ar` execution:
1. Every `outAddr r col` holds `Reference.output tsRankOrder (toRefRows vals) r (0, col)` —
   i.e., signed S7.3 `allReduce tsRankOrder` applied to the local top-k sums in explicit
   ascending slot order `tsSlotOrder` (`slot 0 + slot 1`) and explicit ascending rank order
   `tsRankOrder` (`rank 0 + rank 1`, matching `for src_rank in T.serial(num_ranks):`).
2. Every `outAddr r col` explicitly equals the two-level tree
   `(tsRankOrder r (0, col)).eval (fun src => tsSlotOrder.eval (fun slot => vals src slot col))`,
   and both ranks hold identical outputs (`outAddr 0 col = outAddr 1 col`).
3. Every producer counter `cntAddr r` is self-reset to `0` by `T.st(gemm_counter, 0, gpu, relaxed)`.
4. Every non-TS cell is preserved identically (tight frame). -/
def TSPost (vals : Inputs) (s₀ : DistState) (f : Config PC) : Prop :=
  (∀ r col : Fin 2,
    f.mem.cell (outAddr r col) =
      .of .bf16 (some (Reference.output tsRankOrder (toRefRows vals) r (0, col)))) ∧
  (∀ r col : Fin 2,
    f.mem.cell (outAddr r col) =
      .of .bf16 (some ((tsRankOrder r (0, col)).eval (fun src =>
        tsSlotOrder.eval (fun slot => vals src slot col))))) ∧
  (∀ r : Fin 2, f.mem.cell (cntAddr r) = .of .nat 0) ∧
  (∀ p : Addr, ¬ IsTSCell p → f.mem.cell p = s₀.cell p)

/-- Every completed run of `tsLaunch .sys true reach w vals` satisfies `TSPost vals s₀`. -/
theorem ts_post {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    (hClr : ClearedTSFlags s₀) {sched : Schedule} {f : Config PC}
    (hRun : Run (tsLaunch .sys Bool.true reach w vals)
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) sched f)
    (hDone : Complete f) :
    TSPost vals s₀ f := by
  obtain ⟨ph, hInv⟩ := run_inv hClr hRun
  have hPdone : ∀ r s, ph.stP r s = .p3_loserDone ∨ ph.stP r s = .p9_winDone := by
    intro r s
    have hpc := hDone.1 (tsProd r s)
    rw [hInv.pc_prod] at hpc
    cases h : ph.stP r s <;> simp [h, ProdPhase.cursor] at hpc ⊢
  have hCdone : ∀ r, ph.stC r = .c7_done := by
    intro r
    have hpc := hDone.1 (tsCons r)
    rw [hInv.pc_cons] at hpc
    cases h : ph.stC r <;> simp [h, ConsPhase.cursor] at hpc ⊢
  refine ⟨fun r col => ?_, fun r col => hInv.mem_out r col (hCdone r), fun r => ?_, hInv.mem_frame⟩
  · rw [hInv.mem_out r col (hCdone r)]
    congr 2
    unfold Reference.output allReduce tsRankOrder toRefRows
    simp [tsSlotOrder, ReduceOrder.eval, Fin.sum_univ_two]
  · rw [hInv.mem_cnt r]
    rcases hPdone r 0 with h0 | h0 <;> rcases hPdone r 1 with h1 | h1
    · exfalso; exact hInv.prod_not_both_loser r ⟨by simp [h0, ProdPhase.isLoser], by simp [h1, ProdPhase.isLoser]⟩
    · simp [expectedCnt, h0, h1, ProdPhase.isPostReset]
    · simp [expectedCnt, h0, h1, ProdPhase.isPostReset]
    · simp [expectedCnt, h0, h1, ProdPhase.isPostReset]

/-- All-reduce rank-invariance corollary: both destination ranks receive identical output cells. -/
theorem ts_post_rank_invariant {vals : Inputs} {s₀ : DistState} {f : Config PC}
    (hPost : TSPost vals s₀ f) (col : Fin 2) :
    f.mem.cell (outAddr 0 col) = f.mem.cell (outAddr 1 col) := by
  rw [hPost.1 0 col, hPost.1 1 col]
  exact congrArg (fun x => MemCell.of .bf16 (some x))
    (Reference.output_rank_invariant tsRankOrder (toRefRows vals) 0 1 0 col
      (tsRankOrder_covers 0 col) (tsRankOrder_covers 1 col))

/-- Full signed S4 `ImplementsAll` judgment against `TSPost` (explicit S7.3 `allReduce` +
explicit ascending rank order `tsRankOrder` + explicit slot order `tsSlotOrder`). -/
theorem ts_implements_all (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ImplementsAll (tsLaunch .sys Bool.true reach w vals) s₀ (TSPost vals s₀) :=
  ⟨ts_safe reach w vals s₀ hClr, fun _ _ hRun hDone => ts_post hClr hRun hDone⟩

/-- Headline TileScale `moe_reduce_ar` correctness theorem (K-M.22 / `#287`):
combines `ImplementsAll` (with explicit S7.3 `allReduce` and `tsRankOrder`/`tsSlotOrder`),
`Completes`, `CanCompleteFromEveryPrefix`, static S5 `scopeConsistent`, and closed-form
step bound `≤ 42`, for every `reach`, `w`, arbitrary real post-GEMM `vals`, and `ClearedTSFlags s₀`. -/
theorem ts_moe_reduce_ar (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) (s₀ : DistState)
    (hClr : ClearedTSFlags s₀) :
    ImplementsAll (tsLaunch .sys Bool.true reach w vals) s₀ (TSPost vals s₀) ∧
    Completes (tsLaunch .sys Bool.true reach w vals) s₀ ∧
    CanCompleteFromEveryPrefix (tsLaunch .sys Bool.true reach w vals) s₀ ∧
    scopeConsistent reach (tsReliances .sys .sys) = Bool.true ∧
    (∀ sched f, Run (tsLaunch .sys Bool.true reach w vals)
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) sched f → sched.length ≤ 42) :=
  ⟨ts_implements_all reach w vals s₀ hClr,
   ts_completes reach w vals s₀ hClr,
   ts_can_complete_from_every_prefix reach w vals s₀ hClr,
   tsScopeConsistent_sys reach,
   fun _ _ hRun => ts_run_length_le reach w vals s₀ hClr hRun⟩

/-- Explicit software nearest-even BF16 exactness corollary: whenever the post-GEMM words,
local two-slot sums (in `tsSlotOrder`), and cross-rank sum (in `tsRankOrder`) are BF16-
representable, every completed TileScale output cell matches exact nearest-even BF16 arithmetic. -/
theorem ts_bf16_exact_coordinate {reach : ShmemReach} {w : CellWrites}
    (values : Fin 2 → Fin 2 → Fin 2 → Rat)
    (s₀ : DistState) (hClr : ClearedTSFlags s₀)
    {sched : Schedule} {f : Config PC}
    (hRun : Run (tsLaunch .sys Bool.true reach w (fun r s c => (values r s c : ℝ)))
      ((tsLaunch .sys Bool.true reach w (fun r s c => (values r s c : ℝ))).initial s₀) sched f)
    (hDone : Complete f)
    (dst col : Fin 2)
    (words : Fin 2 → Fin 2 → T05.BF16.Word)
    (hFin : ∀ q j, (words q j).toRat? = some (values q j col))
    (hLocal : ∀ q, T05.BF16.Representable (values q 0 col + values q 1 col))
    (hRank : T05.BF16.Representable
      ((values 0 0 col + values 0 1 col) + (values 1 0 col + values 1 1 col))) :
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      f.mem.cell (outAddr dst col) = .of .bf16 (some (z : ℝ)) := by
  have hPost := (ts_post hClr hRun hDone).1 dst col
  obtain ⟨z, hz, hEq⟩ := Reference.exact_bf16_coordinate (tokens := 1) (cols := 2)
    (fun q _ j c => values q j c) dst 0 col words hFin hLocal hRank
  exact ⟨z, hz, by rw [hPost]; unfold tsRankOrder toRefRows; rw [← hEq]⟩

#axiomsClean ts_drf
#axiomsClean ts_no_fault
#axiomsClean ts_safe
#axiomsClean ts_run_length_le
#axiomsClean ts_can_complete_from_every_prefix
#axiomsClean ts_completes
#axiomsClean ts_post
#axiomsClean ts_post_rank_invariant
#axiomsClean ts_implements_all
#axiomsClean ts_moe_reduce_ar
#axiomsClean ts_bf16_exact_coordinate

/--
info: Trust assumptions used by ts_moe_reduce_ar:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_moe_reduce_ar

/--
info: Trust assumptions used by ts_bf16_exact_coordinate:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_bf16_exact_coordinate

end
end VeriTile.Bench.TileScale.MoeReduceAR.Proof
