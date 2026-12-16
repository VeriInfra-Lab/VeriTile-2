import bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadInv
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 2: Per-Thread & Cross-Rank Negative Controls

Five must-fail negative controls (`#axiomsClean`, `#print_trust_assumptions: none`)
demonstrating that the per-thread D4 ring model genuinely catches both intra-CTA and
cross-rank synchronization mutations:

1. `ringPerThread_noBarrier_not_drf`: drops `__syncthreads()` #3 (pinned 688 / `moe_reduce_rs_fixed.py:691`, post-`signal_wait_until`).
   Sibling thread `t = 1` of rank 1 CTA `0` races on `symmBufAddr T 1 1 0 1` against rank 0
   thread `(0, 0, 1)` — a cross-rank race exposed by a missing intra-CTA `__syncthreads()` (invisible to the A13 whole-CTA reading)!
2. `ringPerThread_noPubBarrier_not_drf`: drops `__syncthreads()` #1 (pinned 721 / `moe_reduce_rs_fixed.py:724`, pre-`rs_counter`
   publish; the arrival is replaced by a `.shmem .release` fence emission, which only adds ordering). Recovers dropped negative 2b from `REPORT.md:176`: thread 0 publishes `rs_counter`
   and `symm_signal` before lagging sibling thread `t = 1` completes `r0Compute`, racing with
   rank 1 thread `(1, 0, 1)`'s `r1Compute`.
3. `ringPerThread_droppedSignal_not_drf`: drops `signal_wait_until` (pinned 686 / `moe_reduce_rs_fixed.py:689`) on thread 0.
4. `ringPerThread_unrepairedCounter_not_drf`: weakens `rs_counter` RMW from `.atomic .sys .acqRel`
   to `.atomic .sys .release` (pinned 723 / `moe_reduce_rs.py:726`, the release-only counter of D4's `model counterexample` finding).
5. `ringPerThread_stuckWait_not_can_complete`: wrong `signal_wait_until` threshold `EQ 2`
   deadlocks thread 0 and starves sibling threads at `__syncthreads()` #3.
-/

namespace VeriTile.Bench.MoeReduceRS.RingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators
open private bumpMem from VeriTile.Dist.Exec

noncomputable section

/-! ## 1. Shared Run-Chaining & Generic `¬ HB` Closure Helpers -/

private theorem run_trans {P : Type} {l : Launch P} {a b c : Config P} {s₁ s₂ : Schedule}
    (r₁ : Run l a s₁ b) (r₂ : Run l b s₂ c) : Run l a (s₁ ++ s₂) c := by
  induction r₁ with
  | nil _ => exact r₂
  | cons st _ ih => exact .cons st (ih r₂)

private theorem run_for_fin {P : Type} {l : Launch P} {n : Nat}
    (Inv : Nat → Config P → Prop)
    (hstep : ∀ k < n, ∀ c, Inv k c → ∃ sc c', Run l c sc c' ∧ Inv (k + 1) c')
    {c₀ : Config P} (h0 : Inv 0 c₀) :
    ∃ sc cf, Run l c₀ sc cf ∧ Inv n cf := by
  have go : ∀ m ≤ n, ∃ sc cf, Run l c₀ sc cf ∧ Inv m cf := by
    intro m hm
    induction m with
    | zero => exact ⟨[], c₀, .nil c₀, h0⟩
    | succ k ih =>
      obtain ⟨sc₁, c₁, r₁, hk⟩ := ih (by omega)
      obtain ⟨sc₂, c₂, r₂, hk1⟩ := hstep k (by omega) c₁ hk
      exact ⟨sc₁ ++ sc₂, c₂, run_trans r₁ r₂, hk1⟩
  exact go n (le_refl n)

/-- Generic `DirectHB`-closure invariance lemma: if `ClosedP` holds at `i₁`, fails at `i₂`,
and is preserved by every `DirectHB` edge in `h`, then `¬ HB l h p i₁ i₂`. -/
private theorem not_hb_of_closed {P : Type} {l : Launch P} {h : History} {p : Addr}
    {ClosedP : Occurrence → Prop} {i₁ i₂ : Nat} {o₁ o₂ : Occurrence}
    (hi₁ : h[i₁]? = some o₁) (hi₂ : h[i₂]? = some o₂)
    (h1 : ClosedP o₁) (h2 : ¬ ClosedP o₂)
    (hclosed : ∀ a b x y, h[a]? = some x → h[b]? = some y → DirectHB l h p a b → ClosedP x → ClosedP y) :
    ¬ HB l h p i₁ i₂ := by
  intro hhb
  have go : ∀ a b, HB l h p a b → ∀ x y, h[a]? = some x → h[b]? = some y → ClosedP x → ClosedP y := by
    intro a b hab
    induction hab with
    | single e =>
      intro x y hx hy hcx
      exact hclosed _ _ x y hx hy e hcx
    | tail _ e ih =>
      intro x y hx hy hcx
      have ⟨z, y', hz, hy', _, _⟩ := e
      rw [hy] at hy'; cases hy'
      exact hclosed _ _ z y hz hy e (ih x z hx hz hcx)
  exact h2 (go i₁ i₂ hhb o₁ o₂ hi₁ hi₂ h1)

private def modeAcquires : Mode → Bool
  | .atomic _ o | .shmem o => o.acquires
  | _ => false

private theorem modeAcquires_of_pairs {reach p a b m m'} (hp : Mode.Pairs reach p a b m m') :
    modeAcquires m' = true := by
  cases m <;> cases m' <;> simp [Mode.Pairs, modeAcquires] at hp ⊢ <;> exact hp.2.1

/-- If every occurrence in `h` is either a segment or an issued event with no `.initiate`,
and no rank-1 occurrence releases on a counter that any rank-0 occurrence acquires or waits on,
then `o.owner.rankOf = 1` is closed under `DirectHB`. -/
private theorem not_hb_rank1_to_rank0 {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i₁ i₂ : Nat} {o₁ o₂ : Occurrence}
    (hi₁ : h[i₁]? = some o₁) (hi₂ : h[i₂]? = some o₂)
    (h1 : o₁.owner.rankOf = 1) (h2 : o₂.owner.rankOf = 0)
    (hprog : ∀ o ∈ h, ∀ a, o.program? = some a → o.owner.rankOf = a.rankOf)
    (hnoDeliv : ∀ o ∈ h, ∀ a t s, o ≠ .delivered a t s)
    (hnoCrossBar : ∀ c members, l.roster c = some members →
      ∀ a ∈ members, ∀ b ∈ members, a.rankOf = 1 → b.rankOf = 1)
    (hnoCrossSync : ∀ x ∈ h, ∀ y ∈ h, ∀ ax ex ay ey,
      x.event? = some (ax, ex) → y.event? = some (ay, ey) →
      x.owner.rankOf = 1 → y.owner.rankOf ≠ 1 →
      (∀ c m, ex.releaseOf? = some (c, m) → ¬ SyncEdge l.reach p (ax, ex) (ay, ey)) ∧
      (∀ c amt m cmp n m', ex.bump? = some ⟨c, .add, amt, m⟩ → ey = .wait c cmp n m' →
        ¬ Mode.Pairs l.reach p ax ay m m')) :
    ¬ HB l h p i₁ i₂ := by
  apply not_hb_of_closed (ClosedP := fun o => o.owner.rankOf = 1) hi₁ hi₂ h1 (by dsimp only; rw [h2]; decide)
  intro a b x y ha hb hedge hx1
  have hxm : x ∈ h := List.mem_of_getElem? ha
  have hym : y ∈ h := List.mem_of_getElem? hb
  obtain ⟨x', y', hx', hy', _, hcase⟩ := hedge
  rw [ha] at hx'; cases hx'; rw [hb] at hy'; cases hy'
  rcases hcase with ⟨ag, hpx, hpy⟩ | hre | ⟨_, _, _, hdel⟩ | ⟨ax, ay, c, m, hex, hey, hrel, _, hsync⟩ |
    hcnt | hbar | hq
  · rw [hprog y hym ag hpy, ← hprog x hxm ag hpx]; exact hx1
  · obtain ⟨c, aa, bb, _, _, members, _, _, hrost, _, haM, hbM, _, _, _, hsrc, hdst, _⟩ := hre
    rw [ha] at hsrc; rw [hb] at hdst
    simp only [Bind.bind, Option.bind] at hsrc hdst
    -- `x.owner.rankOf = aa.rankOf` and `y.owner.rankOf = bb.rankOf`:
    have ha1 : aa.rankOf = 1 := by
      cases x with
      | segment _ _ _ => simp [Occurrence.event?] at hsrc
      | delivered a t s => exact (hnoDeliv _ hxm a t s rfl).elim
      | issued p0 e0 =>
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
        have := hsrc.1; simp only [Occurrence.owner] at hx1; rw [← this]; exact hx1
    have hb1 : bb.rankOf = 1 := hnoCrossBar c members hrost aa haM bb hbM ha1
    cases y with
    | segment _ _ _ => simp [Occurrence.event?] at hdst
    | delivered a t s => exact (hnoDeliv _ hym a t s rfl).elim
    | issued p0 e0 =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hdst
      simp only [Occurrence.owner]; rw [hdst.1]; exact hb1
  · exact (hnoDeliv _ hym _ _ _ hdel).elim
  · by_contra hne
    exact (hnoCrossSync x hxm y hym ax.1 ax.2 ay.1 ay.2 hex hey hx1 hne).1 c m hrel hsync
  · obtain ⟨aa, ev, bb, c, amt, m, cmp, n, m', _, hsrc, hbm, hdst, _, _, _, hpairs⟩ := hcnt
    rw [ha] at hsrc; rw [hb] at hdst
    simp only [Bind.bind, Option.bind] at hsrc hdst
    by_contra hne
    exact (hnoCrossSync x hxm y hym aa ev bb (.wait c cmp n m') hsrc hdst hx1 hne).2 c amt m cmp n m' hbm rfl hpairs
  · obtain ⟨_, _, _, hdel⟩ := hbar.delivered
    rw [ha] at hdel; cases hdel; exact (hnoDeliv _ hxm _ _ _ rfl).elim
  · obtain ⟨_, _, _, hdel⟩ := hq.delivered
    rw [ha] at hdel; cases hdel; exact (hnoDeliv _ hxm _ _ _ rfl).elim

/-! ## 2. Parametric Per-Thread Ring Variant Launch (for Negative Controls 1–5) -/

/-- Configuration knobs selecting either a negative-control mutation of `ringPTLaunch`. -/
inductive NegVariant where
  | noWaitBar      -- Control 1: drop `__syncthreads()` #3 (pinned 688 / `moe_reduce_rs_fixed.py:691`, post-`signal_wait_until`)
  | noPubBar       -- Control 2: drop `__syncthreads()` #1 (pinned 721 / `moe_reduce_rs_fixed.py:724`, pre-`rs_counter` publish)
  | droppedSig     -- Control 3: drop `signal_wait_until` (pinned 686 / `moe_reduce_rs_fixed.py:689`)
  | weakRsCnt      -- Control 4: weaken `rs_counter` RMW to `.atomic .sys .release` (pinned 723 / `moe_reduce_rs.py:726`)
  | stuckWait      -- Control 5: wrong `signal_wait_until` threshold `EQ 2` (deadlock)
  deriving DecidableEq

def negRsCntRmwEm (v : NegVariant) (r pid : Fin 2) (t : Fin T) (seg : Fin 2) : Emission :=
  ⟨ringThr r pid t, .bump ⟨.word (rsCntAddr r seg), .add, 1,
    if v = .weakRsCnt then .atomic .sys .release else .atomic .sys .acqRel⟩, .noValue⟩

def negWaitSigEm (v : NegVariant) (r pid : Fin 2) (t : Fin T) : Emission :=
  ⟨ringThr r pid t, .wait (.word (symmSigAddr r r)) .eq (if v = .stuckWait then 2 else 1) (.shmem .acquire), .noValue⟩

def negRingNext (v : NegVariant) (T : Nat) (r pid : Fin 2) (t : Fin T) : RingPC → Next PTPC
  | .rWaitFlag   => .emitGroup (waitFlagEm r pid t) [] (fun _ => .ring .r0Compute)
  | .r0Compute   =>
      if v = .noPubBar then
        -- Drop `__syncthreads()` #1: thread 0 jumps straight to `r0RsRmw`, non-zero to `r0Bar2Arr`!
        .emitGroup (fenceEm r pid t) [] (fun _ => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
      else
        .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r0Bar1Wait)
  | .r0Bar1Wait  => .emitGroup (barWaitEm T r pid t 1) [] (fun _ => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
  | .r0RsRmw     => .emitGroup (negRsCntRmwEm v r pid t (peer r)) [] r0RsCont
  | .r0Fence     => .emitGroup (fenceEm r pid t) [] (fun _ => .ring .r0Signal)
  | .r0Signal    => .emitGroup (sigSetEm r pid t (peer r)) [] (fun _ => .ring .r0Bar2Arr)
  | .r0Bar2Arr   => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r0Bar2Wait)
  | .r0Bar2Wait  =>
      let round := if v = .noPubBar then 1 else 2
      .emitGroup (barWaitEm T r pid t round) [] (fun _ =>
        match v with
        | .noWaitBar  => if t.val == 0 then .ring .r1WaitSig else .ring .r1Compute
        | .droppedSig => .ring .r1Bar3Arr
        | _           => if t.val == 0 then .ring .r1WaitSig else .ring .r1Bar3Arr)
  | .r1WaitSig   =>
      .emitGroup (negWaitSigEm v r pid t) [] (fun _ =>
        if v = .noWaitBar then .ring .r1Compute else .ring .r1Bar3Arr)
  | .r1Bar3Arr   => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r1Bar3Wait)
  | .r1Bar3Wait  =>
      let round := if v = .noPubBar then 2 else 3
      .emitGroup (barWaitEm T r pid t round) [] (fun _ => .ring .r1Compute)
  | .r1Compute   => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r1Bar4Wait)
  | .r1Bar4Wait  =>
      let round := if v = .noPubBar then 3 else if v = .noWaitBar then 3 else 4
      .emitGroup (barWaitEm T r pid t round) [] (fun _ => if t.val == 0 then .ring .r1RsRmw else .ring .r1Bar5Arr)
  | .r1RsRmw     => .emitGroup (negRsCntRmwEm v r pid t r) [] r1RsCont
  | .r1Fence     => .emitGroup (fenceEm r pid t) [] (fun _ => .ring .r1Signal)
  | .r1Signal    => .emitGroup (sigSetEm r pid t r) [] (fun _ => .ring .r1Bar5Arr)
  | .r1Bar5Arr   => .emitGroup (barArrEm r pid t) [] (fun _ => .ring .r1Bar5Wait)
  | .r1Bar5Wait  =>
      let round := if v = .noPubBar then 4 else if v = .noWaitBar then 4 else 5
      .emitGroup (barWaitEm T r pid t round) [] (fun _ => .ring .rDone)
  | .rDone       => .finish

def negRingThrProg (v : NegVariant) (T : Nat) (r pid : Fin 2) (t : Fin T) : AgentProgram PTPC where
  segment
    | .ring .r0Compute => ringR0Seg T r pid t
    | .ring .r1Compute => ringR1Seg T r pid t
    | _                => thrIdleSeg (ringCta r pid) t.val
  next
    | .ring pc, _ => negRingNext v T r pid t pc
    | _, _        => .finish

def negLaunch (v : NegVariant) (T : Nat) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) : Launch PTPC where
  cells := w
  reach := reach
  gridRank := fun _ => 2
  symm := isSymm
  abstractInitial := fun _ => 0
  roster := ptRoster T
  start := fun a =>
    match ptWho? T a with
    | some (.prod _ _)    => some (.prod .prodStore)
    | some (.ring _ _ _)  => some (.ring .rWaitFlag)
    | none                => none
  program := fun a =>
    match ptWho? T a with
    | some (.prod r j)    => prodProg T persist vals r j
    | some (.ring r pid t) => negRingThrProg v T r pid t
    | none                => idleProg a

private theorem negLaunch_initialCount (v : NegVariant) (T : Nat) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) :
    (negLaunch v T persist reach w vals).initialCount = fun _ => 0 := by
  funext c; cases c <;> rfl

private theorem negLaunch_prog_prod (v : NegVariant) (T : Nat) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (r j : Fin 2) :
    (negLaunch v T persist reach w vals).program (prodAgent r j) = prodProg T persist vals r j := by
  unfold negLaunch; dsimp only
  rw [show prodAgent r j = (PTWho.prod (T := T) r j).agent from rfl, ptWho?_agent]

private theorem negLaunch_prog_ring (v : NegVariant) (T : Nat) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (r pid : Fin 2) (t : Fin T) :
    (negLaunch v T persist reach w vals).program (ringThr r pid t) = negRingThrProg v T r pid t := by
  unfold negLaunch; dsimp only
  rw [show ringThr r pid t = (PTWho.ring r pid t).agent from rfl, ptWho?_agent]

private theorem negLaunch_initial_prod (v : NegVariant) (T : Nat) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (s₀ : DistState) (r j : Fin 2) :
    ((negLaunch v T persist reach w vals).initial s₀).pc (prodAgent r j) = some (.ready (.prod .prodStore)) := by
  unfold Launch.initial negLaunch; dsimp only
  rw [show prodAgent r j = (PTWho.prod (T := T) r j).agent from rfl, ptWho?_agent]; rfl

private theorem negLaunch_initial_ring (v : NegVariant) (T : Nat) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (s₀ : DistState) (r pid : Fin 2) (t : Fin T) :
    ((negLaunch v T persist reach w vals).initial s₀).pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)) := by
  unfold Launch.initial negLaunch; dsimp only
  rw [show ringThr r pid t = (PTWho.ring r pid t).agent from rfl, ptWho?_agent]; rfl

/-! ## 3. Shared Trace-History Invariant for Witness Prefix Constructions -/

private abbrev barVal (c : Config PTPC) (cnt : Counter) : Nat :=
  Counter.value (fun _ => 0) c.trace cnt

/-- Simple trace hygiene predicate preserved by our finite witness runs:
`pending = []`, no `.initiate` or `.delivered` occurrences, every occurrence's `owner`
matches its `program?`, and every occurrence has `owner.rankOf ∈ {0, 1}`. -/
private structure NegTraceOk (T : Nat) (h : History) : Prop where
  noInit : ∀ a tr, (a, Event.initiate tr) ∉ h.filterMap Occurrence.event?
  noDeliv : ∀ o ∈ h, ∀ a t s, o ≠ .delivered a t s
  progOwner : ∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a

private theorem NegTraceOk.progRank {T : Nat} {h : History} (ok : NegTraceOk T h) :
    ∀ o ∈ h, ∀ a, o.program? = some a → o.owner.rankOf = a.rankOf :=
  fun o ho a hp => congrArg Agent.rankOf (ok.progOwner o ho a hp)

private theorem negTraceOk_nil (T : Nat) : NegTraceOk T [] :=
  ⟨by simp, by simp, by simp⟩

private theorem negTraceOk_append_seg {T : Nat} {h : History} (ok : NegTraceOk T h)
    (a : Agent) (R W : Set Addr) : NegTraceOk T (h ++ [.segment a R W]) :=
  ⟨fun b tr hm => by
     rw [List.filterMap_append] at hm
     simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil] at hm
     exact ok.noInit b tr hm,
   (fun o ho b t s => by
     simp only [List.mem_append, List.mem_singleton] at ho
     rcases ho with ho | rfl
     · exact ok.noDeliv o ho b t s
     · intro he; cases he),
   (fun o ho b hp => by
     simp only [List.mem_append, List.mem_singleton] at ho
     rcases ho with ho | rfl
     · exact ok.progOwner o ho b hp
     · simp [Occurrence.program?] at hp; subst hp; rfl)⟩

private theorem negTraceOk_append_issued {T : Nat} {h : History} (ok : NegTraceOk T h)
    {a : Agent} {em : Emission} (hact : em.actor = a) (hno : ∀ tr, em.event ≠ .initiate tr) :
    NegTraceOk T (h ++ [.issued a em]) :=
  ⟨(fun b tr hm => by
     rw [List.filterMap_append] at hm
     simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.mem_append,
       List.mem_singleton, Prod.mk.injEq] at hm
     rcases hm with hm | ⟨_, he⟩
     · exact ok.noInit b tr hm
     · exact hno tr he.symm),
   (fun o ho b t s => by
     simp only [List.mem_append, List.mem_singleton] at ho
     rcases ho with ho | rfl
     · exact ok.noDeliv o ho b t s
     · intro he; cases he),
   (fun o ho b hp => by
     simp only [List.mem_append, List.mem_singleton] at ho
     rcases ho with ho | rfl
     · exact ok.progOwner o ho b hp
     · simp [Occurrence.program?] at hp; subst hp; simp [Occurrence.owner, hact])⟩

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem no_inFlight_of_negTraceOk {T : Nat} {h : History} (ok : NegTraceOk T h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simp; intro he; exact ok.noInit x.1 t (he ▸ hx))
  omega

private theorem no_pendingFence_of_nil {s : Machine}
    (hp : s.pending = []) (x : Emission) : ¬ PendingFence s x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hp] at ho; cases ho)

private theorem prodStore_acc {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {r j : Fin 2} {s : DistState} {p : Addr}
    (hp : p ∈ (((negLaunch v T persist reach w vals).program (prodAgent r j)).segment (.prod .prodStore)).reads s ∪
      (((negLaunch v T persist reach w vals).program (prodAgent r j)).segment (.prod .prodStore)).writes s) :
    AccessibleAt (negLaunch v T persist reach w vals).symm (prodAgent r j) p := by
  rw [negLaunch_prog_prod] at hp
  simp only [prodProg, prodStoreSeg, mkThreadGlobalSeg, Set.mem_union, Set.mem_empty_iff_false, false_or] at hp
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp hp
  rw [decodeProdGemm_eq_some_iff.mp hu]
  simp [AccessibleAt, Accessible, gemmAddr, prodAgent, prodCta, Agent.rankOf]

private theorem idle_acc_empty {c : Cta} {t : Nat} {s : DistState} {p : Addr}
    (hp : p ∈ (thrIdleSeg c t).reads s ∪ (thrIdleSeg c t).writes s) : False := by
  simp [thrIdleSeg, mkThreadGlobalSeg] at hp

private theorem r0Seg_acc {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {r pid : Fin 2} {t : Fin T} {s : DistState} {p : Addr}
    (hp : p ∈ (ringR0Seg T r pid t).reads s ∪ (ringR0Seg T r pid t).writes s) :
    AccessibleAt (negLaunch v T persist reach w vals).symm (ringThr r pid t) p := by
  simp only [ringR0Seg, mkThreadGlobalSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff,
    Set.mem_setOf_eq, beq_iff_eq] at hp
  rcases hp with (rfl | rfl) | rfl
  · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
  · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
  · simp [AccessibleAt, Accessible, symmBufAddr, negLaunch, isSymm]

private theorem r1Seg_acc {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {r pid : Fin 2} {t : Fin T} {s : DistState} {p : Addr}
    (hp : p ∈ (ringR1Seg T r pid t).reads s ∪ (ringR1Seg T r pid t).writes s) :
    AccessibleAt (negLaunch v T persist reach w vals).symm (ringThr r pid t) p := by
  simp only [ringR1Seg, mkThreadGlobalSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff,
    Set.mem_setOf_eq, beq_iff_eq] at hp
  rcases hp with (rfl | rfl | rfl) | rfl
  · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
  · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
  · simp [AccessibleAt, Accessible, symmBufAddr, negLaunch, isSymm]
  · simp [AccessibleAt, Accessible, outAddr, ringThr, ringCta, Agent.rankOf]

private def cfgSeg {P : Type} (l : Launch P) (c : Config P) (a : Agent) (pc : P) (mem' : DistState) : Config P :=
  { c with
    mem := mem'
    history := c.history ++ [.segment a (((l.program a).segment pc).reads c.mem) (((l.program a).segment pc).writes c.mem)]
    pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) }

private def cfgFire1 {P : Type} (c : Config P) (a : Agent) (em : Emission) (mem' : DistState) (nextPC : P) : Config P :=
  { mem := mem'
    history := c.history ++ [.issued a em]
    pending := c.pending
    pc := Function.update c.pc a (some (.ready nextPC)) }

/-- Single-step helper: run a producer rank `(r, 0)` and `(r, 1)` from initial state until
`flagAddr r = .of .nat 1` and every `gemmAddr T r j slot pid t` holds `vals r j slot pid t`,
preserving all other cells and all ring-thread cursors! -/
private theorem neg_run_rank_prods {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r : Fin 2)
    (hp0 : c.pc (prodAgent r 0) = some (.ready (.prod .prodStore)))
    (hp1 : c.pc (prodAgent r 1) = some (.ready (.prod .prodStore)))
    (hcnt : c.mem.cell (cntAddr r) = .of .nat 0)
    (hpend : c.pending = [])
    (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.pending = [] ∧
      (∀ r' pid', barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧
      NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner.rankOf = r.val ∧
        (∀ r' pid', o.owner.cta? ≠ some (ringCta r' pid')) ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (cntAddr r) ∨ c0 = .word (flagAddr r)) ∧
          (∀ b, ae.2.bump? = some b → b.counter = .word (cntAddr r) ∨ b.counter = .word (flagAddr r)) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → c0 = .word (cntAddr r)) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → False)) ∧
      (∀ r' pid (t : Fin T), c'.pc (ringThr r' pid t) = c.pc (ringThr r' pid t)) ∧
      (∀ r' j', r' ≠ r → c'.pc (prodAgent r' j') = c.pc (prodAgent r' j')) ∧
      c'.mem.cell (flagAddr r) = .of .nat 1 ∧
      (∀ j slot pid t, c'.mem.cell (gemmAddr T r j slot pid t) = .of .fp16 (some (vals r j slot pid t))) ∧
      (∀ p, (∀ j slot pid t, p ≠ gemmAddr T r j slot pid t) → p ≠ cntAddr r → p ≠ flagAddr r →
        c'.mem.cell p = c.mem.cell p) := by
  let l := negLaunch v T persist reach w vals
  have hacc_cnt : ∀ j : Fin 2, (cntRmwEm r j).event.AccessibleBy l.symm (cntRmwEm r j).actor :=
    fun j k p m hm => by simp [cntRmwEm, Event.accesses, Bump.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, cntAddr, cntRmwEm, prodAgent, prodCta, Agent.rankOf]
  have hacc_flg : (flagSetEm persist r 1).event.AccessibleBy l.symm (flagSetEm persist r 1).actor :=
    fun k p m hm => by simp [flagSetEm, Event.accesses, Bump.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, flagAddr, flagSetEm, prodAgent, prodCta, Agent.rankOf]
  -- Step 1: prod(r, 0) prodStore
  let mem1 : DistState := { c.mem with cell := (fun a =>
    if (decodeProdGemm T r 0 a).isSome then
      (match decodeProdGemm T r 0 a with
       | some (slot, pid, t) => .of .fp16 (some (vals r 0 slot pid t))
       | none => c.mem.cell a)
    else c.mem.cell a) }
  let c1 : Config PTPC := cfgSeg l c (prodAgent r 0) (.prod .prodStore) mem1
  have st1 : step l c (.agent (prodAgent r 0)) c1 :=
    .segment hp0 rfl (by rw [negLaunch_prog_prod]; rfl)
      (fun p hp => ⟨prodStore_acc hp, no_inFlight_of_negTraceOk hok p⟩)
      (by rw [negLaunch_prog_prod]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  -- Step 2: prod(r, 0) cntRmw (old = 0 -> prodDone)
  have hpc1_0 : c1.pc (prodAgent r 0) = some (.waiting (cntRmwEm r 0) [] prodCntCont) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_prod]; rfl
  have hcnt1 : c1.mem.cell (cntAddr r) = .of .nat 0 := by
    have hdec : decodeProdGemm T r 0 (cntAddr r) = none := by simp [decodeProdGemm, cntAddr]
    dsimp [c1, cfgSeg, mem1]; simp [hdec, hcnt]
  let c2 : Config PTPC := cfgFire1 c1 (prodAgent r 0) (cntRmwEm r 0)
    (bumpMem l.cells c1.mem ⟨.word (cntAddr r), .add, 1, .atomic .gpu .acqRel⟩ 0) (.prod .prodDone)
  have st2 : step l c1 (.agent (prodAgent r 0)) c2 :=
    .fire hpc1_0 (by simp [cntRmwEm, agent_within_self])
      (.cons (hacc_cnt 0) (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ 0 (fun _ => by change (c1.mem.cell (cntAddr r)).readAs .nat = some 0; rw [hcnt1]; rfl)) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [cntRmwEm])
  -- Step 3: prod(r, 1) prodStore
  have hpc2_1 : c2.pc (prodAgent r 1) = some (.ready (.prod .prodStore)) := by
    dsimp [c2, c1, cfgFire1, cfgSeg]
    rw [Function.update_of_ne (fun e => by have := (prodAgent_inj e).2; cases this),
        Function.update_of_ne (fun e => by have := (prodAgent_inj e).2; cases this)]
    exact hp1
  let mem3 : DistState := { c2.mem with cell := (fun a =>
    if (decodeProdGemm T r 1 a).isSome then
      (match decodeProdGemm T r 1 a with
       | some (slot, pid, t) => .of .fp16 (some (vals r 1 slot pid t))
       | none => c2.mem.cell a)
    else c2.mem.cell a) }
  let c3 : Config PTPC := cfgSeg l c2 (prodAgent r 1) (.prod .prodStore) mem3
  have st3 : step l c2 (.agent (prodAgent r 1)) c3 :=
    .segment hpc2_1 rfl (by rw [negLaunch_prog_prod]; rfl)
      (fun p hp => ⟨prodStore_acc hp, no_inFlight_of_negTraceOk hok2 p⟩)
      (by rw [negLaunch_prog_prod]; rfl)
  have hok3 : NegTraceOk T c3.history := negTraceOk_append_seg hok2 _ _ _
  -- Step 4: prod(r, 1) cntRmw (old = 1 -> prodSetFlag)
  have hpc3_1 : c3.pc (prodAgent r 1) = some (.waiting (cntRmwEm r 1) [] prodCntCont) := by
    dsimp [c3, cfgSeg]; rw [Function.update_self, negLaunch_prog_prod]; rfl
  have hcnt3 : c3.mem.cell (cntAddr r) = .of .nat 1 := by
    have hdec : decodeProdGemm T r 1 (cntAddr r) = none := by simp [decodeProdGemm, cntAddr]
    dsimp [c3, c2, cfgSeg, cfgFire1, mem3]
    simp [hdec, bumpMem, l.cells.read_same, SignalOp.apply]
  let c4 : Config PTPC := cfgFire1 c3 (prodAgent r 1) (cntRmwEm r 1)
    (bumpMem l.cells c3.mem ⟨.word (cntAddr r), .add, 1, .atomic .gpu .acqRel⟩ 1) (.prod .prodSetFlag)
  have st4 : step l c3 (.agent (prodAgent r 1)) c4 :=
    .fire hpc3_1 (by simp [cntRmwEm, agent_within_self])
      (.cons (hacc_cnt 1) (fun _ _ _ _ => no_inFlight_of_negTraceOk hok3 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ 1 (fun _ => by change (c3.mem.cell (cntAddr r)).readAs .nat = some 1; rw [hcnt3]; rfl)) (.nil _))
  have hok4 : NegTraceOk T c4.history := negTraceOk_append_issued hok3 rfl (by simp [cntRmwEm])
  -- Step 5: prod(r, 1) prodSetFlag (idle seg -> waiting flagSetEm)
  have hpc4_1 : c4.pc (prodAgent r 1) = some (.ready (.prod .prodSetFlag)) := by
    dsimp [c4, cfgFire1]; rw [Function.update_self]
  let c5 : Config PTPC := cfgSeg l c4 (prodAgent r 1) (.prod .prodSetFlag) c4.mem
  have st5 : step l c4 (.agent (prodAgent r 1)) c5 :=
    .segment hpc4_1 rfl (by rw [negLaunch_prog_prod]; rfl)
      (fun p hp => by rw [negLaunch_prog_prod] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_prod]; rfl)
  have hok5 : NegTraceOk T c5.history := negTraceOk_append_seg hok4 _ _ _
  -- Step 6: prod(r, 1) flagSetEm -> flagAddr r = 1!
  have hpc5_1 : c5.pc (prodAgent r 1) = some (.waiting (flagSetEm persist r 1) [] (fun _ => .prod .prodResetCnt)) := by
    dsimp [c5, cfgSeg]; rw [Function.update_self, negLaunch_prog_prod]; rfl
  let c6 : Config PTPC := cfgFire1 c5 (prodAgent r 1) (flagSetEm persist r 1)
    (bumpMem l.cells c5.mem ⟨.word (flagAddr r), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩ 0) (.prod .prodResetCnt)
  have st6 : step l c5 (.agent (prodAgent r 1)) c6 :=
    .fire hpc5_1 (by simp [flagSetEm, agent_within_self])
      (.cons hacc_flg (fun _ _ _ _ => no_inFlight_of_negTraceOk hok5 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ 0 (fun h' => by cases h')) (.nil _))
  have hok6 : NegTraceOk T c6.history := negTraceOk_append_issued hok5 rfl (by simp [flagSetEm])
  refine ⟨_, c6, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.nil _)))))),
    hpend, ?_, hok6, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r' pid'; dsimp [barVal, c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg, Machine.trace]
    rw [counterValue_append_issued]; simp only [flagSetEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
    rw [counterValue_append_seg, counterValue_append_issued]; simp only [cntRmwEm, Event.bump?, reduceCtorEq, ↓reduceIte]
    rw [counterValue_append_seg, counterValue_append_issued]; simp only [Event.bump?, reduceCtorEq, ↓reduceIte]
    rw [counterValue_append_seg]
  · intro i hi
    dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg]
    simp only [List.append_assoc]
    exact List.getElem?_append_left hi
  · intro o ho
    dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg] at ho
    simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨rfl, fun _ _ => by simp [Occurrence.owner, prodAgent, prodCta, ringCta, Agent.cta?], fun _ he => by cases he⟩
    · exact ⟨rfl, fun _ _ => by simp [Occurrence.owner, cntRmwEm, prodAgent, prodCta, ringCta, Agent.cta?], fun ae he => by
        simp [Occurrence.event?, cntRmwEm] at he; subst he
        exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr; exact .inl hr.1.symm,
               fun _ hb => by simp [Event.bump?] at hb; exact .inl (by rw [← hb]),
               fun _ _ ha => by simp [Event.acquireOf?] at ha; exact ha.1.symm,
               fun _ _ _ _ hw => by cases hw⟩⟩
    · exact ⟨rfl, fun _ _ => by simp [Occurrence.owner, prodAgent, prodCta, ringCta, Agent.cta?], fun _ he => by cases he⟩
    · exact ⟨rfl, fun _ _ => by simp [Occurrence.owner, cntRmwEm, prodAgent, prodCta, ringCta, Agent.cta?], fun ae he => by
        simp [Occurrence.event?, cntRmwEm] at he; subst he
        exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr; exact .inl hr.1.symm,
               fun _ hb => by simp [Event.bump?] at hb; exact .inl (by rw [← hb]),
               fun _ _ ha => by simp [Event.acquireOf?] at ha; exact ha.1.symm,
               fun _ _ _ _ hw => by cases hw⟩⟩
    · exact ⟨rfl, fun _ _ => by simp [Occurrence.owner, prodAgent, prodCta, ringCta, Agent.cta?], fun _ he => by cases he⟩
    · exact ⟨rfl, fun _ _ => by simp [Occurrence.owner, flagSetEm, prodAgent, prodCta, ringCta, Agent.cta?], fun ae he => by
        simp [Occurrence.event?, flagSetEm] at he; subst he
        exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr; exact .inr hr.1.symm,
               fun _ hb => by simp [Event.bump?] at hb; exact .inr (by rw [← hb]),
               fun _ _ ha => by simp [Event.acquireOf?] at ha,
               fun _ _ _ _ hw => by cases hw⟩⟩
  · intro r' pid t
    dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg]
    simp [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr _ _ _ _ _))]
  · intro r' j' hne
    dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg]
    simp [Function.update_of_ne (fun e => hne (prodAgent_inj e).1)]
  · dsimp [c6, cfgFire1]; simp [bumpMem, l.cells.read_same, SignalOp.apply]
  · intro j slot pid t
    dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg, mem3, mem1]
    have hne_flg : gemmAddr T r j slot pid t ≠ flagAddr r := by simp [gemmAddr, flagAddr]
    have hne_cnt : gemmAddr T r j slot pid t ≠ cntAddr r := by simp [gemmAddr, cntAddr]
    simp only [bumpMem, l.cells.read_other _ _ _ _ hne_flg, l.cells.read_other _ _ _ _ hne_cnt]
    fin_cases j
    · have hd1 : decodeProdGemm T r 1 (gemmAddr T r 0 slot pid t) = none := by
        cases h' : decodeProdGemm T r 1 (gemmAddr T r 0 slot pid t) with
        | none => rfl
        | some u => rcases u with ⟨s', p', t'⟩; have := (gemmAddr_inj (decodeProdGemm_eq_some_iff.mp h')).2.1; cases this
      simp [hd1, decodeProdGemm_eq_some_iff.mpr rfl]
    · simp [decodeProdGemm_eq_some_iff.mpr rfl]
  · intro p hng hnc hnf
    dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg, mem3, mem1]
    have hd : ∀ j : Fin 2, decodeProdGemm T r j p = none := fun j => by
      cases h' : decodeProdGemm T r j p with
      | none => rfl
      | some u => rcases u with ⟨s', p', t'⟩; exact (hng j s' p' t' (decodeProdGemm_eq_some_iff.mp h')).elim
    simp [bumpMem, l.cells.read_other _ _ _ _ hnf, l.cells.read_other _ _ _ _ hnc, hd 0, hd 1]

/-- Step a single ring thread `(r, pid, t)` from `rWaitFlag` through `waitFlag` and `r0Compute`
(plus emitting `barArrEm` if `v ≠ .noPubBar`, or `fenceEm` if `v = .noPubBar`). -/
private theorem neg_step_thr_to_r0Bar {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2) (t : Fin T)
    (hpc : c.pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)))
    (hflg : c.mem.cell (flagAddr r) = .of .nat 1)
    (hgemm0 : c.mem.cell (gemmAddr T r (peer r) 0 pid t) = .of .fp16 (some (vals r (peer r) 0 pid t)))
    (hgemm1 : c.mem.cell (gemmAddr T r (peer r) 1 pid t) = .of .fp16 (some (vals r (peer r) 1 pid t)))
    (hpend : c.pending = [])
    (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.pending = [] ∧
      NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∃ iR0, c.history.length ≤ iR0 ∧ c'.history[iR0]? = some (ringR0Occ T r pid t)) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid t ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar r pid) ∧
          (∀ b, ae.2.bump? = some b → b.counter = ctaBar r pid) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (flagAddr r)) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr r))) ∧
      c'.pc (ringThr r pid t) = some (.ready (if v = .noPubBar then (if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr) else .ring .r0Bar1Wait)) ∧
      (∀ a ≠ ringThr r pid t, c'.pc a = c.pc a) ∧
      (∀ r' pid', barVal c' (ctaBar r' pid') =
        if v = .noPubBar then barVal c (ctaBar r' pid')
        else if r' = r ∧ pid' = pid then barVal c (ctaBar r' pid') + 1 else barVal c (ctaBar r' pid')) ∧
      c'.mem.cell (symmBufAddr T (peer r) (peer r) pid t) =
        .of .fp16 (some (vals r (peer r) 0 pid t + vals r (peer r) 1 pid t)) ∧
      (∀ p, p ≠ symmBufAddr T (peer r) (peer r) pid t → c'.mem.cell p = c.mem.cell p) := by
  let l := negLaunch v T persist reach w vals
  have hacc_wf : (waitFlagEm r pid t).event.AccessibleBy l.symm (waitFlagEm r pid t).actor :=
    fun k p m hm => by simp [waitFlagEm, Event.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, flagAddr, waitFlagEm, ringThr, ringCta, Agent.rankOf]
  -- Step 1: rWaitFlag (idle seg -> waiting waitFlagEm)
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t) (.ring .rWaitFlag) c.mem
  have st1 : step l c (.agent (ringThr r pid t)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  -- Step 2: fire waitFlagEm -> ready r0Compute
  have hpc1 : c1.pc (ringThr r pid t) = some (.waiting (waitFlagEm r pid t) [] (fun _ => .ring .r0Compute)) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
  let c2 : Config PTPC := cfgFire1 c1 (ringThr r pid t) (waitFlagEm r pid t) c1.mem (.ring .r0Compute)
  have st2 : step l c1 (.agent (ringThr r pid t)) c2 :=
    .fire hpc1 (by simp [waitFlagEm, agent_within_self])
      (.cons hacc_wf (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.wait _ _ _ _ _ 1 (by change (c1.mem.cell (flagAddr r)).readAs .nat = some 1; dsimp [c1, cfgSeg]; rw [hflg]; rfl) rfl) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [waitFlagEm])
  -- Step 3: r0Compute segment!
  have hpc2 : c2.pc (ringThr r pid t) = some (.ready (.ring .r0Compute)) := by
    dsimp [c2, cfgFire1]; rw [Function.update_self]
  let mem3 : DistState := { c2.mem with cell := fun p => if (p == symmBufAddr T (peer r) (peer r) pid t) then
    (.of .fp16 (some (vals r (peer r) 0 pid t + vals r (peer r) 1 pid t))) else c2.mem.cell p }
  have hrun3 : ((l.program (ringThr r pid t)).segment (.ring .r0Compute)).run c2.mem = some mem3 := by
    rw [negLaunch_prog_ring]; change (ringR0Seg T r pid t).run c2.mem = _
    dsimp [c2, c1, cfgFire1, cfgSeg, mem3]; simp [ringR0Seg, mkThreadGlobalSeg, hgemm0, hgemm1]
  let c3 : Config PTPC := cfgSeg l c2 (ringThr r pid t) (.ring .r0Compute) mem3
  have st3 : step l c2 (.agent (ringThr r pid t)) c3 :=
    .segment hpc2 rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => ⟨by rw [negLaunch_prog_ring] at hp; exact r0Seg_acc hp, no_inFlight_of_negTraceOk hok2 p⟩) hrun3
  have hok3 : NegTraceOk T c3.history := negTraceOk_append_seg hok2 _ _ _
  -- Step 4: fire either fenceEm (noPubBar) or barArrEm (all others)
  by_cases hnp : v = .noPubBar
  · subst hnp
    have hpc3 : c3.pc (ringThr r pid t) = some (.waiting (fenceEm r pid t) [] (fun _ => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)) := by
      dsimp [c3, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
    let c4 : Config PTPC := cfgFire1 c3 (ringThr r pid t) (fenceEm r pid t) c3.mem
      (if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
    have st4 : step l c3 (.agent (ringThr r pid t)) c4 :=
      .fire hpc3 (by simp [fenceEm, agent_within_self])
        (.cons (by simp [fenceEm, Event.AccessibleBy, Event.accesses])
          (fun _ _ _ _ => no_inFlight_of_negTraceOk hok3 _) (no_pendingFence_of_nil (by exact hpend) _)
          (.fence _ _) (.nil _))
    have hok4 : NegTraceOk T c4.history := negTraceOk_append_issued hok3 rfl (by simp [fenceEm])
    refine ⟨_, c4, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _)))),
      hpend, hok4, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i hi; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
    · refine ⟨c.history.length + 2, by omega, ?_⟩
      dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg]
      simp only [List.append_assoc, List.cons_append, List.nil_append]
      rw [List.getElem?_append_right (by omega)]
      have hidx : c.history.length + 2 - c.history.length = 2 := by omega
      rw [hidx]; simp [l, negLaunch_prog_ring, negRingThrProg, ringR0Seg, mkThreadGlobalSeg, ringR0Occ]
    · intro o ho; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
      rcases ho with rfl | rfl | rfl | rfl
      · exact ⟨rfl, fun _ he => by cases he⟩
      · exact ⟨rfl, fun ae he => by
          simp [Occurrence.event?, waitFlagEm] at he; subst he
          exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr,
                 fun _ hb => by simp [Event.bump?] at hb,
                 fun _ _ ha _ => by simp [Event.acquireOf?] at ha; exact ha.1.symm,
                 fun _ _ _ _ hw => by cases hw; rfl⟩⟩
      · exact ⟨rfl, fun _ he => by cases he⟩
      · exact ⟨rfl, fun ae he => by simp [Occurrence.event?, fenceEm] at he; subst he; simp [Event.releaseOf?, Event.bump?, Event.acquireOf?]⟩
    · dsimp [c4, cfgFire1]; simp [Function.update_self]
    · intro a hne; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg]; simp [Function.update_of_ne hne]
    · intro r' pid'; dsimp [barVal, c4, c3, c2, c1, cfgFire1, cfgSeg, Machine.trace]
      rw [counterValue_append_issued]; simp only [fenceEm, Event.bump?]
      rw [counterValue_append_seg, counterValue_append_issued]; simp only [waitFlagEm, Event.bump?]
      rw [counterValue_append_seg]
    · dsimp [c4, c3, cfgFire1, cfgSeg, mem3]; simp
    · intro p hp; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg, mem3]
      simp [show (p == symmBufAddr T (peer r) (peer r) pid t) = false by simpa using hp]
  · have hpc3 : c3.pc (ringThr r pid t) = some (.waiting (barArrEm r pid t) [] (fun _ => .ring .r0Bar1Wait)) := by
      dsimp [c3, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; simp [negRingThrProg, negRingNext, Next.cursor, hnp]
    let c4 : Config PTPC := cfgFire1 c3 (ringThr r pid t) (barArrEm r pid t)
      (bumpMem l.cells c3.mem ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩ (barVal c3 (ctaBar r pid))) (.ring .r0Bar1Wait)
    have st4 : step l c3 (.agent (ringThr r pid t)) c4 :=
      .fire hpc3 (by simp [barArrEm, agent_within_self])
        (.cons (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar])
          (fun _ _ _ _ => no_inFlight_of_negTraceOk hok3 _) (no_pendingFence_of_nil (by exact hpend) _)
          (.bump _ _ (barVal c3 (ctaBar r pid)) (fun _ => by
            dsimp only [barVal]; rw [negLaunch_initialCount]; simp [Machine.count?, ctaBar])) (.nil _))
    have hok4 : NegTraceOk T c4.history := negTraceOk_append_issued hok3 rfl (by simp [barArrEm])
    refine ⟨_, c4, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _)))),
      hpend, hok4, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i hi; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
    · refine ⟨c.history.length + 2, by omega, ?_⟩
      dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg]
      simp only [List.append_assoc, List.cons_append, List.nil_append]
      rw [List.getElem?_append_right (by omega)]
      have hidx : c.history.length + 2 - c.history.length = 2 := by omega
      rw [hidx]; simp [l, negLaunch_prog_ring, negRingThrProg, ringR0Seg, mkThreadGlobalSeg, ringR0Occ]
    · intro o ho; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
      rcases ho with rfl | rfl | rfl | rfl
      · exact ⟨rfl, fun _ he => by cases he⟩
      · exact ⟨rfl, fun ae he => by
          simp [Occurrence.event?, waitFlagEm] at he; subst he
          exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr,
                 fun _ hb => by simp [Event.bump?] at hb,
                 fun _ _ ha _ => by simp [Event.acquireOf?] at ha; exact ha.1.symm,
                 fun _ _ _ _ hw => by cases hw; rfl⟩⟩
      · exact ⟨rfl, fun _ he => by cases he⟩
      · exact ⟨rfl, fun ae he => by
          simp [Occurrence.event?, barArrEm] at he; subst he
          exact ⟨fun _ _ h => by simp [Event.releaseOf?] at h; exact h.1.symm,
                 fun _ h => by simp [Event.bump?] at h; rw [← h],
                 fun _ _ h hm => by simp [Event.acquireOf?] at h; obtain ⟨_, rfl⟩ := h; simp [modeAcquires, MemOrder.acquires] at hm,
                 fun _ _ _ _ h => by cases h⟩⟩
    · dsimp [c4, cfgFire1]; simp [Function.update_self, hnp]
    · intro a hne; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg]; simp [Function.update_of_ne hne]
    · intro r' pid'; rw [if_neg hnp]
      dsimp [barVal, c4, c3, c2, c1, cfgFire1, cfgSeg, Machine.trace]
      rw [counterValue_append_issued]; simp only [barArrEm, Event.bump?, SignalOp.apply]
      rw [counterValue_append_seg, counterValue_append_issued]; simp only [waitFlagEm, Event.bump?]
      rw [counterValue_append_seg]
      by_cases hc : r' = r ∧ pid' = pid
      · obtain ⟨rfl, rfl⟩ := hc; simp
      · rw [if_neg (fun e => hc (ctaBar_inj e.symm)), if_neg hc]
    · dsimp [c4, c3, cfgFire1, cfgSeg, mem3]; simp [bumpMem, ctaBar]
    · intro p hp; dsimp [c4, c3, c2, c1, cfgFire1, cfgSeg, mem3]
      simp [bumpMem, ctaBar, hp]

/-- Helper: fire a single idle segment + wait/bump/fence on `ringThr r pid t` in `negLaunch`. -/
private theorem neg_step_idle_barWait {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2) (t : Fin T) (pc : RingPC) (round : Nat) (nextPC : PTPC)
    (hpc : c.pc (ringThr r pid t) = some (.ready (.ring pc)))
    (hseg : (negRingThrProg v T r pid t).segment (.ring pc) = thrIdleSeg (ringCta r pid) t.val)
    (hnxt : negRingNext v T r pid t pc = .emitGroup (barWaitEm T r pid t round) [] (fun _ => nextPC))
    (hge : round * T ≤ barVal c (ctaBar r pid))
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem = c.mem ∧ (∀ r' pid', barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧ c'.pending = [] ∧
      NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid t ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → False) ∧
          (∀ b, ae.2.bump? = some b → False) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → c0 = ctaBar r pid) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = ctaBar r pid)) ∧
      c'.pc (ringThr r pid t) = some (.ready nextPC) ∧
      (∀ a ≠ ringThr r pid t, c'.pc a = c.pc a) := by
  let l := negLaunch v T persist reach w vals
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t) (.ring pc) c.mem
  have st1 : step l c (.agent (ringThr r pid t)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring, hseg]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring, hseg] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring, hseg]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  have hpc1 : c1.pc (ringThr r pid t) = some (.waiting (barWaitEm T r pid t round) [] (fun _ => nextPC)) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; change (negRingNext v T r pid t pc).cursor = _; rw [hnxt]; rfl
  let c2 : Config PTPC := cfgFire1 c1 (ringThr r pid t) (barWaitEm T r pid t round) c1.mem nextPC
  have st2 : step l c1 (.agent (ringThr r pid t)) c2 :=
    .fire hpc1 (by simp [barWaitEm, agent_within_self])
      (.cons (by simp [barWaitEm, Event.AccessibleBy, Event.accesses, ctaBar])
        (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.wait _ _ _ _ _ (barVal c (ctaBar r pid))
          (by rw [negLaunch_initialCount]; simp only [Machine.count?, ctaBar, Option.some.injEq]
              dsimp only [c1, cfgSeg, barVal, Machine.trace]; exact counterValue_append_seg ..)
          (by simp [Cmp.holds]; exact hge)) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [barWaitEm])
  refine ⟨_, c2, .cons st1 (.cons st2 (.nil _)), rfl, ?_, hpend, hok2, ?_, ?_, ?_, ?_⟩
  · intro r' pid'; dsimp [barVal, c2, c1, cfgFire1, cfgSeg, Machine.trace]
    rw [counterValue_append_issued]; simp only [barWaitEm, Event.bump?]; rw [counterValue_append_seg]
  · intro i hi; dsimp [c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
  · intro o ho; dsimp [c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by
        simp [Occurrence.event?, barWaitEm] at he; subst he
        exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr,
               fun _ hb => by simp [Event.bump?] at hb,
               fun _ _ ha => by simp [Event.acquireOf?] at ha; exact ha.1.symm,
               fun _ _ _ _ hw => by cases hw; rfl⟩⟩
  · dsimp [c2, cfgFire1]; rw [Function.update_self]
  · intro a hne; dsimp [c2, c1, cfgFire1, cfgSeg]; simp [Function.update_of_ne hne]

private theorem neg_step_idle_barArr {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2) (t : Fin T) (pc : RingPC) (nextPC : RingPC)
    (hpc : c.pc (ringThr r pid t) = some (.ready (.ring pc)))
    (hseg : (negRingThrProg v T r pid t).segment (.ring pc) = thrIdleSeg (ringCta r pid) t.val)
    (hnxt : negRingNext v T r pid t pc = .emitGroup (barArrEm r pid t) [] (fun _ => .ring nextPC))
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem = c.mem ∧
      (∀ r' pid', barVal c' (ctaBar r' pid') =
        if r' = r ∧ pid' = pid then barVal c (ctaBar r' pid') + 1 else barVal c (ctaBar r' pid')) ∧
      c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid t ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar r pid) ∧
          (∀ b, ae.2.bump? = some b → b.counter = ctaBar r pid) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → False) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → False)) ∧
      c'.pc (ringThr r pid t) = some (.ready (.ring nextPC)) ∧
      (∀ a ≠ ringThr r pid t, c'.pc a = c.pc a) := by
  let l := negLaunch v T persist reach w vals
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t) (.ring pc) c.mem
  have st1 : step l c (.agent (ringThr r pid t)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring, hseg]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring, hseg] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring, hseg]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  have hpc1 : c1.pc (ringThr r pid t) = some (.waiting (barArrEm r pid t) [] (fun _ => .ring nextPC)) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; change (negRingNext v T r pid t pc).cursor = _; rw [hnxt]; rfl
  let c2 : Config PTPC := cfgFire1 c1 (ringThr r pid t) (barArrEm r pid t)
    (bumpMem l.cells c1.mem ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩ (barVal c1 (ctaBar r pid))) (.ring nextPC)
  have st2 : step l c1 (.agent (ringThr r pid t)) c2 :=
    .fire hpc1 (by simp [barArrEm, agent_within_self])
      (.cons (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar])
        (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ (barVal c1 (ctaBar r pid)) (fun _ => by
          dsimp only [barVal]; rw [negLaunch_initialCount]; simp [Machine.count?, ctaBar])) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [barArrEm])
  refine ⟨_, c2, .cons st1 (.cons st2 (.nil _)), ?_, ?_, hpend, hok2, ?_, ?_, ?_, ?_⟩
  · dsimp [c2, c1, cfgFire1, cfgSeg]; simp [bumpMem, ctaBar]
  · intro r' pid'; dsimp [barVal, c2, c1, cfgFire1, cfgSeg, Machine.trace]
    rw [counterValue_append_issued]; simp only [barArrEm, Event.bump?, SignalOp.apply]; rw [counterValue_append_seg]
    by_cases hc : r' = r ∧ pid' = pid
    · obtain ⟨rfl, rfl⟩ := hc; simp
    · rw [if_neg (fun e => hc (ctaBar_inj e.symm)), if_neg hc]
  · intro i hi; dsimp [c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
  · intro o ho; dsimp [c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by
        simp [Occurrence.event?, barArrEm] at he; subst he
        exact ⟨fun _ _ h => by simp [Event.releaseOf?] at h; exact h.1.symm,
               fun _ h => by simp [Event.bump?] at h; rw [← h],
               fun _ _ h hm => by simp [Event.acquireOf?] at h; obtain ⟨_, rfl⟩ := h; simp [modeAcquires, MemOrder.acquires] at hm,
               fun _ _ _ _ h => by cases h⟩⟩
  · dsimp [c2, cfgFire1]; rw [Function.update_self]
  · intro a hne; dsimp [c2, c1, cfgFire1, cfgSeg]; simp [Function.update_of_ne hne]

/-- Helper: run `r0RsRmw` (`old = 0` → `r0Bar2Arr`) on thread 0 of `(r, pid)`. -/
private theorem neg_step_r0RsRmw_first {v : NegVariant} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2)
    (hpc : c.pc (ringThr r pid (⟨0, by omega⟩ : Fin T)) = some (.ready (.ring .r0RsRmw)))
    (hcnt : c.mem.cell (rsCntAddr r (peer r)) = .of .nat 0)
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem.cell (rsCntAddr r (peer r)) = .of .nat 1 ∧
      (∀ p ≠ rsCntAddr r (peer r), c'.mem.cell p = c.mem.cell p) ∧
      (∀ r' pid', barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧ c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid (⟨0, by omega⟩ : Fin T) ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (rsCntAddr r (peer r))) ∧
          (∀ b, ae.2.bump? = some b → b.counter = .word (rsCntAddr r (peer r))) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → c0 = .word (rsCntAddr r (peer r))) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → False)) ∧
      c'.pc (ringThr r pid (⟨0, by omega⟩ : Fin T)) = some (.ready (.ring .r0Bar2Arr)) ∧
      (∀ a ≠ ringThr r pid (⟨0, by omega⟩ : Fin T), c'.pc a = c.pc a) := by
  let l := negLaunch v T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t0) (.ring .r0RsRmw) c.mem
  have st1 : step l c (.agent (ringThr r pid t0)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  have hpc1 : c1.pc (ringThr r pid t0) = some (.waiting (negRsCntRmwEm v r pid t0 (peer r)) [] r0RsCont) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
  have hacc : (negRsCntRmwEm v r pid t0 (peer r)).event.AccessibleBy l.symm (negRsCntRmwEm v r pid t0 (peer r)).actor :=
    fun k p m hm => by simp [negRsCntRmwEm, Event.accesses, Bump.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, rsCntAddr, negRsCntRmwEm, ringThr, ringCta, Agent.rankOf]
  let c2 : Config PTPC := cfgFire1 c1 (ringThr r pid t0) (negRsCntRmwEm v r pid t0 (peer r))
    (bumpMem l.cells c1.mem ⟨.word (rsCntAddr r (peer r)), .add, 1,
      if v = .weakRsCnt then .atomic .sys .release else .atomic .sys .acqRel⟩ 0) (.ring .r0Bar2Arr)
  have st2 : step l c1 (.agent (ringThr r pid t0)) c2 :=
    .fire hpc1 (by simp [negRsCntRmwEm, agent_within_self])
      (.cons hacc (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ 0 (fun _ => by change (c1.mem.cell (rsCntAddr r (peer r))).readAs .nat = some 0; dsimp [c1, cfgSeg]; rw [hcnt]; rfl)) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [negRsCntRmwEm])
  refine ⟨_, c2, .cons st1 (.cons st2 (.nil _)), ?_, ?_, ?_, hpend, hok2, ?_, ?_, ?_, ?_⟩
  · dsimp [c2, cfgFire1]; simp [bumpMem, l.cells.read_same, SignalOp.apply]
  · intro p hp; dsimp [c2, c1, cfgFire1, cfgSeg]
    simp [bumpMem, l.cells.read_other _ _ _ _ hp]
  · intro r' pid'; dsimp [barVal, c2, c1, cfgFire1, cfgSeg, Machine.trace]
    rw [counterValue_append_issued]; simp only [negRsCntRmwEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
    rw [counterValue_append_seg]
  · intro i hi; dsimp [c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
  · intro o ho; dsimp [c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by
        simp [Occurrence.event?, negRsCntRmwEm] at he; subst he
        exact ⟨fun _ _ hr => by split_ifs at hr <;> simp [Event.releaseOf?] at hr <;> exact hr.1.symm,
               fun _ hb => by simp [Event.bump?] at hb; rw [← hb],
               fun _ _ ha => by split_ifs at ha <;> simp [Event.acquireOf?] at ha <;> exact ha.1.symm,
               fun _ _ _ _ hw => by cases hw⟩⟩
  · dsimp [c2, cfgFire1]; rw [Function.update_self]
  · intro a hne; dsimp [c2, c1, cfgFire1, cfgSeg, t0]; simp [Function.update_of_ne hne]

/-- Helper: run `r0RsRmw` (`old = 1`) → `r0Fence` → `r0Signal` on thread 0 of `(r, pid)`, setting
`symmSigAddr (peer r) (peer r) = .of .nat 1`! -/
private theorem neg_step_r0RsRmw_last_signal {v : NegVariant} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2)
    (hpc : c.pc (ringThr r pid (⟨0, by omega⟩ : Fin T)) = some (.ready (.ring .r0RsRmw)))
    (hcnt : c.mem.cell (rsCntAddr r (peer r)) = .of .nat 1)
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem.cell (symmSigAddr (peer r) (peer r)) = .of .nat 1 ∧
      (∀ p, p ≠ rsCntAddr r (peer r) → p ≠ symmSigAddr (peer r) (peer r) → c'.mem.cell p = c.mem.cell p) ∧
      (∀ r' pid', barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧ c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid (⟨0, by omega⟩ : Fin T) ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → v ≠ .weakRsCnt ∧ c0 = .word (rsCntAddr r (peer r))) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → False)) ∧
      c'.pc (ringThr r pid (⟨0, by omega⟩ : Fin T)) = some (.ready (.ring .r0Bar2Arr)) ∧
      (∀ a ≠ ringThr r pid (⟨0, by omega⟩ : Fin T), c'.pc a = c.pc a) := by
  let l := negLaunch v T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  -- 1-2: r0RsRmw (old = 1 -> r0Fence)
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t0) (.ring .r0RsRmw) c.mem
  have st1 : step l c (.agent (ringThr r pid t0)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  have hpc1 : c1.pc (ringThr r pid t0) = some (.waiting (negRsCntRmwEm v r pid t0 (peer r)) [] r0RsCont) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
  have hacc1 : (negRsCntRmwEm v r pid t0 (peer r)).event.AccessibleBy l.symm (negRsCntRmwEm v r pid t0 (peer r)).actor :=
    fun k p m hm => by simp [negRsCntRmwEm, Event.accesses, Bump.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, rsCntAddr, negRsCntRmwEm, ringThr, ringCta, Agent.rankOf]
  let c2 : Config PTPC := cfgFire1 c1 (ringThr r pid t0) (negRsCntRmwEm v r pid t0 (peer r))
    (bumpMem l.cells c1.mem ⟨.word (rsCntAddr r (peer r)), .add, 1,
      if v = .weakRsCnt then .atomic .sys .release else .atomic .sys .acqRel⟩ 1) (.ring .r0Fence)
  have st2 : step l c1 (.agent (ringThr r pid t0)) c2 :=
    .fire hpc1 (by simp [negRsCntRmwEm, agent_within_self])
      (.cons hacc1 (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ 1 (fun _ => by change (c1.mem.cell (rsCntAddr r (peer r))).readAs .nat = some 1; dsimp [c1, cfgSeg]; rw [hcnt]; rfl)) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [negRsCntRmwEm])
  -- 3-4: r0Fence
  have hpc2 : c2.pc (ringThr r pid t0) = some (.ready (.ring .r0Fence)) := by
    dsimp [c2, cfgFire1]; rw [Function.update_self]
  let c3 : Config PTPC := cfgSeg l c2 (ringThr r pid t0) (.ring .r0Fence) c2.mem
  have st3 : step l c2 (.agent (ringThr r pid t0)) c3 :=
    .segment hpc2 rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring]; rfl)
  have hok3 : NegTraceOk T c3.history := negTraceOk_append_seg hok2 _ _ _
  have hpc3 : c3.pc (ringThr r pid t0) = some (.waiting (fenceEm r pid t0) [] (fun _ => .ring .r0Signal)) := by
    dsimp [c3, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
  let c4 : Config PTPC := cfgFire1 c3 (ringThr r pid t0) (fenceEm r pid t0) c3.mem (.ring .r0Signal)
  have st4 : step l c3 (.agent (ringThr r pid t0)) c4 :=
    .fire hpc3 (by simp [fenceEm, agent_within_self])
      (.cons (by simp [fenceEm, Event.AccessibleBy, Event.accesses])
        (fun _ _ _ _ => no_inFlight_of_negTraceOk hok3 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.fence _ _) (.nil _))
  have hok4 : NegTraceOk T c4.history := negTraceOk_append_issued hok3 rfl (by simp [fenceEm])
  -- 5-6: r0Signal
  have hpc4 : c4.pc (ringThr r pid t0) = some (.ready (.ring .r0Signal)) := by
    dsimp [c4, cfgFire1]; rw [Function.update_self]
  let c5 : Config PTPC := cfgSeg l c4 (ringThr r pid t0) (.ring .r0Signal) c4.mem
  have st5 : step l c4 (.agent (ringThr r pid t0)) c5 :=
    .segment hpc4 rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring]; rfl)
  have hok5 : NegTraceOk T c5.history := negTraceOk_append_seg hok4 _ _ _
  have hpc5 : c5.pc (ringThr r pid t0) = some (.waiting (sigSetEm r pid t0 (peer r)) [] (fun _ => .ring .r0Bar2Arr)) := by
    dsimp [c5, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
  have hacc5 : (sigSetEm r pid t0 (peer r)).event.AccessibleBy l.symm (sigSetEm r pid t0 (peer r)).actor :=
    fun k p m hm => by simp [sigSetEm, Event.accesses, Bump.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, l, negLaunch, isSymm, symmSigAddr]
  let c6 : Config PTPC := cfgFire1 c5 (ringThr r pid t0) (sigSetEm r pid t0 (peer r))
    (bumpMem l.cells c5.mem ⟨.word (symmSigAddr (peer r) (peer r)), .set, 1, .shmem .release⟩ 0) (.ring .r0Bar2Arr)
  have st6 : step l c5 (.agent (ringThr r pid t0)) c6 :=
    .fire hpc5 (by simp [sigSetEm, agent_within_self])
      (.cons hacc5 (fun _ _ _ _ => no_inFlight_of_negTraceOk hok5 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.bump _ _ 0 (fun h' => by cases h')) (.nil _))
  have hok6 : NegTraceOk T c6.history := negTraceOk_append_issued hok5 rfl (by simp [sigSetEm])
  refine ⟨_, c6, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.nil _)))))),
    ?_, ?_, ?_, hpend, hok6, ?_, ?_, ?_, ?_⟩
  · dsimp [c6, cfgFire1]; simp [bumpMem, l.cells.read_same, SignalOp.apply]
  · intro p h1 h2; dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg]
    simp [bumpMem, l.cells.read_other _ _ _ _ h1, l.cells.read_other _ _ _ _ h2]
  · intro r' pid'; dsimp [barVal, c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg, Machine.trace]
    rw [counterValue_append_issued]; simp only [sigSetEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
    rw [counterValue_append_seg, counterValue_append_issued]; simp only [fenceEm, Event.bump?]
    rw [counterValue_append_seg, counterValue_append_issued]; simp only [negRsCntRmwEm, Event.bump?, reduceCtorEq, ↓reduceIte]
    rw [counterValue_append_seg]
  · intro i hi; dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
  · intro o ho; dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl | rfl | rfl | rfl | rfl
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by
        simp [Occurrence.event?, negRsCntRmwEm] at he; subst he
        exact ⟨fun _ _ ha hm => by
                 split_ifs at ha with hwk
                 · simp [Event.acquireOf?] at ha; obtain ⟨_, rfl⟩ := ha; simp [modeAcquires, MemOrder.acquires] at hm
                 · simp [Event.acquireOf?] at ha; exact ⟨hwk, ha.1.symm⟩,
               fun _ _ _ _ hw => by cases hw⟩⟩
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by simp [Occurrence.event?, fenceEm] at he; subst he; exact ⟨fun _ _ h _ => by simp [Event.acquireOf?] at h, fun _ _ _ _ h => by cases h⟩⟩
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by simp [Occurrence.event?, sigSetEm] at he; subst he; exact ⟨fun _ _ h _ => by simp [Event.acquireOf?] at h, fun _ _ _ _ h => by cases h⟩⟩
  · dsimp [c6, cfgFire1]; rw [Function.update_self]
  · intro a hne; dsimp [c6, c5, c4, c3, c2, c1, cfgFire1, cfgSeg, t0]; simp [Function.update_of_ne hne]

/-- Helper: fire `waitSigEm` (with `v ≠ .stuckWait`) on thread 0 of `(r, pid)` when `symmSigAddr r r = 1`. -/
private theorem neg_step_waitSig {v : NegVariant} (hv : v ≠ .stuckWait)
    {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {c : Config PTPC} (r pid : Fin 2)
    (hpc : c.pc (ringThr r pid (⟨0, by omega⟩ : Fin T)) = some (.ready (.ring .r1WaitSig)))
    (hsig : c.mem.cell (symmSigAddr r r) = .of .nat 1)
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem = c.mem ∧ (∀ r' pid', barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧ c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid (⟨0, by omega⟩ : Fin T) ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → False) ∧
          (∀ b, ae.2.bump? = some b → False) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → c0 = .word (symmSigAddr r r)) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (symmSigAddr r r))) ∧
      c'.pc (ringThr r pid (⟨0, by omega⟩ : Fin T)) = some (.ready (if v = .noWaitBar then .ring .r1Compute else .ring .r1Bar3Arr)) ∧
      (∀ a ≠ ringThr r pid (⟨0, by omega⟩ : Fin T), c'.pc a = c.pc a) := by
  let l := negLaunch v T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t0) (.ring .r1WaitSig) c.mem
  have st1 : step l c (.agent (ringThr r pid t0)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => by rw [negLaunch_prog_ring] at hp; exact (idle_acc_empty hp).elim) (by rw [negLaunch_prog_ring]; rfl)
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  have hpc1 : c1.pc (ringThr r pid t0) = some (.waiting (negWaitSigEm v r pid t0) [] (fun _ => if v = .noWaitBar then .ring .r1Compute else .ring .r1Bar3Arr)) := by
    dsimp [c1, cfgSeg]; rw [Function.update_self, negLaunch_prog_ring]; rfl
  have hacc : (negWaitSigEm v r pid t0).event.AccessibleBy l.symm (negWaitSigEm v r pid t0).actor :=
    fun k p m hm => by simp [negWaitSigEm, Event.accesses] at hm; rw [hm.2.1]; simp [AccessibleAt, Accessible, symmSigAddr, negWaitSigEm, ringThr, ringCta, Agent.rankOf]
  let c2 : Config PTPC := cfgFire1 c1 (ringThr r pid t0) (negWaitSigEm v r pid t0) c1.mem
    (if v = .noWaitBar then .ring .r1Compute else .ring .r1Bar3Arr)
  have st2 : step l c1 (.agent (ringThr r pid t0)) c2 :=
    .fire hpc1 (by simp [negWaitSigEm, agent_within_self])
      (.cons hacc (fun _ _ _ _ => no_inFlight_of_negTraceOk hok1 _) (no_pendingFence_of_nil (by exact hpend) _)
        (.wait _ _ _ _ _ 1 (by change (c1.mem.cell (symmSigAddr r r)).readAs .nat = some 1; dsimp [c1, cfgSeg]; rw [hsig]; rfl)
          (by simp [Cmp.holds, if_neg hv])) (.nil _))
  have hok2 : NegTraceOk T c2.history := negTraceOk_append_issued hok1 rfl (by simp [negWaitSigEm])
  refine ⟨_, c2, .cons st1 (.cons st2 (.nil _)), rfl, ?_, hpend, hok2, ?_, ?_, ?_, ?_⟩
  · intro r' pid'; dsimp [barVal, c2, c1, cfgFire1, cfgSeg, Machine.trace]
    rw [counterValue_append_issued]; simp only [negWaitSigEm, Event.bump?]; rw [counterValue_append_seg]
  · intro i hi; dsimp [c2, c1, cfgFire1, cfgSeg]; simp only [List.append_assoc]; exact List.getElem?_append_left hi
  · intro o ho; dsimp [c2, c1, cfgFire1, cfgSeg] at ho; simp only [List.append_assoc, List.cons_append, List.nil_append, List.drop_left] at ho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    rcases ho with rfl | rfl
    · exact ⟨rfl, fun _ he => by cases he⟩
    · exact ⟨rfl, fun ae he => by
        simp [Occurrence.event?, negWaitSigEm] at he; subst he
        exact ⟨fun _ _ hr => by simp [Event.releaseOf?] at hr,
               fun _ hb => by simp [Event.bump?] at hb,
               fun _ _ ha => by simp [Event.acquireOf?] at ha; exact ha.1.symm,
               fun _ _ _ _ hw => by cases hw; rfl⟩⟩
  · dsimp [c2, cfgFire1]; rw [Function.update_self]
  · intro a hne; dsimp [c2, c1, cfgFire1, cfgSeg, t0]; simp [Function.update_of_ne hne]

/-- Helper: execute `r1Compute` segment on `(r, pid, t)`, recording `ringR1Occ T r pid t`! -/
private theorem neg_step_r1Compute {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2) (t : Fin T) {bval : ℝ}
    (hpc : c.pc (ringThr r pid t) = some (.ready (.ring .r1Compute)))
    (hg0 : c.mem.cell (gemmAddr T r r 0 pid t) = .of .fp16 (some (vals r r 0 pid t)))
    (hg1 : c.mem.cell (gemmAddr T r r 1 pid t) = .of .fp16 (some (vals r r 1 pid t)))
    (hsb : c.mem.cell (symmBufAddr T r r pid t) = .of .fp16 (some bval))
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      c'.history[c.history.length]? = some (ringR1Occ T r pid t) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner = ringThr r pid t ∧ ∀ ae, o.event? = some ae → False) ∧
      (∀ a ≠ ringThr r pid t, c'.pc a = c.pc a) ∧
      (∀ p ≠ outAddr T r pid t, c'.mem.cell p = c.mem.cell p) := by
  let l := negLaunch v T persist reach w vals
  let mem1 : DistState := { c.mem with cell := fun p => if (p == outAddr T r pid t) then
    (.of .fp16 (some ((vals r r 0 pid t + vals r r 1 pid t) + bval))) else c.mem.cell p }
  have hrun : ((l.program (ringThr r pid t)).segment (.ring .r1Compute)).run c.mem = some mem1 := by
    rw [negLaunch_prog_ring]; change (ringR1Seg T r pid t).run c.mem = _
    dsimp [mem1]; simp [ringR1Seg, mkThreadGlobalSeg, hg0, hg1, hsb]
  let c1 : Config PTPC := cfgSeg l c (ringThr r pid t) (.ring .r1Compute) mem1
  have st : step l c (.agent (ringThr r pid t)) c1 :=
    .segment hpc rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun p hp => ⟨by rw [negLaunch_prog_ring] at hp; exact r1Seg_acc hp, no_inFlight_of_negTraceOk hok p⟩) hrun
  have hok1 : NegTraceOk T c1.history := negTraceOk_append_seg hok _ _ _
  refine ⟨_, c1, .cons st (.nil _), hpend, hok1, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi; dsimp [c1, cfgSeg]; exact List.getElem?_append_left hi
  · dsimp [c1, cfgSeg]; rw [List.getElem?_append_right (le_refl _)]; simp [l, negLaunch_prog_ring, negRingThrProg, ringR1Seg, mkThreadGlobalSeg, ringR1Occ]
  · intro o ho; dsimp [c1, cfgSeg] at ho; rw [List.drop_left] at ho; simp at ho; subst ho
    exact ⟨rfl, fun _ he => by cases he⟩
  · intro a hne; dsimp [c1, cfgSeg]; rw [Function.update_of_ne hne]
  · intro p hp; dsimp [c1, cfgSeg, mem1]; simp [show (p == outAddr T r pid t) = false by simpa using hp]

/-- Helper: run ALL `T` threads of CTA `(r, pid)` through `rWaitFlag → waitFlag → r0Compute → barArr1`
(when `v ≠ .noPubBar`). -/
private theorem neg_run_cta_phase1 {v : NegVariant} (hv : v ≠ .noPubBar)
    {T : Nat} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2)
    (hpcs : ∀ t : Fin T, c.pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)))
    (habs0 : barVal c (ctaBar r pid) = 0)
    (hflg : c.mem.cell (flagAddr r) = .of .nat 1)
    (hgemm : ∀ j slot t, c.mem.cell (gemmAddr T r j slot pid t) = .of .fp16 (some (vals r j slot pid t)))
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ t : Fin T, ∃ iR0, c.history.length ≤ iR0 ∧ c'.history[iR0]? = some (ringR0Occ T r pid t)) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner.cta? = some (ringCta r pid) ∧ o.owner.rankOf = r.val ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar r pid) ∧
          (∀ b, ae.2.bump? = some b → b.counter = ctaBar r pid) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (flagAddr r)) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr r))) ∧
      (∀ t : Fin T, c'.pc (ringThr r pid t) = some (.ready (.ring .r0Bar1Wait))) ∧
      (∀ a, (∀ t : Fin T, a ≠ ringThr r pid t) → c'.pc a = c.pc a) ∧
      barVal c' (ctaBar r pid) = T ∧
      (∀ r' pid', ¬ (r' = r ∧ pid' = pid) → barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧
      (∀ t : Fin T, c'.mem.cell (symmBufAddr T (peer r) (peer r) pid t) =
        .of .fp16 (some (vals r (peer r) 0 pid t + vals r (peer r) 1 pid t))) ∧
      (∀ p, (∀ t : Fin T, p ≠ symmBufAddr T (peer r) (peer r) pid t) → c'.mem.cell p = c.mem.cell p) := by
  let Inv : Nat → Config PTPC → Prop := fun k d =>
    d.pending = [] ∧ NegTraceOk T d.history ∧
    (∀ i < c.history.length, d.history[i]? = c.history[i]?) ∧
    (∀ t : Fin T, t.val < k → ∃ iR0, c.history.length ≤ iR0 ∧ d.history[iR0]? = some (ringR0Occ T r pid t)) ∧
    (∀ o ∈ d.history.drop c.history.length,
      o.owner.cta? = some (ringCta r pid) ∧ o.owner.rankOf = r.val ∧
      ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar r pid) ∧
        (∀ b, ae.2.bump? = some b → b.counter = ctaBar r pid) ∧
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (flagAddr r)) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr r))) ∧
    (∀ t : Fin T, d.pc (ringThr r pid t) = some (.ready (if t.val < k then .ring .r0Bar1Wait else .ring .rWaitFlag))) ∧
    (∀ a, (∀ t : Fin T, a ≠ ringThr r pid t) → d.pc a = c.pc a) ∧
    barVal d (ctaBar r pid) = k ∧
    (∀ r' pid', ¬ (r' = r ∧ pid' = pid) → barVal d (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧
    (∀ t : Fin T, t.val < k → d.mem.cell (symmBufAddr T (peer r) (peer r) pid t) =
      .of .fp16 (some (vals r (peer r) 0 pid t + vals r (peer r) 1 pid t))) ∧
    (∀ p, (∀ t : Fin T, p ≠ symmBufAddr T (peer r) (peer r) pid t) → d.mem.cell p = c.mem.cell p)
  have h0 : Inv 0 c :=
    ⟨hpend, hok, fun _ _ => rfl, fun _ h => by omega,
     (fun _ ho => by rw [List.drop_length] at ho; cases ho),
     fun t => by simp [hpcs t], fun _ _ => rfl, habs0, fun _ _ _ => rfl,
     fun _ h => by omega, fun _ _ => rfl⟩
  obtain ⟨sc, cf, hrun, hfin⟩ := run_for_fin (l := negLaunch v T persist reach w vals) Inv (n := T) (fun k hk d hd => by
    obtain ⟨dpend, dok, dpref, dr0, ddrop, dpc, doth, dabs, dabs_o, dsb, dmem⟩ := hd
    let tk : Fin T := ⟨k, hk⟩
    have hpc_k : d.pc (ringThr r pid tk) = some (.ready (.ring .rWaitFlag)) := by simpa [tk] using dpc tk
    have hflg_d : d.mem.cell (flagAddr r) = .of .nat 1 := by
      rw [dmem _ (fun _ => by simp [flagAddr, symmBufAddr])]; exact hflg
    have hg0_d : d.mem.cell (gemmAddr T r (peer r) 0 pid tk) = .of .fp16 (some (vals r (peer r) 0 pid tk)) := by
      rw [dmem _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact hgemm (peer r) 0 tk
    have hg1_d : d.mem.cell (gemmAddr T r (peer r) 1 pid tk) = .of .fp16 (some (vals r (peer r) 1 pid tk)) := by
      rw [dmem _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact hgemm (peer r) 1 tk
    obtain ⟨sc1, d', hr1, dp', dok', dpref', ⟨iR0, hiR0_ge, hiR0⟩, ddrop', dpc', doth', dabs', dsb', dmem'⟩ :=
      neg_step_thr_to_r0Bar (v := v) (vals := vals) r pid tk hpc_k hflg_d hg0_d hg1_d dpend dok
    have hlen_le : c.history.length ≤ d.history.length := by
      by_contra hlt; have h1 := dpref (d.history.length) (by omega)
      rw [List.getElem?_eq_none (le_refl _)] at h1
      have h2 := List.getElem?_eq_getElem (by omega : d.history.length < c.history.length); rw [h2] at h1; cases h1
    refine ⟨sc1, d', hr1, dp', dok',
      fun i hi => (dpref' i (lt_of_lt_of_le hi hlen_le)).trans (dpref i hi),
      fun t ht => by
        by_cases he : t = tk
        · subst he; exact ⟨iR0, le_trans hlen_le hiR0_ge, hiR0⟩
        · obtain ⟨i0, hge0, hi0⟩ := dr0 t (by have : t.val ≠ k := fun e => he (Fin.ext e); omega)
          have hlt0 : i0 < d.history.length := by by_contra h'; rw [List.getElem?_eq_none (by omega)] at hi0; cases hi0
          exact ⟨i0, hge0, (dpref' i0 hlt0).trans hi0⟩,
      fun o ho => by
        obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ho
        rw [List.getElem_drop] at *
        have hidx' : c.history.length + idx < d'.history.length := by simp at hidx; omega
        by_cases hlt : c.history.length + idx < d.history.length
        · have hmem : d.history[c.history.length + idx] ∈ d.history.drop c.history.length := by
            have := List.getElem_mem (l := d.history.drop c.history.length) (n := idx) (by simp; omega)
            simpa [List.getElem_drop] using this
          have heq : d'.history[c.history.length + idx] = d.history[c.history.length + idx] :=
            Option.some.inj ((List.getElem?_eq_getElem hidx').symm.trans ((dpref' _ hlt).trans (List.getElem?_eq_getElem hlt)))
          rw [heq]; exact ddrop _ hmem
        · have hmem : d'.history[c.history.length + idx] ∈ d'.history.drop d.history.length := by
            have := List.getElem_mem (l := d'.history.drop d.history.length) (n := c.history.length + idx - d.history.length) (by simp at hidx ⊢; omega)
            simpa [List.getElem_drop, show d.history.length + (c.history.length + idx - d.history.length) = c.history.length + idx by omega] using this
          obtain ⟨hown, hae⟩ := ddrop' _ hmem
          exact ⟨by rw [hown]; rfl, by rw [hown]; rfl, hae⟩,
      fun t => by
        by_cases he : t = tk
        · subst he; rw [dpc', if_neg hv]; simp [tk]
        · rw [doth' _ (fun e => he (ringThr_inj e).2.2), dpc t]
          have : t.val ≠ k := fun e => he (Fin.ext e)
          have : (t.val < k + 1) ↔ (t.val < k) := by omega
          simp [this],
      fun a ha => (doth' a (ha tk)).trans (doth a ha),
      by rw [dabs' r pid, if_neg hv, if_pos ⟨rfl, rfl⟩, dabs],
      fun r' pid' hne => by rw [dabs' r' pid', if_neg hv, if_neg hne]; exact dabs_o r' pid' hne,
      fun t ht => by
        by_cases he : t = tk
        · subst he; exact dsb'
        · rw [dmem' _ (fun e => he (symmBufAddr_inj e).2.2.2)]
          exact dsb t (by have : t.val ≠ k := fun e => he (Fin.ext e); omega),
      fun p hp => (dmem' p (hp tk)).trans (dmem p hp)⟩) h0
  exact ⟨sc, cf, hrun, hfin.1, hfin.2.1, hfin.2.2.1, fun t => hfin.2.2.2.1 t t.isLt,
    hfin.2.2.2.2.1, fun t => by simpa [t.isLt] using hfin.2.2.2.2.2.1 t,
    hfin.2.2.2.2.2.2.1, hfin.2.2.2.2.2.2.2.1, hfin.2.2.2.2.2.2.2.2.1,
    fun t => hfin.2.2.2.2.2.2.2.2.2.1 t t.isLt, hfin.2.2.2.2.2.2.2.2.2.2⟩

/-- Helper: run ALL `T` threads of CTA `(r, pid)` through a uniform idle `barArr` stage
(e.g. `r0Bar2Arr → r0Bar2Wait` or `r1Bar3Arr → r1Bar3Wait`). -/
private theorem neg_run_cta_barArr {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2) (pc nextPC : RingPC)
    (hpcs : ∀ t : Fin T, c.pc (ringThr r pid t) = some (.ready (.ring pc)))
    (hseg : ∀ t : Fin T, (negRingThrProg v T r pid t).segment (.ring pc) = thrIdleSeg (ringCta r pid) t.val)
    (hnxt : ∀ t : Fin T, negRingNext v T r pid t pc = .emitGroup (barArrEm r pid t) [] (fun _ => .ring nextPC))
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem = c.mem ∧ c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner.cta? = some (ringCta r pid) ∧ o.owner.rankOf = r.val ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar r pid) ∧
          (∀ b, ae.2.bump? = some b → b.counter = ctaBar r pid) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → False) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → False)) ∧
      (∀ t : Fin T, c'.pc (ringThr r pid t) = some (.ready (.ring nextPC))) ∧
      (∀ a, (∀ t : Fin T, a ≠ ringThr r pid t) → c'.pc a = c.pc a) ∧
      barVal c' (ctaBar r pid) = barVal c (ctaBar r pid) + T ∧
      (∀ r' pid', ¬ (r' = r ∧ pid' = pid) → barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) := by
  let Inv : Nat → Config PTPC → Prop := fun k d =>
    d.mem = c.mem ∧ d.pending = [] ∧ NegTraceOk T d.history ∧
    (∀ i < c.history.length, d.history[i]? = c.history[i]?) ∧
    (∀ o ∈ d.history.drop c.history.length,
      o.owner.cta? = some (ringCta r pid) ∧ o.owner.rankOf = r.val ∧
      ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar r pid) ∧
        (∀ b, ae.2.bump? = some b → b.counter = ctaBar r pid) ∧
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → False) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → False)) ∧
    (∀ t : Fin T, d.pc (ringThr r pid t) = some (.ready (if t.val < k then .ring nextPC else .ring pc))) ∧
    (∀ a, (∀ t : Fin T, a ≠ ringThr r pid t) → d.pc a = c.pc a) ∧
    barVal d (ctaBar r pid) = barVal c (ctaBar r pid) + k ∧
    (∀ r' pid', ¬ (r' = r ∧ pid' = pid) → barVal d (ctaBar r' pid') = barVal c (ctaBar r' pid'))
  have h0 : Inv 0 c :=
    ⟨rfl, hpend, hok, fun _ _ => rfl, (fun _ ho => by rw [List.drop_length] at ho; cases ho),
     fun t => by simp [hpcs t], fun _ _ => rfl, by omega, fun _ _ _ => rfl⟩
  obtain ⟨sc, cf, hrun, hfin⟩ := run_for_fin (l := negLaunch v T persist reach w vals) Inv (n := T) (fun k hk d hd => by
    obtain ⟨dmem, dpend, dok, dpref, ddrop, dpc, doth, dabs, dabs_o⟩ := hd
    let tk : Fin T := ⟨k, hk⟩
    have hpc_k : d.pc (ringThr r pid tk) = some (.ready (.ring pc)) := by simpa [tk] using dpc tk
    obtain ⟨sc1, d', hr1, dmem', dabs', dp', dok', dpref', ddrop', dpc', doth'⟩ :=
      neg_step_idle_barArr (v := v) (vals := vals) r pid tk pc nextPC hpc_k (hseg tk) (hnxt tk) dpend dok
    have hlen_le : c.history.length ≤ d.history.length := by
      by_contra hlt; have h1 := dpref (d.history.length) (by omega)
      rw [List.getElem?_eq_none (le_refl _)] at h1
      have h2 := List.getElem?_eq_getElem (by omega : d.history.length < c.history.length); rw [h2] at h1; cases h1
    refine ⟨sc1, d', hr1, dmem'.trans dmem, dp', dok',
      fun i hi => (dpref' i (lt_of_lt_of_le hi hlen_le)).trans (dpref i hi),
      fun o ho => by
        obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ho
        rw [List.getElem_drop] at *
        have hidx' : c.history.length + idx < d'.history.length := by simp at hidx; omega
        by_cases hlt : c.history.length + idx < d.history.length
        · have hmem : d.history[c.history.length + idx] ∈ d.history.drop c.history.length := by
            have := List.getElem_mem (l := d.history.drop c.history.length) (n := idx) (by simp; omega)
            simpa [List.getElem_drop] using this
          have heq : d'.history[c.history.length + idx] = d.history[c.history.length + idx] :=
            Option.some.inj ((List.getElem?_eq_getElem hidx').symm.trans ((dpref' _ hlt).trans (List.getElem?_eq_getElem hlt)))
          rw [heq]; exact ddrop _ hmem
        · have hmem : d'.history[c.history.length + idx] ∈ d'.history.drop d.history.length := by
            have := List.getElem_mem (l := d'.history.drop d.history.length) (n := c.history.length + idx - d.history.length) (by simp at hidx ⊢; omega)
            simpa [List.getElem_drop, show d.history.length + (c.history.length + idx - d.history.length) = c.history.length + idx by omega] using this
          obtain ⟨hown, hae⟩ := ddrop' _ hmem
          exact ⟨by rw [hown]; rfl, by rw [hown]; rfl, hae⟩,
      fun t => by
        by_cases he : t = tk
        · subst he; rw [dpc']; simp [tk]
        · rw [doth' _ (fun e => he (ringThr_inj e).2.2), dpc t]
          have : t.val ≠ k := fun e => he (Fin.ext e)
          have : (t.val < k + 1) ↔ (t.val < k) := by omega
          simp [this],
      fun a ha => (doth' a (ha tk)).trans (doth a ha),
      by rw [dabs' r pid, if_pos ⟨rfl, rfl⟩, dabs]; omega,
      fun r' pid' hne => by rw [dabs' r' pid', if_neg hne]; exact dabs_o r' pid' hne⟩) h0
  exact ⟨sc, cf, hrun, hfin.1, hfin.2.1, hfin.2.2.1, hfin.2.2.2.1, hfin.2.2.2.2.1,
    fun t => by simpa [t.isLt] using hfin.2.2.2.2.2.1 t,
    hfin.2.2.2.2.2.2.1, hfin.2.2.2.2.2.2.2.1, hfin.2.2.2.2.2.2.2.2⟩

/-- Helper: run ALL `T` threads of CTA `(r, pid)` through a `barWait` stage (allowing thread-dependent
nextPC, e.g. `if t.val == 0 then ... else ...`). -/
private theorem neg_run_cta_barWait {v : NegVariant} {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {c : Config PTPC} (r pid : Fin 2) (pc : RingPC) (round : Nat) (nextPC : Fin T → PTPC)
    (hpcs : ∀ t : Fin T, c.pc (ringThr r pid t) = some (.ready (.ring pc)))
    (hseg : ∀ t : Fin T, (negRingThrProg v T r pid t).segment (.ring pc) = thrIdleSeg (ringCta r pid) t.val)
    (hnxt : ∀ t : Fin T, negRingNext v T r pid t pc = .emitGroup (barWaitEm T r pid t round) [] (fun _ => nextPC t))
    (hge : round * T ≤ barVal c (ctaBar r pid))
    (hpend : c.pending = []) (hok : NegTraceOk T c.history) :
    ∃ sc c', Run (negLaunch v T persist reach w vals) c sc c' ∧
      c'.mem = c.mem ∧ (∀ r' pid', barVal c' (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧ c'.pending = [] ∧ NegTraceOk T c'.history ∧
      (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
      (∀ o ∈ c'.history.drop c.history.length,
        o.owner.cta? = some (ringCta r pid) ∧ o.owner.rankOf = r.val ∧
        ∀ ae, o.event? = some ae →
          (∀ c0 m, ae.2.releaseOf? = some (c0, m) → False) ∧
          (∀ b, ae.2.bump? = some b → False) ∧
          (∀ c0 m, ae.2.acquireOf? = some (c0, m) → c0 = ctaBar r pid) ∧
          (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = ctaBar r pid)) ∧
      (∀ t : Fin T, c'.pc (ringThr r pid t) = some (.ready (nextPC t))) ∧
      (∀ a, (∀ t : Fin T, a ≠ ringThr r pid t) → c'.pc a = c.pc a) := by
  let Inv : Nat → Config PTPC → Prop := fun k d =>
    d.mem = c.mem ∧ (∀ r' pid', barVal d (ctaBar r' pid') = barVal c (ctaBar r' pid')) ∧ d.pending = [] ∧ NegTraceOk T d.history ∧
    (∀ i < c.history.length, d.history[i]? = c.history[i]?) ∧
    (∀ o ∈ d.history.drop c.history.length,
      o.owner.cta? = some (ringCta r pid) ∧ o.owner.rankOf = r.val ∧
      ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → False) ∧
        (∀ b, ae.2.bump? = some b → False) ∧
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → c0 = ctaBar r pid) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = ctaBar r pid)) ∧
    (∀ t : Fin T, d.pc (ringThr r pid t) = some (.ready (if t.val < k then nextPC t else .ring pc))) ∧
    (∀ a, (∀ t : Fin T, a ≠ ringThr r pid t) → d.pc a = c.pc a)
  have h0 : Inv 0 c :=
    ⟨rfl, fun _ _ => rfl, hpend, hok, fun _ _ => rfl, (fun _ ho => by rw [List.drop_length] at ho; cases ho),
     fun t => by simp [hpcs t], fun _ _ => rfl⟩
  obtain ⟨sc, cf, hrun, hfin⟩ := run_for_fin (l := negLaunch v T persist reach w vals) Inv (n := T) (fun k hk d hd => by
    obtain ⟨dmem, dabs, dpend, dok, dpref, ddrop, dpc, doth⟩ := hd
    let tk : Fin T := ⟨k, hk⟩
    have hpc_k : d.pc (ringThr r pid tk) = some (.ready (.ring pc)) := by simpa [tk] using dpc tk
    obtain ⟨sc1, d', hr1, dmem', dabs', dp', dok', dpref', ddrop', dpc', doth'⟩ :=
      neg_step_idle_barWait (v := v) (vals := vals) r pid tk pc round (nextPC tk) hpc_k (hseg tk) (hnxt tk) (by rw [dabs r pid]; exact hge) dpend dok
    have hlen_le : c.history.length ≤ d.history.length := by
      by_contra hlt; have h1 := dpref (d.history.length) (by omega)
      rw [List.getElem?_eq_none (le_refl _)] at h1
      have h2 := List.getElem?_eq_getElem (by omega : d.history.length < c.history.length); rw [h2] at h1; cases h1
    refine ⟨sc1, d', hr1, dmem'.trans dmem, fun r' pid' => (dabs' r' pid').trans (dabs r' pid'), dp', dok',
      fun i hi => (dpref' i (lt_of_lt_of_le hi hlen_le)).trans (dpref i hi),
      fun o ho => by
        obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ho
        rw [List.getElem_drop] at *
        have hidx' : c.history.length + idx < d'.history.length := by simp at hidx; omega
        by_cases hlt : c.history.length + idx < d.history.length
        · have hmem : d.history[c.history.length + idx] ∈ d.history.drop c.history.length := by
            have := List.getElem_mem (l := d.history.drop c.history.length) (n := idx) (by simp; omega)
            simpa [List.getElem_drop] using this
          have heq : d'.history[c.history.length + idx] = d.history[c.history.length + idx] :=
            Option.some.inj ((List.getElem?_eq_getElem hidx').symm.trans ((dpref' _ hlt).trans (List.getElem?_eq_getElem hlt)))
          rw [heq]; exact ddrop _ hmem
        · have hmem : d'.history[c.history.length + idx] ∈ d'.history.drop d.history.length := by
            have := List.getElem_mem (l := d'.history.drop d.history.length) (n := c.history.length + idx - d.history.length) (by simp at hidx ⊢; omega)
            simpa [List.getElem_drop, show d.history.length + (c.history.length + idx - d.history.length) = c.history.length + idx by omega] using this
          obtain ⟨hown, hae⟩ := ddrop' _ hmem
          exact ⟨by rw [hown]; rfl, by rw [hown]; rfl, hae⟩,
      fun t => by
        by_cases he : t = tk
        · subst he; rw [dpc']; simp [tk]
        · rw [doth' _ (fun e => he (ringThr_inj e).2.2), dpc t]
          have : t.val ≠ k := fun e => he (Fin.ext e)
          have : (t.val < k + 1) ↔ (t.val < k) := by omega
          simp [this],
      fun a ha => (doth' a (ha tk)).trans (doth a ha)⟩) h0
  exact ⟨sc, cf, hrun, hfin.1, hfin.2.1, hfin.2.2.1, hfin.2.2.2.1, hfin.2.2.2.2.1,
    hfin.2.2.2.2.2.1, fun t => by simpa [t.isLt] using hfin.2.2.2.2.2.2.1 t,
    hfin.2.2.2.2.2.2.2⟩

/-- Helper: split membership in `h` across `c.history.length`: either `< len` or in `h.drop len`. -/
private theorem mem_split_at {α : Type} {h h0 : List α} {x : α}
    (hpref : ∀ i < h0.length, h[i]? = h0[i]?) (hx : x ∈ h) :
    x ∈ h0 ∨ x ∈ h.drop h0.length := by
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  by_cases hlt : i < h0.length
  · left
    have heq : h[i] = h0[i] := Option.some.inj ((List.getElem?_eq_getElem hi).symm.trans ((hpref i hlt).trans (List.getElem?_eq_getElem hlt)))
    rw [heq]; exact List.getElem_mem hlt
  · right
    have := List.getElem_mem (l := h.drop h0.length) (n := i - h0.length) (by simp; omega)
    simpa [List.getElem_drop, show h0.length + (i - h0.length) = i by omega] using this

/-! ## 4. Control 1: Cross-Rank Race Exposed by Missing Intra-CTA `__syncthreads()` #3 (pinned 688) -/

/-- **Control 1 (cross-rank race exposed by a missing intra-CTA `__syncthreads()`, invisible to the A13 whole-CTA reading):**
Dropping `__syncthreads()` #3 (pinned 688 / `moe_reduce_rs_fixed.py:691`, between thread 0's `signal_wait_until` and all-thread
`r1Compute`) allows non-zero sibling thread `t = 1` of rank 1 CTA `0` to read
`symmBufAddr T 1 1 0 1` before rank 0 thread `(0, 0, 1)` writes it — breaking `DRF` for every
`T ≥ 2`, `persist`, `reach`, `w`, and `vals`! -/
theorem ringPerThread_noBarrier_not_drf {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (hsb0 : s₀.cell (symmBufAddr T 1 1 0 (⟨1, by omega⟩ : Fin T)) = .of .fp16 (some 0)) :
    ¬ DRF (negLaunch .noWaitBar T persist reach w vals) s₀ := by
  intro hdrf
  let l := negLaunch .noWaitBar T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  let t1 : Fin T := ⟨1, by omega⟩
  -- Start at l.initial s₀
  let c0 := l.initial s₀
  have hpc0_p : ∀ r j, c0.pc (prodAgent r j) = some (.ready (.prod .prodStore)) :=
    negLaunch_initial_prod _ T persist reach w vals s₀
  have hpc0_r : ∀ r pid t, c0.pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)) :=
    negLaunch_initial_ring _ T persist reach w vals s₀
  -- Stage 1: Rank 1 producers -> flagAddr 1 = 1
  obtain ⟨sc1, c1, r1, p1, abs1, ok1, _, drop1, rpcs1, ppcs1, flg1, gemm1, mem1⟩ :=
    neg_run_rank_prods (v := .noWaitBar) (vals := vals) (c := c0) 1
      (hpc0_p 1 0) (hpc0_p 1 1) (hclr.1 1) rfl (negTraceOk_nil T)
  -- Stage 2: Rank 1 CTA (1, 0) all T threads through r0Compute + barArr1
  obtain ⟨sc2, c2, r2, p2, ok2, pref2, _, drop2, rpcs2, oth2, abs2, abs2_o, _, mem2⟩ :=
    neg_run_cta_phase1 (v := .noWaitBar) (by decide) (vals := vals) (c := c1) 1 0
      (fun t => (rpcs1 1 0 t).trans (hpc0_r 1 0 t)) (by rw [abs1 1 0]; rfl) flg1
      (fun j slot t => gemm1 j slot 0 t) p1 ok1
  -- Stage 3: Rank 1 CTA (1, 0) all T threads pass barWait1 (round 1)
  obtain ⟨sc3, c3, r3, m3, abs3, p3, ok3, pref3, drop3, rpcs3, oth3⟩ :=
    neg_run_cta_barWait (v := .noWaitBar) (vals := vals) (c := c2) 1 0 .r0Bar1Wait 1
      (fun t => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
      rpcs2 (fun _ => rfl) (fun _ => rfl) (by rw [abs2]; omega) p2 ok2
  -- Stage 4: Thread (1, 0, 0) runs r0RsRmw (old = 0 -> r0Bar2Arr)
  have hcnt3 : c3.mem.cell (rsCntAddr 1 0) = .of .nat 0 := by
    rw [m3, mem2 _ (fun _ => by simp [rsCntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr])]
    exact hclr.2.2.1 1 0
  obtain ⟨sc4, c4, r4, _, mem4_o, abs4, p4, ok4, pref4, drop4, rpc4_0, oth4⟩ :=
    neg_step_r0RsRmw_first (v := .noWaitBar) (hT := hT) (vals := vals) (c := c3) 1 0
      (by simpa [t0] using rpcs3 t0) hcnt3 p3 ok3
  -- Stage 5: Rank 1 CTA (1, 0) all T threads through barArr2 (round 2 = 2*T)
  have rpcs4 : ∀ t : Fin T, c4.pc (ringThr 1 0 t) = some (.ready (.ring .r0Bar2Arr)) := fun t => by
    by_cases ht : t = t0
    · subst ht; exact rpc4_0
    · rw [oth4 _ (fun e => ht (ringThr_inj e).2.2), rpcs3 t]
      have : (t.val == 0) = false := by simp; intro hz; exact ht (Fin.ext hz)
      simp [this]
  obtain ⟨sc5, c5, r5, m5, p5, ok5, pref5, drop5, rpcs5, oth5, abs5, _⟩ :=
    neg_run_cta_barArr (v := .noWaitBar) (vals := vals) (c := c4) 1 0 .r0Bar2Arr .r0Bar2Wait
      rpcs4 (fun _ => rfl) (fun _ => rfl) p4 ok4
  -- Stage 6: Sibling thread (1, 0, 1) passes barWait2 -> DIRECTLY to r1Compute (skipped waitSig & bar3!)
  obtain ⟨sc6, c6, r6, m6, _, p6, ok6, pref6, drop6, rpc6_1, oth6⟩ :=
    neg_step_idle_barWait (v := .noWaitBar) (vals := vals) (c := c5) 1 0 t1 .r0Bar2Wait 2 (.ring .r1Compute)
      (rpcs5 t1) rfl (by simp [negRingNext, t1]) (by rw [abs5, abs4 1 0, abs3 1 0, abs2]; omega) p5 ok5
  -- Stage 7: Sibling thread (1, 0, 1) executes r1Compute -> records ringR1Occ T 1 0 t1 at i₁!
  have hg0_6 : c6.mem.cell (gemmAddr T 1 1 0 0 t1) = .of .fp16 (some (vals 1 1 0 0 t1)) := by
    rw [m6, m5, mem4_o _ (by simp [gemmAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 0 0 t1
  have hg1_6 : c6.mem.cell (gemmAddr T 1 1 1 0 t1) = .of .fp16 (some (vals 1 1 1 0 t1)) := by
    rw [m6, m5, mem4_o _ (by simp [gemmAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 1 0 t1
  have hsb_6 : c6.mem.cell (symmBufAddr T 1 1 0 t1) = .of .fp16 (some 0) := by
    rw [m6, m5, mem4_o _ (by simp [symmBufAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [symmBufAddr, peer]),
      mem1 _ (fun _ _ _ _ => by simp [symmBufAddr, gemmAddr]) (by simp [symmBufAddr, cntAddr]) (by simp [symmBufAddr, flagAddr])]
    exact hsb0
  obtain ⟨sc7, c7, r7, p7, ok7, pref7, hi1, drop7, oth7, mem7_o⟩ :=
    neg_step_r1Compute (v := .noWaitBar) (vals := vals) (c := c6) 1 0 t1 rpc6_1 hg0_6 hg1_6 hsb_6 p6 ok6
  let i1 := c6.history.length
  -- Stage 8: Rank 0 producers -> flagAddr 0 = 1
  have hpc7_p0 : ∀ j : Fin 2, c7.pc (prodAgent 0 j) = some (.ready (.prod .prodStore)) := fun j => by
    rw [oth7 _ (prodAgent_ne_ringThr _ _ _ _ _), oth6 _ (prodAgent_ne_ringThr _ _ _ _ _),
      oth5 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _), oth4 _ (prodAgent_ne_ringThr _ _ _ _ _),
      oth3 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _), oth2 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _),
      ppcs1 0 j (by decide)]; exact hpc0_p 0 j
  have hcnt7_0 : c7.mem.cell (cntAddr 0) = .of .nat 0 := by
    rw [mem7_o _ (by simp [cntAddr, outAddr]), m6, m5, mem4_o _ (by simp [cntAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [cntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [cntAddr, gemmAddr]) (by simp [cntAddr]) (by simp [cntAddr, flagAddr])]
    exact hclr.1 0
  obtain ⟨sc8, c8, r8, p8, _, ok8, pref8, drop8, rpcs8, _, flg8, gemm8, _⟩ :=
    neg_run_rank_prods (v := .noWaitBar) (vals := vals) (c := c7) 0 (hpc7_p0 0) (hpc7_p0 1) hcnt7_0 p7 ok7
  -- Stage 9: Rank 0 thread (0, 0, 1) runs waitFlag -> r0Compute -> records ringR0Occ T 0 0 t1 at i₂ > i₁!
  have hpc8_r0 : c8.pc (ringThr 0 0 t1) = some (.ready (.ring .rWaitFlag)) := by
    rw [rpcs8, oth7 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth6 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth5 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth4 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth3 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth2 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      rpcs1]; exact hpc0_r 0 0 t1
  obtain ⟨sc9, c9, r9, _, ok9, pref9, ⟨i2, hi2_ge, hi2⟩, drop9, _, _, _, _, _⟩ :=
    neg_step_thr_to_r0Bar (v := .noWaitBar) (vals := vals) (c := c8) 0 0 t1 hpc8_r0 flg8
      (gemm8 1 0 0 t1) (gemm8 1 1 0 t1) p8 ok8
  -- Chain the full run from c0 to c9!
  have hrun_all : Run l c0 _ c9 :=
    run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5
      (run_trans r6 (run_trans r7 (run_trans r8 r9)))))))
  -- Show i1 < i2 and hi1 is preserved in c9.history!
  have hlen7 : i1 < c7.history.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi1; cases hi1
  have hlen8 : c7.history.length ≤ c8.history.length := by
    by_contra hlt; have h1 := pref8 c8.history.length (by omega)
    rw [List.getElem?_eq_none (le_refl _)] at h1
    have h2 := List.getElem?_eq_getElem (by omega : c8.history.length < c7.history.length); rw [h2] at h1; cases h1
  have hi1_9 : c9.history[i1]? = some (ringR1Occ T 1 0 t1) :=
    (pref9 i1 (lt_of_lt_of_le hlen7 hlen8)).trans ((pref8 i1 hlen7).trans hi1)
  have hlt12 : i1 < i2 := lt_of_lt_of_le (lt_of_lt_of_le hlen7 hlen8) hi2_ge
  -- Every rank-1 occurrence in c9.history ONLY releases/bumps rank-1 counters {cntAddr 1, flagAddr 1, ctaBar 1 0, rsCntAddr 1 0},
  -- while every rank-0 occurrence ONLY accesses {cntAddr 0, flagAddr 0, ctaBar 0 0, gemmAddr 0, symmBufAddr 1}!
  -- Thus no cross-rank SyncEdge or CountingEdge exists from rank 1 to rank 0!
  have hclass9 : ∀ o ∈ c9.history,
      (o.owner.rankOf = 1 → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (cntAddr 1) ∨ c0 = .word (flagAddr 1) ∨ c0 = ctaBar 1 0 ∨ c0 = .word (rsCntAddr 1 0)) ∧
        (∀ b, ae.2.bump? = some b → b.counter = .word (cntAddr 1) ∨ b.counter = .word (flagAddr 1) ∨ b.counter = ctaBar 1 0 ∨ b.counter = .word (rsCntAddr 1 0))) ∧
      (o.owner.rankOf ≠ 1 → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (cntAddr 0) ∨ c0 = .word (flagAddr 0)) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr 0))) := by
    intro o ho
    rcases mem_split_at pref9 ho with h8 | h9
    · rcases mem_split_at pref8 h8 with h7 | h8d
      · -- Everything in c7.history has owner.rankOf = 1!
        have h7_info : o.owner.rankOf = 1 ∧ ∀ ae, o.event? = some ae →
            (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (cntAddr 1) ∨ c0 = .word (flagAddr 1) ∨ c0 = ctaBar 1 0 ∨ c0 = .word (rsCntAddr 1 0)) ∧
            (∀ b, ae.2.bump? = some b → b.counter = .word (cntAddr 1) ∨ b.counter = .word (flagAddr 1) ∨ b.counter = ctaBar 1 0 ∨ b.counter = .word (rsCntAddr 1 0)) := by
          rcases mem_split_at pref7 h7 with h6 | h7d
          · rcases mem_split_at pref6 h6 with h5 | h6d
            · rcases mem_split_at pref5 h5 with h4 | h5d
              · rcases mem_split_at pref4 h4 with h3 | h4d
                · rcases mem_split_at pref3 h3 with h2 | h3d
                  · rcases mem_split_at pref2 h2 with h1 | h2d
                    · have h1d : o ∈ c1.history.drop c0.history.length := by simpa [c0, Launch.initial] using h1
                      obtain ⟨hr, _, hae⟩ := drop1 o h1d
                      exact ⟨hr, fun ae he => ⟨fun c0 m h => (hae ae he).1 c0 m h |>.imp id .inl,
                        fun b h => (hae ae he).2.1 b h |>.imp id .inl⟩⟩
                    · obtain ⟨_, hr, hae⟩ := drop2 o h2d
                      exact ⟨hr, fun ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                        fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩⟩
                  · obtain ⟨_, hr, hae⟩ := drop3 o h3d
                    exact ⟨hr, fun ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩⟩
                · obtain ⟨hown, hae⟩ := drop4 o h4d
                  exact ⟨by rw [hown]; rfl, fun ae he => ⟨fun c0 m h => .inr (.inr (.inr ((hae ae he).1 c0 m h))),
                    fun b h => .inr (.inr (.inr ((hae ae he).2.1 b h)))⟩⟩
              · obtain ⟨_, hr, hae⟩ := drop5 o h5d
                exact ⟨hr, fun ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                  fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩⟩
            · obtain ⟨hown, hae⟩ := drop6 o h6d
              exact ⟨by rw [hown]; rfl, fun ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩⟩
          · obtain ⟨hown, hae⟩ := drop7 o h7d
            exact ⟨by rw [hown]; rfl, fun ae he => (hae ae he).elim⟩
        exact ⟨fun _ => h7_info.2, fun hne => (hne h7_info.1).elim⟩
      · -- c8.history.drop c7.history.length: rank 0 producers!
        obtain ⟨hr0, _, hae⟩ := drop8 o h8d
        exact ⟨(fun h1 => by rw [hr0] at h1; cases h1), fun _ ae he =>
          ⟨fun c0 m ha _ => .inl ((hae ae he).2.2.1 c0 m ha),
           fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
    · -- c9.history.drop c8.history.length: ringThr 0 0 t1 (waitFlagEm 0 0 t1 and barArrEm 0 0 t1)
      obtain ⟨hown, hae⟩ := drop9 o h9
      exact ⟨(fun h1 => by rw [hown] at h1; cases h1), fun _ ae he =>
        ⟨fun c0 m ha hm => .inr ((hae ae he).2.2.1 c0 m ha hm),
         fun c0 cmp n m hw => (hae ae he).2.2.2 c0 cmp n m hw⟩⟩
  have hnhb : ¬ HB l c9.history (symmBufAddr T 1 1 0 t1) i1 i2 := by
    apply not_hb_rank1_to_rank0 hi1_9 hi2 rfl rfl ok9.progRank ok9.noDeliv
    · intro c members hrost a ha b hb ha1
      obtain ⟨r, pid, rfl, rfl⟩ := ptRoster_eq_some_iff.mp hrost
      simp [ctaRoster] at ha hb; obtain ⟨_, rfl⟩ := ha; obtain ⟨_, rfl⟩ := hb; exact ha1
    · intro x hx y hy ax ex ay ey hex hey hx1 hyne
      obtain ⟨hrel_x, hbm_x⟩ := (hclass9 x hx).1 hx1 (ax, ex) hex
      obtain ⟨hacq_y, hwait_y⟩ := (hclass9 y hy).2 hyne (ay, ey) hey
      refine ⟨fun c0 m hrel hsync => ?_, fun c0 amt m cmp n m' hbm hw _ => ?_⟩
      · obtain ⟨c1, m1, m2, hr1, ha1, hpairs⟩ := hsync
        rw [hrel] at hr1; cases hr1
        have h1 := hrel_x c0 m hrel
        have h2 := hacq_y c0 m2 ha1 (modeAcquires_of_pairs hpairs)
        rcases h1 with rfl | rfl | rfl | rfl <;> rcases h2 with h | h <;>
          simp [cntAddr, flagAddr, ctaBar, rsCntAddr] at h
      · have h1 := hbm_x ⟨c0, .add, amt, m⟩ hbm
        have h2 := hwait_y c0 cmp n m' hw
        rcases h1 with h | h | h | h <;> rw [h2] at h <;>
          simp [cntAddr, flagAddr, ctaBar, rsCntAddr] at h
  exact hdrf _ c9 hrun_all
    ⟨i1, i2, ringR1Occ T 1 0 t1, ringR0Occ T 0 0 t1, symmBufAddr T 1 1 0 t1,
     .load, .store, .plain, .plain, hlt12, hi1_9, hi2,
     by simp [Occurrence.access, ringR1Occ],
     by simp [Occurrence.access, ringR0Occ, peer],
     .inr rfl, by simp [Mode.AtomicFor], hnhb⟩

/-! ## 5. Control 2: Cross-Rank Race Exposed by Missing Intra-CTA `__syncthreads()` #1 (pinned 721) -/

/-- **Control 2 (cross-rank race exposed by a missing intra-CTA `__syncthreads()`, invisible to the A13 whole-CTA reading; recovers dropped
negative 2b from `REPORT.md:176`):**
Dropping `__syncthreads()` #1 (pinned 721 / `moe_reduce_rs_fixed.py:724`, between `r0Compute` and thread 0's `rs_counter` RMW; the arrival is replaced by a `.shmem .release` fence emission, which only adds ordering)
allows rank 0 thread 0 of CTAs `0` and `1` to publish `symmSigAddr 1 1 = 1` before lagging
sibling thread `(0, 0, 1)` runs `r0Compute`. Rank 1 thread `(1, 0, 1)` then reads
`symmBufAddr T 1 1 0 1` before `(0, 0, 1)` writes it — breaking `DRF` for every `T ≥ 2`! -/
theorem ringPerThread_noPubBarrier_not_drf {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (hsb0 : s₀.cell (symmBufAddr T 1 1 0 (⟨1, by omega⟩ : Fin T)) = .of .fp16 (some 0)) :
    ¬ DRF (negLaunch .noPubBar T persist reach w vals) s₀ := by
  intro hdrf
  let l := negLaunch .noPubBar T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  let t1 : Fin T := ⟨1, by omega⟩
  let c0 := l.initial s₀
  have hpc0_p : ∀ r j, c0.pc (prodAgent r j) = some (.ready (.prod .prodStore)) :=
    negLaunch_initial_prod _ T persist reach w vals s₀
  have hpc0_r : ∀ r pid t, c0.pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)) :=
    negLaunch_initial_ring _ T persist reach w vals s₀
  -- Stage 1: Rank 0 producers -> flagAddr 0 = 1
  obtain ⟨_, c1, r1, p1, abs1, ok1, _, drop1, rpcs1, ppcs1, flg1, gemm1, mem1⟩ :=
    neg_run_rank_prods (v := .noPubBar) (vals := vals) (c := c0) 0
      (hpc0_p 0 0) (hpc0_p 0 1) (hclr.1 0) rfl (negTraceOk_nil T)
  -- Stage 2: Rank 0 thread (0, 0, 0) ONLY (leaving sibling (0, 0, 1) untouched!) -> r0Compute -> r0RsRmw (old=0)
  obtain ⟨_, c2, r2, p2, ok2, pref2, _, drop2, rpc2, oth2, abs2, _, mem2⟩ :=
    neg_step_thr_to_r0Bar (v := .noPubBar) (vals := vals) (c := c1) 0 0 t0
      ((rpcs1 0 0 t0).trans (hpc0_r 0 0 t0)) flg1 (gemm1 1 0 0 t0) (gemm1 1 1 0 t0) p1 ok1
  have hcnt2 : c2.mem.cell (rsCntAddr 0 1) = .of .nat 0 := by
    rw [mem2 _ (by simp [rsCntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr])]
    exact hclr.2.2.1 0 1
  obtain ⟨_, c3, r3, hcnt3, mem3, abs3, p3, ok3, pref3, drop3, _, oth3⟩ :=
    neg_step_r0RsRmw_first (v := .noPubBar) (hT := hT) (vals := vals) (c := c2) 0 0
      (by simpa [t0] using rpc2) hcnt2 p2 ok2
  -- Stage 3: Rank 0 thread (0, 1, 0) -> r0Compute -> r0RsRmw (old=1) -> r0Fence -> r0Signal (symmSigAddr 1 1 = 1!)
  have hpc3_010 : c3.pc (ringThr 0 1 t0) = some (.ready (.ring .rWaitFlag)) := by
    rw [oth3 _ (fun e => by have := (ringThr_inj e).2.1; cases this),
      oth2 _ (fun e => by have := (ringThr_inj e).2.1; cases this), rpcs1]; exact hpc0_r 0 1 t0
  have hflg3 : c3.mem.cell (flagAddr 0) = .of .nat 1 := by
    rw [mem3 _ (by simp [flagAddr, rsCntAddr]), mem2 _ (by simp [flagAddr, symmBufAddr])]; exact flg1
  have hg3_0 : c3.mem.cell (gemmAddr T 0 1 0 1 t0) = .of .fp16 (some (vals 0 1 0 1 t0)) := by
    rw [mem3 _ (by simp [gemmAddr, rsCntAddr]), mem2 _ (by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 0 1 t0
  have hg3_1 : c3.mem.cell (gemmAddr T 0 1 1 1 t0) = .of .fp16 (some (vals 0 1 1 1 t0)) := by
    rw [mem3 _ (by simp [gemmAddr, rsCntAddr]), mem2 _ (by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 1 1 t0
  obtain ⟨_, c4, r4, p4, ok4, pref4, _, drop4, rpc4, oth4, abs4, _, mem4⟩ :=
    neg_step_thr_to_r0Bar (v := .noPubBar) (vals := vals) (c := c3) 0 1 t0 hpc3_010 hflg3 hg3_0 hg3_1 p3 ok3
  have hcnt4 : c4.mem.cell (rsCntAddr 0 1) = .of .nat 1 := by
    rw [mem4 _ (by simp [rsCntAddr, symmBufAddr])]; exact hcnt3
  obtain ⟨_, c5, r5, hsig5, mem5, abs5, p5, ok5, pref5, drop5, _, oth5⟩ :=
    neg_step_r0RsRmw_last_signal (v := .noPubBar) (hT := hT) (vals := vals) (c := c4) 0 1
      (by simpa [t0] using rpc4) hcnt4 p4 ok4
  -- Stage 4: Rank 1 producers -> flagAddr 1 = 1
  have hpc5_p1 : ∀ j : Fin 2, c5.pc (prodAgent 1 j) = some (.ready (.prod .prodStore)) := fun j => by
    rw [oth5 _ (prodAgent_ne_ringThr _ _ _ _ _), oth4 _ (prodAgent_ne_ringThr _ _ _ _ _),
      oth3 _ (prodAgent_ne_ringThr _ _ _ _ _), oth2 _ (prodAgent_ne_ringThr _ _ _ _ _),
      ppcs1 1 j (by decide)]; exact hpc0_p 1 j
  have hcnt5_1 : c5.mem.cell (cntAddr 1) = .of .nat 0 := by
    rw [mem5 _ (by simp [cntAddr, rsCntAddr]) (by simp [cntAddr, symmSigAddr]),
      mem4 _ (by simp [cntAddr, symmBufAddr]), mem3 _ (by simp [cntAddr, rsCntAddr]),
      mem2 _ (by simp [cntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [cntAddr, gemmAddr]) (by simp [cntAddr]) (by simp [cntAddr, flagAddr])]
    exact hclr.1 1
  obtain ⟨_, c6, r6, p6, abs6, ok6, pref6, drop6, rpcs6, _, flg6, gemm6, mem6⟩ :=
    neg_run_rank_prods (v := .noPubBar) (vals := vals) (c := c5) 1 (hpc5_p1 0) (hpc5_p1 1) hcnt5_1 p5 ok5
  -- Stage 5: Rank 1 CTA (1, 0) ALL T threads through waitFlag -> r0Compute -> (t=0: r0RsRmw old=0) -> barArr2 (round 1)
  have rpcs6_10 : ∀ t : Fin T, c6.pc (ringThr 1 0 t) = some (.ready (.ring .rWaitFlag)) := fun t => by
    rw [rpcs6, oth5 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth4 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth3 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth2 _ (fun e => by have := (ringThr_inj e).1; cases this), rpcs1]; exact hpc0_r 1 0 t
  -- Run each thread of CTA (1, 0) through `neg_step_thr_to_r0Bar` (since `noPubBar`, t=0 lands on r0RsRmw, t≠0 on r0Bar2Arr)
  let InvNP : Nat → Config PTPC → Prop := fun k d =>
    d.pending = [] ∧ NegTraceOk T d.history ∧
    (∀ i < c6.history.length, d.history[i]? = c6.history[i]?) ∧
    (∀ o ∈ d.history.drop c6.history.length,
      o.owner.rankOf = 1 ∧ ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar 1 0) ∧
        (∀ b, ae.2.bump? = some b → b.counter = ctaBar 1 0)) ∧
    (∀ t : Fin T, d.pc (ringThr 1 0 t) = some (.ready (if t.val < k then (if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr) else .ring .rWaitFlag))) ∧
    (∀ a, (∀ t : Fin T, a ≠ ringThr 1 0 t) → d.pc a = c6.pc a) ∧
    (∀ r' pid', barVal d (ctaBar r' pid') = barVal c6 (ctaBar r' pid')) ∧
    (∀ p, (∀ t : Fin T, p ≠ symmBufAddr T 0 0 0 t) → d.mem.cell p = c6.mem.cell p)
  obtain ⟨_, c7, r7, p7, ok7, pref7, drop7, rpcs7, oth7, abs7, mem7⟩ := run_for_fin (l := l) InvNP (n := T) (fun k hk d hd => by
    obtain ⟨dp, dok, dpref, ddrop, dpc, doth, dabs, dmem⟩ := hd
    let tk : Fin T := ⟨k, hk⟩
    have hpc_k : d.pc (ringThr 1 0 tk) = some (.ready (.ring .rWaitFlag)) := by simpa [tk] using dpc tk
    obtain ⟨sc1, d', hr1, dp', dok', dpref', _, ddrop', dpc', doth', dabs', _, dmem'⟩ :=
      neg_step_thr_to_r0Bar (v := .noPubBar) (vals := vals) 1 0 tk hpc_k
        (by rw [dmem _ (fun _ => by simp [flagAddr, symmBufAddr])]; exact flg6)
        (by rw [dmem _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm6 0 0 0 tk)
        (by rw [dmem _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm6 0 1 0 tk) dp dok
    have hlen_le : c6.history.length ≤ d.history.length := by
      by_contra hlt; have h1 := dpref (d.history.length) (by omega)
      rw [List.getElem?_eq_none (le_refl _)] at h1
      have h2 := List.getElem?_eq_getElem (by omega : d.history.length < c6.history.length); rw [h2] at h1; cases h1
    refine ⟨sc1, d', hr1, dp', dok',
      fun i hi => (dpref' i (lt_of_lt_of_le hi hlen_le)).trans (dpref i hi),
      fun o ho => by
        obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ho; rw [List.getElem_drop] at *
        have hidx' : c6.history.length + idx < d'.history.length := by simp at hidx; omega
        by_cases hlt : c6.history.length + idx < d.history.length
        · have hmem := List.getElem_mem (l := d.history.drop c6.history.length) (n := idx) (by simp; omega)
          have heq : d'.history[c6.history.length + idx] = d.history[c6.history.length + idx] :=
            Option.some.inj ((List.getElem?_eq_getElem hidx').symm.trans ((dpref' _ hlt).trans (List.getElem?_eq_getElem hlt)))
          rw [heq]; exact ddrop _ (by simpa [List.getElem_drop] using hmem)
        · have hmem := List.getElem_mem (l := d'.history.drop d.history.length) (n := c6.history.length + idx - d.history.length) (by simp at hidx ⊢; omega)
          obtain ⟨hown, hae⟩ := ddrop' _ (by simpa [List.getElem_drop, show d.history.length + (c6.history.length + idx - d.history.length) = c6.history.length + idx by omega] using hmem)
          exact ⟨by rw [hown]; rfl, fun ae he => ⟨(hae ae he).1, (hae ae he).2.1⟩⟩,
      fun t => by
        by_cases he : t = tk
        · subst he; simpa [tk] using dpc'
        · rw [doth' _ (fun e => he (ringThr_inj e).2.2), dpc t]
          have : t.val ≠ k := fun e => he (Fin.ext e)
          have : (t.val < k + 1) ↔ (t.val < k) := by omega
          simp [this],
      fun a ha => (doth' a (ha tk)).trans (doth a ha),
      fun r' pid' => by rw [dabs' r' pid', if_pos rfl, dabs r' pid'],
      fun p hp => (dmem' p (by simpa [peer] using hp tk)).trans (dmem p hp)⟩)
    ⟨p6, ok6, fun _ _ => rfl, (fun _ ho => by rw [List.drop_length] at ho; cases ho),
     fun t => by simp [rpcs6_10 t], fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
  -- Stage 6: Thread (1, 0, 0) runs r0RsRmw (old = 0 -> r0Bar2Arr)
  have hcnt7_10 : c7.mem.cell (rsCntAddr 1 0) = .of .nat 0 := by
    rw [mem7 _ (fun _ => by simp [rsCntAddr, symmBufAddr]),
      mem6 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr]),
      mem5 _ (by simp [rsCntAddr]) (by simp [rsCntAddr, symmSigAddr]),
      mem4 _ (by simp [rsCntAddr, symmBufAddr]), mem3 _ (by simp [rsCntAddr]),
      mem2 _ (by simp [rsCntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr])]
    exact hclr.2.2.1 1 0
  obtain ⟨_, c8, r8, _, mem8, abs8, p8, ok8, pref8, drop8, rpc8_0, oth8⟩ :=
    neg_step_r0RsRmw_first (v := .noPubBar) (hT := hT) (vals := vals) (c := c7) 1 0
      (by simpa [t0, show 0 < T by omega] using rpcs7 t0) hcnt7_10 p7 ok7
  -- Stage 7: CTA (1, 0) all T threads through barArr2 (round 1) -> barWait2 (round 1) -> (t=0: waitSig! passes!) -> barArr3 (round 2) -> barWait3 (round 2)
  have rpcs8 : ∀ t : Fin T, c8.pc (ringThr 1 0 t) = some (.ready (.ring .r0Bar2Arr)) := fun t => by
    by_cases ht : t = t0
    · subst ht; exact rpc8_0
    · rw [oth8 _ (fun e => ht (ringThr_inj e).2.2), rpcs7 t]
      have : (t.val == 0) = false := by simp; intro hz; exact ht (Fin.ext hz)
      simp [t.isLt, this]
  obtain ⟨_, c9, r9, m9, p9, ok9, pref9, drop9, rpcs9, oth9, abs9, _⟩ :=
    neg_run_cta_barArr (v := .noPubBar) (vals := vals) (c := c8) 1 0 .r0Bar2Arr .r0Bar2Wait
      rpcs8 (fun _ => rfl) (fun _ => rfl) p8 ok8
  have habs8 : barVal c8 (ctaBar 1 0) = 0 := by
    rw [abs8 1 0, abs7 1 0, abs6 1 0, abs5 1 0, abs4 1 0, if_pos rfl, abs3 1 0, abs2 1 0, if_pos rfl, abs1 1 0]; rfl
  obtain ⟨_, c10, r10, m10, abs10, p10, ok10, pref10, drop10, rpcs10, oth10⟩ :=
    neg_run_cta_barWait (v := .noPubBar) (vals := vals) (c := c9) 1 0 .r0Bar2Wait 1
      (fun t => if t.val == 0 then .ring .r1WaitSig else .ring .r1Bar3Arr)
      rpcs9 (fun _ => rfl) (fun _ => rfl) (by rw [abs9, habs8]; omega) p9 ok9
  have hsig10 : c10.mem.cell (symmSigAddr 1 1) = .of .nat 1 := by
    rw [m10, m9, mem8 _ (by simp [symmSigAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [symmSigAddr, symmBufAddr]),
      mem6 _ (fun _ _ _ _ => by simp [symmSigAddr, gemmAddr]) (by simp [symmSigAddr, cntAddr]) (by simp [symmSigAddr, flagAddr])]
    exact hsig5
  obtain ⟨_, c11, r11, m11, abs11, p11, ok11, pref11, drop11, rpc11_0, oth11⟩ :=
    neg_step_waitSig (v := .noPubBar) (by decide) (hT := hT) (vals := vals) (c := c10) 1 0
      (by simpa [t0] using rpcs10 t0) hsig10 p10 ok10
  have rpcs11 : ∀ t : Fin T, c11.pc (ringThr 1 0 t) = some (.ready (.ring .r1Bar3Arr)) := fun t => by
    by_cases ht : t = t0
    · subst ht; simpa using rpc11_0
    · rw [oth11 _ (fun e => ht (ringThr_inj e).2.2), rpcs10 t]
      have : (t.val == 0) = false := by simp; intro hz; exact ht (Fin.ext hz)
      simp [this]
  obtain ⟨_, c12, r12, m12, p12, ok12, pref12, drop12, rpcs12, oth12, abs12, _⟩ :=
    neg_run_cta_barArr (v := .noPubBar) (vals := vals) (c := c11) 1 0 .r1Bar3Arr .r1Bar3Wait
      rpcs11 (fun _ => rfl) (fun _ => rfl) p11 ok11
  obtain ⟨_, c13, r13, m13, _, p13, ok13, pref13, drop13, rpc13_1, oth13⟩ :=
    neg_step_idle_barWait (v := .noPubBar) (vals := vals) (c := c12) 1 0 t1 .r1Bar3Wait 2 (.ring .r1Compute)
      (rpcs12 t1) rfl rfl (by rw [abs12, abs11 1 0, abs10 1 0, abs9, habs8]; omega) p12 ok12
  -- Stage 8: Rank 1 thread (1, 0, 1) executes r1Compute -> records ringR1Occ T 1 0 t1 at i₁!
  have hsb13 : c13.mem.cell (symmBufAddr T 1 1 0 t1) = .of .fp16 (some 0) := by
    rw [m13, m12, m11, m10, m9, mem8 _ (by simp [symmBufAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [symmBufAddr]),
      mem6 _ (fun _ _ _ _ => by simp [symmBufAddr, gemmAddr]) (by simp [symmBufAddr, cntAddr]) (by simp [symmBufAddr, flagAddr]),
      mem5 _ (by simp [symmBufAddr, rsCntAddr]) (by simp [symmBufAddr, symmSigAddr]),
      mem4 _ (fun e => by have := (symmBufAddr_inj e).2.2.1; cases this),
      mem3 _ (by simp [symmBufAddr, rsCntAddr]),
      mem2 _ (fun e => by have := congrArg Fin.val (symmBufAddr_inj e).2.2.2; simp [t0, t1] at this),
      mem1 _ (fun _ _ _ _ => by simp [symmBufAddr, gemmAddr]) (by simp [symmBufAddr, cntAddr]) (by simp [symmBufAddr, flagAddr])]
    exact hsb0
  have hg13_0 : c13.mem.cell (gemmAddr T 1 1 0 0 t1) = .of .fp16 (some (vals 1 1 0 0 t1)) := by
    rw [m13, m12, m11, m10, m9, mem8 _ (by simp [gemmAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm6 1 0 0 t1
  have hg13_1 : c13.mem.cell (gemmAddr T 1 1 1 0 t1) = .of .fp16 (some (vals 1 1 1 0 t1)) := by
    rw [m13, m12, m11, m10, m9, mem8 _ (by simp [gemmAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm6 1 1 0 t1
  obtain ⟨_, c14, r14, p14, ok14, pref14, hi1, drop14, oth14, mem14⟩ :=
    neg_step_r1Compute (v := .noPubBar) (vals := vals) (c := c13) 1 0 t1 rpc13_1 hg13_0 hg13_1 hsb13 p13 ok13
  let i1 := c13.history.length
  -- Stage 9: FINALLY lagging rank 0 sibling thread (0, 0, 1) runs waitFlag -> r0Compute -> records ringR0Occ T 0 0 t1 at i₂ > i₁!
  have hpc14_001 : c14.pc (ringThr 0 0 t1) = some (.ready (.ring .rWaitFlag)) := by
    rw [oth14 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth13 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth12 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth11 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth10 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth9 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth8 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth7 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      rpcs6, oth5 _ (fun e => by have := (ringThr_inj e).2.1; cases this),
      oth4 _ (fun e => by have := (ringThr_inj e).2.1; cases this),
      oth3 _ (fun e => by have := congrArg Fin.val (ringThr_inj e).2.2; simp [t1] at this),
      oth2 _ (fun e => by have := congrArg Fin.val (ringThr_inj e).2.2; simp [t0, t1] at this),
      rpcs1]; exact hpc0_r 0 0 t1
  have hflg14 : c14.mem.cell (flagAddr 0) = .of .nat 1 := by
    rw [mem14 _ (by simp [flagAddr, outAddr]), m13, m12, m11, m10, m9, mem8 _ (by simp [flagAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [flagAddr, symmBufAddr]),
      mem6 _ (fun _ _ _ _ => by simp [flagAddr, gemmAddr]) (by simp [flagAddr, cntAddr]) (by simp [flagAddr]),
      mem5 _ (by simp [flagAddr, rsCntAddr]) (by simp [flagAddr, symmSigAddr]),
      mem4 _ (by simp [flagAddr, symmBufAddr])]; exact hflg3
  have hg14_0 : c14.mem.cell (gemmAddr T 0 1 0 0 t1) = .of .fp16 (some (vals 0 1 0 0 t1)) := by
    rw [mem14 _ (by simp [gemmAddr, outAddr]), m13, m12, m11, m10, m9, mem8 _ (by simp [gemmAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [gemmAddr, symmBufAddr]),
      mem6 _ (fun _ _ _ _ => by simp [gemmAddr]) (by simp [gemmAddr, cntAddr]) (by simp [gemmAddr, flagAddr]),
      mem5 _ (by simp [gemmAddr, rsCntAddr]) (by simp [gemmAddr, symmSigAddr]),
      mem4 _ (by simp [gemmAddr, symmBufAddr]), mem3 _ (by simp [gemmAddr, rsCntAddr]),
      mem2 _ (by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 0 0 t1
  have hg14_1 : c14.mem.cell (gemmAddr T 0 1 1 0 t1) = .of .fp16 (some (vals 0 1 1 0 t1)) := by
    rw [mem14 _ (by simp [gemmAddr, outAddr]), m13, m12, m11, m10, m9, mem8 _ (by simp [gemmAddr, rsCntAddr]),
      mem7 _ (fun _ => by simp [gemmAddr, symmBufAddr]),
      mem6 _ (fun _ _ _ _ => by simp [gemmAddr]) (by simp [gemmAddr, cntAddr]) (by simp [gemmAddr, flagAddr]),
      mem5 _ (by simp [gemmAddr, rsCntAddr]) (by simp [gemmAddr, symmSigAddr]),
      mem4 _ (by simp [gemmAddr, symmBufAddr]), mem3 _ (by simp [gemmAddr, rsCntAddr]),
      mem2 _ (by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 1 0 t1
  obtain ⟨_, c15, r15, _, ok15, pref15, ⟨i2, hi2_ge, hi2⟩, drop15, _, _, _, _, _⟩ :=
    neg_step_thr_to_r0Bar (v := .noPubBar) (vals := vals) (c := c14) 0 0 t1 hpc14_001 hflg14 hg14_0 hg14_1 p14 ok14
  have hrun_all : Run l c0 _ c15 :=
    run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5
      (run_trans r6 (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10
        (run_trans r11 (run_trans r12 (run_trans r13 (run_trans r14 r15)))))))))))))
  have hlen14 : i1 < c14.history.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi1; cases hi1
  have hi1_15 : c15.history[i1]? = some (ringR1Occ T 1 0 t1) := (pref15 i1 hlen14).trans hi1
  have hlt12 : i1 < i2 := lt_of_lt_of_le hlen14 hi2_ge
  -- Rank 1 occurrences ONLY release/bump {cntAddr 1, flagAddr 1, ctaBar 1 0, rsCntAddr 1 0};
  -- Rank 0 occurrences ONLY acquire/wait on {cntAddr 0, flagAddr 0, rsCntAddr 0 1}!
  have hclass15 : ∀ o ∈ c15.history,
      (o.owner.rankOf = 1 → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (cntAddr 1) ∨ c0 = .word (flagAddr 1) ∨ c0 = ctaBar 1 0 ∨ c0 = .word (rsCntAddr 1 0)) ∧
        (∀ b, ae.2.bump? = some b → b.counter = .word (cntAddr 1) ∨ b.counter = .word (flagAddr 1) ∨ b.counter = ctaBar 1 0 ∨ b.counter = .word (rsCntAddr 1 0))) ∧
      (o.owner.rankOf ≠ 1 → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (cntAddr 0) ∨ c0 = .word (flagAddr 0) ∨ c0 = .word (rsCntAddr 0 1)) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr 0))) := by
    intro o ho
    rcases mem_split_at pref15 ho with h14 | h15d
    · rcases mem_split_at pref14 h14 with h13 | h14d
      · rcases mem_split_at pref13 h13 with h12 | h13d
        · rcases mem_split_at pref12 h12 with h11 | h12d
          · rcases mem_split_at pref11 h11 with h10 | h11d
            · rcases mem_split_at pref10 h10 with h9 | h10d
              · rcases mem_split_at pref9 h9 with h8 | h9d
                · rcases mem_split_at pref8 h8 with h7 | h8d
                  · rcases mem_split_at pref7 h7 with h6 | h7d
                    · rcases mem_split_at pref6 h6 with h5 | h6d
                      · -- c5.history: all rank 0!
                        have h5_0 : o.owner.rankOf = 0 ∧ ∀ ae, o.event? = some ae →
                            (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (cntAddr 0) ∨ c0 = .word (flagAddr 0) ∨ c0 = .word (rsCntAddr 0 1)) ∧
                            (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr 0)) := by
                          rcases mem_split_at pref5 h5 with h4 | h5d
                          · rcases mem_split_at pref4 h4 with h3 | h4d
                            · rcases mem_split_at pref3 h3 with h2 | h3d
                              · rcases mem_split_at pref2 h2 with h1 | h2d
                                · have h1d : o ∈ c1.history.drop c0.history.length := by simpa [c0, Launch.initial] using h1
                                  obtain ⟨hr, _, hae⟩ := drop1 o h1d
                                  exact ⟨hr, fun ae he => ⟨fun c0 m h _ => .inl ((hae ae he).2.2.1 c0 m h),
                                    fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
                                · obtain ⟨hown, hae⟩ := drop2 o h2d
                                  exact ⟨by rw [hown]; rfl, fun ae he => ⟨fun c0 m h hm => .inr (.inl ((hae ae he).2.2.1 c0 m h hm)),
                                    fun c0 cmp n m hw => (hae ae he).2.2.2 c0 cmp n m hw⟩⟩
                              · obtain ⟨hown, hae⟩ := drop3 o h3d
                                exact ⟨by rw [hown]; rfl, fun ae he =>
                                  ⟨fun c0 m ha _ => .inr (.inr ((hae ae he).2.2.1 c0 m ha)),
                                   fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
                            · obtain ⟨hown, hae⟩ := drop4 o h4d
                              exact ⟨by rw [hown]; rfl, fun ae he => ⟨fun c0 m h hm => .inr (.inl ((hae ae he).2.2.1 c0 m h hm)),
                                fun c0 cmp n m hw => (hae ae he).2.2.2 c0 cmp n m hw⟩⟩
                          · obtain ⟨hown, hae⟩ := drop5 o h5d
                            exact ⟨by rw [hown]; rfl, fun ae he =>
                              ⟨fun c0 m ha hm => .inr (.inr ((hae ae he).1 c0 m ha hm).2),
                               fun c0 cmp n m hw => ((hae ae he).2 c0 cmp n m hw).elim⟩⟩
                        exact ⟨(fun h1 => by rw [h5_0.1] at h1; cases h1), fun _ => h5_0.2⟩
                      · obtain ⟨hr, _, hae⟩ := drop6 o h6d
                        exact ⟨fun _ ae he => ⟨fun c0 m h => (hae ae he).1 c0 m h |>.imp id .inl,
                          fun b h => (hae ae he).2.1 b h |>.imp id .inl⟩, fun hne => (hne hr).elim⟩
                    · obtain ⟨hr, hae⟩ := drop7 o h7d
                      exact ⟨fun _ ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                        fun b h => .inr (.inr (.inl ((hae ae he).2 b h)))⟩, fun hne => (hne hr).elim⟩
                  · obtain ⟨hown, hae⟩ := drop8 o h8d
                    exact ⟨fun _ ae he => ⟨fun c0 m h => .inr (.inr (.inr ((hae ae he).1 c0 m h))),
                      fun b h => .inr (.inr (.inr ((hae ae he).2.1 b h)))⟩, fun hne => (hne (by rw [hown]; rfl)).elim⟩
                · obtain ⟨_, hr, hae⟩ := drop9 o h9d
                  exact ⟨fun _ ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                    fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩, fun hne => (hne hr).elim⟩
              · obtain ⟨_, hr, hae⟩ := drop10 o h10d
                exact ⟨fun _ ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩, fun hne => (hne hr).elim⟩
            · obtain ⟨hown, hae⟩ := drop11 o h11d
              exact ⟨fun _ ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩, fun hne => (hne (by rw [hown]; rfl)).elim⟩
          · obtain ⟨_, hr, hae⟩ := drop12 o h12d
            exact ⟨fun _ ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
              fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩, fun hne => (hne hr).elim⟩
        · obtain ⟨hown, hae⟩ := drop13 o h13d
          exact ⟨fun _ ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩, fun hne => (hne (by rw [hown]; rfl)).elim⟩
      · obtain ⟨hown, hae⟩ := drop14 o h14d
        exact ⟨fun _ ae he => (hae ae he).elim, fun hne => (hne (by rw [hown]; rfl)).elim⟩
    · obtain ⟨hown, hae⟩ := drop15 o h15d
      exact ⟨(fun h1 => by rw [hown] at h1; cases h1), fun _ ae he =>
        ⟨fun c0 m ha hm => .inr (.inl ((hae ae he).2.2.1 c0 m ha hm)),
         fun c0 cmp n m hw => (hae ae he).2.2.2 c0 cmp n m hw⟩⟩
  have hnhb : ¬ HB l c15.history (symmBufAddr T 1 1 0 t1) i1 i2 := by
    apply not_hb_rank1_to_rank0 hi1_15 hi2 rfl rfl ok15.progRank ok15.noDeliv
    · intro c members hrost a ha b hb ha1
      obtain ⟨r, pid, rfl, rfl⟩ := ptRoster_eq_some_iff.mp hrost
      simp [ctaRoster] at ha hb; obtain ⟨_, rfl⟩ := ha; obtain ⟨_, rfl⟩ := hb; exact ha1
    · intro x hx y hy ax ex ay ey hex hey hx1 hyne
      obtain ⟨hrel_x, hbm_x⟩ := (hclass15 x hx).1 hx1 (ax, ex) hex
      obtain ⟨hacq_y, hwait_y⟩ := (hclass15 y hy).2 hyne (ay, ey) hey
      refine ⟨fun c0 m hrel hsync => ?_, fun c0 amt m cmp n m' hbm hw _ => ?_⟩
      · obtain ⟨c1, m1, m2, hr1, ha1, hpairs⟩ := hsync
        rw [hrel] at hr1; cases hr1
        have h1 := hrel_x c0 m hrel
        have h2 := hacq_y c0 m2 ha1 (modeAcquires_of_pairs hpairs)
        rcases h1 with rfl | rfl | rfl | rfl <;> rcases h2 with h | h | h <;>
          simp [cntAddr, flagAddr, ctaBar, rsCntAddr] at h
      · have h1 := hbm_x ⟨c0, .add, amt, m⟩ hbm
        have h2 := hwait_y c0 cmp n m' hw
        rcases h1 with h | h | h | h <;> rw [h2] at h <;>
          simp [cntAddr, flagAddr, ctaBar, rsCntAddr] at h
  exact hdrf _ c15 hrun_all
    ⟨i1, i2, ringR1Occ T 1 0 t1, ringR0Occ T 0 0 t1, symmBufAddr T 1 1 0 t1,
     .load, .store, .plain, .plain, hlt12, hi1_15, hi2,
     by simp [Occurrence.access, ringR1Occ],
     by simp [Occurrence.access, ringR0Occ, peer],
     .inr rfl, by simp [Mode.AtomicFor], hnhb⟩

/-! ## 6. Control 3: Cross-Rank Dropped `signal_wait_until` (pinned 686) -/

/-- **Control 3 (cross-rank dropped `signal_wait_until`):**
Dropping `signal_wait_until` (pinned 686 / `moe_reduce_rs_fixed.py:689`) lets rank 1 CTA `0` pass through `__syncthreads()` #3
and read `symmBufAddr T 1 1 0 0` before rank 0 writes it — breaking `DRF` for every `T ≥ 2`! -/
theorem ringPerThread_droppedSignal_not_drf {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (hsb0 : s₀.cell (symmBufAddr T 1 1 0 (⟨0, by omega⟩ : Fin T)) = .of .fp16 (some 0)) :
    ¬ DRF (negLaunch .droppedSig T persist reach w vals) s₀ := by
  intro hdrf
  let l := negLaunch .droppedSig T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  let c0 := l.initial s₀
  have hpc0_p : ∀ r j, c0.pc (prodAgent r j) = some (.ready (.prod .prodStore)) :=
    negLaunch_initial_prod _ T persist reach w vals s₀
  have hpc0_r : ∀ r pid t, c0.pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)) :=
    negLaunch_initial_ring _ T persist reach w vals s₀
  -- Stage 1: Rank 1 producers -> flagAddr 1 = 1
  obtain ⟨_, c1, r1, p1, abs1, ok1, _, drop1, rpcs1, ppcs1, flg1, gemm1, mem1⟩ :=
    neg_run_rank_prods (v := .droppedSig) (vals := vals) (c := c0) 1
      (hpc0_p 1 0) (hpc0_p 1 1) (hclr.1 1) rfl (negTraceOk_nil T)
  -- Stage 2: Rank 1 CTA (1, 0) all T threads through r0Compute + barArr1 -> barWait1 -> (t=0: r0RsRmw old=0)
  obtain ⟨_, c2, r2, p2, ok2, pref2, _, drop2, rpcs2, oth2, abs2, _, _, mem2⟩ :=
    neg_run_cta_phase1 (v := .droppedSig) (by decide) (vals := vals) (c := c1) 1 0
      (fun t => (rpcs1 1 0 t).trans (hpc0_r 1 0 t)) (by rw [abs1 1 0]; rfl) flg1
      (fun j slot t => gemm1 j slot 0 t) p1 ok1
  obtain ⟨_, c3, r3, m3, abs3, p3, ok3, pref3, drop3, rpcs3, oth3⟩ :=
    neg_run_cta_barWait (v := .droppedSig) (vals := vals) (c := c2) 1 0 .r0Bar1Wait 1
      (fun t => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
      rpcs2 (fun _ => rfl) (fun _ => rfl) (by rw [abs2]; omega) p2 ok2
  have hcnt3 : c3.mem.cell (rsCntAddr 1 0) = .of .nat 0 := by
    rw [m3, mem2 _ (fun _ => by simp [rsCntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr])]
    exact hclr.2.2.1 1 0
  obtain ⟨_, c4, r4, _, mem4_o, abs4, p4, ok4, pref4, drop4, rpc4_0, oth4⟩ :=
    neg_step_r0RsRmw_first (v := .droppedSig) (hT := hT) (vals := vals) (c := c3) 1 0
      (by simpa [t0] using rpcs3 t0) hcnt3 p3 ok3
  -- Stage 3: CTA (1, 0) barArr2 -> barWait2 -> barArr3 -> barWait3 (all skip waitSig!)
  have rpcs4 : ∀ t : Fin T, c4.pc (ringThr 1 0 t) = some (.ready (.ring .r0Bar2Arr)) := fun t => by
    by_cases ht : t = t0
    · subst ht; exact rpc4_0
    · rw [oth4 _ (fun e => ht (ringThr_inj e).2.2), rpcs3 t]
      have : (t.val == 0) = false := by simp; intro hz; exact ht (Fin.ext hz)
      simp [this]
  obtain ⟨_, c5, r5, m5, p5, ok5, pref5, drop5, rpcs5, oth5, abs5, _⟩ :=
    neg_run_cta_barArr (v := .droppedSig) (vals := vals) (c := c4) 1 0 .r0Bar2Arr .r0Bar2Wait
      rpcs4 (fun _ => rfl) (fun _ => rfl) p4 ok4
  obtain ⟨_, c6, r6, m6, abs6, p6, ok6, pref6, drop6, rpcs6, oth6⟩ :=
    neg_run_cta_barWait (v := .droppedSig) (vals := vals) (c := c5) 1 0 .r0Bar2Wait 2
      (fun _ => .ring .r1Bar3Arr) rpcs5 (fun _ => rfl) (fun _ => rfl)
      (by rw [abs5, abs4 1 0, abs3 1 0, abs2]; omega) p5 ok5
  obtain ⟨_, c7, r7, m7, p7, ok7, pref7, drop7, rpcs7, oth7, abs7, _⟩ :=
    neg_run_cta_barArr (v := .droppedSig) (vals := vals) (c := c6) 1 0 .r1Bar3Arr .r1Bar3Wait
      rpcs6 (fun _ => rfl) (fun _ => rfl) p6 ok6
  obtain ⟨_, c8, r8, m8, _, p8, ok8, pref8, drop8, rpc8_0, oth8⟩ :=
    neg_step_idle_barWait (v := .droppedSig) (vals := vals) (c := c7) 1 0 t0 .r1Bar3Wait 3 (.ring .r1Compute)
      (rpcs7 t0) rfl rfl (by rw [abs7, abs6 1 0, abs5, abs4 1 0, abs3 1 0, abs2]; omega) p7 ok7
  -- Stage 4: Thread (1, 0, 0) executes r1Compute at i₁!
  have hg8_0 : c8.mem.cell (gemmAddr T 1 1 0 0 t0) = .of .fp16 (some (vals 1 1 0 0 t0)) := by
    rw [m8, m7, m6, m5, mem4_o _ (by simp [gemmAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 0 0 t0
  have hg8_1 : c8.mem.cell (gemmAddr T 1 1 1 0 t0) = .of .fp16 (some (vals 1 1 1 0 t0)) := by
    rw [m8, m7, m6, m5, mem4_o _ (by simp [gemmAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm1 1 1 0 t0
  have hsb8 : c8.mem.cell (symmBufAddr T 1 1 0 t0) = .of .fp16 (some 0) := by
    rw [m8, m7, m6, m5, mem4_o _ (by simp [symmBufAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [symmBufAddr, peer]),
      mem1 _ (fun _ _ _ _ => by simp [symmBufAddr, gemmAddr]) (by simp [symmBufAddr, cntAddr]) (by simp [symmBufAddr, flagAddr])]
    exact hsb0
  obtain ⟨_, c9, r9, p9, ok9, pref9, hi1, drop9, oth9, mem9_o⟩ :=
    neg_step_r1Compute (v := .droppedSig) (vals := vals) (c := c8) 1 0 t0 rpc8_0 hg8_0 hg8_1 hsb8 p8 ok8
  let i1 := c8.history.length
  -- Stage 5: Rank 0 producers -> flagAddr 0 = 1 -> rank 0 thread (0, 0, 0) r0Compute at i₂ > i₁!
  have hpc9_p0 : ∀ j : Fin 2, c9.pc (prodAgent 0 j) = some (.ready (.prod .prodStore)) := fun j => by
    rw [oth9 _ (prodAgent_ne_ringThr _ _ _ _ _), oth8 _ (prodAgent_ne_ringThr _ _ _ _ _),
      oth7 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _), oth6 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _),
      oth5 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _), oth4 _ (prodAgent_ne_ringThr _ _ _ _ _),
      oth3 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _), oth2 _ (fun t => prodAgent_ne_ringThr _ _ _ _ _),
      ppcs1 0 j (by decide)]; exact hpc0_p 0 j
  have hcnt9_0 : c9.mem.cell (cntAddr 0) = .of .nat 0 := by
    rw [mem9_o _ (by simp [cntAddr, outAddr]), m8, m7, m6, m5, mem4_o _ (by simp [cntAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [cntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [cntAddr, gemmAddr]) (by simp [cntAddr]) (by simp [cntAddr, flagAddr])]
    exact hclr.1 0
  obtain ⟨_, c10, r10, p10, _, ok10, pref10, drop10, rpcs10, _, flg10, gemm10, _⟩ :=
    neg_run_rank_prods (v := .droppedSig) (vals := vals) (c := c9) 0 (hpc9_p0 0) (hpc9_p0 1) hcnt9_0 p9 ok9
  have hpc10_r0 : c10.pc (ringThr 0 0 t0) = some (.ready (.ring .rWaitFlag)) := by
    rw [rpcs10, oth9 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth8 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth7 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth6 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth5 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth4 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth3 _ (fun t e => by have := (ringThr_inj e).1; cases this),
      oth2 _ (fun t e => by have := (ringThr_inj e).1; cases this), rpcs1]; exact hpc0_r 0 0 t0
  obtain ⟨_, c11, r11, _, ok11, pref11, ⟨i2, hi2_ge, hi2⟩, drop11, _, _, _, _, _⟩ :=
    neg_step_thr_to_r0Bar (v := .droppedSig) (vals := vals) (c := c10) 0 0 t0 hpc10_r0 flg10
      (gemm10 1 0 0 t0) (gemm10 1 1 0 t0) p10 ok10
  have hrun_all : Run l c0 _ c11 :=
    run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5
      (run_trans r6 (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10 r11)))))))))
  have hlen9 : i1 < c9.history.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hi1; cases hi1
  have hlen10 : c9.history.length ≤ c10.history.length := by
    by_contra hlt; have h1 := pref10 c10.history.length (by omega)
    rw [List.getElem?_eq_none (le_refl _)] at h1
    have h2 := List.getElem?_eq_getElem (by omega : c10.history.length < c9.history.length); rw [h2] at h1; cases h1
  have hi1_11 : c11.history[i1]? = some (ringR1Occ T 1 0 t0) :=
    (pref11 i1 (lt_of_lt_of_le hlen9 hlen10)).trans ((pref10 i1 hlen9).trans hi1)
  have hlt12 : i1 < i2 := lt_of_lt_of_le (lt_of_lt_of_le hlen9 hlen10) hi2_ge
  have hclass11 : ∀ o ∈ c11.history,
      (o.owner.rankOf = 1 → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (cntAddr 1) ∨ c0 = .word (flagAddr 1) ∨ c0 = ctaBar 1 0 ∨ c0 = .word (rsCntAddr 1 0)) ∧
        (∀ b, ae.2.bump? = some b → b.counter = .word (cntAddr 1) ∨ b.counter = .word (flagAddr 1) ∨ b.counter = ctaBar 1 0 ∨ b.counter = .word (rsCntAddr 1 0))) ∧
      (o.owner.rankOf ≠ 1 → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 = .word (cntAddr 0) ∨ c0 = .word (flagAddr 0)) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 = .word (flagAddr 0))) := by
    intro o ho
    rcases mem_split_at pref11 ho with h10 | h11d
    · rcases mem_split_at pref10 h10 with h9 | h10d
      · have h9_1 : o.owner.rankOf = 1 ∧ ∀ ae, o.event? = some ae →
            (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = .word (cntAddr 1) ∨ c0 = .word (flagAddr 1) ∨ c0 = ctaBar 1 0 ∨ c0 = .word (rsCntAddr 1 0)) ∧
            (∀ b, ae.2.bump? = some b → b.counter = .word (cntAddr 1) ∨ b.counter = .word (flagAddr 1) ∨ b.counter = ctaBar 1 0 ∨ b.counter = .word (rsCntAddr 1 0)) := by
          rcases mem_split_at pref9 h9 with h8 | h9d
          · rcases mem_split_at pref8 h8 with h7 | h8d
            · rcases mem_split_at pref7 h7 with h6 | h7d
              · rcases mem_split_at pref6 h6 with h5 | h6d
                · rcases mem_split_at pref5 h5 with h4 | h5d
                  · rcases mem_split_at pref4 h4 with h3 | h4d
                    · rcases mem_split_at pref3 h3 with h2 | h3d
                      · rcases mem_split_at pref2 h2 with h1 | h2d
                        · have h1d : o ∈ c1.history.drop c0.history.length := by simpa [c0, Launch.initial] using h1
                          obtain ⟨hr, _, hae⟩ := drop1 o h1d
                          exact ⟨hr, fun ae he => ⟨fun c0 m h => (hae ae he).1 c0 m h |>.imp id .inl,
                            fun b h => (hae ae he).2.1 b h |>.imp id .inl⟩⟩
                        · obtain ⟨_, hr, hae⟩ := drop2 o h2d
                          exact ⟨hr, fun ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                            fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩⟩
                      · obtain ⟨_, hr, hae⟩ := drop3 o h3d
                        exact ⟨hr, fun ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩⟩
                    · obtain ⟨hown, hae⟩ := drop4 o h4d
                      exact ⟨by rw [hown]; rfl, fun ae he => ⟨fun c0 m h => .inr (.inr (.inr ((hae ae he).1 c0 m h))),
                        fun b h => .inr (.inr (.inr ((hae ae he).2.1 b h)))⟩⟩
                  · obtain ⟨_, hr, hae⟩ := drop5 o h5d
                    exact ⟨hr, fun ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                      fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩⟩
                · obtain ⟨_, hr, hae⟩ := drop6 o h6d
                  exact ⟨hr, fun ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩⟩
              · obtain ⟨_, hr, hae⟩ := drop7 o h7d
                exact ⟨hr, fun ae he => ⟨fun c0 m h => .inr (.inr (.inl ((hae ae he).1 c0 m h))),
                  fun b h => .inr (.inr (.inl ((hae ae he).2.1 b h)))⟩⟩
            · obtain ⟨hown, hae⟩ := drop8 o h8d
              exact ⟨by rw [hown]; rfl, fun ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩⟩
          · obtain ⟨hown, hae⟩ := drop9 o h9d
            exact ⟨by rw [hown]; rfl, fun ae he => (hae ae he).elim⟩
        exact ⟨fun _ => h9_1.2, fun hne => (hne h9_1.1).elim⟩
      · obtain ⟨hr0, _, hae⟩ := drop10 o h10d
        exact ⟨(fun h1 => by rw [hr0] at h1; cases h1), fun _ ae he =>
          ⟨fun c0 m ha _ => .inl ((hae ae he).2.2.1 c0 m ha),
           fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
    · obtain ⟨hown, hae⟩ := drop11 o h11d
      exact ⟨(fun h1 => by rw [hown] at h1; cases h1), fun _ ae he =>
        ⟨fun c0 m ha hm => .inr ((hae ae he).2.2.1 c0 m ha hm),
         fun c0 cmp n m hw => (hae ae he).2.2.2 c0 cmp n m hw⟩⟩
  have hnhb : ¬ HB l c11.history (symmBufAddr T 1 1 0 t0) i1 i2 := by
    apply not_hb_rank1_to_rank0 hi1_11 hi2 rfl rfl ok11.progRank ok11.noDeliv
    · intro c members hrost a ha b hb ha1
      obtain ⟨r, pid, rfl, rfl⟩ := ptRoster_eq_some_iff.mp hrost
      simp [ctaRoster] at ha hb; obtain ⟨_, rfl⟩ := ha; obtain ⟨_, rfl⟩ := hb; exact ha1
    · intro x hx y hy ax ex ay ey hex hey hx1 hyne
      obtain ⟨hrel_x, hbm_x⟩ := (hclass11 x hx).1 hx1 (ax, ex) hex
      obtain ⟨hacq_y, hwait_y⟩ := (hclass11 y hy).2 hyne (ay, ey) hey
      refine ⟨fun c0 m hrel hsync => ?_, fun c0 amt m cmp n m' hbm hw _ => ?_⟩
      · obtain ⟨c1, m1, m2, hr1, ha1, hpairs⟩ := hsync
        rw [hrel] at hr1; cases hr1
        have h1 := hrel_x c0 m hrel; have h2 := hacq_y c0 m2 ha1 (modeAcquires_of_pairs hpairs)
        rcases h1 with rfl | rfl | rfl | rfl <;> rcases h2 with h | h <;>
          simp [cntAddr, flagAddr, ctaBar, rsCntAddr] at h
      · have h1 := hbm_x ⟨c0, .add, amt, m⟩ hbm; have h2 := hwait_y c0 cmp n m' hw
        rcases h1 with h | h | h | h <;> rw [h2] at h <;>
          simp [cntAddr, flagAddr, ctaBar, rsCntAddr] at h
  exact hdrf _ c11 hrun_all
    ⟨i1, i2, ringR1Occ T 1 0 t0, ringR0Occ T 0 0 t0, symmBufAddr T 1 1 0 t0,
     .load, .store, .plain, .plain, hlt12, hi1_11, hi2,
     by simp [Occurrence.access, ringR1Occ],
     by simp [Occurrence.access, ringR0Occ, peer],
     .inr rfl, by simp [Mode.AtomicFor], hnhb⟩

/-! ## 7. Control 4: Weakened Release-Only `rs_counter` RMW (pinned 723 / `moe_reduce_rs.py:726`, D4 `model counterexample` finding) -/

/-- **Control 4 (pinned 723 / `moe_reduce_rs.py:726`, the release-only `rs_counter` RMW of D4's `model counterexample` finding):**
When `rs_counter` uses `.atomic .sys .release` instead of `.atomic .sys .acqRel`, CTA `(0, 1)`'s
last-arriver RMW has `acquireOf? = none`, severing the causal chain from CTA `(0, 0)`'s
`r0Compute` write of `symmBufAddr T 1 1 0 0` to rank 1 CTA `(1, 0)`'s `r1Compute` load —
breaking `DRF` for every `T ≥ 2`, `persist`, `reach`, `w`, and `vals`! -/
theorem ringPerThread_unrepairedCounter_not_drf {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {s₀ : DistState} (hclr : ClearedPTFlags s₀) :
    ¬ DRF (negLaunch .weakRsCnt T persist reach w vals) s₀ := by
  intro hdrf
  let l := negLaunch .weakRsCnt T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  let c0 := l.initial s₀
  have hpc0_p : ∀ r j, c0.pc (prodAgent r j) = some (.ready (.prod .prodStore)) :=
    negLaunch_initial_prod _ T persist reach w vals s₀
  have hpc0_r : ∀ r pid t, c0.pc (ringThr r pid t) = some (.ready (.ring .rWaitFlag)) :=
    negLaunch_initial_ring _ T persist reach w vals s₀
  -- Stage 1: Rank 0 producers -> flagAddr 0 = 1
  obtain ⟨_, c1, r1, p1, abs1, ok1, _, drop1, rpcs1, ppcs1, flg1, gemm1, mem1⟩ :=
    neg_run_rank_prods (v := .weakRsCnt) (vals := vals) (c := c0) 0
      (hpc0_p 0 0) (hpc0_p 0 1) (hclr.1 0) rfl (negTraceOk_nil T)
  -- Stage 2: Rank 0 CTA (0, 0) all T threads through r0Compute (records ringR0Occ T 0 0 t0 at i₁!) + barArr1 -> barWait1 -> (t=0: weakRsCnt old=0)
  obtain ⟨_, c2, r2, p2, ok2, pref2, r0_2, drop2, rpcs2, oth2, abs2, abs2_o, sb2, mem2⟩ :=
    neg_run_cta_phase1 (v := .weakRsCnt) (by decide) (vals := vals) (c := c1) 0 0
      (fun t => (rpcs1 0 0 t).trans (hpc0_r 0 0 t)) (by rw [abs1 0 0]; rfl) flg1
      (fun j slot t => gemm1 j slot 0 t) p1 ok1
  obtain ⟨i1, _, hi1_2⟩ := r0_2 t0
  obtain ⟨_, c3, r3, m3, abs3, p3, ok3, pref3, drop3, rpcs3, oth3⟩ :=
    neg_run_cta_barWait (v := .weakRsCnt) (vals := vals) (c := c2) 0 0 .r0Bar1Wait 1
      (fun t => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
      rpcs2 (fun _ => rfl) (fun _ => rfl) (by rw [abs2]; omega) p2 ok2
  have hcnt3 : c3.mem.cell (rsCntAddr 0 1) = .of .nat 0 := by
    rw [m3, mem2 _ (fun _ => by simp [rsCntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr])]
    exact hclr.2.2.1 0 1
  obtain ⟨_, c4, r4, hcnt4, mem4, abs4, p4, ok4, pref4, drop4, _, oth4⟩ :=
    neg_step_r0RsRmw_first (v := .weakRsCnt) (hT := hT) (vals := vals) (c := c3) 0 0
      (by simpa [t0] using rpcs3 t0) hcnt3 p3 ok3
  -- Stage 3: Rank 0 CTA (0, 1) all T threads through r0Compute + barArr1 -> barWait1 -> (t=0: weakRsCnt old=1, NO ACQUIRE! -> r0Fence -> r0Signal!)
  have rpcs4_01 : ∀ t : Fin T, c4.pc (ringThr 0 1 t) = some (.ready (.ring .rWaitFlag)) := fun t => by
    rw [oth4 _ (fun e => by have := (ringThr_inj e).2.1; cases this),
      oth3 _ (fun _ e => by have := (ringThr_inj e).2.1; cases this),
      oth2 _ (fun _ e => by have := (ringThr_inj e).2.1; cases this), rpcs1]; exact hpc0_r 0 1 t
  have hflg4 : c4.mem.cell (flagAddr 0) = .of .nat 1 := by
    rw [mem4 _ (by simp [flagAddr, rsCntAddr]), m3, mem2 _ (fun _ => by simp [flagAddr, symmBufAddr])]; exact flg1
  have hgemm4 : ∀ j slot t, c4.mem.cell (gemmAddr T 0 j slot 1 t) = .of .fp16 (some (vals 0 j slot 1 t)) := fun j slot t => by
    rw [mem4 _ (by simp [gemmAddr, rsCntAddr]), m3, mem2 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm1 j slot 1 t
  have habs4_01 : barVal c4 (ctaBar 0 1) = 0 := by
    rw [abs4 0 1, abs3 0 1, abs2_o 0 1 (by simp), abs1 0 1]; rfl
  obtain ⟨_, c5, r5, p5, ok5, pref5, _, drop5, rpcs5, oth5, abs5, abs5_o, _, mem5⟩ :=
    neg_run_cta_phase1 (v := .weakRsCnt) (by decide) (vals := vals) (c := c4) 0 1
      rpcs4_01 habs4_01 hflg4 hgemm4 p4 ok4
  obtain ⟨_, c6, r6, m6, abs6, p6, ok6, pref6, drop6, rpcs6, oth6⟩ :=
    neg_run_cta_barWait (v := .weakRsCnt) (vals := vals) (c := c5) 0 1 .r0Bar1Wait 1
      (fun t => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
      rpcs5 (fun _ => rfl) (fun _ => rfl) (by rw [abs5]; omega) p5 ok5
  have hcnt6 : c6.mem.cell (rsCntAddr 0 1) = .of .nat 1 := by
    rw [m6, mem5 _ (fun _ => by simp [rsCntAddr, symmBufAddr])]; exact hcnt4
  obtain ⟨_, c7, r7, hsig7, mem7, abs7, p7, ok7, pref7, drop7, _, oth7⟩ :=
    neg_step_r0RsRmw_last_signal (v := .weakRsCnt) (hT := hT) (vals := vals) (c := c6) 0 1
      (by simpa [t0] using rpcs6 t0) hcnt6 p6 ok6
  -- Stage 4: Rank 1 producers -> flagAddr 1 = 1
  have hpc7_p1 : ∀ j : Fin 2, c7.pc (prodAgent 1 j) = some (.ready (.prod .prodStore)) := fun j => by
    rw [oth7 _ (prodAgent_ne_ringThr _ _ _ _ _), oth6 _ (fun _ => prodAgent_ne_ringThr _ _ _ _ _),
      oth5 _ (fun _ => prodAgent_ne_ringThr _ _ _ _ _), oth4 _ (prodAgent_ne_ringThr _ _ _ _ _),
      oth3 _ (fun _ => prodAgent_ne_ringThr _ _ _ _ _), oth2 _ (fun _ => prodAgent_ne_ringThr _ _ _ _ _),
      ppcs1 1 j (by decide)]; exact hpc0_p 1 j
  have hcnt7_1 : c7.mem.cell (cntAddr 1) = .of .nat 0 := by
    rw [mem7 _ (by simp [cntAddr, rsCntAddr]) (by simp [cntAddr, symmSigAddr]), m6,
      mem5 _ (fun _ => by simp [cntAddr, symmBufAddr]), mem4 _ (by simp [cntAddr, rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [cntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [cntAddr, gemmAddr]) (by simp [cntAddr]) (by simp [cntAddr, flagAddr])]
    exact hclr.1 1
  obtain ⟨_, c8, r8, p8, abs8, ok8, pref8, drop8, rpcs8, _, flg8, gemm8, mem8⟩ :=
    neg_run_rank_prods (v := .weakRsCnt) (vals := vals) (c := c7) 1 (hpc7_p1 0) (hpc7_p1 1) hcnt7_1 p7 ok7
  -- Stage 5: Rank 1 CTA (1, 0) all T threads through barWait1 -> (t=0: r0RsRmw old=0) -> barArr2 -> barWait2 -> (t=0: waitSig!) -> barArr3 -> barWait3
  have rpcs8_10 : ∀ t : Fin T, c8.pc (ringThr 1 0 t) = some (.ready (.ring .rWaitFlag)) := fun t => by
    rw [rpcs8, oth7 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth6 _ (fun _ e => by have := (ringThr_inj e).1; cases this),
      oth5 _ (fun _ e => by have := (ringThr_inj e).1; cases this),
      oth4 _ (fun e => by have := (ringThr_inj e).1; cases this),
      oth3 _ (fun _ e => by have := (ringThr_inj e).1; cases this),
      oth2 _ (fun _ e => by have := (ringThr_inj e).1; cases this), rpcs1]; exact hpc0_r 1 0 t
  have habs8_10 : barVal c8 (ctaBar 1 0) = 0 := by
    rw [abs8 1 0, abs7 1 0, abs6 1 0, abs5_o 1 0 (by simp), abs4 1 0, abs3 1 0,
      abs2_o 1 0 (by simp), abs1 1 0]; rfl
  obtain ⟨_, c9, r9, p9, ok9, pref9, _, drop9, rpcs9, oth9, abs9, _, _, mem9⟩ :=
    neg_run_cta_phase1 (v := .weakRsCnt) (by decide) (vals := vals) (c := c8) 1 0
      rpcs8_10 habs8_10 flg8 (fun j slot t => gemm8 j slot 0 t) p8 ok8
  obtain ⟨_, c10, r10, m10, abs10, p10, ok10, pref10, drop10, rpcs10, oth10⟩ :=
    neg_run_cta_barWait (v := .weakRsCnt) (vals := vals) (c := c9) 1 0 .r0Bar1Wait 1
      (fun t => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)
      rpcs9 (fun _ => rfl) (fun _ => rfl) (by rw [abs9]; omega) p9 ok9
  have hcnt10 : c10.mem.cell (rsCntAddr 1 0) = .of .nat 0 := by
    rw [m10, mem9 _ (fun _ => by simp [rsCntAddr, symmBufAddr]),
      mem8 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr]),
      mem7 _ (by simp [rsCntAddr]) (by simp [rsCntAddr, symmSigAddr]), m6,
      mem5 _ (fun _ => by simp [rsCntAddr, symmBufAddr]), mem4 _ (by simp [rsCntAddr]), m3,
      mem2 _ (fun _ => by simp [rsCntAddr, symmBufAddr]),
      mem1 _ (fun _ _ _ _ => by simp [rsCntAddr, gemmAddr]) (by simp [rsCntAddr, cntAddr]) (by simp [rsCntAddr, flagAddr])]
    exact hclr.2.2.1 1 0
  obtain ⟨_, c11, r11, _, mem11, abs11, p11, ok11, pref11, drop11, rpc11_0, oth11⟩ :=
    neg_step_r0RsRmw_first (v := .weakRsCnt) (hT := hT) (vals := vals) (c := c10) 1 0
      (by simpa [t0] using rpcs10 t0) hcnt10 p10 ok10
  have rpcs11 : ∀ t : Fin T, c11.pc (ringThr 1 0 t) = some (.ready (.ring .r0Bar2Arr)) := fun t => by
    by_cases ht : t = t0
    · subst ht; exact rpc11_0
    · rw [oth11 _ (fun e => ht (ringThr_inj e).2.2), rpcs10 t]
      have : (t.val == 0) = false := by simp; intro hz; exact ht (Fin.ext hz)
      simp [this]
  obtain ⟨_, c12, r12, m12, p12, ok12, pref12, drop12, rpcs12, oth12, abs12, _⟩ :=
    neg_run_cta_barArr (v := .weakRsCnt) (vals := vals) (c := c11) 1 0 .r0Bar2Arr .r0Bar2Wait
      rpcs11 (fun _ => rfl) (fun _ => rfl) p11 ok11
  obtain ⟨_, c13, r13, m13, abs13, p13, ok13, pref13, drop13, rpcs13, oth13⟩ :=
    neg_run_cta_barWait (v := .weakRsCnt) (vals := vals) (c := c12) 1 0 .r0Bar2Wait 2
      (fun t => if t.val == 0 then .ring .r1WaitSig else .ring .r1Bar3Arr)
      rpcs12 (fun _ => rfl) (fun _ => rfl) (by rw [abs12, abs11 1 0, abs10 1 0, abs9]; omega) p12 ok12
  have hsig13 : c13.mem.cell (symmSigAddr 1 1) = .of .nat 1 := by
    rw [m13, m12, mem11 _ (by simp [symmSigAddr, rsCntAddr]), m10,
      mem9 _ (fun _ => by simp [symmSigAddr, symmBufAddr]),
      mem8 _ (fun _ _ _ _ => by simp [symmSigAddr, gemmAddr]) (by simp [symmSigAddr, cntAddr]) (by simp [symmSigAddr, flagAddr])]
    exact hsig7
  obtain ⟨_, c14, r14, m14, abs14, p14, ok14, pref14, drop14, rpc14_0, oth14⟩ :=
    neg_step_waitSig (v := .weakRsCnt) (by decide) (hT := hT) (vals := vals) (c := c13) 1 0
      (by simpa [t0] using rpcs13 t0) hsig13 p13 ok13
  have rpcs14 : ∀ t : Fin T, c14.pc (ringThr 1 0 t) = some (.ready (.ring .r1Bar3Arr)) := fun t => by
    by_cases ht : t = t0
    · subst ht; simpa using rpc14_0
    · rw [oth14 _ (fun e => ht (ringThr_inj e).2.2), rpcs13 t]
      have : (t.val == 0) = false := by simp; intro hz; exact ht (Fin.ext hz)
      simp [this]
  obtain ⟨_, c15, r15, m15, p15, ok15, pref15, drop15, rpcs15, oth15, abs15, _⟩ :=
    neg_run_cta_barArr (v := .weakRsCnt) (vals := vals) (c := c14) 1 0 .r1Bar3Arr .r1Bar3Wait
      rpcs14 (fun _ => rfl) (fun _ => rfl) p14 ok14
  obtain ⟨_, c16, r16, m16, _, p16, ok16, pref16, drop16, rpc16_0, _⟩ :=
    neg_step_idle_barWait (v := .weakRsCnt) (vals := vals) (c := c15) 1 0 t0 .r1Bar3Wait 3 (.ring .r1Compute)
      (rpcs15 t0) rfl rfl (by rw [abs15, abs14 1 0, abs13 1 0, abs12, abs11 1 0, abs10 1 0, abs9]; omega) p15 ok15
  -- Stage 6: Thread (1, 0, 0) executes r1Compute at i₂ > i₁ (reading symmBufAddr T 1 1 0 t0)!
  have hsb16 : c16.mem.cell (symmBufAddr T 1 1 0 t0) = .of .fp16 (some (vals 0 1 0 0 t0 + vals 0 1 1 0 t0)) := by
    rw [m16, m15, m14, m13, m12, mem11 _ (by simp [symmBufAddr, rsCntAddr]), m10,
      mem9 _ (fun _ => by simp [symmBufAddr, peer]),
      mem8 _ (fun _ _ _ _ => by simp [symmBufAddr, gemmAddr]) (by simp [symmBufAddr, cntAddr]) (by simp [symmBufAddr, flagAddr]),
      mem7 _ (by simp [symmBufAddr, rsCntAddr]) (by simp [symmBufAddr, symmSigAddr]), m6,
      mem5 _ (fun _ e => by have := (symmBufAddr_inj e).2.2.1; cases this),
      mem4 _ (by simp [symmBufAddr, rsCntAddr]), m3]
    exact sb2 t0
  have hg16_0 : c16.mem.cell (gemmAddr T 1 1 0 0 t0) = .of .fp16 (some (vals 1 1 0 0 t0)) := by
    rw [m16, m15, m14, m13, m12, mem11 _ (by simp [gemmAddr, rsCntAddr]), m10,
      mem9 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm8 1 0 0 t0
  have hg16_1 : c16.mem.cell (gemmAddr T 1 1 1 0 t0) = .of .fp16 (some (vals 1 1 1 0 t0)) := by
    rw [m16, m15, m14, m13, m12, mem11 _ (by simp [gemmAddr, rsCntAddr]), m10,
      mem9 _ (fun _ => by simp [gemmAddr, symmBufAddr])]; exact gemm8 1 1 0 t0
  obtain ⟨_, c17, r17, _, ok17, pref17, hi2, drop17, _, _⟩ :=
    neg_step_r1Compute (v := .weakRsCnt) (vals := vals) (c := c16) 1 0 t0 rpc16_0 hg16_0 hg16_1 hsb16 p16 ok16
  let i2 := c16.history.length
  have hrun_all : Run l c0 _ c17 :=
    run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5
      (run_trans r6 (run_trans r7 (run_trans r8 (run_trans r9 (run_trans r10
        (run_trans r11 (run_trans r12 (run_trans r13 (run_trans r14
          (run_trans r15 (run_trans r16 r17)))))))))))))))
  -- Chain prefix preservation from c2 to c17 for i1!
  have liftPref : ∀ {a b : List Occurrence}, (∀ i < a.length, b[i]? = a[i]?) →
      ∀ {k : Nat} {x : Occurrence}, a[k]? = some x → k < a.length ∧ a.length ≤ b.length ∧ b[k]? = some x := by
    intro a b hpref k x hk
    have hlt : k < a.length := by by_contra h'; rw [List.getElem?_eq_none (by omega)] at hk; cases hk
    have hle : a.length ≤ b.length := by
      by_contra hlt'; have h1 := hpref b.length (by omega)
      rw [List.getElem?_eq_none (le_refl _)] at h1
      have h2 := List.getElem?_eq_getElem (by omega : b.length < a.length); rw [h2] at h1; cases h1
    exact ⟨hlt, hle, (hpref k hlt).trans hk⟩
  obtain ⟨_, _, hi1_3⟩ := liftPref pref3 hi1_2
  obtain ⟨_, _, hi1_4⟩ := liftPref pref4 hi1_3
  obtain ⟨_, _, hi1_5⟩ := liftPref pref5 hi1_4
  obtain ⟨_, _, hi1_6⟩ := liftPref pref6 hi1_5
  obtain ⟨_, _, hi1_7⟩ := liftPref pref7 hi1_6
  obtain ⟨_, _, hi1_8⟩ := liftPref pref8 hi1_7
  obtain ⟨_, _, hi1_9⟩ := liftPref pref9 hi1_8
  obtain ⟨_, _, hi1_10⟩ := liftPref pref10 hi1_9
  obtain ⟨_, _, hi1_11⟩ := liftPref pref11 hi1_10
  obtain ⟨_, _, hi1_12⟩ := liftPref pref12 hi1_11
  obtain ⟨_, _, hi1_13⟩ := liftPref pref13 hi1_12
  obtain ⟨_, _, hi1_14⟩ := liftPref pref14 hi1_13
  obtain ⟨_, _, hi1_15⟩ := liftPref pref15 hi1_14
  obtain ⟨_, _, hi1_16⟩ := liftPref pref16 hi1_15
  obtain ⟨hlt12, _, hi1_17⟩ := liftPref pref17 hi1_16
  -- Now prove `o.owner.cta? = some (ringCta 0 0)` is closed under `DirectHB` in `c17.history`!
  -- Because CTA (0, 0) ONLY releases/bumps {ctaBar 0 0, rsCntAddr 0 1}, and NO occurrence outside
  -- CTA (0, 0) acquires or waits on {ctaBar 0 0, rsCntAddr 0 1} (CTA (0, 1)'s rsCntRmw is release-only!)!
  have hclass17 : ∀ o ∈ c17.history,
      (o.owner.cta? = some (ringCta 0 0) → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.releaseOf? = some (c0, m) → c0 = ctaBar 0 0 ∨ c0 = .word (rsCntAddr 0 1)) ∧
        (∀ b, ae.2.bump? = some b → b.counter = ctaBar 0 0 ∨ b.counter = .word (rsCntAddr 0 1))) ∧
      (o.owner.cta? ≠ some (ringCta 0 0) → ∀ ae, o.event? = some ae →
        (∀ c0 m, ae.2.acquireOf? = some (c0, m) → modeAcquires m = true → c0 ≠ ctaBar 0 0 ∧ c0 ≠ .word (rsCntAddr 0 1)) ∧
        (∀ c0 cmp n m, ae.2 = .wait c0 cmp n m → c0 ≠ ctaBar 0 0 ∧ c0 ≠ .word (rsCntAddr 0 1))) := by
    intro o ho
    have hcta_of_ring : ∀ r pid (t : Fin T), (ringThr r pid t).cta? = some (ringCta r pid) := fun _ _ _ => rfl
    rcases mem_split_at pref17 ho with h16 | h17d
    · rcases mem_split_at pref16 h16 with h15 | h16d
      · rcases mem_split_at pref15 h15 with h14 | h15d
        · rcases mem_split_at pref14 h14 with h13 | h14d
          · rcases mem_split_at pref13 h13 with h12 | h13d
            · rcases mem_split_at pref12 h12 with h11 | h12d
              · rcases mem_split_at pref11 h11 with h10 | h11d
                · rcases mem_split_at pref10 h10 with h9 | h10d
                  · rcases mem_split_at pref9 h9 with h8 | h9d
                    · rcases mem_split_at pref8 h8 with h7 | h8d
                      · rcases mem_split_at pref7 h7 with h6 | h7d
                        · rcases mem_split_at pref6 h6 with h5 | h6d
                          · rcases mem_split_at pref5 h5 with h4 | h5d
                            · rcases mem_split_at pref4 h4 with h3 | h4d
                              · rcases mem_split_at pref3 h3 with h2 | h3d
                                · rcases mem_split_at pref2 h2 with h1 | h2d
                                  · -- drop1: rank 0 producers (`prodAgent` has `cta? ≠ ringCta 0 0`!)
                                    have h1d : o ∈ c1.history.drop c0.history.length := by simpa [c0, Launch.initial] using h1
                                    obtain ⟨_, hnocta, hae⟩ := drop1 o h1d
                                    exact ⟨fun hc => (hnocta 0 0 hc).elim, fun _ ae he =>
                                      ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar], by simp [cntAddr, rsCntAddr]⟩,
                                       fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
                                  · obtain ⟨hcta, _, hae⟩ := drop2 o h2d
                                    exact ⟨fun _ ae he => ⟨fun c0 m h => .inl ((hae ae he).1 c0 m h), fun b h => .inl ((hae ae he).2.1 b h)⟩,
                                      fun hne => (hne hcta).elim⟩
                                · obtain ⟨hcta, _, hae⟩ := drop3 o h3d
                                  exact ⟨fun _ ae he => ⟨fun c0 m h => ((hae ae he).1 c0 m h).elim, fun b h => ((hae ae he).2.1 b h).elim⟩,
                                    fun hne => (hne hcta).elim⟩
                              · obtain ⟨hown, hae⟩ := drop4 o h4d
                                exact ⟨fun _ ae he => ⟨fun c0 m h => .inr ((hae ae he).1 c0 m h), fun b h => .inr ((hae ae he).2.1 b h)⟩,
                                  fun hne => (hne (by rw [hown]; rfl)).elim⟩
                            · obtain ⟨hcta, _, hae⟩ := drop5 o h5d
                              have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
                              exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                                ⟨fun c0 m ha hm => by rw [(hae ae he).2.2.1 c0 m ha hm]; exact ⟨by simp [ctaBar], by simp [flagAddr, rsCntAddr]⟩,
                                 fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar], by simp [flagAddr, rsCntAddr]⟩⟩⟩
                          · obtain ⟨hcta, _, hae⟩ := drop6 o h6d
                            have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
                            exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                              ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩,
                               fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩⟩⟩
                        · obtain ⟨hown, hae⟩ := drop7 o h7d
                          have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hown]; simp [ringThr, ringCta, Agent.cta?]
                          exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                            ⟨fun c0 m ha hm => ((hae ae he).1 c0 m ha hm).1 rfl |>.elim,
                             fun c0 cmp n m hw => ((hae ae he).2 c0 cmp n m hw).elim⟩⟩
                      · obtain ⟨_, hnocta, hae⟩ := drop8 o h8d
                        exact ⟨fun hc => (hnocta 0 0 hc).elim, fun _ ae he =>
                          ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar], by simp [cntAddr, rsCntAddr]⟩,
                           fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
                    · obtain ⟨hcta, _, hae⟩ := drop9 o h9d
                      have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
                      exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                        ⟨fun c0 m ha hm => by rw [(hae ae he).2.2.1 c0 m ha hm]; exact ⟨by simp [ctaBar], by simp [flagAddr, rsCntAddr]⟩,
                         fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar], by simp [flagAddr, rsCntAddr]⟩⟩⟩
                  · obtain ⟨hcta, _, hae⟩ := drop10 o h10d
                    have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
                    exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                      ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩,
                       fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩⟩⟩
                · obtain ⟨hown, hae⟩ := drop11 o h11d
                  have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hown]; simp [ringThr, ringCta, Agent.cta?]
                  exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                    ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar], by simp [rsCntAddr]⟩,
                     fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
              · obtain ⟨hcta, _, hae⟩ := drop12 o h12d
                have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
                exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                  ⟨fun c0 m ha hm => ((hae ae he).2.2.1 c0 m ha hm).elim,
                   fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
            · obtain ⟨hcta, _, hae⟩ := drop13 o h13d
              have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
              exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
                ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩,
                 fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩⟩⟩
          · obtain ⟨hown, hae⟩ := drop14 o h14d
            have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hown]; simp [ringThr, ringCta, Agent.cta?]
            exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
              ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar], by simp [symmSigAddr, rsCntAddr]⟩,
               fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar], by simp [symmSigAddr, rsCntAddr]⟩⟩⟩
        · obtain ⟨hcta, _, hae⟩ := drop15 o h15d
          have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hcta]; simp [ringCta]
          exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
            ⟨fun c0 m ha hm => ((hae ae he).2.2.1 c0 m ha hm).elim,
             fun c0 cmp n m hw => ((hae ae he).2.2.2 c0 cmp n m hw).elim⟩⟩
      · obtain ⟨hown, hae⟩ := drop16 o h16d
        have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hown]; simp [ringThr, ringCta, Agent.cta?]
        exact ⟨fun hc => (hne hc).elim, fun _ ae he =>
          ⟨fun c0 m ha _ => by rw [(hae ae he).2.2.1 c0 m ha]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩,
           fun c0 cmp n m hw => by rw [(hae ae he).2.2.2 c0 cmp n m hw]; exact ⟨by simp [ctaBar, ringCta], by simp [ctaBar]⟩⟩⟩
    · obtain ⟨hown, hae⟩ := drop17 o h17d
      have hne : o.owner.cta? ≠ some (ringCta 0 0) := by rw [hown]; simp [ringThr, ringCta, Agent.cta?]
      exact ⟨fun hc => (hne hc).elim, fun _ ae he => (hae ae he).elim⟩
  have hnhb : ¬ HB l c17.history (symmBufAddr T 1 1 0 t0) i1 i2 := by
    apply not_hb_of_closed hi1_17 hi2 (ClosedP := fun o => o.owner.cta? = some (ringCta 0 0)) rfl (by simp [ringR1Occ, Occurrence.owner, ringThr, ringCta, Agent.cta?])
    intro a b x y ha hb hedge hcx
    have hxm : x ∈ c17.history := List.mem_of_getElem? ha
    have hym : y ∈ c17.history := List.mem_of_getElem? hb
    obtain ⟨x', y', hx', hy', _, hcase⟩ := hedge
    rw [ha] at hx'; cases hx'; rw [hb] at hy'; cases hy'
    rcases hcase with ⟨ag, hpx, hpy⟩ | hre | ⟨_, _, _, hdel⟩ | ⟨ax, ay, c, m, hex, hey, hrel, _, hsync⟩ |
      hcnt | hbar | hq
    · rw [ok17.progOwner y hym ag hpy, ← ok17.progOwner x hxm ag hpx]; exact hcx
    · obtain ⟨c, aa, bb, _, _, members, _, _, hrost, _, haM, hbM, _, _, _, hsrc, hdst, _⟩ := hre
      rw [ha] at hsrc; rw [hb] at hdst; simp only [Bind.bind, Option.bind] at hsrc hdst
      obtain ⟨r, pid, rfl, rfl⟩ := ptRoster_eq_some_iff.mp hrost
      simp [ctaRoster] at haM hbM
      obtain ⟨ta, rfl⟩ := haM; obtain ⟨tb, rfl⟩ := hbM
      cases x with
      | segment _ _ _ => simp [Occurrence.event?] at hsrc
      | delivered a0 t0 s0 => exact (ok17.noDeliv _ hxm a0 t0 s0 rfl).elim
      | issued _ _ =>
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
        simp only [Occurrence.owner] at hcx; rw [hsrc.1] at hcx
        cases y with
        | segment _ _ _ => simp [Occurrence.event?] at hdst
        | delivered a0 t0 s0 => exact (ok17.noDeliv _ hym a0 t0 s0 rfl).elim
        | issued _ _ =>
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hdst
          simp only [Occurrence.owner]; rw [hdst.1]; exact hcx
    · exact (ok17.noDeliv _ hym _ _ _ hdel).elim
    · by_contra hne
      obtain ⟨hrel_x, _⟩ := (hclass17 x hxm).1 hcx ax hex
      obtain ⟨hacq_y, _⟩ := (hclass17 y hym).2 hne ay hey
      obtain ⟨c1, m1, m2, hr1, ha1, hpairs⟩ := hsync
      rw [hrel] at hr1; cases hr1
      rcases hrel_x c m hrel with rfl | rfl
      · exact (hacq_y _ m2 ha1 (modeAcquires_of_pairs hpairs)).1 rfl
      · exact (hacq_y _ m2 ha1 (modeAcquires_of_pairs hpairs)).2 rfl
    · obtain ⟨aa, ev, bb, c, amt, m, cmp, n, m', _, hsrc, hbm, hdst, _, _, _, _⟩ := hcnt
      rw [ha] at hsrc; rw [hb] at hdst; simp only [Bind.bind, Option.bind] at hsrc hdst
      by_contra hne
      obtain ⟨_, hbm_x⟩ := (hclass17 x hxm).1 hcx (aa, ev) hsrc
      obtain ⟨_, hwait_y⟩ := (hclass17 y hym).2 hne (bb, .wait c cmp n m') hdst
      rcases hbm_x ⟨c, .add, amt, m⟩ hbm with h | h
      · exact (hwait_y c cmp n m' rfl).1 h
      · exact (hwait_y c cmp n m' rfl).2 h
    · obtain ⟨_, _, _, hdel⟩ := hbar.delivered; rw [ha] at hdel; cases hdel; exact (ok17.noDeliv _ hxm _ _ _ rfl).elim
    · obtain ⟨_, _, _, hdel⟩ := hq.delivered; rw [ha] at hdel; cases hdel; exact (ok17.noDeliv _ hxm _ _ _ rfl).elim
  exact hdrf _ c17 hrun_all
    ⟨i1, i2, ringR0Occ T 0 0 t0, ringR1Occ T 1 0 t0, symmBufAddr T 1 1 0 t0,
     .store, .load, .plain, .plain, hlt12, hi1_17, hi2,
     by simp [Occurrence.access, ringR0Occ, peer],
     by simp [Occurrence.access, ringR1Occ],
     .inl rfl, by simp [Mode.AtomicFor], hnhb⟩

/-! ## 8. Control 5: Deadlocking Wrong `signal_wait_until` Threshold (`EQ 2`) -/

/-- Along any run of `negLaunch .stuckWait`, `symmSigAddr 0 0` is always `.of .nat 0` or
`.of .nat 1` (never `2`), and thread `(0, 0, 0)` can never leave its pre-`r1Bar3Arr` states! -/
private def StuckPrePC (T : Nat) (hT : 2 ≤ T) (c : Config PTPC) : Prop :=
  let t0 : Fin T := ⟨0, by omega⟩
  (c.pc (ringThr 0 0 t0) = some (.ready (.ring .rWaitFlag)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (waitFlagEm 0 0 t0) [] (fun _ => .ring .r0Compute)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0Compute)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (barArrEm 0 0 t0) [] (fun _ => .ring .r0Bar1Wait)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0Bar1Wait)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (barWaitEm T 0 0 t0 1) [] (fun _ => if t0.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0RsRmw)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (negRsCntRmwEm .stuckWait 0 0 t0 1) [] r0RsCont) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0Fence)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (fenceEm 0 0 t0) [] (fun _ => .ring .r0Signal)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0Signal)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (sigSetEm 0 0 t0 1) [] (fun _ => .ring .r0Bar2Arr)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0Bar2Arr)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (barArrEm 0 0 t0) [] (fun _ => .ring .r0Bar2Wait)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r0Bar2Wait)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (barWaitEm T 0 0 t0 2) [] (fun _ => if t0.val == 0 then .ring .r1WaitSig else .ring .r1Bar3Arr)) ∨
   c.pc (ringThr 0 0 t0) = some (.ready (.ring .r1WaitSig)) ∨
   c.pc (ringThr 0 0 t0) = some (.waiting (negWaitSigEm .stuckWait 0 0 t0) [] (fun _ => .ring .r1Bar3Arr)))

private structure StuckInv (T : Nat) (hT : 2 ≤ T) (c : Config PTPC) : Prop where
  noPending : c.pending = []
  sigLe1 : c.mem.cell (symmSigAddr 0 0) = .of .nat 0 ∨ c.mem.cell (symmSigAddr 0 0) = .of .nat 1
  otherNone : ∀ a, ptWho? T a = none → c.pc a = none
  prodValid : ∀ r j, c.pc (prodAgent r j) = none ∨
    (∃ p : ProdPC, c.pc (prodAgent r j) = some (.ready (.prod p))) ∨
    c.pc (prodAgent r j) = some (.waiting (cntRmwEm r j) [] prodCntCont) ∨
    (∃ persist : Bool, c.pc (prodAgent r j) = some (.waiting (flagSetEm persist r j) [] (fun _ => .prod .prodResetCnt)))
  ringValid : ∀ r pid t, c.pc (ringThr r pid t) = none ∨
    (∃ p : RingPC, c.pc (ringThr r pid t) = some (.ready (.ring p))) ∨
    (∃ p : RingPC, ∃ h k, c.pc (ringThr r pid t) = some (.waiting h [] k) ∧
      negRingNext .stuckWait T r pid t p = .emitGroup h [] k)
  stuck000 : StuckPrePC T hT c

private theorem stuckInv_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {s u : Config PTPC} {ch : Choice}
    (inv : StuckInv T hT s) (st : step (negLaunch .stuckWait T persist reach w vals) s ch u) :
    StuckInv T hT u := by
  let l := negLaunch .stuckWait T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  cases st with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC hseg _ _ hrun =>
    subst hseg
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      -- No segment EVER writes `symmSigAddr 0 0`!
      have hsig_eq : mem'.cell (symmSigAddr 0 0) = s.mem.cell (symmSigAddr 0 0) := by
        cases who with
        | prod r j =>
          dsimp only [PTWho.agent] at hrun
          rw [negLaunch_prog_prod] at hrun
          cases pc with
          | prod p =>
            cases p <;> simp [prodProg, prodStoreSeg, prodResetSeg, thrIdleSeg, mkThreadGlobalSeg, decodeProdGemm, cntAddr] at hrun
            all_goals subst hrun; simp [symmSigAddr]
          | ring _ => simp [prodProg, thrIdleSeg, mkThreadGlobalSeg] at hrun; rw [← hrun]
        | ring r pid t =>
          dsimp only [PTWho.agent] at hrun
          rw [negLaunch_prog_ring] at hrun
          cases pc with
          | prod _ => simp [negRingThrProg, thrIdleSeg, mkThreadGlobalSeg] at hrun; rw [← hrun]
          | ring p =>
            cases p with
            | r0Compute => simp [negRingThrProg, ringR0Seg, mkThreadGlobalSeg] at hrun; rw [← hrun]; simp [symmSigAddr, symmBufAddr]
            | r1Compute => simp [negRingThrProg, ringR1Seg, mkThreadGlobalSeg] at hrun; rw [← hrun]; simp [symmSigAddr, outAddr]
            | _ => simp [negRingThrProg, thrIdleSeg, mkThreadGlobalSeg] at hrun; rw [← hrun]
      refine ⟨inv.noPending, by rw [hsig_eq]; exact inv.sigLe1, ?_, ?_, ?_, ?_⟩
      · intro b hb
        have hne : b ≠ who.agent := fun e => by subst e; rw [ptWho?_agent] at hb; cases hb
        dsimp only [Config.pc]; rw [Function.update_of_ne hne]; exact inv.otherNone b hb
      · intro r j
        by_cases hme : who = .prod r j
        · subst hme; dsimp only [Config.pc, PTWho.agent] at atPC ⊢
          rw [Function.update_self, negLaunch_prog_prod]
          cases pc with
          | ring _ => exact .inl rfl
          | prod p => cases p <;> (simp [prodProg, Next.cursor]; try (cases persist <;> simp))
        · have hne : prodAgent r j ≠ who.agent := fun e => hme (by
            have := ptWho?_agent (PTWho.prod (T := T) r j)
            rw [show (PTWho.prod (T := T) r j).agent = prodAgent r j from rfl, e, ptWho?_agent] at this
            exact Option.some.inj this)
          dsimp only [Config.pc]; rw [Function.update_of_ne hne]; exact inv.prodValid r j
      · intro r pid t
        by_cases hme : who = .ring r pid t
        · subst hme; dsimp only [Config.pc, PTWho.agent] at atPC ⊢
          rw [Function.update_self, negLaunch_prog_ring]
          cases pc with
          | prod _ => exact .inl rfl
          | ring p =>
            by_cases hd : p = .rDone
            · subst hd; exact .inl rfl
            · cases hnx : negRingNext .stuckWait T r pid t p with
              | finish => cases p <;> simp [negRingNext] at hnx; exact (hd rfl).elim
              | emitGroup h tl k =>
                have htl : tl = [] := by cases p <;> simp [negRingNext] at hnx <;> exact hnx.2.1
                subst htl
                exact .inr (.inr ⟨p, h, k, by change (negRingNext .stuckWait T r pid t p).cursor = _; rw [hnx]; rfl, hnx⟩)
        · have hne : ringThr r pid t ≠ who.agent := fun e => hme (by
            have := ptWho?_agent (PTWho.ring r pid t)
            rw [show (PTWho.ring r pid t).agent = ringThr r pid t from rfl, e, ptWho?_agent] at this
            exact Option.some.inj this)
          dsimp only [Config.pc]; rw [Function.update_of_ne hne]; exact inv.ringValid r pid t
      · by_cases hme : who = .ring 0 0 t0
        · subst hme; dsimp only [StuckPrePC, Config.pc, PTWho.agent] at atPC ⊢
          rw [Function.update_self, negLaunch_prog_ring]
          have hst := inv.stuck000; dsimp only [StuckPrePC] at hst; rw [atPC] at hst
          rcases hst with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
            (try cases h) <;> simp [negRingThrProg, negRingNext, Next.cursor, peer, t0]
        · have hne : ringThr 0 0 t0 ≠ who.agent := fun e => hme (by
            have := ptWho?_agent (PTWho.ring 0 0 t0)
            rw [show (PTWho.ring 0 0 t0).agent = ringThr 0 0 t0 from rfl, e, ptWho?_agent] at this
            exact Option.some.inj this)
          dsimp only [StuckPrePC, Config.pc]; rw [Function.update_of_ne hne]; exact inv.stuck000
  | @fire a h tl k final vs atPC _ events =>
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      have htl : tl = [] := by
        cases who with
        | prod r j =>
          dsimp only [PTWho.agent] at atPC
          rcases inv.prodValid r j with h1 | ⟨_, h1⟩ | h1 | ⟨_, h1⟩ <;> (rw [atPC] at h1; try cases h1) <;> rfl
        | ring r pid t =>
          dsimp only [PTWho.agent] at atPC
          rcases inv.ringValid r pid t with h1 | ⟨_, h1⟩ | ⟨_, _, _, h1, _⟩ <;> (rw [atPC] at h1; try cases h1); rfl
      subst htl
      cases events with
      | @cons _ _ fmem _ v _ _ _ _ _ _ fstep rest =>
        cases rest with
        | nil =>
          have hnoInit : ∀ tr, h.event ≠ .initiate tr := by
            cases who with
            | prod r j =>
              dsimp only [PTWho.agent] at atPC
              rcases inv.prodValid r j with h1 | ⟨_, h1⟩ | h1 | ⟨_, h1⟩ <;> (rw [atPC] at h1; try cases h1) <;> simp [cntRmwEm, flagSetEm]
            | ring r pid t =>
              dsimp only [PTWho.agent] at atPC
              rcases inv.ringValid r pid t with h1 | ⟨_, h1⟩ | ⟨p', _, _, h1, hnx⟩
              · rw [atPC] at h1; cases h1
              · rw [atPC] at h1; cases h1
              · rw [atPC] at h1; cases h1
                cases p' <;> simp [negRingNext] at hnx <;> obtain ⟨rfl, _⟩ := hnx <;>
                  simp [waitFlagEm, barArrEm, barWaitEm, negRsCntRmwEm, fenceEm, sigSetEm, negWaitSigEm]
          have hsig' : fmem.cell (symmSigAddr 0 0) = .of .nat 0 ∨ fmem.cell (symmSigAddr 0 0) = .of .nat 1 := by
            cases fstep with
            | bump _ b old _ =>
              -- Only `sigSetEm _ _ _ _` writes `symmSigAddr _ _`, and it writes `.set 1`!
              cases b with | mk cnt op amt md =>
                cases cnt with
                | word p =>
                  by_cases hp : p = symmSigAddr 0 0
                  · subst hp
                    -- Must be `sigSetEm`, where `op = .set` and `amt = 1`!
                    have hset : op = .set ∧ amt = 1 := by
                      cases who with
                      | prod r j =>
                        dsimp only [PTWho.agent] at atPC
                        rcases inv.prodValid r j with h1 | ⟨_, h1⟩ | h1 | ⟨_, h1⟩ <;> (rw [atPC] at h1; try cases h1)
                        · simp [cntRmwEm, symmSigAddr, cntAddr] at *
                        · simp [flagSetEm, symmSigAddr, flagAddr] at *
                      | ring r pid t =>
                        dsimp only [PTWho.agent] at atPC
                        rcases inv.ringValid r pid t with h1 | ⟨_, h1⟩ | ⟨p', _, _, h1, hnx⟩
                        · rw [atPC] at h1; cases h1
                        · rw [atPC] at h1; cases h1
                        · rw [atPC] at h1; cases h1
                          cases p' <;> simp [negRingNext] at hnx <;> obtain ⟨hheq, _⟩ := hnx <;>
                            simp [waitFlagEm, barArrEm, barWaitEm, negRsCntRmwEm, fenceEm, sigSetEm, negWaitSigEm, symmSigAddr, rsCntAddr, ctaBar] at hheq <;>
                            exact ⟨by simp [hheq], by simp [hheq]⟩
                    obtain ⟨rfl, rfl⟩ := hset
                    right; simp [bumpMem, negLaunch, w.read_same, SignalOp.apply]
                  · simp [bumpMem, negLaunch, w.read_other _ _ _ _ (Ne.symm hp)]; exact inv.sigLe1
                | _ => exact inv.sigLe1
            | initiate => exact (hnoInit _ rfl).elim
            | load | fence | wait => exact inv.sigLe1
            | store | update | discardAdd =>
              exfalso; cases who with
              | prod r j =>
                dsimp only [PTWho.agent] at atPC
                rcases inv.prodValid r j with h1 | ⟨_, h1⟩ | h1 | ⟨_, h1⟩ <;> (rw [atPC] at h1; try cases h1)
              | ring r pid t =>
                dsimp only [PTWho.agent] at atPC
                rcases inv.ringValid r pid t with h1 | ⟨_, h1⟩ | ⟨p', _, _, h1, hnx⟩
                · rw [atPC] at h1; cases h1
                · rw [atPC] at h1; cases h1
                · rw [atPC] at h1; cases h1
                  cases p' <;> simp [negRingNext] at hnx <;> obtain ⟨hheq, _⟩ := hnx <;>
                    simp [waitFlagEm, barArrEm, barWaitEm, negRsCntRmwEm, fenceEm, sigSetEm, negWaitSigEm] at hheq
          refine ⟨by cases fstep with | initiate => exact (hnoInit _ rfl).elim | _ => exact inv.noPending,
            hsig', ?_, ?_, ?_, ?_⟩
          · intro b hb
            have hne : b ≠ who.agent := fun e => by subst e; rw [ptWho?_agent] at hb; cases hb
            dsimp only [Config.pc]; rw [Function.update_of_ne hne]; exact inv.otherNone b hb
          · intro r j
            by_cases hme : who = .prod r j
            · subst hme; dsimp only [Config.pc, PTWho.agent] at atPC ⊢
              rw [Function.update_self]
              rcases inv.prodValid r j with h1 | ⟨_, h1⟩ | h1 | ⟨_, h1⟩ <;> (rw [atPC] at h1; try cases h1)
              · unfold prodCntCont; split <;> exact .inr (.inl ⟨_, rfl⟩)
              · exact .inr (.inl ⟨.prodResetCnt, rfl⟩)
            · have hne : prodAgent r j ≠ who.agent := fun e => hme (by
                have := ptWho?_agent (PTWho.prod (T := T) r j)
                rw [show (PTWho.prod (T := T) r j).agent = prodAgent r j from rfl, e, ptWho?_agent] at this
                exact Option.some.inj this)
              dsimp only [Config.pc]; rw [Function.update_of_ne hne]; exact inv.prodValid r j
          · intro r pid t
            by_cases hme : who = .ring r pid t
            · subst hme; dsimp only [Config.pc, PTWho.agent] at atPC ⊢
              rw [Function.update_self]
              rcases inv.ringValid r pid t with h1 | ⟨_, h1⟩ | ⟨p', _, _, h1, hnx⟩
              · rw [atPC] at h1; cases h1
              · rw [atPC] at h1; cases h1
              · rw [atPC] at h1; cases h1
                cases p' <;> simp [negRingNext] at hnx <;> obtain ⟨_, rfl⟩ := hnx
                all_goals try exact .inr (.inl ⟨_, rfl⟩)
                all_goals try (split_ifs <;> exact .inr (.inl ⟨_, rfl⟩))
                all_goals
                  cases v with
                  | none => simp [r0RsCont, r1RsCont]
                  | some _ => simp [r0RsCont, r1RsCont]; split <;> exact ⟨_, rfl⟩
            · have hne : ringThr r pid t ≠ who.agent := fun e => hme (by
                have := ptWho?_agent (PTWho.ring r pid t)
                rw [show (PTWho.ring r pid t).agent = ringThr r pid t from rfl, e, ptWho?_agent] at this
                exact Option.some.inj this)
              dsimp only [Config.pc]; rw [Function.update_of_ne hne]; exact inv.ringValid r pid t
          · by_cases hme : who = .ring 0 0 t0
            · subst hme; dsimp only [StuckPrePC, Config.pc, PTWho.agent] at atPC ⊢
              rw [Function.update_self]
              have hst := inv.stuck000; dsimp only [StuckPrePC] at hst; rw [atPC] at hst
              rcases hst with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h
              all_goals try cases h
              · simp
              · simp
              · simp
              · unfold r0RsCont; split <;> simp
              · simp
              · simp
              · simp
              · simp
              · -- `negWaitSigEm .stuckWait 0 0 t0` CANNOT fire because `symmSigAddr 0 0 ∈ {0, 1} ≠ 2`!
                cases fstep with
                | wait _ _ _ _ _ actual hread hhold =>
                  simp only [Cmp.holds] at hhold; subst hhold
                  change (s.mem.cell (symmSigAddr 0 0)).readAs .nat = some 2 at hread
                  rcases inv.sigLe1 with h0 | h0 <;> (rw [h0] at hread; simp at hread)
            · have hne : ringThr 0 0 t0 ≠ who.agent := fun e => hme (by
                have := ptWho?_agent (PTWho.ring 0 0 t0)
                rw [show (PTWho.ring 0 0 t0).agent = ringThr 0 0 t0 from rfl, e, ptWho?_agent] at this
                exact Option.some.inj this)
              dsimp only [StuckPrePC, Config.pc]; rw [Function.update_of_ne hne]; exact inv.stuck000

/-- **Control 5 (wrong `signal_wait_until` threshold `EQ 2` deadlocks CTA):**
`symmSigAddr 0 0` is only ever set to `1`, so thread `(0, 0, 0)` can never pass `EQ 2`,
breaking `CanCompleteFromEveryPrefix` for every `T ≥ 2`, `persist`, `reach`, `w`, and `vals`! -/
theorem ringPerThread_stuckWait_not_can_complete {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {s₀ : DistState} (hclr : ClearedPTFlags s₀) :
    ¬ CanCompleteFromEveryPrefix (negLaunch .stuckWait T persist reach w vals) s₀ := by
  intro hcan
  let l := negLaunch .stuckWait T persist reach w vals
  let t0 : Fin T := ⟨0, by omega⟩
  obtain ⟨rest, g, hrun, hcomp⟩ := hcan [] (l.initial s₀) (.nil _)
  have hinit : StuckInv T hT (l.initial s₀) := by
    refine ⟨rfl, .inl (hclr.2.2.2 0 0), fun a ha => ?_, fun r j => ?_, fun r pid t => ?_, ?_⟩
    · simp [l, Launch.initial, negLaunch, ha]
    · right; left; exact ⟨.prodStore, negLaunch_initial_prod .stuckWait T persist reach w vals s₀ r j⟩
    · right; left; exact ⟨.rWaitFlag, negLaunch_initial_ring .stuckWait T persist reach w vals s₀ r pid t⟩
    · left; exact negLaunch_initial_ring .stuckWait T persist reach w vals s₀ 0 0 t0
  have go : ∀ {s f : Config PTPC} {cs}, Run l s cs f → StuckInv T hT s → StuckInv T hT f := by
    intro s f cs r; induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (stuckInv_step inv st)
  have hg := (go hrun hinit).stuck000
  dsimp only [StuckPrePC] at hg
  rw [hcomp.1 (ringThr 0 0 t0)] at hg
  rcases hg with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;> cases h

end

#axiomsClean ringPerThread_noBarrier_not_drf
#axiomsClean ringPerThread_noPubBarrier_not_drf
#axiomsClean ringPerThread_droppedSignal_not_drf
#axiomsClean ringPerThread_unrepairedCounter_not_drf
#axiomsClean ringPerThread_stuckWait_not_can_complete

/--
info: Trust assumptions used by ringPerThread_noBarrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_noBarrier_not_drf

/--
info: Trust assumptions used by ringPerThread_noPubBarrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_noPubBarrier_not_drf

/--
info: Trust assumptions used by ringPerThread_droppedSignal_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_droppedSignal_not_drf

/--
info: Trust assumptions used by ringPerThread_unrepairedCounter_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_unrepairedCounter_not_drf

/--
info: Trust assumptions used by ringPerThread_stuckWait_not_can_complete:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_stuckWait_not_can_complete

end VeriTile.Bench.MoeReduceRS.RingPerThread
