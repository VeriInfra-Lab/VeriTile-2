import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadLaunch
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1968: Per-Thread Parametric Ring Negative Controls

Two must-fail negative controls (`#axiomsClean`, `#print_trust_assumptions: none`) at
**arbitrary** `G : D4Geom` (`numRanks ≥ 2`, any `numRingCtas ≥ 1` including 6, any
`nChunks ≥ 1`, any `numProdPerChunk ≥ 1`) and **arbitrary** `T ≥ 2` threads per ring CTA,
for any cell `(t₀, cl₀)` owned by a non-zero thread `thr₁ = ringOwnerThr G T hT t₀ cl₀`:

1. `ringPTGeom_noBarA_not_drf`: drops `__syncthreads()` Barrier A after `signal_wait_until`
   (pinned `moe_reduce_rs_fixed.py:691`). On rank `r₁ = ringPeer r₀`, non-zero thread `thr₁`
   jumps directly from round-0 Barrier C into round-1 `rCompute` and reads `symmBufAddr`
   before rank `r₀`'s thread `thr₁` writes it — a race caused by dropping an intra-CTA
   `__syncthreads()` barrier.
2. `ringPTGeom_noBarB_not_drf`: drops `__syncthreads()` Barrier B before `rs_counter` RMW
   (pinned `moe_reduce_rs_fixed.py:724`, replacing the arrival with a `.shmem .release`
   fence). On rank `r₀`, thread `0` of every ring CTA publishes `rs_counter` and sets
   `symm_signal` for rank `r₁` while lagging sibling thread `thr₁` has not yet run
   `rCompute`; rank `r₁`'s thread `thr₁` then reads `symmBufAddr` before rank `r₀`'s
   thread `thr₁` writes it.

Both sit **beside** the signed D4 rows and signed `OtherGeom*` rows `303–310`.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

private abbrev negOrR2 {A B C : Prop} (h : C) : A ∨ B ∨ C := .inr (.inr h)

/-! ## 1. Shared Run-Chaining and `DirectHB`-Closure Helpers -/

private theorem run_trans {P : Type} {l : Launch P} {a b c : Config P} {s₁ s₂ : Schedule}
    (r₁ : Run l a s₁ b) (r₂ : Run l b s₂ c) : Run l a (s₁ ++ s₂) c := by
  induction r₁ with
  | nil _ => exact r₂
  | cons st _ ih => exact .cons st (ih r₂)

private theorem run_for_nat {P : Type} {l : Launch P} {n : Nat}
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

/-- If `o.owner.rankOf = rk` is preserved across rosters and no occurrence with rank `rk`
releases/bumps a counter that any occurrence with rank `≠ rk` acquires/waits on, then
`o.owner.rankOf = rk` is closed under `DirectHB`. -/
private theorem not_hb_rank_closed {P : Type} {l : Launch P} {h : History} {p : Addr}
    {rk : Nat} {i₁ i₂ : Nat} {o₁ o₂ : Occurrence}
    (hi₁ : h[i₁]? = some o₁) (hi₂ : h[i₂]? = some o₂)
    (h1 : o₁.owner.rankOf = rk) (h2 : o₂.owner.rankOf ≠ rk)
    (hprog : ∀ o ∈ h, ∀ a, o.program? = some a → o.owner.rankOf = a.rankOf)
    (hnoDeliv : ∀ o ∈ h, ∀ a t s, o ≠ .delivered a t s)
    (hnoCrossBar : ∀ c members, l.roster c = some members →
      ∀ a ∈ members, ∀ b ∈ members, a.rankOf = rk → b.rankOf = rk)
    (hnoCrossSync : ∀ x ∈ h, ∀ y ∈ h, ∀ ax ex ay ey,
      x.event? = some (ax, ex) → y.event? = some (ay, ey) →
      x.owner.rankOf = rk → y.owner.rankOf ≠ rk →
      (∀ c m, ex.releaseOf? = some (c, m) → ¬ SyncEdge l.reach p (ax, ex) (ay, ey)) ∧
      (∀ c amt m cmp n m', ex.bump? = some ⟨c, .add, amt, m⟩ → ey = .wait c cmp n m' →
        ¬ Mode.Pairs l.reach p ax ay m m')) :
    ¬ HB l h p i₁ i₂ := by
  apply not_hb_of_closed (ClosedP := fun o => o.owner.rankOf = rk) hi₁ hi₂ h1 h2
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
    have ha1 : aa.rankOf = rk := by
      cases x with
      | segment _ _ _ => simp [Occurrence.event?] at hsrc
      | delivered a t s => exact (hnoDeliv _ hxm a t s rfl).elim
      | issued p0 e0 =>
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hsrc
        have := hsrc.1; simp only [Occurrence.owner] at hx1; rw [← this]; exact hx1
    have hb1 : bb.rankOf = rk := hnoCrossBar c members hrost aa haM bb hbM ha1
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

/-! ## 2. Mutated Per-Thread Parametric Ring Launch (`noBarA`, `noBarB`) -/

/-- Intra-CTA `__syncthreads()` barrier-drop mutation selector for parametric `D4Geom`. -/
inductive NegPTGeomVariant where
  /-- Drop Barrier A (post-`signal_wait_until` `__syncthreads()`, pinned `moe_reduce_rs_fixed.py:691`). -/
  | noBarA
  /-- Drop Barrier B (pre-`rs_counter` `__syncthreads()`, pinned `moe_reduce_rs_fixed.py:724`). -/
  | noBarB
  deriving DecidableEq

/-- Barrier round index for Barrier A under `noBarB` (`rid > 0`, `ch = 0, rid = 1 => 2`). -/
def negBarRoundA (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * (2 * G.numRanks - 1) + 2 * rid.val

/-- Barrier round index for Barrier B under `noBarA` (`ch = 0, rid = 0 => 1`). -/
def negBarRoundB (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * (2 * G.numRanks) + 2 * rid.val + 1

/-- Barrier round index for Barrier C under `v` (`noBarA`: `ch = 0, rid = 0 => 2`; `noBarB`: `1`). -/
def negBarRoundC (v : NegPTGeomVariant) (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  match v with
  | .noBarA => ch.val * (2 * G.numRanks) + 2 * rid.val + 2
  | .noBarB => ch.val * (2 * G.numRanks - 1) + 2 * rid.val + 1

def negRingNext (v : NegPTGeomVariant) (G : D4Geom) (T : Nat)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) : RingPTPC G → Next (RingPTPC G)
  | .rWaitFlag ch =>
      .emitGroup (waitFlagEm G r pid thr ch) [] (fun _ => .rCompute ch ⟨0, G.numRanks_pos⟩)
  | .rWaitSig ch rid =>
      .emitGroup (waitSigEm G r pid thr ch rid) [] (fun _ =>
        match v with
        | .noBarA => .rCompute ch rid
        | .noBarB => .rBarAArr ch rid)
  | .rBarAArr ch rid =>
      .emitGroup (barArrEm G r pid thr) [] (fun _ => .rBarAWait ch rid)
  | .rBarAWait ch rid =>
      .emitGroup (barWaitEm G T r pid thr (negBarRoundA G ch rid)) [] (fun _ => .rCompute ch rid)
  | .rCompute ch rid =>
      match v with
      | .noBarA => .emitGroup (barArrEm G r pid thr) [] (fun _ => .rBarBWait ch rid)
      | .noBarB =>
          -- Drop Barrier B (pinned `:724`): emit `.shmem .release` fence instead of `barArrEm`!
          .emitGroup (fenceEm G r pid thr) [] (fun _ =>
            if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid)
  | .rBarBWait ch rid =>
      .emitGroup (barWaitEm G T r pid thr (negBarRoundB G ch rid)) [] (fun _ =>
        if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid)
  | .rRsRmw ch rid =>
      .emitGroup (rsCntRmwEm G r pid thr ch rid) [] (rsCntCont G ch rid)
  | .rFence ch rid =>
      .emitGroup (fenceEm G r pid thr) [] (fun _ => .rSignal ch rid)
  | .rSignal ch rid =>
      .emitGroup (sigSetEm G r pid thr ch rid) [] (fun _ => .rBarCArr ch rid)
  | .rBarCArr ch rid =>
      .emitGroup (barArrEm G r pid thr) [] (fun _ => .rBarCWait ch rid)
  | .rBarCWait ch rid =>
      .emitGroup (barWaitEm G T r pid thr (negBarRoundC v G ch rid)) [] (fun _ =>
        if hr : rid.val + 1 < G.numRanks then
          let nextRid : Fin G.numRanks := ⟨rid.val + 1, hr⟩
          match v with
          | .noBarA => if thr.val == 0 then .rWaitSig ch nextRid else .rCompute ch nextRid
          | .noBarB => if thr.val == 0 then .rWaitSig ch nextRid else .rBarAArr ch nextRid
        else if hc : ch.val + 1 < G.nChunks then
          .rWaitFlag ⟨ch.val + 1, hc⟩
        else
          .rDone)
  | .rDone => .finish
  | _ => .finish

def negRingThrProg (v : NegPTGeomVariant) (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) : AgentProgram (RingPTPC G) where
  segment
    | .rCompute ch rid => ringComputeSeg G T hT r pid thr ch rid
    | _                => thrIdleSeg (ringCta G r pid) thr.val
  next pc _ := negRingNext v G T r pid thr pc

/-- Mutated per-thread parametric ring launch (`noBarA` or `noBarB`). -/
def negRingPTGeomLaunch (v : NegPTGeomVariant) (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ) : Launch (RingPTPC G) where
  cells := w
  reach := reach
  gridRank := fun _ => G.numRanks
  symm := isSymm
  abstractInitial := fun _ => 0
  roster := ptGeomRoster G T
  start := fun a =>
    match ptGeomWho? G T a with
    | some (.prod _ _ _)   => some .prodStore
    | some (.ring _ _ _)   => some (.rWaitFlag ⟨0, G.hChunks⟩)
    | none                 => none
  program := fun a =>
    match ptGeomWho? G T a with
    | some (.prod r ch p)    => prodProg G persist vals r ch p
    | some (.ring r pid thr) => negRingThrProg v G T hT r pid thr
    | none                   => idleProg G a

private theorem negLaunch_prog_prod (v G T hT persist reach w vals)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    (negRingPTGeomLaunch v G T hT persist reach w vals).program (prodAgent G r ch p) =
      prodProg G persist vals r ch p := by
  unfold negRingPTGeomLaunch; dsimp only
  rw [show prodAgent G r ch p = (PTGeomWho.prod (T := T) r ch p).agent from rfl, ptGeomWho?_agent]

private theorem negLaunch_prog_ring (v G T hT persist reach w vals)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) :
    (negRingPTGeomLaunch v G T hT persist reach w vals).program (ringThr G r pid thr) =
      negRingThrProg v G T hT r pid thr := by
  unfold negRingPTGeomLaunch; dsimp only
  rw [show ringThr G r pid thr = (PTGeomWho.ring r pid thr).agent from rfl, ptGeomWho?_agent]

private theorem negLaunch_initial_prod (v G T hT persist reach w vals s₀)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    ((negRingPTGeomLaunch v G T hT persist reach w vals).initial s₀).pc (prodAgent G r ch p) =
      some (.ready .prodStore) := by
  unfold Launch.initial negRingPTGeomLaunch; dsimp only
  rw [show prodAgent G r ch p = (PTGeomWho.prod (T := T) r ch p).agent from rfl, ptGeomWho?_agent]; rfl

private theorem negLaunch_initial_ring (v G T hT persist reach w vals s₀)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) :
    ((negRingPTGeomLaunch v G T hT persist reach w vals).initial s₀).pc (ringThr G r pid thr) =
      some (.ready (.rWaitFlag ⟨0, G.hChunks⟩)) := by
  unfold Launch.initial negRingPTGeomLaunch; dsimp only
  rw [show ringThr G r pid thr = (PTGeomWho.ring r pid thr).agent from rfl, ptGeomWho?_agent]; rfl

/-! ## 3. Trace Hygiene Invariant for Witness Prefix Constructions -/

private abbrev negBarVal {G : D4Geom} (c : Config (RingPTPC G)) (cnt : Counter) : Nat :=
  Counter.value (fun _ => 0) c.trace cnt

/-- Compact trace hygiene invariant for our two-rank (`r₀` vs `r₁ = ringPeer r₀`) race prefixes:
- `noInit`, `noDeliv`, `progOwner`
- Every rank-`r₁` event only releases/bumps `cntAddr r₁`, `flagAddr r₁`, `ctaBar r₁`, `rsCntAddr r₁`,
  or `symmSigAddr (ringPeer r₁)`.
- Every non-rank-`r₁` event only acquires/waits on `cntAddr r₀`, `flagAddr r₀`, or `rsCntAddr r₀`. -/
private structure NegTraceInv (G : D4Geom) (r₀ : Fin G.numRanks) (h : History) : Prop where
  noInit : ∀ a tr, (a, Event.initiate tr) ∉ h.filterMap Occurrence.event?
  noDeliv : ∀ o ∈ h, ∀ a t s, o ≠ .delivered a t s
  progOwner : ∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a
  r1Rel : ∀ o ∈ h, ∀ ax ex, o.event? = some (ax, ex) → o.owner.rankOf = (G.ringPeer r₀).val →
    (∀ c m, ex.releaseOf? = some (c, m) →
      (∃ ch, c = .word (G.cntAddr (G.ringPeer r₀) ch)) ∨
      (∃ ch, c = .word (G.flagAddr (G.ringPeer r₀) ch)) ∨
      (∃ pid, c = ctaBar G (G.ringPeer r₀) pid) ∨
      (∃ ch seg, c = .word (G.rsCntAddr (G.ringPeer r₀) ch seg)) ∨
      (∃ ch seg, c = .word (G.symmSigAddr (G.ringPeer (G.ringPeer r₀)) ch seg))) ∧
    (∀ b, ex.bump? = some b →
      (∃ ch, b.counter = .word (G.cntAddr (G.ringPeer r₀) ch)) ∨
      (∃ ch, b.counter = .word (G.flagAddr (G.ringPeer r₀) ch)) ∨
      (∃ pid, b.counter = ctaBar G (G.ringPeer r₀) pid) ∨
      (∃ ch seg, b.counter = .word (G.rsCntAddr (G.ringPeer r₀) ch seg)) ∨
      (∃ ch seg, b.counter = .word (G.symmSigAddr (G.ringPeer (G.ringPeer r₀)) ch seg)))
  otherAcq : ∀ o ∈ h, ∀ ay ey, o.event? = some (ay, ey) → o.owner.rankOf ≠ (G.ringPeer r₀).val →
    (∀ c m, ey.acquireOf? = some (c, m) →
      (∃ ch, c = .word (G.cntAddr r₀ ch)) ∨
      (∃ ch, c = .word (G.flagAddr r₀ ch)) ∨
      (∃ ch seg, c = .word (G.rsCntAddr r₀ ch seg)) ∨
      (∃ r' pid, r' ≠ G.ringPeer r₀ ∧ c = ctaBar G r' pid)) ∧
    (∀ c cmp n m, ey = .wait c cmp n m →
      (∃ ch, c = .word (G.flagAddr r₀ ch)))

private theorem negTraceInv_nil (G : D4Geom) (r₀ : Fin G.numRanks) : NegTraceInv G r₀ [] :=
  ⟨by simp, by simp, by simp, by simp, by simp⟩

private theorem negTraceInv_append_seg {G : D4Geom} {r₀ : Fin G.numRanks} {h : History}
    (ok : NegTraceInv G r₀ h) (a : Agent) (R W : Set Addr) :
    NegTraceInv G r₀ (h ++ [.segment a R W]) where
  noInit b tr hm := by
    rw [List.filterMap_append] at hm
    simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil] at hm
    exact ok.noInit b tr hm
  noDeliv o ho b t s := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.noDeliv o ho b t s
    · intro h; cases h
  progOwner o ho b hp := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.progOwner o ho b hp
    · simp [Occurrence.program?] at hp; subst hp; rfl
  r1Rel o ho ax ex hev hrk := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.r1Rel o ho ax ex hev hrk
    · simp [Occurrence.event?] at hev
  otherAcq o ho ay ey hev hrk := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.otherAcq o ho ay ey hev hrk
    · simp [Occurrence.event?] at hev

private theorem negTraceInv_append_issued {G : D4Geom} {r₀ : Fin G.numRanks} {h : History}
    (ok : NegTraceInv G r₀ h) {a : Agent} {em : Emission}
    (hact : em.actor = a) (hno : ∀ tr, em.event ≠ .initiate tr)
    (hr1 : a.rankOf = (G.ringPeer r₀).val →
      (∀ c m, em.event.releaseOf? = some (c, m) →
        (∃ ch, c = .word (G.cntAddr (G.ringPeer r₀) ch)) ∨
        (∃ ch, c = .word (G.flagAddr (G.ringPeer r₀) ch)) ∨
        (∃ pid, c = ctaBar G (G.ringPeer r₀) pid) ∨
        (∃ ch seg, c = .word (G.rsCntAddr (G.ringPeer r₀) ch seg)) ∨
        (∃ ch seg, c = .word (G.symmSigAddr (G.ringPeer (G.ringPeer r₀)) ch seg))) ∧
      (∀ b, em.event.bump? = some b →
        (∃ ch, b.counter = .word (G.cntAddr (G.ringPeer r₀) ch)) ∨
        (∃ ch, b.counter = .word (G.flagAddr (G.ringPeer r₀) ch)) ∨
        (∃ pid, b.counter = ctaBar G (G.ringPeer r₀) pid) ∨
        (∃ ch seg, b.counter = .word (G.rsCntAddr (G.ringPeer r₀) ch seg)) ∨
        (∃ ch seg, b.counter = .word (G.symmSigAddr (G.ringPeer (G.ringPeer r₀)) ch seg))))
    (hoth : a.rankOf ≠ (G.ringPeer r₀).val →
      (∀ c m, em.event.acquireOf? = some (c, m) →
        (∃ ch, c = .word (G.cntAddr r₀ ch)) ∨
        (∃ ch, c = .word (G.flagAddr r₀ ch)) ∨
        (∃ ch seg, c = .word (G.rsCntAddr r₀ ch seg)) ∨
        (∃ r' pid, r' ≠ G.ringPeer r₀ ∧ c = ctaBar G r' pid)) ∧
      (∀ c cmp n m, em.event = .wait c cmp n m →
        (∃ ch, c = .word (G.flagAddr r₀ ch)))) :
    NegTraceInv G r₀ (h ++ [.issued a em]) where
  noInit b tr hm := by
    rw [List.filterMap_append] at hm
    simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.mem_append,
      List.mem_singleton, Prod.mk.injEq] at hm
    rcases hm with hm | ⟨_, he⟩
    · exact ok.noInit b tr hm
    · exact hno tr he.symm
  noDeliv o ho b t s := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.noDeliv o ho b t s
    · intro h; cases h
  progOwner o ho b hp := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.progOwner o ho b hp
    · simp [Occurrence.program?] at hp; subst hp; simp [Occurrence.owner, hact]
  r1Rel o ho ax ex hev hrk := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.r1Rel o ho ax ex hev hrk
    · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      simp only [Occurrence.owner, hact] at hrk
      exact hr1 hrk
  otherAcq o ho ay ey hev hrk := by
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact ok.otherAcq o ho ay ey hev hrk
    · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      simp only [Occurrence.owner, hact] at hrk
      exact hoth hrk

private theorem negTraceInv_no_inFlight {G : D4Geom} {r₀ : Fin G.numRanks} {h : History}
    (ok : NegTraceInv G r₀ h) (p : Addr) : ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simp; intro he; exact ok.noInit x.1 t (he ▸ hx))
  omega

private theorem no_pendingFence_of_nil {s : Machine} (hp : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hp] at ho; cases ho)

/-- Key rank-disjointness corollary: `NegTraceInv` directly rules out `HB` from any rank-`r₁`
occurrence to any non-rank-`r₁` occurrence in `negRingPTGeomLaunch`! -/
private theorem not_hb_of_negTraceInv {v G T hT persist reach w vals} {h : History}
    {r₀ : Fin G.numRanks} {p : Addr} {i₁ i₂ : Nat} {o₁ o₂ : Occurrence}
    (ok : NegTraceInv G r₀ h)
    (hi₁ : h[i₁]? = some o₁) (hi₂ : h[i₂]? = some o₂)
    (h1 : o₁.owner.rankOf = (G.ringPeer r₀).val) (h2 : o₂.owner.rankOf ≠ (G.ringPeer r₀).val) :
    ¬ HB (negRingPTGeomLaunch v G T hT persist reach w vals) h p i₁ i₂ := by
  have hne_rk : (G.ringPeer r₀).val ≠ r₀.val := by
    have := G.ringPeer_ne_self r₀; exact fun h => this (Fin.ext h)
  have hcnt_disj : ∀ (c₁ c₂ : Counter),
      ((∃ ch, c₁ = .word (G.cntAddr (G.ringPeer r₀) ch)) ∨
       (∃ ch, c₁ = .word (G.flagAddr (G.ringPeer r₀) ch)) ∨
       (∃ pid, c₁ = ctaBar G (G.ringPeer r₀) pid) ∨
       (∃ ch seg, c₁ = .word (G.rsCntAddr (G.ringPeer r₀) ch seg)) ∨
       (∃ ch seg, c₁ = .word (G.symmSigAddr (G.ringPeer (G.ringPeer r₀)) ch seg))) →
      ((∃ ch, c₂ = .word (G.cntAddr r₀ ch)) ∨
       (∃ ch, c₂ = .word (G.flagAddr r₀ ch)) ∨
       (∃ ch seg, c₂ = .word (G.rsCntAddr r₀ ch seg)) ∨
       (∃ r' pid, r' ≠ G.ringPeer r₀ ∧ c₂ = ctaBar G r' pid)) →
      c₁ ≠ c₂ := by
    intro c₁ c₂ h₁ h₂ heq; subst heq
    rcases h₁ with ⟨ch₁, h₁⟩ | ⟨ch₁, h₁⟩ | ⟨pid₁, h₁⟩ | ⟨ch₁, seg₁, h₁⟩ | ⟨ch₁, seg₁, h₁⟩ <;>
    rcases h₂ with ⟨ch₂, h₂⟩ | ⟨ch₂, h₂⟩ | ⟨ch₂, seg₂, h₂⟩ | ⟨r', pid₂, hrne, h₂⟩ <;>
    (rw [h₁] at h₂; first
      | (simp only [ctaBar, reduceCtorEq] at h₂; done)
      | (obtain ⟨hr', _⟩ := ctaBar_inj h₂; exact hrne hr'.symm)
      | (have ha := Counter.word.inj h₂
         first
         | (have hr := congrArg Addr.region ha; simp [cntAddr, flagAddr, rsCntAddr, symmSigAddr] at hr; done)
         | (have hs := congrArg Addr.space ha; simp [cntAddr, flagAddr, rsCntAddr, Space.global.injEq] at hs; exact hne_rk hs)))
  apply not_hb_rank_closed hi₁ hi₂ h1 h2
    (fun o ho a hp => congrArg Agent.rankOf (ok.progOwner o ho a hp))
    ok.noDeliv
  · intro c members hrost a haM b hbM ha1
    obtain ⟨r', pid', _, rfl⟩ := ptGeomRoster_eq_some_iff.mp hrost
    simp only [ctaRoster, List.mem_ofFn] at haM hbM
    obtain ⟨t1, rfl⟩ := haM; obtain ⟨t2, rfl⟩ := hbM
    simp only [ringThr, ringCta, Agent.rankOf] at ha1 ⊢; exact ha1
  · intro x hx y hy ax ex ay ey hex hey hxr hyr
    obtain ⟨hrel, hbmp⟩ := ok.r1Rel x hx ax ex hex hxr
    obtain ⟨hacq, hwt⟩ := ok.otherAcq y hy ay ey hey hyr
    refine ⟨fun c m hre ⟨c', m1, m2, hre', haq', _⟩ => ?_, fun c amt m cmp n m' hbm hwy _ => ?_⟩
    · rw [hre] at hre'; cases hre'
      exact hcnt_disj c c (hrel c m hre) (hacq c m2 haq') rfl
    · obtain ⟨ch, hcw⟩ := hwt c cmp n m' hwy
      exact hcnt_disj c c (by
        have h1 := hbmp _ hbm; exact h1) (.inr (.inl ⟨ch, hcw⟩)) rfl

/-! ## 4. Atomic Building-Block Step Lemmas -/

private theorem prodStore_acc {v G T hT persist reach w vals} {r ch p} {s : DistState} {q : Addr}
    (hq : q ∈ (((negRingPTGeomLaunch v G T hT persist reach w vals).program (prodAgent G r ch p)).segment .prodStore).reads s ∪
              (((negRingPTGeomLaunch v G T hT persist reach w vals).program (prodAgent G r ch p)).segment .prodStore).writes s) :
    AccessibleAt (negRingPTGeomLaunch v G T hT persist reach w vals).symm (prodAgent G r ch p) q := by
  rw [negLaunch_prog_prod] at hq
  simp only [prodProg, prodStoreSeg, mkThreadGlobalSeg, Set.mem_union, Set.mem_empty_iff_false, false_or] at hq
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp hq
  rcases u with ⟨seg, t, slot, cl⟩
  rw [(decodeGemm_eq_some_iff.mp hu).1]
  simp [AccessibleAt, Accessible, gemmAddr, prodAgent, prodCta, Agent.rankOf]

private theorem ringCompute_acc {v G T hT persist reach w vals} {r pid thr ch rid} {s : DistState} {q : Addr}
    (hq : q ∈ (ringComputeSeg G T hT r pid thr ch rid).reads s ∪ (ringComputeSeg G T hT r pid thr ch rid).writes s) :
    AccessibleAt (negRingPTGeomLaunch v G T hT persist reach w vals).symm (ringThr G r pid thr) q := by
  simp only [ringComputeSeg, mkThreadGlobalSeg, Set.mem_union] at hq
  rcases hq with hr | hw
  · rcases hr with ⟨t, cl, slot, _, _, rfl⟩ | ⟨_, t, cl, _, _, rfl⟩
    · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
    · simp [AccessibleAt, Accessible, symmBufAddr, negRingPTGeomLaunch, isSymm]
  · change (if (rid.val + 1 == G.numRanks) = true then (decodeOutThr G T hT r ch pid thr q).isSome
            else (decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr q).isSome) = true at hw
    split_ifs at hw with hlast
    · obtain ⟨⟨t, cl⟩, hd⟩ := Option.isSome_iff_exists.mp hw
      rw [(decodeOutThr_eq_some_iff.mp hd).1]
      simp [AccessibleAt, Accessible, outAddr, ringThr, ringCta, Agent.rankOf]
    · obtain ⟨⟨t, cl⟩, hd⟩ := Option.isSome_iff_exists.mp hw
      rw [(decodeSymmBufThr_eq_some_iff.mp hd).1]
      simp [AccessibleAt, Accessible, symmBufAddr, negRingPTGeomLaunch, isSymm]

private theorem idle_acc_empty {c : Cta} {t : Nat} {s : DistState} {q : Addr}
    (hq : q ∈ (thrIdleSeg c t).reads s ∪ (thrIdleSeg c t).writes s) : False := by
  simp [thrIdleSeg, mkThreadGlobalSeg] at hq

private theorem thrIdleSeg_run (cta : Cta) (t : Nat) (s : DistState) :
    (thrIdleSeg cta t).run s = some s := by
  simp [thrIdleSeg, mkThreadGlobalSeg]

private theorem thrIdleSeg_reads (cta : Cta) (t : Nat) (s : DistState) :
    (thrIdleSeg cta t).reads s = ∅ := rfl

private theorem thrIdleSeg_writes (cta : Cta) (t : Nat) (s : DistState) :
    (thrIdleSeg cta t).writes s = ∅ := by
  ext a; simp [thrIdleSeg, mkThreadGlobalSeg]


private theorem negBarVal_append_seg {G : D4Geom} {c : Config (RingPTPC G)} {a R W cnt}
    {mem' pc'} :
    negBarVal ({ mem := mem', history := c.history ++ [Occurrence.segment a R W], pending := c.pending, pc := pc' } : Config (RingPTPC G)) cnt =
      negBarVal c cnt := by
  change Counter.value (fun _ => 0) ((c.history ++ [Occurrence.segment a R W]).filterMap Occurrence.event?) cnt = _
  rw [List.filterMap_append]; simp [Occurrence.event?, negBarVal]; rfl

private theorem negBarVal_append_issued {G : D4Geom} {c : Config (RingPTPC G)} {a em cnt}
    {mem' pc'} :
    negBarVal ({ mem := mem', history := c.history ++ [Occurrence.issued a em], pending := c.pending, pc := pc' } : Config (RingPTPC G)) cnt =
      match em.event.bump? with
      | some b => if b.counter = cnt then b.op.apply (negBarVal c cnt) b.amount else negBarVal c cnt
      | none   => negBarVal c cnt := by
  change Counter.value (fun _ => 0) ((c.history ++ [Occurrence.issued a em]).filterMap Occurrence.event?) cnt = _
  rw [List.filterMap_append]
  simp only [List.filterMap_cons, List.filterMap_nil, Occurrence.event?, Counter.value,
    List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases em.event.bump? <;> rfl

private theorem negBarVal_append_seg_issued {G : D4Geom} {c : Config (RingPTPC G)} {a₁ R W a₂ em cnt}
    {mem' pc'} :
    negBarVal ({ mem := mem', history := (c.history ++ [Occurrence.segment a₁ R W]) ++ [Occurrence.issued a₂ em], pending := c.pending, pc := pc' } : Config (RingPTPC G)) cnt =
      match em.event.bump? with
      | some b => if b.counter = cnt then b.op.apply (negBarVal c cnt) b.amount else negBarVal c cnt
      | none   => negBarVal c cnt := by
  change Counter.value (fun _ => 0)
    (((c.history ++ [Occurrence.segment a₁ R W]) ++ [Occurrence.issued a₂ em]).filterMap Occurrence.event?) cnt = _
  rw [List.filterMap_append, List.filterMap_append]
  simp only [List.filterMap_cons, List.filterMap_nil, Occurrence.event?, List.append_nil,
    Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases em.event.bump? <;> rfl

/-- Run all `G.numProdPerChunk` producers on `(r, ch₀)` (`r = r₀` or `r = ringPeer r₀`) so that
`flagAddr r ch₀ = .of .nat 1`, preserving all other cells (`flagAddr`, `rsCntAddr`, `symmSigAddr`,
`ctaBar` values) and all ring-thread cursors. -/
private theorem neg_run_prods {v G T hT persist reach w vals} {r₀ : Fin G.numRanks}
    (r : Fin G.numRanks) (hr : r = r₀ ∨ r = G.ringPeer r₀) (ch₀ : Fin G.nChunks)
    {c₀ : Config (RingPTPC G)}
    (hpc : ∀ p : Fin G.numProdPerChunk, c₀.pc (prodAgent G r ch₀ p) = some (.ready .prodStore))
    (hcnt0 : c₀.mem.cell (G.cntAddr r ch₀) = .of .nat 0)
    (hpend : c₀.pending = [])
    (hok : NegTraceInv G r₀ c₀.history) :
    ∃ sc cf, Run (negRingPTGeomLaunch v G T hT persist reach w vals) c₀ sc cf ∧
      cf.pending = [] ∧
      NegTraceInv G r₀ cf.history ∧
      (∀ r' pid', negBarVal cf (ctaBar G r' pid') = negBarVal c₀ (ctaBar G r' pid')) ∧
      (∀ r' pid' (thr' : Fin T), cf.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
      (∀ r' ch' p', r' ≠ r → cf.pc (prodAgent G r' ch' p') = c₀.pc (prodAgent G r' ch' p')) ∧
      cf.mem.cell (G.flagAddr r ch₀) = .of .nat 1 ∧
      (∀ addr : Addr, addr.region ≠ "gemm_out" → addr ≠ G.cntAddr r ch₀ → addr ≠ G.flagAddr r ch₀ →
        cf.mem.cell addr = c₀.mem.cell addr) := by
  let l := negRingPTGeomLaunch v G T hT persist reach w vals
  let Inv : Nat → Config (RingPTPC G) → Prop := fun k c =>
    c.pending = [] ∧
    NegTraceInv G r₀ c.history ∧
    (∀ r' pid', negBarVal c (ctaBar G r' pid') = negBarVal c₀ (ctaBar G r' pid')) ∧
    (∀ r' pid' (thr' : Fin T), c.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
    (∀ r' ch' p', r' ≠ r → c.pc (prodAgent G r' ch' p') = c₀.pc (prodAgent G r' ch' p')) ∧
    (∀ p : Fin G.numProdPerChunk, k ≤ p.val → c.pc (prodAgent G r ch₀ p) = some (.ready .prodStore)) ∧
    c.mem.cell (G.cntAddr r ch₀) = .of .nat k ∧
    (k = G.numProdPerChunk → c.mem.cell (G.flagAddr r ch₀) = .of .nat 1) ∧
    (∀ addr : Addr, addr.region ≠ "gemm_out" → addr ≠ G.cntAddr r ch₀ → addr ≠ G.flagAddr r ch₀ →
      c.mem.cell addr = c₀.mem.cell addr)
  obtain ⟨sc, cf, hrun, hfinal⟩ := run_for_nat (l := l) (n := G.numProdPerChunk) Inv (fun k hk c hI => by
    obtain ⟨hp, htr, hbv, hrpc, hppc, hpstay, hcntk, _, hmem⟩ := hI
    let p : Fin G.numProdPerChunk := ⟨k, hk⟩
    have hpc_p : c.pc (prodAgent G r ch₀ p) = some (.ready .prodStore) := hpstay p (le_refl k)
    -- Step A: prodStore segment
    let mem1 : DistState := { c.mem with cell := (fun a =>
      if (decodeGemm G r ch₀ p a).isSome then
        match decodeGemm G r ch₀ p a with
        | some (seg, t, slot, cl) => .of .fp16 (some (vals r seg t slot ch₀ cl))
        | none => c.mem.cell a
      else c.mem.cell a) }
    have hst1 : step l c (.agent (prodAgent G r ch₀ p)) _ :=
      step.segment hpc_p rfl (by rw [negLaunch_prog_prod]; rfl)
        (fun q hq => ⟨prodStore_acc hq, negTraceInv_no_inFlight htr q⟩)
        (show ((l.program (prodAgent G r ch₀ p)).segment .prodStore).run c.mem = some mem1 by
          rw [negLaunch_prog_prod]; rfl)
    let c1 : Config (RingPTPC G) :=
      { mem := mem1
        history := c.history ++ [.segment (prodAgent G r ch₀ p) ∅ ((prodStoreSeg G vals r ch₀ p).writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (prodAgent G r ch₀ p) (some (.waiting (cntRmwEm G r ch₀ p) [] (prodCntCont G))) }
    have hst1' : step l c (.agent (prodAgent G r ch₀ p)) c1 := by
      simpa only [c1, l, negLaunch_prog_prod, prodProg, prodStoreSeg, mkThreadGlobalSeg, Next.cursor] using hst1
    have htr1 : NegTraceInv G r₀ c1.history := negTraceInv_append_seg htr _ _ _
    have hmem1_non_gemm : ∀ addr : Addr, addr.region ≠ "gemm_out" → c1.mem.cell addr = c.mem.cell addr := by
      intro addr hne; dsimp only [c1, mem1]
      have hd : decodeGemm G r ch₀ p addr = none := by simp [decodeGemm, hne]
      simp [hd]
    -- Step B: cntRmwEm fire
    have hacc_cnt : (cntRmwEm G r ch₀ p).event.AccessibleBy l.symm (cntRmwEm G r ch₀ p).actor :=
      fun _ q _ hq => by simp [cntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, cntAddr, cntRmwEm, prodAgent, prodCta, Agent.rankOf]
    have hread_cnt : c1.count? l.initialCount (.word (G.cntAddr r ch₀)) = some k := by
      change (c1.mem.cell (G.cntAddr r ch₀)).readAs .nat = some k
      rw [hmem1_non_gemm _ (by simp [cntAddr]), hcntk]; exact MemCell.readAs_of_same .nat k
    have hst2 : step l c1 (.agent (prodAgent G r ch₀ p)) _ :=
      step.fire (h := cntRmwEm G r ch₀ p) (t := []) (k := prodCntCont G) (by simp only [c1, Function.update_self])
        (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
        (FireGroup.cons hacc_cnt (fun _ q _ _ => negTraceInv_no_inFlight htr1 q)
          (no_pendingFence_of_nil (s := c1.toMachine) hp _)
          (Fire.bump _ _ k (fun _ => hread_cnt)) (FireGroup.nil _))
    let c2 : Config (RingPTPC G) :=
      { mem := w.put c1.mem (G.cntAddr r ch₀) (.of .nat (k + 1))
        history := c1.history ++ [.issued (prodAgent G r ch₀ p) (cntRmwEm G r ch₀ p)]
        pending := c1.pending
        pc := Function.update c1.pc (prodAgent G r ch₀ p) (some (.ready (if k + 1 == G.numProdPerChunk then .prodSetFlag else .prodDone))) }
    have hst2' : step l c1 (.agent (prodAgent G r ch₀ p)) c2 := by
      simpa only [c2, l, negRingPTGeomLaunch, prodCntCont, MemCell.of, TileCarrier, cntRmwEm, SignalOp.apply, List.append_assoc, Function.update_idem] using hst2
    have htr2 : NegTraceInv G r₀ c2.history := negTraceInv_append_issued htr1 rfl (by simp [cntRmwEm])
      (fun hrk => by
        have hr1 : r = G.ringPeer r₀ := Fin.ext (by simpa [prodAgent, prodCta, Agent.rankOf] using hrk)
        subst hr1
        exact ⟨fun _ _ h => by simp [cntRmwEm, Event.releaseOf?] at h; exact .inl ⟨ch₀, h.1.symm⟩,
               fun _ h => by simp [cntRmwEm, Event.bump?] at h; subst h; exact .inl ⟨ch₀, rfl⟩⟩)
      (fun hrk => by
        have hr0 : r = r₀ := by
          rcases hr with h | h
          · exact h
          · exact (hrk (by simp [prodAgent, prodCta, Agent.rankOf, h])).elim
        subst hr0
        exact ⟨fun _ _ h => by simp [cntRmwEm, Event.acquireOf?] at h; exact .inl ⟨ch₀, h.1.symm⟩,
               fun _ _ _ _ h => by simp [cntRmwEm] at h⟩)
    have hbv2 : ∀ r' pid', negBarVal c2 (ctaBar G r' pid') = negBarVal c₀ (ctaBar G r' pid') := fun r' pid' => by
      dsimp only [c2]; rw [negBarVal_append_issued]; simp only [cntRmwEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
      dsimp only [c1]; rw [negBarVal_append_seg]; exact hbv r' pid'
    by_cases hlast : k + 1 = G.numProdPerChunk
    · -- Last producer: also run prodSetFlag + flagSetEm!
      have hpc2 : c2.pc (prodAgent G r ch₀ p) = some (.ready .prodSetFlag) := by
        simp [c2, Function.update_self, hlast]
      have hst3 : step l c2 (.agent (prodAgent G r ch₀ p)) _ :=
        step.segment hpc2 rfl (by rw [negLaunch_prog_prod]; rfl)
          (fun q hq => by rw [negLaunch_prog_prod] at hq; exact (idle_acc_empty hq).elim)
          (by rw [negLaunch_prog_prod]; exact thrIdleSeg_run _ _ _)
      let c3 : Config (RingPTPC G) :=
        { mem := c2.mem
          history := c2.history ++ [.segment (prodAgent G r ch₀ p) ∅ ∅]
          pending := c2.pending
          pc := Function.update c2.pc (prodAgent G r ch₀ p) (some (.waiting (flagSetEm G persist r ch₀ p) [] (fun _ => .prodResetCnt))) }
      have hst3' : step l c2 (.agent (prodAgent G r ch₀ p)) c3 := by
        simpa only [c3, l, negLaunch_prog_prod, prodProg, thrIdleSeg_reads, thrIdleSeg_writes, Next.cursor] using hst3
      have htr3 : NegTraceInv G r₀ c3.history := negTraceInv_append_seg htr2 _ _ _
      have hacc_fl : (flagSetEm G persist r ch₀ p).event.AccessibleBy l.symm (flagSetEm G persist r ch₀ p).actor :=
        fun _ q _ hq => by simp [flagSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, flagAddr, flagSetEm, prodAgent, prodCta, Agent.rankOf]
      have hst4 : step l c3 (.agent (prodAgent G r ch₀ p)) _ :=
        step.fire (h := flagSetEm G persist r ch₀ p) (t := []) (k := fun _ => .prodResetCnt) (by simp only [c3, Function.update_self])
          (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
          (FireGroup.cons hacc_fl (fun _ q _ _ => negTraceInv_no_inFlight htr3 q)
            (no_pendingFence_of_nil (s := c3.toMachine) hp _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))
      let c4 : Config (RingPTPC G) :=
        { mem := w.put c3.mem (G.flagAddr r ch₀) (.of .nat 1)
          history := c3.history ++ [.issued (prodAgent G r ch₀ p) (flagSetEm G persist r ch₀ p)]
          pending := c3.pending
          pc := Function.update c3.pc (prodAgent G r ch₀ p) (some (.ready .prodResetCnt)) }
      have hst4' : step l c3 (.agent (prodAgent G r ch₀ p)) c4 := by
        simpa only [c4, l, negRingPTGeomLaunch, flagSetEm, SignalOp.apply, List.append_assoc, Function.update_idem] using hst4
      have htr4 : NegTraceInv G r₀ c4.history := negTraceInv_append_issued htr3 rfl (by simp [flagSetEm])
        (fun hrk => by
          have hr1 : r = G.ringPeer r₀ := Fin.ext (by simpa [prodAgent, prodCta, Agent.rankOf] using hrk)
          subst hr1
          exact ⟨fun _ _ h => by simp [flagSetEm, Event.releaseOf?] at h; exact .inr (.inl ⟨ch₀, h.1.symm⟩),
                 fun _ h => by simp [flagSetEm, Event.bump?] at h; subst h; exact .inr (.inl ⟨ch₀, rfl⟩)⟩)
        (fun _ => ⟨fun _ _ h => by simp [flagSetEm, Event.acquireOf?] at h,
                   fun _ _ _ _ h => by simp [flagSetEm] at h⟩)
      refine ⟨[_, _, _, _], c4, .cons hst1' (.cons hst2' (.cons hst3' (.cons hst4' (.nil _)))),
        hp, htr4, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro r' pid'; dsimp only [c4]; rw [negBarVal_append_issued]
        simp only [flagSetEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
        dsimp only [c3]; rw [negBarVal_append_seg]; exact hbv2 r' pid'
      · intro r' pid' thr'; simp only [c4, c3, c2, c1, Function.update_of_ne (prodAgent_ne_ringThr r ch₀ p r' pid' thr').symm]; exact hrpc r' pid' thr'
      · intro r' ch' p' hne; simp only [c4, c3, c2, c1, Function.update_of_ne (fun h => hne (prodAgent_inj h).1)]; exact hppc r' ch' p' hne
      · intro p' hp'; have := p'.isLt; omega
      · dsimp only [c4, c3, c2]
        rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this), w.read_same]
      · intro _; exact w.read_same _ _ _
      · intro addr hg hnc hnf; dsimp only [c4, c3, c2]
        rw [w.read_other _ _ _ _ hnf, w.read_other _ _ _ _ hnc, hmem1_non_gemm addr hg]; exact hmem addr hg hnc hnf
    · refine ⟨[_, _], c2, .cons hst1' (.cons hst2' (.nil _)),
        hp, htr2, hbv2, ?_, ?_, ?_, ?_, fun h => (hlast h).elim, ?_⟩
      · intro r' pid' thr'; simp only [c2, c1, Function.update_of_ne (prodAgent_ne_ringThr r ch₀ p r' pid' thr').symm]; exact hrpc r' pid' thr'
      · intro r' ch' p' hne; simp only [c2, c1, Function.update_of_ne (fun h => hne (prodAgent_inj h).1)]; exact hppc r' ch' p' hne
      · intro p' hp'
        have hne : prodAgent G r ch₀ p' ≠ prodAgent G r ch₀ p := fun h => by
          have := (prodAgent_inj h).2.2; have := congrArg Fin.val this; dsimp only [p] at this; omega
        simp only [c2, c1, Function.update_of_ne hne]; exact hpstay p' (by omega)
      · exact w.read_same _ _ _
      · intro addr hg hnc hnf; dsimp only [c2]
        rw [w.read_other _ _ _ _ hnc, hmem1_non_gemm addr hg]; exact hmem addr hg hnc hnf)
    ⟨hpend, hok, fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ _ => rfl, fun p _ => hpc p,
     hcnt0, fun h => by have := G.hProd; omega, fun _ _ _ _ => rfl⟩
  exact ⟨sc, cf, hrun, hfinal.1, hfinal.2.1, hfinal.2.2.1, hfinal.2.2.2.1, hfinal.2.2.2.2.1,
    hfinal.2.2.2.2.2.2.2.1 rfl, hfinal.2.2.2.2.2.2.2.2⟩

/-- Run a single idle segment + single emission fire for ring thread `(r, pid, thr)` from `pc` to `pc'`. -/
private theorem neg_ring_step_idle_fire {v G T hT persist reach w vals} {r₀ : Fin G.numRanks}
    {c : Config (RingPTPC G)} {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T}
    {pc pc' : RingPTPC G} {em : Emission} {cont : List (Option MemCell) → RingPTPC G}
    {mem' : DistState} {val : Option MemCell}
    (hpc : c.pc (ringThr G r pid thr) = some (.ready pc))
    (hseg : (negRingThrProg v G T hT r pid thr).segment pc = thrIdleSeg (ringCta G r pid) thr.val)
    (hnext : negRingNext v G T r pid thr pc = .emitGroup em [] cont)
    (hcont : cont [val] = pc')
    (hact : em.actor = ringThr G r pid thr)
    (hacc : em.event.AccessibleBy (negRingPTGeomLaunch v G T hT persist reach w vals).symm em.actor)
    (hpend : c.pending = [])
    (hok : NegTraceInv G r₀ c.history)
    (hfire : Fire (negRingPTGeomLaunch v G T hT persist reach w vals)
      ⟨c.mem, c.history ++ [.segment (ringThr G r pid thr) ∅ ∅], c.pending⟩ em mem' c.pending val) :
    ∃ sc c', Run (negRingPTGeomLaunch v G T hT persist reach w vals) c sc c' ∧
      c' = { mem := mem'
             history := (c.history ++ [.segment (ringThr G r pid thr) ∅ ∅]) ++ [.issued (ringThr G r pid thr) em]
             pending := c.pending
             pc := Function.update c.pc (ringThr G r pid thr) (some (.ready pc')) } := by
  let l := negRingPTGeomLaunch v G T hT persist reach w vals
  have hseg' : (l.program (ringThr G r pid thr)).segment pc = thrIdleSeg (ringCta G r pid) thr.val := by
    rw [negLaunch_prog_ring]; exact hseg
  have hnext' : ((l.program (ringThr G r pid thr)).next pc c.mem).cursor = some (.waiting em [] cont) := by
    rw [negLaunch_prog_ring]; dsimp only [negRingThrProg]; rw [hnext]; rfl
  have hst1 : step l c (.agent (ringThr G r pid thr)) _ :=
    step.segment hpc rfl (by rw [hseg']; rfl)
      (fun q hq => by rw [hseg'] at hq; exact (idle_acc_empty hq).elim)
      (by rw [hseg']; exact thrIdleSeg_run _ _ _)
  let c1 : Config (RingPTPC G) :=
    { mem := c.mem
      history := c.history ++ [.segment (ringThr G r pid thr) ∅ ∅]
      pending := c.pending
      pc := Function.update c.pc (ringThr G r pid thr) (some (.waiting em [] cont)) }
  have hst1' : step l c (.agent (ringThr G r pid thr)) c1 := by
    simpa only [c1, hseg', hnext', thrIdleSeg_reads, thrIdleSeg_writes] using hst1
  have htr1 : NegTraceInv G r₀ c1.history := negTraceInv_append_seg hok _ _ _
  have hst2 : step l c1 (.agent (ringThr G r pid thr)) _ :=
    step.fire (h := em) (t := []) (k := cont) (by simp only [c1, Function.update_self])
      (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; exact hact)
      (FireGroup.cons hacc (fun _ q _ _ => negTraceInv_no_inFlight htr1 q)
        (no_pendingFence_of_nil (s := c1.toMachine) hpend _) hfire (FireGroup.nil _))
  refine ⟨[_, _], _, .cons hst1' (.cons hst2 (.nil _)), ?_⟩
  simp [c1, hcont, Function.update_idem]

/-- Run `rCompute ch rid` segment + its emission (`barArrEm` for `noBarA`, `fenceEm` for `noBarB`)
for ring thread `(r, pid, thr)`. -/
private theorem neg_ring_step_compute_fire {v G T hT persist reach w vals} {r₀ : Fin G.numRanks}
    {c : Config (RingPTPC G)} {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T}
    {ch : Fin G.nChunks} {rid : Fin G.numRanks}
    (hpc : c.pc (ringThr G r pid thr) = some (.ready (.rCompute ch rid)))
    (hpend : c.pending = [])
    (hok : NegTraceInv G r₀ c.history) :
    ∃ sc c' mem1, Run (negRingPTGeomLaunch v G T hT persist reach w vals) c sc c' ∧
      (∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" → mem1.cell addr = c.mem.cell addr) ∧
      c'.mem = mem1 ∧
      c'.pending = [] ∧
      NegTraceInv G r₀ c'.history ∧
      (∀ r' pid', negBarVal c' (ctaBar G r' pid') =
        if v = .noBarA ∧ r' = r ∧ pid' = pid then negBarVal c (ctaBar G r' pid') + 1
        else negBarVal c (ctaBar G r' pid')) ∧
      (∀ a, a ≠ ringThr G r pid thr → c'.pc a = c.pc a) ∧
      c'.pc (ringThr G r pid thr) = some (.ready (match v with
        | .noBarA => .rBarBWait ch rid
        | .noBarB => if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid)) := by
  let l := negRingPTGeomLaunch v G T hT persist reach w vals
  let seg := ringComputeSeg G T hT r pid thr ch rid
  obtain ⟨mem1, hrun1⟩ : ∃ m, seg.run c.mem = some m := ⟨_, rfl⟩
  have hmem1 : ∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" →
      mem1.cell addr = c.mem.cell addr := by
    intro addr ho hs
    simp only [seg, ringComputeSeg, mkThreadGlobalSeg, Option.some.injEq] at hrun1
    subst hrun1
    have h1 : decodeOutThr G T hT r ch pid thr addr = none := by simp [decodeOutThr, ho]
    have h2 : decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr addr = none := by
      simp [decodeSymmBufThr, hs]
    simp [h1, h2]
  have hst1 : step l c (.agent (ringThr G r pid thr)) _ :=
    step.segment hpc rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun q hq => by rw [negLaunch_prog_ring] at hq; exact ⟨ringCompute_acc hq, negTraceInv_no_inFlight hok q⟩)
      (by rw [negLaunch_prog_ring]; exact hrun1)
  cases v with
  | noBarA =>
    let c1 : Config (RingPTPC G) :=
      { mem := mem1
        history := c.history ++ [.segment (ringThr G r pid thr) (seg.reads c.mem) (seg.writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (ringThr G r pid thr) (some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarBWait ch rid))) }
    have hst1' : step l c (.agent (ringThr G r pid thr)) c1 := by
      simpa only [c1, seg, l, negLaunch_prog_ring, negRingThrProg, negRingNext, Next.cursor] using hst1
    have htr1 : NegTraceInv G r₀ c1.history := negTraceInv_append_seg hok _ _ _
    have hst2 : step l c1 (.agent (ringThr G r pid thr)) _ :=
      step.fire (h := barArrEm G r pid thr) (t := []) (k := fun _ => .rBarBWait ch rid) (by simp only [c1, Function.update_self])
        (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
        (FireGroup.cons (fun _ _ _ hq => by simp [barArrEm, Event.accesses, Bump.accesses, ctaBar] at hq)
          (fun _ q _ _ => negTraceInv_no_inFlight htr1 q) (no_pendingFence_of_nil (s := c1.toMachine) hpend _)
          (Fire.bump _ _ (negBarVal c1 (ctaBar G r pid)) (fun _ => rfl)) (FireGroup.nil _))
    let c2 : Config (RingPTPC G) :=
      { mem := mem1
        history := c1.history ++ [.issued (ringThr G r pid thr) (barArrEm G r pid thr)]
        pending := c1.pending
        pc := Function.update c1.pc (ringThr G r pid thr) (some (.ready (.rBarBWait ch rid))) }
    have hst2' : step l c1 (.agent (ringThr G r pid thr)) c2 := by
      simpa only [c2, barArrEm, ctaBar, List.append_assoc, Function.update_idem] using hst2
    have htr2 : NegTraceInv G r₀ c2.history := negTraceInv_append_issued htr1 rfl (by simp [barArrEm])
      (fun hrk => by
        have hr1 : r = G.ringPeer r₀ := Fin.ext (by simpa [ringThr, ringCta, Agent.rankOf] using hrk)
        subst hr1
        exact ⟨fun _ _ h => by simp [barArrEm, Event.releaseOf?] at h; exact .inr (.inr (.inl ⟨pid, h.1.symm⟩)),
               fun _ h => by simp [barArrEm, Event.bump?] at h; subst h; exact .inr (.inr (.inl ⟨pid, rfl⟩))⟩)
      (fun hrk => ⟨fun _ _ h => by
                     simp [barArrEm, Event.acquireOf?] at h
                     exact .inr (.inr (.inr ⟨r, pid, fun heq => hrk (by simp [ringThr, ringCta, Agent.rankOf, heq]), h.1.symm⟩)),
                   fun _ _ _ _ h => (by simp [barArrEm] at h)⟩)
    refine ⟨[_, _], c2, mem1, .cons hst1' (.cons hst2' (.nil _)), hmem1, rfl, hpend, htr2, ?_, ?_, by simp [c2, Function.update_self]⟩
    · intro r' pid'; dsimp only [c2]; rw [negBarVal_append_issued]
      simp only [barArrEm, Event.bump?, SignalOp.apply]
      dsimp only [c1]; rw [negBarVal_append_seg]
      by_cases h : r' = r ∧ pid' = pid
      · obtain ⟨rfl, rfl⟩ := h; simp
      · have hne : ctaBar G r pid ≠ ctaBar G r' pid' := fun he => by obtain ⟨rfl, rfl⟩ := ctaBar_inj he; exact h ⟨rfl, rfl⟩
        simp [h, hne]
    · intro a hne; simp [c2, c1, Function.update_of_ne hne]
  | noBarB =>
    let nextP := if thr.val == 0 then RingPTPC.rRsRmw ch rid else .rBarCArr ch rid
    let c1 : Config (RingPTPC G) :=
      { mem := mem1
        history := c.history ++ [.segment (ringThr G r pid thr) (seg.reads c.mem) (seg.writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (ringThr G r pid thr) (some (.waiting (fenceEm G r pid thr) [] (fun _ => nextP))) }
    have hst1' : step l c (.agent (ringThr G r pid thr)) c1 := by
      simpa only [c1, seg, nextP, l, negLaunch_prog_ring, negRingThrProg, negRingNext, Next.cursor] using hst1
    have htr1 : NegTraceInv G r₀ c1.history := negTraceInv_append_seg hok _ _ _
    have hst2 : step l c1 (.agent (ringThr G r pid thr)) _ :=
      step.fire (h := fenceEm G r pid thr) (t := []) (k := fun _ => nextP) (by simp only [c1, Function.update_self])
        (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
        (FireGroup.cons (fun _ _ _ hq => by simp [fenceEm, Event.accesses] at hq)
          (fun _ q _ _ => negTraceInv_no_inFlight htr1 q) (no_pendingFence_of_nil (s := c1.toMachine) hpend _)
          (Fire.fence _ _) (FireGroup.nil _))
    let c2 : Config (RingPTPC G) :=
      { mem := mem1
        history := c1.history ++ [.issued (ringThr G r pid thr) (fenceEm G r pid thr)]
        pending := c1.pending
        pc := Function.update c1.pc (ringThr G r pid thr) (some (.ready nextP)) }
    have hst2' : step l c1 (.agent (ringThr G r pid thr)) c2 := by
      simpa only [c2, fenceEm, List.append_assoc, Function.update_idem] using hst2
    have htr2 : NegTraceInv G r₀ c2.history := negTraceInv_append_issued htr1 rfl (by simp [fenceEm])
      (fun _ => ⟨fun _ _ h => by simp [fenceEm, Event.releaseOf?] at h,
                 fun _ h => by simp [fenceEm, Event.bump?] at h⟩)
      (fun _ => ⟨fun _ _ h => by simp [fenceEm, Event.acquireOf?] at h,
                 fun _ _ _ _ h => by simp [fenceEm] at h⟩)
    refine ⟨[_, _], c2, mem1, .cons hst1' (.cons hst2' (.nil _)), hmem1, rfl, hpend, htr2, ?_, ?_, by simp [c2, nextP, Function.update_self]⟩
    · intro r' pid'; dsimp only [c2]; rw [negBarVal_append_issued]; simp only [fenceEm, Event.bump?, reduceCtorEq, false_and, ↓reduceIte]
      dsimp only [c1]; rw [negBarVal_append_seg]
    · intro a hne; simp [c2, c1, Function.update_of_ne hne]

/-- Run thread `0` of `(r, pid)` through `rRsRmw ch rid` (and `rFence` + `rSignal` if `old + 1 = G.numRingCtas`),
reaching `rBarCArr ch rid`. Works for both `r = r₀` and `r = ringPeer r₀`. -/
private theorem neg_ring_step_rsRmw {v G T hT persist reach w vals} {r₀ : Fin G.numRanks}
    {c : Config (RingPTPC G)} {r : Fin G.numRanks} (hr : r = r₀ ∨ r = G.ringPeer r₀)
    {pid : Fin G.numRingCtas} {ch : Fin G.nChunks} {rid : Fin G.numRanks} {old : Nat}
    (hpc : c.pc (ringThr G r pid (thr0 hT)) = some (.ready (.rRsRmw ch rid)))
    (hcnt : c.mem.cell (G.rsCntAddr r ch (G.ringSegment r rid)) = .of .nat old)
    (hpend : c.pending = [])
    (hok : NegTraceInv G r₀ c.history) :
    ∃ sc c', Run (negRingPTGeomLaunch v G T hT persist reach w vals) c sc c' ∧
      c'.pending = [] ∧
      NegTraceInv G r₀ c'.history ∧
      (∀ r' pid', negBarVal c' (ctaBar G r' pid') = negBarVal c (ctaBar G r' pid')) ∧
      (∀ a, a ≠ ringThr G r pid (thr0 hT) → c'.pc a = c.pc a) ∧
      c'.pc (ringThr G r pid (thr0 hT)) = some (.ready (.rBarCArr ch rid)) ∧
      c'.mem.cell (G.rsCntAddr r ch (G.ringSegment r rid)) = .of .nat (old + 1) ∧
      (old + 1 = G.numRingCtas → c'.mem.cell (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) = .of .nat 1) ∧
      (∀ addr, addr ≠ G.rsCntAddr r ch (G.ringSegment r rid) →
        addr ≠ G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid) →
        c'.mem.cell addr = c.mem.cell addr) := by
  let l := negRingPTGeomLaunch v G T hT persist reach w vals
  have hacc_rmw : (rsCntRmwEm G r pid (thr0 hT) ch rid).event.AccessibleBy l.symm (rsCntRmwEm G r pid (thr0 hT) ch rid).actor :=
    fun _ q _ hq => by simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, rsCntAddr, rsCntRmwEm, ringThr, ringCta, Agent.rankOf]
  have hread : (⟨c.mem, c.history ++ [.segment (ringThr G r pid (thr0 hT)) ∅ ∅], c.pending⟩ : Machine).count? l.initialCount
      (.word (G.rsCntAddr r ch (G.ringSegment r rid))) = some old := by
    change (c.mem.cell _).readAs .nat = some old; rw [hcnt]; exact MemCell.readAs_of_same .nat old
  obtain ⟨sc1, c1, hr1, hc1⟩ := neg_ring_step_idle_fire (v := v) (G := G) (T := T) (hT := hT)
    (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
    hpc rfl rfl (pc' := if old + 1 == G.numRingCtas then .rFence ch rid else .rBarCArr ch rid)
    (by simp [rsCntCont, MemCell.of, TileCarrier]) rfl hacc_rmw hpend hok (Fire.bump _ _ old (fun _ => hread))
  have htr1 : NegTraceInv G r₀ c1.history := by
    rw [hc1]
    refine negTraceInv_append_issued (negTraceInv_append_seg hok _ _ _) rfl (by simp [rsCntRmwEm])
      (fun hrk => by
        have hreq : r = G.ringPeer r₀ := Fin.ext (by simpa [ringThr, ringCta, Agent.rankOf] using hrk)
        subst hreq
        exact ⟨fun _ _ h => by simp [rsCntRmwEm, Event.releaseOf?] at h; exact .inr (.inr (.inr (.inl ⟨ch, G.ringSegment (G.ringPeer r₀) rid, h.1.symm⟩))),
               fun _ h => by simp [rsCntRmwEm, Event.bump?] at h; subst h; exact .inr (.inr (.inr (.inl ⟨ch, G.ringSegment (G.ringPeer r₀) rid, rfl⟩)))⟩)
      (fun hrk => by
        have hreq : r = r₀ := by
          rcases hr with h | h
          · exact h
          · exact (hrk (by simp [ringThr, ringCta, Agent.rankOf, h])).elim
        subst r
        exact ⟨fun _ _ h => by simp [rsCntRmwEm, Event.acquireOf?] at h; exact .inr (.inr (.inl ⟨ch, G.ringSegment r₀ rid, h.1.symm⟩)),
               fun _ _ _ _ h => by simp [rsCntRmwEm] at h⟩)
  have hbv1 : ∀ r' pid', negBarVal c1 (ctaBar G r' pid') = negBarVal c (ctaBar G r' pid') := fun r' pid' => by
    rw [hc1, negBarVal_append_seg_issued]; simp only [rsCntRmwEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
  by_cases hlast : old + 1 = G.numRingCtas
  · -- Last CTA: also run rFence + rSignal
    have hpc1 : c1.pc (ringThr G r pid (thr0 hT)) = some (.ready (.rFence ch rid)) := by
      rw [hc1]; simp [Function.update_self, hlast]
    obtain ⟨sc2, c2, hr2, hc2⟩ := neg_ring_step_idle_fire (v := v) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      hpc1 rfl rfl rfl rfl (fun _ _ _ hq => by simp [fenceEm, Event.accesses] at hq) (by rw [hc1]; exact hpend) htr1 (Fire.fence _ _)
    have htr2 : NegTraceInv G r₀ c2.history := by
      rw [hc2]
      exact negTraceInv_append_issued (negTraceInv_append_seg htr1 _ _ _) rfl (by simp [fenceEm])
        (fun _ => ⟨fun _ _ h => by simp [fenceEm, Event.releaseOf?] at h, fun _ h => by simp [fenceEm, Event.bump?] at h⟩)
        (fun _ => ⟨fun _ _ h => by simp [fenceEm, Event.acquireOf?] at h, fun _ _ _ _ h => by simp [fenceEm] at h⟩)
    have hpc2 : c2.pc (ringThr G r pid (thr0 hT)) = some (.ready (.rSignal ch rid)) := by
      rw [hc2]; simp [Function.update_self]
    have hacc_sig : (sigSetEm G r pid (thr0 hT) ch rid).event.AccessibleBy l.symm (sigSetEm G r pid (thr0 hT) ch rid).actor :=
      fun _ q _ hq => by simp [sigSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, l, negRingPTGeomLaunch, isSymm, symmSigAddr]
    obtain ⟨sc3, c3, hr3, hc3⟩ := neg_ring_step_idle_fire (v := v) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      hpc2 rfl rfl rfl rfl hacc_sig (by rw [hc2, hc1]; exact hpend) htr2 (Fire.bump _ _ 0 (fun h => by cases h))
    have htr3 : NegTraceInv G r₀ c3.history := by
      rw [hc3]
      refine negTraceInv_append_issued (negTraceInv_append_seg htr2 _ _ _) rfl (by simp [sigSetEm])
        (fun hrk => by
          have hreq : r = G.ringPeer r₀ := Fin.ext (by simpa [ringThr, ringCta, Agent.rankOf] using hrk)
          subst hreq
          exact ⟨fun _ _ h => by simp [sigSetEm, Event.releaseOf?] at h; exact negOrR2 (.inr (.inr ⟨ch, G.ringSegment (G.ringPeer r₀) rid, h.1.symm⟩)),
                 fun _ h => by simp [sigSetEm, Event.bump?] at h; subst h; exact negOrR2 (.inr (.inr ⟨ch, G.ringSegment (G.ringPeer r₀) rid, rfl⟩))⟩)
        (fun _ => ⟨fun _ _ h => by simp [sigSetEm, Event.acquireOf?] at h, fun _ _ _ _ h => by simp [sigSetEm] at h⟩)
    refine ⟨sc1 ++ sc2 ++ sc3, c3, run_trans (run_trans hr1 hr2) hr3,
      by rw [hc3, hc2, hc1]; exact hpend, htr3, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro r' pid'
      have hbv2 : negBarVal c2 (ctaBar G r' pid') = negBarVal c1 (ctaBar G r' pid') := by
        rw [hc2, negBarVal_append_seg_issued]; simp only [fenceEm, Event.bump?]
      have hbv3 : negBarVal c3 (ctaBar G r' pid') = negBarVal c2 (ctaBar G r' pid') := by
        rw [hc3, negBarVal_append_seg_issued]; simp only [sigSetEm, Event.bump?, ctaBar, reduceCtorEq, ↓reduceIte]
      rw [hbv3, hbv2, hbv1]
    · intro a hne; rw [hc3, hc2, hc1]; simp [Function.update_of_ne hne]
    · rw [hc3]; simp [Function.update_self]
    · rw [hc3, hc2, hc1]; dsimp only
      change (w.put (w.put c.mem (G.rsCntAddr r ch (G.ringSegment r rid)) (.of .nat (old + 1)))
        (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (.of .nat 1)).cell (G.rsCntAddr r ch (G.ringSegment r rid)) = _
      rw [w.read_other _ _ _ _ (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, symmSigAddr] at this), w.read_same]
    · intro _; rw [hc3, hc2, hc1]; dsimp only
      change (w.put (w.put c.mem (G.rsCntAddr r ch (G.ringSegment r rid)) (.of .nat (old + 1)))
        (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (.of .nat 1)).cell (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) = _
      exact w.read_same _ _ _
    · intro addr h1 h2; rw [hc3, hc2, hc1]; dsimp only
      change (w.put (w.put c.mem (G.rsCntAddr r ch (G.ringSegment r rid)) (.of .nat (old + 1)))
        (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid)) (.of .nat 1)).cell addr = _
      rw [w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h1]
  · refine ⟨sc1, c1, hr1, by rw [hc1]; exact hpend, htr1, hbv1,
      fun a hne => by rw [hc1]; simp [Function.update_of_ne hne],
      by rw [hc1]; simp [Function.update_self, hlast],
      by rw [hc1]; change (w.put c.mem _ (.of .nat (old + 1))).cell _ = _; exact w.read_same _ _ _,
      fun h => (hlast h).elim,
      fun addr h1 _ => by rw [hc1]; change (w.put c.mem _ (.of .nat (old + 1))).cell addr = _; exact w.read_other _ _ _ _ h1⟩

/-! ## 5. Helper: Run All `T` Threads of `(r₁, pid₀)` Through Barrier Arr/Wait Rounds -/

/-- Run all `T` threads of `(r₁, pid₀)` through `rWaitFlag ch₀` → `rCompute ch₀ rid0` →
(Barrier B if `noBarA`) → `rRsRmw` (thr 0) → `rBarCArr` (`barVal = 2*T` for `noBarA`, `1*T` for `noBarB`). -/
private theorem neg_run_r1_round0 {v G T hT persist reach w vals}
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numRingCtas}
    {c₀ : Config (RingPTPC G)}
    (hpc : ∀ thr : Fin T, c₀.pc (ringThr G (G.ringPeer r₀) pid₀ thr) = some (.ready (.rWaitFlag ⟨0, G.hChunks⟩)))
    (hfl1 : c₀.mem.cell (G.flagAddr (G.ringPeer r₀) ⟨0, G.hChunks⟩) = .of .nat 1)
    (hrsc0 : c₀.mem.cell (G.rsCntAddr (G.ringPeer r₀) ⟨0, G.hChunks⟩ (G.ringSegment (G.ringPeer r₀) ⟨0, G.numRanks_pos⟩)) = .of .nat 0)
    (hb0 : negBarVal c₀ (ctaBar G (G.ringPeer r₀) pid₀) = 0)
    (hpend : c₀.pending = [])
    (hok : NegTraceInv G r₀ c₀.history) :
    ∃ sc cf, Run (negRingPTGeomLaunch v G T hT persist reach w vals) c₀ sc cf ∧
      cf.pending = [] ∧
      NegTraceInv G r₀ cf.history ∧
      negBarVal cf (ctaBar G (G.ringPeer r₀) pid₀) = (if v = .noBarA then 2 * T else T) ∧
      (∀ thr : Fin T, cf.pc (ringThr G (G.ringPeer r₀) pid₀ thr) = some (.ready (.rBarCWait ⟨0, G.hChunks⟩ ⟨0, G.numRanks_pos⟩))) ∧
      (∀ r' pid' (thr' : Fin T), r' ≠ G.ringPeer r₀ → cf.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
      (∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" →
        addr ≠ G.rsCntAddr (G.ringPeer r₀) ⟨0, G.hChunks⟩ (G.ringSegment (G.ringPeer r₀) ⟨0, G.numRanks_pos⟩) →
        addr ≠ G.symmSigAddr (G.ringPeer (G.ringPeer r₀)) ⟨0, G.hChunks⟩ (G.ringSegment (G.ringPeer r₀) ⟨0, G.numRanks_pos⟩) →
        cf.mem.cell addr = c₀.mem.cell addr) := by
  let l := negRingPTGeomLaunch v G T hT persist reach w vals
  let r₁ := G.ringPeer r₀
  let ch₀ : Fin G.nChunks := ⟨0, G.hChunks⟩
  let rid0 : Fin G.numRanks := ⟨0, G.numRanks_pos⟩
  -- Phase 1: all T threads run rWaitFlag + rCompute (for noBarA: barVal += T; for noBarB: barVal stays 0)
  let Inv1 : Nat → Config (RingPTPC G) → Prop := fun k c =>
    c.pending = [] ∧ NegTraceInv G r₀ c.history ∧
    negBarVal c (ctaBar G r₁ pid₀) = (if v = .noBarA then k else 0) ∧
    (∀ thr : Fin T, thr.val < k → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (match v with
      | .noBarA => .rBarBWait ch₀ rid0
      | .noBarB => if thr.val == 0 then .rRsRmw ch₀ rid0 else .rBarCArr ch₀ rid0))) ∧
    (∀ thr : Fin T, k ≤ thr.val → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rWaitFlag ch₀))) ∧
    (∀ r' pid' (thr' : Fin T), r' ≠ r₁ → c.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
    (∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" → c.mem.cell addr = c₀.mem.cell addr)
  obtain ⟨sc1, c1, hr1, hI1⟩ := run_for_nat (l := l) (n := T) Inv1 (fun k hk c hI => by
    obtain ⟨hp, htr, hbv, hdone, htodo, hoth, hmem⟩ := hI
    let thr : Fin T := ⟨k, hk⟩
    have hacc_wf : (waitFlagEm G r₁ pid₀ thr ch₀).event.AccessibleBy l.symm (waitFlagEm G r₁ pid₀ thr ch₀).actor :=
      fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, flagAddr, waitFlagEm, ringThr, ringCta, Agent.rankOf]
    have hwf_val : (⟨c.mem, c.history ++ [.segment (ringThr G r₁ pid₀ thr) ∅ ∅], c.pending⟩ : Machine).count? l.initialCount (.word (G.flagAddr r₁ ch₀)) = some 1 := by
      change (c.mem.cell _).readAs .nat = some 1
      rw [hmem _ (by simp [flagAddr]) (by simp [flagAddr]), hfl1]; exact MemCell.readAs_of_same .nat 1
    obtain ⟨sa, ca, hra, hca⟩ := neg_ring_step_idle_fire (v := v) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (htodo thr (le_refl k)) rfl rfl rfl rfl hacc_wf hp htr (Fire.wait _ _ _ _ _ 1 hwf_val (by simp [Cmp.holds]))
    have htra : NegTraceInv G r₀ ca.history := by
      rw [hca]
      exact negTraceInv_append_issued (negTraceInv_append_seg htr _ _ _) rfl (by simp [waitFlagEm])
        (fun _ => ⟨fun _ _ h => by simp [waitFlagEm, Event.releaseOf?] at h, fun _ h => by simp [waitFlagEm, Event.bump?] at h⟩)
        (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
    have hbva : negBarVal ca (ctaBar G r₁ pid₀) = negBarVal c (ctaBar G r₁ pid₀) := by
      rw [hca, negBarVal_append_seg_issued]; simp only [waitFlagEm, Event.bump?]
    obtain ⟨sb, cb, mem1, hrb, hm1, hcm, hpb, htrb, hbvb, hothb, hpcb⟩ := neg_ring_step_compute_fire
      (v := v) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (r := r₁) (pid := pid₀) (thr := thr) (ch := ch₀) (rid := rid0)
      (by rw [hca]; simp [Function.update_self, rid0]) (by rw [hca]; exact hp) htra
    refine ⟨sa ++ sb, cb, run_trans hra hrb, hpb, htrb, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hbvb r₁ pid₀, hbva, hbv]; cases v <;> simp
    · intro t' ht'
      by_cases he : t' = thr
      · subst he; exact hpcb
      · rw [hothb _ (fun h => he (ringThr_inj h).2.2), hca]
        simp only [Function.update_of_ne (fun h => he (ringThr_inj h).2.2)]
        exact hdone t' (by have : t'.val ≠ k := fun hv => he (Fin.ext hv); omega)
    · intro t' ht'
      have hne : ringThr G r₁ pid₀ t' ≠ ringThr G r₁ pid₀ thr := fun h => by
        have := congrArg Fin.val (ringThr_inj h).2.2; dsimp only [thr] at this; omega
      rw [hothb _ hne, hca]; simp only [Function.update_of_ne hne]; exact htodo t' (by omega)
    · intro r' pid' thr' hne
      have hag : ringThr G r' pid' thr' ≠ ringThr G r₁ pid₀ thr := fun h => hne (ringThr_inj h).1
      rw [hothb _ hag, hca]; simp only [Function.update_of_ne hag]; exact hoth r' pid' thr' hne
    · intro addr ho hs; rw [hcm, hm1 addr ho hs, hca]; exact hmem addr ho hs)
    ⟨hpend, hok, by rw [hb0]; cases v <;> rfl, fun _ h => by omega, fun t _ => hpc t, fun _ _ _ _ => rfl, fun _ _ _ => rfl⟩
  -- Phase 2: if noBarA, all T threads pass Barrier B (round 1); if noBarB, already at rRsRmw / rBarCArr!
  have hphase2 : ∃ sc2 c2, Run l c1 sc2 c2 ∧ c2.pending = [] ∧ NegTraceInv G r₀ c2.history ∧
      negBarVal c2 (ctaBar G r₁ pid₀) = (if v = .noBarA then T else 0) ∧
      (∀ thr : Fin T, c2.pc (ringThr G r₁ pid₀ thr) = some (.ready (if thr.val == 0 then .rRsRmw ch₀ rid0 else .rBarCArr ch₀ rid0))) ∧
      (∀ r' pid' (thr' : Fin T), r' ≠ r₁ → c2.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
      (∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" → c2.mem.cell addr = c₀.mem.cell addr) := by
    cases v with
    | noBarB =>
      exact ⟨[], c1, .nil _, hI1.1, hI1.2.1, hI1.2.2.1, fun t => hI1.2.2.2.1 t t.isLt, hI1.2.2.2.2.2.1, hI1.2.2.2.2.2.2⟩
    | noBarA =>
      let Inv2 : Nat → Config (RingPTPC G) → Prop := fun k c =>
        c.pending = [] ∧ NegTraceInv G r₀ c.history ∧
        negBarVal c (ctaBar G r₁ pid₀) = T ∧
        (∀ thr : Fin T, thr.val < k → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (if thr.val == 0 then .rRsRmw ch₀ rid0 else .rBarCArr ch₀ rid0))) ∧
        (∀ thr : Fin T, k ≤ thr.val → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rBarBWait ch₀ rid0))) ∧
        (∀ r' pid' (thr' : Fin T), r' ≠ r₁ → c.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
        (∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" → c.mem.cell addr = c₀.mem.cell addr)
      obtain ⟨sc2, c2, hr2, hI2⟩ := run_for_nat (l := l) (n := T) Inv2 (fun k hk c hI => by
        obtain ⟨hp, htr, hbv, hdone, htodo, hoth, hmem⟩ := hI
        let thr : Fin T := ⟨k, hk⟩
        have hbar_ge : (⟨c.mem, c.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr) ∅ ∅], c.pending⟩ : Machine).count? l.initialCount (ctaBar G r₁ pid₀) = some T := by
          change some (Counter.value (fun _ => 0) ((c.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr) ∅ ∅]).filterMap Occurrence.event?) (ctaBar G r₁ pid₀)) = some T
          rw [List.filterMap_append]; simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]
          exact congrArg some hbv
        obtain ⟨sa, ca, hra, hca⟩ := neg_ring_step_idle_fire (v := .noBarA) (G := G) (T := T) (hT := hT)
          (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
          (htodo thr (le_refl k)) rfl rfl rfl rfl
          (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq) hp htr
          (Fire.wait _ _ _ _ _ T hbar_ge (by simp [Cmp.holds, negBarRoundB, ch₀, rid0]))
        have htra : NegTraceInv G r₀ ca.history := by
          rw [hca]
          exact negTraceInv_append_issued (negTraceInv_append_seg htr _ _ _) rfl (by simp [barWaitEm])
            (fun _ => ⟨fun _ _ h => by simp [barWaitEm, Event.releaseOf?] at h, fun _ h => by simp [barWaitEm, Event.bump?] at h⟩)
            (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
        refine ⟨sa, ca, hra, by rw [hca]; exact hp, htra, ?_, ?_, ?_, ?_, ?_⟩
        · rw [hca, negBarVal_append_seg_issued]; simp only [barWaitEm, Event.bump?]; exact hbv
        · intro t' ht'; rw [hca]
          by_cases he : t' = thr
          · subst he; simp [Function.update_self]
          · simp only [Function.update_of_ne (fun h => he (ringThr_inj h).2.2)]
            exact hdone t' (by have : t'.val ≠ k := fun hv => he (Fin.ext hv); omega)
        · intro t' ht'; rw [hca]
          have hne : ringThr G r₁ pid₀ t' ≠ ringThr G r₁ pid₀ thr := fun h => by
            have := congrArg Fin.val (ringThr_inj h).2.2; dsimp only [thr] at this; omega
          simp only [Function.update_of_ne hne]; exact htodo t' (by omega)
        · intro r' pid' thr' hne; rw [hca]
          simp only [Function.update_of_ne (fun h => hne (ringThr_inj h).1)]; exact hoth r' pid' thr' hne
        · intro addr ho hs; rw [hca]; exact hmem addr ho hs)
        ⟨hI1.1, hI1.2.1, hI1.2.2.1, fun _ h => by omega, fun t _ => hI1.2.2.2.1 t t.isLt, hI1.2.2.2.2.2.1, hI1.2.2.2.2.2.2⟩
      exact ⟨sc2, c2, hr2, hI2.1, hI2.2.1, hI2.2.2.1, fun t => hI2.2.2.2.1 t t.isLt, hI2.2.2.2.2.2.1, hI2.2.2.2.2.2.2⟩
  obtain ⟨sc2, c2, hr2, hp2, htr2, hbv2, hpc2, hoth2, hmem2⟩ := hphase2
  -- Phase 3: thread 0 runs rRsRmw (and rFence + rSignal if numRingCtas = 1) → rBarCArr!
  obtain ⟨sc3, c3, hr3, hp3, htr3, hbv3, hoth3, hpc3_0, _, _, hmem3⟩ :=
    neg_ring_step_rsRmw (v := v) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (.inr rfl) (by simpa [thr0] using hpc2 (thr0 hT))
      (by rw [hmem2 _ (by simp [rsCntAddr]) (by simp [rsCntAddr])]; exact hrsc0) hp2 htr2
  -- Phase 4: all T threads run rBarCArr → rBarCWait (barVal += T)!
  let Inv4 : Nat → Config (RingPTPC G) → Prop := fun k c =>
    c.pending = [] ∧ NegTraceInv G r₀ c.history ∧
    negBarVal c (ctaBar G r₁ pid₀) = (if v = .noBarA then T else 0) + k ∧
    (∀ thr : Fin T, thr.val < k → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rBarCWait ch₀ rid0))) ∧
    (∀ thr : Fin T, k ≤ thr.val → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rBarCArr ch₀ rid0))) ∧
    (∀ r' pid' (thr' : Fin T), r' ≠ r₁ → c.pc (ringThr G r' pid' thr') = c₀.pc (ringThr G r' pid' thr')) ∧
    c.mem = c3.mem
  obtain ⟨sc4, c4, hr4, hI4⟩ := run_for_nat (l := l) (n := T) Inv4 (fun k hk c hI => by
    obtain ⟨hp, htr, hbv, hdone, htodo, hoth, hcm⟩ := hI
    let thr : Fin T := ⟨k, hk⟩
    obtain ⟨sa, ca, hra, hca⟩ := neg_ring_step_idle_fire (v := v) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (htodo thr (le_refl k)) rfl rfl rfl rfl
      (fun _ _ _ hq => by simp [barArrEm, Event.accesses, Bump.accesses, ctaBar] at hq) hp htr
      (Fire.bump _ _ (negBarVal c (ctaBar G r₁ pid₀)) (by
        intro _
        change some (Counter.value (fun _ => 0) ((c.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr) ∅ ∅]).filterMap Occurrence.event?) (ctaBar G r₁ pid₀)) =
          some (negBarVal c (ctaBar G r₁ pid₀))
        rw [List.filterMap_append]; simp [Occurrence.event?, negBarVal]; rfl))
    have htra : NegTraceInv G r₀ ca.history := by
      rw [hca]
      exact negTraceInv_append_issued (negTraceInv_append_seg htr _ _ _) rfl (by simp [barArrEm])
        (fun _ => ⟨fun _ _ h => by simp [barArrEm, Event.releaseOf?] at h; exact .inr (.inr (.inl ⟨pid₀, h.1.symm⟩)),
                   fun _ h => by simp [barArrEm, Event.bump?] at h; subst h; exact .inr (.inr (.inl ⟨pid₀, rfl⟩))⟩)
        (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
    refine ⟨sa, ca, hra, by rw [hca]; exact hp, htra, ?_, ?_, ?_, ?_, by rw [hca]; exact hcm⟩
    · rw [hca, negBarVal_append_seg_issued]; simp only [barArrEm, Event.bump?, SignalOp.apply, ↓reduceIte]; rw [hbv]; omega
    · intro t' ht'; rw [hca]
      by_cases he : t' = thr
      · subst he; simp [Function.update_self]
      · simp only [Function.update_of_ne (fun h => he (ringThr_inj h).2.2)]
        exact hdone t' (by have : t'.val ≠ k := fun hv => he (Fin.ext hv); omega)
    · intro t' ht'; rw [hca]
      have hne : ringThr G r₁ pid₀ t' ≠ ringThr G r₁ pid₀ thr := fun h => by
        have := congrArg Fin.val (ringThr_inj h).2.2; dsimp only [thr] at this; omega
      simp only [Function.update_of_ne hne]; exact htodo t' (by omega)
    · intro r' pid' thr' hne; rw [hca]
      simp only [Function.update_of_ne (fun h => hne (ringThr_inj h).1)]; exact hoth r' pid' thr' hne)
    ⟨hp3, htr3, by rw [hbv3, hbv2]; omega, fun _ h => by omega, fun t _ => by
      by_cases h0 : t = thr0 hT
      · subst h0; exact hpc3_0
      · rw [hoth3 _ (fun h => h0 (ringThr_inj h).2.2)]
        have hnz : (t.val == 0) = false := beq_false_of_ne (fun hv => h0 (Fin.ext hv))
        simpa [hnz] using hpc2 t,
     fun r' pid' thr' hne => by rw [hoth3 _ (fun h => hne (ringThr_inj h).1)]; exact hoth2 r' pid' thr' hne, rfl⟩
  refine ⟨sc1 ++ sc2 ++ sc3 ++ sc4, c4, run_trans (run_trans (run_trans hr1 hr2) hr3) hr4,
    hI4.1, hI4.2.1, ?_, fun t => hI4.2.2.2.1 t t.isLt, hI4.2.2.2.2.2.1, ?_⟩
  · rw [hI4.2.2.1]; cases v <;> (simp; try omega)
  · intro addr ho hs hrc hsg; rw [hI4.2.2.2.2.2.2, hmem3 addr hrc hsg, hmem2 addr ho hs]

/-- Final step shared by both `noBarA` and `noBarB`: given a reachable state `c` where
`(r₁, pid₀, thr₁)` is ready at `rCompute ch₀ rid1` and `(r₀, pid₀, thr₁)` is ready at `rWaitFlag ch₀`
(with `flagAddr r₀ ch₀ = 1`), execute `(r₁, pid₀, thr₁)`'s `rCompute ch₀ rid1` (read `pRace`) followed
by `(r₀, pid₀, thr₁)`'s `rWaitFlag ch₀` + `rCompute ch₀ rid0` (write `pRace`), producing a genuine
`¬ DRF` race on `pRace`! -/
private theorem neg_finish_race {v G T hT persist reach w vals} {s₀ : DistState}
    {r₀ : Fin G.numRanks} {t₀ : Fin G.tokensPerRank} {cl₀ : Fin G.nPerChunk} {ch₀ : Fin G.nChunks}
    {sc0 : Schedule} {c : Config (RingPTPC G)}
    (hrun0 : Run (negRingPTGeomLaunch v G T hT persist reach w vals)
      ((negRingPTGeomLaunch v G T hT persist reach w vals).initial s₀) sc0 c)
    (hpend : c.pending = [])
    (hok : NegTraceInv G r₀ c.history)
    (hfl0 : c.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1)
    (hpc_r1 : c.pc (ringThr G (G.ringPeer r₀) (G.ringOwnerCta t₀ cl₀) (ringOwnerThr G T hT t₀ cl₀)) =
      some (.ready (.rCompute ch₀ ⟨1, G.hRanks⟩)))
    (hpc_r0 : c.pc (ringThr G r₀ (G.ringOwnerCta t₀ cl₀) (ringOwnerThr G T hT t₀ cl₀)) =
      some (.ready (.rWaitFlag ch₀))) :
    ¬ DRF (negRingPTGeomLaunch v G T hT persist reach w vals) s₀ := by
  let l := negRingPTGeomLaunch v G T hT persist reach w vals
  let r₁ := G.ringPeer r₀
  let pid₀ := G.ringOwnerCta t₀ cl₀
  let thr₁ := ringOwnerThr G T hT t₀ cl₀
  let rid0 : Fin G.numRanks := ⟨0, G.numRanks_pos⟩
  let rid1 : Fin G.numRanks := ⟨1, G.hRanks⟩
  let seg₀ := G.ringSegment r₀ rid0
  let pRace := G.symmBufAddr r₁ seg₀ t₀ ch₀ cl₀
  -- Step 1: (r₁, pid₀, thr₁) executes rCompute ch₀ rid1 → READS pRace at index i₁!
  let seg1 := ringComputeSeg G T hT r₁ pid₀ thr₁ ch₀ rid1
  obtain ⟨mem1, hrun1⟩ : ∃ m, seg1.run c.mem = some m := ⟨_, rfl⟩
  have hst1 : step l c (.agent (ringThr G r₁ pid₀ thr₁)) _ :=
    step.segment hpc_r1 rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun q hq => by rw [negLaunch_prog_ring] at hq; exact ⟨ringCompute_acc hq, negTraceInv_no_inFlight hok q⟩)
      (by rw [negLaunch_prog_ring]; exact hrun1)
  let o₁ := Occurrence.segment (ringThr G r₁ pid₀ thr₁) (seg1.reads c.mem) (seg1.writes c.mem)
  let c1 : Config (RingPTPC G) :=
    { mem := mem1
      history := c.history ++ [o₁]
      pending := c.pending
      pc := Function.update c.pc (ringThr G r₁ pid₀ thr₁) ((negRingNext v G T r₁ pid₀ thr₁ (.rCompute ch₀ rid1)).cursor) }
  have hst1' : step l c (.agent (ringThr G r₁ pid₀ thr₁)) c1 := by
    simpa only [c1, o₁, seg1, l, negLaunch_prog_ring, negRingThrProg] using hst1
  have htr1 : NegTraceInv G r₀ c1.history := negTraceInv_append_seg hok _ _ _
  have hfl0_1 : c1.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
    dsimp only [c1]
    simp only [seg1, ringComputeSeg, mkThreadGlobalSeg, Option.some.injEq] at hrun1
    subst hrun1
    have h1 : decodeOutThr G T hT r₁ ch₀ pid₀ thr₁ (G.flagAddr r₀ ch₀) = none := by simp [decodeOutThr, flagAddr]
    have h2 : decodeSymmBufThr G T hT (G.ringPeer r₁) (G.ringSegment r₁ rid1) ch₀ pid₀ thr₁ (G.flagAddr r₀ ch₀) = none := by
      simp [decodeSymmBufThr, flagAddr]
    simp [h1, h2, hfl0]
  -- Step 2: (r₀, pid₀, thr₁) executes rWaitFlag ch₀ (waitFlagEm) → ready at rCompute ch₀ rid0!
  have hne_ag : ringThr G r₀ pid₀ thr₁ ≠ ringThr G r₁ pid₀ thr₁ := fun h =>
    (G.ringPeer_ne_self r₀) (ringThr_inj h).1.symm
  have hacc_wf : (waitFlagEm G r₀ pid₀ thr₁ ch₀).event.AccessibleBy l.symm (waitFlagEm G r₀ pid₀ thr₁ ch₀).actor :=
    fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, flagAddr, waitFlagEm, ringThr, ringCta, Agent.rankOf]
  have hwf_val : (⟨c1.mem, c1.history ++ [.segment (ringThr G r₀ pid₀ thr₁) ∅ ∅], c1.pending⟩ : Machine).count? l.initialCount (.word (G.flagAddr r₀ ch₀)) = some 1 := by
    change (c1.mem.cell _).readAs .nat = some 1; rw [hfl0_1]; exact MemCell.readAs_of_same .nat 1
  obtain ⟨sc2, c2, hr2, hc2⟩ := neg_ring_step_idle_fire (v := v) (G := G) (T := T) (hT := hT)
    (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀) (c := c1)
    (by simp only [c1, Function.update_of_ne hne_ag]; exact hpc_r0) rfl rfl rfl rfl hacc_wf hpend htr1
    (Fire.wait _ _ _ _ _ 1 hwf_val (by simp [Cmp.holds]))
  have htr2 : NegTraceInv G r₀ c2.history := by
    rw [hc2]
    exact negTraceInv_append_issued (negTraceInv_append_seg htr1 _ _ _) rfl (by simp [waitFlagEm])
      (fun hrk => (G.ringPeer_ne_self r₀ (Fin.ext (by simpa [ringThr, ringCta, Agent.rankOf] using hrk.symm))).elim)
      (fun _ => ⟨fun _ _ h => by simp [waitFlagEm, Event.acquireOf?] at h; exact .inr (.inl ⟨ch₀, h.1.symm⟩),
                 fun _ _ _ _ h => by simp [waitFlagEm] at h; exact ⟨ch₀, h.1.symm⟩⟩)
  -- Step 3: (r₀, pid₀, thr₁) executes rCompute ch₀ rid0 → WRITES pRace at index i₂!
  let seg2 := ringComputeSeg G T hT r₀ pid₀ thr₁ ch₀ rid0
  obtain ⟨mem2, hrun2⟩ : ∃ m, seg2.run c2.mem = some m := ⟨_, rfl⟩
  have hst3 : step l c2 (.agent (ringThr G r₀ pid₀ thr₁)) _ :=
    step.segment (pc := .rCompute ch₀ rid0) (by rw [hc2]; simp [Function.update_self, rid0]) rfl (by rw [negLaunch_prog_ring]; rfl)
      (fun q hq => by rw [negLaunch_prog_ring] at hq; exact ⟨ringCompute_acc hq, negTraceInv_no_inFlight htr2 q⟩)
      (by rw [negLaunch_prog_ring]; exact hrun2)
  let o₂ := Occurrence.segment (ringThr G r₀ pid₀ thr₁) (seg2.reads c2.mem) (seg2.writes c2.mem)
  let cf : Config (RingPTPC G) :=
    { mem := mem2
      history := c2.history ++ [o₂]
      pending := c2.pending
      pc := Function.update c2.pc (ringThr G r₀ pid₀ thr₁) ((negRingNext v G T r₀ pid₀ thr₁ (.rCompute ch₀ rid0)).cursor) }
  have hst3' : step l c2 (.agent (ringThr G r₀ pid₀ thr₁)) cf := by
    simpa only [cf, o₂, seg2, l, negLaunch_prog_ring, negRingThrProg] using hst3
  have htrf : NegTraceInv G r₀ cf.history := negTraceInv_append_seg htr2 _ _ _
  have hrun_full : Run l (l.initial s₀) _ cf :=
    run_trans hrun0 (.cons hst1' (run_trans hr2 (.cons hst3' (.nil _))))
  -- Show DRF fails at (i₁, i₂, pRace)!
  intro hdrf
  let i₁ := c.history.length
  let i₂ := c2.history.length
  have hi1_lt : i₁ < i₂ := by dsimp only [i₁, i₂]; rw [hc2]; simp [c1]
  have hi1 : cf.history[i₁]? = some o₁ := by
    have hcf : cf.history = c.history ++ [o₁, .segment (ringThr G r₀ pid₀ thr₁) ∅ ∅, .issued (ringThr G r₀ pid₀ thr₁) (waitFlagEm G r₀ pid₀ thr₁ ch₀), o₂] := by
      simp [cf, hc2, c1, List.append_assoc]
    rw [hcf]; simp [i₁]
  have hi2 : cf.history[i₂]? = some o₂ := by simp [cf, i₂]
  have hread1 : o₁.access pRace .load .plain := by
    simp only [o₁, Occurrence.access, seg1, ringComputeSeg, mkThreadGlobalSeg, ringThrReadSet]
    refine Or.inr ⟨by simp [rid1], t₀, cl₀, rfl, rfl, ?_⟩
    have hseg_eq : G.ringSegment r₁ rid1 = seg₀ := by
      have h := G.ringSegment_prev_pred r₁ rid1 (by simp [rid1])
      rw [G.ringPrev_ringPeer] at h; exact h.symm
    exact congrArg (fun s => G.symmBufAddr r₁ s t₀ ch₀ cl₀) hseg_eq.symm
  have hwrite2 : o₂.access pRace .store .plain := by
    simp only [o₂, Occurrence.access, seg2, ringComputeSeg, mkThreadGlobalSeg]
    have hnotlast : (rid0.val + 1 == G.numRanks) = false := beq_false_of_ne (by have := G.hRanks; simp [rid0]; omega)
    simp only [hnotlast, Bool.false_eq_true, ↓reduceIte]
    have hd : decodeSymmBufThr G T hT (G.ringPeer r₀) (G.ringSegment r₀ rid0) ch₀ pid₀ thr₁ pRace = some (t₀, cl₀) :=
      decodeSymmBufThr_eq_some_iff.mpr ⟨rfl, rfl, rfl⟩
    simp [hd]
  exact hdrf _ cf hrun_full
    ⟨i₁, i₂, o₁, o₂, pRace, .load, .store, .plain, .plain, hi1_lt, hi1, hi2, hread1, hwrite2,
      Or.inr rfl, by simp [Mode.AtomicFor],
      not_hb_of_negTraceInv htrf hi1 hi2
        (by simp [o₁, Occurrence.owner, ringThr, ringCta, Agent.rankOf, r₁])
        (by simp [o₂, Occurrence.owner, ringThr, ringCta, Agent.rankOf]; exact fun h => G.ringPeer_ne_self r₀ (Fin.ext h.symm))⟩

/-! ## 6. Negative 1: Dropping Barrier A (`noBarA`) Produces a Data Race (`¬ DRF`) -/

/-- Dropping intra-CTA `__syncthreads()` Barrier A (pinned `moe_reduce_rs_fixed.py:691`)
causes a data race (`¬ DRF`) at **arbitrary** `G : D4Geom` and `T ≥ 2` for any cell `(t₀, cl₀)`
owned by a non-zero thread `thr₁` (`zero` trust assumptions). -/
theorem ringPTGeom_noBarA_not_drf (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀)
    (t₀ : Fin G.tokensPerRank) (cl₀ : Fin G.nPerChunk)
    (hthr_nz : (ringOwnerThr G T hT t₀ cl₀).val ≠ 0) :
    ¬ DRF (negRingPTGeomLaunch .noBarA G T hT persist reach w vals) s₀ := by
  let l := negRingPTGeomLaunch .noBarA G T hT persist reach w vals
  let r₀ : Fin G.numRanks := ⟨0, G.numRanks_pos⟩
  let r₁ := G.ringPeer r₀
  let ch₀ : Fin G.nChunks := ⟨0, G.hChunks⟩
  let rid0 : Fin G.numRanks := ⟨0, G.numRanks_pos⟩
  let rid1 : Fin G.numRanks := ⟨1, G.hRanks⟩
  let pid₀ := G.ringOwnerCta t₀ cl₀
  let thr₁ := ringOwnerThr G T hT t₀ cl₀
  have hne_r : r₁ ≠ r₀ := G.ringPeer_ne_self r₀
  -- 1. Run producers on (r₀, ch₀)
  obtain ⟨sc1, c1, hr1, hp1, htr1, hbv1, hrpc1, hppc1, hfl0_1, hmem1⟩ :=
    neg_run_prods (v := .noBarA) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (c₀ := l.initial s₀) r₀ (.inl rfl) ch₀ (fun p => negLaunch_initial_prod .noBarA G T hT persist reach w vals s₀ r₀ ch₀ p)
      (hclr.cntZero r₀ ch₀) rfl (negTraceInv_nil G r₀)
  -- 2. Run producers on (r₁, ch₀)
  obtain ⟨sc2, c2, hr2, hp2, htr2, hbv2, hrpc2, _, hfl1_2, hmem2⟩ :=
    neg_run_prods (v := .noBarA) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (c₀ := c1) r₁ (.inr rfl) ch₀ (fun p => by rw [hppc1 r₁ ch₀ p hne_r]; exact negLaunch_initial_prod .noBarA G T hT persist reach w vals s₀ r₁ ch₀ p)
      (by rw [hmem1 _ (by simp [cntAddr]) (fun h => hne_r (G.cntAddr_inj h).1) (by intro h; have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this)]; exact hclr.cntZero r₁ ch₀)
      hp1 htr1
  -- 3. Run all T threads of (r₁, pid₀) through round 0 up to rBarCWait ch₀ rid0 (`barVal = 2 * T`)
  obtain ⟨sc3, c3, hr3, hp3, htr3, hbv3, hpc3, hoth3, hmem3⟩ :=
    neg_run_r1_round0 (v := .noBarA) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (pid₀ := pid₀)
      (fun thr => by rw [hrpc2, hrpc1]; exact negLaunch_initial_ring .noBarA G T hT persist reach w vals s₀ r₁ pid₀ thr)
      hfl1_2
      (by rw [hmem2 _ (by simp [rsCntAddr]) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this),
              hmem1 _ (by simp [rsCntAddr]) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this)]; exact hclr.rsCntZero r₁ ch₀ _)
      (by rw [hbv2, hbv1]; rfl) hp2 htr2
  -- 4. Thread (r₁, pid₀, thr₁) passes rBarCWait ch₀ rid0 (round 2) and jumps straight to rCompute ch₀ rid1!
  have hbar_ge : (⟨c3.mem, c3.history ++ [.segment (ringThr G r₁ pid₀ thr₁) ∅ ∅], c3.pending⟩ : Machine).count? l.initialCount (ctaBar G r₁ pid₀) = some (2 * T) := by
    change some (Counter.value (fun _ => 0) ((c3.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr₁) ∅ ∅]).filterMap Occurrence.event?) (ctaBar G r₁ pid₀)) = some (2 * T)
    rw [List.filterMap_append]; simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]
    exact congrArg some (by simpa using hbv3)
  have hnz_b : (thr₁.val == 0) = false := beq_false_of_ne hthr_nz
  obtain ⟨sc4, c4, hr4, hc4⟩ := neg_ring_step_idle_fire (v := .noBarA) (G := G) (T := T) (hT := hT)
    (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
    (hpc3 thr₁) rfl rfl (pc' := .rCompute ch₀ rid1)
    (by have h1lt : 1 < G.numRanks := by have := G.hRanks; omega
        simp [ch₀, rid1, h1lt, hnz_b]) rfl
    (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq) hp3 htr3
    (Fire.wait _ _ _ _ _ (2 * T) hbar_ge (by simp [Cmp.holds, negBarRoundC]))
  have htr4 : NegTraceInv G r₀ c4.history := by
    rw [hc4]
    exact negTraceInv_append_issued (negTraceInv_append_seg htr3 _ _ _) rfl (by simp [barWaitEm])
      (fun _ => ⟨fun _ _ h => by simp [barWaitEm, Event.releaseOf?] at h, fun _ h => by simp [barWaitEm, Event.bump?] at h⟩)
      (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf])).elim)
  have hfl0_4 : c4.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
    rw [hc4]
    rw [hmem3 _ (by simp [flagAddr]) (by simp [flagAddr])
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this)
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this),
        hmem2 _ (by simp [flagAddr])
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)
          (fun h => hne_r (G.flagAddr_inj h).1.symm)]
    exact hfl0_1
  exact neg_finish_race (v := .noBarA) (G := G) (T := T) (hT := hT) (persist := persist)
    (reach := reach) (w := w) (vals := vals) (s₀ := s₀) (r₀ := r₀) (t₀ := t₀) (cl₀ := cl₀) (ch₀ := ch₀)
    (run_trans (run_trans (run_trans hr1 hr2) hr3) hr4)
    (by rw [hc4]; exact hp3) htr4 hfl0_4
    (by rw [hc4]; dsimp only [r₁, pid₀, thr₁, rid1]; simp)
    (by rw [hc4]; dsimp only [r₁, pid₀, thr₁]; rw [Function.update_of_ne (fun h => hne_r (ringThr_inj h).1.symm)]
        rw [hoth3 r₀ pid₀ thr₁ hne_r.symm, hrpc2, hrpc1]; exact negLaunch_initial_ring .noBarA G T hT persist reach w vals s₀ r₀ pid₀ thr₁)

/-! ## 7. Negative 2: Dropping Barrier B (`noBarB`) Produces a Data Race (`¬ DRF`) -/

/-- Dropping intra-CTA `__syncthreads()` Barrier B (pinned `moe_reduce_rs_fixed.py:724`,
replacing the arrival with a `.shmem .release` fence) causes a data race (`¬ DRF`) at
**arbitrary** `G : D4Geom` and `T ≥ 2` for any cell `(t₀, cl₀)` owned by a non-zero thread
`thr₁` (`zero` trust assumptions). -/
theorem ringPTGeom_noBarB_not_drf (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀)
    (t₀ : Fin G.tokensPerRank) (cl₀ : Fin G.nPerChunk)
    (hthr_nz : (ringOwnerThr G T hT t₀ cl₀).val ≠ 0) :
    ¬ DRF (negRingPTGeomLaunch .noBarB G T hT persist reach w vals) s₀ := by
  let l := negRingPTGeomLaunch .noBarB G T hT persist reach w vals
  let r₀ : Fin G.numRanks := ⟨0, G.numRanks_pos⟩
  let r₁ := G.ringPeer r₀
  let ch₀ : Fin G.nChunks := ⟨0, G.hChunks⟩
  let rid0 : Fin G.numRanks := ⟨0, G.numRanks_pos⟩
  let rid1 : Fin G.numRanks := ⟨1, G.hRanks⟩
  let seg₀ := G.ringSegment r₀ rid0
  let pid₀ := G.ringOwnerCta t₀ cl₀
  let thr₁ := ringOwnerThr G T hT t₀ cl₀
  have hne_r : r₁ ≠ r₀ := G.ringPeer_ne_self r₀
  -- 1. Run producers on (r₀, ch₀) and (r₁, ch₀)
  obtain ⟨sc1, c1, hr1, hp1, htr1, hbv1, hrpc1, hppc1, hfl0_1, hmem1⟩ :=
    neg_run_prods (v := .noBarB) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (c₀ := l.initial s₀) r₀ (.inl rfl) ch₀ (fun p => negLaunch_initial_prod .noBarB G T hT persist reach w vals s₀ r₀ ch₀ p)
      (hclr.cntZero r₀ ch₀) rfl (negTraceInv_nil G r₀)
  obtain ⟨sc2, c2, hr2, hp2, htr2, hbv2, hrpc2, _, hfl1_2, hmem2⟩ :=
    neg_run_prods (v := .noBarB) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (c₀ := c1) r₁ (.inr rfl) ch₀ (fun p => by rw [hppc1 r₁ ch₀ p hne_r]; exact negLaunch_initial_prod .noBarB G T hT persist reach w vals s₀ r₁ ch₀ p)
      (by rw [hmem1 _ (by simp [cntAddr]) (fun h => hne_r (G.cntAddr_inj h).1) (by intro h; have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this)]; exact hclr.cntZero r₁ ch₀)
      hp1 htr1
  -- 2. On rank r₀, run ONLY thread 0 of every CTA `pid : Fin G.numRingCtas` through
  --    rWaitFlag → rCompute → fenceEm → rRsRmw (+ rFence + rSignal on last CTA) so `symmSigAddr r₁ ch₀ seg₀ = 1`,
  --    while lagging sibling thread `(r₀, pid₀, thr₁)` stays untouched at `rWaitFlag ch₀`!
  let InvR0 : Nat → Config (RingPTPC G) → Prop := fun k c =>
    c.pending = [] ∧ NegTraceInv G r₀ c.history ∧
    negBarVal c (ctaBar G r₁ pid₀) = 0 ∧
    (∀ pid' : Fin G.numRingCtas, k ≤ pid'.val → c.pc (ringThr G r₀ pid' (thr0 hT)) = some (.ready (.rWaitFlag ch₀))) ∧
    c.pc (ringThr G r₀ pid₀ thr₁) = some (.ready (.rWaitFlag ch₀)) ∧
    (∀ thr : Fin T, c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rWaitFlag ch₀))) ∧
    c.mem.cell (G.rsCntAddr r₀ ch₀ seg₀) = .of .nat k ∧
    (k = G.numRingCtas → c.mem.cell (G.symmSigAddr r₁ ch₀ seg₀) = .of .nat 1) ∧
    (∀ addr : Addr, addr.region ≠ "moe_out" → addr.region ≠ "symm_reduced_topk" →
      addr ≠ G.rsCntAddr r₀ ch₀ seg₀ → addr ≠ G.symmSigAddr r₁ ch₀ seg₀ → c.mem.cell addr = c2.mem.cell addr)
  obtain ⟨scR0, cR0, hrR0, hIR0⟩ := run_for_nat (l := l) (n := G.numRingCtas) InvR0 (fun k hk c hI => by
    obtain ⟨hp, htr, hbv, htodo, hlag, hr1pc, hrc, _, hmem⟩ := hI
    let pid : Fin G.numRingCtas := ⟨k, hk⟩
    have hacc_wf : (waitFlagEm G r₀ pid (thr0 hT) ch₀).event.AccessibleBy l.symm (waitFlagEm G r₀ pid (thr0 hT) ch₀).actor :=
      fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, flagAddr, waitFlagEm, ringThr, ringCta, Agent.rankOf]
    have hfl0_c : c.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
      rw [hmem _ (by simp [flagAddr]) (by simp [flagAddr])
            (by intro h; have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this)
            (by intro h; have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this),
          hmem2 _ (by simp [flagAddr])
            (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)
            (fun h => hne_r (G.flagAddr_inj h).1.symm)]
      exact hfl0_1
    have hwf_val : (⟨c.mem, c.history ++ [.segment (ringThr G r₀ pid (thr0 hT)) ∅ ∅], c.pending⟩ : Machine).count? l.initialCount (.word (G.flagAddr r₀ ch₀)) = some 1 := by
      change (c.mem.cell _).readAs .nat = some 1; rw [hfl0_c]; exact MemCell.readAs_of_same .nat 1
    obtain ⟨sa, ca, hra, hca⟩ := neg_ring_step_idle_fire (v := .noBarB) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (htodo pid (le_refl k)) rfl rfl rfl rfl hacc_wf hp htr (Fire.wait _ _ _ _ _ 1 hwf_val (by simp [Cmp.holds]))
    have htra : NegTraceInv G r₀ ca.history := by
      rw [hca]
      exact negTraceInv_append_issued (negTraceInv_append_seg htr _ _ _) rfl (by simp [waitFlagEm])
        (fun hrk => (hne_r (Fin.ext (by simpa [ringThr, ringCta, Agent.rankOf, r₁] using hrk.symm))).elim)
        (fun _ => ⟨fun _ _ h => by simp [waitFlagEm, Event.acquireOf?] at h; exact .inr (.inl ⟨ch₀, h.1.symm⟩),
                   fun _ _ _ _ h => by simp [waitFlagEm] at h; exact ⟨ch₀, h.1.symm⟩⟩)
    have hbva : negBarVal ca (ctaBar G r₁ pid₀) = 0 := by
      rw [hca, negBarVal_append_seg_issued]; simp only [waitFlagEm, Event.bump?]; exact hbv
    obtain ⟨sb, cb, mem1, hrb, hm1, hcm, hpb, htrb, hbvb, hothb, hpcb⟩ := neg_ring_step_compute_fire
      (v := .noBarB) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (r := r₀) (pid := pid) (thr := thr0 hT) (ch := ch₀) (rid := rid0)
      (by rw [hca]; simp [Function.update_self, rid0]) (by rw [hca]; exact hp) htra
    obtain ⟨sc, cc, hrc_run, hpc_c, htrc, hbvc, hothc, _, hrc_val, hsig_val, hmemc⟩ :=
      neg_ring_step_rsRmw (v := .noBarB) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
        (r₀ := r₀) (.inl rfl) (by simpa [thr0] using hpcb)
        (by rw [hcm, hm1 _ (by simp [rsCntAddr]) (by simp [rsCntAddr]), hca]; exact hrc) hpb htrb
    have hne_lag : ringThr G r₀ pid₀ thr₁ ≠ ringThr G r₀ pid (thr0 hT) := fun h =>
      hthr_nz (congrArg Fin.val (ringThr_inj h).2.2)
    refine ⟨sa ++ sb ++ sc, cc, run_trans (run_trans hra hrb) hrc_run,
      hpc_c, htrc, ?_, ?_, ?_, ?_, hrc_val, hsig_val, ?_⟩
    · rw [hbvc, hbvb, hbva]; simp
    · intro pid' hp'
      have hne_p : ringThr G r₀ pid' (thr0 hT) ≠ ringThr G r₀ pid (thr0 hT) := fun h => by
        have := congrArg Fin.val (ringThr_inj h).2.1; dsimp only [pid] at this; omega
      rw [hothc _ hne_p, hothb _ hne_p, hca]; simp only [Function.update_of_ne hne_p]; exact htodo pid' (by omega)
    · rw [hothc _ hne_lag, hothb _ hne_lag, hca]; simp only [Function.update_of_ne hne_lag]; exact hlag
    · intro thr
      have hne_r1 : ringThr G r₁ pid₀ thr ≠ ringThr G r₀ pid (thr0 hT) := fun h => hne_r (ringThr_inj h).1
      rw [hothc _ hne_r1, hothb _ hne_r1, hca]; simp only [Function.update_of_ne hne_r1]; exact hr1pc thr
    · intro addr ho hs h1 h2; rw [hmemc addr h1 h2, hcm, hm1 addr ho hs, hca]; exact hmem addr ho hs h1 h2)
    ⟨hp2, htr2, by rw [hbv2, hbv1]; rfl,
     fun pid' _ => by rw [hrpc2, hrpc1]; exact negLaunch_initial_ring .noBarB G T hT persist reach w vals s₀ r₀ pid' (thr0 hT),
     by rw [hrpc2, hrpc1]; exact negLaunch_initial_ring .noBarB G T hT persist reach w vals s₀ r₀ pid₀ thr₁,
     fun thr => by rw [hrpc2, hrpc1]; exact negLaunch_initial_ring .noBarB G T hT persist reach w vals s₀ r₁ pid₀ thr,
     by rw [hmem2 _ (by simp [rsCntAddr]) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this),
            hmem1 _ (by simp [rsCntAddr]) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this)]; exact hclr.rsCntZero r₀ ch₀ seg₀,
     fun h => by have := G.hRingCtas; omega, fun _ _ _ _ _ => rfl⟩
  have hsig1 : cR0.mem.cell (G.symmSigAddr r₁ ch₀ seg₀) = .of .nat 1 := hIR0.2.2.2.2.2.2.2.1 rfl
  have hmemR0 := hIR0.2.2.2.2.2.2.2.2
  -- 3. On (r₁, pid₀), run all T threads through round 0 up to rBarCWait ch₀ rid0 (`barVal = T`)
  obtain ⟨sc3, c3, hr3, hp3, htr3, hbv3, hpc3, hoth3, hmem3⟩ :=
    neg_run_r1_round0 (v := .noBarB) (G := G) (T := T) (hT := hT) (persist := persist) (reach := reach) (w := w) (vals := vals)
      (r₀ := r₀) (pid₀ := pid₀) hIR0.2.2.2.2.2.1
      (by rw [hmemR0 _ (by simp [flagAddr]) (by simp [flagAddr])
                (by intro h; have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this)
                (by intro h; have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this)]; exact hfl1_2)
      (by rw [hmemR0 _ (by simp [rsCntAddr]) (by simp [rsCntAddr])
                (fun h => hne_r (G.rsCntAddr_inj h).1)
                (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, symmSigAddr] at this),
              hmem2 _ (by simp [rsCntAddr]) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this),
              hmem1 _ (by simp [rsCntAddr]) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, cntAddr] at this) (by intro h; have := congrArg Addr.region h; simp [rsCntAddr, flagAddr] at this)]; exact hclr.rsCntZero r₁ ch₀ _)
      hIR0.2.2.1 hIR0.1 hIR0.2.1
  -- 4. All T threads of (r₁, pid₀) pass Barrier C (round 1): thread 0 → rWaitSig ch₀ rid1, non-zero → rBarAArr ch₀ rid1
  let InvC : Nat → Config (RingPTPC G) → Prop := fun k c =>
    c.pending = [] ∧ NegTraceInv G r₀ c.history ∧ negBarVal c (ctaBar G r₁ pid₀) = T ∧
    (∀ thr : Fin T, thr.val < k → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (if thr.val == 0 then .rWaitSig ch₀ rid1 else .rBarAArr ch₀ rid1))) ∧
    (∀ thr : Fin T, k ≤ thr.val → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rBarCWait ch₀ rid0))) ∧
    c.pc (ringThr G r₀ pid₀ thr₁) = some (.ready (.rWaitFlag ch₀)) ∧ c.mem = c3.mem
  obtain ⟨sc4, c4, hr4, hI4⟩ := run_for_nat (l := l) (n := T) InvC (fun k hk c hI => by
    obtain ⟨hp, htr, hbv, hdone, htodo, hlag, hcm⟩ := hI
    let thr : Fin T := ⟨k, hk⟩
    have hbar_ge : (⟨c.mem, c.history ++ [.segment (ringThr G r₁ pid₀ thr) ∅ ∅], c.pending⟩ : Machine).count? l.initialCount (ctaBar G r₁ pid₀) = some T := by
      change some (Counter.value (fun _ => 0) ((c.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr) ∅ ∅]).filterMap Occurrence.event?) (ctaBar G r₁ pid₀)) = some T
      rw [List.filterMap_append]; simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]; exact congrArg some hbv
    obtain ⟨sa, ca, hra, hca⟩ := neg_ring_step_idle_fire (v := .noBarB) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (htodo thr (le_refl k)) rfl rfl (pc' := if thr.val == 0 then .rWaitSig ch₀ rid1 else .rBarAArr ch₀ rid1)
      (by have h1lt : 1 < G.numRanks := by have := G.hRanks; omega
          simp [rid0, rid1, h1lt]) rfl
      (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq) hp htr
      (Fire.wait _ _ _ _ _ T hbar_ge (by simp [Cmp.holds, negBarRoundC, ch₀, rid0]))
    have htra : NegTraceInv G r₀ ca.history := by
      rw [hca]
      exact negTraceInv_append_issued (negTraceInv_append_seg htr _ _ _) rfl (by simp [barWaitEm])
        (fun _ => ⟨fun _ _ h => by simp [barWaitEm, Event.releaseOf?] at h, fun _ h => by simp [barWaitEm, Event.bump?] at h⟩)
        (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
    refine ⟨sa, ca, hra, by rw [hca]; exact hp, htra, ?_, ?_, ?_, ?_, by rw [hca]; exact hcm⟩
    · rw [hca, negBarVal_append_seg_issued]; simp only [barWaitEm, Event.bump?]; exact hbv
    · intro t' ht'; rw [hca]
      by_cases he : t' = thr
      · subst he; simp [Function.update_self]
      · simp only [Function.update_of_ne (fun h => he (ringThr_inj h).2.2)]
        exact hdone t' (by have : t'.val ≠ k := fun hv => he (Fin.ext hv); omega)
    · intro t' ht'; rw [hca]
      have hne : ringThr G r₁ pid₀ t' ≠ ringThr G r₁ pid₀ thr := fun h => by
        have := congrArg Fin.val (ringThr_inj h).2.2; dsimp only [thr] at this; omega
      simp only [Function.update_of_ne hne]; exact htodo t' (by omega)
    · rw [hca]; simp only [Function.update_of_ne (fun h => hne_r (ringThr_inj h).1.symm)]; exact hlag)
    ⟨hp3, htr3, by simpa using hbv3, fun _ h => by omega, fun t _ => hpc3 t,
     by rw [hoth3 r₀ pid₀ thr₁ hne_r.symm]; exact hIR0.2.2.2.2.1, rfl⟩
  -- 5. Thread 0 of (r₁, pid₀) passes rWaitSig ch₀ rid1 (seeing `symmSigAddr r₁ ch₀ seg₀ = 1`!) → rBarAArr ch₀ rid1
  have hseg_eq : G.ringSegment r₁ rid1 = seg₀ := by
    have h := G.ringSegment_prev_pred r₁ rid1 (by simp [rid1])
    rw [G.ringPrev_ringPeer] at h; exact h.symm
  have hsig_c4 : c4.mem.cell (G.symmSigAddr r₁ ch₀ (G.ringSegment r₁ rid1)) = .of .nat 1 := by
    rw [hseg_eq, hI4.2.2.2.2.2.2]
    have hne_sig : G.symmSigAddr r₁ ch₀ seg₀ ≠ G.symmSigAddr (G.ringPeer r₁) ch₀ (G.ringSegment r₁ rid0) := by
      intro h
      have hseg := (G.symmSigAddr_inj h).2.2
      have := G.ringSegment_inj_right (hseg_eq.trans hseg)
      have := congrArg Fin.val this; simp [rid0, rid1] at this
    rw [hmem3 _ (by simp [symmSigAddr]) (by simp [symmSigAddr])
          (by intro h; have := congrArg Addr.region h; simp [symmSigAddr, rsCntAddr] at this) hne_sig]
    exact hsig1
  have hacc_ws : (waitSigEm G r₁ pid₀ (thr0 hT) ch₀ rid1).event.AccessibleBy l.symm (waitSigEm G r₁ pid₀ (thr0 hT) ch₀ rid1).actor :=
    fun _ q _ hq => by simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, l, negRingPTGeomLaunch, isSymm, symmSigAddr]
  have hws_val : (⟨c4.mem, c4.history ++ [.segment (ringThr G r₁ pid₀ (thr0 hT)) ∅ ∅], c4.pending⟩ : Machine).count? l.initialCount
      (.word (G.symmSigAddr r₁ ch₀ (G.ringSegment r₁ rid1))) = some 1 := by
    change (c4.mem.cell _).readAs .nat = some 1; rw [hsig_c4]; exact MemCell.readAs_of_same .nat 1
  obtain ⟨sc5, c5, hr5, hc5⟩ := neg_ring_step_idle_fire (v := .noBarB) (G := G) (T := T) (hT := hT)
    (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
    (by simpa [thr0] using hI4.2.2.2.1 (thr0 hT) (thr0 hT).isLt) rfl rfl rfl rfl hacc_ws hI4.1 hI4.2.1
    (Fire.wait _ _ _ _ _ 1 hws_val (by simp [Cmp.holds]))
  have htr5 : NegTraceInv G r₀ c5.history := by
    rw [hc5]
    exact negTraceInv_append_issued (negTraceInv_append_seg hI4.2.1 _ _ _) rfl (by simp [waitSigEm])
      (fun _ => ⟨fun _ _ h => by simp [waitSigEm, Event.releaseOf?] at h, fun _ h => by simp [waitSigEm, Event.bump?] at h⟩)
      (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
  have hbv5 : negBarVal c5 (ctaBar G r₁ pid₀) = T := by
    rw [hc5, negBarVal_append_seg_issued]; simp only [waitSigEm, Event.bump?]; exact hI4.2.2.1
  -- 6. All T threads of (r₁, pid₀) arrive at Barrier A (`barVal = 2 * T`), then thr₁ waits on Barrier A (round 2) → rCompute ch₀ rid1!
  let InvA : Nat → Config (RingPTPC G) → Prop := fun k c =>
    c.pending = [] ∧ NegTraceInv G r₀ c.history ∧ negBarVal c (ctaBar G r₁ pid₀) = T + k ∧
    (∀ thr : Fin T, thr.val < k → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rBarAWait ch₀ rid1))) ∧
    (∀ thr : Fin T, k ≤ thr.val → c.pc (ringThr G r₁ pid₀ thr) = some (.ready (.rBarAArr ch₀ rid1))) ∧
    c.pc (ringThr G r₀ pid₀ thr₁) = some (.ready (.rWaitFlag ch₀)) ∧ c.mem = c3.mem
  obtain ⟨sc6, c6, hr6, hI6⟩ := run_for_nat (l := l) (n := T) InvA (fun k hk c hI => by
    obtain ⟨hp, htr, hbv, hdone, htodo, hlag, hcm⟩ := hI
    let thr : Fin T := ⟨k, hk⟩
    obtain ⟨sa, ca, hra, hca⟩ := neg_ring_step_idle_fire (v := .noBarB) (G := G) (T := T) (hT := hT)
      (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
      (htodo thr (le_refl k)) rfl rfl rfl rfl
      (fun _ _ _ hq => by simp [barArrEm, Event.accesses, Bump.accesses, ctaBar] at hq) hp htr
      (Fire.bump _ _ (negBarVal c (ctaBar G r₁ pid₀)) (by
        intro _
        change some (Counter.value (fun _ => 0) ((c.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr) ∅ ∅]).filterMap Occurrence.event?) (ctaBar G r₁ pid₀)) =
          some (negBarVal c (ctaBar G r₁ pid₀))
        rw [List.filterMap_append]; simp [Occurrence.event?, negBarVal]; rfl))
    have htra : NegTraceInv G r₀ ca.history := by
      rw [hca]
      exact negTraceInv_append_issued (negTraceInv_append_seg htr _ _ _) rfl (by simp [barArrEm])
        (fun _ => ⟨fun _ _ h => by simp [barArrEm, Event.releaseOf?] at h; exact .inr (.inr (.inl ⟨pid₀, h.1.symm⟩)),
                   fun _ h => by simp [barArrEm, Event.bump?] at h; subst h; exact .inr (.inr (.inl ⟨pid₀, rfl⟩))⟩)
        (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
    refine ⟨sa, ca, hra, by rw [hca]; exact hp, htra, ?_, ?_, ?_, ?_, by rw [hca]; exact hcm⟩
    · rw [hca, negBarVal_append_seg_issued]; simp only [barArrEm, Event.bump?, SignalOp.apply, ↓reduceIte]; rw [hbv]; omega
    · intro t' ht'; rw [hca]
      by_cases he : t' = thr
      · subst he; simp [Function.update_self]
      · simp only [Function.update_of_ne (fun h => he (ringThr_inj h).2.2)]
        exact hdone t' (by have : t'.val ≠ k := fun hv => he (Fin.ext hv); omega)
    · intro t' ht'; rw [hca]
      have hne : ringThr G r₁ pid₀ t' ≠ ringThr G r₁ pid₀ thr := fun h => by
        have := congrArg Fin.val (ringThr_inj h).2.2; dsimp only [thr] at this; omega
      simp only [Function.update_of_ne hne]; exact htodo t' (by omega)
    · rw [hca]; simp only [Function.update_of_ne (fun h => hne_r (ringThr_inj h).1.symm)]; exact hlag)
    ⟨by rw [hc5]; exact hI4.1, htr5, by rw [hbv5]; omega, fun _ h => by omega, fun t _ => by
      rw [hc5]
      by_cases h0 : t = thr0 hT
      · subst h0; simp [Function.update_self]
      · simp only [Function.update_of_ne (fun h => h0 (ringThr_inj h).2.2)]
        have hnz : (t.val == 0) = false := beq_false_of_ne (fun hv => h0 (Fin.ext hv))
        simpa [hnz] using hI4.2.2.2.1 t t.isLt,
     by rw [hc5]; simp only [Function.update_of_ne (fun h => hne_r (ringThr_inj h).1.symm)]; exact hI4.2.2.2.2.2.1,
     by rw [hc5]; exact hI4.2.2.2.2.2.2⟩
  have hbar_geA : (⟨c6.mem, c6.history ++ [.segment (ringThr G r₁ pid₀ thr₁) ∅ ∅], c6.pending⟩ : Machine).count? l.initialCount (ctaBar G r₁ pid₀) = some (2 * T) := by
    change some (Counter.value (fun _ => 0) ((c6.history ++ [Occurrence.segment (ringThr G r₁ pid₀ thr₁) ∅ ∅]).filterMap Occurrence.event?) (ctaBar G r₁ pid₀)) = some (2 * T)
    rw [List.filterMap_append]; simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, List.append_nil]
    exact congrArg some (by change negBarVal c6 (ctaBar G r₁ pid₀) = 2 * T; rw [hI6.2.2.1]; omega)
  obtain ⟨sc7, c7, hr7, hc7⟩ := neg_ring_step_idle_fire (v := .noBarB) (G := G) (T := T) (hT := hT)
    (persist := persist) (reach := reach) (w := w) (vals := vals) (r₀ := r₀)
    (hI6.2.2.2.1 thr₁ thr₁.isLt) rfl rfl rfl rfl
    (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq) hI6.1 hI6.2.1
    (Fire.wait _ _ _ _ _ (2 * T) hbar_geA (by simp [Cmp.holds, negBarRoundA, ch₀, rid1]))
  have htr7 : NegTraceInv G r₀ c7.history := by
    rw [hc7]
    exact negTraceInv_append_issued (negTraceInv_append_seg hI6.2.1 _ _ _) rfl (by simp [barWaitEm])
      (fun _ => ⟨fun _ _ h => by simp [barWaitEm, Event.releaseOf?] at h, fun _ h => by simp [barWaitEm, Event.bump?] at h⟩)
      (fun hrk => (hrk (by simp [ringThr, ringCta, Agent.rankOf, r₁])).elim)
  have hfl0_7 : c7.mem.cell (G.flagAddr r₀ ch₀) = .of .nat 1 := by
    rw [hc7, hI6.2.2.2.2.2.2]
    rw [hmem3 _ (by simp [flagAddr]) (by simp [flagAddr])
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this)
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this),
        hmemR0 _ (by simp [flagAddr]) (by simp [flagAddr])
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, rsCntAddr] at this)
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, symmSigAddr] at this),
        hmem2 _ (by simp [flagAddr])
          (by intro h; have := congrArg Addr.region h; simp [flagAddr, cntAddr] at this)
          (fun h => hne_r (G.flagAddr_inj h).1.symm)]
    exact hfl0_1
  exact neg_finish_race (v := .noBarB) (G := G) (T := T) (hT := hT) (persist := persist)
    (reach := reach) (w := w) (vals := vals) (s₀ := s₀) (r₀ := r₀) (t₀ := t₀) (cl₀ := cl₀) (ch₀ := ch₀)
    (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans hr1 hr2) hrR0) hr3) hr4) hr5) hr6) hr7)
    (by rw [hc7]; exact hI6.1) htr7 hfl0_7
    (by rw [hc7]; dsimp only [r₁, pid₀, thr₁, rid1]; simp)
    (by rw [hc7]; simp only [Function.update_of_ne (fun h => hne_r (ringThr_inj h).1.symm)]; exact hI6.2.2.2.2.2.1)

end

#axiomsClean ringPTGeom_noBarA_not_drf
#axiomsClean ringPTGeom_noBarB_not_drf

end VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
