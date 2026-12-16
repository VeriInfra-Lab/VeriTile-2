import bench.dist.tutorials.T01.Proofs.Symbolic.State

/-! #1809. A finite completion from each reachable prefix. Pick the least unfinished producer or consumer turn and account for partial last queue rotations. -/

namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open VeriTile.Bench.T01.Fixed.SlotProtocol (Cursors Ordered copies)
open VeriTile.Bench.T01.Fixed.ConsumerOutput
open private prologueStmt from bench.dist.tutorials.T01.Proofs.Execution
open private NoInitiate not_inFlight_of_noInitiate from bench.dist.tutorials.T01.Proofs.WholeBridge
variable {g : Cfg}

def totalRemaining (ph : CTA g → Phase) : Nat :=
  ∑ q : CTA g, remaining q (ph q)

theorem totalRemaining_step {ph ph' : CTA g → Phase} {q : CTA g}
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
theorem mk_fire_step {rd initial s ph} (inv : StateInv (g := g) rd initial s ph)
    (q : CTA g) (e : Emission) (k : List (Option MemCell) → Cursor)
    (hpc : s.pc (ctaAgent q) = some (.waiting e [] k))
    (hact : e.actor = ctaAgent q)
    (hacc : e.event.AccessibleBy (hostLaunch g rd physicalWriter).symm (ctaAgent q))
    {mem : DistState} {v : Option MemCell}
    (hfire : Fire (hostLaunch g rd physicalWriter) s.toMachine e mem s.pending v) :
    ∃ t, step (hostLaunch g rd physicalWriter) s (.agent (ctaAgent q)) t := by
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
theorem mk_pure_segment_step {rd initial s ph} (inv : StateInv (g := g) rd initial s ph)
    (q : CTA g) (pc : Cursor) (hpc : s.pc (ctaAgent q) = some (.ready pc))
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    (evalState : BlockState) (code : List Stmt) (nextOpt : Option (SiteGroup × Cursor))
    (hprep : pc.prepare (launchArgs rd g.n q.1.val q.2.val) (s.mem.view (ctaAgent q)) = some ⟨⟨evalState, code⟩, nextOpt⟩)
    (hpure : code.all prologueStmt = Bool.true) :
    ∃ t, step (hostLaunch g rd physicalWriter) s (.agent (ctaAgent q)) t := by
  obtain ⟨hrun, hreads, hwrites, _, _, _, _, _⟩ :=
    pure_segment_info rd q pc s.mem inv.numRanks hret hinv evalState code nextOpt hprep hpure
  refine ⟨_, step.segment hpc rfl rfl ?_ hrun⟩
  intro p hpMem
  rw [hreads, hwrites] at hpMem
  simp at hpMem

/-- Any CTA in a non-done, non-`waitWait` phase can immediately take an S4 step. -/
theorem step_of_nonWait {rd initial s ph} (inv : StateInv (g := g) rd initial s ph)
    (q : CTA g) (hnd : ph q ≠ .done) (hnw : ∀ j, ph q ≠ .iter j .waitWait) :
    ∃ t, step (hostLaunch g rd physicalWriter) s (.agent (ctaAgent q)) t := by
  let l := hostLaunch g rd physicalWriter
  obtain ⟨hval, hpcq, hregq⟩ := inv.ctas q
  cases hph : ph q with
  | done => exact False.elim (hnd hph)
  | entry =>
    rw [hph] at hpcq
    obtain ⟨evalState, code, hprep, hpure, _, _⟩ := entry_prepare rd q s.mem (by simpa [PhaseRegs, hph] using hregq)
    exact mk_pure_segment_step inv q (body g.n q.1.val).start hpcq rfl rfl evalState code _ hprep hpure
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
        change (launchArgs rd g.n 0 0).symmetric "signal" = Bool.true
        cases rd <;> rfl'
      exact mk_fire_step inv q (setEv q j) (fun _ => curSetReady q j) hpcq rfl hacc hfire
    | setReady =>
      by_cases hnextIter : j + 1 < iterCount q
      · obtain ⟨evalState, code, hprep, hpure, _, _⟩ := setReady_prepare_next rd q hnextIter (s.mem.view (ctaAgent q)) hlive
        exact mk_pure_segment_step inv q (curSetReady q j) hpcq rfl rfl evalState code _ hprep hpure
      · have hlast : j + 1 = iterCount q := by omega
        have hprep := setReady_prepare_done rd q hlast (s.mem.view (ctaAgent q))
        exact mk_pure_segment_step inv q (curSetReady q j) hpcq rfl rfl _ [] none hprep rfl

/-- Predicate: turn `k < 2 * g.D` on destination rank `d` has not yet passed its wait. -/
def UnfinishedTurn (d : Fin g.n) (ph : CTA g → Phase) (k : Nat) : Prop :=
  k < 2 * g.D ∧
  if k % 2 = 0 then
    (gridOf ph (d, (k / 2) % 32)).producer ≤ 3 * ((k / 2) / 32)
  else
    (gridOf ph (d, (k / 2) % 32)).consumer ≤ 3 * ((k / 2) / 32)

/-- When all unfinished CTAs are parked at `waitWait`, the least unfinished turn on a
destination rank with an active CTA has an exact matching physical signal word and fires
under both `EQ` and `GE`. -/
theorem step_of_allWaiting {rd initial s ph} (hinit : HostInit g initial)
    (inv : StateInv (g := g) rd initial s ph) (q0 : CTA g) (j0 : Nat) (hq0 : ph q0 = .iter j0 .waitWait)
    (hallWait : ∀ q : CTA g, ph q = .done ∨ ∃ j, ph q = .iter j .waitWait) :
    ∃ c t, step (hostLaunch g rd physicalWriter) s c t := by
  classical
  let l := hostLaunch g rd physicalWriter
  let d := destRank q0
  have hj0 : j0 < iterCount q0 := by simpa [Phase.valid, hq0] using (inv.ctas q0).1
  have hi0 : itemOf q0 j0 < g.D := itemOf_bound hj0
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
  have hk_lt : k < 2 * g.D := hk_spec.1
  let i := k / 2
  have hi_lt : i < g.D := by omega
  let pos : Fin slots := ⟨i % 32, Nat.mod_lt _ (by decide)⟩
  let epoch := i / 32
  have hg_lt : epoch < (g.D + 31 - pos.val) / 32 := by
    dsimp [epoch, pos]; omega
  have hmod3 (q' : CTA g) (p' : Nat) : slotCursor q' (ph q') p' % 3 = 0 := by
    rcases hallWait q' with hdone | ⟨j', hww⟩
    · rw [hdone]; simp only [slotCursor]; omega
    · rw [hww]; simp only [slotCursor]; split <;> omega
  obtain ⟨w, hreadW, hordW⟩ := stateInv_represented hinit inv d pos
  by_cases heven : k % 2 = 0
  · let q := prodCTA d pos
    have hp : isProd q = Bool.true := prodCTA_isProd d pos
    have hdestq : destRank q = d := prodCTA_dest d pos
    have hcur_le : slotCursor q (ph q) pos.val ≤ 3 * epoch := by
      have h1 := hk_spec.2
      simp only [heven, ite_true] at h1
      simpa [gridOf, pos.isLt, q, pos, epoch, i] using h1
    have hnd : ph q ≠ .done := by
      intro hd; rw [hd] at hcur_le; simp only [slotCursor] at hcur_le; omega
    obtain ⟨j, hjw⟩ : ∃ j, ph q = .iter j .waitWait := by
      rcases hallWait q with hd | h; exact False.elim (hnd hd); exact h
    have hj_lt : j < iterCount q := by simpa [Phase.valid, hjw] using (inv.ctas q).1
    have hiq_lt : itemOf q j < g.D := itemOf_bound hj_lt
    -- Show `itemOf q j = i`
    have hiq_eq : itemOf q j = i := by
      have hle_i : itemOf q j ≤ i := by
        by_contra hgt
        rw [hjw] at hcur_le
        simp only [slotCursor] at hcur_le
        dsimp only [epoch, pos] at hcur_le ⊢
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
    -- Show physical signal word `w = 2 * epoch`
    have hw_eq : w = 2 * epoch := by
      have hprod_cur : (gridOf ph (d, pos.val)).producer = 3 * epoch := by
        simp [gridOf, pos.isLt, q, hjw, slotCursor, hiq_eq, pos, epoch]
      have hcons_mod : (gridOf ph (d, pos.val)).consumer % 3 = 0 := by
        simpa [gridOf, pos.isLt] using hmod3 (consCTA d pos) pos.val
      change Ordered (gridOf ph (d, pos.val)) w at hordW
      unfold Ordered at hordW
      have h3g : 3 * epoch / 3 = epoch := Nat.mul_div_right epoch (by decide)
      by_cases hg0 : epoch = 0
      · rw [hprod_cur, h3g, hg0] at hordW
        rcases hordW with ⟨_, h1, h2⟩ | ⟨_, h1, _⟩
        · rw [← h1] at h2; rw [hg0]; exact h2
        · omega
      · have hk'_lt : 2 * (i - 32) + 1 < k := by dsimp [epoch] at hg0; omega
        have hnotU := hk_min (2 * (i - 32) + 1) hk'_lt
        have hcons_gt : 3 * (epoch - 1) < (gridOf ph (d, pos.val)).consumer := by
          by_contra hle
          apply hnotU
          refine ⟨by omega, ?_⟩
          simp only [show ¬ ((2 * (i - 32) + 1) % 2 = 0) by omega, ite_false,
            show (2 * (i - 32) + 1) / 2 = i - 32 by omega,
            show (i - 32) % 32 = pos.val by dsimp [pos, epoch] at hg0 ⊢; omega,
            show (i - 32) / 32 = epoch - 1 by dsimp [epoch] at hg0 ⊢; omega]
          omega
        have hcg : epoch ≤ (gridOf ph (d, pos.val)).consumer / 3 := by omega
        rw [hprod_cur, h3g] at hordW
        rcases hordW with ⟨_, h1, h2⟩ | ⟨_, h1, _⟩
        · rw [← h1] at h2; exact h2
        · omega
    have hpcq : s.pc (ctaAgent q) = some (.waiting (waitEv rd q j) [] (fun _ => curWaitReady q j)) := by
      rw [(inv.ctas q).2.1, hjw]; rfl
    have hread_wait : s.toMachine.count? l.initialCount (.word (sig (destRank q) (itemOf q j % slots))) = some (2 * epoch) := by
      change (s.mem.cell (sig (destRank q) (itemOf q j % slots))).readAs .nat = some (2 * epoch)
      rw [hdestq, hiq_eq, ← hw_eq]
      exact hreadW
    have hfire : Fire l s.toMachine (waitEv rd q j) s.mem s.pending (some (.of .nat (2 * epoch))) := by
      simp only [waitEv, hp, ite_true, firstWait]
      exact Fire.wait (ctaAgent q) (.word (sig (destRank q) (itemOf q j % slots))) (waitCmp rd)
        (2 * (itemOf q j / slots)) (.atomic .sys .acquire) (2 * epoch) hread_wait
        (by rw [hiq_eq]; cases rd <;> simp [waitCmp, Cmp.holds, epoch, slots])
    have hacc : (waitEv rd q j).event.AccessibleBy l.symm (ctaAgent q) := by
      intro _ _ _ hmem
      simp only [waitEv, firstWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
      obtain ⟨_, rfl, _⟩ := hmem
      refine ⟨trivial, Or.inr ?_⟩
      change (launchArgs rd g.n 0 0).symmetric "signal" = Bool.true
      cases rd <;> rfl'
    obtain ⟨t, hst⟩ := mk_fire_step inv q (waitEv rd q j) (fun _ => curWaitReady q j) hpcq rfl hacc hfire
    exact ⟨_, t, hst⟩
  · -- Odd turn: consumer on `d`
    let q := consCTA d pos
    have hhp : isProd q = Bool.false := consCTA_isProd d pos
    have hdestq : destRank q = d := consCTA_dest d pos
    have hcur_le : slotCursor q (ph q) pos.val ≤ 3 * epoch := by
      have h1 := hk_spec.2
      simp only [heven, ite_false] at h1
      simpa [gridOf, pos.isLt, q, pos, epoch, i] using h1
    have hnd : ph q ≠ .done := by
      intro hd; rw [hd] at hcur_le; simp only [slotCursor] at hcur_le; omega
    obtain ⟨j, hjw⟩ : ∃ j, ph q = .iter j .waitWait := by
      rcases hallWait q with hd | h; exact False.elim (hnd hd); exact h
    have hj_lt : j < iterCount q := by simpa [Phase.valid, hjw] using (inv.ctas q).1
    have hiq_lt : itemOf q j < g.D := itemOf_bound hj_lt
    have hiq_eq : itemOf q j = i := by
      have hle_i : itemOf q j ≤ i := by
        by_contra hgt
        rw [hjw] at hcur_le
        simp only [slotCursor] at hcur_le
        dsimp only [epoch, pos] at hcur_le ⊢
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
    have hw_eq : w = 2 * epoch + 1 := by
      have hcons_cur : (gridOf ph (d, pos.val)).consumer = 3 * epoch := by
        simp [gridOf, pos.isLt, q, hjw, slotCursor, hiq_eq, pos, epoch]
      have hprod_mod : (gridOf ph (d, pos.val)).producer % 3 = 0 := by
        simpa [gridOf, pos.isLt] using hmod3 (prodCTA d pos) pos.val
      have hk'_lt : 2 * i < k := by omega
      have hnotU := hk_min (2 * i) hk'_lt
      have hprod_gt : 3 * epoch < (gridOf ph (d, pos.val)).producer := by
        by_contra hle
        apply hnotU
        refine ⟨by omega, ?_⟩
        simp only [show (2 * i) % 2 = 0 by omega, ite_true, show 2 * i / 2 = i by omega]
        exact Nat.le_of_not_lt hle
      have h3g : 3 * epoch / 3 = epoch := Nat.mul_div_right epoch (by decide)
      have hpg : epoch + 1 ≤ (gridOf ph (d, pos.val)).producer / 3 := by omega
      change Ordered (gridOf ph (d, pos.val)) w at hordW
      unfold Ordered at hordW
      rw [hcons_cur, h3g] at hordW
      rcases hordW with ⟨_, h1, _⟩ | ⟨_, _, h2⟩
      · omega
      · exact h2
    have hpcq : s.pc (ctaAgent q) = some (.waiting (waitEv rd q j) [] (fun _ => curWaitReady q j)) := by
      rw [(inv.ctas q).2.1, hjw]; rfl
    have hread_wait : s.toMachine.count? l.initialCount (.word (sig (destRank q) (itemOf q j % slots))) = some (2 * epoch + 1) := by
      change (s.mem.cell (sig (destRank q) (itemOf q j % slots))).readAs .nat = some (2 * epoch + 1)
      rw [hdestq, hiq_eq, ← hw_eq]
      exact hreadW
    have hfire : Fire l s.toMachine (waitEv rd q j) s.mem s.pending (some (.of .nat (2 * epoch + 1))) := by
      simp only [waitEv, hhp, Bool.false_eq_true, ite_false, firstWait]
      exact Fire.wait (ctaAgent q) (.word (sig (destRank q) (itemOf q j % slots))) (waitCmp rd)
        (2 * (itemOf q j / slots) + 1) (.atomic .sys .acquire) (2 * epoch + 1) hread_wait
        (by rw [hiq_eq]; cases rd <;> simp [waitCmp, Cmp.holds, epoch, slots])
    have hacc : (waitEv rd q j).event.AccessibleBy l.symm (ctaAgent q) := by
      intro _ _ _ hmem
      simp only [waitEv, firstWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
      obtain ⟨_, rfl, _⟩ := hmem
      refine ⟨trivial, Or.inr ?_⟩
      change (launchArgs rd g.n 0 0).symmetric "signal" = Bool.true
      cases rd <;> rfl'
    obtain ⟨t, hst⟩ := mk_fire_step inv q (waitEv rd q j) (fun _ => curWaitReady q j) hpcq rfl hacc hfire
    exact ⟨_, t, hst⟩

/-- From any state satisfying `StateInv`, a finite S4 continuation reaches `Complete`. -/
theorem complete_from_stateInv {rd initial} (hinit : HostInit g initial) :
    ∀ n (s : Config Cursor) (ph : CTA g → Phase),
      StateInv (g := g) rd initial s ph → totalRemaining ph = n →
      ∃ rest t, Run (hostLaunch g rd physicalWriter) s rest t ∧ Complete t := by
  intro n
  induction n with
  | zero =>
    intro s ph inv hzero
    have hallDone : ∀ q : CTA g, ph q = .done := by
      intro q
      have hrem0 : remaining q (ph q) = 0 := by
        have hle : remaining q (ph q) ≤ ∑ x : CTA g, remaining x (ph x) :=
          Finset.single_le_sum (f := fun x : CTA g => remaining x (ph x)) (fun x _ => Nat.zero_le _) (Finset.mem_univ q)
        have hzero' : ∑ x : CTA g, remaining x (ph x) = 0 := hzero
        omega
      cases h : ph q with
      | done => rfl
      | entry => rw [h] at hrem0; simp [remaining] at hrem0
      | iter j k => rw [h] at hrem0; simp [remaining] at hrem0; cases k <;> simp [StepKind.ord] at hrem0
    refine ⟨[], s, .nil s, ?_, ?_⟩
    · intro a
      by_cases hex : ∃ q : CTA g, ctaAgent q = a
      · obtain ⟨q, rfl⟩ := hex
        rw [(inv.ctas q).2.1, hallDone q]; rfl
      · exact inv.outsideNone a (fun q h => hex ⟨q, h⟩)
    · intro o ho; rw [inv.pending] at ho; cases ho
  | succ n ih =>
    intro s ph inv hn
    have hexAct : ∃ q : CTA g, ph q ≠ .done := by
      by_contra hall
      push Not at hall
      have h0 : totalRemaining ph = 0 := by
        unfold totalRemaining
        apply Finset.sum_eq_zero
        intro q _; rw [hall q]; rfl
      omega
    have hstep : ∃ c s', step (hostLaunch g rd physicalWriter) s c s' := by
      by_cases hnonW : ∃ q : CTA g, ph q ≠ .done ∧ ∀ j, ph q ≠ .iter j .waitWait
      · obtain ⟨q, hnd, hnw⟩ := hnonW
        obtain ⟨t, hst⟩ := step_of_nonWait inv q hnd hnw
        exact ⟨.agent (ctaAgent q), t, hst⟩
      · push Not at hnonW
        obtain ⟨q0, hnd0⟩ := hexAct
        obtain ⟨j0, hj0⟩ := hnonW q0 hnd0
        have hallW : ∀ q : CTA g, ph q = .done ∨ ∃ j, ph q = .iter j .waitWait := fun q =>
          if hd : ph q = .done then Or.inl hd else Or.inr (hnonW q hd)
        exact step_of_allWaiting hinit inv q0 j0 hj0 hallW
    obtain ⟨c, s', hst⟩ := hstep
    obtain ⟨ph', inv', q, hother, hdec⟩ := stateInv_step inv hst
    have hrem' : totalRemaining ph' = n := by
      have htot := totalRemaining_step hother hdec
      omega
    obtain ⟨rest, t, hrun, hcomp⟩ := ih s' ph' inv' hrem'
    exact ⟨c :: rest, t, .cons hst hrun, hcomp⟩

/-- T01 all-prefix progress. From every reachable prefix of
`hostLaunch g rd physicalWriter` started at any admissible host state, a finite S4 continuation
reaches `Complete`. -/
theorem canComplete_of_hostInit (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit g initial) :
    CanCompleteFromEveryPrefix (hostLaunch g rd physicalWriter) initial := by
  intro pre s hpre
  obtain ⟨ph, inv⟩ := stateInv_run rd hinit hpre
  exact complete_from_stateInv hinit (totalRemaining ph) s ph inv rfl

#axiomsClean totalRemaining_step
#print_trust_assumptions totalRemaining_step
#axiomsClean mk_fire_step
#print_trust_assumptions mk_fire_step
#axiomsClean mk_pure_segment_step
#print_trust_assumptions mk_pure_segment_step
#axiomsClean step_of_nonWait
#print_trust_assumptions step_of_nonWait
#axiomsClean step_of_allWaiting
#print_trust_assumptions step_of_allWaiting
#axiomsClean complete_from_stateInv
#print_trust_assumptions complete_from_stateInv
#axiomsClean canComplete_of_hostInit
#print_trust_assumptions canComplete_of_hostInit

end VeriTile.Bench.T01.Symbolic

#stmtSurfaceSubset VeriTile.Bench.T01.Symbolic.canComplete_of_hostInit ⊆
  [VeriTile.Bench.T01.Fixed.ConsumerOutput.physicalWriter, VeriTile.Bench.T01.Symbolic.Cfg,
   VeriTile.Bench.T01.Symbolic.HostInit, VeriTile.Bench.T01.Symbolic.hostLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.DistState,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Frontend.TritonDist.DL.WaitReading]
