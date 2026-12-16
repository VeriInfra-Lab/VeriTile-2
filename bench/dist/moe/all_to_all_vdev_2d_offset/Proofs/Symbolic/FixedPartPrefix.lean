import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.LaunchModel
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-! # D2 (#1812). Obligations for a metadata component and safety of the fixed prefix. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel
attribute [local instance] Classical.propDecidable
variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.FixedPart
  (FaultyAt fault_cases startOf StartInv run_snoc segAt SegInv segInv_run
   progEmits_take_succ issued_of_lt progEmits_issued progEmits_take_prefix)
open private mem_flat step_single wait_fires_or_blocked flat_take_lt within_self
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-- `a` is at a component position of `s`: an agent other than the launch CTAs, or CTA 0
before its first grid arrival (ready at most at its last component segment `cta0Last`, or
waiting in one of the component's groups). -/
def InComponent (m : Meta W) (s : Config Nat) (a : Agent) : Prop :=
  ctaOf W a = none ∨ ∃ r : Fin W, a = cta r 0 ∧
    match s.pc a with
    | some (.ready k) => k ≤ (m.cta0 r).length
    | some (.waiting ..) => (progEmits s.history a).length < (flat (m.cta0 r)).length
    | none => False

/-- Position `i` of `h` is a component occurrence: by an agent other than the launch CTAs, or by
CTA 0 of some rank before its first grid arrival. -/
def CompOcc (W : Nat) (h : History) (i : Nat) : Prop :=
  ∃ o, h[i]? = some o ∧
    (ctaOf W o.owner = none ∨ ∃ r : Fin W, o.owner = cta r 0 ∧ ∀ j ≤ i, ¬ FirstArrival h r j)

/-- The component is done: every agent other than the launch CTAs has returned, and CTA 0 of
each rank has issued all its component emissions and its first grid arrival. -/
def CompDone (m : Meta W) (s : Config Nat) : Prop :=
  (∀ a, ctaOf W a = none → s.pc a = none) ∧
    ∀ r : Fin W, (flat (m.cta0 r)).length < (progEmits s.history (cta r 0)).length

/-- The structural part of the component obligations: `Meta.Sound`, and the extra agents start
no transfer. -/
structure _root_.VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel.Meta.Structural (m : Meta W) : Prop where
  sound : m.Sound
  lanesNoTransfer : ∀ a pl, ctaOf W a = none → m.lanes a = some pl →
    ∀ st ∈ pl.steps, ∀ x ∈ st.emits, ∀ t, x.event ≠ .initiate t

/-- **The component obligations.** The structural part (`Meta.Structural`) and the run-level
obligations. What a SIMT-region component proves so that the fixed part's theorems apply. Step
2b proves this under either answer to the owner question; the helpers that need only the
structural part take only `Meta.Structural`, so step 2b can use them while proving the rest. -/
structure _root_.VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel.Meta.Behaves (P : Params W) (m : Meta W) (reach : ShmemReach) (w : CellWrites) : Prop
    extends m.Structural where
  noFault : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ a, InComponent m f a → ¬ FaultyAt (d2Launch P m reach w) f a
  /-- The component is race-free within itself. -/
  drfWithin : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ (i j : Nat) (x y : Occurrence) (p : Addr) (k k' : AccessKind) (mo mo' : Mode), i < j →
      f.history[i]? = some x → f.history[j]? = some y →
      CompOcc W f.history i → CompOcc W f.history j → x.access p k mo → y.access p k' mo' →
      (k.writes = true ∨ k'.writes = true) → ¬ Mode.AtomicFor x.owner y.owner mo mo' →
      HB (d2Launch P m reach w) f.history p i j
  /-- The component writes only its own cells (`MetaCell`). -/
  writesIn : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode), f.history[i]? = some o →
      CompOcc W f.history i → o.access p k mo → k.writes = true → MetaCell W p
  /-- Every component write of a global cell of rank `r`, and every component access of a
  cell the fixed part writes there (`recv_data`, `source_offset`), happens before (for that
  cell) CTA 0's first grid arrival on rank `r`. -/
  before : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode), f.history[i]? = some o →
      CompOcc W f.history i → o.access p k mo → ∀ r : Fin W, p.space = .global r.val →
      (k.writes = true ∨ p.region = ("recv_data" : RegionName) ∨ p.region = ("source_offset" : RegionName)) →
      ∀ j, FirstArrival f.history r j → HB (d2Launch P m reach w) f.history p i j
  /-- From every reachable configuration, the component can finish (`CompDone`). -/
  progress : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∃ rest g, Run (d2Launch P m reach w) f rest g ∧ CompDone m g

/-! ## 2. Plans and their events -/

/-- CTA `(r, pid)`'s component prefix (CTA 0's metadata phase, empty for CTA 1). -/
def pre (m : Meta W) (r : Fin W) (pid : Fin 2) : List Step := if pid = 0 then m.cta0 r else []

/-- CTA `(r, pid)`'s segment before its first grid arrival. -/
def first (m : Meta W) (r : Fin W) (pid : Fin 2) : Segment := if pid = 0 then m.cta0Last r else idleSeg (cta r pid)

theorem plan_cta (P : Params W) (m : Meta W) (r : Fin W) (pid : Fin 2) :
    plan P m (cta r pid) = some ⟨pre m r pid ++ mainSteps P r pid (first m r pid), writeback P r pid⟩ := by
  simp [plan, pre, first]

theorem plan_lane {P : Params W} {m : Meta W} {a : Agent} (h : ctaOf W a = none) : plan P m a = m.lanes a := by
  simp [plan, h]

/-- Every emission a program has issued is an emission of its plan. -/
theorem mem_flat_of_progEmits {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {a : Agent} {x : Emission} (hx : x ∈ progEmits s.history a) :
    ∃ pl, plan P m a = some pl ∧ x ∈ flat pl.steps := by
  have hc := inv.cursor a
  cases hpc : s.pc a with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨-, h⟩ | ⟨pl, hpl, h⟩
    · rw [h] at hx; cases hx
    · exact ⟨pl, hpl, h ▸ hx⟩
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k =>
      obtain ⟨pl, hpl, -, h⟩ := hc
      exact ⟨pl, hpl, ((List.take_prefix _ _).flatMap _).subset (h ▸ hx)⟩
    | waiting _ _ _ =>
      obtain ⟨pl, k, -, hpl, -, -, -, -, h⟩ := hc
      exact ⟨pl, hpl, ((List.take_prefix _ _).flatMap _).subset (h ▸ hx)⟩

/-- Every initiation of a plan is a get of the fixed part, issued by its CTA. -/
theorem plan_initiate {P : Params W} {m : Meta W}
    (hb : m.Structural) {b : Agent} {pl : Plan} (hpl : plan P m b = some pl)
    {st : Step} (hst : st ∈ pl.steps) {x : Emission} (hx : x ∈ st.emits) {t : Transfer}
    (ht : x.event = .initiate t) :
    ∃ r pid k, b = cta r pid ∧ x.actor = cta r pid ∧ k ∈ P.tasks r pid ∧ t = getT P r pid k := by
  cases hrole : ctaOf W b with
  | none =>
    rw [plan_lane hrole] at hpl
    exact absurd ht (hb.lanesNoTransfer b pl hrole hpl st hst x hx t)
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    have := ctaOf_eq_some hrole; subst this
    rw [plan_cta] at hpl; cases hpl
    rcases List.mem_append.mp hst with h | h
    · simp only [pre] at h
      split at h
      · rename_i h0; subst h0
        exact absurd ht (((hb.sound.cta0 r st h).2.2.2 x hx).2.2 t)
      · cases h
    · simp only [mainSteps, getSteps, quietStep, List.mem_cons, List.mem_append, List.mem_map,
        List.not_mem_nil, or_false] at h
      rcases h with rfl | rfl | ⟨k, hk, rfl⟩ | rfl | rfl | rfl <;>
        simp [ev, emitE, Step.emits] at hx <;> subst hx <;> simp at ht
      exact ⟨r, pid, k, rfl, rfl, hk, ht.symm⟩

/-- Every initiation in a reachable trace is a get of the fixed part. -/
theorem initiate_classify {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {a : Agent} {t : Transfer} (ht : (a, Event.initiate t) ∈ f.trace) :
    ∃ r pid k, t = getT P r pid k := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  obtain ⟨o, ho, hev⟩ := List.mem_filterMap.mp ht
  cases o with
  | segment => simp [Occurrence.event?] at hev
  | delivered => simp [Occurrence.event?] at hev
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
    have hx : x ∈ progEmits f.history b :=
      List.mem_filterMap.mpr ⟨.issued b x, ho, by simp⟩
    obtain ⟨pl, hpl, hxf⟩ := mem_flat_of_progEmits inv hx
    obtain ⟨st, hst, hxst⟩ := mem_flat hxf
    obtain ⟨r, pid, k, -, -, -, rfl⟩ := plan_initiate hb hpl hst hxst hev.2
    exact ⟨r, pid, k, rfl⟩

/-- Only the gets' receive rows are ever in flight. -/
theorem not_inFlight {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {q : Addr} (hq : q.region ≠ "recv_data") : ¬ InFlight f.trace q := by
  rintro ⟨t, hpos, hqt⟩
  have : 0 < f.trace.countP (fun x => x.2 = .initiate t) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨x, hx, hxe⟩ := List.countP_pos_iff.mp this
  have hxe' : x.2 = .initiate t := by simpa using hxe
  obtain ⟨r, pid, k, rfl⟩ := initiate_classify hb run (a := x.1) (by rw [← hxe']; exact hx)
  simp only [getT, List.mem_map, List.mem_range] at hqt
  obtain ⟨i, -, rfl⟩ := hqt
  exact hq rfl

/-! ## 3. The fixed part never faults -/

/-- The segments of the fixed part. -/
def FixedSeg (P : Params W) (r : Fin W) (pid : Fin 2) (sg : Segment) : Prop :=
  sg = idleSeg (cta r pid) ∨
  (∃ k, sg = readOnlySeg (cta r pid) {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k}) ∨
  sg = writeback P r pid

theorem fixedSeg_steps {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin W} {pid : Fin 2} {k : Nat} (hpc : f.pc (cta r pid) = some (.ready k))
    (hseg : FixedSeg P r pid (((d2Launch P m reach w).program (cta r pid)).segment k)) :
    ∃ next, step (d2Launch P m reach w) f (.agent (cta r pid)) next := by
  set sg := ((d2Launch P m reach w).program (cta r pid)).segment k with hsg
  have hacc : ∀ q : Addr, q.space = .global r.val → q.region ≠ "recv_data" →
      AccessibleAt isSymm (cta r pid) q ∧ ¬ InFlight f.trace q := fun q hs hr =>
    ⟨⟨by rw [hs]; exact accessible_global _ _, by rw [hs]; exact .inl rfl⟩, not_inFlight hb run hr⟩
  rcases hseg with h | ⟨j, h⟩ | h <;> rw [h] at hsg
  · exact ⟨_, step.segment hpc hsg rfl (fun p hp => by simp [idleSeg] at hp) rfl⟩
  · refine ⟨_, step.segment hpc hsg rfl (fun p hp => ?_) rfl⟩
    simp only [readOnlySeg, Set.union_empty, Set.mem_insert_iff,
      Set.mem_singleton_iff] at hp
    rcases hp with rfl | rfl | rfl <;> exact hacc _ rfl (by simp [outSplitsCell, srcOffCell, localOffCell])
  · refine ⟨_, step.segment hpc hsg rfl (fun p hp => ?_) rfl⟩
    simp only [writeback, copySeg, Set.mem_union, Set.mem_image, Set.mem_setOf_eq] at hp
    rcases hp with ⟨q, ⟨j, -, rfl⟩, rfl⟩ | ⟨j, -, rfl⟩
    · exact hacc _ rfl (by simp)
    · exact hacc _ rfl (by simp [srcOffCell])

theorem seg_eq (P : Params W) (m : Meta W) (reach : ShmemReach) (w : CellWrites) (a : Agent) (k : Nat) :
    ((d2Launch P m reach w).program a).segment k =
      match plan P m a with
      | none => idleSeg a
      | some pl => match pl.steps[k]? with
        | some st => st.seg
        | none => pl.last := rfl

/-- The segment at a fixed ready position. -/
theorem fixedSeg_at (P : Params W) (m : Meta W) (reach : ShmemReach) (w : CellWrites) {r : Fin W} {pid : Fin 2}
    {k : Nat} (hk : (pre m r pid).length ≤ k)
    (hfirst : k = (pre m r pid).length → first m r pid = idleSeg (cta r pid)) :
    FixedSeg P r pid (((d2Launch P m reach w).program (cta r pid)).segment k) := by
  rw [seg_eq, plan_cta]
  dsimp only
  cases hget : (pre m r pid ++ mainSteps P r pid (first m r pid))[k]? with
  | none => exact .inr (.inr rfl)
  | some st =>
    dsimp only
    rw [List.getElem?_append_right hk] at hget
    obtain ⟨j, hj⟩ : ∃ j, k - (pre m r pid).length = j := ⟨_, rfl⟩
    rw [hj] at hget
    cases j with
    | zero =>
      simp only [mainSteps, List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget; exact .inl (hfirst (by omega))
    | succ j =>
      have hmem : st ∈ (mainSteps P r pid (first m r pid)).tail := by
        simp only [mainSteps, List.getElem?_cons_succ] at hget
        simpa [mainSteps] using List.mem_of_getElem? hget
      simp only [mainSteps, List.tail_cons, getSteps, quietStep, List.mem_cons, List.mem_append,
        List.mem_map, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | ⟨k, -, rfl⟩ | rfl | rfl | rfl
      · exact .inl rfl
      · exact .inr (.inl ⟨k, rfl⟩)
      · exact .inl rfl
      · exact .inl rfl
      · exact .inl rfl

/-- The groups of the fixed part: singletons, each a grid arrival, a grid wait, a get or the
quiet. -/
theorem mainSteps_group (P : Params W) (r : Fin W) (pid : Fin 2) (fs : Segment) {st : Step}
    (hst : st ∈ mainSteps P r pid fs) : st.tail = [] ∧
      (st.head = emitE (cta r pid) (.bump (gridArrive r)) ∨
       (∃ n, st.head = emitE (cta r pid) (.wait (gridBar r) .ge n (.atomic .gpu .acquire))) ∨
       (∃ k, st.head = emitE (cta r pid) (.initiate (getT P r pid k))) ∨
       st.head = emitE (cta r pid) (.wait (.delivered (cta r pid)) .ge (P.tasks r pid).length (.shmem .acquire))) := by
  simp only [mainSteps, getSteps, quietStep, List.mem_cons, List.mem_append, List.mem_map,
    List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | ⟨k, -, rfl⟩ | rfl | rfl | rfl
  · exact ⟨rfl, .inl rfl⟩
  · exact ⟨rfl, .inr (.inl ⟨2, rfl⟩)⟩
  · exact ⟨rfl, .inr (.inr (.inl ⟨k, rfl⟩))⟩
  · exact ⟨rfl, .inr (.inr (.inr rfl))⟩
  · exact ⟨rfl, .inl rfl⟩
  · exact ⟨rfl, .inr (.inl ⟨4, rfl⟩)⟩

/-- **No fixed position faults.** A CTA at a fixed position (after CTA 0's component) is never
faulty: its segment runs, its arrivals and gets fire, and each of its waits (the two grid
waits, the quiet) fires or is blocked by a `BlockedGroup`. -/
theorem fixed_not_faulty {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (r : Fin W) (pid : Fin 2) (hnc : ¬ InComponent m f (cta r pid)) :
    ¬ FaultyAt (d2Launch P m reach w) f (cta r pid) := by
  rintro ⟨cur, hpc, hns, hmatch⟩
  have inv := plan_inv (plan_ok P m hb.sound) run
  have hc := inv.cursor (cta r pid)
  rw [hpc] at hc
  have hnc0 : pid = 0 → ¬ match f.pc (cta r 0) with
      | some (.ready k) => k ≤ (m.cta0 r).length
      | some (.waiting ..) => (progEmits f.history (cta r 0)).length < (flat (m.cta0 r)).length
      | none => False := by
    intro h0 hm; subst h0; exact hnc (.inr ⟨r, rfl, hm⟩)
  cases cur with
  | ready k =>
    obtain ⟨pl, hpl, -, -⟩ := hc
    apply hns
    refine fixedSeg_steps hb run hpc (fixedSeg_at P m reach w ?_ ?_)
    · by_cases h0 : pid = 0
      · subst h0; have := hnc0 rfl; rw [hpc] at this; simp only [pre, if_true] at this ⊢; omega
      · simp [pre, h0]
    · intro hk
      by_cases h0 : pid = 0
      · subst h0; have := hnc0 rfl; rw [hpc] at this; simp only [pre, if_true] at this hk; omega
      · simp [first, h0]
  | waiting h t cont =>
    obtain ⟨pl, k, st, hpl, hget, rfl, rfl, -, hpref⟩ := hc
    rw [plan_cta] at hpl; cases hpl
    have hk : (pre m r pid).length ≤ k := by
      by_contra hlt
      have hlt : k < (pre m r pid).length := by omega
      by_cases h0 : pid = 0
      · subst h0
        have := hnc0 rfl
        rw [hpc] at this
        apply this
        dsimp only at hpref ⊢
        rw [hpref, List.take_append_of_le_length (by omega)]
        simpa [pre] using flat_take_lt hlt
      · simp [pre, h0] at hlt
    dsimp only at hget
    rw [List.getElem?_append_right hk] at hget
    obtain ⟨htail, hhead⟩ := mainSteps_group P r pid _ (List.mem_of_getElem? hget)
    rw [htail] at hpc hmatch
    have own : ∀ x ∈ [st.head], x.actor.within (cta r pid) := by
      intro x hx; simp only [List.mem_singleton] at hx; subst hx
      rcases hhead with h | ⟨_, h⟩ | ⟨_, h⟩ | h <;> rw [h] <;> exact within_self _
    have noBump : ∀ e : Event, (∃ b, e = .bump b ∧ (∀ p, b.counter ≠ .word p) ∧ ∀ n o, b ≠ ⟨.rendezvous n, .add, 1, .shmem o⟩) ∨
        (∀ b, e ≠ .bump b) → ¬ PendingFence f.toMachine (emitE (cta r pid) e) := by
      intro e he
      rintro (⟨_, _, _, _, b, p, _, -, -, -, -, heb, hbc, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
      · rcases he with ⟨b', rfl, hb'⟩ | he
        · simp only [emitE, Event.bump.injEq] at heb; subst heb; exact hb'.1 p hbc
        · exact he b heb
      · rcases he with ⟨b', rfl, hb'⟩ | he
        · simp only [emitE, Event.bump.injEq] at heb; subst heb; exact hb'.2 n o rfl
        · exact he _ heb
    rcases hhead with h | ⟨n, h⟩ | ⟨j, h⟩ | h <;> rw [h] at hpc hmatch own
    · exact hns (step_single hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
        (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
        (noBump _ (.inl ⟨_, rfl, fun p => by simp [gridArrive, gridBar], fun n o h => by simp [gridArrive] at h⟩))
        (.bump _ _ (Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)) (fun _ => rfl)))
    · rcases wait_fires_or_blocked (fun p => by simp [gridBar]) hpc with h | h
      · exact hns h
      · exact hmatch ⟨own, h⟩
    · exact hns (step_single hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, getT] at hm)
        (by intro _ _ _ hm; simp [emitE, Event.accesses, getT] at hm)
        (noBump _ (.inr fun b => by simp))
        (.initiate _ _ (by simp [getT])))
    · rcases wait_fires_or_blocked (fun p => by simp) hpc with h | h
      · exact hns h
      · exact hmatch ⟨own, h⟩

/-- **No pending fault.** Every pending transfer is a get of the fixed part: its completion is
accessible to its issuer (the receive rows are the issuer's own, the send rows are symmetric),
touches only global memory, adds to a delivery counter and signals no word. -/
theorem no_pendingFault {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f) :
    ∀ o ∈ f.pending, ¬ PendingFault (d2Launch P m reach w) f o := by
  intro o ho
  obtain ⟨a, pc, σ, h, t, k, nx, x, hx, hown, hev⟩ := run.pending_within o ho
  simp only [d2Launch, planLaunch] at nx
  cases hpl : plan P m a with
  | none => rw [hpl] at nx; cases nx
  | some pl =>
    rw [hpl] at nx
    cases hst : pl.steps[pc]? with
    | none => simp [hst] at nx
    | some st =>
      simp only [hst, Next.emitGroup.injEq] at nx
      obtain ⟨rfl, rfl, -⟩ := nx
      obtain ⟨r, pid, j, -, hact, -, htr⟩ := plan_initiate hb hpl (List.mem_of_getElem? hst) hx hev
      rw [hact] at hown
      rintro (bad | ⟨_, p, _, hp, dead⟩ | ⟨b, hbc, -, hnone⟩ | ⟨b, p, hbc, hw, -⟩)
      · apply bad
        intro kd p mo hp
        rw [htr] at hp; rw [← hown]
        simp only [Event.accesses, getT, List.mem_append, List.mem_map, List.mem_range,
          if_true, Option.map_some, Option.getD_some, Bump.accesses] at hp
        rcases hp with (⟨_, ⟨i, -, rfl⟩, h⟩ | ⟨_, ⟨i, -, rfl⟩, h⟩) | hp
        · cases h; exact ⟨accessible_global _ _, .inl rfl⟩
        · cases h; exact ⟨accessible_global _ _, .inr rfl⟩
        · simp at hp
      · rw [htr] at hp
        simp only [Event.accesses, getT, List.mem_append, List.mem_map, List.mem_range,
          if_true, Option.map_some, Option.getD_some, Bump.accesses] at hp
        rcases hp with (⟨_, ⟨i, -, rfl⟩, h⟩ | ⟨_, ⟨i, -, rfl⟩, h⟩) | hp
        · cases h; exact dead trivial
        · cases h; exact dead trivial
        · simp at hp
      · rw [htr] at hbc; simp only [getT, Option.some.injEq] at hbc; subst hbc
        simp [Machine.count?] at hnone
      · rw [htr] at hbc; simp only [getT, Option.some.injEq] at hbc; subst hbc
        cases hw

/-- **`d2_noFault`.** For every component with `Meta.Behaves`, no reachable configuration of
the D2 launch is a `Fault`. -/
theorem d2_noFault {P : Params W} {m : Meta W} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    ∀ sched f, Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
      ¬ Fault (d2Launch P m reach w) f := by
  intro sched f run hf
  rcases fault_cases hf with ⟨a, ha⟩ | ⟨o, ho, hpf⟩
  · by_cases hc : InComponent m f a
    · exact hb.noFault init hpre sched f run a hc ha
    · cases hrole : ctaOf W a with
      | none => exact hc (.inl hrole)
      | some rp =>
        obtain ⟨r, pid⟩ := rp
        have := ctaOf_eq_some hrole; subst this
        exact fixed_not_faulty hb.toStructural run r pid hc ha
  · exact no_pendingFault hb.toStructural run o ho hpf

/-! ## 5. The fixed part's emissions, tasks and receive rows -/

/-- The emissions of the fixed part, in program order. -/
theorem flat_main (P : Params W) (r : Fin W) (pid : Fin 2) (fs : Segment) :
    flat (mainSteps P r pid fs) =
      emitE (cta r pid) (.bump (gridArrive r)) ::
      emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ::
      ((P.tasks r pid).map (fun k => emitE (cta r pid) (.initiate (getT P r pid k))) ++
       [emitE (cta r pid) (.wait (.delivered (cta r pid)) .ge (P.tasks r pid).length (.shmem .acquire)),
        emitE (cta r pid) (.bump (gridArrive r)),
        emitE (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire))]) := by
  simp only [flat, mainSteps, getSteps, quietStep, ev, List.flatMap_cons, List.flatMap_append,
    Step.emits, List.cons_append, List.nil_append, List.flatMap_nil, List.append_nil]
  congr 2
  generalize P.tasks r pid = ts
  induction ts <;> simp_all [Step.emits]

/-- The emission list of CTA `(r, pid)`. -/
abbrev ctaSteps (P : Params W) (m : Meta W) (r : Fin W) (pid : Fin 2) : List Step :=
  pre m r pid ++ mainSteps P r pid (first m r pid)

/-- The emissions of the component prefix touch no grid counter and start no transfer. -/
theorem pre_emits {m : Meta W} (hm : m.Sound) {r : Fin W} {pid : Fin 2} {x : Emission} (hx : x ∈ flat (pre m r pid)) :
    FixedFree W x.event ∧ ∀ t, x.event ≠ .initiate t := by
  obtain ⟨st, hst, hxs⟩ := mem_flat hx
  simp only [pre] at hst
  split at hst
  · rename_i h0; subst h0
    exact ((hm.cta0 r st hst).2.2.2 x hxs).2
  · cases hst

theorem getElem_flat_base {P : Params W} {m : Meta W} {r : Fin W} {pid : Fin 2} {n : Nat} {x : Emission}
    (h : (flat (ctaSteps P m r pid))[n]? = some x) (hn : (flat (pre m r pid)).length ≤ n) :
    (flat (mainSteps P r pid (first m r pid)))[n - (flat (pre m r pid)).length]? = some x := by
  rw [show flat (ctaSteps P m r pid) = flat (pre m r pid) ++ flat (mainSteps P r pid (first m r pid)) by
    simp [ctaSteps, flat]] at h
  rwa [List.getElem?_append_right hn] at h

/-- In CTA `(r, pid)`'s emissions, every initiation comes after the first grid wait. -/
theorem initiate_after_wait {P : Params W} {m : Meta W} (hm : m.Sound) {r : Fin W} {pid : Fin 2} {n : Nat}
    {x : Emission} (h : (flat (ctaSteps P m r pid))[n]? = some x) {t : Transfer}
    (ht : x.event = .initiate t) : (flat (pre m r pid)).length + 2 ≤ n := by
  by_cases hn : (flat (pre m r pid)).length ≤ n
  · have h' := getElem_flat_base h hn
    rw [flat_main] at h'
    by_contra hlt
    obtain ⟨j, hj⟩ : ∃ j, n - (flat (pre m r pid)).length = j := ⟨_, rfl⟩
    rw [hj] at h'
    match j, hj with
    | 0, _ => simp at h'; subst h'; simp [emitE] at ht
    | 1, _ => simp at h'; subst h'; simp [emitE] at ht
    | j + 2, hj => omega
  · have hx : x ∈ flat (pre m r pid) := by
      simp only [ctaSteps, flat, List.flatMap_append] at h
      rw [List.getElem?_append_left (by simpa [flat] using Nat.lt_of_not_le hn)] at h
      exact List.mem_of_getElem? h
    exact absurd ht ((pre_emits hm hx).2 t)

/-- The emission right after the component is the first grid arrival, then the first grid wait. -/
theorem flat_base (P : Params W) (m : Meta W) (r : Fin W) (pid : Fin 2) :
    (flat (ctaSteps P m r pid))[(flat (pre m r pid)).length]? = some (emitE (cta r pid) (.bump (gridArrive r))) ∧
    (flat (ctaSteps P m r pid))[(flat (pre m r pid)).length + 1]? =
      some (emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire))) := by
  simp only [ctaSteps, flat, List.flatMap_append]
  constructor
  · rw [List.getElem?_append_right (by simp)]
    simpa [flat] using congrArg (·[0]?) (flat_main P r pid (first m r pid))
  · rw [List.getElem?_append_right (by simp)]
    simpa [flat] using congrArg (·[1]?) (flat_main P r pid (first m r pid))

theorem mem_tasks_lt {P : Params W} {r : Fin W} {pid : Fin 2} {k : Nat} (h : k ∈ P.tasks r pid) : k < P.nsplits :=
  (tasks_cover P r k).mp (by fin_cases pid <;> simp_all)

/-- The two CTAs of a rank have no task in common. -/
theorem tasks_disjoint2 (P : Params W) (r : Fin W) {k : Nat} (h0 : k ∈ P.tasks r 0) (h1 : k ∈ P.tasks r 1) :
    False := by
  have hk := mem_tasks_lt h0
  simp only [Params.tasks, List.mem_map] at h0 h1
  obtain ⟨i0, hi0, e0⟩ := h0
  obtain ⟨i1, hi1, e1⟩ := h1
  obtain ⟨q, -, hq⟩ := P.route.v1_partition r.val 2 (by decide) hk
  have a := hq (0, i0) ⟨by simp, hi0, e0⟩
  have b := hq (1, i1) ⟨by simp, hi1, e1⟩
  have := congrArg Prod.fst (a.trans b.symm)
  simp at this

theorem tasks_ne {P : Params W} {r : Fin W} {pid : Fin 2} {pid' : Fin 2} {k : Nat} (h : k ∈ P.tasks r pid)
    (h' : k ∈ P.tasks r pid') : pid = pid' := by
  fin_cases pid <;> fin_cases pid'
  · rfl
  · exact (tasks_disjoint2 P r h h').elim
  · exact (tasks_disjoint2 P r h' h).elim
  · rfl

theorem tasks_nodup (P : Params W) (r : Fin W) (pid : Fin 2) : (P.tasks r pid).Nodup := by
  unfold Params.tasks
  refine List.Nodup.map_on (fun i hi j hj hij => ?_) (List.nodup_range' (step := 2) (by decide))
  have hk : (i + P.route.rrShift r.val) % P.nsplits < P.nsplits :=
    mem_tasks_lt (P := P) (r := r) (pid := pid) (by simp only [Params.tasks, List.mem_map]; exact ⟨i, hi, rfl⟩)
  obtain ⟨q, -, hq⟩ := P.route.v1_partition r.val 2 (by decide) hk
  have a := hq (pid.val, i) ⟨pid.isLt, hi, rfl⟩
  have b := hq (pid.val, j) ⟨pid.isLt, hj, hij.symm⟩
  exact congrArg Prod.snd (a.trans b.symm)

/-- Distinct receive rows of one receiver are distinct cells. -/
theorem recv_inj (P : Params W) (d : Fin W) {k k' i i' : Nat} (hk : k < P.nsplits) (hk' : k' < P.nsplits)
    (hi : i < P.route.outSplits P.inSplits d.val k) (hi' : i' < P.route.outSplits P.inSplits d.val k')
    (h : P.localOff d.val k + i = P.localOff d.val k' + i') : k = k' ∧ i = i' := by
  have hgap : Route.ScanGap (P.localOff d.val) (P.route.outSplits P.inSplits d.val) P.nsplits := by
    simp only [Params.localOff, Route.localOffSpec, if_pos (le_refl 1)]
    exact Route.exclScan_gap _ _
  by_cases hkk : k = k'
  · subst hkk; exact ⟨rfl, by omega⟩
  · exact (P.route.tasks_disjoint hgap hk hk' hkk (row := P.localOff d.val k + i)
      ⟨Nat.le_add_right _ _, by omega⟩ ⟨by omega, by omega⟩).elim

/-- A get with a nonempty receive row is determined by its CTA and task. -/
theorem getT_inj {P : Params W} {r : Fin W} {pid : Fin 2} {r' : Fin W} {pid' : Fin 2} {k k' : Nat} (hk : k ∈ P.tasks r pid)
    (hk' : k' ∈ P.tasks r' pid') {q : Addr} (hq : q ∈ (getT P r pid k).dst)
    (hq' : q ∈ (getT P r' pid' k').dst) : r = r' ∧ pid = pid' ∧ k = k' := by
  simp only [getT, List.mem_map, List.mem_range] at hq hq'
  obtain ⟨i, hi, rfl⟩ := hq
  obtain ⟨i', hi', he⟩ := hq'
  simp only [recvCell, Addr.mk.injEq, Space.global.injEq] at he
  obtain ⟨hr, -, ho⟩ := he
  have hr' : r = r' := Fin.ext hr.symm
  subst hr'
  obtain ⟨rfl, -⟩ := recv_inj P r (mem_tasks_lt hk) (mem_tasks_lt hk') hi hi' ho.symm
  exact ⟨rfl, tasks_ne hk hk', rfl⟩

/-! ## 6. Program order -/

/-- What a plan agent has issued is a prefix of its plan's emissions. -/
theorem progEmits_prefix_flat {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {a : Agent} {pl : Plan} (hpl : plan P m a = some pl) :
    progEmits s.history a <+: flat pl.steps := by
  have hc := inv.cursor a
  cases hpc : s.pc a with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl', hpl', h⟩
    · rw [hpl] at h0; cases h0
    · rw [hpl] at hpl'; cases hpl'; rw [h]
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k =>
      obtain ⟨pl', hpl', -, h⟩ := hc
      rw [hpl] at hpl'; cases hpl'; rw [h]; exact (List.take_prefix _ _).flatMap _
    | waiting _ _ _ =>
      obtain ⟨pl', k, -, hpl', -, -, -, -, h⟩ := hc
      rw [hpl] at hpl'; cases hpl'; rw [h]; exact (List.take_prefix _ _).flatMap _

/-- The emission issued at position `i` by a plan agent, read off its plan. -/
theorem issued_at {P : Params W} {m : Meta W} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {i : Nat} {a : Agent} {x : Emission} {pl : Plan}
    (hpl : plan P m a = some pl) (hi : s.history[i]? = some (.issued a x)) :
    (flat pl.steps)[(progEmits (s.history.take i) a).length]? = some x := by
  have hp : progEmits (s.history.take (i + 1)) a <+: flat pl.steps :=
    (progEmits_take_prefix _ a _).trans (progEmits_prefix_flat inv hpl)
  rw [progEmits_issued hi] at hp
  obtain ⟨rest, hrest⟩ := hp
  rw [← hrest]; simp

#axiomsClean plan_cta
/--
info: Trust assumptions used by plan_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_cta
#axiomsClean plan_lane
/--
info: Trust assumptions used by plan_lane:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_lane
#axiomsClean mem_flat_of_progEmits
/--
info: Trust assumptions used by mem_flat_of_progEmits:
  none
-/
#guard_msgs in
#print_trust_assumptions mem_flat_of_progEmits
#axiomsClean plan_initiate
/--
info: Trust assumptions used by plan_initiate:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_initiate
#axiomsClean initiate_classify
/--
info: Trust assumptions used by initiate_classify:
  none
-/
#guard_msgs in
#print_trust_assumptions initiate_classify
#axiomsClean not_inFlight
/--
info: Trust assumptions used by not_inFlight:
  none
-/
#guard_msgs in
#print_trust_assumptions not_inFlight
#axiomsClean fixedSeg_steps
/--
info: Trust assumptions used by fixedSeg_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedSeg_steps
#axiomsClean seg_eq
/--
info: Trust assumptions used by seg_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions seg_eq
#axiomsClean fixedSeg_at
/--
info: Trust assumptions used by fixedSeg_at:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedSeg_at
#axiomsClean mainSteps_group
/--
info: Trust assumptions used by mainSteps_group:
  none
-/
#guard_msgs in
#print_trust_assumptions mainSteps_group
#axiomsClean fixed_not_faulty
/--
info: Trust assumptions used by fixed_not_faulty:
  none
-/
#guard_msgs in
#print_trust_assumptions fixed_not_faulty
#axiomsClean no_pendingFault
/--
info: Trust assumptions used by no_pendingFault:
  none
-/
#guard_msgs in
#print_trust_assumptions no_pendingFault
#axiomsClean d2_noFault
/--
info: Trust assumptions used by d2_noFault:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_noFault
#axiomsClean flat_main
/--
info: Trust assumptions used by flat_main:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_main
#axiomsClean pre_emits
/--
info: Trust assumptions used by pre_emits:
  none
-/
#guard_msgs in
#print_trust_assumptions pre_emits
#axiomsClean getElem_flat_base
/--
info: Trust assumptions used by getElem_flat_base:
  none
-/
#guard_msgs in
#print_trust_assumptions getElem_flat_base
#axiomsClean initiate_after_wait
/--
info: Trust assumptions used by initiate_after_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions initiate_after_wait
#axiomsClean flat_base
/--
info: Trust assumptions used by flat_base:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_base
#axiomsClean mem_tasks_lt
/--
info: Trust assumptions used by mem_tasks_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions mem_tasks_lt
#axiomsClean tasks_disjoint2
/--
info: Trust assumptions used by tasks_disjoint2:
  none
-/
#guard_msgs in
#print_trust_assumptions tasks_disjoint2
#axiomsClean tasks_ne
/--
info: Trust assumptions used by tasks_ne:
  none
-/
#guard_msgs in
#print_trust_assumptions tasks_ne
#axiomsClean tasks_nodup
/--
info: Trust assumptions used by tasks_nodup:
  none
-/
#guard_msgs in
#print_trust_assumptions tasks_nodup
#axiomsClean recv_inj
/--
info: Trust assumptions used by recv_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions recv_inj
#axiomsClean getT_inj
/--
info: Trust assumptions used by getT_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions getT_inj
#axiomsClean progEmits_prefix_flat
/--
info: Trust assumptions used by progEmits_prefix_flat:
  none
-/
#guard_msgs in
#print_trust_assumptions progEmits_prefix_flat
#axiomsClean issued_at
/--
info: Trust assumptions used by issued_at:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_at

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
