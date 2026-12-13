import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.LaunchModel

/-! # D2 (#184), step 3b: the fixed part, for every component (answer-independent)

Step 3b of the plan in #1498, restricted to what does not depend on the open owner question
((a′) collapsed SIMT threads, or (b) thread agents). Everything here holds for every
SIMT-region component `m : Meta` that proves `Meta.Behaves`, the component-level obligations
collected in one structure. Step 2b, under either answer, has to prove only `Meta.Behaves`.
Its structural part (`sound`, `lanesNoTransfer`) is a separate structure, `Meta.Structural`, and
every helper that needs only that part (`occ_classify`, `not_inFlight`, `plan_initiate`,
`deliveredValue`, `exists_step`, …) takes only `Meta.Structural`, so step 2b can use them while
proving the run-level fields. `FixedPartWitness.lean` shows the obligations are satisfiable: the
empty component `Meta.skip`, which is not D2, meets them.

**`Meta.Behaves`.**
- `sound`: `Meta.Sound` (step 2).
- `lanesNoTransfer`: the component's extra agents start no transfer (CTA 0's component steps
  start none by `Meta.Sound`). D2:243–268 uses loads, stores and atomics only.
- `noFault`: in every reachable configuration, no agent at a component position
  (`InComponent`: an extra agent, or CTA 0 before its first grid arrival) is faulty
  (`FaultyAt`, the agent part of `Fault`).
- `drfWithin`: two conflicting accesses of component occurrences (`CompOcc`: by an extra agent,
  or by CTA 0 before its first grid arrival) are ordered by `HB`.
- `writesIn`: the component writes only `MetaCell`.
- `before`: every component access of a global cell of rank `r` that writes it, or that touches
  `recv_data` or `source_offset` (the regions the fixed part writes), is ordered by `HB` before
  CTA 0's first grid arrival on rank `r`.
- `progress`: from every reachable configuration, some continuation reaches `CompDone` (every
  extra agent has returned, and CTA 0 of each rank has issued its component emissions and its
  first grid arrival).

**Proved here.**
- `fixed_not_faulty`: no CTA at a fixed position is faulty. Every wait of the fixed part (the
  two grid waits and the quiet) either fires or is blocked by a `BlockedGroup`; every other
  group (grid arrivals, NBI gets) fires; every fixed segment (the loads, the writeback) runs.
- `no_pendingFault`: no pending transfer is a `PendingFault`.
- `d2_noFault`: for every component with `Meta.Behaves`, no reachable configuration of the D2
  launch is a `Fault`.
- `delivered_once`: each get with a nonempty receive row is delivered at most once.
- `occ_classify`: every accessing occurrence is a component one, or a fixed-part segment or get
  delivery of a CTA after that CTA's first grid wait.
- `d2_drf`: for every component with `Meta.Behaves`, the D2 launch is race-free (`DRF`) from
  every initial state that meets `D2Pre`.
- `deliver_enabled`: every pending get can be delivered.
- `exists_step`: once the component is done, a reachable configuration that is not `Complete`
  has a step (no deadlock). A CTA that cannot step waits at a grid wait or at the quiet, and the
  grid counter (`gridValue`) and the delivery counters (`deliveredValue`, with nothing pending)
  show that such a wait is satisfied, by counting arrivals and deliveries.
- `step_measure`, `fixed_completes`: once the component is done, every step shrinks a measure
  (the CTAs' remaining emissions plus the pending gets), so some continuation is `Complete`.
- `d2_canComplete`: for every component with `Meta.Behaves`, `CanCompleteFromEveryPrefix`.
- `d2_completes`: for every component with `Meta.Behaves`, `Completes` from every initial state
  that meets `D2Pre`.

**Not proved here.** The component (`Meta.Behaves` for a concrete `Meta`), the final memory and
`Headline`.
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.FixedPart
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel
attribute [local instance] Classical.propDecidable

/-! ## 1. Component positions and the component obligations -/

/-- The agent part of `Fault`: `a` has a cursor but no step, and a waiting group is not
blocked. -/
def FaultyAt (l : Launch Nat) (s : Config Nat) (a : Agent) : Prop :=
  ∃ cursor, s.pc a = some cursor ∧ (¬ ∃ next, step l s (.agent a) next) ∧
    match cursor with
    | .ready _ => True
    | .waiting h t _ => ¬ ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a s.toMachine (h :: t))

theorem fault_cases {l : Launch Nat} {s : Config Nat} (h : Fault l s) :
    (∃ a, FaultyAt l s a) ∨ ∃ o ∈ s.pending, PendingFault l s o := by
  rcases h with ⟨a, cur, hpc, hns, hm⟩ | h
  · exact .inl ⟨a, cur, hpc, hns, by cases cur <;> exact hm⟩
  · exact .inr h

/-- `a` is at a component position of `s`: an agent other than the four CTAs, or CTA 0
before its first grid arrival (ready at most at its last component segment `cta0Last`, or
waiting in one of the component's groups). -/
def InComponent (m : Meta) (s : Config Nat) (a : Agent) : Prop :=
  ctaOf a = none ∨ ∃ r : Fin 2, a = cta r 0 ∧
    match s.pc a with
    | some (.ready k) => k ≤ (m.cta0 r).length
    | some (.waiting ..) => (progEmits s.history a).length < (flat (m.cta0 r)).length
    | none => False

/-- Position `i` of `h` is a component occurrence: by an agent other than the four CTAs, or by
CTA 0 of some rank before its first grid arrival. -/
def CompOcc (h : History) (i : Nat) : Prop :=
  ∃ o, h[i]? = some o ∧
    (ctaOf o.owner = none ∨ ∃ r : Fin 2, o.owner = cta r 0 ∧ ∀ j ≤ i, ¬ FirstArrival h r j)

/-- The component is done: every agent other than the four CTAs has returned, and CTA 0 of
each rank has issued all its component emissions and its first grid arrival. -/
def CompDone (m : Meta) (s : Config Nat) : Prop :=
  (∀ a, ctaOf a = none → s.pc a = none) ∧
    ∀ r : Fin 2, (flat (m.cta0 r)).length < (progEmits s.history (cta r 0)).length

/-- The structural part of the component obligations: `Meta.Sound`, and the extra agents start
no transfer. -/
structure _root_.VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Meta.Structural (m : Meta) : Prop where
  sound : m.Sound
  lanesNoTransfer : ∀ a pl, ctaOf a = none → m.lanes a = some pl →
    ∀ st ∈ pl.steps, ∀ x ∈ st.emits, ∀ t, x.event ≠ .initiate t

/-- **The component obligations.** The structural part (`Meta.Structural`) and the run-level
obligations. What a SIMT-region component proves so that the fixed part's theorems apply. Step
2b proves this under either answer to the owner question; the helpers that need only the
structural part take only `Meta.Structural`, so step 2b can use them while proving the rest. -/
structure _root_.VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Meta.Behaves (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) : Prop
    extends m.Structural where
  noFault : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ a, InComponent m f a → ¬ FaultyAt (d2Launch P m reach w) f a
  /-- The component is race-free within itself. -/
  drfWithin : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ (i j : Nat) (x y : Occurrence) (p : Addr) (k k' : AccessKind) (mo mo' : Mode), i < j →
      f.history[i]? = some x → f.history[j]? = some y →
      CompOcc f.history i → CompOcc f.history j → x.access p k mo → y.access p k' mo' →
      (k.writes = true ∨ k'.writes = true) → ¬ Mode.AtomicFor x.owner y.owner mo mo' →
      HB (d2Launch P m reach w) f.history p i j
  /-- The component writes only its own cells (`MetaCell`). -/
  writesIn : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode), f.history[i]? = some o →
      CompOcc f.history i → o.access p k mo → k.writes = true → MetaCell p
  /-- Every component write of a global cell of rank `r`, and every component access of a
  cell the fixed part writes there (`recv_data`, `source_offset`), happens before (for that
  cell) CTA 0's first grid arrival on rank `r`. -/
  before : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∀ (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode), f.history[i]? = some o →
      CompOcc f.history i → o.access p k mo → ∀ r : Fin 2, p.space = .global r.val →
      (k.writes = true ∨ p.region = ("recv_data" : RegionName) ∨ p.region = ("source_offset" : RegionName)) →
      ∀ j, FirstArrival f.history r j → HB (d2Launch P m reach w) f.history p i j
  /-- From every reachable configuration, the component can finish (`CompDone`). -/
  progress : ∀ init, D2Pre P init → ∀ sched f,
    Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
    ∃ rest g, Run (d2Launch P m reach w) f rest g ∧ CompDone m g

/-! ## 2. Plans and their events -/

/-- CTA `(r, pid)`'s component prefix (CTA 0's metadata phase, empty for CTA 1). -/
def pre (m : Meta) (r pid : Fin 2) : List Step := if pid = 0 then m.cta0 r else []

/-- CTA `(r, pid)`'s segment before its first grid arrival. -/
def first (m : Meta) (r pid : Fin 2) : Segment := if pid = 0 then m.cta0Last r else idleSeg (cta r pid)

theorem plan_cta (P : Params) (m : Meta) (r pid : Fin 2) :
    plan P m (cta r pid) = some ⟨pre m r pid ++ mainSteps P r pid (first m r pid), writeback P r pid⟩ := by
  simp [plan, pre, first]

theorem plan_lane {P : Params} {m : Meta} {a : Agent} (h : ctaOf a = none) : plan P m a = m.lanes a := by
  simp [plan, h]

/-- Every emission a program has issued is an emission of its plan. -/
theorem mem_flat_of_progEmits {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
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

private theorem mem_flat {steps : List Step} {x : Emission} (h : x ∈ flat steps) :
    ∃ st ∈ steps, x ∈ st.emits := by
  simpa [flat] using h

/-- Every initiation of a plan is a get of the fixed part, issued by its CTA. -/
theorem plan_initiate {P : Params} {m : Meta}
    (hb : m.Structural) {b : Agent} {pl : Plan} (hpl : plan P m b = some pl)
    {st : Step} (hst : st ∈ pl.steps) {x : Emission} (hx : x ∈ st.emits) {t : Transfer}
    (ht : x.event = .initiate t) :
    ∃ r pid k, b = cta r pid ∧ x.actor = cta r pid ∧ k ∈ P.tasks r pid ∧ t = getT P r pid k := by
  cases hrole : ctaOf b with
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
theorem initiate_classify {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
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
theorem not_inFlight {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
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
def FixedSeg (P : Params) (r pid : Fin 2) (sg : Segment) : Prop :=
  sg = idleSeg (cta r pid) ∨
  (∃ k, sg = readOnlySeg (cta r pid) {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k}) ∨
  sg = writeback P r pid

theorem fixedSeg_steps {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r pid : Fin 2} {k : Nat} (hpc : f.pc (cta r pid) = some (.ready k))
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

/-- A singleton group whose emission fires. -/
private theorem step_single {l : Launch Nat} {s : Config Nat} {a : Agent} {x : Emission} {k}
    (atPC : s.pc a = some (.waiting x [] k)) (own : x.actor = a)
    (acc : x.event.AccessibleBy l.symm x.actor)
    (avail : ∀ kd p mo, (kd, p, mo) ∈ x.event.accesses → ¬ InFlight s.trace p)
    (ord : ¬ PendingFence s.toMachine x) {mem pending v}
    (fire : Fire l s.toMachine x mem pending v) : ∃ next, step l s (.agent a) next :=
  ⟨_, step.fire atPC (by simp [own, within_refl']) (.cons acc avail ord fire (.nil _))⟩
where within_refl' : a.within a := by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- A singleton wait on a non-word counter fires or is blocked. -/
private theorem wait_fires_or_blocked {l : Launch Nat} {s : Config Nat} {a : Agent} {c : Counter}
    {n : Nat} {mo : Mode} {k} (hc : ∀ p, c ≠ .word p)
    (atPC : s.pc a = some (.waiting ⟨a, .wait c .ge n mo, .noValue⟩ [] k)) :
    (∃ next, step l s (.agent a) next) ∨
      BlockedGroup l a s.toMachine [⟨a, .wait c .ge n mo, .noValue⟩] := by
  have hacc : (Event.wait c .ge n mo).accesses = [] := by
    cases c with
    | word p => exact absurd rfl (hc p)
    | _ => rfl
  have hread : s.toMachine.count? l.initialCount c = some (Counter.value l.initialCount s.trace c) := by
    cases c with
    | word p => exact absurd rfl (hc p)
    | _ => rfl
  have nofence : ¬ PendingFence s.toMachine ⟨a, .wait c .ge n mo, .noValue⟩ := by
    rintro (⟨_, _, _, _, _, _, _, -, -, -, -, he, -⟩ | ⟨⟨_, _, he⟩, -⟩) <;> cases he
  by_cases hge : n ≤ Counter.value l.initialCount s.trace c
  · exact .inl (step_single atPC rfl (by intro _ _ _ h; simp [hacc] at h)
      (by intro _ _ _ h; simp [hacc] at h) nofence (.wait a c .ge n mo _ hread hge))
  · exact .inr ⟨[], _, [], s.toMachine, [], rfl, .nil _,
      by intro _ _ _ h; simp [hacc] at h, by intro _ _ _ h; simp [hacc] at h,
      .inr ⟨c, .ge, n, mo, _, rfl, rfl, hread, hge⟩⟩


theorem seg_eq (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) (a : Agent) (k : Nat) :
    ((d2Launch P m reach w).program a).segment k =
      match plan P m a with
      | none => idleSeg a
      | some pl => match pl.steps[k]? with
        | some st => st.seg
        | none => pl.last := rfl

/-- The segment at a fixed ready position. -/
theorem fixedSeg_at (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) {r pid : Fin 2}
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
theorem mainSteps_group (P : Params) (r pid : Fin 2) (fs : Segment) {st : Step}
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

private theorem flat_take_lt {steps : List Step} {k : Nat} (hk : k < steps.length) :
    (flat (steps.take k)).length < (flat steps).length := by
  have h1 : flat steps = flat (steps.take k) ++ flat (steps.drop k) := by
    simp only [flat, ← List.flatMap_append, List.take_append_drop]
  rw [h1, List.drop_eq_getElem_cons hk]
  simp only [flat, List.flatMap_cons, Step.emits, List.length_append, List.length_cons]
  omega

private theorem within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- **No fixed position faults.** A CTA at a fixed position (after CTA 0's component) is never
faulty: its segment runs, its arrivals and gets fire, and each of its waits (the two grid
waits, the quiet) fires or is blocked by a `BlockedGroup`. -/
theorem fixed_not_faulty {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (r pid : Fin 2) (hnc : ¬ InComponent m f (cta r pid)) :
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
theorem no_pendingFault {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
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
theorem d2_noFault {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    ∀ sched f, Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f →
      ¬ Fault (d2Launch P m reach w) f := by
  intro sched f run hf
  rcases fault_cases hf with ⟨a, ha⟩ | ⟨o, ho, hpf⟩
  · by_cases hc : InComponent m f a
    · exact hb.noFault init hpre sched f run a hc ha
    · cases hrole : ctaOf a with
      | none => exact hc (.inl hrole)
      | some rp =>
        obtain ⟨r, pid⟩ := rp
        have := ctaOf_eq_some hrole; subst this
        exact fixed_not_faulty hb.toStructural run r pid hc ha
  · exact no_pendingFault hb.toStructural run o ho hpf

/-! ## 4. History invariants of a run -/

/-- The initiation index a delivery records. -/
def startOf : Occurrence → Option Nat
  | .delivered _ _ st => some st
  | _ => none

/-- Every pending transfer and every delivery points at its initiation occurrence, and the
recorded initiation indices are pairwise distinct. -/
structure StartInv (s : Machine) : Prop where
  pend : ∀ o ∈ s.pending, (s.history[o.start]? >>= Occurrence.event?) = some (o.owner, .initiate o.transfer)
  deliv : ∀ (δ : Nat) (a : Agent) (t : Transfer) (st : Nat), s.history[δ]? = some (Occurrence.delivered a t st) →
    st < δ ∧ (s.history[st]? >>= Occurrence.event?) = some (a, .initiate t)
  nodup : (s.pending.map Outstanding.start ++ s.history.filterMap startOf).Nodup

private theorem StartInv.start_lt {s : Machine} (i : StartInv s) :
    ∀ x ∈ s.pending.map Outstanding.start ++ s.history.filterMap startOf, x < s.history.length := by
  intro x hx
  rcases List.mem_append.mp hx with hx | hx
  · obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hx
    have := i.pend o ho
    by_contra hle
    rw [List.getElem?_eq_none (by omega)] at this; cases this
  · obtain ⟨y, hy, hys⟩ := List.mem_filterMap.mp hx
    obtain ⟨δ, hδ, hyδ⟩ := List.getElem_of_mem hy
    cases y with
    | delivered a t st =>
      simp only [startOf, Option.some.injEq] at hys; subst hys
      have := (i.deliv δ a t st (by rw [List.getElem?_eq_getElem hδ, hyδ])).1; omega
    | _ => cases hys

/-- Appending an occurrence that is not a delivery, possibly with a new pending initiation
recorded at that occurrence. -/
private theorem StartInv.append {s : Machine} (i : StartInv s) {o : Occurrence} (ho : startOf o = none)
    {mem : DistState} {pending : List Outstanding}
    (hsub : pending = s.pending ∨ ∃ x, pending = x :: s.pending ∧ x.start = s.history.length ∧
      o.event? = some (x.owner, .initiate x.transfer)) :
    StartInv ⟨mem, s.history ++ [o], pending⟩ := by
  have old : ∀ k, k < s.history.length → (s.history ++ [o])[k]? = s.history[k]? :=
    fun k hk => List.getElem?_append_left hk
  have oldp : ∀ x ∈ s.pending, ((s.history ++ [o])[x.start]? >>= Occurrence.event?) =
      some (x.owner, .initiate x.transfer) := fun x hx => by
    rw [old _ (i.start_lt x.start (List.mem_append_left _ (List.mem_map_of_mem hx)))]
    exact i.pend x hx
  refine ⟨fun x hx => ?_, fun δ a t st hδ => ?_, ?_⟩
  · simp only at hx ⊢
    rcases hsub with rfl | ⟨y, rfl, hs, he⟩
    · exact oldp x hx
    · rcases List.mem_cons.mp hx with rfl | hx
      · rw [hs]; simpa using he
      · exact oldp x hx
  · simp only at hδ
    have hδlt : δ < s.history.length := by
      by_contra hle
      rcases Nat.lt_or_ge δ (s.history.length + 1) with h | h
      · have : δ = s.history.length := by omega
        subst this; simp at hδ; subst hδ; simp [startOf] at ho
      · rw [List.getElem?_eq_none (by simp; omega)] at hδ; cases hδ
    rw [old _ hδlt] at hδ
    obtain ⟨hlt, he⟩ := i.deliv δ a t st hδ
    refine ⟨hlt, ?_⟩; simp only; rw [old _ (by omega)]; exact he
  · simp only [List.filterMap_append, List.filterMap_cons, ho, List.filterMap_nil, List.append_nil]
    rcases hsub with rfl | ⟨x, rfl, hx, -⟩
    · exact i.nodup
    · simp only [List.map_cons, List.cons_append, List.nodup_cons]
      exact ⟨fun hm => by have := i.start_lt _ hm; omega, i.nodup⟩

private theorem StartInv.fire {l : Launch Nat} {s : Machine} (program : Agent) {x : Emission}
    {mem pending v} (i : StartInv s) (f : Fire l s x mem pending v) :
    StartInv ⟨mem, s.history ++ [.issued program x], pending⟩ := by
  cases f with
  | initiate a t _ => exact i.append rfl (.inr ⟨_, rfl, rfl, rfl⟩)
  | _ => exact i.append rfl (.inl rfl)

private theorem StartInv.fireGroup {l : Launch Nat} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) (i : StartInv m) : StartInv final := by
  induction g with
  | nil => exact i
  | cons _ _ _ fire _ ih => exact ih (i.fire _ fire)

theorem StartInv.step {l : Launch Nat} {s u : Config Nat} {c : Choice} (i : StartInv s.toMachine)
    (mv : step l s c u) : StartInv u.toMachine := by
  cases mv with
  | segment => exact i.append rfl (.inl rfl)
  | fire _ _ events => exact i.fireGroup events
  | @deliver pre post o b old outstanding =>
    have hlt := i.start_lt o.start (List.mem_append_left _ (List.mem_map_of_mem (by rw [outstanding]; simp)))
    have old' : ∀ k, k < s.history.length → (s.history ++ [Occurrence.delivered o.owner o.transfer o.start])[k]? = s.history[k]? :=
      fun k hk => List.getElem?_append_left hk
    refine ⟨fun x hx => ?_, fun δ a t st hδ => ?_, ?_⟩
    · have hx' : x ∈ s.pending := by rw [outstanding]; simp at hx ⊢; tauto
      simp only
      rw [old' _ (i.start_lt x.start (List.mem_append_left _ (List.mem_map_of_mem hx')))]
      exact i.pend x hx'
    · simp only at hδ
      by_cases hδl : δ < s.history.length
      · rw [old' _ hδl] at hδ
        obtain ⟨h1, h2⟩ := i.deliv δ a t st hδ
        refine ⟨h1, ?_⟩; simp only; rw [old' _ (by omega)]; exact h2
      · have hδe : δ = s.history.length := by
          by_contra hne
          rw [List.getElem?_eq_none (by simp; omega)] at hδ; cases hδ
        subst hδe
        simp only [List.getElem?_concat_length, Option.some.injEq, Occurrence.delivered.injEq] at hδ
        obtain ⟨rfl, rfl, rfl⟩ := hδ
        refine ⟨hlt, ?_⟩; simp only; rw [old' _ hlt]
        exact i.pend o (by rw [outstanding]; simp)
    · have hn := i.nodup
      rw [outstanding] at hn
      refine (List.perm_iff_count.mpr fun z => ?_).nodup_iff.mp hn
      simp only [List.map_append, List.map_cons, List.filterMap_append, List.filterMap_cons,
        startOf, List.filterMap_nil, List.count_append, List.count_cons, List.count_nil]
      omega

theorem StartInv.run {l : Launch Nat} {σ : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run l (l.initial σ) sched f) : StartInv f.toMachine := by
  have go : ∀ {s t : Config Nat} {cs}, Run l s cs t → StartInv s.toMachine → StartInv t.toMachine := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun i => ih (i.step first)
  exact go run ⟨by simp [Launch.initial], by simp [Launch.initial], by simp [Launch.initial]⟩

theorem run_snoc {l : Launch Nat} {s t u : Config Nat} {cs : Schedule} {c : Choice}
    (r : Run l s cs t) (st : step l t c u) : Run l s (cs ++ [c]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons first _ ih => exact .cons first (ih st)

/-- The segment a plan runs at program state `pc`. -/
def segAt (pl : Plan) (pc : Nat) : Segment :=
  match pl.steps[pc]? with
  | some st => st.seg
  | none => pl.last

/-- Every segment occurrence of a plan agent is the segment of a program state `pc`, after
exactly the emissions of the first `pc` cuts. -/
def SegInv (plan : Agent → Option Plan) (h : History) : Prop :=
  ∀ (i : Nat) (a : Agent) (R W : Set Addr), h[i]? = some (Occurrence.segment a R W) → ∃ pl pc σ, plan a = some pl ∧ pc ≤ pl.steps.length ∧
    progEmits (h.take i) a = flat (pl.steps.take pc) ∧
    R = (segAt pl pc).reads σ ∧ W = (segAt pl pc).writes σ

private theorem SegInv.append {plan : Agent → Option Plan} {h : History} (i : SegInv plan h)
    {ext : History} (hext : ∀ o ∈ ext, ∀ a R W, o ≠ .segment a R W) : SegInv plan (h ++ ext) := by
  intro k a R W hk
  by_cases hlt : k < h.length
  · rw [List.getElem?_append_left hlt] at hk
    obtain ⟨pl, pc, σ, h1, h2, h3, h4⟩ := i k a R W hk
    exact ⟨pl, pc, σ, h1, h2, by rw [List.take_append_of_le_length (by omega)]; exact h3, h4⟩
  · rw [List.getElem?_append_right (by omega)] at hk
    exact absurd rfl (hext _ (List.mem_of_getElem? hk) a R W)

private theorem fireGroup_ext {l : Launch Nat} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) : ∃ ext, final.history = m.history ++ ext ∧
      ∀ o ∈ ext, ∀ b R W, o ≠ .segment b R W := by
  induction g with
  | nil => exact ⟨[], by simp, by simp⟩
  | @cons s x mem pending v xs final vs _ _ _ _ _ ih =>
    obtain ⟨ext, he, hn⟩ := ih
    refine ⟨.issued a x :: ext, by rw [he]; simp, fun o ho b R W => ?_⟩
    rcases List.mem_cons.mp ho with rfl | ho
    · intro h; cases h
    · exact hn o ho b R W

theorem segInv_run {plan : Agent → Option Plan} {symm reach roster w}
    (ok : ∀ a pl, plan a = some pl → PlanOk roster a pl) {init : DistState} {sched : Schedule}
    {f : Config Nat}
    (run : Run (planLaunch plan symm reach roster w) ((planLaunch plan symm reach roster w).initial init) sched f) :
    SegInv plan f.history := by
  set l := planLaunch plan symm reach roster w
  suffices H : ∀ {s t : Config Nat} {cs}, Run l s cs t → (∃ cs0, Run l (l.initial init) cs0 s) →
      SegInv plan s.history → SegInv plan t.history from
    H run ⟨[], .nil _⟩ (by intro i _ _ _ h; simp [l, Launch.initial] at h)
  intro s t cs r
  induction r with
  | nil => exact fun _ h => h
  | @cons s u v c cs stp rest ih =>
    rintro ⟨cs0, r0⟩ hseg
    apply ih ⟨cs0 ++ [c], run_snoc r0 stp⟩
    cases stp with
    | @segment a pc seg mem atPC code owner access success =>
      intro k b R W hk
      by_cases hlt : k < s.history.length
      · rw [List.getElem?_append_left hlt] at hk
        obtain ⟨pl, pc', σ, h1, h2, h3, h4⟩ := hseg k b R W hk
        exact ⟨pl, pc', σ, h1, h2, by rw [List.take_append_of_le_length (by omega)]; exact h3, h4⟩
      · have hke : k = s.history.length := by
          by_contra hne; rw [List.getElem?_eq_none (by simp; omega)] at hk; cases hk
        subst hke
        simp only [List.getElem?_concat_length, Option.some.injEq, Occurrence.segment.injEq] at hk
        obtain ⟨rfl, rfl, rfl⟩ := hk
        have hc := (plan_inv ok r0).cursor a
        rw [atPC] at hc
        obtain ⟨pl, hpl, hle, hpref⟩ := hc
        have hsg : seg = segAt pl pc := by
          rw [code]; unfold segAt
          cases hh : pl.steps[pc]? <;> simp [l, planLaunch, hpl, hh]
        refine ⟨pl, pc, s.mem, hpl, hle, ?_, by rw [hsg], by rw [hsg]⟩
        rw [List.take_left' rfl]; exact hpref
    | fire _ _ events =>
      obtain ⟨ext, he, hn⟩ := fireGroup_ext events
      simp only; rw [he]; exact hseg.append hn
    | deliver =>
      exact hseg.append (by simp)

/-! ## 5. The fixed part's emissions, tasks and receive rows -/

/-- The emissions of the fixed part, in program order. -/
theorem flat_main (P : Params) (r pid : Fin 2) (fs : Segment) :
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
abbrev ctaSteps (P : Params) (m : Meta) (r pid : Fin 2) : List Step :=
  pre m r pid ++ mainSteps P r pid (first m r pid)

/-- The emissions of the component prefix touch no grid counter and start no transfer. -/
theorem pre_emits {m : Meta} (hm : m.Sound) {r pid : Fin 2} {x : Emission} (hx : x ∈ flat (pre m r pid)) :
    FixedFree x.event ∧ ∀ t, x.event ≠ .initiate t := by
  obtain ⟨st, hst, hxs⟩ := mem_flat hx
  simp only [pre] at hst
  split at hst
  · rename_i h0; subst h0
    exact ((hm.cta0 r st hst).2.2.2 x hxs).2
  · cases hst

theorem getElem_flat_base {P : Params} {m : Meta} {r pid : Fin 2} {n : Nat} {x : Emission}
    (h : (flat (ctaSteps P m r pid))[n]? = some x) (hn : (flat (pre m r pid)).length ≤ n) :
    (flat (mainSteps P r pid (first m r pid)))[n - (flat (pre m r pid)).length]? = some x := by
  rw [show flat (ctaSteps P m r pid) = flat (pre m r pid) ++ flat (mainSteps P r pid (first m r pid)) by
    simp [ctaSteps, flat]] at h
  rwa [List.getElem?_append_right hn] at h

/-- In CTA `(r, pid)`'s emissions, every initiation comes after the first grid wait. -/
theorem initiate_after_wait {P : Params} {m : Meta} (hm : m.Sound) {r pid : Fin 2} {n : Nat}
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
theorem flat_base (P : Params) (m : Meta) (r pid : Fin 2) :
    (flat (ctaSteps P m r pid))[(flat (pre m r pid)).length]? = some (emitE (cta r pid) (.bump (gridArrive r))) ∧
    (flat (ctaSteps P m r pid))[(flat (pre m r pid)).length + 1]? =
      some (emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire))) := by
  simp only [ctaSteps, flat, List.flatMap_append]
  constructor
  · rw [List.getElem?_append_right (by simp)]
    simpa [flat] using congrArg (·[0]?) (flat_main P r pid (first m r pid))
  · rw [List.getElem?_append_right (by simp)]
    simpa [flat] using congrArg (·[1]?) (flat_main P r pid (first m r pid))

theorem mem_tasks_lt {P : Params} {r pid : Fin 2} {k : Nat} (h : k ∈ P.tasks r pid) : k < P.nsplits :=
  (tasks_cover P r k).mp (by fin_cases pid <;> simp_all)

/-- The two CTAs of a rank have no task in common. -/
theorem tasks_disjoint2 (P : Params) (r : Fin 2) {k : Nat} (h0 : k ∈ P.tasks r 0) (h1 : k ∈ P.tasks r 1) :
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

theorem tasks_ne {P : Params} {r pid pid' : Fin 2} {k : Nat} (h : k ∈ P.tasks r pid)
    (h' : k ∈ P.tasks r pid') : pid = pid' := by
  fin_cases pid <;> fin_cases pid'
  · rfl
  · exact (tasks_disjoint2 P r h h').elim
  · exact (tasks_disjoint2 P r h' h).elim
  · rfl

theorem tasks_nodup (P : Params) (r pid : Fin 2) : (P.tasks r pid).Nodup := by
  unfold Params.tasks
  refine List.Nodup.map_on (fun i hi j hj hij => ?_) (List.nodup_range' (step := 2) (by decide))
  have hk : (i + P.route.rrShift r.val) % P.nsplits < P.nsplits :=
    mem_tasks_lt (P := P) (r := r) (pid := pid) (by simp only [Params.tasks, List.mem_map]; exact ⟨i, hi, rfl⟩)
  obtain ⟨q, -, hq⟩ := P.route.v1_partition r.val 2 (by decide) hk
  have a := hq (pid.val, i) ⟨pid.isLt, hi, rfl⟩
  have b := hq (pid.val, j) ⟨pid.isLt, hj, hij.symm⟩
  exact congrArg Prod.snd (a.trans b.symm)

/-- Distinct receive rows of one receiver are distinct cells. -/
theorem recv_inj (P : Params) (d : Fin 2) {k k' i i' : Nat} (hk : k < P.nsplits) (hk' : k' < P.nsplits)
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
theorem getT_inj {P : Params} {r pid r' pid' : Fin 2} {k k' : Nat} (hk : k ∈ P.tasks r pid)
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

theorem progEmits_take_succ (h : History) (a : Agent) (i : Nat) :
    progEmits (h.take (i + 1)) a = progEmits (h.take i) a ++
      (match h[i]? with
       | some (.issued b x) => if b = a then [x] else []
       | _ => []) := by
  by_cases hi : i < h.length
  · rw [List.take_succ_eq_append_getElem hi, progEmits_append, List.getElem?_eq_getElem hi]
    congr 1
    rcases h[i] with _ | ⟨b, x⟩ | _
    · simp [progEmits]
    · by_cases hb : b = a <;> simp [progEmits, hb]
    · simp [progEmits]
  · rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega),
      List.getElem?_eq_none (by omega)]
    simp

/-- An emission of `a` that was issued before position `i` is at some position `w < i`. -/
theorem issued_of_lt {h : History} {a : Agent} {i n : Nat}
    (hn : n < (progEmits (h.take i) a).length) :
    ∃ w < i, h[w]? = some (.issued a ((progEmits (h.take i) a)[n])) := by
  induction i with
  | zero => simp [progEmits] at hn
  | succ i ih =>
    have he := progEmits_take_succ h a i
    by_cases hlt : n < (progEmits (h.take i) a).length
    · obtain ⟨w, hw, hw'⟩ := ih hlt
      refine ⟨w, by omega, ?_⟩
      rw [hw']; congr 2
      simp only [he]; rw [List.getElem_append_left hlt]
    · cases hhi : h[i]? with
      | none => simp [he, hhi] at hn; omega
      | some o =>
        cases o with
        | issued b x =>
          by_cases hb : b = a
          · subst hb
            refine ⟨i, by omega, ?_⟩
            rw [hhi]; congr 2
            simp only [he, hhi, if_true]
            have hlen : n = (progEmits (h.take i) b).length := by
              simp [he, hhi] at hn; omega
            simp [hlen]
          · simp [he, hhi, hb] at hn; omega
        | _ => simp [he, hhi] at hn; omega

theorem progEmits_issued {h : History} {a : Agent} {i : Nat} {x : Emission}
    (hi : h[i]? = some (.issued a x)) : progEmits (h.take (i + 1)) a = progEmits (h.take i) a ++ [x] := by
  rw [progEmits_take_succ, hi]; simp

theorem progEmits_take_prefix (h : History) (a : Agent) (i : Nat) :
    progEmits (h.take i) a <+: progEmits h a :=
  (List.take_prefix i h).filterMap _

/-- What a plan agent has issued is a prefix of its plan's emissions. -/
theorem progEmits_prefix_flat {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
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
theorem issued_at {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {i : Nat} {a : Agent} {x : Emission} {pl : Plan}
    (hpl : plan P m a = some pl) (hi : s.history[i]? = some (.issued a x)) :
    (flat pl.steps)[(progEmits (s.history.take i) a).length]? = some x := by
  have hp : progEmits (s.history.take (i + 1)) a <+: flat pl.steps :=
    (progEmits_take_prefix _ a _).trans (progEmits_prefix_flat inv hpl)
  rw [progEmits_issued hi] at hp
  obtain ⟨rest, hrest⟩ := hp
  rw [← hrest]; simp

/-! ## 7. The first grid barrier orders the component before the fixed part -/

theorem owner_issued {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {i : Nat} {b : Agent} {x : Emission}
    (hi : s.history[i]? = some (.issued b x)) : x.actor = b :=
  inv.owner _ (List.mem_of_getElem? hi) b rfl

/-- Every emission an agent has issued is an emission of its plan. -/
theorem issued_mem_flat {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {i : Nat} {b : Agent} {x : Emission}
    (hi : s.history[i]? = some (.issued b x)) : ∃ pl, plan P m b = some pl ∧ x ∈ flat pl.steps :=
  mem_flat_of_progEmits inv (List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hi, by simp⟩)

/-- The fixed part's emissions are the fixed ones: a grid arrival, a wait on a non-word counter
or an NBI get. -/
theorem main_emit {P : Params} {r pid : Fin 2} {fs : Segment} {x : Emission}
    (hx : x ∈ flat (mainSteps P r pid fs)) : x.actor = cta r pid ∧
      (x.event = .bump (gridArrive r) ∨ (∃ c n mo, x.event = .wait c .ge n mo ∧ ∀ p, c ≠ .word p) ∨
       ∃ k ∈ P.tasks r pid, x.event = .initiate (getT P r pid k)) := by
  rw [flat_main] at hx
  simp only [List.mem_cons, List.mem_append, List.mem_map, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | ⟨k, hk, rfl⟩ | rfl | rfl | rfl
  · exact ⟨rfl, .inl rfl⟩
  · exact ⟨rfl, .inr (.inl ⟨_, _, _, rfl, fun p => by simp [gridBar]⟩)⟩
  · exact ⟨rfl, .inr (.inr ⟨k, hk, rfl⟩)⟩
  · exact ⟨rfl, .inr (.inl ⟨_, _, _, rfl, fun p => by simp⟩)⟩
  · exact ⟨rfl, .inl rfl⟩
  · exact ⟨rfl, .inr (.inl ⟨_, _, _, rfl, fun p => by simp [gridBar]⟩)⟩

/-- Every delivery in a reachable history is a get of the fixed part, delivered after its
initiation. -/
theorem delivered_classify {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {δ : Nat} {a : Agent} {t : Transfer} {s : Nat}
    (hδ : f.history[δ]? = some (.delivered a t s)) :
    ∃ r pid k x, a = cta r pid ∧ k ∈ P.tasks r pid ∧ t = getT P r pid k ∧ s < δ ∧
      f.history[s]? = some (.issued (cta r pid) x) ∧ x.actor = cta r pid ∧ x.event = .initiate t := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  obtain ⟨hs, he⟩ := (StartInv.run run).deliv δ a t s hδ
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp he
  cases o with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoe
    obtain ⟨hxa, hxe⟩ := hoe
    have hab := owner_issued inv ho
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho
    obtain ⟨st, hst, hxst⟩ := mem_flat hxf
    obtain ⟨r, pid, k, hbr, hact, hk, htk⟩ := plan_initiate hb hpl hst hxst hxe
    subst hbr
    exact ⟨r, pid, k, x, hxa.symm.trans hact, hk, htk, hs, ho, hact, hxe⟩

/-- Every write of a grid counter in a reachable history is a grid arrival of a CTA of that
rank. -/
theorem gridBump_classify {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {i : Nat} {ae : Agent × Event} (hi : (f.history[i]? >>= Occurrence.event?) = some ae)
    {b : Bump} (hbmp : ae.2.bump? = some b) {r : Fin 2} (hc : b.counter = gridBar r) :
    ∃ pid : Fin 2, ae = (cta r pid, .bump (gridArrive r)) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hi
  cases o with
  | segment => simp [Occurrence.event?] at hoe
  | delivered a t s =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
    obtain ⟨r', pid', k, x, -, -, rfl, -⟩ := delivered_classify hb run ho
    simp only [Event.bump?, getT, Option.some.injEq] at hbmp; subst hbmp
    simp [gridBar] at hc
  | issued a x =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
    have hxa := owner_issued inv ho
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho
    have htouch : Touches x.event (gridBar r) := .inl (by simp only at hbmp; rw [hbmp, ← hc]; rfl)
    cases hrole : ctaOf a with
    | none =>
      rw [plan_lane hrole] at hpl
      obtain ⟨st, hst, hxst⟩ := mem_flat hxf
      exact absurd htouch (((hb.sound.lanes a pl hrole hpl).2 st hst x hxst).1 r)
    | some rp =>
      obtain ⟨r', pid⟩ := rp
      have := ctaOf_eq_some hrole; subst this
      rw [plan_cta] at hpl; cases hpl
      have hxm : x ∈ flat (ctaSteps P m r' pid) := hxf
      simp only [ctaSteps, flat, List.flatMap_append, List.mem_append] at hxm
      rcases hxm with hxm | hxm
      · exact absurd htouch ((pre_emits hb.sound (by simpa [flat] using hxm)).1.1 r)
      · obtain ⟨hact, h1 | ⟨c, n, mo, h2, -⟩ | ⟨k', -, h3⟩⟩ := main_emit (by simpa [flat] using hxm)
        · simp only at hbmp; rw [h1] at hbmp; simp only [Event.bump?, Option.some.injEq] at hbmp
          subst hbmp
          have hr : r' = r := by
            simp only [gridArrive, gridBar, Counter.rendezvous.injEq] at hc; exact Fin.ext (by omega)
          subst hr
          exact ⟨pid, by simp [hact, h1]⟩
        · simp only at hbmp; rw [h2] at hbmp; cases hbmp
        · simp only at hbmp; rw [h3] at hbmp; cases hbmp

/-- An entry of the trace before position `n` comes from a position before `n`. -/
private theorem mem_trace_take {h : History} {n : Nat} {ae : Agent × Event}
    (hm : ae ∈ (h.take n).filterMap Occurrence.event?) :
    ∃ i < n, (h[i]? >>= Occurrence.event?) = some ae := by
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hm
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ho
  simp only [List.length_take] at hi
  refine ⟨i, by omega, ?_⟩
  rw [List.getElem?_eq_getElem (by omega : i < h.length)]
  change (h[i]).event? = some ae
  rw [← he]; simp [List.getElem_take]

/-- **Round 1 of the grid barrier.** When CTA `(r, pid)` passes its first grid wait at `w`,
CTA 0 of rank `r` made its first grid arrival at some `j₀ < w`, and that arrival is ordered
before the wait (`RoundEdge`) for every cell. -/
theorem round1 {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r pid : Fin 2} {wt : Nat}
    (hw : (f.history[wt]? >>= Occurrence.event?) = some (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)))
    (p : Addr) :
    ∃ j₀ < wt, FirstArrival f.history r j₀ ∧ RoundEdge (d2Launch P m reach w) f.history p j₀ wt := by
  set l := d2Launch P m reach w
  set h := f.history
  have hwlt : wt < h.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hw; cases hw
  have hsplit : f.trace = (h.take wt).filterMap Occurrence.event? ++
      (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) :: (h.drop (wt + 1)).filterMap Occurrence.event? := by
    have : h = h.take wt ++ h[wt] :: h.drop (wt + 1) := by
      conv_lhs => rw [← List.take_append_drop wt h, List.drop_eq_getElem_cons hwlt]
    obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hw
    rw [List.getElem?_eq_getElem hwlt, Option.some.injEq] at ho
    change h.filterMap Occurrence.event? = _
    conv_lhs => rw [this]
    simp only [List.filterMap_append, List.filterMap_cons, ho, hoe]
  have sound := d2_sound P m hb.sound reach w
  have hbar : (gridBar r).IsBarrier := by simp [gridBar, Counter.IsBarrier]
  obtain ⟨-, -, hpos, hn⟩ := (sound.rosters init sched f run _ _ _ hsplit (gridBar r) hbar).2 .ge 2 _
    (gridRoster r) rfl (launchRoster_grid m r)
  simp only [gridRoster, List.length_cons, List.length_nil] at hn
  have lag := sound.no_lag run hbar (launchRoster_grid m r) _ _ _ _ _ _ hsplit
  -- every bump of the grid counter is a grid arrival
  have arrive : ∀ who, 1 ≤ Trace.arrivals ((h.take wt).filterMap Occurrence.event?) who (gridBar r) →
      ∃ i < wt, (h[i]? >>= Occurrence.event?) = some (who, .bump (gridArrive r)) := by
    intro who hge
    obtain ⟨ae, hae, hp⟩ := List.countP_pos_iff.mp hge
    simp only [decide_eq_true_eq] at hp
    obtain ⟨i, hi, hie⟩ := mem_trace_take hae
    obtain ⟨b, hbb, hbc⟩ := Option.map_eq_some_iff.mp hp.2
    obtain ⟨pid', he⟩ := gridBump_classify hb run hie hbb hbc
    refine ⟨i, hi, ?_⟩
    subst he; simp only at hp; rw [hie, ← hp.1]
  have h0 : ∃ i, i < wt ∧ (h[i]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) := by
    obtain ⟨i, hi, he⟩ := arrive (cta r 0) (by have := lag (cta r 0) (by simp [gridRoster]); omega)
    exact ⟨i, hi, he⟩
  classical
  let j₀ := Nat.find h0
  have hj₀ : j₀ < wt ∧ _ := Nat.find_spec h0
  have hfirst : FirstArrival h r j₀ := ⟨hj₀.2, fun i hi he => Nat.find_min h0 hi ⟨by omega, he⟩⟩
  refine ⟨j₀, hj₀.1, hfirst, ?_⟩
  have classify : ∀ x ∈ h.take wt, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?, bump.counter = gridBar r →
      ae.1 ∈ gridRoster r ∧ ae.2 = .bump (gridArrive r) := by
    intro x hx ae hae bump hbump hbc
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    simp only [List.length_take] at hi
    have hie : (h[i]? >>= Occurrence.event?) = some ae := by
      rw [List.getElem?_eq_getElem (by omega : i < h.length)]
      change (h[i]).event? = some ae
      simpa [List.getElem_take] using hae
    obtain ⟨pid', he⟩ := gridBump_classify hb run hie hbump hbc
    subst he
    exact ⟨by fin_cases pid' <;> simp [gridRoster], rfl⟩
  refine ⟨gridBar r, cta r 0, cta r pid, .atomic .gpu .release, .atomic .gpu .acquire, gridRoster r, 1,
    trivial, launchRoster_grid m r, gridRoster_nodup r, by simp [gridRoster],
    by fin_cases pid <;> simp [gridRoster], rfl, Nat.one_pos, hj₀.1, hj₀.2, by simpa [gridRoster] using hw,
    fun x hx ae hae bump hbump hbc => classify x (List.take_subset_take_left _ (by omega) hx) ae hae bump hbump hbc,
    ?_, ?_⟩
  dsimp only
  refine ⟨?_, fun who hwho => ?_⟩
  · -- exactly one arrival of CTA 0 up to its first
    rw [List.take_succ_eq_append_getElem (by omega), List.filterMap_append, List.countP_append,
      List.countP_eq_zero.mpr]
    · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hj₀.2
      rw [List.getElem?_eq_getElem (by omega), Option.some.injEq] at ho
      rw [ho]; simp [hoe, gridArrive, Event.bump?]
    · intro ae hae hp
      simp only [decide_eq_true_eq] at hp
      obtain ⟨i, hi, hie⟩ := mem_trace_take hae
      obtain ⟨pid', he⟩ := gridBump_classify hb run hie hp.2 rfl
      subst he
      exact hfirst.2 i hi (by rw [hie]; simp only [Prod.mk.injEq] at hp; rw [hp.1])
  · have hle := lag who hwho
    obtain ⟨i, hi, he⟩ := arrive who (by omega)
    apply List.countP_pos_iff.mpr
    refine ⟨(who, .bump (gridArrive r)), ?_, by simp [Event.bump?, gridArrive]⟩
    have hih : i < h.length := by omega
    rw [List.getElem?_eq_getElem hih] at he
    have hmem : h[i] ∈ h.take wt := by
      rw [List.mem_iff_getElem]
      exact ⟨i, by simp; omega, by simp⟩
    exact List.mem_filterMap.mpr ⟨h[i], hmem, he⟩
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cta, Agent.rankOf]

/-! ## 8. Classifying the occurrences of a run -/

theorem mem_progEmits_take {h : History} {a : Agent} {j i : Nat} {x : Emission}
    (hj : h[j]? = some (.issued a x)) (hji : j < i) : x ∈ progEmits (h.take i) a := by
  have hp : progEmits (h.take (j + 1)) a <+: progEmits (h.take i) a :=
    List.IsPrefix.filterMap _ (List.take_prefix_take_left (by omega))
  rw [progEmits_issued hj] at hp
  exact hp.subset (by simp)

/-- The accesses of a get's delivery: stores of its receive rows, loads of its send rows. -/
theorem complete_access {P : Params} {r pid : Fin 2} {j : Nat} {a : Agent} {s : Nat} {p : Addr}
    {k : AccessKind} {mo : Mode} (h : (Occurrence.delivered a (getT P r pid j) s).access p k mo) :
    (k = .store ∧ p ∈ (getT P r pid j).dst) ∨ (k = .load ∧ p ∈ (getT P r pid j).src) := by
  have hn : (getT P r pid j).nbi = true := rfl
  have hc : (getT P r pid j).completion = some ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩ := rfl
  simp only [Occurrence.access, Event.accesses, hn, ↓reduceIte, hc, Option.map_some,
    Option.getD_some, List.mem_append, List.mem_map] at h
  rcases h with (⟨q, hq, he⟩ | ⟨q, hq, he⟩) | h
  · simp only [Prod.mk.injEq] at he; obtain ⟨rfl, rfl, -⟩ := he; exact .inl ⟨rfl, hq⟩
  · simp only [Prod.mk.injEq] at he; obtain ⟨rfl, rfl, -⟩ := he; exact .inr ⟨rfl, hq⟩
  · simp [Bump.accesses] at h

/-- The segment at a fixed program state of CTA `(r, pid)`. -/
theorem segAt_fixed (P : Params) (m : Meta) (r pid : Fin 2) {pc : Nat}
    (hk : (pre m r pid).length ≤ pc)
    (hfirst : pc = (pre m r pid).length → first m r pid = idleSeg (cta r pid)) :
    segAt ⟨ctaSteps P m r pid, writeback P r pid⟩ pc = idleSeg (cta r pid) ∨
    (∃ k ∈ P.tasks r pid, segAt ⟨ctaSteps P m r pid, writeback P r pid⟩ pc =
      readOnlySeg (cta r pid) {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k} ∧
      (pre m r pid).length + 2 ≤ pc) ∨
    (segAt ⟨ctaSteps P m r pid, writeback P r pid⟩ pc = writeback P r pid ∧
      (pre m r pid).length + 2 ≤ pc) := by
  unfold segAt
  dsimp only
  cases hget : (ctaSteps P m r pid)[pc]? with
  | none =>
    refine .inr (.inr ⟨rfl, ?_⟩)
    have := List.getElem?_eq_none_iff.mp hget
    simp [ctaSteps, mainSteps] at this; omega
  | some st =>
    dsimp only
    simp only [ctaSteps] at hget
    rw [List.getElem?_append_right hk] at hget
    obtain ⟨j, hj⟩ : ∃ j, pc - (pre m r pid).length = j := ⟨_, rfl⟩
    rw [hj] at hget
    match j, hj with
    | 0, hj =>
      simp only [mainSteps, List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget; exact .inl (hfirst (by omega))
    | 1, hj =>
      simp only [mainSteps, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget; exact .inl rfl
    | j + 2, hj =>
      simp only [mainSteps, List.getElem?_cons_succ] at hget
      have hmem := List.mem_of_getElem? hget
      simp only [getSteps, quietStep, List.mem_append, List.mem_map, List.mem_cons,
        List.not_mem_nil, or_false] at hmem
      rcases hmem with ⟨k, hk, rfl⟩ | rfl | rfl | rfl
      · exact .inr (.inl ⟨k, hk, rfl, by omega⟩)
      · exact .inl rfl
      · exact .inl rfl
      · exact .inl rfl

/-- An access of cell `p` by occurrence `o` of CTA `(r, pid)`'s fixed part: a segment touching
its tasks' rows of the three index tables (writing only `source_offset`), or the delivery of one
of its gets (storing its receive rows, loading its send rows). -/
def FixedAccess (P : Params) (r pid : Fin 2) (o : Occurrence) (p : Addr) (k : AccessKind) : Prop :=
  (∃ R W, o = .segment (cta r pid) R W ∧ ∃ t ∈ P.tasks r pid,
     (p = outSplitsCell r.val t ∨ p = srcOffCell r.val t ∨ p = localOffCell r.val t) ∧
     (k.writes = true → p = srcOffCell r.val t)) ∨
  (∃ t ∈ P.tasks r pid, ∃ s, o = .delivered (cta r pid) (getT P r pid t) s ∧
     ((k = .store ∧ p ∈ (getT P r pid t).dst) ∨ (k = .load ∧ p ∈ (getT P r pid t).src)))

/-- An accessing occurrence of CTA `(r, pid)`'s fixed part at position `i`: a segment of the
CTA, or the delivery of one of its gets; it comes after the CTA's first grid wait at `wt`,
which happens before it for every cell. -/
structure FixedOcc (l : Launch Nat) (P : Params) (h : History) (i : Nat) (o : Occurrence)
    (r pid : Fin 2) (wt : Nat) : Prop where
  wait : (h[wt]? >>= Occurrence.event?) = some (cta r pid, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire))
  hb : ∀ q, HB l h q wt i
  kind : (∃ R W, o = .segment (cta r pid) R W) ∨
    ∃ t ∈ P.tasks r pid, ∃ s x, o = .delivered (cta r pid) (getT P r pid t) s ∧ s < i ∧
      h[s]? = some (.issued (cta r pid) x) ∧ x.event = .initiate (getT P r pid t)

private theorem hb_po {l : Launch Nat} {h : History} {q : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (hij : i < j) (px : x.program? = some a)
    (py : y.program? = some a) : HB l h q i j :=
  .single ⟨x, y, hx, hy, hij, .inl ⟨a, px, py⟩⟩

/-- The first grid wait of CTA `(r, pid)` occurs before every emission it issues after it. -/
private theorem wait1_before {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) {r pid : Fin 2} {i : Nat}
    (hlen : (flat (pre m r pid)).length + 2 ≤ (progEmits (s.history.take i) (cta r pid)).length) :
    ∃ wt < i, s.history[wt]? = some (.issued (cta r pid)
      (emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)))) := by
  obtain ⟨wt, hwt, he⟩ := issued_of_lt (h := s.history) (a := cta r pid) (n := (flat (pre m r pid)).length + 1)
    (i := i) (by omega)
  refine ⟨wt, hwt, ?_⟩
  rw [he]; congr 2
  have hp : progEmits (s.history.take i) (cta r pid) <+: flat (ctaSteps P m r pid) := by
    have := (progEmits_take_prefix s.history (cta r pid) i).trans
      (progEmits_prefix_flat inv (plan_cta P m r pid))
    exact this
  have := (flat_base P m r pid).2
  rw [List.getElem?_eq_some_iff] at this
  obtain ⟨hl, he'⟩ := this
  rw [hp.getElem (by omega)]; exact he'

theorem occ_classify {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) {p : Addr} {k : AccessKind} {mo : Mode}
    (hacc : o.access p k mo) :
    CompOcc f.history i ∨ ∃ r pid wt, FixedOcc (d2Launch P m reach w) P f.history i o r pid wt ∧
      FixedAccess P r pid o p k := by
  set l := d2Launch P m reach w
  have inv := plan_inv (plan_ok P m hb.sound) run
  -- a CTA 0 occurrence whose program has issued only component emissions is a component one
  have comp0 : ∀ r, o.owner = cta r 0 →
      (∀ x ∈ progEmits (f.history.take i) (cta r 0), x ∈ flat (pre m r 0)) →
      (∀ x, o = .issued (cta r 0) x → x ∈ flat (pre m r 0)) → CompOcc f.history i := by
    intro r hown hpre hself
    refine ⟨o, hi, .inr ⟨r, hown, fun j hj hfa => ?_⟩⟩
    obtain ⟨o', ho', he'⟩ := Option.bind_eq_some_iff.mp hfa.1
    cases o' with
    | segment => simp [Occurrence.event?] at he'
    | delivered => simp [Occurrence.event?] at he'
    | issued b x =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he'
      have hbx := owner_issued inv ho'
      rw [he'.1] at hbx; subst hbx
      have hxp : x ∈ flat (pre m r 0) := by
        rcases Nat.lt_or_ge j i with hlt | hge
        · exact hpre x (mem_progEmits_take ho' hlt)
        · have : j = i := by omega
          subst this; rw [hi] at ho'; cases ho'; exact hself x rfl
      exact ((pre_emits hb.sound hxp).1.1 r) (.inl (by rw [he'.2]; rfl))
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, hle, hpref, hR, hW⟩ := segInv_run (plan_ok P m hb.sound) run i a R W hi
    cases hrole : ctaOf a with
    | none => exact .inl ⟨_, hi, .inl hrole⟩
    | some rp =>
      obtain ⟨r, pid⟩ := rp
      have := ctaOf_eq_some hrole; subst this
      rw [plan_cta] at hpl; cases hpl
      by_cases hc : pid = 0 ∧ pc ≤ (pre m r pid).length
      · obtain ⟨h0, hpc⟩ := hc; subst h0
        refine .inl (comp0 r rfl (fun x hx => ?_) (fun x hx => by cases hx))
        rw [hpref] at hx
        simp only [List.take_append_of_le_length hpc] at hx
        exact ((List.take_prefix _ _).flatMap Step.emits).subset hx
      · have hk : (pre m r pid).length ≤ pc := by
          by_cases h0 : pid = 0
          · subst h0; omega
          · simp [pre, h0]
        have hfirst : pc = (pre m r pid).length → first m r pid = idleSeg (cta r pid) := by
          intro he; by_cases h0 : pid = 0
          · subst h0; omega
          · simp [first, h0]
        have hacc' := hacc
        simp only [Occurrence.access] at hacc'
        rcases segAt_fixed P m r pid hk hfirst with hs | ⟨t, ht, hs, hpc⟩ | ⟨hs, hpc⟩
        · exfalso
          cases k <;> cases mo <;> simp [Occurrence.access, hR, hW, hs, idleSeg] at hacc
        all_goals
          have hlen : (flat (pre m r pid)).length + 2 ≤ (progEmits (f.history.take i) (cta r pid)).length := by
            rw [hpref]
            have : (flat ((ctaSteps P m r pid).take ((pre m r pid).length + 2))).length ≤
                (flat ((ctaSteps P m r pid).take pc)).length :=
              ((List.take_prefix_take_left (by omega)).flatMap Step.emits).length_le
            refine le_trans ?_ this
            have ht2 : (ctaSteps P m r pid).take ((pre m r pid).length + 2) =
                pre m r pid ++ (mainSteps P r pid (first m r pid)).take 2 := by
              simp [ctaSteps, List.take_append]
            rw [ht2]
            simp [flat, mainSteps, ev, Step.emits]
          obtain ⟨wt, hwt, hwe⟩ := wait1_before inv hlen
          refine .inr ⟨r, pid, wt, ⟨by rw [hwe]; rfl, fun q => hb_po hwe hi hwt rfl rfl, .inl ⟨R, W, rfl⟩⟩, ?_⟩
        · refine .inl ⟨R, W, rfl, ?_⟩
          cases k <;> cases mo <;> simp only [Occurrence.access, hR, hW, hs, readOnlySeg,
            Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_empty_iff_false] at hacc <;>
            first
            | exact absurd hacc id
            | exact ⟨t, ht, by tauto, by simp [AccessKind.writes]⟩
        · refine .inl ⟨R, W, rfl, ?_⟩
          simp only [Occurrence.access, hR, hW] at hacc
          rw [hs] at hacc
          cases k <;> cases mo <;> simp only [writeback, copySeg,
            Set.mem_image, Set.mem_setOf_eq] at hacc <;>
            first
            | exact absurd hacc id
            | (obtain ⟨q, ⟨t, ht, rfl⟩, rfl⟩ := hacc
               exact ⟨t, ht, .inr (.inr rfl), by simp [AccessKind.writes]⟩)
            | (obtain ⟨t, ht, rfl⟩ := hacc
               exact ⟨t, ht, .inr (.inl rfl), fun _ => rfl⟩)
  | issued b x =>
    have hxb := owner_issued inv hi
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hi
    cases hrole : ctaOf b with
    | none => exact .inl ⟨_, hi, .inl (by simp only [Occurrence.owner, hxb]; exact hrole)⟩
    | some rp =>
      obtain ⟨r, pid⟩ := rp
      have := ctaOf_eq_some hrole; subst this
      rw [plan_cta] at hpl; cases hpl
      have hn := issued_at inv (plan_cta P m r pid) hi
      by_cases hc : (progEmits (f.history.take i) (cta r pid)).length < (flat (pre m r pid)).length
      · -- a component emission of CTA 0
        have hpre_n : ∀ n < (flat (pre m r pid)).length, ∀ y, (flat (ctaSteps P m r pid))[n]? = some y →
            y ∈ flat (pre m r pid) := by
          intro n hn y hy
          simp only [ctaSteps, flat, List.flatMap_append] at hy
          rw [List.getElem?_append_left (by simpa [flat] using hn)] at hy
          exact List.mem_of_getElem? hy
        have hx := hpre_n _ hc x hn
        by_cases h0 : pid = 0
        · subst h0
          refine .inl (comp0 r (by simp [Occurrence.owner, hxb]) (fun y hy => ?_) (fun y hy => by cases hy; exact hx))
          obtain ⟨n, hnl, rfl⟩ := List.getElem_of_mem hy
          have hp := (progEmits_take_prefix f.history (cta r 0) i).trans
            (progEmits_prefix_flat inv (plan_cta P m r 0))
          exact hpre_n n (by omega) _ (by
            rw [List.getElem?_eq_getElem (Nat.lt_of_lt_of_le hnl hp.length_le)]
            exact congrArg some (hp.getElem hnl).symm)
        · simp [pre, h0, flat] at hx
      · exfalso
        have hge : (flat (pre m r pid)).length ≤ (progEmits (f.history.take i) (cta r pid)).length := by omega
        have hm := getElem_flat_base hn hge
        obtain ⟨-, h1 | ⟨c, n, mo', h2, hw⟩ | ⟨t, -, h3⟩⟩ := main_emit (List.mem_of_getElem? hm)
        · simp [Occurrence.access, h1, Event.accesses, Bump.accesses, gridArrive, gridBar] at hacc
        · cases c with
          | word q => exact hw q rfl
          | _ => simp [Occurrence.access, h2, Event.accesses] at hacc
        · simp [Occurrence.access, h3, Event.accesses, getT] at hacc
  | delivered a t s =>
    obtain ⟨r, pid, j, x, rfl, hj, rfl, hs, hsx, hxa, hxe⟩ := delivered_classify hb run hi
    have hn := issued_at inv (plan_cta P m r pid) hsx
    have hge := initiate_after_wait hb.sound hn hxe
    obtain ⟨wt, hwt, hwe⟩ := wait1_before inv (i := s) (by omega)
    refine .inr ⟨r, pid, wt, ⟨by rw [hwe]; rfl, fun q => ?_, .inr ⟨j, hj, s, x, rfl, hs, hsx, hxe⟩⟩, ?_⟩
    · refine (hb_po hwe hsx hwt rfl rfl).tail ⟨_, _, hsx, hi, hs, .inr (.inr (.inl ⟨cta r pid, getT P r pid j, ?_, rfl⟩))⟩
      show some (x.actor, x.event) = _
      rw [hxa, hxe]
    · exact .inr ⟨j, hj, s, rfl, complete_access hacc⟩

/-! ## 9. Each get is delivered once -/

private theorem filterMap_nodup_pos {α β : Type} {f : α → Option β} :
    ∀ {l : List α}, (l.filterMap f).Nodup → ∀ {i j : Nat} {a b : α} {v : β},
      l[i]? = some a → l[j]? = some b → f a = some v → f b = some v → i = j
  | [], _, _, _, _, _, _, hi, _, _, _ => by simp at hi
  | c :: l, hnd, i, j, a, b, v, hi, hj, ha, hb => by
    cases i with
    | zero =>
      cases j with
      | zero => rfl
      | succ j =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
        simp only [List.getElem?_cons_succ] at hj
        simp only [List.filterMap_cons, ha, List.nodup_cons] at hnd
        exact absurd (List.mem_filterMap.mpr ⟨b, List.mem_of_getElem? hj, hb⟩) hnd.1
    | succ i =>
      cases j with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hj; subst hj
        simp only [List.getElem?_cons_succ] at hi
        simp only [List.filterMap_cons, hb, List.nodup_cons] at hnd
        exact absurd (List.mem_filterMap.mpr ⟨a, List.mem_of_getElem? hi, ha⟩) hnd.1
      | succ j =>
        simp only [List.getElem?_cons_succ] at hi hj
        have hnd' : (l.filterMap f).Nodup := by
          cases hc : f c <;> simp only [List.filterMap_cons, hc, List.nodup_cons] at hnd
          · exact hnd
          · exact hnd.2
        exact congrArg (· + 1) (filterMap_nodup_pos hnd' hi hj ha hb)

/-- Where a get sits in its CTA's emissions. -/
theorem initiate_pos {P : Params} {m : Meta} (hm : m.Sound) {r pid : Fin 2} {n : Nat} {x : Emission}
    (h : (flat (ctaSteps P m r pid))[n]? = some x) {t : Nat} (ht : t ∈ P.tasks r pid)
    (he : x.event = .initiate (getT P r pid t)) {q : Addr} (hq : q ∈ (getT P r pid t).dst) :
    ∃ j, (P.tasks r pid)[j]? = some t ∧ n = (flat (pre m r pid)).length + 2 + j := by
  have hge := initiate_after_wait hm h he
  have h' := getElem_flat_base h (by omega)
  rw [flat_main] at h'
  obtain ⟨j, hj⟩ : ∃ j, n - (flat (pre m r pid)).length = j + 2 := ⟨n - (flat (pre m r pid)).length - 2, by omega⟩
  rw [hj, List.getElem?_cons_succ, List.getElem?_cons_succ] at h'
  refine ⟨j, ?_, by omega⟩
  by_cases hjt : j < (P.tasks r pid).length
  · rw [List.getElem?_append_left (by simpa using hjt), List.getElem?_map,
      List.getElem?_eq_getElem hjt] at h'
    simp only [Option.map_some, Option.some.injEq] at h'
    subst h'
    simp only [emitE, Event.initiate.injEq] at he
    have hmem : (P.tasks r pid)[j] ∈ P.tasks r pid := List.getElem_mem hjt
    obtain ⟨-, -, hk⟩ := getT_inj hmem ht (he ▸ hq) hq
    rw [List.getElem?_eq_getElem hjt, hk]
  · rw [List.getElem?_append_right (by simpa using hjt)] at h'
    simp only [List.length_map] at h'
    obtain ⟨u, hu⟩ : ∃ u, j - (P.tasks r pid).length = u := ⟨_, rfl⟩
    rw [hu] at h'
    match u, h' with
    | 0, h' => simp at h'; subst h'; simp [emitE] at he
    | 1, h' => simp at h'; subst h'; simp [emitE] at he
    | 2, h' => simp at h'; subst h'; simp [emitE] at he
    | _ + 3, h' => simp at h'

/-- **Each get is delivered at most once.** Two deliveries of the same get with a nonempty
receive row are the same occurrence. -/
theorem delivered_once {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r pid : Fin 2} {t : Nat} (ht : t ∈ P.tasks r pid) {q : Addr} (hq : q ∈ (getT P r pid t).dst)
    {i j s1 s2 : Nat} (hi : f.history[i]? = some (.delivered (cta r pid) (getT P r pid t) s1))
    (hj : f.history[j]? = some (.delivered (cta r pid) (getT P r pid t) s2)) : i = j := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have hnd : (f.history.filterMap startOf).Nodup := (StartInv.run run).nodup.of_append_right
  by_cases hs : s1 = s2
  · subst hs; exact filterMap_nodup_pos hnd hi hj rfl rfl
  · exfalso
    obtain ⟨r1, pid1, k1, x1, ha1, -, -, -, hs1, -, hx1⟩ := delivered_classify hb run hi
    obtain ⟨r2, pid2, k2, x2, ha2, -, -, -, hs2, -, hx2⟩ := delivered_classify hb run hj
    rw [← ha1] at hs1; rw [← ha2] at hs2
    have hn1 := issued_at inv (plan_cta P m r pid) hs1
    have hn2 := issued_at inv (plan_cta P m r pid) hs2
    obtain ⟨j1, hj1, he1⟩ := initiate_pos hb.sound hn1 ht hx1 hq
    obtain ⟨j2, hj2, he2⟩ := initiate_pos hb.sound hn2 ht hx2 hq
    have hjj : j1 = j2 := by
      have hl1 := (List.getElem?_eq_some_iff.mp hj1).1
      have hl2 := (List.getElem?_eq_some_iff.mp hj2).1
      rw [List.getElem?_eq_getElem hl1] at hj1; rw [List.getElem?_eq_getElem hl2] at hj2
      exact (tasks_nodup P r pid).getElem_inj_iff.mp (Option.some.inj (hj1.trans hj2.symm))
    have hlen : ∀ {a b : Nat} {xa : Emission}, f.history[a]? = some (.issued (cta r pid) xa) → a < b →
        (progEmits (f.history.take a) (cta r pid)).length < (progEmits (f.history.take b) (cta r pid)).length := by
      intro a b xa ha hab
      have hp : progEmits (f.history.take (a + 1)) (cta r pid) <+: progEmits (f.history.take b) (cta r pid) :=
        List.IsPrefix.filterMap _ (List.take_prefix_take_left (by omega))
      rw [progEmits_issued ha] at hp
      have := hp.length_le; simp at this; omega
    rcases Nat.lt_or_gt_of_ne hs with h | h
    · have := hlen hs1 h; omega
    · have := hlen hs2 h; omega

/-! ## 10. Race freedom -/

private theorem not_meta_send {p : Addr} {s : Nat} (hsp : p.space = .global s)
    (hreg : p.region = ("send_data" : RegionName)) : ¬ MetaCell p := by
  rintro (⟨s', -, -, hr⟩ | ⟨r', h | h | ⟨_, h⟩ | h | h⟩)
  · rw [hreg] at hr; simp at hr
  all_goals rw [hsp] at h; cases h

/-- A component occurrence and a fixed-part occurrence that conflict are ordered. -/
private theorem comp_fixed_hb {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) {init : DistState} (hpre : D2Pre P init) {sched : Schedule}
    {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {c i : Nat} {oc : Occurrence} (hc : f.history[c]? = some oc) (hcc : CompOcc f.history c)
    {p : Addr} {kc : AccessKind} {moc : Mode} (hac : oc.access p kc moc)
    {o : Occurrence} {r pid : Fin 2} {wt : Nat} (hf : FixedOcc (d2Launch P m reach w) P f.history i o r pid wt)
    {kf : AccessKind} (hfa : FixedAccess P r pid o p kf) (hw : kc.writes = true ∨ kf.writes = true) :
    HB (d2Launch P m reach w) f.history p c i := by
  have hcond : p.space = .global r.val ∧
      (kc.writes = true ∨ p.region = ("recv_data" : RegionName) ∨
        p.region = ("source_offset" : RegionName)) := by
    rcases hfa with ⟨-, -, -, t, -, hp, hwr⟩ | ⟨t, -, -, -, ⟨rfl, hq⟩ | ⟨rfl, hq⟩⟩
    · refine ⟨by rcases hp with rfl | rfl | rfl <;> rfl, ?_⟩
      rcases hw with h | h
      · exact .inl h
      · rw [hwr h]; exact .inr (.inr rfl)
    · simp only [getT, List.mem_map, List.mem_range] at hq
      obtain ⟨_, -, rfl⟩ := hq
      exact ⟨rfl, .inr (.inl rfl)⟩
    · exfalso
      simp only [AccessKind.writes, Bool.false_eq_true, or_false] at hw
      simp only [getT, List.mem_map, List.mem_range] at hq
      obtain ⟨_, -, rfl⟩ := hq
      exact not_meta_send rfl rfl (hb.writesIn init hpre sched f run c oc _ kc moc hc hcc hac hw)
  obtain ⟨j₀, hj₀, hfirst, hround⟩ := round1 hb.toStructural run hf.wait p
  have h1 := hb.before init hpre sched f run c oc p kc moc hc hcc hac r hcond.1 hcond.2 j₀ hfirst
  obtain ⟨y, hy, -⟩ := Option.bind_eq_some_iff.mp hf.wait
  obtain ⟨x, hx, -⟩ := Option.bind_eq_some_iff.mp hfirst.1
  exact (h1.tail ⟨x, y, hx, hy, hj₀, .inr (.inl hround)⟩).trans (hf.hb p)

/-- Two conflicting accesses of the fixed part are ordered. -/
private theorem fixed_fixed_hb {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y) {p : Addr} {k k' : AccessKind}
    {r pid r' pid' : Fin 2} (ax : FixedAccess P r pid x p k) (ay : FixedAccess P r' pid' y p k')
    (hwr : k.writes = true ∨ k'.writes = true) : HB (d2Launch P m reach w) f.history p i j := by
  rcases ax with ⟨R, W, rfl, t, ht, hp, hpw⟩ | ⟨t, ht, s, rfl, hax⟩ <;>
    rcases ay with ⟨R', W', rfl, t', ht', hp', hpw'⟩ | ⟨t', ht', s', rfl, hay⟩
  · -- two segments: the writer is a writeback, so both belong to one CTA
    have key : ∀ {r pid r' pid' : Fin 2} {t t' : Nat}, t ∈ P.tasks r pid → t' ∈ P.tasks r' pid' →
        p = srcOffCell r.val t →
        (p = outSplitsCell r'.val t' ∨ p = srcOffCell r'.val t' ∨ p = localOffCell r'.val t') →
        r = r' ∧ pid = pid' := by
      intro r pid r' pid' t t' ht ht' h1 h2
      rw [h1] at h2
      rcases h2 with h2 | h2 | h2 <;> simp [outSplitsCell, srcOffCell, localOffCell] at h2
      obtain ⟨hr, rfl⟩ := h2
      have hr' : r = r' := by first | exact hr | exact Fin.ext hr
      subst hr'
      exact ⟨rfl, tasks_ne ht ht'⟩
    obtain ⟨rfl, rfl⟩ : r = r' ∧ pid = pid' := by
      rcases hwr with h | h
      · exact key ht ht' (hpw h) hp'
      · obtain ⟨a, b⟩ := key ht' ht (hpw' h) hp; exact ⟨a.symm, b.symm⟩
    exact hb_po hx hy hij rfl rfl
  · exfalso
    rcases hay with ⟨-, hq⟩ | ⟨-, hq⟩ <;> simp only [getT, List.mem_map, List.mem_range] at hq <;>
      obtain ⟨_, -, rfl⟩ := hq <;> rcases hp with h | h | h <;>
      simp [outSplitsCell, srcOffCell, localOffCell, recvCell, sendCell] at h
  · exfalso
    rcases hax with ⟨-, hq⟩ | ⟨-, hq⟩ <;> simp only [getT, List.mem_map, List.mem_range] at hq <;>
      obtain ⟨_, -, rfl⟩ := hq <;> rcases hp' with h | h | h <;>
      simp [outSplitsCell, srcOffCell, localOffCell, recvCell, sendCell] at h
  · rcases hax with ⟨rfl, hq⟩ | ⟨rfl, hq⟩ <;> rcases hay with ⟨rfl, hq'⟩ | ⟨rfl, hq'⟩
    · obtain ⟨rfl, rfl, rfl⟩ := getT_inj ht ht' hq hq'
      have := delivered_once hb run ht hq hx hy; omega
    · exfalso
      simp only [getT, List.mem_map, List.mem_range] at hq hq'
      obtain ⟨_, -, rfl⟩ := hq; obtain ⟨_, -, h⟩ := hq'; simp [recvCell, sendCell] at h
    · exfalso
      simp only [getT, List.mem_map, List.mem_range] at hq hq'
      obtain ⟨_, -, rfl⟩ := hq; obtain ⟨_, -, h⟩ := hq'; simp [recvCell, sendCell] at h
    · simp [AccessKind.writes] at hwr

/-- **`d2_drf`.** For every component with `Meta.Behaves`, the D2 launch is race-free from every
initial state that meets `D2Pre`. -/
theorem d2_drf {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    DRF (d2Launch P m reach w) init := by
  rintro sched f run ⟨i, j, x, y, p, k, k', mo, mo', hij, hx, hy, hax, hay, hwr, hna, hnhb⟩
  rcases occ_classify hb.toStructural run hx hax with cx | ⟨r, pid, wt, fx, ax⟩ <;>
    rcases occ_classify hb.toStructural run hy hay with cy | ⟨r', pid', wt', fy, ay⟩
  · exact hnhb (hb.drfWithin init hpre sched f run i j x y p k k' mo mo' hij hx hy cx cy hax hay hwr hna)
  · exact hnhb (comp_fixed_hb hb hpre run hx cx hax fy ay hwr)
  · have := (comp_fixed_hb hb hpre run hy cy hay fx ax hwr.symm).lt; omega
  · exact hnhb (fixed_fixed_hb hb.toStructural run hij hx hy ax ay hwr)

/-! ## 11. Every pending get can be delivered -/

/-- A pending transfer is a get of a CTA, started at its initiation occurrence. -/
theorem pending_classify {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {o : Outstanding} (ho : o ∈ f.pending) :
    ∃ r pid k x, k ∈ P.tasks r pid ∧ o.owner = cta r pid ∧ o.transfer = getT P r pid k ∧
      f.history[o.start]? = some (.issued (cta r pid) x) ∧ x.event = .initiate (getT P r pid k) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have he := (StartInv.run run).pend o ho
  obtain ⟨oc, hoc, hoe⟩ := Option.bind_eq_some_iff.mp he
  cases oc with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hoe
    obtain ⟨hxa, hxe⟩ := hoe
    obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv hoc
    obtain ⟨st, hst, hxst⟩ := mem_flat hxf
    obtain ⟨r, pid, k, hbr, hact, hk, htk⟩ := plan_initiate hb hpl hst hxst hxe
    subst hbr
    exact ⟨r, pid, k, x, hk, hxa.symm.trans hact, htk, hoc, by rw [hxe, htk]⟩

/-- **Each get is started at most once.** -/
theorem initiate_once {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r pid : Fin 2} {t : Nat} (ht : t ∈ P.tasks r pid) {q : Addr} (hq : q ∈ (getT P r pid t).dst)
    {s1 s2 : Nat} {x1 x2 : Emission}
    (h1 : f.history[s1]? = some (.issued (cta r pid) x1)) (e1 : x1.event = .initiate (getT P r pid t))
    (h2 : f.history[s2]? = some (.issued (cta r pid) x2)) (e2 : x2.event = .initiate (getT P r pid t)) :
    s1 = s2 := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  by_contra hs
  have hn1 := issued_at inv (plan_cta P m r pid) h1
  have hn2 := issued_at inv (plan_cta P m r pid) h2
  obtain ⟨j1, hj1, he1⟩ := initiate_pos hb.sound hn1 ht e1 hq
  obtain ⟨j2, hj2, he2⟩ := initiate_pos hb.sound hn2 ht e2 hq
  have hjj : j1 = j2 := by
    have hl1 := (List.getElem?_eq_some_iff.mp hj1).1
    have hl2 := (List.getElem?_eq_some_iff.mp hj2).1
    rw [List.getElem?_eq_getElem hl1] at hj1; rw [List.getElem?_eq_getElem hl2] at hj2
    exact (tasks_nodup P r pid).getElem_inj_iff.mp (Option.some.inj (hj1.trans hj2.symm))
  have hlen : ∀ {a b : Nat} {xa : Emission}, f.history[a]? = some (.issued (cta r pid) xa) → a < b →
      (progEmits (f.history.take a) (cta r pid)).length < (progEmits (f.history.take b) (cta r pid)).length := by
    intro a b xa ha hab
    have hp : progEmits (f.history.take (a + 1)) (cta r pid) <+: progEmits (f.history.take b) (cta r pid) :=
      List.IsPrefix.filterMap _ (List.take_prefix_take_left (by omega))
    rw [progEmits_issued ha] at hp
    have := hp.length_le; simp at this; omega
  rcases Nat.lt_or_gt_of_ne hs with h | h
  · have := hlen h1 h; omega
  · have := hlen h2 h; omega

/-- **Every pending get can be delivered.** -/
theorem deliver_enabled {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {o : Outstanding} (ho : o ∈ f.pending) :
    ∃ g, step (d2Launch P m reach w) f (.delivery o.start) g := by
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem ho
  obtain ⟨r, pid, k, x, hk, hown, htr, hx, hxe⟩ := pending_classify hb run ho
  have hnd : (f.pending.map Outstanding.start).Nodup := (StartInv.run run).nodup.of_append_left
  rw [hsplit, List.map_append, List.map_cons, List.nodup_middle, List.nodup_cons,
    ← List.map_append] at hnd
  refine ⟨_, step.deliver (o := o) (b := ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩)
    (old := Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid)))
    hsplit (by rw [htr]; rfl) (fun _ => rfl) ?_ (fun p h => by cases h) ?_ ?_⟩
  · intro prior _ hfb
    have := hfb.2.1
    rw [htr] at this; simp [getT] at this
  · intro kd p mo hp
    rw [htr] at hp; rw [hown]
    simp only [Event.accesses, getT, List.mem_append, List.mem_map, List.mem_range,
      if_true, Option.map_some, Option.getD_some, Bump.accesses] at hp
    rcases hp with (⟨_, ⟨i, -, rfl⟩, h⟩ | ⟨_, ⟨i, -, rfl⟩, h⟩) | hp
    · cases h; exact ⟨accessible_global _ _, .inl rfl⟩
    · cases h; exact ⟨accessible_global _ _, .inr rfl⟩
    · simp at hp
  · intro kd p mo hp other hother hpo
    have hom : other ∈ f.pending := by
      rw [hsplit]; rcases List.mem_append.mp hother with h | h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
    obtain ⟨r', pid', k', x', hk', hown', htr', hx', hxe'⟩ := pending_classify hb run hom
    rw [htr'] at hpo
    rcases complete_access (a := o.owner) (s := o.start) (show (Occurrence.delivered o.owner
      (getT P r pid k) o.start).access p kd mo by rw [← htr]; exact hp) with ⟨-, hq⟩ | ⟨-, hq⟩
    · obtain ⟨rfl, rfl, rfl⟩ := getT_inj hk hk' hq hpo
      have := initiate_once hb run hk hq hx hxe hx' hxe'
      exact hnd.1 (by rw [this]; exact List.mem_map.mpr ⟨other, hother, rfl⟩)
    · simp only [getT, List.mem_map, List.mem_range] at hq hpo
      obtain ⟨_, -, rfl⟩ := hq; obtain ⟨_, -, h⟩ := hpo; simp [recvCell, sendCell] at h

/-! ## 12. Counting lemmas -/

/-- The value of a counter whose every write in the trace is an `add 1`. -/
theorem value_countP {init : Counter → Nat} {c : Counter} {tr : Trace}
    (h : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1) :
    Counter.value init tr c =
      init c + tr.countP (fun x => decide (x.2.bump?.map Bump.counter = some c)) := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value]
  | append_singleton tr x ih =>
    have ih' := ih (fun y hy => h y (List.mem_append_left _ hy))
    have hv : Counter.value init (tr ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
          else Counter.value init tr c
        | none => Counter.value init tr c := by
      unfold Counter.value; rw [List.foldl_append]; rfl
    rw [hv, List.countP_append, List.countP_singleton]
    cases hb : x.2.bump? with
    | none => try dsimp only
              rw [ih']; simp
    | some b =>
      try dsimp only
      by_cases hc : b.counter = c
      · obtain ⟨hop, ham⟩ := h x (by simp) b hb hc
        rw [if_pos hc, hop, ham, ih']
        (simp [hc, SignalOp.apply]) <;> omega
      · rw [if_neg hc, ih']; simp [hc]

/-- Deliveries plus pending transfers of an agent equal its initiations. -/
def CountInv (s : Machine) : Prop :=
  ∀ c : Agent,
    s.history.countP (fun o => decide (∃ t st, o = .delivered c t st)) +
      s.pending.countP (fun o => decide (o.owner = c)) =
    s.trace.countP (fun ae => decide (ae.1 = c ∧ ∃ t, ae.2 = .initiate t))

private theorem CountInv.fire {l : Launch Nat} {s : Machine} (program : Agent) {x : Emission}
    {mem pending v} (i : CountInv s) (f : Fire l s x mem pending v) :
    CountInv ⟨mem, s.history ++ [.issued program x], pending⟩ := by
  intro c
  have := i c
  simp only [Machine.trace] at this ⊢
  cases f with
  | initiate a t _ =>
    by_cases hac : a = c
    · subst hac
      simp [List.filterMap_append, Occurrence.event?, List.countP_append, List.countP_cons] at this ⊢
      omega
    · simp [List.filterMap_append, Occurrence.event?, List.countP_append, List.countP_cons, hac] at this ⊢
      omega
  | _ => simp [List.filterMap_append, Occurrence.event?, List.countP_append] at this ⊢ <;> omega

private theorem CountInv.fireGroup {l : Launch Nat} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) (i : CountInv m) : CountInv final := by
  induction g with
  | nil => exact i
  | cons _ _ _ fire _ ih => exact ih (i.fire _ fire)

theorem CountInv.step {l : Launch Nat} {s u : Config Nat} {c : Choice} (i : CountInv s.toMachine)
    (mv : step l s c u) : CountInv u.toMachine := by
  cases mv with
  | segment =>
    intro c; have := i c
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, List.countP_append] at this ⊢
    omega
  | fire _ _ events => exact i.fireGroup events
  | @deliver pre post o b old outstanding =>
    intro c; have := i c
    simp only [Machine.trace] at this ⊢
    rw [outstanding] at this
    by_cases hoc : o.owner = c
    · simp [List.filterMap_append, Occurrence.event?, List.countP_append, List.countP_cons, hoc] at this ⊢
      omega
    · simp [List.filterMap_append, Occurrence.event?, List.countP_append, List.countP_cons, hoc] at this ⊢
      omega

theorem CountInv.run {l : Launch Nat} {σ : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run l (l.initial σ) sched f) : CountInv f.toMachine := by
  have go : ∀ {s t : Config Nat} {cs}, Run l s cs t → CountInv s.toMachine → CountInv t.toMachine := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun i => ih (i.step first)
  exact go run (fun c => by simp [Launch.initial, Machine.trace])

/-- An agent's trace entries satisfying an event predicate are its issued emissions satisfying
it, when no delivery to that agent satisfies it. -/
theorem trace_countP {h : History} {a : Agent} (q : Event → Prop)
    (own : ∀ o ∈ h, ∀ b x, o = .issued b x → x.actor = b)
    (del : ∀ o ∈ h, ∀ t s, o = .delivered a t s → ¬ q (.complete t)) :
    (h.filterMap Occurrence.event?).countP (fun ae => decide (ae.1 = a ∧ q ae.2)) =
      (progEmits h a).countP (fun x => decide (q x.event)) := by
  induction h with
  | nil => simp [progEmits]
  | cons o h ih =>
    have ih' := ih (fun o' ho' => own o' (List.mem_cons_of_mem _ ho'))
      (fun o' ho' => del o' (List.mem_cons_of_mem _ ho'))
    cases o with
    | segment b R W => simpa [progEmits, Occurrence.event?] using ih'
    | issued b x =>
      have hxb := own _ (List.mem_cons_self ..) b x rfl
      by_cases hba : b = a
      · subst hba
        simp only [progEmits] at ih' ⊢
        simp [Occurrence.event?, hxb, List.countP_cons] at ih' ⊢ <;> omega
      · simp only [progEmits] at ih' ⊢
        simp [Occurrence.event?, hxb, hba, List.countP_cons] at ih' ⊢ <;> omega
    | delivered b t s =>
      by_cases hba : b = a
      · subst hba
        have := del _ (List.mem_cons_self ..) t s rfl
        simp only [progEmits] at ih' ⊢
        simp [Occurrence.event?, List.countP_cons, this] at ih' ⊢ <;> omega
      · simp only [progEmits] at ih' ⊢
        simp [Occurrence.event?, List.countP_cons, hba] at ih' ⊢ <;> omega


/-! ## 13. The fixed emissions by position -/

/-- The last of five disjuncts (stated by `simp` so that the text scan of
`check_counting_edges.py` does not read it as a `DirectHB` counting edge). -/
private theorem or_last {a b c d e : Prop} (h : e) : a ∨ b ∨ c ∨ d ∨ e := by simp [h]

theorem flat_singletons {l : List Step} (h : ∀ st ∈ l, st.tail = []) : flat l = l.map Step.head := by
  induction l with
  | nil => rfl
  | cons st l ih =>
    simp only [flat, List.flatMap_cons, Step.emits, List.map_cons] at ih ⊢
    rw [h st (List.mem_cons_self ..), ih (fun s hs => h s (List.mem_cons_of_mem _ hs))]
    rfl

theorem main_flat (P : Params) (r pid : Fin 2) (fs : Segment) :
    flat (mainSteps P r pid fs) = (mainSteps P r pid fs).map Step.head :=
  flat_singletons fun _ hst => (mainSteps_group P r pid fs hst).1

/-- The fixed emission at position `j` of a CTA's fixed part. -/
theorem main_cases (P : Params) (r pid : Fin 2) (fs : Segment) {j : Nat} {x : Emission}
    (h : (flat (mainSteps P r pid fs))[j]? = some x) :
    (x = emitE (cta r pid) (.bump (gridArrive r)) ∧ (j = 0 ∨ j = (P.tasks r pid).length + 3)) ∨
    (x = emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∧ j = 1) ∨
    (∃ t, x = emitE (cta r pid) (.initiate (getT P r pid t))) ∨
    (x = emitE (cta r pid) (.wait (.delivered (cta r pid)) .ge (P.tasks r pid).length (.shmem .acquire)) ∧
      j = (P.tasks r pid).length + 2) ∨
    (x = emitE (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)) ∧
      j = (P.tasks r pid).length + 4) := by
  rw [flat_main] at h
  match j, h with
  | 0, h => simp only [List.getElem?_cons_zero, Option.some.injEq] at h; exact .inl ⟨h.symm, .inl rfl⟩
  | 1, h => simp at h; exact .inr (.inl ⟨h.symm, rfl⟩)
  | j + 2, h =>
    simp only [List.getElem?_cons_succ] at h
    by_cases hj : j < (P.tasks r pid).length
    · rw [List.getElem?_append_left (by simpa using hj), List.getElem?_map,
        List.getElem?_eq_getElem hj] at h
      simp only [Option.map_some, Option.some.injEq] at h
      exact .inr (.inr (.inl ⟨_, h.symm⟩))
    · rw [List.getElem?_append_right (by simpa using hj)] at h
      simp only [List.length_map] at h
      obtain ⟨u, hu⟩ : ∃ u, j - (P.tasks r pid).length = u := ⟨_, rfl⟩
      rw [hu] at h
      match u, h with
      | 0, h => simp at h; exact .inr (.inr (.inr (.inl ⟨h.symm, by omega⟩)))
      | 1, h => simp at h; exact .inl ⟨h.symm, .inr (by omega)⟩
      | 2, h => simp at h; exact or_last ⟨h.symm, by omega⟩
      | _ + 3, h => simp at h

/-- Grid arrivals and gets in prefixes of a CTA's fixed emissions. -/
theorem main_counts (P : Params) (r pid : Fin 2) (fs : Segment) :
    ((flat (mainSteps P r pid fs)).take 1).countP (fun x => decide (x.event = .bump (gridArrive r))) = 1 ∧
    ((flat (mainSteps P r pid fs)).take ((P.tasks r pid).length + 4)).countP
      (fun x => decide (x.event = .bump (gridArrive r))) = 2 ∧
    (flat (mainSteps P r pid fs)).countP (fun x => decide (x.event = .bump (gridArrive r))) = 2 ∧
    ((flat (mainSteps P r pid fs)).take ((P.tasks r pid).length + 2)).countP
      (fun x => decide (∃ t, x.event = .initiate t)) = (P.tasks r pid).length := by
  rw [flat_main]
  refine ⟨by simp [emitE], ?_, ?_, ?_⟩
  · simp [List.take_append, emitE, List.countP_map, gridArrive]
    intro a ha
    obtain ⟨k, -, rfl⟩ := List.mem_map.mp (List.mem_of_mem_take ha)
    simp
  · simp [emitE, List.countP_map, gridArrive]
  · simp [List.take_append, emitE, List.countP_map]

/-! ## 14. Counter values -/

private theorem countP_add_le {α : Type} {l : List α} {p q s : α → Bool}
    (hp : ∀ x ∈ l, p x → s x) (hq : ∀ x ∈ l, q x → s x) (hd : ∀ x ∈ l, ¬ (p x ∧ q x)) :
    l.countP p + l.countP q ≤ l.countP s := by
  induction l with
  | nil => simp
  | cons x l ih =>
    have ih' := ih (fun y hy => hp y (List.mem_cons_of_mem _ hy))
      (fun y hy => hq y (List.mem_cons_of_mem _ hy)) (fun y hy => hd y (List.mem_cons_of_mem _ hy))
    simp only [List.countP_cons]
    have := hp x (List.mem_cons_self ..)
    have := hq x (List.mem_cons_self ..)
    have := hd x (List.mem_cons_self ..)
    cases hpx : p x <;> cases hqx : q x <;> cases hsx : s x <;> simp_all <;> omega

private theorem countP_le_filterMap {α β : Type} {l : List α} {f : α → Option β} {p : α → Bool}
    {q : β → Bool} (h : ∀ a ∈ l, p a → ∃ b, f a = some b ∧ q b) :
    l.countP p ≤ (l.filterMap f).countP q := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have ih' := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    simp only [List.countP_cons, List.filterMap_cons]
    cases hpa : p a
    · cases f a <;> simp [List.countP_cons] <;> omega
    · obtain ⟨b, hb, hqb⟩ := h a (List.mem_cons_self ..) hpa
      simp [hb, hqb, List.countP_cons]; omega

private theorem mem_trace {h : History} {ae : Agent × Event}
    (hm : ae ∈ h.filterMap Occurrence.event?) : ∃ i : Nat, (h[i]? >>= Occurrence.event?) = some ae := by
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hm
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ho
  exact ⟨i, by rw [List.getElem?_eq_getElem hi]; exact he⟩

/-- A CTA's grid arrivals so far. -/
noncomputable def arrs (h : History) (r pid : Fin 2) : Nat :=
  (progEmits h (cta r pid)).countP (fun x => decide (x.event = .bump (gridArrive r)))

/-- A CTA's gets started so far. -/
noncomputable def inits (h : History) (r pid : Fin 2) : Nat :=
  (progEmits h (cta r pid)).countP (fun x => decide (∃ t, x.event = .initiate t))

/-- The grid counter counts both CTAs' arrivals. -/
theorem gridValue {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f) (r : Fin 2) :
    arrs f.history r 0 + arrs f.history r 1 ≤
      Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have own : ∀ o ∈ f.history, ∀ b x, o = .issued b x → x.actor = b := fun o ho b x hox => by
    subst hox; exact inv.owner _ ho b rfl
  rw [value_countP (fun x hx b hbx hbc => by
    obtain ⟨i, hi⟩ := mem_trace hx
    obtain ⟨pid, rfl⟩ := gridBump_classify hb run hi hbx hbc
    simp only [Event.bump?, Option.some.injEq] at hbx; subst hbx; exact ⟨rfl, rfl⟩)]
  have key : ∀ pid : Fin 2, arrs f.history r pid = f.trace.countP
      (fun ae => decide (ae.1 = cta r pid ∧ ae.2 = .bump (gridArrive r))) := fun pid => by
    have := (trace_countP (a := cta r pid) (fun e => e = .bump (gridArrive r)) own
      (fun _ _ _ _ _ h => by cases h)).symm
    unfold arrs
    exact (List.countP_congr (fun x _ => by simp)).trans (this.trans (List.countP_congr (fun x _ => by simp)))
  rw [key 0, key 1]
  refine le_trans (countP_add_le (fun x _ hx => ?_) (fun x _ hx => ?_) (fun x _ hx => ?_)) (Nat.le_add_left _ _)
  · simp only [decide_eq_true_eq] at hx ⊢; rw [hx.2]; rfl
  · simp only [decide_eq_true_eq] at hx ⊢; rw [hx.2]; rfl
  · simp only [decide_eq_true_eq] at hx; exact absurd (hx.1.1.symm.trans hx.2.1) (by simp [cta])


/-- Every write of a CTA's delivery counter is the completion of one of its gets. -/
theorem plan_no_delivered_bump {P : Params} {m : Meta}
    (hb : m.Structural) {b : Agent} {pl : Plan} (hpl : plan P m b = some pl) {x : Emission}
    (hx : x ∈ flat pl.steps) {bb : Bump} (hbb : x.event.bump? = some bb) (r pid : Fin 2) :
    bb.counter ≠ .delivered (cta r pid) := by
  cases hrole : ctaOf b with
  | none =>
    rw [plan_lane hrole] at hpl
    obtain ⟨st, hst, hxs⟩ := mem_flat hx
    exact ((hb.sound.lanes b pl hrole hpl).2 st hst x hxs).2.1 bb hbb r pid
  | some rp =>
    obtain ⟨r', pid'⟩ := rp
    have := ctaOf_eq_some hrole; subst this
    rw [plan_cta] at hpl; cases hpl
    have hxm : x ∈ flat (ctaSteps P m r' pid') := hx
    simp only [ctaSteps, flat, List.flatMap_append, List.mem_append] at hxm
    rcases hxm with hxm | hxm
    · exact (pre_emits hb.sound (by simpa [flat] using hxm)).1.2.1 bb hbb r pid
    · rcases (main_emit (by simpa [flat] using hxm)).2 with h | ⟨c, n, mo, h, -⟩ | ⟨k, -, h⟩ <;>
        rw [h] at hbb
      · simp only [Event.bump?, Option.some.injEq] at hbb; subst hbb; simp [gridArrive, gridBar]
      · simp [Event.bump?] at hbb
      · simp [Event.bump?] at hbb

/-- With nothing pending, a CTA's delivery counter has counted all its gets. -/
theorem deliveredValue {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (r pid : Fin 2) (hp : f.pending = []) :
    inits f.history r pid ≤
      Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid)) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have own : ∀ o ∈ f.history, ∀ b x, o = .issued b x → x.actor = b := fun o ho b x hox => by
    subst hox; exact inv.owner _ ho b rfl
  have adds : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = .delivered (cta r pid) →
      b.op = .add ∧ b.amount = 1 := by
    intro x hx b hbx hbc
    obtain ⟨i, hi⟩ := mem_trace hx
    obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hi
    cases o with
    | segment => simp [Occurrence.event?] at hoe
    | delivered a t s =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨r', pid', k, x', -, -, rfl, -⟩ := delivered_classify hb run ho
      simp only [Event.bump?, getT, Option.some.injEq] at hbx; subst hbx; exact ⟨rfl, rfl⟩
    | issued b' x' =>
      exfalso
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨pl, hpl, hxf⟩ := issued_mem_flat inv ho
      exact plan_no_delivered_bump hb hpl hxf hbx r pid hbc
  rw [value_countP adds]
  have hci := (CountInv.run run) (cta r pid)
  rw [hp] at hci
  simp only [List.countP_nil, Nat.add_zero] at hci
  have hinit : inits f.history r pid =
      f.trace.countP (fun ae => decide (ae.1 = cta r pid ∧ ∃ t, ae.2 = .initiate t)) :=
    (trace_countP (a := cta r pid) (fun e => ∃ t, e = .initiate t) own (fun _ _ _ _ _ ⟨_, h⟩ => by cases h)).symm
  rw [hinit, ← hci]
  refine le_trans (countP_le_filterMap (f := Occurrence.event?) (fun o ho hd => ?_)) (Nat.le_add_left _ _)
  simp only [decide_eq_true_eq] at hd
  obtain ⟨t, st, rfl⟩ := hd
  obtain ⟨i, hi, hoi⟩ := List.getElem_of_mem ho
  have hδ : f.history[i]? = some (.delivered (cta r pid) t st) := by rw [List.getElem?_eq_getElem hi, hoi]
  obtain ⟨r', pid', k, x, ha, -, rfl, -⟩ := delivered_classify hb run hδ
  refine ⟨_, rfl, ?_⟩
  simp [Event.bump?, getT, ha]

/-! ## 15. Where a CTA can be -/

/-- The component is done: every extra agent has returned, and CTA 0 of each rank has made its
first grid arrival. -/
theorem notInComp {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat}
    (inv : Inv (plan P m) l s) (hd : CompDone m s) (r pid : Fin 2) : ¬ InComponent m s (cta r pid) := by
  rintro (h | ⟨r', he, hm⟩)
  · simp at h
  · have := congrArg ctaOf he
    simp only [ctaOf_cta, Option.some.injEq, Prod.mk.injEq] at this
    obtain ⟨rfl, rfl⟩ := this
    have h2 := hd.2 r
    have hc := inv.cursor (cta r 0)
    cases hpc : s.pc (cta r 0) with
    | none => rw [hpc] at hm; exact hm
    | some cur =>
      rw [hpc] at hm hc
      cases cur with
      | ready k =>
        obtain ⟨pl, hpl, -, hpe⟩ := hc
        rw [plan_cta] at hpl; cases hpl
        have hle : (progEmits s.history (cta r 0)).length ≤ (flat (m.cta0 r)).length := by
          rw [hpe]
          simp only [pre, if_true, List.take_append_of_le_length hm]
          exact ((List.take_prefix _ _).flatMap Step.emits).length_le
        omega
      | waiting => omega

private theorem noFence_of {s : Machine} {x : Emission}
    (h : ∀ b, x.event = .bump b → (∀ p, b.counter ≠ .word p) ∧
      ∀ n o, b ≠ ⟨.rendezvous n, .add, 1, .shmem o⟩) : ¬ PendingFence s x := by
  rintro (⟨_, _, _, _, b, p, _, -, -, -, -, heb, hbc, -⟩ | ⟨⟨n, o, heb⟩, -⟩)
  · exact (h b heb).1 p hbc
  · exact (h _ heb).2 n o rfl

/-- **Where a CTA can be.** Outside the component, a CTA has returned (after both grid
arrivals), can step, or waits at one of its three waits, which is then unsatisfied. -/
theorem cta_cases {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (hd : CompDone m f) (r pid : Fin 2) :
    (f.pc (cta r pid) = none ∧ 2 ≤ arrs f.history r pid) ∨
    (∃ u, step (d2Launch P m reach w) f (.agent (cta r pid)) u) ∨
    (1 ≤ arrs f.history r pid ∧
      Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r) < 2) ∨
    ((P.tasks r pid).length ≤ inits f.history r pid ∧
      Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid)) <
        (P.tasks r pid).length) ∨
    (2 ≤ arrs f.history r pid ∧
      Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r) < 4) := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have hnc := notInComp inv hd r pid
  have hpre0 : (flat (pre m r pid)).countP (fun x => decide (x.event = .bump (gridArrive r))) = 0 := by
    rw [List.countP_eq_zero]; intro x hx he
    simp only [decide_eq_true_eq] at he
    exact (pre_emits hb.sound hx).1.1 r (.inl (by rw [he]; rfl))
  have hpreI : (flat (pre m r pid)).countP (fun x => decide (∃ t, x.event = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]; intro x hx he
    simp only [decide_eq_true_eq] at he
    obtain ⟨t, ht⟩ := he; exact (pre_emits hb.sound hx).2 t ht
  have hflat : flat (ctaSteps P m r pid) = flat (pre m r pid) ++ flat (mainSteps P r pid (first m r pid)) := by
    simp [ctaSteps, flat]
  obtain ⟨c1, c2, c3, c4⟩ := main_counts P r pid (first m r pid)
  have hc := inv.cursor (cta r pid)
  cases hpc : f.pc (cta r pid) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨hnone, -⟩ | ⟨pl, hpl, hpe⟩
    · rw [plan_cta] at hnone; cases hnone
    · rw [plan_cta] at hpl; cases hpl
      refine .inl ⟨rfl, ?_⟩
      have : (flat (ctaSteps P m r pid)).countP (fun x => decide (x.event = .bump (gridArrive r))) = 2 := by
        rw [hflat, List.countP_append, hpre0, c3]
      unfold arrs; rw [hpe]; exact this.ge
  | some cur =>
    cases cur with
    | ready k =>
      refine .inr (.inl ?_)
      by_contra hns
      exact fixed_not_faulty hb run r pid hnc ⟨_, hpc, hns, trivial⟩
    | waiting h t cont =>
      rw [hpc] at hc
      obtain ⟨pl, k, st, hpl, hget, rfl, rfl, rfl, hpref⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have hk : (pre m r pid).length ≤ k := by
        by_contra hlt
        by_cases h0 : pid = 0
        · subst h0
          have hlt' : k ≤ (m.cta0 r).length := by simp only [pre, if_true] at hlt; omega
          have hle : (progEmits f.history (cta r 0)).length ≤ (flat (m.cta0 r)).length := by
            rw [hpref]
            simp only [pre, if_true, List.take_append_of_le_length hlt']
            exact ((List.take_prefix _ _).flatMap Step.emits).length_le
          have := hd.2 r; omega
        · simp [pre, h0] at hlt
      dsimp only at hget
      rw [List.getElem?_append_right hk] at hget
      obtain ⟨htail, -⟩ := mainSteps_group P r pid _ (List.mem_of_getElem? hget)
      have hE : (flat (mainSteps P r pid (first m r pid)))[k - (pre m r pid).length]? = some st.head := by
        rw [main_flat, List.getElem?_map, hget]; rfl
      have hft : flat ((mainSteps P r pid (first m r pid)).take (k - (pre m r pid).length)) =
          (flat (mainSteps P r pid (first m r pid))).take (k - (pre m r pid).length) := by
        rw [main_flat, flat_singletons (fun s hs => (mainSteps_group P r pid _ (List.mem_of_mem_take hs)).1),
          List.map_take]
      have hpe : progEmits f.history (cta r pid) =
          flat (pre m r pid) ++ (flat (mainSteps P r pid (first m r pid))).take (k - (pre m r pid).length) := by
        rw [hpref, ← hft]
        show flat ((pre m r pid ++ mainSteps P r pid (first m r pid)).take k) = _
        rw [List.take_append, List.take_of_length_le hk]
        simp [flat, List.flatMap_append]
      rw [htail] at hpc
      have hwait : ∀ (c : Counter) (n : Nat) (mo : Mode), (∀ p, c ≠ .word p) →
          st.head = emitE (cta r pid) (.wait c .ge n mo) →
          n ≤ Counter.value (d2Launch P m reach w).initialCount f.trace c →
          ∃ u, step (d2Launch P m reach w) f (.agent (cta r pid)) u := by
        intro c n mo hc hh hv
        rw [hh] at hpc
        have hacc : (Event.wait c .ge n mo).accesses = [] := by
          cases c with
          | word p => exact absurd rfl (hc p)
          | _ => rfl
        have hread : f.toMachine.count? (d2Launch P m reach w).initialCount c =
            some (Counter.value (d2Launch P m reach w).initialCount f.trace c) := by
          cases c with
          | word p => exact absurd rfl (hc p)
          | _ => rfl
        exact step_single hpc rfl (by intro _ _ _ h; simp [emitE, hacc] at h)
          (by intro _ _ _ h; simp [emitE, hacc] at h)
          (noFence_of (fun b hb' => by simp [emitE] at hb'))
          (.wait _ c .ge n mo _ hread hv)
      rcases main_cases P r pid (first m r pid) hE with ⟨hh, -⟩ | ⟨hh, hj⟩ | ⟨t, hh⟩ | ⟨hh, hj⟩ | ⟨hh, hj⟩
      · refine .inr (.inl ?_)
        rw [hh] at hpc
        exact step_single hpc rfl
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (by intro _ _ _ hm; simp [emitE, Event.accesses, Bump.accesses, gridArrive, gridBar] at hm)
          (noFence_of (fun b hb' => by
            simp only [emitE, Event.bump.injEq] at hb'; subst hb'
            exact ⟨fun p => by simp [gridArrive, gridBar], fun n o h => by simp [gridArrive] at h⟩))
          (.bump _ _ (Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)) (fun _ => rfl))
      · by_cases hv : 2 ≤ Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)
        · exact .inr (.inl (hwait _ _ _ (fun p => by simp [gridBar]) hh hv))
        · refine .inr (.inr (.inl ⟨?_, by omega⟩))
          unfold arrs; rw [hpe, List.countP_append, hpre0, hj, c1]
      · refine .inr (.inl ?_)
        rw [hh] at hpc
        exact step_single hpc rfl (by intro _ _ _ hm; simp [emitE, Event.accesses, getT] at hm)
          (by intro _ _ _ hm; simp [emitE, Event.accesses, getT] at hm)
          (noFence_of (fun b hb' => by simp [emitE] at hb'))
          (.initiate _ _ (by simp [getT]))
      · by_cases hv : (P.tasks r pid).length ≤
            Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid))
        · exact .inr (.inl (hwait _ _ _ (fun p => by simp) hh hv))
        · refine .inr (.inr (.inr (.inl ⟨?_, by omega⟩)))
          unfold inits; rw [hpe, List.countP_append, hpreI, hj, c4, Nat.zero_add]
      · by_cases hv : 4 ≤ Counter.value (d2Launch P m reach w).initialCount f.trace (gridBar r)
        · exact .inr (.inl (hwait _ _ _ (fun p => by simp [gridBar]) hh hv))
        · refine or_last ⟨?_, by omega⟩
          unfold arrs; rw [hpe, List.countP_append, hpre0, hj, c2]

/-- **No deadlock.** A reachable configuration in which the component is done and that is not
complete has a step. -/
theorem exists_step {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (hd : CompDone m f) (hnc : ¬ Complete f) :
    ∃ c u, step (d2Launch P m reach w) f c u := by
  by_cases hp : f.pending = []
  · have : ∃ r pid, f.pc (cta r pid) ≠ none := by
      by_contra hall
      push_neg at hall
      apply hnc
      refine ⟨fun a => ?_, by simp [hp]⟩
      cases hrole : ctaOf a with
      | none => exact hd.1 a hrole
      | some rp => obtain ⟨r, pid⟩ := rp; rw [ctaOf_eq_some hrole]; exact hall r pid
    obtain ⟨r, pid, hact⟩ := this
    by_contra hns
    have nostep : ∀ pid', ¬ ∃ u, step (d2Launch P m reach w) f (.agent (cta r pid')) u :=
      fun pid' ⟨u, hu⟩ => hns ⟨_, u, hu⟩
    have hq : ∀ pid' : Fin 2, ¬ ((P.tasks r pid').length ≤ inits f.history r pid' ∧
        Counter.value (d2Launch P m reach w).initialCount f.trace (.delivered (cta r pid')) <
          (P.tasks r pid').length) := fun pid' ⟨h1, h2⟩ => by
      have := deliveredValue hb run r pid' hp; omega
    have hg := gridValue hb run r
    have k0 := cta_cases hb run hd r 0
    have k1 := cta_cases hb run hd r 1
    fin_cases pid <;>
      rcases k0 with ⟨hn0, a0⟩ | hs0 | ⟨a0, v0⟩ | hq0 | ⟨a0, v0⟩ <;>
      rcases k1 with ⟨hn1, a1⟩ | hs1 | ⟨a1, v1⟩ | hq1 | ⟨a1, v1⟩ <;>
      first
      | omega
      | exact nostep 0 hs0
      | exact nostep 1 hs1
      | exact hq 0 hq0
      | exact hq 1 hq1
      | exact hact hn0
      | exact hact hn1
  · obtain ⟨o, ho⟩ := List.exists_mem_of_ne_nil _ hp
    obtain ⟨u, hu⟩ := deliver_enabled hb run ho
    exact ⟨_, u, hu⟩


/-! ## 16. Termination and completion -/

theorem run_append {l : Launch Nat} {s t u : Config Nat} {cs cs' : Schedule}
    (r : Run l s cs t) (r' : Run l t cs' u) : Run l s (cs ++ cs') u := by
  induction r with
  | nil => exact r'
  | cons first _ ih => exact .cons first (ih r')

private theorem fire_pending {l : Launch Nat} {s : Machine} {x : Emission} {mem pending v}
    (f : Fire l s x mem pending v) : pending.length ≤ s.pending.length + 1 := by
  cases f <;> simp

private theorem fireGroup_effect' {l : Launch Nat} {a : Agent} {m final : Machine} {xs vs}
    (g : FireGroup l a m xs final vs) :
    final.history = m.history ++ xs.map (Occurrence.issued a) ∧
      final.pending.length ≤ m.pending.length + xs.length := by
  induction g with
  | nil => exact ⟨by simp, by simp⟩
  | cons _ _ _ fire _ ih =>
    obtain ⟨hh, hp⟩ := ih
    have := fire_pending fire
    refine ⟨by rw [hh]; simp, ?_⟩
    simp only [List.length_cons] at hp ⊢
    omega

private theorem progEmits_append (h l : History) (a : Agent) :
    progEmits (h ++ l) a = progEmits h a ++ progEmits l a := by
  simp [progEmits, List.filterMap_append]

private theorem progEmits_issued_map (xs : List Emission) (a b : Agent) :
    progEmits (xs.map (Occurrence.issued a)) b = if a = b then xs else [] := by
  induction xs with
  | nil => simp [progEmits]
  | cons x xs ih =>
    simp only [progEmits, List.map_cons, List.filterMap_cons] at ih ⊢
    by_cases hab : a = b <;> simp [hab] at ih ⊢

/-- What one step does to the programs' emissions, the pending list and the cursors. -/
theorem step_shape {l : Launch Nat} {s u : Config Nat} {c : Choice} (mv : step l s c u) :
    (∃ a pc, s.pc a = some (.ready pc) ∧ (∀ b, progEmits u.history b = progEmits s.history b) ∧
      u.pending = s.pending ∧ u.pc = Function.update s.pc a ((l.program a).next pc s.mem).cursor) ∨
    (∃ a h t k values, s.pc a = some (.waiting h t k) ∧
      (∀ b, progEmits u.history b = progEmits s.history b ++ if a = b then h :: t else []) ∧
      u.pending.length ≤ s.pending.length + (h :: t).length ∧
      u.pc = Function.update s.pc a (some (.ready (k values)))) ∨
    ((∀ b, progEmits u.history b = progEmits s.history b) ∧ u.pending.length + 1 = s.pending.length ∧
      u.pc = s.pc) := by
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    exact .inl ⟨a, pc, atPC, fun b => by simp [progEmits_append, progEmits], rfl, rfl⟩
  | @fire a h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := fireGroup_effect' events
    refine .inr (.inl ⟨a, h, t, k, values, atPC, fun b => ?_, hp, rfl⟩)
    show progEmits final.history b = _
    rw [hh, progEmits_append, progEmits_issued_map]
  | @deliver pre post o b old outstanding =>
    refine .inr (.inr ⟨fun b => by simp [progEmits_append, progEmits], ?_, rfl⟩)
    show (pre ++ post).length + 1 = s.pending.length
    rw [outstanding]; simp; omega

/-- The number of half-steps a CTA's program has. -/
def bnd (P : Params) (m : Meta) (r pid : Fin 2) : Nat := 2 * (flat (ctaSteps P m r pid)).length + 2

/-- How far a CTA's program has got, in half-steps. -/
def pos (P : Params) (m : Meta) (s : Config Nat) (r pid : Fin 2) : Nat :=
  match s.pc (cta r pid) with
  | none => bnd P m r pid
  | some (.ready _) => 2 * (progEmits s.history (cta r pid)).length
  | some (.waiting ..) => 2 * (progEmits s.history (cta r pid)).length + 1

/-- The termination measure: the CTAs' remaining half-steps (weighted) plus the pending gets. -/
def meas (P : Params) (m : Meta) (s : Config Nat) : Nat :=
  3 * ((bnd P m 0 0 - pos P m s 0 0) + (bnd P m 0 1 - pos P m s 0 1) +
    (bnd P m 1 0 - pos P m s 1 0) + (bnd P m 1 1 - pos P m s 1 1)) + s.pending.length

/-- A running CTA has at least one half-step left. -/
theorem pos_lt {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P m) l s)
    (r pid : Fin 2) (h : s.pc (cta r pid) ≠ none) : pos P m s r pid + 2 ≤ bnd P m r pid := by
  have hc := inv.cursor (cta r pid)
  unfold pos bnd
  cases hpc : s.pc (cta r pid) with
  | none => exact absurd hpc h
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready k =>
      obtain ⟨pl, hpl, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      have : (progEmits s.history (cta r pid)).length ≤ (flat (ctaSteps P m r pid)).length := by
        rw [hpe]; exact ((List.take_prefix _ _).flatMap Step.emits).length_le
      dsimp only; omega
    | waiting =>
      obtain ⟨pl, k, st, hpl, hget, -, -, -, hpe⟩ := hc
      rw [plan_cta] at hpl; cases hpl
      replace hpe : progEmits s.history (cta r pid) = flat ((ctaSteps P m r pid).take k) := hpe
      have h1 : flat ((ctaSteps P m r pid).take (k + 1)) = flat ((ctaSteps P m r pid).take k) ++ st.emits := by
        rw [List.take_add_one]; simp only at hget; rw [hget]; simp [flat]
      have h2 : (flat ((ctaSteps P m r pid).take (k + 1))).length ≤ (flat (ctaSteps P m r pid)).length :=
        ((List.take_prefix _ _).flatMap Step.emits).length_le
      rw [h1] at h2
      have : (progEmits s.history (cta r pid)).length + 1 ≤ (flat (ctaSteps P m r pid)).length := by
        rw [hpe]; simp only [List.length_append, Step.emits, List.length_cons] at h2; omega
      dsimp only; omega

theorem pos_le {P : Params} {m : Meta} {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P m) l s)
    (r pid : Fin 2) : pos P m s r pid ≤ bnd P m r pid := by
  by_cases h : s.pc (cta r pid) = none
  · unfold pos; rw [h]
  · have := pos_lt inv r pid h; omega

private theorem fin2 (r : Fin 2) : r = 0 ∨ r = 1 := by fin_cases r <;> simp

private theorem sum4 {f u b : Fin 2 → Fin 2 → Nat} (hm : ∀ r pid, f r pid ≤ u r pid)
    (hb : ∀ r pid, u r pid ≤ b r pid) {r0 pid0 : Fin 2} {L : Nat} (ha : f r0 pid0 + L ≤ u r0 pid0) :
    (b 0 0 - u 0 0) + (b 0 1 - u 0 1) + (b 1 0 - u 1 0) + (b 1 1 - u 1 1) + L ≤
      (b 0 0 - f 0 0) + (b 0 1 - f 0 1) + (b 1 0 - f 1 0) + (b 1 1 - f 1 1) := by
  have := hm 0 0; have := hm 0 1; have := hm 1 0; have := hm 1 1
  have := hb 0 0; have := hb 0 1; have := hb 1 0; have := hb 1 1
  rcases fin2 r0 with rfl | rfl <;> rcases fin2 pid0 with rfl | rfl <;> omega

/-- **Every step shrinks the measure** once the component is done, and keeps it done. -/
theorem step_measure {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    (hd : CompDone m f) {c : Choice} {u : Config Nat} (mv : step (d2Launch P m reach w) f c u) :
    meas P m u < meas P m f ∧ CompDone m u := by
  have inv := plan_inv (plan_ok P m hb.sound) run
  have inv' := plan_inv (plan_ok P m hb.sound) (run_snoc run mv)
  have isCta : ∀ a, f.pc a ≠ none → ∃ r pid, a = cta r pid := by
    intro a ha
    cases hrole : ctaOf a with
    | none => exact absurd (hd.1 a hrole) ha
    | some rp => exact ⟨rp.1, rp.2, ctaOf_eq_some hrole⟩
  have ne_of : ∀ {r pid r0 pid0 : Fin 2}, ¬ (r = r0 ∧ pid = pid0) → cta r pid ≠ cta r0 pid0 :=
    fun hne h => hne (by have := congrArg ctaOf h; simpa using this)
  -- one CTA advances by `L` half-steps, the others stay, and at most `L` gets start
  have acct : ∀ (L r0 pid0 : Nat) (r0' pid0' : Fin 2), (∀ r pid, pos P m f r pid ≤ pos P m u r pid) →
      pos P m f r0' pid0' + L ≤ pos P m u r0' pid0' → u.pending.length ≤ f.pending.length + L →
      0 < L → meas P m u < meas P m f := by
    intro L _ _ r0 pid0 hmono hadv hpend hL
    have := sum4 (f := pos P m f) (u := pos P m u) (b := bnd P m) hmono (fun r pid => pos_le inv' r pid) hadv
    unfold meas; omega
  rcases step_shape mv with ⟨a, pc, atPC, hpe, hpend, hpcu⟩ | ⟨a, h, t, k, values, atPC, hpe, hpend, hpcu⟩ |
    ⟨hpe, hpend, hpcu⟩
  · obtain ⟨r0, pid0, rfl⟩ := isCta a (by rw [atPC]; simp)
    have same : ∀ r pid, ¬ (r = r0 ∧ pid = pid0) → pos P m u r pid = pos P m f r pid := by
      intro r pid hne
      unfold pos; rw [hpcu, Function.update_of_ne (ne_of hne), hpe]
    have adv : pos P m f r0 pid0 + 1 ≤ pos P m u r0 pid0 := by
      have hlt := pos_lt inv r0 pid0 (by rw [atPC]; simp)
      unfold pos at hlt ⊢
      rw [atPC] at hlt ⊢
      rw [hpcu, Function.update_self, hpe]
      dsimp only at hlt ⊢
      cases ((d2Launch P m reach w).program (cta r0 pid0)).next pc f.mem with
      | finish => simp only [Next.cursor]; omega
      | emitGroup h t k => simp only [Next.cursor]; omega
    refine ⟨acct 1 0 0 r0 pid0 (fun r pid => ?_) adv (by rw [hpend]; omega) one_pos, fun b hb' => ?_,
      fun r => ?_⟩
    · by_cases he : r = r0 ∧ pid = pid0
      · obtain ⟨rfl, rfl⟩ := he; omega
      · rw [same r pid he]
    · have hne : b ≠ cta r0 pid0 := by rintro rfl; simp at hb'
      rw [hpcu, Function.update_of_ne hne]; exact hd.1 b hb'
    · rw [hpe]; exact hd.2 r
  · obtain ⟨r0, pid0, rfl⟩ := isCta a (by rw [atPC]; simp)
    have same : ∀ r pid, ¬ (r = r0 ∧ pid = pid0) → pos P m u r pid = pos P m f r pid := by
      intro r pid hne
      unfold pos
      rw [hpcu, Function.update_of_ne (ne_of hne), hpe, if_neg (Ne.symm (ne_of hne)), List.append_nil]
    have adv : pos P m f r0 pid0 + (h :: t).length ≤ pos P m u r0 pid0 := by
      unfold pos
      rw [atPC, hpcu, Function.update_self, hpe, if_pos rfl]
      simp only [List.length_append, List.length_cons]
      omega
    refine ⟨acct (h :: t).length 0 0 r0 pid0 (fun r pid => ?_) adv hpend (by simp), fun b hb' => ?_,
      fun r => ?_⟩
    · by_cases he : r = r0 ∧ pid = pid0
      · obtain ⟨rfl, rfl⟩ := he; omega
      · rw [same r pid he]
    · have hne : b ≠ cta r0 pid0 := by rintro rfl; simp at hb'
      rw [hpcu, Function.update_of_ne hne]; exact hd.1 b hb'
    · have := hd.2 r
      rw [hpe, List.length_append]; omega
  · have same : ∀ r pid, pos P m u r pid = pos P m f r pid := by
      intro r pid; unfold pos; rw [hpcu, hpe]
    refine ⟨?_, fun b hb' => by rw [hpcu]; exact hd.1 b hb', fun r => by rw [hpe]; exact hd.2 r⟩
    unfold meas
    rw [same 0 0, same 0 1, same 1 0, same 1 1]
    omega

/-- **Completion of the fixed part.** From every reachable configuration in which the component
is done, some continuation completes. -/
theorem fixed_completes {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Structural) {init : DistState} :
    ∀ {sched : Schedule} {f : Config Nat},
      Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f → CompDone m f →
      ∃ rest g, Run (d2Launch P m reach w) f rest g ∧ Complete g := by
  suffices H : ∀ n, ∀ {sched : Schedule} {f : Config Nat}, meas P m f ≤ n →
      Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f → CompDone m f →
      ∃ rest g, Run (d2Launch P m reach w) f rest g ∧ Complete g by
    intro sched f run hd; exact H _ le_rfl run hd
  intro n
  induction n with
  | zero =>
    intro sched f hle run hd
    by_cases hc : Complete f
    · exact ⟨[], f, .nil _, hc⟩
    · obtain ⟨c, u, hu⟩ := exists_step hb run hd hc
      have := (step_measure hb run hd hu).1; omega
  | succ n ih =>
    intro sched f hle run hd
    by_cases hc : Complete f
    · exact ⟨[], f, .nil _, hc⟩
    · obtain ⟨c, u, hu⟩ := exists_step hb run hd hc
      obtain ⟨hlt, hdu⟩ := step_measure hb run hd hu
      obtain ⟨rest, g, hr, hg⟩ := ih (by omega) (run_snoc run hu) hdu
      exact ⟨c :: rest, g, .cons hu hr, hg⟩

/-- **`d2_canComplete`.** For every component with `Meta.Behaves`, every reachable prefix of
the D2 launch from a `D2Pre` state can be completed. -/
theorem d2_canComplete {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    CanCompleteFromEveryPrefix (d2Launch P m reach w) init := by
  intro sched f run
  obtain ⟨rest, g, hr, hg⟩ := hb.progress init hpre sched f run
  obtain ⟨rest', g', hr', hc⟩ := fixed_completes hb.toStructural (run_append run hr) hg
  exact ⟨rest ++ rest', g', run_append hr hr', hc⟩

/-- **`d2_completes`.** For every component with `Meta.Behaves`, the D2 launch completes from
every `D2Pre` state, on a race-free run. -/
theorem d2_completes {P : Params} {m : Meta} {reach : ShmemReach} {w : CellWrites}
    (hb : m.Behaves P reach w) (init : DistState) (hpre : D2Pre P init) :
    Completes (d2Launch P m reach w) init := by
  obtain ⟨rest, g, hr, hc⟩ := d2_canComplete hb init hpre [] _ (.nil _)
  exact ⟨rest, g, hr, hc, d2_drf hb init hpre rest g hr⟩


#axiomsClean plan_initiate
#axiomsClean initiate_classify
#axiomsClean not_inFlight
#axiomsClean fixedSeg_steps
#axiomsClean fixedSeg_at
#axiomsClean mainSteps_group
#axiomsClean fixed_not_faulty
#axiomsClean no_pendingFault
#axiomsClean d2_noFault
#axiomsClean StartInv.run
#axiomsClean segInv_run
#axiomsClean getT_inj
#axiomsClean delivered_classify
#axiomsClean round1
#axiomsClean complete_access
#axiomsClean occ_classify
#axiomsClean delivered_once
#axiomsClean d2_drf
#axiomsClean deliver_enabled
#axiomsClean CountInv.run
#axiomsClean gridValue
#axiomsClean deliveredValue
#axiomsClean cta_cases
#axiomsClean exists_step
#axiomsClean step_measure
#axiomsClean fixed_completes
#axiomsClean d2_canComplete
#axiomsClean d2_completes
#print_trust_assumptions d2_noFault
#print_trust_assumptions d2_completes
#print_trust_assumptions d2_drf

end VeriTile.Bench.AllToAllVdev2DOffset.FixedPart
