import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PlanLaunch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.OffsetLayout
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), step 2: the launch model of the repaired cw variant (answer-independent part)

An abstract event-level model of V1 (`all_to_all_v_2d_kernel`) in its repaired form: the cw
candidate (`all_to_all_vdev_2d_offset_fixed.py`: a grid barrier after the get loop, fixed
D2:292, then the writeback, fixed D2:293–295) plus `nvshmem_quiet()` after the gets (owner
decision (9) item 4, #1448 Q2 (a)). Fixed geometry: 2 ranks × 2 CTAs (`num_pid = 2`); the
number of experts `E`, the route (`rank_in_row`) and the input tables are arbitrary.

**The SIMT-region component (`Meta`).** CTA 0's metadata phase (D2:243–268: K11, the
exchange in its `simt_exec_region`, K11 again, the scan) is one component with an interface.
Whether its threads are collapsed into one agent per CTA (option (a′)) or modelled at thread
level (option (b)) is an open owner question, so nothing here depends on it:
- `Meta.cta0 r` and `Meta.cta0Last r`: CTA 0's cuts on rank `r` before its first grid
  arrival, and the segment that runs right before that arrival (the scan under (a′); under (b)
  the CTA's A14 `ctaEntry`/`ctaExit` events);
- `Meta.lanes`: programs of further agents (thread agents under (b); none under (a′)),
  consulted only for agents that are not one of the four CTAs;
- `Meta.roster`: rosters of the component's own barriers (`__syncthreads` among threads under (b));
- `Meta.pre`, `Meta.writes`: its initial-state precondition and the cells it may write.

`Meta.Sound` lists what the component must prove for `SoundLaunch`: footprint-sound segments
of its own agents, CAS-shaped groups, and for CTA 0 no barrier event and no transfer (so the
quiet count below is exact); the lanes are `PlanOk`. Either answer replaces only the component.

**The fixed part (independent of the answer).** For CTA `pid` of rank `r`, after the
component (CTA 0) or from the start (CTA 1):
1. the grid barrier D2:272–273 (A9 cooperative, lowered as the frontend does: `add 1` on
   `rendezvous (2·r)` with GPU release, wait `≥ 2` with GPU acquire; roster: the two CTAs);
2. the get loop D2:284–291 over this CTA's tasks `range(pid, nsplits, 2)` shifted by
   `rr_shift`: per task a segment that loads `out_splits`, `source_offset` and
   `local_split_offset` of the task, then `getmem_nbi_block` as an NBI get from the peer's
   `send_data` into the local `recv_data`, completing on `delivered` of this CTA;
3. `nvshmem_quiet()`: wait until all of this CTA's gets are delivered (the repair);
4. the cw grid barrier fixed D2:292 (round 2, wait `≥ 4`);
5. the writeback fixed D2:293–295 as the CTA's last segment: `source_offset[task] :=
   local_split_offset[task]` for its tasks (`copySeg`).

**Proved here.**
- `d2_sound`: for every component with `Meta.Sound`, every parameter set, `reach` and
  `CellWrites`, the launch is a `SoundLaunch` (all seven fields, M2 rosters included).
- `skip_sound`, `d2_sound_skip`: the obligations are satisfiable (the empty component `Meta.skip`,
  which is *not* D2: it has no metadata phase).
- `tasks_cover`: the two CTAs' task lists cover every task `k < nsplits` (with `v1_partition`,
  exactly once).
- `allToAllV_of_delivered`, `layout_wf`: cell-level delivery of every task's rows implies the
  signed S7 `AllToAllV (layout e)` of every expert, for every cell decoding; each layout is
  `WellFormed`.
- `postcondition_of`: delivery, writeback and frame give the `Postcondition`.

**Stated, not proved (`Headline`).** The step-4 goal: for every initial state meeting the
component's precondition, `ImplementsAll (d2Launch P m reach w) init (Postcondition P m init)`.
It needs DRF, `¬ Fault` and the final-memory argument (steps 3–4 of the plan in #1498), and the
component's data contract (its exchange and scan results visible to both CTAs before the first
grid round).

**Abstractions (to be listed in the label notes).** Token rows are single cells (`token_stride`
scaling and the int32/int64 casts are not modelled); the gets use the intended tables (`Params`,
as D3's `getTransfer` uses `p.count`), and the segments before them only declare the loads;
`out_splits`, `source_offset` and `local_split_offset` are separate regions (the source's
`out_splits_offsets + nsplits` view is not modelled); the writeback copies the cell (no dtype
conversion); `MAJOR_ALIGN ≤ 1` (`localOffSpec 1`, the flat exclusive scan). -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout
attribute [local instance] Classical.propDecidable

/-! ## 1. Geometry, parameters and cells -/

/-- CTA `pid` of rank `r` (2 ranks × 2 CTAs, one-dimensional grid). -/
def cta (r pid : Fin 2) : Agent := .cta ⟨r.val, [pid.val]⟩

/-- Decode one of the four CTAs. -/
def ctaOf : Agent → Option (Fin 2 × Fin 2)
  | .cta ⟨r, [p]⟩ => if h : r < 2 ∧ p < 2 then some (⟨r, h.1⟩, ⟨p, h.2⟩) else none
  | _ => none

@[simp] theorem ctaOf_cta (r pid : Fin 2) : ctaOf (cta r pid) = some (r, pid) := by
  simp [ctaOf, cta, r.isLt, pid.isLt]

theorem ctaOf_eq_some {a : Agent} {r pid : Fin 2} (h : ctaOf a = some (r, pid)) : a = cta r pid := by
  unfold ctaOf at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

/-- One V1 call on two ranks: experts per rank, route, and each rank's `in_splits` and
`in_offset` tables (sender, index). -/
structure Params where
  E : Nat
  rankInRow : Bool
  inSplits : Nat → Nat → Nat
  inOff : Nat → Nat → Nat

def Params.route (P : Params) : Route := ⟨2, P.E, P.rankInRow⟩

abbrev Params.nsplits (P : Params) : Nat := P.route.nsplits

/-- Receiver `d`'s `local_split_offset` for `MAJOR_ALIGN ≤ 1` (D2:260–268, flat exclusive scan
of the exchanged `out_splits`). -/
def Params.localOff (P : Params) (d : Nat) : Nat → Nat := P.route.localOffSpec 1 P.inSplits d

/-- The tasks of CTA `pid` of rank `r` (D2:284–285 and fixed D2:293–294, `num_pid = 2`). -/
def Params.tasks (P : Params) (r pid : Fin 2) : List Nat :=
  (pyRange pid.val P.nsplits 2).map fun idx => (idx + P.route.rrShift r.val) % P.nsplits

/-- The two CTAs together visit every task (and nothing else). -/
theorem tasks_cover (P : Params) (r : Fin 2) (k : Nat) :
    (k ∈ P.tasks r 0 ∨ k ∈ P.tasks r 1) ↔ k < P.nsplits := by
  rw [← P.route.mem_v1Order r.val 2 (by decide) k]
  simp [Route.v1Order, Params.tasks, List.range_succ, Params.nsplits, Params.route]

def outSplitsCell (r k : Nat) : Addr := ⟨.global r, "out_splits", k⟩
def srcOffCell (r k : Nat) : Addr := ⟨.global r, "source_offset", k⟩
def localOffCell (r k : Nat) : Addr := ⟨.global r, "local_split_offset", k⟩
def sendCell (s i : Nat) : Addr := ⟨.global s, "send_data", i⟩
def recvCell (d i : Nat) : Addr := ⟨.global d, "recv_data", i⟩

/-- Symmetric regions: the two `(2, nsplits)` split/offset tables, the send buffer the peers
read and the signal pad (K11 flags and the grid barrier). -/
def isSymm : RegionName → Bool
  | "in_splits" | "in_offset" | "out_splits" | "source_offset" | "send_data" | "signal_pad" => true
  | _ => false

/-- The grid barrier of rank `r` (A9, cooperative launch), as the frontend lowers it. -/
def gridBar (r : Fin 2) : Counter := .rendezvous (2 * r.val)

def gridRoster (r : Fin 2) : List Agent := [cta r 0, cta r 1]

/-! ## 2. The fixed part: grid barriers, gets with quiet, writeback -/

def emitE (a : Agent) (e : Event) : Emission := ⟨a, e, .noValue⟩

/-- A cut with an empty segment. -/
def ev (a : Agent) (e : Event) : Step := ⟨idleSeg a, emitE a e, []⟩

/-- One arrival at the grid barrier. -/
def gridArrive (r : Fin 2) : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩

/-- D2:291: the NBI get of task `k` by CTA `pid` of rank `d`: rows `i < out_splits[k]` from
`send_data[source_offset[k] + i]` of `peer = taskPeer k` (D2:290) to
`recv_data[local_split_offset[k] + i]`, completing on `delivered` of the CTA. -/
def getT (P : Params) (d pid : Fin 2) (k : Nat) : Transfer :=
  let rows := List.range (P.route.outSplits P.inSplits d.val k)
  ⟨rows.map (fun i => sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i)),
   rows.map (fun i => recvCell d.val (P.localOff d.val k + i)), true,
   some ⟨.delivered (cta d pid), .add, 1, .shmem .release⟩⟩

/-- D2:285–291: per task, the loads D2:286–288, then the get. -/
def getSteps (P : Params) (r pid : Fin 2) : List Step :=
  (P.tasks r pid).map fun k =>
    ⟨readOnlySeg (cta r pid) {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k},
     emitE (cta r pid) (.initiate (getT P r pid k)), []⟩

/-- `nvshmem_quiet()` after the get loop: all of this CTA's gets are delivered. -/
def quietStep (P : Params) (r pid : Fin 2) : Step :=
  ev (cta r pid) (.wait (.delivered (cta r pid)) .ge (P.tasks r pid).length (.shmem .acquire))

/-- The fixed cuts of CTA `pid` of rank `r`; `first` is the segment before its first grid
arrival. -/
def mainSteps (P : Params) (r pid : Fin 2) (first : Segment) : List Step :=
  ⟨first, emitE (cta r pid) (.bump (gridArrive r)), []⟩ ::
  ev (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ::
  (getSteps P r pid ++
   [quietStep P r pid,
    ev (cta r pid) (.bump (gridArrive r)),
    ev (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire))])

/-- Fixed D2:293–295: the writeback of this CTA's tasks, one segment. -/
noncomputable def writeback (P : Params) (r pid : Fin 2) : Segment :=
  copySeg ⟨r.val, [pid.val]⟩ {q | ∃ k ∈ P.tasks r pid, q = srcOffCell r.val k}
    (fun q => ⟨q.space, "local_split_offset", q.offset⟩)

/-! ## 3. The SIMT-region component and the launch -/

/-- The SIMT-region component (CTA 0's metadata phase, D2:243–268). -/
structure Meta where
  cta0 : Fin 2 → List Step
  cta0Last : Fin 2 → Segment
  lanes : Agent → Option Plan
  roster : Counter → Option (List Agent)
  pre : DistState → Prop
  writes : Set Addr

/-- The launch's rosters: the grid barriers, then the component's. -/
def launchRoster (m : Meta) (c : Counter) : Option (List Agent) :=
  if c = gridBar 0 then some (gridRoster 0)
  else if c = gridBar 1 then some (gridRoster 1) else m.roster c

/-- The plan of every agent: the four CTAs run the component's prefix (CTA 0) and the fixed
part; any other agent runs what the component gives it. -/
noncomputable def plan (P : Params) (m : Meta) (a : Agent) : Option Plan :=
  match ctaOf a with
  | some (r, pid) => some
      { steps := (if pid = 0 then m.cta0 r else []) ++
          mainSteps P r pid (if pid = 0 then m.cta0Last r else idleSeg (cta r pid))
        last := writeback P r pid }
  | none => m.lanes a

/-- The D2 launch model: 2 ranks × 2 CTAs, repaired cw variant plus quiet. -/
noncomputable def d2Launch (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) : Launch Nat :=
  planLaunch (plan P m) isSymm reach (launchRoster m) w

/-- What the component proves for `d2_sound`. -/
structure Meta.Sound (m : Meta) : Prop where
  cta0 : ∀ r, ∀ st ∈ m.cta0 r, st.seg.FootprintSound ∧ st.seg.agent = cta r 0 ∧
    CASGroup st.head st.tail ∧
    ∀ x ∈ st.emits, x.actor = cta r 0 ∧ isBarEv x.event = false ∧ ∀ t, x.event ≠ .initiate t
  cta0Last : ∀ r, (m.cta0Last r).FootprintSound ∧ (m.cta0Last r).agent = cta r 0
  lanes : ∀ a pl, ctaOf a = none → m.lanes a = some pl → PlanOk (launchRoster m) a pl

/-! ## 4. `SoundLaunch` -/

/-- The fixed barrier skeleton: two rounds of a two-member grid barrier. -/
theorem gridSkel_ok {R : Counter → Option (List Agent)} {a : Agent} {g : Counter} {ms : List Agent}
    {mo mo' : Mode} (hR : R g = some ms) (hnd : ms.Nodup) (hmem : a ∈ ms) (hlen : ms.length = 2) :
    BarrierOk R a [.bump ⟨g, .add, 1, mo⟩, .wait g .ge 2 mo', .bump ⟨g, .add, 1, mo⟩, .wait g .ge 4 mo'] := by
  intro k e hk c _
  match k, hk with
  | 0, hk =>
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    exact ⟨ms, mo, hR, hnd, hmem, rfl, .inl (by simp [arrivalsIn])⟩
  | 1, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?, hmem, hlen]
  | 2, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨ms, mo, hR, hnd, hmem, rfl, .inr ⟨mo', ?_⟩⟩
    simp [arrivalsIn, Event.bump?, hlen]
  | 3, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?, hmem, hlen]
  | k + 4, hk => simp at hk

theorem launchRoster_grid (m : Meta) (r : Fin 2) : launchRoster m (gridBar r) = some (gridRoster r) := by
  fin_cases r <;> simp [launchRoster, gridBar]

theorem gridRoster_nodup (r : Fin 2) : (gridRoster r).Nodup := by
  fin_cases r <;> decide

@[simp] private theorem idleSeg_agent (a : Agent) : (idleSeg a).agent = a := rfl
@[simp] private theorem readOnlySeg_agent (a : Agent) (R : Set Addr) : (readOnlySeg a R).agent = a := rfl

private theorem mainSteps_ok (P : Params) (r pid : Fin 2) {first : Segment}
    (hf : first.FootprintSound ∧ first.agent = cta r pid) :
    ∀ st ∈ mainSteps P r pid first, st.seg.FootprintSound ∧ st.seg.agent = cta r pid ∧
      (∀ x ∈ st.emits, x.actor = cta r pid) ∧ CASGroup st.head st.tail ∧
      ∀ x ∈ st.emits, ∀ t b, x.event = .initiate t → t.completion = some b → ¬ b.counter.IsBarrier := by
  intro st hst
  simp only [mainSteps, getSteps, quietStep, List.mem_cons, List.mem_append, List.mem_map,
    List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | ⟨k, -, rfl⟩ | rfl | rfl | rfl <;>
    simp [ev, emitE, Step.emits, CASGroup, idleSeg_footprintSound, readOnlySeg_footprintSound, hf,
      getT, Counter.IsBarrier]
  rintro _ _ rfl hb; simp only [Option.some.injEq] at hb; subst hb; simp

private theorem mainSteps_filter (P : Params) (r pid : Fin 2) (first : Segment) :
    (evsOf (mainSteps P r pid first)).filter isBarEv =
      [.bump (gridArrive r), .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
       .bump (gridArrive r), .wait (gridBar r) .ge 4 (.atomic .gpu .acquire)] := by
  simp [evsOf, flat, mainSteps, getSteps, quietStep, ev, emitE, Step.emits, List.filter_append,
    isBarEv, isBarC, gridArrive, gridBar, Event.bump?]

theorem plan_ok (P : Params) (m : Meta) (hm : m.Sound) :
    ∀ a pl, plan P m a = some pl → PlanOk (launchRoster m) a pl := by
  intro a pl hpl
  unfold plan at hpl
  split at hpl
  · rename_i r pid hrole
    have ha := ctaOf_eq_some hrole; subst ha
    cases hpl
    have hfirst : (if pid = 0 then m.cta0Last r else idleSeg (cta r pid)).FootprintSound ∧
        (if pid = 0 then m.cta0Last r else idleSeg (cta r pid)).agent = cta r pid := by
      split
      · rename_i h; subst h; exact hm.cta0Last r
      · exact ⟨idleSeg_footprintSound _, rfl⟩
    have hpre : ∀ st ∈ (if pid = 0 then m.cta0 r else []), st.seg.FootprintSound ∧
        st.seg.agent = cta r pid ∧ CASGroup st.head st.tail ∧
        ∀ x ∈ st.emits, x.actor = cta r pid ∧ isBarEv x.event = false ∧ ∀ t, x.event ≠ .initiate t := by
      split
      · rename_i h; subst h; exact hm.cta0 r
      · simp
    have hmain := mainSteps_ok P r pid hfirst
    refine ⟨fun st hst => ?_, ?_, ?_, fun st hst x hx t b ht hb => ?_, ?_⟩
    · rcases List.mem_append.mp hst with h | h
      · obtain ⟨h1, h2, h3, h4⟩ := hpre st h
        exact ⟨h1, h2, fun x hx => (h4 x hx).1, h3⟩
      · obtain ⟨h1, h2, h3, h4, -⟩ := hmain st h
        exact ⟨h1, h2, h3, h4⟩
    · exact copySeg_footprintSound _ _ _ fun q ⟨k, _, hq⟩ => hq ▸ ViewName.visible_global _ _ _ _
    · intro c hc; simp only [cta, Agent.cta?, Option.some.injEq] at hc; subst hc; rfl
    · rcases List.mem_append.mp hst with h | h
      · exact absurd ht (((hpre st h).2.2.2 x hx).2.2 t)
      · exact (hmain st h).2.2.2.2 x hx t b ht hb
    · apply barrierOk_of_filter
      have hnil : (evsOf (if pid = 0 then m.cta0 r else [])).filter isBarEv = [] := by
        rw [List.filter_eq_nil_iff]
        intro e he
        simp only [evsOf, flat, List.mem_map, List.mem_flatMap] at he
        obtain ⟨x, ⟨st, hst, hx⟩, rfl⟩ := he
        simp [((hpre st hst).2.2.2 x hx).2.1]
      simp only [evsOf, flat, List.flatMap_append, List.map_append, List.filter_append] at hnil ⊢
      rw [hnil, List.nil_append]
      have := mainSteps_filter P r pid (if pid = 0 then m.cta0Last r else idleSeg (cta r pid))
      simp only [evsOf, flat] at this
      rw [this]
      exact gridSkel_ok (launchRoster_grid m r) (gridRoster_nodup r)
        (by fin_cases pid <;> simp [gridRoster]) rfl
  · rename_i hrole
    exact hm.lanes a pl hrole hpl

/-- **`d2_sound`.** For every component that proves `Meta.Sound`, the D2 launch model is a
`SoundLaunch`, for every parameter set, `reach` and `CellWrites`. -/
theorem d2_sound (P : Params) (m : Meta) (hm : m.Sound) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (d2Launch P m reach w) :=
  plan_sound (plan_ok P m hm)

/-- The empty component: no metadata phase. **Not D2**; it shows that `Meta.Sound` is
satisfiable and pins the fixed part. -/
def Meta.skip : Meta where
  cta0 _ := []
  cta0Last r := idleSeg (cta r 0)
  lanes _ := none
  roster _ := none
  pre _ := True
  writes := ∅

theorem skip_sound : Meta.skip.Sound where
  cta0 _ st h := by simp [Meta.skip] at h
  cta0Last _ := ⟨idleSeg_footprintSound _, rfl⟩
  lanes _ _ _ h := by simp [Meta.skip] at h

theorem d2_sound_skip (P : Params) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (d2Launch P Meta.skip reach w) :=
  d2_sound P Meta.skip skip_sound reach w

/-! ## 5. The statement against `AllToAllV (layout e)` -/

/-- Rank `r`'s buffer `name`, one row per cell, decoded by `dec`. -/
noncomputable def view (dec : MemCell → ℝ) (σ : DistState) (name : RegionName) :
    RankTensor 2 (Nat × Unit) :=
  fun r ij => dec (σ.cell ⟨.global r.val, name, ij.1⟩)

/-- Every task's rows reached the receiver (D2:291 completed for every task). -/
def Delivered (P : Params) (init final : DistState) : Prop :=
  ∀ d : Fin 2, ∀ k < P.nsplits, ∀ i < P.route.outSplits P.inSplits d.val k,
    final.cell (recvCell d.val (P.localOff d.val k + i)) =
      init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i))

/-- Cells the call may write: the component's, every task's `source_offset` entry and every
task's receive rows. -/
def WrittenCell (P : Params) (m : Meta) (q : Addr) : Prop :=
  q ∈ m.writes ∨ ∃ d : Fin 2, ∃ k < P.nsplits,
    q = srcOffCell d.val k ∨ ∃ i < P.route.outSplits P.inSplits d.val k,
      q = recvCell d.val (P.localOff d.val k + i)

/-- The final-memory statement: exact delivery, the signed S7 `AllToAllV (layout e)` of every
expert for every decoding, the cw writeback, and the frame. -/
def Postcondition (P : Params) (m : Meta) (init : DistState) (final : Config Nat) : Prop :=
  Delivered P init final.mem ∧
  (∀ dec, ∀ e < P.E, AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)
    (view dec init "send_data") (view dec final.mem "recv_data")) ∧
  (∀ d : Fin 2, ∀ k < P.nsplits, final.mem.cell (srcOffCell d.val k) = final.mem.cell (localOffCell d.val k)) ∧
  (∀ q, ¬ WrittenCell P m q → final.mem.cell q = init.cell q)

/-- **The step-4 goal (stated, not proved).** -/
def Headline (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) : Prop :=
  ∀ init, m.pre init → ImplementsAll (d2Launch P m reach w) init (Postcondition P m init)

/-- Delivery implies the signed S7 statement of every expert, for every cell decoding. -/
theorem allToAllV_of_delivered (P : Params) {init final : DistState} (h : Delivered P init final)
    (dec : MemCell → ℝ) {e : Nat} (he : e < P.E) :
    AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)
      (view dec init "send_data") (view dec final "recv_data") := by
  intro s d i hi j
  obtain ⟨hkn, hps, hpe⟩ := P.route.recvIdx_decode s.isLt he
  have hcnt : P.route.outSplits P.inSplits d.val (P.route.recvIdx s.val e) =
      P.inSplits s.val (P.route.sendIdx d.val e) := by
    simp only [Route.outSplits, hps, hpe]
  have hsrc : P.route.srcOff P.inOff d.val (P.route.recvIdx s.val e) =
      P.inOff s.val (P.route.sendIdx d.val e) := by
    simp only [Route.srcOff, hps, hpe]
  simp only [Route.layout] at hi ⊢
  have := h d _ hkn i (by rw [hcnt]; exact hi)
  simp only [view, recvCell, sendCell, hps, hsrc] at this ⊢
  rw [this]

/-- Each expert's layout is signed-S7 `WellFormed` (flat scan). -/
theorem layout_wf (P : Params) {e : Nat} (he : e < P.E) :
    (P.route.layout P.inSplits P.inOff P.localOff e).WellFormed :=
  P.route.layout_wellFormed _ _ _ (fun _ _ => by
    simp only [Params.localOff, Route.localOffSpec, if_pos (le_refl 1)]
    exact Route.exclScan_gap _ _) he

theorem postcondition_of (P : Params) (m : Meta) {init : DistState} {final : Config Nat}
    (hd : Delivered P init final.mem)
    (hw : ∀ d : Fin 2, ∀ k < P.nsplits, final.mem.cell (srcOffCell d.val k) = final.mem.cell (localOffCell d.val k))
    (hf : ∀ q, ¬ WrittenCell P m q → final.mem.cell q = init.cell q) :
    Postcondition P m init final :=
  ⟨hd, fun dec _ he => allToAllV_of_delivered P hd dec he, hw, hf⟩

#axiomsClean ctaOf_eq_some
#axiomsClean tasks_cover
#axiomsClean gridSkel_ok
#axiomsClean plan_ok
#axiomsClean d2_sound
#axiomsClean skip_sound
#axiomsClean d2_sound_skip
#axiomsClean allToAllV_of_delivered
#axiomsClean layout_wf
#axiomsClean postcondition_of
#print_trust_assumptions d2_sound
#print_trust_assumptions allToAllV_of_delivered

end VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
