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
- `Meta.roster`: rosters of the component's own barriers (`__syncthreads` among threads under
  (b), the whole-CTA `phase (cta r 0) 0` barrier).

The component chooses neither the precondition nor the cells it may write: both are fixed D2
data (`D2Pre`, `MetaCell`).

`Meta.Sound` lists what the component must prove for `SoundLaunch`: footprint-sound segments
of its own agents and CAS-shaped groups; for CTA 0 no transfer and barrier discipline
(`BarrierOk`) over its whole prefix, so its own barriers (whole-CTA `__syncthreads()`, the A14
separators) are allowed; the lanes are `PlanOk`. No component event touches a grid counter or
writes a `delivered` counter (`FixedFree`), so the quiet count below is exact. Either answer
replaces only the component.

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
  `CellWrites`, the launch is a `SoundLaunch` (all seven fields, M2 rosters included); CTA 0's
  barrier discipline composes with the grid skeleton by `barrierOk_append` (per-counter split).
- `quiet_pinned`: each CTA's plan has a quiet whose threshold equals the number of earlier
  initiations completing on its `delivered` counter, none after it, no direct bump of that
  counter, and the cw arrival right after it. `getT_pairs`: each get moves exactly the cell
  pairs `Delivered` names.
- `skip_sound`, `d2_sound_skip`: the obligations are satisfiable (the empty component `Meta.skip`,
  which is *not* D2: it has no metadata phase).
- `tasks_cover`: the two CTAs' task lists cover every task `k < nsplits` (with `v1_partition`,
  exactly once).
- `allToAllV_of_delivered`, `layout_wf`: cell-level delivery of every task's rows implies the
  signed S7 `AllToAllV (layout e)` of every expert, for every cell decoding; each layout is
  `WellFormed`.
- `postcondition_of`: delivery, writeback and frame give the `Postcondition`.

**Stated, not proved (`Headline`).** The step-3/4 goal: for every initial state meeting the
fixed precondition `D2Pre`: `ImplementsAll (d2Launch P m reach w) init (Postcondition P init)`,
`Completes`, `CanCompleteFromEveryPrefix`, and the component's `DataContract` (every component
write of a global cell of rank `r` happens before CTA 0's first grid arrival on `r`, and the
tables hold the `Params` values then). The `Postcondition` states the outputs: `out_splits`,
and `source_offset[k] = local_split_offset[k] = localOff k` after the writeback, as natural
numbers (`ReadsNat`). It needs DRF, `¬ Fault`, completion and the final-memory argument (steps
3–4 of the plan in #1498).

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

/-- An event that leaves the fixed part's counters alone: it touches no grid-barrier counter
and writes no CTA's `delivered` counter, neither directly nor through a transfer's completion.
So the quiet's count is exact. -/
def FixedFree (e : Event) : Prop :=
  (∀ r, ¬ Touches e (gridBar r)) ∧
  (∀ b, e.bump? = some b → ∀ r pid, b.counter ≠ .delivered (cta r pid)) ∧
  (∀ t b, e = .initiate t → t.completion = some b → ∀ r pid, b.counter ≠ .delivered (cta r pid))

/-- What the component proves for `d2_sound`. CTA 0's own steps may use barriers of their own
(whole-CTA `__syncthreads()` on `phase (cta r 0) 0`, the A14 separators), with barrier
discipline over CTA 0's whole prefix; they touch no grid counter, write no `delivered` counter
and start no transfer. -/
structure Meta.Sound (m : Meta) : Prop where
  cta0 : ∀ r, ∀ st ∈ m.cta0 r, st.seg.FootprintSound ∧ st.seg.agent = cta r 0 ∧
    CASGroup st.head st.tail ∧
    ∀ x ∈ st.emits, x.actor = cta r 0 ∧ FixedFree x.event ∧ ∀ t, x.event ≠ .initiate t
  cta0Barriers : ∀ r, BarrierOk (launchRoster m) (cta r 0) (evsOf (m.cta0 r))
  cta0Last : ∀ r, (m.cta0Last r).FootprintSound ∧ (m.cta0Last r).agent = cta r 0
  lanes : ∀ a pl, ctaOf a = none → m.lanes a = some pl → PlanOk (launchRoster m) a pl ∧
    ∀ st ∈ pl.steps, ∀ x ∈ st.emits, FixedFree x.event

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

theorem evsOf_append (xs ys : List Step) : evsOf (xs ++ ys) = evsOf xs ++ evsOf ys := by
  simp [evsOf, flat]

theorem mem_evsOf {steps : List Step} {e : Event} (he : e ∈ evsOf steps) :
    ∃ st ∈ steps, ∃ x ∈ st.emits, x.event = e := by
  simp only [evsOf, flat, List.mem_map, List.mem_flatMap] at he
  obtain ⟨x, ⟨st, hst, hx⟩, rfl⟩ := he
  exact ⟨st, hst, x, hx, rfl⟩

private theorem mainSteps_barrierOk (P : Params) (m : Meta) (r pid : Fin 2) (first : Segment) :
    BarrierOk (launchRoster m) (cta r pid) (evsOf (mainSteps P r pid first)) := by
  apply barrierOk_of_filter
  rw [mainSteps_filter]
  exact gridSkel_ok (launchRoster_grid m r) (gridRoster_nodup r)
    (by fin_cases pid <;> simp [gridRoster]) rfl

/-- The fixed part touches only its own rank's grid counter. -/
private theorem touches_main (P : Params) (r pid : Fin 2) (first : Segment) :
    ∀ e ∈ evsOf (mainSteps P r pid first), ∀ c, c.IsBarrier → Touches e c → c = gridBar r := by
  intro e he c hc ht
  have hf : e ∈ (evsOf (mainSteps P r pid first)).filter isBarEv :=
    List.mem_filter.mpr ⟨he, isBarEv_of_touches hc ht⟩
  rw [mainSteps_filter] at hf
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
  rcases hf with rfl | rfl | rfl | rfl <;>
    simp [Touches, Event.bump?, gridArrive] at ht <;> first | exact ht.symm | exact ht.1.symm

/-- Steps whose events are `FixedFree` never arrive at a grid counter. -/
private theorem arrivals_grid_zero {steps : List Step} {r : Fin 2}
    (h : ∀ x : Step × Emission, x.1 ∈ steps ∧ x.2 ∈ x.1.emits → FixedFree x.2.event) :
    arrivalsIn (evsOf steps) (gridBar r) = 0 := by
  unfold arrivalsIn
  rw [List.countP_eq_zero]
  intro e he hb
  obtain ⟨st, hst, x, hx, rfl⟩ := mem_evsOf he
  exact (h (st, x) ⟨hst, hx⟩).1 r (.inl (of_decide_eq_true hb))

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
        ∀ x ∈ st.emits, x.actor = cta r pid ∧ FixedFree x.event ∧ ∀ t, x.event ≠ .initiate t := by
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
    · rw [evsOf_append]
      refine barrierOk_append ?_ (mainSteps_barrierOk P m r pid _) fun e he c hc ht => ?_
      · split
        · rename_i h; subst h; exact hm.cta0Barriers r
        · intro k e hk; simp [evsOf, flat] at hk
      · rw [touches_main P r pid _ e he c hc ht]
        exact arrivals_grid_zero (fun x hx => ((hpre x.1 hx.1).2.2.2 x.2 hx.2).2.1)
  · rename_i hrole
    exact (hm.lanes a pl hrole hpl).1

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

theorem skip_sound : Meta.skip.Sound where
  cta0 _ st h := by simp [Meta.skip] at h
  cta0Barriers _ := by intro k e hk; simp [Meta.skip, evsOf, flat] at hk
  cta0Last _ := ⟨idleSeg_footprintSound _, rfl⟩
  lanes _ _ _ h := by simp [Meta.skip] at h

theorem d2_sound_skip (P : Params) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (d2Launch P Meta.skip reach w) :=
  d2_sound P Meta.skip skip_sound reach w

/-! ## 5. The quiet and the gets are pinned -/

/-- An initiation whose completion bumps `delivered a`. -/
def completesOn (a : Agent) : Event → Bool
  | .initiate t => decide (t.completion.map Bump.counter = some (.delivered a))
  | _ => false

/-- **The quiet is pinned.** For every component with `Meta.Sound`, CTA `(r, pid)`'s plan has a
quiet on `delivered (cta r pid)` whose threshold is exactly the number of earlier initiations
completing on that counter; no initiation after it completes there, no event of the plan bumps
the counter directly, and the next event is the cw grid arrival. -/
theorem quiet_pinned (P : Params) (m : Meta) (hm : m.Sound) (r pid : Fin 2) :
    ∃ pl, plan P m (cta r pid) = some pl ∧ ∃ pre post n,
      evsOf pl.steps = pre ++ .wait (.delivered (cta r pid)) .ge n (.shmem .acquire) :: post ∧
      pre.countP (completesOn (cta r pid)) = n ∧ post.countP (completesOn (cta r pid)) = 0 ∧
      post.head? = some (.bump (gridArrive r)) ∧
      ∀ e ∈ evsOf pl.steps, ∀ b, e.bump? = some b → b.counter ≠ .delivered (cta r pid) := by
  have hpre : ∀ e ∈ evsOf (if pid = 0 then m.cta0 r else []),
      FixedFree e ∧ ∀ t, e ≠ .initiate t := by
    intro e he
    obtain ⟨st, hst, x, hx, rfl⟩ := mem_evsOf he
    split at hst
    · rename_i h; subst h; exact ⟨((hm.cta0 r st hst).2.2.2 x hx).2.1, ((hm.cta0 r st hst).2.2.2 x hx).2.2⟩
    · simp at hst
  unfold plan; simp only [ctaOf_cta]
  refine ⟨_, rfl, evsOf (if pid = 0 then m.cta0 r else []) ++
    ([.bump (gridArrive r), .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)] ++
      (P.tasks r pid).map fun k => .initiate (getT P r pid k)),
    [.bump (gridArrive r), .wait (gridBar r) .ge 4 (.atomic .gpu .acquire)], (P.tasks r pid).length,
    ?_, ?_, ?_, rfl, ?_⟩
  · simp [evsOf, flat, mainSteps, getSteps, quietStep, ev, emitE, Step.emits]
    generalize P.tasks r pid = ts
    induction ts <;> simp_all [Step.emits]
  · have h0 : (evsOf (if pid = 0 then m.cta0 r else [])).countP (completesOn (cta r pid)) = 0 := by
      rw [List.countP_eq_zero]
      intro e he
      have hni := (hpre e he).2
      cases e with
      | initiate t => exact absurd rfl (hni t)
      | _ => simp [completesOn]
    rw [List.countP_append, h0, Nat.zero_add]
    simp [completesOn, getT, gridArrive]
  · simp [completesOn]
  · rw [evsOf_append]
    intro e he b hb
    rcases List.mem_append.mp he with he | he
    · exact (hpre e he).1.2.1 b hb r pid
    · simp [evsOf, flat, mainSteps, getSteps, quietStep, ev, emitE, Step.emits] at he
      rcases he with rfl | rfl | ⟨k, -, rfl⟩ | rfl | rfl | rfl <;>
        simp [Event.bump?, gridArrive, gridBar] at hb <;> subst hb <;> simp

/-- **The gets are pinned.** Task `k`'s get moves exactly the cell pairs that `Delivered`
below names: row `i < out_splits[k]` from the peer's `send_data[source_offset[k] + i]` to
`recv_data[local_split_offset[k] + i]`. -/
theorem getT_pairs (P : Params) (d pid : Fin 2) (k : Nat) :
    (getT P d pid k).src.zip (getT P d pid k).dst =
      (List.range (P.route.outSplits P.inSplits d.val k)).map fun i =>
        (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i),
         recvCell d.val (P.localOff d.val k + i)) := by
  simp only [getT, List.zip_map']

/-! ## 6. The statement against `AllToAllV (layout e)` -/

/-- Rank `r`'s buffer `name`, one row per cell, decoded by `dec`. -/
noncomputable def view (dec : MemCell → ℝ) (σ : DistState) (name : RegionName) :
    RankTensor 2 (Nat × Unit) :=
  fun r ij => dec (σ.cell ⟨.global r.val, name, ij.1⟩)

/-- Every task's rows reached the receiver (D2:291 completed for every task). -/
def Delivered (P : Params) (init final : DistState) : Prop :=
  ∀ d : Fin 2, ∀ k < P.nsplits, ∀ i < P.route.outSplits P.inSplits d.val k,
    final.cell (recvCell d.val (P.localOff d.val k + i)) =
      init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i))

/-- Cell `q` reads as the natural number `v` (the stated encoding of the index tables). -/
def ReadsNat (σ : DistState) (q : Addr) (v : Nat) : Prop := (σ.cell q).readAs .nat = some v

/-- The fixed D2 precondition (independent of the component): both ranks' `in_splits` and
`in_offset` tables hold `Params` (the `has_input_off = true` form; without it the kernel
derives the offsets itself, which this statement does not cover), the signal pad is zero
(K11's flags) and CTA 0's A14 handoff words (`RegionHandoff.perCta`) are zero. -/
def D2Pre (P : Params) (init : DistState) : Prop :=
  (∀ s : Fin 2, ∀ j, ReadsNat init ⟨.global s.val, "in_splits", j⟩ (P.inSplits s.val j) ∧
    ReadsNat init ⟨.global s.val, "in_offset", j⟩ (P.inOff s.val j)) ∧
  (∀ s : Fin 2, ∀ j, ReadsNat init ⟨.global s.val, "signal_pad", j⟩ 0) ∧
  (∀ r : Fin 2, ∀ j, ReadsNat init ⟨.shared ⟨r.val, [0]⟩, "simt_region_handoff", j⟩ 0)

/-- The cells the component may write (fixed, not chosen by the component): the metadata
regions of either rank (`out_splits`, `source_offset`, `local_split_offset`, `signal_pad`,
`partial_sum`) and the non-global memory of either CTA 0. -/
def MetaCell (q : Addr) : Prop :=
  (∃ s < 2, q.space = .global s ∧
    q.region ∈ (["out_splits", "source_offset", "local_split_offset", "signal_pad", "partial_sum"] :
      List RegionName)) ∨
  ∃ r : Fin 2, q.space = .shared ⟨r.val, [0]⟩ ∨ q.space = .fragment ⟨r.val, [0]⟩ ∨
    (∃ t, q.space = .local ⟨r.val, [0]⟩ t) ∨ q.space = .barrier ⟨r.val, [0]⟩ ∨
    q.space = .tmem ⟨r.val, [0]⟩

/-- Cells the call may write: the component's (`MetaCell`) and every task's receive rows. -/
def WrittenCell (P : Params) (q : Addr) : Prop :=
  MetaCell q ∨ ∃ d : Fin 2, ∃ k < P.nsplits, ∃ i < P.route.outSplits P.inSplits d.val k,
    q = recvCell d.val (P.localOff d.val k + i)

/-- Rank `r`'s index tables hold the `Params` values: `out_splits` and `source_offset` as the
exchange produces them (Headline 1 of the bridge) and `local_split_offset` as the scan
produces it (`MAJOR_ALIGN ≤ 1`). -/
def TablesOk (P : Params) (σ : DistState) (r : Fin 2) : Prop :=
  ∀ k < P.nsplits, ReadsNat σ (outSplitsCell r.val k) (P.route.outSplits P.inSplits r.val k) ∧
    ReadsNat σ (srcOffCell r.val k) (P.route.srcOff P.inOff r.val k) ∧
    ReadsNat σ (localOffCell r.val k) (P.localOff r.val k)

/-- The final-memory statement: exact delivery, the signed S7 `AllToAllV (layout e)` of every
expert for every decoding, the outputs (`out_splits` from the exchange, and after the cw
writeback `source_offset[k] = local_split_offset[k] = localOff k`), and the frame. -/
def Postcondition (P : Params) (init : DistState) (final : Config Nat) : Prop :=
  Delivered P init final.mem ∧
  (∀ dec, ∀ e < P.E, AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)
    (view dec init "send_data") (view dec final.mem "recv_data")) ∧
  (∀ d : Fin 2, ∀ k < P.nsplits,
    ReadsNat final.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k) ∧
    ReadsNat final.mem (srcOffCell d.val k) (P.localOff d.val k) ∧
    ReadsNat final.mem (localOffCell d.val k) (P.localOff d.val k)) ∧
  (∀ q, ¬ WrittenCell P q → final.mem.cell q = init.cell q)

/-- Position `j` of `h` is CTA 0's first grid arrival on rank `r`. -/
def FirstArrival (h : History) (r : Fin 2) (j : Nat) : Prop :=
  (h[j]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) ∧
  ∀ i < j, (h[i]? >>= Occurrence.event?) ≠ some (cta r 0, .bump (gridArrive r))

/-- Occurrence `o` writes cell `q`: a segment's write set, or a store/update access of its event. -/
def OccWrites (o : Occurrence) (q : Addr) : Prop :=
  (∃ a rs ws, o = .segment a rs ws ∧ q ∈ ws) ∨
  ∃ x k mo, o.event? = some x ∧ (k, q, mo) ∈ x.2.accesses ∧ k ≠ .load

/-- Position `i` of `h` is a component write of `q`: by an agent other than the four CTAs (the
lanes), or by CTA 0 of some rank before its first grid arrival. -/
def ComponentWrite (h : History) (i : Nat) (q : Addr) : Prop :=
  ∃ o, h[i]? = some o ∧ OccWrites o q ∧
    (ctaOf o.owner = none ∨ ∃ r : Fin 2, o.owner = cta r 0 ∧ ∀ j ≤ i, ¬ FirstArrival h r j)

/-- **The step-3a data contract** (a conjunct of the goal). In every run, every component write
of a global cell of rank `r` happens before (for that cell) CTA 0's first grid arrival on rank
`r`, and when that arrival fires, rank `r`'s tables hold the `Params` values. -/
def DataContract (l : Launch Nat) (P : Params) (init : DistState) : Prop :=
  ∀ sched f, Run l (l.initial init) sched f → ∀ r : Fin 2, ∀ j, FirstArrival f.history r j →
    (∀ i q, q.space = .global r.val → ComponentWrite f.history i q → HB l f.history q i j) ∧
    (f.history.length = j + 1 → TablesOk P f.mem r)

/-- **The step-4 goal (stated, not proved).** For every initial state meeting the fixed D2
precondition: `ImplementsAll` against the `Postcondition`, completion (`Completes` and
`CanCompleteFromEveryPrefix`) and the component's data contract. -/
def Headline (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) : Prop :=
  ∀ init, D2Pre P init →
    ImplementsAll (d2Launch P m reach w) init (Postcondition P init) ∧
    Completes (d2Launch P m reach w) init ∧
    CanCompleteFromEveryPrefix (d2Launch P m reach w) init ∧
    DataContract (d2Launch P m reach w) P init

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

theorem postcondition_of (P : Params) {init : DistState} {final : Config Nat}
    (hd : Delivered P init final.mem)
    (hw : ∀ d : Fin 2, ∀ k < P.nsplits,
      ReadsNat final.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k) ∧
      ReadsNat final.mem (srcOffCell d.val k) (P.localOff d.val k) ∧
      ReadsNat final.mem (localOffCell d.val k) (P.localOff d.val k))
    (hf : ∀ q, ¬ WrittenCell P q → final.mem.cell q = init.cell q) :
    Postcondition P init final :=
  ⟨hd, fun dec _ he => allToAllV_of_delivered P hd dec he, hw, hf⟩

#axiomsClean ctaOf_eq_some
#axiomsClean tasks_cover
#axiomsClean gridSkel_ok
#axiomsClean plan_ok
#axiomsClean d2_sound
#axiomsClean skip_sound
#axiomsClean d2_sound_skip
#axiomsClean quiet_pinned
#axiomsClean getT_pairs
#axiomsClean allToAllV_of_delivered
#axiomsClean layout_wf
#axiomsClean postcondition_of
#print_trust_assumptions d2_sound
#print_trust_assumptions allToAllV_of_delivered

end VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
