import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.LaunchModel

/-! # D2 (#1812). The repaired V1 model with a symbolic rank count.

The two CTAs per rank and the two rounds of the grid barrier are unchanged.
The input offset tables are supplied and the scan is flat (MAJOR_ALIGN ≤ 1).
The launch uses the model-only quiet. The row addresses, plan machinery and
layout theorems are shared with the two-rank model. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout
attribute [local instance] Classical.propDecidable

variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel
  (outSplitsCell srcOffCell localOffCell sendCell recvCell isSymm emitE ev gridSkel_ok
   evsOf_append mem_evsOf completesOn ReadsNat OccWrites)

/-- CTA `pid` of rank `r` (W ranks × 2 CTAs, one-dimensional grid). -/
def cta (r : Fin W) (pid : Fin 2) : Agent := .cta ⟨r.val, [pid.val]⟩

/-- Decode one of the launch CTAs. -/
def ctaOf (W : Nat) : Agent → Option (Fin W × Fin 2)
  | .cta ⟨r, [p]⟩ => if h : r < W ∧ p < 2 then some (⟨r, h.1⟩, ⟨p, h.2⟩) else none
  | _ => none

@[simp] theorem ctaOf_cta (r : Fin W) (pid : Fin 2) : ctaOf W (cta r pid) = some (r, pid) := by
  simp [ctaOf, cta, r.isLt, pid.isLt]

theorem ctaOf_eq_some {a : Agent} {r : Fin W} {pid : Fin 2} (h : ctaOf W a = some (r, pid)) : a = cta r pid := by
  unfold ctaOf at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

/-- One V1 call on W ranks: experts per rank, route, and each rank's `in_splits` and
`in_offset` tables (sender, index). -/
structure Params (W : Nat) where
  E : Nat
  rankInRow : Bool
  inSplits : Nat → Nat → Nat
  inOff : Nat → Nat → Nat

def Params.route (P : Params W) : Route := ⟨W, P.E, P.rankInRow⟩

abbrev Params.nsplits (P : Params W) : Nat := P.route.nsplits

/-- Receiver `d`'s `local_split_offset` for `MAJOR_ALIGN ≤ 1` (D2:260–268, flat exclusive scan
of the exchanged `out_splits`). -/
def Params.localOff (P : Params W) (d : Nat) : Nat → Nat := P.route.localOffSpec 1 P.inSplits d

/-- The tasks of CTA `pid` of rank `r` (D2:284–285 and fixed D2:293–294, `num_pid = 2`). -/
def Params.tasks (P : Params W) (r : Fin W) (pid : Fin 2) : List Nat :=
  (pyRange pid.val P.nsplits 2).map fun idx => (idx + P.route.rrShift r.val) % P.nsplits

/-- The two CTAs together visit every task (and nothing else). -/
theorem tasks_cover (P : Params W) (r : Fin W) (k : Nat) :
    (k ∈ P.tasks r 0 ∨ k ∈ P.tasks r 1) ↔ k < P.nsplits := by
  rw [← P.route.mem_v1Order r.val 2 (by decide) k]
  simp [Route.v1Order, Params.tasks, List.range_succ, Params.nsplits, Params.route]

/-- The grid barrier of rank `r` (A9, cooperative launch), as the frontend lowers it. -/
def gridBar (r : Fin W) : Counter := .rendezvous (2 * r.val)

def gridRoster (r : Fin W) : List Agent := [cta r 0, cta r 1]

/-! ## 2. The fixed part: grid barriers, gets with quiet, writeback -/

/-- One arrival at the grid barrier. -/
def gridArrive (r : Fin W) : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩

/-- D2:291: the NBI get of task `k` by CTA `pid` of rank `d`: rows `i < out_splits[k]` from
`send_data[source_offset[k] + i]` of `peer = taskPeer k` (D2:290) to
`recv_data[local_split_offset[k] + i]`, completing on `delivered` of the CTA. -/
def getT (P : Params W) (d : Fin W) (pid : Fin 2) (k : Nat) : Transfer :=
  let rows := List.range (P.route.outSplits P.inSplits d.val k)
  ⟨rows.map (fun i => sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i)),
   rows.map (fun i => recvCell d.val (P.localOff d.val k + i)), true,
   some ⟨.delivered (cta d pid), .add, 1, .shmem .release⟩⟩

/-- D2:285–291: per task, the loads D2:286–288, then the get. -/
def getSteps (P : Params W) (r : Fin W) (pid : Fin 2) : List Step :=
  (P.tasks r pid).map fun k =>
    ⟨readOnlySeg (cta r pid) {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k},
     emitE (cta r pid) (.initiate (getT P r pid k)), []⟩

/-- `nvshmem_quiet()` after the get loop: all of this CTA's gets are delivered. -/
def quietStep (P : Params W) (r : Fin W) (pid : Fin 2) : Step :=
  ev (cta r pid) (.wait (.delivered (cta r pid)) .ge (P.tasks r pid).length (.shmem .acquire))

/-- The fixed cuts of CTA `pid` of rank `r`; `first` is the segment before its first grid
arrival. -/
def mainSteps (P : Params W) (r : Fin W) (pid : Fin 2) (first : Segment) : List Step :=
  ⟨first, emitE (cta r pid) (.bump (gridArrive r)), []⟩ ::
  ev (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ::
  (getSteps P r pid ++
   [quietStep P r pid,
    ev (cta r pid) (.bump (gridArrive r)),
    ev (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire))])

/-- Fixed D2:293–295: the writeback of this CTA's tasks, one segment. -/
noncomputable def writeback (P : Params W) (r : Fin W) (pid : Fin 2) : Segment :=
  copySeg ⟨r.val, [pid.val]⟩ {q | ∃ k ∈ P.tasks r pid, q = srcOffCell r.val k}
    (fun q => ⟨q.space, "local_split_offset", q.offset⟩)

/-! ## 3. The SIMT-region component and the launch -/

/-- The SIMT-region component (CTA 0's metadata phase, D2:243–268). -/
structure Meta (W : Nat) where
  cta0 : Fin W → List Step
  cta0Last : Fin W → Segment
  lanes : Agent → Option Plan
  roster : Counter → Option (List Agent)

/-- The launch's rosters: the grid barriers, then the component's. -/
def launchRoster (m : Meta W) (c : Counter) : Option (List Agent) :=
  match c with
  | .rendezvous k =>
    if h : k % 2 = 0 ∧ k / 2 < W then some (gridRoster ⟨k / 2, h.2⟩) else m.roster c
  | _ => m.roster c

/-- The plan of every agent: the launch CTAs run the component's prefix (CTA 0) and the fixed
part; any other agent runs what the component gives it. -/
noncomputable def plan (P : Params W) (m : Meta W) (a : Agent) : Option Plan :=
  match ctaOf W a with
  | some (r, pid) => some
      { steps := (if pid = 0 then m.cta0 r else []) ++
          mainSteps P r pid (if pid = 0 then m.cta0Last r else idleSeg (cta r pid))
        last := writeback P r pid }
  | none => m.lanes a

/-- The D2 launch model: W ranks × 2 CTAs, repaired cw variant plus quiet. -/
noncomputable def d2Launch (P : Params W) (m : Meta W) (reach : ShmemReach) (w : CellWrites) : Launch Nat :=
  planLaunch (plan P m) isSymm reach (launchRoster m) w

/-- An event that leaves the fixed part's counters alone: it touches no grid-barrier counter
and writes no CTA's `delivered` counter, neither directly nor through a transfer's completion.
So the quiet's count is exact. -/
def FixedFree (W : Nat) (e : Event) : Prop :=
  (∀ r : Fin W, ¬ Touches e (gridBar r)) ∧
  (∀ b, e.bump? = some b → ∀ (r : Fin W) pid, b.counter ≠ .delivered (cta r pid)) ∧
  (∀ t b, e = .initiate t → t.completion = some b → ∀ (r : Fin W) pid, b.counter ≠ .delivered (cta r pid))

/-- What the component proves for `d2_sound`. CTA 0's own steps may use barriers of their own
(whole-CTA `__syncthreads()` on `phase (cta r 0) 0`, the A14 separators), with barrier
discipline over CTA 0's whole prefix; they touch no grid counter, write no `delivered` counter
and start no transfer. -/
structure Meta.Sound (m : Meta W) : Prop where
  cta0 : ∀ r, ∀ st ∈ m.cta0 r, st.seg.FootprintSound ∧ st.seg.agent = cta r 0 ∧
    CASGroup st.head st.tail ∧
    ∀ x ∈ st.emits, x.actor = cta r 0 ∧ FixedFree W x.event ∧ ∀ t, x.event ≠ .initiate t
  cta0Barriers : ∀ r, BarrierOk (launchRoster m) (cta r 0) (evsOf (m.cta0 r))
  cta0Last : ∀ r, (m.cta0Last r).FootprintSound ∧ (m.cta0Last r).agent = cta r 0
  lanes : ∀ a pl, ctaOf W a = none → m.lanes a = some pl → PlanOk (launchRoster m) a pl ∧
    ∀ st ∈ pl.steps, ∀ x ∈ st.emits, FixedFree W x.event

/-! ## 4. `SoundLaunch` -/

theorem launchRoster_grid (m : Meta W) (r : Fin W) : launchRoster m (gridBar r) = some (gridRoster r) := by
  simp [launchRoster, gridBar, r.isLt, Nat.mul_comm]

theorem gridRoster_nodup (r : Fin W) : (gridRoster r).Nodup := by
  simp [gridRoster, cta]

@[simp] private theorem idleSeg_agent (a : Agent) : (idleSeg a).agent = a := rfl
@[simp] private theorem readOnlySeg_agent (a : Agent) (R : Set Addr) : (readOnlySeg a R).agent = a := rfl

private theorem mainSteps_ok (P : Params W) (r : Fin W) (pid : Fin 2) {first : Segment}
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

private theorem mainSteps_filter (P : Params W) (r : Fin W) (pid : Fin 2) (first : Segment) :
    (evsOf (mainSteps P r pid first)).filter isBarEv =
      [.bump (gridArrive r), .wait (gridBar r) .ge 2 (.atomic .gpu .acquire),
       .bump (gridArrive r), .wait (gridBar r) .ge 4 (.atomic .gpu .acquire)] := by
  simp [evsOf, flat, mainSteps, getSteps, quietStep, ev, emitE, Step.emits, List.filter_append,
    isBarEv, isBarC, gridArrive, gridBar, Event.bump?]

private theorem mainSteps_barrierOk (P : Params W) (m : Meta W) (r : Fin W) (pid : Fin 2) (first : Segment) :
    BarrierOk (launchRoster m) (cta r pid) (evsOf (mainSteps P r pid first)) := by
  apply barrierOk_of_filter
  rw [mainSteps_filter]
  exact gridSkel_ok (launchRoster_grid m r) (gridRoster_nodup r)
    (by fin_cases pid <;> simp [gridRoster]) rfl

/-- The fixed part touches only its own rank's grid counter. -/
private theorem touches_main (P : Params W) (r : Fin W) (pid : Fin 2) (first : Segment) :
    ∀ e ∈ evsOf (mainSteps P r pid first), ∀ c, c.IsBarrier → Touches e c → c = gridBar r := by
  intro e he c hc ht
  have hf : e ∈ (evsOf (mainSteps P r pid first)).filter isBarEv :=
    List.mem_filter.mpr ⟨he, isBarEv_of_touches hc ht⟩
  rw [mainSteps_filter] at hf
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
  rcases hf with rfl | rfl | rfl | rfl <;>
    simp [Touches, Event.bump?, gridArrive] at ht <;> exact ht.symm

/-- Steps whose events are `FixedFree` never arrive at a grid counter. -/
private theorem arrivals_grid_zero {steps : List Step} {r : Fin W}
    (h : ∀ x : Step × Emission, x.1 ∈ steps ∧ x.2 ∈ x.1.emits → FixedFree W x.2.event) :
    arrivalsIn (evsOf steps) (gridBar r) = 0 := by
  unfold arrivalsIn
  rw [List.countP_eq_zero]
  intro e he hb
  obtain ⟨st, hst, x, hx, rfl⟩ := mem_evsOf he
  exact (h (st, x) ⟨hst, hx⟩).1 r (.inl (of_decide_eq_true hb))

theorem plan_ok (P : Params W) (m : Meta W) (hm : m.Sound) :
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
        ∀ x ∈ st.emits, x.actor = cta r pid ∧ FixedFree W x.event ∧ ∀ t, x.event ≠ .initiate t := by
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
theorem d2_sound (P : Params W) (m : Meta W) (hm : m.Sound) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (d2Launch P m reach w) :=
  plan_sound (plan_ok P m hm)

/-- **The quiet is pinned.** For every component with `Meta.Sound`, CTA `(r, pid)`'s plan has a
quiet on `delivered (cta r pid)` whose threshold is exactly the number of earlier initiations
completing on that counter; no initiation after it completes there, no event of the plan bumps
the counter directly, and the next event is the cw grid arrival. -/
theorem quiet_pinned (P : Params W) (m : Meta W) (hm : m.Sound) (r : Fin W) (pid : Fin 2) :
    ∃ pl, plan P m (cta r pid) = some pl ∧ ∃ pre post n,
      evsOf pl.steps = pre ++ .wait (.delivered (cta r pid)) .ge n (.shmem .acquire) :: post ∧
      pre.countP (completesOn (cta r pid)) = n ∧ post.countP (completesOn (cta r pid)) = 0 ∧
      post.head? = some (.bump (gridArrive r)) ∧
      ∀ e ∈ evsOf pl.steps, ∀ b, e.bump? = some b → b.counter ≠ .delivered (cta r pid) := by
  have hpre : ∀ e ∈ evsOf (if pid = 0 then m.cta0 r else []),
      FixedFree W e ∧ ∀ t, e ≠ .initiate t := by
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
theorem getT_pairs (P : Params W) (d : Fin W) (pid : Fin 2) (k : Nat) :
    (getT P d pid k).src.zip (getT P d pid k).dst =
      (List.range (P.route.outSplits P.inSplits d.val k)).map fun i =>
        (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i),
         recvCell d.val (P.localOff d.val k + i)) := by
  simp only [getT, List.zip_map']

/-! ## 6. The statement against `AllToAllV (layout e)` -/

/-- Rank `r`'s buffer `name`, one row per cell, decoded by `dec`. -/
noncomputable def view (W : Nat) (dec : MemCell → ℝ) (σ : DistState) (name : RegionName) :
    RankTensor W (Nat × Unit) :=
  fun r ij => dec (σ.cell ⟨.global r.val, name, ij.1⟩)

/-- Every task's rows reached the receiver (D2:291 completed for every task). -/
def Delivered (P : Params W) (init final : DistState) : Prop :=
  ∀ d : Fin W, ∀ k < P.nsplits, ∀ i < P.route.outSplits P.inSplits d.val k,
    final.cell (recvCell d.val (P.localOff d.val k + i)) =
      init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i))

/-- The fixed D2 precondition (independent of the component): all ranks' `in_splits` and
`in_offset` tables hold `Params` (the `has_input_off = true` form; without it the kernel
derives the offsets itself, which this statement does not cover), the signal pad is zero
(K11's flags) and CTA 0's A14 handoff words (`RegionHandoff.perCta`) are zero. -/
def D2Pre (P : Params W) (init : DistState) : Prop :=
  (∀ s : Fin W, ∀ j, ReadsNat init ⟨.global s.val, "in_splits", j⟩ (P.inSplits s.val j) ∧
    ReadsNat init ⟨.global s.val, "in_offset", j⟩ (P.inOff s.val j)) ∧
  (∀ s : Fin W, ∀ j, ReadsNat init ⟨.global s.val, "signal_pad", j⟩ 0) ∧
  (∀ r : Fin W, ∀ j, ReadsNat init ⟨.shared ⟨r.val, [0]⟩, "simt_region_handoff", j⟩ 0)

/-- The cells the component may write (fixed, not chosen by the component): the metadata
regions of any rank (`out_splits`, `source_offset`, `local_split_offset`, `signal_pad`,
`partial_sum`) and the non-global memory of any CTA 0. -/
def MetaCell (W : Nat) (q : Addr) : Prop :=
  (∃ s < W, q.space = .global s ∧
    q.region ∈ (["out_splits", "source_offset", "local_split_offset", "signal_pad", "partial_sum"] :
      List RegionName)) ∨
  ∃ r : Fin W, q.space = .shared ⟨r.val, [0]⟩ ∨ q.space = .fragment ⟨r.val, [0]⟩ ∨
    (∃ t, q.space = .local ⟨r.val, [0]⟩ t) ∨ q.space = .barrier ⟨r.val, [0]⟩ ∨
    q.space = .tmem ⟨r.val, [0]⟩

/-- Cells the call may write: the component's (`MetaCell`) and every task's receive rows. -/
def WrittenCell (P : Params W) (q : Addr) : Prop :=
  MetaCell W q ∨ ∃ d : Fin W, ∃ k < P.nsplits, ∃ i < P.route.outSplits P.inSplits d.val k,
    q = recvCell d.val (P.localOff d.val k + i)

/-- Rank `r`'s index tables hold the `Params` values: `out_splits` and `source_offset` as the
exchange produces them (Headline 1 of the bridge) and `local_split_offset` as the scan
produces it (`MAJOR_ALIGN ≤ 1`). -/
def TablesOk (P : Params W) (σ : DistState) (r : Fin W) : Prop :=
  ∀ k < P.nsplits, ReadsNat σ (outSplitsCell r.val k) (P.route.outSplits P.inSplits r.val k) ∧
    ReadsNat σ (srcOffCell r.val k) (P.route.srcOff P.inOff r.val k) ∧
    ReadsNat σ (localOffCell r.val k) (P.localOff r.val k)

/-- The final-memory statement: exact delivery, the signed S7 `AllToAllV (layout e)` of every
expert for every decoding, the outputs (`out_splits` from the exchange, and after the cw
writeback `source_offset[k] = local_split_offset[k] = localOff k`), and the frame. -/
def Postcondition (P : Params W) (init : DistState) (final : Config Nat) : Prop :=
  Delivered P init final.mem ∧
  (∀ dec, ∀ e < P.E, AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)
    (view W dec init "send_data") (view W dec final.mem "recv_data")) ∧
  (∀ d : Fin W, ∀ k < P.nsplits,
    ReadsNat final.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k) ∧
    ReadsNat final.mem (srcOffCell d.val k) (P.localOff d.val k) ∧
    ReadsNat final.mem (localOffCell d.val k) (P.localOff d.val k)) ∧
  (∀ q, ¬ WrittenCell P q → final.mem.cell q = init.cell q)

/-- Position `j` of `h` is CTA 0's first grid arrival on rank `r`. -/
def FirstArrival (h : History) (r : Fin W) (j : Nat) : Prop :=
  (h[j]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) ∧
  ∀ i < j, (h[i]? >>= Occurrence.event?) ≠ some (cta r 0, .bump (gridArrive r))

/-- Position `i` of `h` is a component write of `q`: by an agent other than the launch CTAs (the
lanes), or by CTA 0 of some rank before its first grid arrival. -/
def ComponentWrite (W : Nat) (h : History) (i : Nat) (q : Addr) : Prop :=
  ∃ o, h[i]? = some o ∧ OccWrites o q ∧
    (ctaOf W o.owner = none ∨ ∃ r : Fin W, o.owner = cta r 0 ∧ ∀ j ≤ i, ¬ FirstArrival h r j)

/-- **The step-3a data contract** (a conjunct of the goal). In every run, every component write
of a global cell of rank `r` happens before (for that cell) CTA 0's first grid arrival on rank
`r`, and when that arrival fires, rank `r`'s tables hold the `Params` values. -/
def DataContract (l : Launch Nat) (P : Params W) (init : DistState) : Prop :=
  ∀ sched f, Run l (l.initial init) sched f → ∀ r : Fin W, ∀ j, FirstArrival f.history r j →
    (∀ i q, q.space = .global r.val → ComponentWrite W f.history i q → HB l f.history q i j) ∧
    (f.history.length = j + 1 → TablesOk P f.mem r)

/-- **The whole-launch contract.** For every initial state meeting the fixed D2
precondition: `ImplementsAll` against the `Postcondition`, completion (`Completes` and
`CanCompleteFromEveryPrefix`) and the component's data contract. -/
def Headline (P : Params W) (m : Meta W) (reach : ShmemReach) (w : CellWrites) : Prop :=
  ∀ init, D2Pre P init →
    ImplementsAll (d2Launch P m reach w) init (Postcondition P init) ∧
    Completes (d2Launch P m reach w) init ∧
    CanCompleteFromEveryPrefix (d2Launch P m reach w) init ∧
    DataContract (d2Launch P m reach w) P init

/-- Delivery implies the signed S7 statement of every expert, for every cell decoding. -/
theorem allToAllV_of_delivered (P : Params W) {init final : DistState} (h : Delivered P init final)
    (dec : MemCell → ℝ) {e : Nat} (he : e < P.E) :
    AllToAllV (P.route.layout P.inSplits P.inOff P.localOff e)
      (view W dec init "send_data") (view W dec final "recv_data") := by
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
theorem layout_wf (P : Params W) {e : Nat} (he : e < P.E) :
    (P.route.layout P.inSplits P.inOff P.localOff e).WellFormed :=
  P.route.layout_wellFormed _ _ _ (fun _ _ => by
    simp only [Params.localOff, Route.localOffSpec, if_pos (le_refl 1)]
    exact Route.exclScan_gap _ _) he

theorem postcondition_of (P : Params W) {init : DistState} {final : Config Nat}
    (hd : Delivered P init final.mem)
    (hw : ∀ d : Fin W, ∀ k < P.nsplits,
      ReadsNat final.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k) ∧
      ReadsNat final.mem (srcOffCell d.val k) (P.localOff d.val k) ∧
      ReadsNat final.mem (localOffCell d.val k) (P.localOff d.val k))
    (hf : ∀ q, ¬ WrittenCell P q → final.mem.cell q = init.cell q) :
    Postcondition P init final :=
  ⟨hd, fun dec _ he => allToAllV_of_delivered P hd dec he, hw, hf⟩

#axiomsClean ctaOf_cta
/--
info: Trust assumptions used by ctaOf_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaOf_cta
#axiomsClean ctaOf_eq_some
/--
info: Trust assumptions used by ctaOf_eq_some:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaOf_eq_some
#axiomsClean tasks_cover
/--
info: Trust assumptions used by tasks_cover:
  none
-/
#guard_msgs in
#print_trust_assumptions tasks_cover
#axiomsClean launchRoster_grid
/--
info: Trust assumptions used by launchRoster_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions launchRoster_grid
#axiomsClean gridRoster_nodup
/--
info: Trust assumptions used by gridRoster_nodup:
  none
-/
#guard_msgs in
#print_trust_assumptions gridRoster_nodup
#axiomsClean idleSeg_agent
/--
info: Trust assumptions used by idleSeg_agent:
  none
-/
#guard_msgs in
#print_trust_assumptions idleSeg_agent
#axiomsClean readOnlySeg_agent
/--
info: Trust assumptions used by readOnlySeg_agent:
  none
-/
#guard_msgs in
#print_trust_assumptions readOnlySeg_agent
#axiomsClean mainSteps_ok
/--
info: Trust assumptions used by mainSteps_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions mainSteps_ok
#axiomsClean mainSteps_filter
/--
info: Trust assumptions used by mainSteps_filter:
  none
-/
#guard_msgs in
#print_trust_assumptions mainSteps_filter
#axiomsClean mainSteps_barrierOk
/--
info: Trust assumptions used by mainSteps_barrierOk:
  none
-/
#guard_msgs in
#print_trust_assumptions mainSteps_barrierOk
#axiomsClean touches_main
/--
info: Trust assumptions used by touches_main:
  none
-/
#guard_msgs in
#print_trust_assumptions touches_main
#axiomsClean arrivals_grid_zero
/--
info: Trust assumptions used by arrivals_grid_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions arrivals_grid_zero
#axiomsClean plan_ok
/--
info: Trust assumptions used by plan_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_ok
#axiomsClean d2_sound
/--
info: Trust assumptions used by d2_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_sound
#axiomsClean quiet_pinned
/--
info: Trust assumptions used by quiet_pinned:
  none
-/
#guard_msgs in
#print_trust_assumptions quiet_pinned
#axiomsClean getT_pairs
/--
info: Trust assumptions used by getT_pairs:
  none
-/
#guard_msgs in
#print_trust_assumptions getT_pairs
#axiomsClean allToAllV_of_delivered
/--
info: Trust assumptions used by allToAllV_of_delivered:
  none
-/
#guard_msgs in
#print_trust_assumptions allToAllV_of_delivered
#axiomsClean layout_wf
/--
info: Trust assumptions used by layout_wf:
  none
-/
#guard_msgs in
#print_trust_assumptions layout_wf
#axiomsClean postcondition_of
/--
info: Trust assumptions used by postcondition_of:
  none
-/
#guard_msgs in
#print_trust_assumptions postcondition_of

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
