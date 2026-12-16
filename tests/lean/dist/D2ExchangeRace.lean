import tests.lean.dist.D2PerThread

/-! # D2 per-thread exchange control (#1702)

Only rank 1, CTA 0, thread 1 gains a destination. Both entry waits execute
before either store. Stopping after the second store is enough because DRF
quantifies over prefixes. No K11 or handoff event is removed.
-/

namespace VeriTile.Tests.D2ExchangeRace

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset
open PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed PerThreadModel
open PerThreadBehaves PerThreadHeadline
open VeriTile.Dist.Frontend.RegionHandoff

noncomputable section

def extra : Set Addr := insert (outSplitsCell 0 1) (exWThread 2 P1 1 1)

def copy : Segment := copySegThread (cta0Cta 1) 1 extra (exSrc P1 1)

def lanePlan (r t : Fin 2) : Plan :=
  let pl := threadPlan 2 P1 r t.val
  if r = 1 ∧ t = 1 then
    { pl with steps := pl.steps.set 7 ⟨copy, emitE (thr 1 1) (threadExit perCta (cta0Cta 1)), []⟩ }
  else pl

def overlap : Meta :=
  { perThreadComp 2 (by decide) P1 with
    lanes := fun a => (thrOf 2 a).map fun (r,t) => lanePlan r t }

/-- The extra cell belongs to thread 0 alone in the original partition. -/
theorem partition :
    outSplitsCell 0 1 ∈ exWThread 2 P1 1 0 ∧ outSplitsCell 0 1 ∉ exWThread 2 P1 1 1 := by
  refine ⟨p1_thr10_writes_global0, fun h => ?_⟩
  exact Nat.zero_ne_one (exchThread_unique_writer p1_thr10_writes_global0 h).2

private theorem lanes (r t : Fin 2) :
    plan P1 overlap (thr r t.val) = some (lanePlan r t) := by
  rw [plan_lane (ctaOf_thr r t.val)]
  simp [overlap, thrOf_thr r t.isLt]

private theorem uptoEntry (r t : Fin 2) (k : Nat) (hk : k < 7) :
    (lanePlan r t).steps[k]? = (threadPlan 2 P1 r t.val).steps[k]? := by
  unfold lanePlan
  dsimp only
  split
  · simp [show 7 ≠ k by omega]
  · rfl

private theorem ready (reach : ShmemReach) (w : CellWrites) {init : DistState}
    (hpre : D2Pre P1 init) :
    let l := d2Launch P1 overlap reach w
    ∃ cs s, Run l (l.initial init) cs s ∧ NoInit s.history ∧
      s.pc (thr 1 0) = some (.ready 7) ∧ s.pc (thr 1 1) = some (.ready 7) := by
  have tr0 := track_init (m := overlap) (reach := reach) (w := w) hpre
    (fun r t => by rw [lanes r t]; simp)
  obtain ⟨_, _, run, tr⟩ := run_common_region1 tr0
    (fun r => by simp [ctaSteps, pre, overlap, perThreadComp, perThreadCta0])
    (fun r => by simp [ctaSteps, pre, overlap, perThreadComp, perThreadCta0])
    (fun r t => ⟨lanePlan r t, lanes r t, fun k hk => by
      rw [uptoEntry r t k (by omega)]
      interval_cases k <;> simp [threadPlan, threadSteps, threadK11, threadExch, t.isLt]⟩)
  obtain ⟨_, _, run, tr⟩ := tr_ctaEntry 1 run tr
    (by simp [ctaSteps, pre, overlap, perThreadComp, perThreadCta0])
  obtain ⟨_, _, run, tr⟩ := tr_thrEntry 1 0 2 run tr (lanes 1 0)
    (by rw [uptoEntry _ _ _ (by decide)]; rfl) (by decide)
  obtain ⟨_, _, run, tr⟩ := tr_thrEntry 1 1 2 run tr (lanes 1 1)
    (by rw [uptoEntry _ _ _ (by decide)]; rfl) (by decide)
  exact ⟨_, _, run, tr.noInit, tr.hpcT 1 0, tr.hpcT 1 1⟩

private theorem lastCopy {reach : ShmemReach} {w : CellWrites} {s : Config Nat}
    (hpc : s.pc (thr 1 1) = some (.ready 7)) (hni : NoInit s.history) :
    ∃ u, step (d2Launch P1 overlap reach w) s (.agent (thr 1 1)) u ∧
      u.history = s.history ++ [.segment (thr 1 1) (exSrc P1 1 '' extra) extra] := by
  have hs : ((d2Launch P1 overlap reach w).program (thr 1 1)).segment 7 = copy :=
    seg_of_plan (lanes 1 1)
      (st := ⟨copy, emitE (thr 1 1) (threadExit perCta (cta0Cta 1)), []⟩) (by rfl)
  obtain ⟨mem, hm⟩ : ∃ mem, copy.run s.mem = some mem := ⟨_, rfl⟩
  refine ⟨_, step.segment (seg := copy) (mem := mem) hpc hs.symm rfl ?_ hm, rfl⟩
  intro p hp
  refine ⟨?_, not_inFlight_of_noInit hni p⟩
  rcases hp with hp | hp
  · change p ∈ exSrc P1 1 '' extra at hp
    obtain ⟨q, -, rfl⟩ := hp
    simp only [exSrc]; split <;> exact ⟨trivial, .inl rfl⟩
  · change p ∈ extra at hp
    rcases hp with rfl | ⟨idx, -, -, rfl | rfl⟩ <;>
      exact ⟨trivial, .inr (by simp [d2Launch, planLaunch, outSplitsCell, srcOffCell, isSymm])⟩

private theorem adjacent_write_race {l : Launch Nat} (h : History) (a b : Agent)
    (R W R' W' : Set Addr) (p : Addr) (hab : a ≠ b) (hx : p ∈ W) (hy : p ∈ W') :
    DataRace l ((h ++ [.segment a R W]) ++ [.segment b R' W']) := by
  let t : History := (h ++ [.segment a R W]) ++ [.segment b R' W']
  have hi : t[h.length]? = some (.segment a R W) := by
    dsimp only [t]
    rw [List.append_assoc, List.getElem?_append_right (Nat.le_refl _)]
    simp
  have hj : t[h.length + 1]? = some (.segment b R' W') := by
    dsimp only [t]
    rw [List.getElem?_append_right (by simp)]
    simp
  refine ⟨h.length, h.length + 1, _, _, p, .store, .store, .plain, .plain,
    Nat.lt_succ_self _, hi, hj, hx, hy, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hb
  have d : DirectHB l t p h.length (h.length + 1) := by
    cases hb with
    | single e => exact e
    | tail pre last =>
      have h₁ := HB.lt pre
      have h₂ := last.choose_spec.choose_spec.2.2.1
      omega
  obtain ⟨x, y, ax, by', _, edge⟩ := d
  rw [hi] at ax
  rw [hj] at by'
  cases Option.some.inj ax
  cases Option.some.inj by'
  rcases edge with ⟨_, u, v⟩ | round | ⟨_, _, _, impossible⟩ | ⟨_, _, _, _, ev, _⟩ |
      count | barrier | quiet
  · exact hab (Option.some.inj (show some a = some b from u.trans v.symm))
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, ev, _⟩ := round
    rw [hi] at ev
    simp [Occurrence.event?] at ev
  · cases impossible
  · simp [Occurrence.event?] at ev
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, ev, _⟩ := count
    rw [hi] at ev
    simp [Occurrence.event?] at ev
  · obtain ⟨_, _, _, hd⟩ := barrier.delivered
    rw [hi] at hd
    cases hd
  · obtain ⟨_, _, _, hd⟩ := quiet.delivered
    rw [hi] at hd
    cases hd


/-- The two threads execute their actual exchange segments in adjacent steps. -/
theorem race_prefix (reach : ShmemReach) (w : CellWrites) {init : DistState}
    (hpre : D2Pre P1 init) :
    let l := d2Launch P1 overlap reach w
    ∃ cs u, Run l (l.initial init) cs u ∧ DataRace l u.history := by
  obtain ⟨cs, s, run, hni, h0, h1⟩ := ready reach w hpre
  let st : Step := ⟨exchThreadSeg 2 P1 1 0, emitE (thr 1 0) (threadExit perCta (cta0Cta 1)), []⟩
  obtain ⟨cs', mem, run'⟩ := run_exchSeg_only (T := 2) (st := st) run h0
    (lanes 1 0) (by rfl) rfl hni
  let v : Config Nat :=
    { s with mem := mem
             history := s.history ++ [.segment (thr 1 0) (exSrc P1 1 '' exWThread 2 P1 1 0)
               (exWThread 2 P1 1 0)]
             pc := Function.update s.pc (thr 1 0) (some (.waiting st.head st.tail (fun _ => 8))) }
  have pc : v.pc (thr 1 1) = some (.ready 7) := by
    dsimp only [v]
    rw [Function.update_of_ne (by decide : thr 1 1 ≠ thr 1 0)]
    exact h1
  have ni : NoInit v.history := noInit_snoc hni (by simp [Occurrence.event?])
  obtain ⟨u, step1, hu⟩ := lastCopy (reach := reach) (w := w) pc ni
  refine ⟨_, u, run_trans run' (run_one step1), ?_⟩
  rw [hu]
  exact adjacent_write_race s.history (thr 1 0) (thr 1 1) _ (exWThread 2 P1 1 0)
    (exSrc P1 1 '' extra) extra (outSplitsCell 0 1) (by decide)
    partition.1 (Set.mem_insert _ _)

/-- Same nonempty initial domain and same machine parameters on both sides.
Restoring the original partition rules out a race on every prefix. -/
theorem overlap_not_drf (reach : ShmemReach) (w : CellWrites) :
    ∃ init, D2Pre P1 init ∧ ¬ DRF (d2Launch P1 overlap reach w) init ∧
      DRF (d2Launch P1 (perThreadComp 2 (by decide) P1) reach w) init := by
  obtain ⟨init, precondition⟩ := FixedPartWitness.d2Pre_sat P1 (DistState.single default)
  obtain ⟨cs, u, run, race⟩ := race_prefix reach w precondition
  exact ⟨init, precondition, fun drf => drf cs u run race,
    (perThread_headline 2 (by decide) P1 reach w init precondition).1.1.2.1⟩

/-- Instantiate both launches with ordinary cell updates and rank-local visibility. -/
def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

theorem concrete :
    ∃ init, D2Pre P1 init ∧ ¬ DRF (d2Launch P1 overlap .ownRank writes) init ∧
      DRF (d2Launch P1 (perThreadComp 2 (by decide) P1) .ownRank writes) init :=
  overlap_not_drf .ownRank writes

#axiomsClean concrete
#axiomsClean partition
#axiomsClean race_prefix
#axiomsClean overlap_not_drf
#print_trust_assumptions race_prefix
#print_trust_assumptions overlap_not_drf

end
end VeriTile.Tests.D2ExchangeRace
