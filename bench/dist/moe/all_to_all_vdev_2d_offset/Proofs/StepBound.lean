import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Collapsed
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes
import VeriTile.Dist.FiniteRuns

/-! #1786. Two independent D2 bounds, one for the collapsed headline
launch and one for its separately modeled, compiled single-CTA scan. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
open VeriTile.Dist PlanLaunch OffsetLayout LaunchModel FixedPart
open private sum4 from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart

/-- The fixed-part measure decreases even before the first grid arrivals
in the collapsed model. Its only possible actors are the four CTAs, as
`comp_lane` rules out any extra thread with a live cursor. -/
private theorem collapsed_drop {P : Params} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {c : Choice} {u : Config Nat} (mv : step (d2Launch P (comp P) reach w) f c u) :
    meas P (comp P) u < meas P (comp P) f := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have inv' := plan_inv (plan_ok P (comp P) (comp_sound P)) (run_snoc run mv)
  have who (a : Agent) {cur} (atPC : f.pc a = some cur) : ∃ r pid, a = cta r pid := by
    cases role : ctaOf a with
    | some rp => exact ⟨_, _, ctaOf_eq_some role⟩
    | none =>
      have hc := inv.cursor a
      rw [atPC] at hc
      cases cur <;> simp [comp_lane role] at hc
  let m := comp P
  have charge (r pid : Fin 2) (k : Nat) (posK : 0 < k)
      (adv : pos P m f r pid + k ≤ pos P m u r pid)
      (stable : ∀ a b, cta a b ≠ cta r pid → pos P m u a b = pos P m f a b)
      (pend : u.pending.length ≤ f.pending.length + k) :
      meas P m u < meas P m f := by
    have mono (a b : Fin 2) : pos P m f a b ≤ pos P m u a b := by
      by_cases eq : cta a b = cta r pid
      · obtain ⟨rfl, rfl⟩ : a = r ∧ b = pid := by simpa using congrArg ctaOf eq
        omega
      · rw [stable a b eq]
    have total := sum4 mono (pos_le inv') adv
    unfold meas
    dsimp only [m] at *
    omega
  rcases step_shape mv with ⟨a, pc, atPC, emits, pending, cursor⟩ |
    ⟨a, h, t, k, values, atPC, emits, pending, cursor⟩ | ⟨emits, pending, cursor⟩
  · obtain ⟨r, pid, rfl⟩ := who a atPC
    refine charge r pid 1 one_pos ?_ ?_ (by rw [pending]; omega)
    · have lt := pos_lt inv r pid (by simp [atPC])
      unfold pos at lt ⊢
      rw [atPC] at lt ⊢
      rw [cursor, Function.update_self, emits]
      cases ((d2Launch P (comp P) reach w).program (cta r pid)).next pc f.mem <;>
        simp only [Next.cursor, m] at lt ⊢ <;> omega
    · intro a b ne
      unfold pos
      rw [cursor, Function.update_of_ne ne, emits]
  · obtain ⟨r, pid, rfl⟩ := who a atPC
    refine charge r pid (h :: t).length (by simp) ?_ ?_ pending
    · unfold pos
      rw [atPC, cursor, Function.update_self, emits, if_pos rfl]
      simp only [List.length_append, List.length_cons]
      omega
    · intro a b ne
      unfold pos
      rw [cursor, Function.update_of_ne ne, emits, if_neg (Ne.symm ne), List.append_nil]
  · have same (a b : Fin 2) : pos P (comp P) u a b = pos P (comp P) f a b := by
      unfold pos
      rw [cursor, emits]
    unfold meas
    rw [same 0 0, same 0 1, same 1 0, same 1 1]
    omega

/-- Two CTAs on a rank share at most `nsplits` gets. Their flattened
event plans contribute 20 prefix events on CTA 0 and five fixed events
per CTA in addition to those gets. -/
private theorem rank_budget (P : Params) (r : Fin 2) :
    bnd P (comp P) r 0 + bnd P (comp P) r 1 ≤ 64 + 2 * P.nsplits := by
  have nodup : (P.tasks r 0 ++ P.tasks r 1).Nodup :=
    List.nodup_append'.mpr ⟨tasks_nodup .., tasks_nodup .., fun _ => tasks_disjoint2 P r⟩
  have sub : P.tasks r 0 ++ P.tasks r 1 ⊆ List.range P.nsplits := by
    intro k hk
    exact List.mem_range.mpr ((tasks_cover P r k).mp (List.mem_append.mp hk))
  have bound := (nodup.subperm sub).length_le
  rw [List.length_append, List.length_range] at bound
  have split (pid : Fin 2) : (flat (ctaSteps P (comp P) r pid)).length =
      (flat (pre (comp P) r pid)).length + (P.tasks r pid).length + 5 := by
    rw [show flat (ctaSteps P (comp P) r pid) = flat (pre (comp P) r pid) ++
      flat (mainSteps P r pid (first (comp P) r pid)) by simp [ctaSteps, flat], flat_main]
    simp only [List.length_append, List.length_cons, List.length_map, List.length_nil]
    omega
  unfold bnd
  rw [split 0, split 1, flat_pre_len, show (flat (pre (comp P) r 1)).length = 0 from rfl]
  omega

/-- A bound for every prefix of the two-rank, two-CTA-per-rank V1 launch
of `FinalMemory.headline`. This includes component execution, both grid
barriers, gets, their deliveries, issuer quiet and writeback. No ordering
or initialization premise is needed for the scheduler-choice bound. -/
theorem step_bound (P : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {sched f}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f) :
    sched.length ≤ 384 + 12 * P.nsplits := by
  let start := (d2Launch P (comp P) reach w).initial init
  apply le_trans (b := meas P (comp P) start)
  · refine Run.length_le_of_decreasing
      (fun s k => (∃ xs, Run (d2Launch P (comp P) reach w) start xs s) ∧
        k = meas P (comp P) s) ?_ run ⟨⟨[], .nil _⟩, rfl⟩
    rintro s k ch t ⟨⟨xs, prev⟩, rfl⟩ mv
    exact ⟨_, collapsed_drop prev mv, ⟨_, run_snoc prev mv⟩, rfl⟩
  · have zero := rank_budget P 0
    have one := rank_budget P 1
    have empty : start.pending.length = 0 := rfl
    unfold meas
    rw [empty]
    omega

#axiomsClean collapsed_drop
#print_trust_assumptions collapsed_drop
#axiomsClean rank_budget
#print_trust_assumptions rank_budget
#axiomsClean step_bound
#print_trust_assumptions step_bound

end VeriTile.Bench.AllToAllVdev2DOffset.Collapsed

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes
open VeriTile.Dist OffsetLayout ScanExec ScanIter
open private optPhaseRank ExecInvAt ExecInvAt.init ExecInvAt.step execInvAt_rank_le
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes

/-- The independent compiled V1 scan launch admits a uniform bound for
every schedule under the hypotheses of `scan_canCompleteFromEveryPrefix`.
The phase score decreases for any chosen lane, including choices outside
the minimum-rank scheduler used to construct a successful continuation. -/
theorem scan_step_bound {cfg : ScanConfig} {x : Nat → Nat}
    {oracle : VeriTile.Dist.Frontend.TritonDist.WarpPremiseOracle}
    {reach : ShmemReach} {cells : CellWrites} {s0 : DistState}
    (hinit : ScanInitState cfg x s0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    {sched f} (run : Run (scanLanesLaunch cfg oracle reach cells)
      ((scanLanesLaunch cfg oracle reach cells).initial s0) sched f) :
    sched.length ≤ cfg.threadCount * (22 * cfg.numIters + 3) := by
  let lane (s : Config ScanCursor) (ph : Nat → Option LanePhase) (t : Nat) :=
    2 * (11 * cfg.numIters + 1 - optPhaseRank cfg (ph t)) +
      match s.pc (.thread cfg.cta 0 t) with | some (.ready _) => 1 | _ => 0
  let score (s : Config ScanCursor) (ph : Nat → Option LanePhase) :=
    ∑ t ∈ Finset.range cfg.threadCount, lane s ph t
  let start := (scanLanesLaunch cfg oracle reach cells).initial s0
  let initPh := fun _ : Nat => some LanePhase.beforePrelude
  apply le_trans (b := score start initPh)
  · refine Run.length_le_of_decreasing
      (fun s k => ∃ ph, ExecInvAt cfg x oracle reach cells s ph ∧ k = score s ph)
      ?_ run ⟨initPh, ExecInvAt.init hinit, rfl⟩
    rintro s k ch u ⟨ph, inv, rfl⟩ mv
    obtain ⟨next, after, t, ht, others, moved⟩ := ExecInvAt.step hfit horacle inv mv
    refine ⟨_, ?_, next, after, rfl⟩
    have drop : lane u next t < lane s ph t := by
      rcases moved with ⟨same, ⟨_, ready⟩, ⟨_, _, _, wait⟩⟩ |
        ⟨p, src, dst, done⟩ | ⟨p, q, src, dst, lt, ⟨_, _, _, wait⟩, ⟨_, ready⟩⟩
      · simp only [lane, same, ready, wait]
        omega
      · have := execInvAt_rank_le ht src inv
        simp only [lane, src, dst, optPhaseRank, done]
        omega
      · have := execInvAt_rank_le ht dst after
        simp only [lane, src, dst, optPhaseRank, wait, ready]
        omega
    apply Finset.sum_lt_sum
    · intro j _
      by_cases eq : j = t
      · exact eq.symm ▸ drop.le
      · obtain ⟨phEq, pcEq⟩ := others j eq
        simp only [lane, phEq, pcEq, le_refl]
    · exact ⟨t, Finset.mem_range.mpr ht, drop⟩
  · unfold score
    apply le_trans (b := ∑ _ ∈ Finset.range cfg.threadCount, (22 * cfg.numIters + 3))
    · apply Finset.sum_le_sum
      intro t _
      unfold lane
      split <;> omega
    · simp

#axiomsClean scan_step_bound
#print_trust_assumptions scan_step_bound

end VeriTile.Bench.AllToAllVdev2DOffset.ScanLanes
