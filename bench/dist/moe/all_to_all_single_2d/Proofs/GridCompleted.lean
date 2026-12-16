import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyFinish
import bench.dist.moe.all_to_all_single_2d.Proofs.GridDeliveryCover

/-! #1472. An active sender's full delivery wait occurs at every mid and
trailing proxy in every completed D1 grid run. No fair-scheduler premise. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (Call Issued)
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound sendAgent)
open private plan_aux from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission

private theorem wait_in {c : Call} {iss : Issued} {a : Agent} {n : Nat}
    (eq : c.count iss a = n) (pos : 0 < n) :
    Event.wait (.delivered a) .ge n (.shmem .acquire) ∈ c.waits iss := by
  have mem : a ∈ c.issuers iss := by
    simp only [Call.issuers, List.mem_dedup]
    by_contra absent
    have none : ((c.covered.flatMap iss).filter (·.1 = a)) = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro x hx
      obtain ⟨src, test⟩ := List.mem_filter.mp hx
      exact absent (List.mem_map.mpr ⟨x, src, of_decide_eq_true test⟩)
    simp [Call.count, none] at eq
    omega
  exact List.mem_filterMap.mpr ⟨a, mem, by rw [eq, if_pos pos]⟩

/-- A wait event in the given history and full coverage of the sender's
plan by that time. Different plans may share transfer descriptors. -/
def Covered (p : Params) (sms : Nat) (s pid : Fin p.W) (h : History) (b : Agent) : Prop :=
  let a := sendAgent s pid
  ∃ j, h[j]? = some (.issued b ⟨b, .wait (.delivered a) .ge
      (targets p.W sms pid).length (.shmem .acquire), .noValue⟩) ∧
    List.Perm (deliveries a (h.take j)) (planned p s sms pid) ∧
    deliveries a (h.drop j) = [] ∧
    ∀ d ∈ targets p.W sms pid, ∃ i start, i < j ∧
      h[i]? = some (.delivered a (transfer p s pid d) start)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem cover (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (s pid : Fin p.W) (b : Agent) (obs : ∃ j : Nat,
      f.history[j]? = some (.issued b ⟨b, .wait (.delivered (sendAgent s pid)) .ge
        (targets p.W sms pid).length (.shmem .acquire), .noValue⟩)) :
    Covered p sms s pid f.history b := by
  obtain ⟨j, hit⟩ := obs
  obtain ⟨plan, _, last⟩ := wait_covers_plan run s pid hit
  exact ⟨j, hit, plan, last, fun d hd => route_before_wait run s pid d hd hit⟩

/-- Every active physical sender has a fired full-threshold wait at both
barriers on every observer rank. All its puts precede each such wait in
delivery order, up to permutation. This uses positions in a single history,
without asserting HB or deriving completion of a partial schedule. -/
theorem completed_waits
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (done : Complete f) (s pid r : Fin p.W) (active : pid.val < sms) :
    Covered p sms s pid f.history (midProxyOf r) ∧
    Covered p sms s pid f.history (trailProxyOf r) := by
  have pos : 0 < (targets p.W sms pid).length := by
    have mem : pid ∈ targets p.W sms pid := by simp [targets, Nat.mod_eq_of_lt active]
    exact List.length_pos_of_mem mem
  have act := lt_min pid.isLt active
  obtain ⟨mcount, tcount⟩ := threshold p.W sms s pid
  rw [if_pos act] at mcount tcount
  constructor
  · apply cover run
    let extra := [(HostBarrier.midBook r).release]
    have noPut := (plan_aux (midCall r 0) (midTeam p.W 0) (issued p.W sms)
        midRound extra (by
          intro e he
          obtain rfl := List.mem_singleton.mp he
          exact ⟨(fun _ h => by cases h), rfl⟩)).1
    refine proxy_complete run done _ _ ?_ ?_ noPut _ ?_
    · change start p w (routes p sms) (midProxyOf r) = _
      simp [start, roleOf_mid, launch_start_mid]
    · change program p sms w (routes p sms) (midProxyOf r) = _
      simp only [program, roleOf_mid]
      rfl
    · exact List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.mpr
        ⟨midCall s 0, List.mem_map.mpr ⟨s, List.mem_range.mpr s.isLt, rfl⟩, wait_in mcount pos⟩))
  · apply cover run
    have noPut := (plan_aux (trailCall r 0) (trailTeam p.W 0) (issued p.W sms)
      trailRound [] (by simp)).1
    refine proxy_complete run done _ _ ?_ ?_ noPut _ ?_
    · change start p w (routes p sms) (trailProxyOf r) = _
      simp [start, roleOf_trail, launch_start_trail]
    · change program p sms w (routes p sms) (trailProxyOf r) = _
      simp only [program, roleOf_trail, List.append_nil]
    · exact List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.mpr
        ⟨trailCall s 0, List.mem_map.mpr ⟨s, List.mem_range.mpr s.isLt, rfl⟩, wait_in tcount pos⟩))

#axiomsClean completed_waits
/--
info: Trust assumptions used by completed_waits:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_waits

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
