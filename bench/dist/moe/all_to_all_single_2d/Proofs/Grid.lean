import bench.dist.moe.all_to_all_single_2d.Contract

/-! Unsigned D1 follow-up (#1472). One sender per nonempty strided loop at
fixed D1:58–72. The abstract launch omits split metadata reads, so additional
CTAs with no put have no S4 step. The complete single-call judgment below
covers grids at least as wide as the team. For narrower grids we establish
route ownership and delivery thresholds, not the all-runs judgment. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)

/-- Destinations in increasing loop order. A zero split still issues a put. -/
def targets (W sms pid : Nat) : List (Fin W) :=
  (List.finRange W).filter fun d => d.val % sms == pid

theorem mem_targets {W sms : Nat} (d : Fin W) (pid : Fin sms) :
    d ∈ targets W sms pid ↔ ∃ j : Nat, d.val = pid.val + sms * j := by
  simp only [targets, List.mem_filter, List.mem_finRange, true_and, beq_iff_eq]
  constructor
  · intro h
    exact ⟨d.val / sms, by rw [← h, Nat.mod_add_div]⟩
  · rintro ⟨j, he⟩
    rw [he, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt pid.isLt]

theorem ownership {W sms : Nat} (pos : 0 < sms) (d : Fin W) :
    ∃! pid : Fin sms, d ∈ targets W sms pid := by
  simp only [targets, List.mem_filter, List.mem_finRange, true_and, beq_iff_eq]
  exact ⟨⟨d.val % sms, Nat.mod_lt _ pos⟩, rfl, fun _ h => Fin.ext h.symm⟩

theorem no_repeat (W sms pid : Nat) : (targets W sms pid).Nodup :=
  (List.nodup_finRange W).filter _

theorem idle {W sms : Nat} (pid : Fin sms) (h : W ≤ pid.val) :
    targets W sms pid = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro d hd
  obtain ⟨j, hj⟩ := (mem_targets d pid).mp hd
  omega

theorem one_target {W sms : Nat} (wide : W ≤ sms) (pid : Fin W) :
    targets W sms pid = [pid] := by
  have all : ∀ d ∈ targets W sms pid, d = pid := by
    intro d h
    simp only [targets, List.mem_filter, List.mem_finRange, true_and, beq_iff_eq,
      Nat.mod_eq_of_lt (lt_of_lt_of_le d.isLt wide)] at h
    exact Fin.ext h
  have hit : pid ∈ targets W sms pid := by
    simp [targets, Nat.mod_eq_of_lt (lt_of_lt_of_le pid.isLt wide)]
  have nd := no_repeat W sms pid
  cases he : targets W sms pid with
  | nil => rw [he] at hit; contradiction
  | cons a xs =>
    rw [he] at all nd
    obtain rfl := all a List.mem_cons_self
    have empty : xs = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro d hd
      exact (List.nodup_cons.mp nd).1 (by rwa [← all d (List.mem_cons_of_mem _ hd)])
    rw [empty]

/-- Only CTAs that issue at least one put enter §5.9. Each contributes
one count for the whole loop, even when several routes share its counter. -/
def issued (W sms : Nat) : VeriTile.Dist.HostBarrier.Issued := fun a =>
  if a.site = "D1:180" then
    (List.range (min W sms)).map fun i => (sendAgent a.issuer.rankOf i, (targets W sms i).length)
  else []

theorem issued_wide {W sms : Nat} (wide : W ≤ sms) :
    issued W sms = HostBarrier.d1Issued W := by
  funext a
  unfold issued HostBarrier.d1Issued
  rw [Nat.min_eq_left wide]
  split
  · apply List.map_congr_left
    intro i hi
    have one := one_target wide (⟨i, List.mem_range.mp hi⟩ : Fin W)
    simp only [one, List.length_cons, List.length_nil]
  · rfl

private theorem issuer_sum (W sms rank pid : Nat) (xs : List Nat) (hn : xs.Nodup) :
    (((xs.map fun i => (sendAgent rank i, (targets W sms i).length)).filter
        (fun entry => decide (entry.1 = sendAgent rank pid))).map Prod.snd).sum =
      if pid ∈ xs then (targets W sms pid).length else 0 := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    rw [List.nodup_cons] at hn
    have tail := ih hn.2
    by_cases h : i = pid
    · subst i
      simp [hn.1] at tail
      simp [tail]
    · have ne : sendAgent rank i ≠ sendAgent rank pid := fun he => h (HostBarrier.sendAgent_inj he).2
      simp [ne, Ne.symm h, tail]

/-- Exact §5.9 delivery threshold of each physical CTA. Both barriers cover
the same send launch. CTAs outside the active range contribute zero. -/
theorem threshold (W sms rank pid : Nat) :
    let goal := if pid < min W sms then (targets W sms pid).length else 0
    (midCall rank 0).count (issued W sms) (sendAgent rank pid) = goal ∧
    (trailCall rank 0).count (issued W sms) (sendAgent rank pid) = goal := by
  have total := issuer_sum W sms rank pid (List.range (min W sms)) List.nodup_range
  simp only [List.mem_range] at total
  dsimp only
  unfold VeriTile.Dist.HostBarrier.Call.count
  rw [(HostBarrier.midCall_covered_and_no_joins rank).1,
    (HostBarrier.trailCall_covered_and_no_joins rank).1]
  constructor <;> simpa [issued, HostBarrier.action, HostBarrier.copyAgent, Agent.rankOf] using total

/-- Completing any route bumps its physical issuer's counter, never a
counter chosen by destination. The transfer ranges still depend on d. -/
def transfer (p : Params) (s : Fin p.W) (pid : Nat) (d : Fin p.W) : Transfer :=
  { sendTransfer p s d with
    completion := some ⟨.delivered (sendAgent s pid), .add, 1, .shmem .release⟩ }

def planned (p : Params) (s : Fin p.W) (sms pid : Nat) :=
  (targets p.W sms pid).map (transfer p s pid)

abbrev Routes (p : Params) := Fin p.W → Fin p.W → List Transfer

def routes (p : Params) (sms : Nat) : Routes p := fun s pid => planned p s sms pid

noncomputable def sender (s pid : Nat) (ds : List Transfer) : AgentProgram PC :=
  match ds with
  | [] => dummyProgram (sendAgent s pid)
  | [d] =>
    { segment := fun _ => idleSeg (sendAgent s pid)
      next := fun pc _ => match pc with
        | .send => .emitGroup ⟨sendAgent s pid, .initiate d, .noValue⟩ []
            (fun _ => .done)
        | _ => .finish }
  | d :: e :: rest =>
    proxyProgram (sendAgent s pid)
      ((d :: e :: rest).map Event.initiate)

def first (ds : List Transfer) : Option PC :=
  match ds with
  | [] => none
  | [_] => some .send
  | _ => some (.proxy 0)

noncomputable def program (p : Params) (sms : Nat) (w : CellWrites)
    (table : Routes p) (a : Agent) : AgentProgram PC :=
  match roleOf p.W a with
  | some (.send s i) => sender s i (table s i)
  | some (.mid r) =>
    proxyProgram a ((midCall r 0).plan (midTeam p.W 0) (issued p.W sms) midRound ++
      [(HostBarrier.midBook r).release])
  | some (.trail r) =>
    proxyProgram a ((trailCall r 0).plan (trailTeam p.W 0) (issued p.W sms) trailRound)
  | _ => (SingleCall.launch p w).program a

noncomputable def start (p : Params) (w : CellWrites)
    (table : Routes p) (a : Agent) : Option PC :=
  match roleOf p.W a with
  | some (.send s i) => first (table s i)
  | _ => (SingleCall.launch p w).start a

noncomputable def withRoutes (p : Params) (sms : Nat) (w : CellWrites)
    (table : Routes p) : Launch PC :=
  { SingleCall.launch p w with program := program p sms w table, start := start p w table }

noncomputable def launch (p : Params) (sms : Nat) (w : CellWrites) : Launch PC :=
  withRoutes p sms w (routes p sms)

theorem launch_wide (p : Params) (sms : Nat) (wide : p.W ≤ sms) (w : CellWrites) :
    launch p sms w = SingleCall.launch p w := by
  have hp : program p sms w (routes p sms) = (SingleCall.launch p w).program := by
    funext a
    unfold program
    rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · rw [roleOf_send, launch_program_send]
      simp only [routes, planned, one_target wide i]
      rfl
    · rw [roleOf_mid, issued_wide wide, launch_program_mid]
      rfl
    · rw [roleOf_copy]
    · rw [roleOf_trail, issued_wide wide, launch_program_trail]
      rfl
    · rw [hn]
  have hs : start p w (routes p sms) = (SingleCall.launch p w).start := by
    funext a
    unfold start
    rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · rw [roleOf_send, launch_start_send]
      simp only [routes, planned, one_target wide i]
      rfl
    · rw [roleOf_mid]
    · rw [roleOf_copy]
    · rw [roleOf_trail]
    · rw [hn]
  unfold launch withRoutes
  rw [hp, hs]

/-- Single-call S4 + S7 on the active-event projection for any positive
grid with at least W CTAs, including arbitrarily many empty sender loops. -/
theorem wide_correct (p : Params) (sms : Nat) (wide : p.W ≤ sms)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (init : DistState)
    (fresh : FreshMidMarkers p.W init)
    (order : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := launch p sms w
    l.reach = .ownRank ∧ SoundLaunch l ∧ DRF l init ∧
    (∀ sched f, Run l (l.initial init) sched f → ¬ Fault l f) ∧
    (∀ sched f, Run l (l.initial init) sched f → ∀ r : Fin p.W,
      (midCall r 0).RunAdmitted (midTeam p.W 0) (issued p.W sms) midRound l f.history ∧
      (trailCall r 0).RunAdmitted (trailTeam p.W 0) (issued p.W sms) trailRound l f.history) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init ∧ ImplementsAll l init (Post p init) := by
  rw [launch_wide p sms wide, issued_wide wide]
  exact single_call_correct p cap width w init fresh order

#axiomsClean mem_targets
#axiomsClean ownership
#axiomsClean no_repeat
#axiomsClean idle
#axiomsClean one_target
#axiomsClean issued_wide
#axiomsClean threshold
#axiomsClean launch_wide
#axiomsClean wide_correct
#print_trust_assumptions wide_correct

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
