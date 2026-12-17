import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyRelease
import bench.dist.moe.all_to_all_single_2d.Proofs.GridProxyFault
import bench.dist.moe.all_to_all_single_2d.Proofs.GridRoster

/-! #1472. Check the launch and exclude faults on every reachable grid
prefix. Data races and the functional output are separate obligations. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open HostBarrier (midBook midMarker)
open private enabled_sender from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

theorem sound (p : Params) (sms : Nat) (w : CellWrites)
    (cap : p.FitsCapacity) (width : 0 < p.H) : SoundLaunch (launch p sms w) where
  localNext a := (program_local p sms w cap width a).1
  footprints a := (program_local p sms w cap width a).2
  pidLength := grid_pid p sms w
  groups _ _ _ _ _ _ eq := grid_groups eq
  nestedPath _ _ _ run x hx y hy a xp yp := by
    rw [program_owner run x hx a xp, program_owner run y hy a yp]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?])
  uniqueThreadPath _ _ _ run x hx y hy _ _ _ ox oy a b xp yp :=
    (program_owner run x hx a xp).symm.trans
      (ox.trans (oy.symm.trans (program_owner run y hy b yp)))
  rosters _ _ _ run := roster_ok run

theorem pending_ok (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (o : Outstanding) (ho : o ∈ f.pending) : ¬ PendingFault (launch p sms w) f o := by
  obtain ⟨s, i, d, own, _, tr⟩ := pending_route run o ho
  unfold PendingFault
  rw [own, tr]
  rintro (denied | ⟨k, q, m, hit, dead⟩ | ⟨b, eq, _, absent⟩ | ⟨b, q, eq, word, _⟩)
  · exact denied (fun _ _ _ hit => (transfer_access hit).1)
  · apply dead
    rcases (transfer_access hit).2 with dst | src
    · obtain ⟨_, _, rfl⟩ := List.mem_map.mp dst
      trivial
    · obtain ⟨_, _, rfl⟩ := List.mem_map.mp src
      trivial
  · cases Option.some.inj eq
    contradiction
  · cases Option.some.inj eq
    contradiction

theorem copy_not_faulty (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (r : Fin p.W) (cur : Cursor PC)
    (pc : f.pc (copyAgentOf r) = some cur)
    (disabled : ¬ ∃ next, step (launch p sms w) f (.agent (copyAgentOf r)) next) :
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within (copyAgentOf r)) ∧
      BlockedGroup (launch p sms w) (copyAgentOf r) f.toMachine (h :: t) := by
  have prog : (launch p sms w).program (copyAgentOf r) = copyProgram p r := by
    simp only [launch, withRoutes, program, roleOf_copy, launch_program_copy]
  obtain ⟨n, hn, phase⟩ := copy_cursor run r
  rw [pc] at phase
  rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 by omega) with rfl | rfl | rfl | rfl <;>
    simp [copyCursor] at phase
  · subst cur
    exact disabled ⟨_, step.segment (seg := idleSeg (copyAgentOf r)) (mem := f.mem)
      pc (by rw [prog]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
  · subst cur
    let x : Emission := ⟨copyAgentOf r, (midBook r).acquire, .noValue⟩
    have own : ∀ y ∈ [x], y.actor.within (copyAgentOf r) := by
      intro y hy
      obtain rfl := List.mem_singleton.mp hy
      rfl
    have access : x.event.AccessibleBy (launch p sms w).symm x.actor := by
      intro k q m h
      simp [x, midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_, rfl, _⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    have free : ∀ k q m, (k,q,m) ∈ x.event.accesses → ¬ InFlight f.trace q := by
      intro k q m h
      simp [x, midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_, rfl, _⟩ := h
      exact marker_clear run r
    refine ⟨own, [], x, [], f.toMachine, [], rfl, .nil _, access, free, ?_⟩
    by_cases fence : PendingFence f.toMachine x
    · exact Or.inl fence
    · by_cases released : (midBook r).release ∈ agentEvents (midProxyOf r) f.history
      · exact (disabled ⟨_, step.fire pc own (.cons access free fence
          (.wait _ (.word (midMarker r)) .ge 1 (.atomic .gpu .acquire) 1
            (marker_released run fresh r released) (Nat.le_refl 1)) (.nil _))⟩).elim
      · exact Or.inr ⟨.word (midMarker r), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl,
          marker_fresh run fresh r released, Nat.not_succ_le_zero 0⟩
  · subst cur
    have empty := release_drained pos run r (copy_released run fresh r pc)
    refine disabled ⟨_, step.segment (seg := p.copyAllSeg r "output")
      (mem := p.copyAllState r "output" f.mem) pc (by rw [prog]; rfl) rfl ?_ rfl⟩
    intro q hit
    refine ⟨?_, clear_of_empty run empty q⟩
    rcases hit with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩

theorem no_fault (pos : 0 < sms)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) : ¬ Fault (launch p sms w) f := by
  rintro (⟨a, cur, pc, disabled, bad⟩ | ⟨o, ho, fault⟩)
  · rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
    · obtain ⟨g, st, _⟩ := enabled_sender run s i (by rw [pc]; simp)
      exact disabled ⟨g, st⟩
    · have ok := observer_not_faulty run fresh false r cur pc disabled
      cases cur
      · exact ok
      · exact bad ok
    · have ok := copy_not_faulty pos run fresh r cur pc disabled
      cases cur
      · exact ok
      · exact bad ok
    · have ok := observer_not_faulty run fresh true r cur pc disabled
      cases cur
      · exact ok
      · exact bad ok
    · have inactive : ((launch p sms w).initial init).pc a = none := by
        simp [Launch.initial, launch, withRoutes, start, hn, launch_start_none_of_role p w hn]
      rw [stays_finished run inactive] at pc
      contradiction
  · exact pending_ok run o ho fault

#axiomsClean sound
/--
info: Trust assumptions used by sound:
  none
-/
#guard_msgs in
#print_trust_assumptions sound

#axiomsClean pending_ok
/--
info: Trust assumptions used by pending_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_ok

#axiomsClean copy_not_faulty
/--
info: Trust assumptions used by copy_not_faulty:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_not_faulty

#axiomsClean no_fault
/--
info: Trust assumptions used by no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions no_fault

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
