import bench.dist.moe.all_to_all_single_2d.Proofs.GridProgress

/-! #1472. In a strided D1 grid an emission belongs to the program
that ran it. In particular, sharing an issuer between destinations
does not combine distinct thread paths. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

open private singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment

theorem program_owner (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (o : Occurrence) (ho : o ∈ f.history) (a : Agent) (eq : o.program? = some a) :
    o.owner = a := by
  let l := launch p sms w
  let same := fun (s : Config PC) => ∀ x ∈ s.history, ∀ b, x.program? = some b → x.owner = b
  have go {s u ys} (r : Run l s ys u) : PendingInv l s → same s → same u := by
    induction r with
    | nil => exact fun _ h => h
    | cons st _ ih =>
      intro valid old
      apply ih (PendingInv.step valid st)
      intro x hx b hp
      cases st with
      | segment =>
        rcases List.mem_append.mp hx with h | last
        · exact old _ h _ hp
        · obtain rfl := List.mem_singleton.mp last
          exact Option.some.inj hp
      | @fire actor h t k _ _ pc _ grp =>
        obtain ⟨_, _, emit⟩ := valid.2 _ _ _ _ pc
        obtain ⟨own, rfl⟩ := singleton emit
        cases grp with
        | cons _ _ _ _ tail =>
          cases tail
          rcases List.mem_append.mp hx with h | last
          · exact old _ h _ hp
          · obtain rfl := List.mem_singleton.mp last
            exact own.trans (Option.some.inj hp)
      | deliver =>
        rcases List.mem_append.mp hx with h | last
        · exact old _ h _ hp
        · obtain rfl := List.mem_singleton.mp last
          contradiction
  have start : PendingInv l (l.initial init) := by
    refine ⟨by simp [Launch.initial], ?_⟩
    intro b
    cases h : l.start b <;> simp [Launch.initial, h]
  exact go run start (by simp [same, Launch.initial]) o ho a eq

theorem program_local (p : Params) (sms : Nat) (w : CellWrites)
    (cap : p.FitsCapacity) (width : 0 < p.H) (a : Agent) :
    ((launch p sms w).program a).NextLocal ∧
    ∀ pc, (((launch p sms w).program a).segment pc).FootprintSound := by
  have base := SingleCall.sound p cap width w
  simp only [launch, withRoutes, program]
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send]
    unfold sender
    split <;> exact ⟨fun _ _ _ _ _ => rfl, fun _ => idleSeg_footprintSound _⟩
  · simp only [roleOf_mid]
    exact ⟨fun _ _ _ _ _ => rfl, fun _ => idleSeg_footprintSound _⟩
  · simp only [roleOf_copy]
    exact ⟨base.localNext _, base.footprints _⟩
  · simp only [roleOf_trail]
    exact ⟨fun _ _ _ _ _ => rfl, fun _ => idleSeg_footprintSound _⟩
  · simp only [hn]
    exact ⟨base.localNext _, base.footprints _⟩

theorem grid_pid (p : Params) (sms : Nat) (w : CellWrites)
    (a : Agent) (c : Cta) (active : ((launch p sms w).start a).isSome)
    (cta : a.cta? = some c) : c.pid.length = (launch p sms w).gridRank c.rank := by
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · cases Option.some.inj cta; rfl
  · cases Option.some.inj cta; rfl
  · cases Option.some.inj cta; rfl
  · cases Option.some.inj cta; rfl
  · simp [launch, withRoutes, start, hn, launch_start_none_of_role p w hn] at active

theorem grid_groups {a : Agent} {pc : PC} {s h t k}
    (emit : ((launch p sms w).program a).next pc s = .emitGroup h t k) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  obtain ⟨actor, rfl⟩ := singleton emit
  refine ⟨Or.inl rfl, ?_⟩
  intro x hx
  obtain rfl := List.mem_singleton.mp hx
  rw [actor]
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

#axiomsClean program_owner
/--
info: Trust assumptions used by program_owner:
  none
-/
#guard_msgs in
#print_trust_assumptions program_owner

#axiomsClean program_local
/--
info: Trust assumptions used by program_local:
  none
-/
#guard_msgs in
#print_trust_assumptions program_local

#axiomsClean grid_pid
/--
info: Trust assumptions used by grid_pid:
  none
-/
#guard_msgs in
#print_trust_assumptions grid_pid

#axiomsClean grid_groups
/--
info: Trust assumptions used by grid_groups:
  none
-/
#guard_msgs in
#print_trust_assumptions grid_groups

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
