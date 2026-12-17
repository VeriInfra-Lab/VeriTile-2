import bench.dist.moe.all_to_all_single_2d.Proofs.GridAccess
import bench.dist.moe.all_to_all_single_2d.Proofs.GridStreamOrder
import bench.dist.moe.all_to_all_single_2d.Proofs.GridLocalSafety

/-! #1472. Single repaired D1 grid at positive SM count, including
several puts by one CTA. Split conflicts as in SingleCall.drf, using
physical issuer membership and actual counted waits. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

set_option maxHeartbeats 3200000 in
theorem drf (p : Params) (sms : Nat) (pos : 0 < sms) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    DRF (launch p sms w) init := by
  intro sched f run race
  obtain ⟨i, j, x, y, q, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩ := race
  rcases classify_access run hi hax with
    ⟨d₁, rfl, ⟨rfl, rfl, hq1⟩ | ⟨rfl, rfl, hq1⟩⟩ |
    ⟨d₁, rfl, rfl, rfl, rfl⟩ |
    ⟨d₁, rfl, rfl, rfl, rfl⟩ |
    ⟨s₁, d₁, pid₁, st₁, rfl, t₁, ⟨rfl, rfl, idx₁, hidx₁, rfl⟩ | ⟨rfl, rfl, idx₁, hidx₁, rfl⟩⟩
  · -- The compact copy reads its rank's receive slots.
    obtain ⟨s', r', hr', col', hcol', rfl⟩ := hq1
    rcases classify_access run hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, pid₂, st₂, rfl, t₂, ⟨rfl, rfl, idx₂, hidx₂, heq⟩ | ⟨rfl, rfl, _, _, _⟩⟩
    · rcases hwr with h | h <;> cases h
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [recvAddr, regAddr] at this
    · have := congrArg Addr.region heq; simp [recvAddr, HostBarrier.midMarker] at this
    · rcases hwr with h | h <;> cases h
    · -- `copyAll(d₁)` at `i` < `delivery(s₂, d₂)` at `j`: impossible because delivery < copyAll!
      have hcellEq : recvAddr d₁ ((s'.val * p.M + r') * p.H + col') = p.recvCell s' d₁ (r' * p.H + col') := by
        simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
      have hk1 : r' * p.H + col' < p.count s' d₁ * p.H :=
        lt_of_lt_of_le (show r' * p.H + col' < (r' + 1) * p.H by rw [Nat.succ_mul]; omega)
          (Nat.mul_le_mul_right p.H hr')
      rw [hcellEq] at heq
      obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hk1 hidx₂ heq
      have ⟨hltRev, _⟩ := delivery_copy_order hFresh hOrder run (q := p.recvCell s' d₁ idx₂) rfl t₂ pos ⟨_, ⟨s', r', hr', col', hcol', rfl⟩⟩ hj hi
      omega
    · rcases hwr with h | h <;> cases h
  · -- x: copyAll write to `"output"` on `d₁`
    obtain ⟨s', r', hr', col', hcol', rfl⟩ := hq1
    rcases classify_access run hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, pid₂, st₂, rfl, t₂, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [regAddr, recvAddr] at this
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotHB (.single ⟨_, _, hi, hj, hlt, Or.inl ⟨copyAgentOf d₁, rfl, rfl⟩⟩)
    · have := congrArg Addr.region heq; simp [regAddr, HostBarrier.midMarker] at this
    · have := congrArg Addr.region heq; simp [regAddr, HostBarrier.midMarker] at this
    · have := congrArg Addr.region heq; simp [regAddr, Params.recvCell, recvAddr] at this
    · have := congrArg Addr.region heq; simp [regAddr, Params.sendCell, sendAddr] at this
  · -- x: `midProxy d₁` atomic GPU release on `midMarker d₁`
    rcases classify_access run hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, pid₂, st₂, rfl, t₂, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [HostBarrier.midMarker, recvAddr] at this
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [HostBarrier.midMarker, regAddr] at this
    · have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, midProxyOf, HostBarrier.midProxy, Agent.rankOf])
    · have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, midProxyOf, HostBarrier.midProxy, copyAgentOf, HostBarrier.copyAgent, Agent.rankOf])
    · have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.recvCell, recvAddr] at this
    · have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.sendCell, sendAddr] at this
  · -- x: `copyAgent d₁` atomic GPU acquire on `midMarker d₁`
    rcases classify_access run hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, pid₂, st₂, rfl, t₂, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · rcases hwr with h | h <;> cases h
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [HostBarrier.midMarker, regAddr] at this
    · have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, midProxyOf, HostBarrier.midProxy, copyAgentOf, HostBarrier.copyAgent, Agent.rankOf])
    · rcases hwr with h | h <;> cases h
    · have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.recvCell, recvAddr] at this
    · rcases hwr with h | h <;> cases h
  · -- x: the physical issuer's delivery store to `recvCell s₁ d₁ idx₁`
    rcases classify_access run hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, pid₂, st₂, rfl, t₂, ⟨rfl, rfl, idx₂, hidx₂, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · -- The delivery precedes the copy on this rank.
      have hneCopy : (p.copyAllReads d₂).Nonempty := ⟨_, hq2⟩
      obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      have ⟨_, hhb⟩ := delivery_copy_order hFresh hOrder run (q := p.recvCell s₁ d₁ idx₁) rfl t₁ pos hneCopy hi hj
      exact hnotHB hhb
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, regAddr] at this
    · have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, HostBarrier.midMarker] at this
    · have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, HostBarrier.midMarker] at this
    · obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hidx₁ hidx₂ heq
      exact no_second_write cap run hlt hi hj t₁ t₂ idx₁ hidx₁
    · have := congrArg Addr.region heq; simp [Params.recvCell, Params.sendCell, recvAddr, sendAddr] at this
  · -- x: the physical issuer's delivery load of `sendCell s₁ d₁ idx₁`
    rcases classify_access run hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, pid₂, st₂, rfl, t₂, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, _⟩⟩
    · rcases hwr with h | h <;> cases h
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, regAddr] at this
    · have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, HostBarrier.midMarker] at this
    · rcases hwr with h | h <;> cases h
    · have := congrArg Addr.region heq; simp [Params.sendCell, Params.recvCell, sendAddr, recvAddr] at this
    · rcases hwr with h | h <;> cases h

/-- The same judgments as wide_correct, including runs of the
strided model with fewer physical issuers than destinations. -/
theorem grid_correct (p : Params) (sms : Nat) (pos : 0 < sms)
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
  have race := Grid.drf p sms pos cap width w init fresh order
  have progress := can_complete (sms := sms) (w := w) cap fresh
  have safe : Safe (launch p sms w) init :=
    ⟨sound p sms w cap width, race, fun _ _ run => no_fault pos run fresh⟩
  obtain ⟨cs, g, run, done⟩ := progress [] _ (.nil _)
  exact ⟨rfl, safe.1, race, safe.2.2, fun _ _ r => barriers_admitted p sms w init r,
    progress, ⟨cs,g,run,done,race cs g run⟩,
    safe, fun _ _ r complete => post cap width pos r fresh complete⟩

#axiomsClean drf
/--
info: Trust assumptions used by drf:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions drf

#axiomsClean grid_correct
/--
info: Trust assumptions used by grid_correct:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions grid_correct

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
