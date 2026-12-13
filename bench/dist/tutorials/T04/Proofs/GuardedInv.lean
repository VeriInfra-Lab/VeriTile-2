import bench.dist.tutorials.T04.Proofs.GuardedLive

/-! # K6 arbitrary-state preservation (#1452)

The invariant tracks a local script per CTA. Other programs cannot change
the script, including while the CTA is waiting. A transfer completion
cannot introduce a phase-counter write. No capacity, rank-count or writer
rank-preservation assumption is used. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

namespace Guard
open GridCompleted.Params (agentRoute)
open HostReturnGrid (hostRank hostActor)
open private deliverMemory bumpMem from VeriTile.Dist.Exec

def NoPhase (os : List Outstanding) : Prop :=
  ∀ o ∈ os, mark (.complete o.transfer) = Bool.false

def NonThread (a : Agent) := ∀ b g t, a ≠ .thread b g t

structure Inv (c : Bool) (s : Config PC) : Prop where
  live : ∀ q : Route 2, Live c q s.mem s.trace (s.pc (agentOf q))
  off : ∀ a, agentRoute 2 a = none → slice a s.trace = []
  other : ∀ a, agentRoute 2 a = none → hostRank 2 a = none → s.pc a = none
  host : ∀ d : Fin 2, ∀ x xs k, s.pc (hostActor d) = some (.waiting x xs k) →
    x = HostReturnGrid.hostJoin 2 d ∧ xs = []
  pending : NoPhase s.pending
  path : ∀ o ∈ s.history, ∀ a, o.program? = some a → Actor a o.owner ∧ NonThread a

variable {c : Bool} {bank roundCount : Nat} {sizes : Nat → Nat → Nat}
  {reach : ShmemReach} {w : CellWrites} {σ : DistState} {s : Config PC}
local notation "G" => guardedLaunch c bank roundCount sizes reach w

theorem initial : Inv c ((G).initial σ) where
  live q := by
    change Live c q σ [] (((wholeL Bool.true c bank roundCount sizes reach w).start
      (Delivered.owner q)).map VeriTile.Dist.Cursor.ready)
    rw [w_start_owner]
    exact .ready (.pre rfl)
  off _ _ := rfl
  other a ha hd := by
    change ((wholeL Bool.true c bank roundCount sizes reach w).start a).map _ = _
    rw [(start_other ha hd).1]; rfl
  host d x xs k h := by
    simp only [Launch.initial] at h
    cases e : (G).start (hostActor d) <;> simp [e] at h
  pending _ h := by cases h
  path _ h := by cases h

theorem Inv.not_thread (inv : Inv c s) {a : Agent} {u} (atA : s.pc a = some u) : NonThread a := by
  intro b g t eq
  subst a
  rw [inv.other _ rfl rfl] at atA
  cases atA

theorem Inv.add (inv : Inv c s) {a : Agent} {u} (atA : s.pc a = some u)
    {o : Occurrence} (own : o.program? = some a) (legal : Actor a o.owner) :
    ∀ y ∈ s.history ++ [o], ∀ b, y.program? = some b → Actor b y.owner ∧ NonThread b := by
  intro y hy b hb
  rcases List.mem_append.mp hy with hy | hy
  · exact inv.path y hy b hb
  cases List.mem_singleton.mp hy
  cases own.symm.trans hb
  exact ⟨legal, inv.not_thread atA⟩

theorem Inv.other_update (inv : Inv c s) {a : Agent} {u} (atA : s.pc a = some u)
    (v : Option (VeriTile.Dist.Cursor PC)) :
    ∀ b, agentRoute 2 b = none → hostRank 2 b = none → Function.update s.pc a v b = none := by
  intro b hb hd
  have h := inv.other b hb hd
  by_cases eq : b = a
  · subst b; rw [h] at atA; cases atA
  · rwa [Function.update_of_ne eq]

theorem Inv.segment (inv : Inv c s) {a pc mem} (atA : s.pc a = some (.ready pc))
    (owner : (((G).program a).segment pc).agent = a)
    (run : (((G).program a).segment pc).run s.mem = some mem) :
    Inv c { s with
      mem := mem
      history := s.history ++ [.segment a ((((G).program a).segment pc).reads s.mem)
        ((((G).program a).segment pc).writes s.mem)]
      pc := Function.update s.pc a ((((G).program a).next pc s.mem).cursor) } where
  live q := by
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?,
      List.filterMap_nil, List.append_nil]
    have live := inv.live q
    by_cases eq : agentOf q = a
    · subst a
      rw [atA] at live
      rw [Function.update_self, show (G).program (agentOf q) = guardedCta c q from guarded_owner ..]
      rw [show (G).program (agentOf q) = guardedCta c q from guarded_owner ..] at run
      cases live with
      | ready h => exact h.advance run
    · rw [Function.update_of_ne eq]
      obtain ⟨b, hb⟩ := ((guarded_footprints c bank roundCount sizes reach w a pc).confined _ _ run).1
      rw [owner] at hb
      exact live.move (by rw [hb]; exact DistState.sameLocal_setView_ne _ eq _) rfl
  off b hb := by
    simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, Occurrence.event?,
      List.filterMap_nil, List.append_nil]
    exact inv.off b hb
  other := inv.other_update atA _
  host d x xs k h := by
    dsimp only at h
    by_cases eq : hostActor d = a
    · subst a
      rw [Function.update_self, guarded_host] at h
      cases pc with
      | host n =>
        simp only [hostProgram] at h
        split at h
        next e he =>
          have he' : e = HostReturnGrid.hostJoin 2 d := List.mem_singleton.mp (List.mem_of_getElem? he)
          subst e
          cases h
          exact ⟨rfl, rfl⟩
        next => cases h
      | _ => cases h
    · rw [Function.update_of_ne eq] at h
      exact inv.host d x xs k h
  pending := inv.pending
  path := inv.add atA rfl (Or.inl rfl)

private theorem local_bump (writer : CellWrites) (m : DistState) (b : Bump) (old : Nat) (a : Agent) :
    DistState.SameLocal a m (bumpMem writer m b old) := by
  unfold bumpMem
  split
  · exact writer.local_frame ..
  · rfl

private theorem local_fold (writer : CellWrites) (a : Agent) :
    ∀ (xs : List (Addr × MemCell)) (m : DistState),
      DistState.SameLocal a m (xs.foldl (fun z p => writer.put z p.1 p.2) m)
  | [], _ => rfl
  | _ :: xs, _ => sameLocal_trans (writer.local_frame ..) (local_fold writer a xs _)

private theorem local_delivery (writer : CellWrites) (m : Machine) (o : Outstanding)
    (b : Bump) (old : Nat) (a : Agent) :
    DistState.SameLocal a m.mem (deliverMemory writer m o b old) := by
  unfold deliverMemory
  exact sameLocal_trans (local_fold writer a _ _) (local_bump writer _ _ _ a)

theorem Inv.deliver (inv : Inv c s) {pre post o} (pending : s.pending = pre ++ o :: post)
    (b : Bump) (old : Nat) (writer : CellWrites) :
    Inv c { s with
      mem := deliverMemory writer s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hm := inv.pending o (by rw [pending]; simp)
  have eq (a : Agent) :
      slice a ((s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event?) =
      slice a s.trace := by
    simp [slice, select, Machine.trace, Occurrence.event?, hm]
  refine ⟨fun q => (inv.live q).move (local_delivery writer _ o b old _) (eq _),
    fun a ha => (eq _).trans (inv.off a ha), inv.other, inv.host, ?_, ?_⟩
  · intro z hz
    apply inv.pending
    rw [pending]
    exact (List.mem_append.mp hz).elim (List.mem_append_left _) fun h =>
      List.mem_append_right _ (List.mem_cons_of_mem _ h)
  · intro y hy a ha
    rcases List.mem_append.mp hy with hy | hy
    · exact inv.path y hy a ha
    cases List.mem_singleton.mp hy
    cases ha

theorem fire_facts {l : Launch PC} {a : Agent} {m : Machine} {x : Emission} {mem pending v}
    (legal : Legal a x) (before : NoPhase m.pending)
    (fire : Fire l m x mem pending v) :
    NoPhase pending ∧ ∀ b, DistState.SameLocal b m.mem mem := by
  cases fire with
  | store | update | discardAdd => exact ⟨before, fun _ => l.cells.local_frame ..⟩
  | bump => exact ⟨before, local_bump l.cells _ _ _⟩
  | initiate a t =>
    refine ⟨?_, fun _ => rfl⟩
    intro o ho
    rcases List.mem_cons.mp ho with rfl | ho
    · exact legal.put t rfl
    · exact before o ho
  | _ => exact ⟨before, fun _ => rfl⟩

#axiomsClean Inv.segment
#axiomsClean Inv.deliver
#axiomsClean fire_facts
end Guard

end
end VeriTile.Bench.T04.WholeLaunch
