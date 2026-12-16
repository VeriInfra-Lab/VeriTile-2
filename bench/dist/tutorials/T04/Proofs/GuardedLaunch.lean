import bench.dist.tutorials.T04.Proofs.GuardedRest

/-! # The two-rank K6 guarded launch (#1452)

Only the CTA cursor changes. Hosts, launch geometry, reach, initial counts
and writers are those of the whole launch. Unreachable source cursors
without a local, actor-valid register-only suffix stop without issuing. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

open Classical
open private idle isFence from bench.dist.tutorials.T04.Proofs.WholeLaunch
open private sameLocal_symm from VeriTile.Staging.Dist.TritonDistProgram
open private readOnlySeg_footprintSound from bench.dist.tutorials.T04.Proofs.HostReturnGrid

def LocalSuffix (q : Route 2) (σ : DistState) (k : KCursor) : Prop :=
  ∃ R, Rest q σ k R ∧ ∀ x ∈ R, x.actor.within (agentOf q)

theorem LocalSuffix.move {q : Route 2} {σ τ : DistState} {k : KCursor}
    (h : LocalSuffix q σ k) (loc : DistState.SameLocal (agentOf q) σ τ) : LocalSuffix q τ k := by
  obtain ⟨R, rest, within⟩ := h
  exact ⟨R, rest.move loc, within⟩

def resumeSeg (q : Route 2) (k : KCursor) : Segment where
  agent := agentOf q
  run σ := if LocalSuffix q σ k then (localSeg q k).run σ else some σ
  reads σ := if LocalSuffix q σ k then (localSeg q k).reads σ else ∅
  writes σ := if LocalSuffix q σ k then (localSeg q k).writes σ else ∅

def wrap (q : Route 2) : Next KCursor → Next PC
  | .finish => .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => .done)
  | .emitGroup h t k =>
    if Bool.true && isFence h && t.isEmpty then .emitGroup h t (fun vs => .quiet (k vs))
    else .emitGroup h t (fun vs => .src (k vs))

def resumeNext (q : Route 2) (k : KCursor) (σ : DistState) : Next PC :=
  if LocalSuffix q σ k then wrap q ((agentProgramLocal (args q)).next k σ) else .finish

theorem resume_eq {q : Route 2} {σ : DistState} {k : KCursor}
    (h : LocalSuffix q σ k) : AtState (resumeSeg q k) (localSeg q k) σ := by
  constructor <;> simp [resumeSeg, h]

theorem resume_sound (q : Route 2) (k : KCursor) : (resumeSeg q k).FootprintSound := by
  apply by_selection
  intro σ
  by_cases ok : LocalSuffix q σ k
  · obtain ⟨_, rest, _⟩ := id ok
    obtain ⟨_, _, hp⟩ := rest_prepared rest Bool.true
    refine ⟨_, Segment.ofStmts_footprintSound_of_cta (cta_of q) _,
      rfl, (resume_eq ok).trans (prepared_eq rest.1 hp), ?_⟩
    intro τ mem loc
    rw [(resume_eq ok).reads] at mem
    exact (resume_eq (ok.move loc)).trans (prepared_move rest.1 hp mem loc).1
  · refine ⟨_, readOnlySeg_footprintSound (agentOf q) ∅, rfl, ?_, ?_⟩
    · constructor <;> simp [resumeSeg, ok]
    · intro τ _ loc
      have bad : ¬ LocalSuffix q τ k := fun h => ok (h.move (sameLocal_symm loc))
      constructor <;> simp [resumeSeg, bad]

theorem resume_local {q : Route 2} {k : KCursor} {σ τ : DistState}
    (mem : DistState.AgreesOn ((resumeSeg q k).reads σ) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ) : resumeNext q k σ = resumeNext q k τ := by
  by_cases ok : LocalSuffix q σ k
  · obtain ⟨_, rest, _⟩ := id ok
    obtain ⟨_, _, hp⟩ := rest_prepared rest Bool.true
    rw [(resume_eq ok).reads] at mem
    simp only [resumeNext, if_pos ok, if_pos (ok.move loc), (prepared_move rest.1 hp mem loc).2]
  · have bad : ¬ LocalSuffix q τ k := fun h => ok (h.move (sameLocal_symm loc))
    simp [resumeNext, ok, bad]

def guardedCta (c : Bool) (q : Route 2) : AgentProgram PC where
  segment
    | .src k => if k = (body c 2).start then guardedStage c q else resumeSeg q k
    | _ => idle (agentOf q)
  next
    | .src k, σ => if k = (body c 2).start then guardedNext c q σ else resumeNext q k σ
    | .quiet k, _ => .emitGroup (quietWait c q) [] (fun _ => .src k)
    | _, _ => .finish

theorem cta_local (c : Bool) (q : Route 2) : (guardedCta c q).NextLocal := by
  intro pc σ τ mem loc
  cases pc with
  | src k =>
    by_cases start : k = (body c 2).start
    · simp only [guardedCta, if_pos start] at *
      exact guardedNext_local mem loc
    · simp only [guardedCta, if_neg start] at *
      exact resume_local mem loc
  | _ => rfl

theorem cta_sound (c : Bool) (q : Route 2) (pc : PC) :
    ((guardedCta c q).segment pc).FootprintSound := by
  cases pc with
  | src k =>
    simp only [guardedCta]
    split
    · exact guardedStage_sound _ _
    · exact resume_sound _ _
  | _ => exact readOnlySeg_footprintSound (agentOf q) ∅

theorem cta_single {c : Bool} {q : Route 2} {pc : PC} {σ : DistState} {h t k}
    (hn : (guardedCta c q).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor.within (agentOf q) := by
  cases pc with
  | src j =>
    simp only [guardedCta] at hn
    split at hn
    · by_cases ok : guardAccepts c q σ
      · obtain ⟨bank, count, mst, rows, recv, x, R, k', τ, eq, _, next, _⟩ := stage_script ok
        have head : x = GridCompleted.Params.arrive q := by
          have := congrArg List.head? eq
          cases c <;> exact (Option.some.inj this).symm
        subst x
        simp only [guardedNext, if_pos ok, next] at hn
        split at hn <;> cases hn <;> exact ⟨rfl, rfl⟩
      · simp [guardedNext, ok] at hn
    · by_cases ok : LocalSuffix q σ j
      · simp only [resumeNext, if_pos ok] at hn
        obtain ⟨R, rest, within⟩ := ok
        cases R with
        | nil =>
          rw [rest_finish rest] at hn
          cases hn
          exact ⟨rfl, rfl⟩
        | cons x R =>
          obtain ⟨_, _, _, next, _⟩ := rest_step rest
          simp only [next, wrap] at hn
          split at hn <;> cases hn <;> exact ⟨rfl, within _ (List.mem_cons_self ..)⟩
      · simp [resumeNext, ok] at hn
  | quiet j => cases hn; exact ⟨rfl, rfl⟩
  | _ => cases hn

variable (c : Bool) (bank roundCount : Nat) (sizes : Nat → Nat → Nat)
  (reach : ShmemReach) (w : CellWrites)

/-- Local cursor, guarded staging, issuer quiet and B3(b) exit, W = 2. -/
def guardedLaunch : Launch PC :=
  { wholeL Bool.true c bank roundCount sizes reach w with
    program := fun a =>
      match GridCompleted.Params.agentRoute 2 a with
      | some q => guardedCta c q
      | none => (wholeL Bool.true c bank roundCount sizes reach w).program a }

local notation "G" => guardedLaunch c bank roundCount sizes reach w

theorem guarded_owner (q : Route 2) : (G).program (Delivered.owner q) = guardedCta c q := by
  simp only [guardedLaunch, GridCompleted.Params.agentRoute_owner]

theorem guarded_host (d : Fin 2) :
    (G).program (HostReturnGrid.hostActor d) = hostProgram (projQ Bool.true c bank roundCount sizes) d := by
  simp only [guardedLaunch, HostReturnGrid.agentRoute_hostActor, w_host]

theorem guarded_other {a : Agent} (ha : GridCompleted.Params.agentRoute 2 a = none)
    (hd : HostReturnGrid.hostRank 2 a = none) :
    (G).program a = ⟨fun _ => idle a, fun _ _ => .finish⟩ := by
  simp only [guardedLaunch, ha]
  change (launch (projQ Bool.true c bank roundCount sizes) reach w).program a = _
  simp only [launch, projQ, geom, ha, hd]

theorem guarded_local (a : Agent) : ((G).program a).NextLocal := by
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨ha, hd⟩
  · rw [guarded_owner]; exact cta_local _ _
  · rw [guarded_host]; intro pc σ τ _ _; cases pc <;> rfl
  · rw [guarded_other _ _ _ _ _ _ ha hd]; exact fun _ _ _ _ _ => rfl

theorem guarded_footprints (a : Agent) (pc : PC) : (((G).program a).segment pc).FootprintSound := by
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨ha, hd⟩
  · rw [guarded_owner]; exact cta_sound _ _ _
  · rw [guarded_host]
    cases pc with
    | host n =>
      simp only [hostProgram]
      split
      · exact readOnlySeg_footprintSound _ _
      · exact readOnlySeg_footprintSound _ _
    | _ => exact readOnlySeg_footprintSound _ _
  · rw [guarded_other _ _ _ _ _ _ ha hd]; exact readOnlySeg_footprintSound _ _

theorem guarded_pid (a : Agent) (b : Cta) (h : ((G).start a).isSome)
    (hb : a.cta? = some b) : b.pid.length = (G).gridRank b.rank := by
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨ha, hd⟩
  · cases hb; rfl
  · cases hb
  · change ((wholeL Bool.true c bank roundCount sizes reach w).start a).isSome at h
    rw [(start_other ha hd).1] at h
    cases h

theorem guarded_single {a : Agent} {pc : PC} {σ : DistState} {h t k}
    (hn : ((G).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧ h.actor.within a := by
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨ha, hd⟩
  · rw [guarded_owner] at hn; exact cta_single hn
  · rw [guarded_host] at hn
    cases pc with
    | host n =>
      simp only [hostProgram] at hn
      split at hn
      next x hx =>
        have : x = HostReturnGrid.hostJoin 2 d := List.mem_singleton.mp (List.mem_of_getElem? hx)
        subst x
        cases hn
        exact ⟨rfl, rfl⟩
      next => cases hn
    | _ => cases hn
  · rw [guarded_other _ _ _ _ _ _ ha hd] at hn; cases hn

#axiomsClean guarded_local
#axiomsClean guarded_footprints
#axiomsClean guarded_pid
#axiomsClean guarded_single
#print_trust_assumptions guarded_single

end
end VeriTile.Bench.T04.WholeLaunch
