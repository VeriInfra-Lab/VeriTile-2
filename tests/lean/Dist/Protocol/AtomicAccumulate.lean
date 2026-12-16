/- S6.5 (#64). Audit of the atomic-accumulation theorem and its negative
example: the same two increments of `twoCTAs`, each split into a separate load
and a store of the loaded value plus the increment, lose an update on an actual
complete schedule. This holds for every access mode, including atomic loads and
stores, so the indivisible update of the atomic body is what the theorem needs. -/
import VeriTile.Staging.Dist.ProtocolSpec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Tests.AtomicAccumulate
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)

#axiomsClean AtomicAccumulation.atomicAccumulation_correct
#print_trust_assumptions AtomicAccumulation.atomicAccumulation_correct

private def first : Agent := .cta ⟨0, [0]⟩
private def second : Agent := .cta ⟨0, [1]⟩
private noncomputable def target : Addr := AtomicAccumulation.twoCTAs.target

/-- Program points of the split variant: before the load, after it (holding the
value read), and finished. -/
inductive Pc where
  | start
  | read (v : MemCell)
  | done

private def afterLoad : List (Option MemCell) → Pc
  | [some v] => .read v
  | _ => .done

private noncomputable def loadE (m : Mode) (a : Agent) : Emission :=
  ⟨a, .access .load target m, .noValue⟩

private noncomputable def storeE (m : Mode) (a : Agent) (v : MemCell) : Emission :=
  ⟨a, .access .store target m, .store
    (AtomicAccumulation.add (if a = first then 2 else 3) v)⟩

/-- Each member loads the target, then stores the loaded value plus its increment. -/
noncomputable def lossy (m : Mode) : Launch Pc where
  program a := ⟨fun _ => idleSegment a, fun pc _ => match pc with
    | .start => .emitGroup (loadE m a) [] afterLoad
    | .read v => .emitGroup (storeE m a v) [] (fun _ => .done)
    | .done => .finish⟩
  start a := if a = first ∨ a = second then some .start else none
  symm _ := true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := Examples.writes

private theorem own (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem accessible (m : Mode) (a : Agent) (e : Event)
    (h : ∀ k p n, (k, p, n) ∈ e.accesses → p = target) :
    e.AccessibleBy (lossy m).symm a := by
  intro k p n mem
  rw [h k p n mem]
  cases a <;> simp [target, AtomicAccumulation.twoCTAs, AccessibleAt, Accessible, Agent.rankOf, lossy]

private theorem free (c : Config Pc) (clean : ∀ x ∈ c.trace, ∀ t, x.2 ≠ .initiate t) (p : Addr) :
    ¬ InFlight c.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    simp [clean x hx t]
  simp [Transfer.pending, hz] at pos

/-- Both members read the initial 0 before either stores. Every member
finishes, no transfer is pending, and the target ends at 3, not the sum 5. -/
theorem lostUpdate (m : Mode) :
    let s := Examples.exampleState.putCell target (.real 0)
    ∃ f, Run (lossy m) ((lossy m).initial s)
      [.agent first, .agent first, .agent second, .agent second, .agent first,
       .agent first, .agent second, .agent second, .agent first, .agent second] f ∧
      Complete f ∧ f.mem.cell target = .real 3 ∧
      f.mem.cell target ≠ .real (AtomicAccumulation.twoCTAs.total 0) := by
  intro s
  have ne : first ≠ second := by decide
  have clean {c : Config Pc} (h : ∀ x ∈ c.trace, ∀ t, x.2 ≠ .initiate t) (p : Addr) :
      ¬ InFlight c.trace p := free c h p
  have segOk (a : Agent) (pc : Pc) (σ : DistState) (tr : Trace) :
      ∀ p, p ∈ (((lossy m).program a).segment pc).reads σ ∪ (((lossy m).program a).segment pc).writes σ →
        AccessibleAt (lossy m).symm a p ∧ ¬ InFlight tr p := by
    simp [lossy, idleSegment]
  refine ⟨?f, ?run, ?complete, ?both⟩
  case run =>
    refine .cons (.segment (pc := .start) (by simp [s, Launch.initial, lossy]) rfl rfl
      (segOk _ _ _ _) rfl) ?_
    refine .cons (.fire (h := loadE m first) (t := []) (k := afterLoad)
      (by simp [Function.update, lossy, Next.cursor]) (by simpa [loadE] using own first)
      (.cons (accessible m _ _ (fun _ _ _ h => by simp [loadE, Event.accesses] at h; simp [h]))
        (fun _ p _ _ => clean (by simp [Machine.trace, Occurrence.event?, Launch.initial]) p)
        (by simp [PendingFence, Launch.initial]) (.load _ _ _) (.nil _))) ?_
    refine .cons (.segment (pc := .start)
      (by simp [s, Function.update, ne.symm, Launch.initial, lossy]) rfl rfl (segOk _ _ _ _) rfl) ?_
    refine .cons (.fire (h := loadE m second) (t := []) (k := afterLoad)
      (by simp [Function.update, lossy, Next.cursor]) (by simpa [loadE] using own second)
      (.cons (accessible m _ _ (fun _ _ _ h => by simp [loadE, Event.accesses] at h; simp [h]))
        (fun _ p _ _ => clean (by simp [Machine.trace, Occurrence.event?, Launch.initial, loadE]) p)
        (by simp [PendingFence, Launch.initial]) (.load _ _ _) (.nil _))) ?_
    refine .cons (.segment (pc := .read (.real 0))
      (by simp [s, Function.update, ne, afterLoad, Launch.initial]) rfl rfl (segOk _ _ _ _) rfl) ?_
    refine .cons (.fire (h := storeE m first (.real 0)) (t := []) (k := fun _ => .done)
      (by simp [Function.update, lossy, Next.cursor]) (by simpa [storeE] using own first)
      (.cons (accessible m _ _ (fun _ _ _ h => by simp [storeE, Event.accesses] at h; simp [h]))
        (fun _ p _ _ => clean (by simp [Machine.trace, Occurrence.event?, Launch.initial, loadE]) p)
        (by simp [PendingFence, Launch.initial]) (.store _ _ _ _) (.nil _))) ?_
    refine .cons (.segment (pc := .read (.real 0))
      (by simp [s, Function.update, ne.symm, afterLoad, Launch.initial]) rfl rfl (segOk _ _ _ _) rfl) ?_
    refine .cons (.fire (h := storeE m second (.real 0)) (t := []) (k := fun _ => .done)
      (by simp [Function.update, lossy, Next.cursor]) (by simpa [storeE] using own second)
      (.cons (accessible m _ _ (fun _ _ _ h => by simp [storeE, Event.accesses] at h; simp [h]))
        (fun _ p _ _ => clean
          (by simp [Machine.trace, Occurrence.event?, Launch.initial, loadE, storeE]) p)
        (by simp [PendingFence, Launch.initial]) (.store _ _ _ _) (.nil _))) ?_
    refine .cons (.segment (pc := .done) (by simp [Function.update, ne]) rfl rfl
      (segOk _ _ _ _) rfl) ?_
    refine .cons (.segment (pc := .done) (by simp [Function.update, ne.symm]) rfl rfl
      (segOk _ _ _ _) rfl) ?_
    exact .nil _
  case complete =>
    refine ⟨?_, by simp [Launch.initial]⟩
    intro a
    by_cases h1 : a = first
    · subst h1; simp [Function.update, ne, lossy, Next.cursor]
    by_cases h2 : a = second
    · subst h2; simp [Function.update, ne.symm, lossy, Next.cursor]
    simp [Function.update, h1, h2, Launch.initial, lossy]
  case both =>
    refine ⟨by simp [lossy, Examples.writes, AtomicAccumulation.add, ne.symm], ?_⟩
    norm_num [lossy, Examples.writes, AtomicAccumulation.add, ne.symm,
      AtomicAccumulation.twoCTAs_total]
    intro bad
    have impossible := congrArg MemCell.realPayload bad
    norm_num at impossible

end VeriTile.Tests.AtomicAccumulate
