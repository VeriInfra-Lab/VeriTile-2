import bench.dist.tutorials.T04.Proofs.GuardedTrace

/-! # Preservation of a K6 CTA's remaining barrier script (#1452)

A failed guard terminates without an event. An accepted guard commits to
its own script, independent of every other route's inputs. The issuer quiet
and B3(b) exit are silent in the barrier projection. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

namespace Guard
open private isFence from bench.dist.tutorials.T04.Proofs.WholeLaunch

inductive Ready (c : Bool) (q : Route 2) (σ : DistState) (tr : Trace) : PC → Prop
  | pre (empty : slice (agentOf q) tr = []) : Ready c q σ tr (.src (body c 2).start)
  | src {k R} (rest : Rest q σ k R) (fits : Fits q tr R) : Ready c q σ tr (.src k)
  | quiet {k R} (rest : Rest q σ k R) (fits : Fits q tr R) : Ready c q σ tr (.quiet k)
  | done (finished : Fits q tr []) : Ready c q σ tr .done

inductive Live (c : Bool) (q : Route 2) (σ : DistState) (tr : Trace) :
    Option (VeriTile.Dist.Cursor PC) → Prop
  | ready {pc} (ok : Ready c q σ tr pc) : Live c q σ tr (some (.ready pc))
  | fire {x pc} (legal : Legal (agentOf q) x) (pref : slice (agentOf q) tr <+: script q)
      (after : Ready c q σ (tr ++ [event x]) pc) :
      Live c q σ tr (some (.waiting x [] (fun _ => pc)))
  | stop (pref : slice (agentOf q) tr <+: script q) : Live c q σ tr none

variable {c : Bool} {q : Route 2} {σ τ : DistState} {tr us : Trace} {pc : PC}
  {cur : Option (VeriTile.Dist.Cursor PC)}

theorem Ready.move (h : Ready c q σ tr pc) (loc : DistState.SameLocal (agentOf q) σ τ)
    (eq : slice (agentOf q) us = slice (agentOf q) tr) : Ready c q τ us pc := by
  cases h with
  | pre empty => exact .pre (eq.trans empty)
  | src rest fit => exact .src (rest.move loc) (fit.move eq)
  | quiet rest fit => exact .quiet (rest.move loc) (fit.move eq)
  | done fit => exact .done (fit.move eq)

theorem Live.move (h : Live c q σ tr cur) (loc : DistState.SameLocal (agentOf q) σ τ)
    (eq : slice (agentOf q) us = slice (agentOf q) tr) : Live c q τ us cur := by
  cases h with
  | ready ok => exact .ready (ok.move loc eq)
  | stop pref => exact .stop (eq ▸ pref)
  | fire legal pref after =>
    exact .fire legal (by rwa [eq]) (after.move loc (by rw [slice_append, eq, slice_append]))

theorem Live.prefix_of (h : Live c q σ tr cur) : slice (agentOf q) tr <+: script q := by
  cases h with
  | fire _ pref _ | stop pref => exact pref
  | ready ok =>
    cases ok with
    | pre empty => rw [empty]; exact ⟨_, rfl⟩
    | src _ fit | quiet _ fit | done fit => exact fit.prefix_of

private theorem issued {x : Emission} {R : List Emission} {k : KCursor}
    (fit : Fits q tr (x :: R)) (rest : Rest q τ k R) :
    Live c q τ tr (wrap q (.emitGroup x [] (fun _ => k))).cursor := by
  simp only [wrap]
  split
  · exact .fire fit.legal fit.prefix_of (.quiet rest fit.tail)
  · exact .fire fit.legal fit.prefix_of (.src rest fit.tail)

theorem Ready.advance (h : Ready c q σ tr pc)
    (run : ((guardedCta c q).segment pc).run σ = some τ) :
    Live c q τ tr ((guardedCta c q).next pc σ).cursor := by
  cases h with
  | pre empty =>
    simp only [guardedCta, ↓reduceIte] at run ⊢
    by_cases ok : guardAccepts c q σ
    · obtain ⟨bank, count, mst, rows, recv, x, R, k, τ', eq, result, next, rest⟩ := stage_script ok
      cases result.symm.trans run
      have fit := Fits.source q tr empty c bank count mst rows recv
      rw [eq] at fit
      simp only [guardedNext, if_pos ok, next]
      exact issued fit rest
    · simp only [guardedNext, if_neg ok]
      exact .stop (by rw [empty]; exact ⟨_, rfl⟩)
  | @src k R rest fit =>
    have ne := (rest_prepared rest c).1
    have good : LocalSuffix q σ k := ⟨_, rest, fun _ hx => (fit.1 _ hx).within⟩
    simp only [guardedCta, if_neg ne, resumeNext, if_pos good] at run ⊢
    rw [(resume_eq good).run] at run
    cases R with
    | nil =>
      rw [rest_finish rest]
      have exit : Legal (agentOf q) (HostReturnGrid.ctaExit q) :=
        ⟨Or.inl rfl, fun _ => rfl, fun _ e => by cases e⟩
      exact .fire exit fit.prefix_of (.done (fit.silent exit rfl).tail)
    | cons x R =>
      obtain ⟨k', τ', result, next, rest'⟩ := rest_step rest
      cases result.symm.trans run
      rw [next]
      exact issued fit rest'
  | quiet rest fit =>
    cases run
    have quiet : Legal (agentOf q) (quietWait c q) :=
      ⟨Or.inl rfl, fun _ => rfl, fun _ e => by cases e⟩
    exact .fire quiet fit.prefix_of (.src rest (fit.silent quiet rfl).tail)
  | done fit => exact .stop fit.prefix_of

#axiomsClean Ready.advance
#axiomsClean Live.move
#print_trust_assumptions Ready.advance
end Guard

end
end VeriTile.Bench.T04.WholeLaunch
