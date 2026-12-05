import bench.dist.tutorials.T01.Proofs.SourceProgress
import bench.dist.tutorials.T01.Proofs.ConsumerOutput

namespace VeriTile.Tests.Tutorial01SourceProgress
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed VeriTile.Bench.T01.Fixed.Execution
open VeriTile.Bench.T01.Fixed.Generations VeriTile.Bench.T01.Fixed.SourceProgress

private def roster : List CTA :=
  (List.finRange 2).flatMap fun pe => (List.finRange 20).map fun pid => (pe,pid)

private def producers_ := roster.filter (fun q => q.2.val < producers)
private def consumers_ := roster.filter (fun q => producers ≤ q.2.val)

example : roster.length=40 ∧ producers_.length=32 ∧ consumers_.length=8 := by decide

private theorem actor_at (q : CTA) : actor (initialTurn q.1 q.2).1 (initialTurn q.1 q.2).2 = ctaAgent q := by
  rcases q with ⟨p,i⟩
  fin_cases p <;> fin_cases i <;> rfl
private theorem start_value (q : CTA) :
    threshold (initialTurn q.1 q.2).2 = if q.2.val<producers then 0 else 1 := by
  rcases q with ⟨p,i⟩
  fin_cases p <;> fin_cases i <;> rfl

private theorem after_read {s : Config Cursor} {r dst k ct v} (clear : ∀ p, ¬ InFlight s.trace p) :
    ∀ p, ¬ InFlight (resumed s (actor dst k) (waitAt r dst k) ct v).trace p := by
  intro p
  simpa [resumed,Machine.trace,Occurrence.event?,InFlight,Transfer.pending,List.countP_append,waitAt,firstWait] using clear p

private def Parked (r : DL.WaitReading) (s : Config Cursor) (q : CTA) :=
  ∃ ct, s.pc (ctaAgent q) = some (.waiting (firstEmission r q) [] ct)

private theorem fire_producers (r : DL.WaitReading) (w : CellWrites) (s : Config Cursor)
    (qs : List CTA) (distinct : qs.Nodup) (selected : ∀ q∈qs,q.2.val<producers)
    (parked : ∀ q∈qs, Parked r s q)
    (words : ∀ dst pos, (s.mem.cell (signal dst pos)).readAs .nat = some 0)
    (clear : ∀ p, ¬ InFlight s.trace p) :
    ∃ last, Run (hostLaunch r w) s (parkChoices qs) last ∧ last.mem=s.mem ∧ last.pending=s.pending ∧
      last.history=s.history++qs.map (fun q => Occurrence.issued (ctaAgent q) (firstEmission r q)) ∧
      (∀ q∈qs, ∀ ct, s.pc (ctaAgent q)=some (.waiting (firstEmission r q) [] ct) →
        last.pc (ctaAgent q)=some (.ready (ct [some (.of .nat 0)]))) ∧
      (∀ a, a∉qs.map ctaAgent → last.pc a=s.pc a) := by
  induction qs generalizing s with
  | nil => exact ⟨s,.nil _,rfl,rfl,by simp,by simp,by simp⟩
  | cons q rest ih =>
    obtain ⟨away,nd⟩ := List.nodup_cons.mp distinct
    obtain ⟨ct,pc⟩ := parked q (by simp)
    let dst := (initialTurn q.1 q.2).1
    let k := (initialTurn q.1 q.2).2
    let mid := resumed s (ctaAgent q) (firstEmission r q) ct 0
    have base : threshold k=0 := (start_value q).trans (if_pos (selected q (by simp)))
    have word : (s.mem.cell (signal dst (position k))).readAs .nat=some (threshold k) := base ▸ words _ _
    have step_ : step (hostLaunch r w) s (.agent (ctaAgent q)) mid := by
      have cur : s.pc (actor dst k)=some (.waiting (waitAt r dst k) [] ct) := by rw [actor_at]; exact pc
      have h := fire_word r w s dst k word (clear _) ct cur
      rw [actor_at,base] at h
      exact h
    have ne (t : CTA) (in_ : t∈rest) : ctaAgent t≠ctaAgent q := by
      intro same
      have e := cta_injective same
      exact away (e ▸ in_)
    have other (a : Agent) (different : a≠ctaAgent q) : mid.pc a=s.pc a := Function.update_of_ne different _ _
    have waiting (t : CTA) (in_ : t∈rest) : Parked r mid t := by
      obtain ⟨c,h⟩ := parked t (by simp [in_])
      exact ⟨c,(other _ (ne t in_)).trans h⟩
    have still : ∀ p, ¬ InFlight mid.trace p := by
      have h := after_read (dst:=dst) (k:=k) (r:=r) (ct:=ct) (v:=0) clear
      rw [actor_at] at h; exact h
    obtain ⟨f,run,mem,pn,hist,done_,frame⟩ := ih mid nd (fun t ht => selected t (by simp [ht])) waiting words still
    refine ⟨f,.cons step_ run,mem,pn,?_,?_,?_⟩
    · rw [hist]; simp [mid,resumed,List.append_assoc]
    · intro t in_ ct' prev
      rcases List.mem_cons.mp in_ with rfl|h
      · have no : ctaAgent t∉rest.map ctaAgent := by
          intro member; obtain ⟨u,mu,eq⟩ := List.mem_map.mp member; exact ne u mu eq
        rw [frame _ no]
        rw [pc] at prev; cases prev
        exact Function.update_self _ _ _
      · apply done_ t h ct'; exact (other _ (ne t h)).trans prev
    · intro a absent
      simp only [List.map_cons,List.mem_cons,not_or] at absent
      exact (frame _ absent.2).trans (other _ absent.1)

/-- Park the entire real host grid, then resume every producer's actual
source continuation under EQ or GE. All eight consumers stay parked waiting
for the first publication. No signal or payload is written in these 72 steps. -/
theorem launch_wave (r : DL.WaitReading) :
    let l := hostLaunch r ConsumerOutput.physicalWriter
    ∃ mid last, Run l (l.initial hostState) (parkChoices roster) mid ∧
      Run l mid (parkChoices producers_) last ∧
      (∀ p, last.mem.cell p=hostState.cell p) ∧
      (∀ q∈producers_, ∃ ct, mid.pc (ctaAgent q)=some (.waiting (firstEmission r q) [] ct) ∧
        last.pc (ctaAgent q)=some (.ready (ct [some (.of .nat 0)]))) ∧
      (∀ q∈consumers_, Parked r last q ∧ ¬∃ m os v, Fire l last.toMachine (firstEmission r q) m os v) := by
  dsimp only
  let l := hostLaunch r ConsumerOutput.physicalWriter
  have init : Run l (l.initial hostState) [] (l.initial hostState) := .nil _
  obtain ⟨mid,park_,trace_,_,cell,pcs,_⟩ := park_many r (show ConsumerOutput.physicalWriter.put=DistState.putCell by rfl)
    init roster (by decide) (by simp)
  have words (dst pos : Nat) : (mid.mem.cell (signal dst pos)).readAs .nat=some 0 := by
    rw [cell]; rfl
  have clear : ∀ p, ¬ InFlight mid.trace p := by rw [trace_]; simp [Launch.initial,Machine.trace,InFlight,Transfer.pending]
  obtain ⟨last,fire_,mem,_,_,done_,frame⟩ := fire_producers r ConsumerOutput.physicalWriter mid producers_
    (by decide) (fun q h => (List.mem_filter.mp h).2 |> of_decide_eq_true)
    (fun q h => pcs q (List.mem_filter.mp h).1) words clear
  refine ⟨mid,last,park_,fire_,fun p => mem ▸ cell p,?_,?_⟩
  · intro q member
    obtain ⟨ct,prev⟩ := pcs q (List.mem_filter.mp member).1
    exact ⟨ct,prev,done_ q member ct prev⟩
  · intro q member
    have other : ctaAgent q∉producers_.map ctaAgent := by
      intro in_
      obtain ⟨t,prod_,same⟩ := List.mem_map.mp in_
      obtain rfl := cta_injective same
      have hp : t.2.val < producers := of_decide_eq_true (List.mem_filter.mp prod_).2
      have hc : producers ≤ t.2.val := of_decide_eq_true (List.mem_filter.mp member).2
      omega
    obtain ⟨ct,prev⟩ := pcs q (List.mem_filter.mp member).1
    refine ⟨⟨ct,(frame _ other).trans prev⟩,?_⟩
    rintro ⟨m,os,v,h⟩
    unfold firstEmission waitAt firstWait at h
    cases h with
    | wait a c cmp n mode old read enabled =>
      change (last.mem.cell (signal (initialTurn q.1 q.2).1 (position (initialTurn q.1 q.2).2))).readAs .nat=some old at read
      rw [mem,words] at read
      have zero := Option.some.inj read
      subst old
      have hi : producers≤q.2.val := of_decide_eq_true (List.mem_filter.mp member).2
      rw [start_value,if_neg (by omega)] at enabled
      cases r <;> simp [waitCmp,Cmp.holds] at enabled

/-- The least outstanding later-turn lemma has an actual initial instance:
after all forty CTAs have parked, PE0/PID0 can acquire PE1 word 0. -/
theorem first_frontier_read (r : DL.WaitReading) :
    let l := hostLaunch r ConsumerOutput.physicalWriter
    ∃ mid ct, Run l (l.initial hostState) (parkChoices roster) mid ∧
      step l mid (.agent (actor 1 0)) (resumed mid (actor 1 0) (waitAt r 1 0) ct 0) ∧
      mid.pc (actor 1 0)=some (.waiting (waitAt r 1 0) [] ct) := by
  dsimp only
  let l := hostLaunch r ConsumerOutput.physicalWriter
  have init : Run l (l.initial hostState) [] (l.initial hostState) := .nil _
  obtain ⟨mid,park_,trace_,_,cells,pcs,_⟩ := park_many r (show ConsumerOutput.physicalWriter.put=DistState.putCell by rfl)
    init roster (by decide) (by simp)
  obtain ⟨ct,pc⟩ := pcs (0,0) (by decide)
  have represented : Represents 1 mid.toMachine (fun _ => 0) := by
    intro p _
    change (mid.mem.cell (signal 1 p)).readAs .nat=_
    rw [cells]; rfl
  have clear : ¬ InFlight mid.trace (signal 1 (position 0)) := by
    rw [trace_]; simp [Launch.initial,Machine.trace,InFlight,Transfer.pending]
  exact ⟨mid,ct,park_,fire_frontier r _ mid 1 _ 0 represented (by intro k h; omega) (by change ¬ (0:Nat)<0; decide)
    clear ct pc,pc⟩

#axiomsClean first_frontier_read

example := launch_wave .eq
example := launch_wave .ge

#axiomsClean launch_wave
#print_trust_assumptions launch_wave
end VeriTile.Tests.Tutorial01SourceProgress
