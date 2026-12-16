import VeriTile.Dist.FiniteRuns
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer

/-! #1786. Finite prefixes of the D5 scaled compiled consumer.
All choices count, including a group firing. A nonzero CTA skips six
stages per chunk. The common bound also covers the polling CTA. -/

namespace VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Dist
open private cursorStage list_sum_lt_of_le_and_exists_lt from bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
open private fixedGroup_not_initiate from bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer

variable {P : Nat} {hP : 0 < P} {two : Bool} {w : CellWrites}
  {s f : Config (ScaledPC two)}

private def slots (P : Nat) : List Agent :=
  (List.finRange 2).flatMap fun r => (List.finRange P).map (cta r)

private def legal : Option (Cursor (ScaledPC two)) → Prop
  | some (.waiting h t k) =>
    t = [] ∧ (∀ tr, h.event ≠ .initiate tr) ∧
      ∀ vs, cursorStage (some (.waiting h t k)) < cursorStage (some (.ready (k vs)))
  | _ => True

private def tracked (P : Nat) (s : Config (ScaledPC two)) :=
  s.pending = [] ∧
  ∀ a, s.pc a ≠ none → a ∈ slots P ∧ legal (s.pc a)

private def remaining (P : Nat) (s : Config (ScaledPC two)) :=
  ((slots P).map (fun a => finalStage two - cursorStage (s.pc a))).sum

private theorem initial_count (hP : 0 < P) (two : Bool) (w : CellWrites) (init : DistState) :
    let s := (scaledLaunch P hP two w).initial init
    tracked P s ∧ remaining P s = 2 * P * (16 * chunkCount two + 1) := by
  intro s
  have mem (a : Agent) : a ∈ slots P ↔ ∃ (r : Fin 2) (p : Fin P), a = cta r p := by
    simp [slots,eq_comm]
  have starts (a) (m : a ∈ slots P) : s.pc a = some (.ready .start) := by
    obtain ⟨r,p,rfl⟩ := (mem a).mp m
    simp [s,Launch.initial,scaledLaunch_start_cta]
  constructor
  · refine ⟨rfl,?_⟩
    intro a live
    have m : a ∈ slots P := by
      apply (mem a).mpr
      apply (scaledLaunch_start_iff P hP two w a).mp
      cases h : (scaledLaunch P hP two w).start a <;> simp [s,Launch.initial,h] at live ⊢
    exact ⟨m,by rw [starts a m]; trivial⟩
  · unfold remaining
    have eq : (slots P).map (fun a => finalStage two - cursorStage (s.pc a)) =
        (slots P).map (fun _ => finalStage two) := by
      apply List.map_congr_left
      intro a m
      rw [starts a m]
      rfl
    rw [eq]
    simp [slots,finalStage,List.sum_replicate,two_mul]

private theorem active_lt (cur : Cursor (ScaledPC two)) :
    cursorStage (some cur) < finalStage two := by
  cases cur with
  | ready pc =>
    cases pc with
    | start => simp [cursorStage,finalStage]
    | inChunk ch stage =>
      have := ch.isLt
      cases stage <;> simp only [cursorStage,finalStage] <;> omega
  | waiting h t k =>
    simp only [cursorStage]
    cases k [] with
    | start => simp [finalStage]
    | inChunk ch stage =>
      have := ch.isLt
      cases stage <;> simp only [finalStage] <;> omega

/-- The compiled segment either finishes or emits one event with a
strictly later stage. Its continuation ignores the event's return value. -/
private theorem later_segment {pc : ScaledPC two} {mem out : DistState} {r : Fin 2} {p : Fin P}
    (ok : (((scaledLaunch P hP two w).program (cta r p)).segment pc).run mem = some out) :
    let next := (((scaledLaunch P hP two w).program (cta r p)).next pc mem).cursor
    legal next ∧ cursorStage (some (.ready pc)) < cursorStage next := by
  obtain ⟨act,guard,_⟩ := scaled_segment_preserves_guard ok
  rw [scaled_prog_next_of_guard (hP := hP) (w := w) act guard]
  cases cut : fixedGroup P two r p pc with
  | none => exact ⟨trivial,active_lt (.ready pc)⟩
  | some g =>
    refine ⟨⟨rfl,fixedGroup_not_initiate cut,?_⟩,?_⟩
    · intro vs
      cases pc with
      | start => exact Nat.lt_succ_self _
      | inChunk ch stage =>
        cases stage <;> simp only [fixedCont] <;> (try split) <;> simp [cursorStage]
    · cases pc with
      | start => exact Nat.lt_succ_self _
      | inChunk ch stage =>
        cases stage <;> simp only [fixedGroup] at cut <;>
          (try split at cut) <;> try cases cut
        all_goals simp [fixedCont,Next.cursor,cursorStage, *] <;> omega

private theorem replace_slot (hs : tracked P s) (a : Agent)
    (live : s.pc a ≠ none) (frame : ∀ b, b ≠ a → f.pc b = s.pc b)
    (legalNext : legal (f.pc a)) (pend : f.pending = [])
    (later : cursorStage (s.pc a) < cursorStage (f.pc a)) :
    tracked P f ∧ remaining P f < remaining P s := by
  have slot := (hs.2 a live).1
  have strict : finalStage two - cursorStage (f.pc a) < finalStage two - cursorStage (s.pc a) := by
    obtain ⟨cur,eq⟩ := Option.ne_none_iff_exists'.mp live
    rw [eq] at later ⊢
    have := active_lt cur
    omega
  refine ⟨⟨pend,?_⟩,list_sum_lt_of_le_and_exists_lt _ _ _ ?_ ⟨a,slot,strict⟩⟩
  · intro b hb
    by_cases e : b = a
    · subst b; exact ⟨slot,legalNext⟩
    rw [frame b e] at hb ⊢
    exact hs.2 b hb
  · intro b _
    by_cases e : b = a
    · subst b; exact strict.le
    rw [frame b e]

private theorem step_bound {ch} (hs : tracked P s)
    (st : step (scaledLaunch P hP two w) s ch f) :
    tracked P f ∧ remaining P f < remaining P s := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    obtain ⟨r,_,hr⟩ := List.mem_flatMap.mp (hs.2 a (by simp [atPC])).1
    obtain ⟨p,_,rfl⟩ := List.mem_map.mp hr
    obtain ⟨ok,lt⟩ := later_segment success
    apply replace_slot hs (cta r p) (by simp [atPC])
    · exact fun b e => Function.update_of_ne e _ _
    · simp only [Function.update_self]; exact ok
    · exact hs.1
    · simp only [Function.update_self,atPC]; exact lt
  | @fire a h t k final vs atPC owned events =>
    have law := (hs.2 a (by simp [atPC])).2
    rw [atPC] at law
    obtain ⟨rfl,noInit,lt⟩ := law
    apply replace_slot hs a (by simp [atPC])
    · exact fun b e => Function.update_of_ne e _ _
    · simp only [Function.update_self]; trivial
    · cases events with
      | cons _ _ _ one tail =>
        cases tail
        cases one <;> first | exact hs.1 | exact (noInit _ rfl).elim
    · simp only [Function.update_self,atPC]; exact lt vs
  | deliver outstanding => simp [hs.1] at outstanding

/-- Every finite prefix, without an initialization or progress assumption.
The two ranks have at most sixteen stages per chunk and a terminal segment
for each of their P consumer CTAs. -/
theorem scaled_steps {init : DistState} {cs : Schedule}
    (run : Run (scaledLaunch P hP two w) ((scaledLaunch P hP two w).initial init) cs f) :
    cs.length ≤ 2 * P * (16 * chunkCount two + 1) := by
  refine Run.length_le_of_decreasing (fun s n => tracked P s ∧ remaining P s = n) ?_
    run (initial_count hP two w init)
  rintro s _ c t ⟨hs,rfl⟩ st
  obtain ⟨ht,lt⟩ := step_bound hs st
  exact ⟨_,lt,ht,rfl⟩

#axiomsClean initial_count
#print_trust_assumptions initial_count
#axiomsClean active_lt
#print_trust_assumptions active_lt
#axiomsClean later_segment
#print_trust_assumptions later_segment
#axiomsClean replace_slot
#print_trust_assumptions replace_slot
#axiomsClean step_bound
#print_trust_assumptions step_bound
#axiomsClean scaled_steps
#print_trust_assumptions scaled_steps

end VeriTile.Bench.MoeReduceAR.ScaledConsumer

namespace VeriTile.Bench.MoeReduceAR.ScaledRawTransfer
open VeriTile.Dist VeriTile.Bench.MoeReduceAR.ScaledConsumer

/-- The raw compiled source preserves the same schedule bound via the
existing backward simulation. Its rank-preserving writer and valid
initialization premises are exactly the ones used for replay. -/
theorem scaledSource_steps {P : Nat} {hP : 0 < P} {two : Bool} {w : CellWrites}
    {inp : Inputs P two} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledValidInit P two inp init) {cs f}
    (run : Run (scaledSourceLaunch P hP two w)
      ((scaledSourceLaunch P hP two w).initial init) cs f) :
    cs.length ≤ 2 * P * (16 * chunkCount two + 1) := by
  obtain ⟨_,localRun,_⟩ := scaledSource_sim_backward P hP two w hw hv run
  exact scaled_steps localRun

#axiomsClean scaledSource_steps
#print_trust_assumptions scaledSource_steps

end VeriTile.Bench.MoeReduceAR.ScaledRawTransfer
