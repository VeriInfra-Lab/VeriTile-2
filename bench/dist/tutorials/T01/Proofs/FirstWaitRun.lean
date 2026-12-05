import bench.dist.tutorials.T01.Proofs.SourceProgress
import bench.dist.tutorials.T01.Proofs.ConsumerOutput

/-! Recover the first physical wait and its returned value from the actual choices
of a compiled two-rank T01 run under either signed wait reading. -/

namespace VeriTile.Bench.T01.Fixed.SourceProgress
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open Generations Execution
noncomputable local instance : DecidableEq Choice := Classical.decEq _

private theorem split_first {l : Launch P} {s f : Config P} {cs : Schedule} (a : Agent)
    (run : Run l s cs f) (present : Choice.agent a ∈ cs) :
    ∃ pre post x y, cs = pre ++ .agent a :: post ∧ Choice.agent a ∉ pre ∧
      Run l s pre x ∧ step l x (.agent a) y ∧ Run l y post f := by
  induction run with
  | nil => simp at present
  | @cons s mid f c cs st tail ih =>
    by_cases h : c = .agent a
    · subst c; exact ⟨[],cs,s,mid,rfl,by simp,.nil _,st,tail⟩
    · have later := (List.mem_cons.mp present).resolve_left (Ne.symm h)
      obtain ⟨pre,post,x,y,shape,first,visited,turn,rest⟩ := ih later
      exact ⟨c::pre,post,x,y,congrArg (c :: ·) shape,by simp [Ne.symm h,first],
        .cons st visited,turn,rest⟩

private theorem same_segment {l : Launch P} {s t u : Config P} {a : Agent} {pc : P}
    (ready : s.pc a = some (.ready pc)) (x : step l s (.agent a) t)
    (y : step l s (.agent a) u) : t = u := by
  cases x with
  | segment ax cx _ _ sx =>
    rw [ready] at ax
    cases ax
    cases cx
    cases y with
    | segment ay cy _ _ sy =>
      rw [ready] at ay
      cases ay
      cases cy
      rw [sx] at sy
      cases sy
      rfl
    | fire ay _ _ => simp [ready] at ay
  | fire ax _ _ => simp [ready] at ax


private theorem at_start (r : DL.WaitReading) (q : CTA) :
    ((hostLaunch r ConsumerOutput.physicalWriter).initial hostState).pc (ctaAgent q) =
      some (.ready (body 2 q.1).start) := by
  change (if q.1.val < 2 ∧ q.2.val < producers+consumers then some _ else none).map _ = _
  rw [if_pos ⟨q.1.isLt,q.2.isLt⟩]; rfl

private theorem read_when_fired (r : DL.WaitReading) (q : CTA) (s f : Config Cursor)
    (k : List (Option MemCell) → Cursor)
    (parked : s.pc (ctaAgent q) = some (.waiting (firstEmission r q) [] k))
    (actual : step (hostLaunch r ConsumerOutput.physicalWriter) s (.agent (ctaAgent q)) f) :
    let turn := initialTurn q.1 q.2
    ∃ v, (s.mem.cell (signal turn.1 (position turn.2))).readAs .nat = some v ∧
      (waitCmp r).holds v (threshold turn.2) ∧
      f = resumed s (ctaAgent q) (firstEmission r q) k v := by
  dsimp only
  cases actual with
  | segment pc _ _ _ _ => simp [parked] at pc
  | fire waiting _ fire =>
    rw [parked] at waiting
    cases waiting
    cases fire with
    | cons _ _ _ h tail =>
      unfold firstEmission waitAt firstWait at h
      cases h with
      | wait _ _ _ _ _ v read ok =>
        cases tail
        exact ⟨v, read, ok, rfl⟩

/-- Two cuts in the actual schedule: the first choice for the CTA prepares its
source wait; its second choice reads the physical word into the continuation. -/
def FirstWaitRun (r : DL.WaitReading) (q : CTA) (choices : Schedule) (final : Config Cursor) : Prop :=
    let l := hostLaunch r ConsumerOutput.physicalWriter
    let a := ctaAgent q
    let e := firstEmission r q
    let t := initialTurn q.1 q.2
    ∃ pre middle post x y z k v,
      choices = pre ++ .agent a :: middle ++ .agent a :: post ∧
      .agent a ∉ pre ∧ .agent a ∉ middle ∧
      Run l (l.initial hostState) pre x ∧ step l x (.agent a) y ∧
      y.pc a = some (.waiting e [] k) ∧ Run l y middle z ∧
      (z.mem.cell (signal t.1 (position t.2))).readAs .nat = some v ∧
      (waitCmp r).holds v (threshold t.2) ∧
      step l z (.agent a) (resumed z a e k v) ∧ Run l (resumed z a e k v) post final

/-- Recover the first two choices of a fixed-source CTA from any interleaving,
as soon as it exits or has been selected twice. -/
theorem first_wait_of_run (r : DL.WaitReading) (q : CTA) {choices final}
    (run : Run (hostLaunch r ConsumerOutput.physicalWriter)
       ((hostLaunch r ConsumerOutput.physicalWriter).initial hostState) choices final)
    (advanced : final.pc (ctaAgent q) = none ∨ 2 ≤ choices.count (.agent (ctaAgent q))) :
    FirstWaitRun r q choices final := by
  unfold FirstWaitRun
  dsimp only
  let a := ctaAgent q
  have writer : ConsumerOutput.physicalWriter.put = DistState.putCell := rfl
  have member : Choice.agent a ∈ choices := by
    by_contra none
    have h := (unscheduled writer a run none).1
    rcases advanced with retired|scheduled
    · rw [at_start r q,retired] at h
      contradiction
    · change 2 ≤ choices.count (.agent a) at scheduled
      simp [List.count_eq_zero_of_not_mem none] at scheduled
  obtain ⟨pre,rest,x,y,cs,no,history,take_,tail⟩ := split_first a run member
  have entry := (unscheduled writer a history no).1.symm.trans (at_start r q)
  obtain ⟨y',k,other,pc,_,_,_,_⟩ := fresh_can_park r writer history q.1 q.2 no
  obtain rfl := same_segment entry take_ other
  have twice : Choice.agent a ∈ rest := by
    by_contra missing
    have h := (unscheduled writer a tail missing).1
    change y.pc (ctaAgent q)=some (.waiting (firstEmission r q) [] k) at pc
    rcases advanced with retired|scheduled
    · rw [pc,retired] at h
      contradiction
    · change 2 ≤ choices.count (.agent a) at scheduled
      simp [cs,List.count_append,List.count_eq_zero_of_not_mem no,List.count_eq_zero_of_not_mem missing] at scheduled
  obtain ⟨middle,post,z,f,cs',no',inter,fire,last⟩ := split_first a tail twice
  have park := (unscheduled writer a inter no').1.symm.trans pc
  obtain ⟨v,read,ok,eqn⟩ := read_when_fired r q z f k park fire
  subst f
  exact ⟨pre,middle,post,x,y,z,k,v,by simp [cs,cs',a,List.append_assoc],no,no',history,take_,pc,inter,read,ok,fire,last⟩

/-- Every completed run of the two-rank fixed source contains such a firing
for each of its forty CTAs under either signed wait reading. No committed run of
the whole fixed source reaches `Complete final` yet. The committed producer and
consumer prefixes instantiate `first_wait_of_run` by selecting the CTA twice. -/
theorem completed_first_wait (r : DL.WaitReading) (q : CTA) {choices final}
    (run : Run (hostLaunch r ConsumerOutput.physicalWriter)
       ((hostLaunch r ConsumerOutput.physicalWriter).initial hostState) choices final)
    (done_ : Complete final) : FirstWaitRun r q choices final :=
  first_wait_of_run r q run (.inl (done_.1 _))

#axiomsClean first_wait_of_run
#axiomsClean completed_first_wait
#print_trust_assumptions completed_first_wait
end VeriTile.Bench.T01.Fixed.SourceProgress
