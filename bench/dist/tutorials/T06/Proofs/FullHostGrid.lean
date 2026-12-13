import bench.dist.tutorials.T06.Proofs.FullHostReach

/-! Unsigned #1536, stage 1. A scheduler extension of FullHost at its
fixed geometry. The final K14 launch runs all 16 CTAs per rank in the same schedule. -/
namespace VeriTile.Bench.T06.FullHost.Expanded
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 LocalReduction
open private signed_word from bench.dist.tutorials.T06.Proofs.SourceStages
open private issued_history from bench.dist.tutorials.T06.Proofs.FullHostMasked
noncomputable section
variable {w : CellWrites} {s t : Config Nat} {f : Nat → Nat} {x : Inputs}

def Settled (t u : Config Nat) (a : Reader) : Prop :=
  u.pc a.actor = none ∧ ∀ b, t.pc b = none → u.pc b = none

theorem Joined.finish (p : Joined s t f) (w : CellWrites) (a : Reader)
    (h : t.pc a.actor = some (.ready 1)) :
    ∃ cs u g, Run (launch w) t cs u ∧ Joined s u g ∧ Settled t u a := by
  refine ⟨_,_,_,.cons (readyStep w a 1 h) (.nil _),
    p.passive (.idle a.actor) (.inl rfl),by simp only [Function.update_self]; rfl,?_⟩
  intro b hb
  have ne : b ≠ a.actor := by intro eq; rw [eq,h] at hb; contradiction
  simpa only [Function.update_of_ne ne] using hb

theorem Joined.finishWait (p : Joined s t f) (inv : Inv Bool.false x w s) (a : Reader)
    (h : t.pc a.actor = some (waiting a)) (release : 16 ≤ stageOf s (.proxy a.rank)) :
    ∃ cs u g, Run (launch w) t cs u ∧ Joined s u g ∧ Settled t u a := by
  have p' := p.passive (.acquire a.actor (FourStream.marker a.rank) rfl rfl)
    (x := a) (c := some (.ready 1)) (.inr (.inr (.inr rfl)))
  obtain ⟨_,_,_,r,j,done_,stable⟩ := p'.finish w a (by simp)
  refine ⟨_,_,_,.cons (p.fireWait inv a h release) r,j,done_,?_⟩
  intro b hb
  have ne : b ≠ a.actor := by intro eq; rw [eq,h] at hb; contradiction
  exact stable b (by simpa only [Function.update_of_ne ne] using hb)

theorem Joined.finishOne (p : Joined s t f) (inv : Inv Bool.false x w s) (a : Reader)
    (complete_ : Complete s) :
    ∃ cs u g, Run (launch w) t cs u ∧ Joined s u g ∧ Settled t u a := by
  have release : 16 ≤ stageOf s (.proxy a.rank) := by
    let rl := Role.proxy a.rank
    have pc := inv.lin.pcRole rl
    rw [complete_.1] at pc
    have done_ := cursorAt_inj rl (inv.lin.bound rl) (le_refl _) (pc.symm.trans (cursorAt_done rl).symm)
    change 16 ≤ stageOf s rl
    rw [done_]
    change 16 ≤ 17
    decide
  rcases p.allowed a with h | h | h | h
  · exact ⟨_,_,_,.nil _,p,h,fun _ eq => eq⟩
  · have p' := p.passive (.idle a.actor) (x := a) (c := some (waiting a)) (.inr (.inr (.inl rfl)))
    obtain ⟨_,_,_,r,j,done_,stable⟩ := p'.finishWait inv a (by simp) release
    refine ⟨_,_,_,.cons (readyStep w a 0 h) r,j,done_,?_⟩
    intro b hb
    have ne : b ≠ a.actor := by intro eq; rw [eq,h] at hb; contradiction
    exact stable b (by simpa only [Function.update_of_ne ne] using hb)
  · exact p.finishWait inv a h release
  · exact p.finish w a h

def allReaders : List Reader :=
  (List.finRange 4).flatMap fun r => (List.finRange 15).map (Reader.mk r)

theorem reader_mem (a : Reader) : a ∈ allReaders := by
  exact List.mem_flatMap.mpr ⟨a.rank,List.mem_finRange _,
    List.mem_map.mpr ⟨a.index,List.mem_finRange _,rfl⟩⟩

theorem Joined.sweep (p : Joined s t f) (inv : Inv Bool.false x w s) (done_ : Complete s)
    (xs : List Reader) :
    ∃ cs u g, Run (launch w) t cs u ∧ Joined s u g ∧
      (∀ a ∈ xs, u.pc a.actor = none) ∧ (∀ b, t.pc b = none → u.pc b = none) := by
  induction xs generalizing t f with
  | nil => exact ⟨_,_,_,.nil _,p,by simp,fun _ h => h⟩
  | cons a xs ih =>
    obtain ⟨_,_,_,r,p',ha,stable⟩ := p.finishOne inv a done_
    obtain ⟨_,_,_,r',p'',rest,stable'⟩ := ih p'
    refine ⟨_,_,_,appendRun r r',p'',?_,fun b hb => stable' b (stable b hb)⟩
    intro b hb
    rcases List.mem_cons.mp hb with rfl | in_
    · exact stable' _ ha
    · exact rest _ in_

/-- At any prefix, finish the old agents in the same scheduler and
then drain any remaining reader cursors. No fairness hypothesis. -/
theorem full_deadlock_free (x : Inputs) (w : CellWrites) (ambient : DistState) :
    CanCompleteFromEveryPrefix (launch w) (setup x ambient) := by
  intro cs t run
  obtain ⟨_,s,f,r,p⟩ := (Joined.init w _).projectRun run
  obtain ⟨_,v,rest,hv⟩ := FullHost.full_deadlock_free Bool.false x w ambient _ _ r
  obtain ⟨_,_,r',j⟩ := p.liftRun rest
  obtain ⟨_,u,g,r'',j',done_,_⟩ := j.sweep (inv_reachable (appendRun r rest)) hv allReaders
  refine ⟨_,u,appendRun r' r'',?_,?_⟩
  · intro a
    cases h : readerOf a with
    | none => exact (j'.old h).symm.trans (hv.1 _)
    | some z => rw [← actor_reader h]; exact done_ _ (reader_mem z)
  · intro o ho
    rw [j'.pend] at ho
    obtain ⟨v,hv',rfl⟩ := List.mem_map.mp ho
    exact hv.2 v hv'

theorem full_completes (x : Inputs) (w : CellWrites) (ambient : DistState) :
    Completes (launch w) (setup x ambient) := by
  obtain ⟨cs,t,run,h⟩ := full_deadlock_free x w ambient _ _ (.nil _)
  exact ⟨cs,t,run,h,full_drf x w ambient _ _ run⟩

theorem full_judgment (x : Inputs) (w : CellWrites) (ambient : DistState) :
    ImplementsAll (launch w) (setup x ambient)
      (fun f => (∀ r, readBF16 (f.mem.cell (FinalFour.output r)) = some (SignedOutputs.result x r)) ∧
        SerialCopy.flagsZero f.mem) ∧
    CanCompleteFromEveryPrefix (launch w) (setup x ambient) ∧
    Completes (launch w) (setup x ambient) := by
  refine ⟨⟨⟨full_sound w,full_drf x w ambient,full_no_fault x w ambient⟩,?_⟩,
    full_deadlock_free x w ambient, full_completes x w ambient⟩
  intro cs u run done_
  obtain ⟨_,_,_,r,p⟩ := (Joined.init w _).projectRun run
  rw [p.mem]
  exact FullHost.full_post Bool.false x w ambient _ _ r (p.complete done_)

theorem full_s7 (x : Inputs) (w : CellWrites) (ambient : DistState)
    (value : Fin 4 → Fin 4 → Rat) (finite : ∀ q r, (x q r).toRat? = some (value q r))
    (inner : SignedOutputs.LocalExact value) (outer : SignedOutputs.NodeExact value) :
    ImplementsAll (launch w) (setup x ambient)
      (fun f => (∀ r, SignedOutputs.observation f r = some (SignedOutputs.reference value r)) ∧
        SerialCopy.flagsZero f.mem) ∧
    CanCompleteFromEveryPrefix (launch w) (setup x ambient) ∧
    Completes (launch w) (setup x ambient) := by
  obtain ⟨⟨safe,post⟩,live,complete_⟩ := full_judgment x w ambient
  refine ⟨⟨safe,fun cs f run done_ => ?_⟩,live,complete_⟩
  obtain ⟨word,flags⟩ := post cs f run done_
  exact ⟨fun r => signed_word finite inner outer r f (word r),flags⟩

/-- The reader acquired the rank-local marker and then ran its empty
source segment in this very history. -/
def Fired (a : Reader) (h : History) : Prop :=
  ∃ pre post, h = pre ++ .segment a.actor ∅ ∅ :: post ∧ .issued a.actor (markerWait a) ∈ pre

private def Seen (a : Reader) (pc : Option (Cursor Nat)) (h : History) : Prop :=
  pc = some (.ready 0) ∨ pc = some (waiting a) ∨
    (pc = some (.ready 1) ∧ .issued a.actor (markerWait a) ∈ h) ∨ (pc = none ∧ Fired a h)

private theorem seen_append {a pc h} (p : Seen a pc h) (ys) : Seen a pc (h ++ ys) := by
  rcases p with st | wait | ⟨ok,mem⟩ | ⟨done_,pre,post,rfl,mem⟩
  · exact .inl st
  · exact .inr (.inl wait)
  · exact .inr (.inr (.inl ⟨ok,List.mem_append.mpr (.inl mem)⟩))
  · exact .inr (.inr (.inr ⟨done_,pre,post ++ ys,by simp,mem⟩))

private theorem seen_step {a c} (p : Seen a (s.pc a.actor) s.history) (st : step (launch w) s c t) :
    Seen a (t.pc a.actor) t.history := by
  cases st with
  | @segment b pc seg m atPC code _ _ _ =>
    by_cases eq : a.actor = b
    · subst eq
      rw [(starts w a).2] at code ⊢
      subst seg
      obtain ⟨_,rd,wr⟩ := Joined.readerSegment_idle a pc s.mem
      simp only [Function.update_self,rd,wr]
      rw [atPC] at p
      rcases p with st | wait | ⟨ok,mem⟩ | ⟨bad,_⟩
      · cases st; exact .inr (.inl rfl)
      · cases wait
      · cases ok; exact .inr (.inr (.inr ⟨rfl,s.history,[],rfl,mem⟩))
      · cases bad
    · simp only [Function.update_of_ne eq]
      exact seen_append p _
  | @fire b h tail k m vs atPC _ gr =>
    rw [issued_history gr]
    by_cases eq : a.actor = b
    · subst b
      simp only [Function.update_self]
      rw [atPC] at p
      rcases p with st | wait | ⟨bad,_⟩ | ⟨bad,_⟩
      · cases st
      · cases wait; exact .inr (.inr (.inl ⟨rfl,by simp⟩))
      · cases bad
      · cases bad
    · simp only [Function.update_of_ne eq]
      exact seen_append p _
  | deliver => exact seen_append p _

/-- Every completed run contains each of the sixty masked acquires,
followed by that CTA's source segment. -/
theorem all_fired {d cs} (run : Run (launch w) ((launch w).initial d) cs t) (done_ : Complete t)
    (a : Reader) : Fired a t.history := by
  have go {u v : Config Nat} {ys} (r : Run (launch w) u ys v) (p : Seen a (u.pc a.actor) u.history) :
      Seen a (v.pc a.actor) v.history := by
    induction r with
    | nil => exact p
    | cons st _ ih => exact ih (seen_step p st)
  have p := go run (.inl (by simp [Launch.initial,(starts w a).1]))
  simpa [Seen,done_.1] using p

#axiomsClean all_fired
#print_trust_assumptions all_fired

#axiomsClean full_deadlock_free
#axiomsClean full_completes
#axiomsClean full_judgment
#axiomsClean full_s7
#print_trust_assumptions full_deadlock_free
#print_trust_assumptions full_completes
#print_trust_assumptions full_judgment
#print_trust_assumptions full_s7

end
end VeriTile.Bench.T06.FullHost.Expanded
