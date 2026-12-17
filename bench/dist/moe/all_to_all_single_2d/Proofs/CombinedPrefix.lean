import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedSuffix
import bench.dist.moe.all_to_all_single_2d.Proofs.StageSweep

/-! #1472. Execute the staging prefix with all compiled receivers at
their initial acquire. This particular schedule never runs a receiver
or revisits an old copy agent after its release. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open Staging (book)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {f g : Config PC}

/-- A staging segment or sender step has unchanged code. In particular
the agent that just staged cannot already be ready for a receiver copy. -/
private theorem replay_step {a : Agent} {l : Launch PC} {r : Fin p.W}
    (who : a = copyAgentOf r ∨ ∃ i : Fin p.W, a = sendAgentOf r i)
    (early : a = copyAgentOf r → f.pc a ≠ some (.ready .copyAcquire))
    (st : step (prepend p l) f (.agent a) g) :
    step (launch p rows cols l) f (.agent a) g ∧
    (∀ b, b ≠ a → g.pc b = f.pc b) ∧
    (f.pc a = some (.ready .done) → g.pc a ≠ some (.ready .copyAcquire)) := by
  cases st with
  | @segment _ pc seg m atPC code own access success =>
    have same : ((launch p rows cols l).program a).segment pc = ((prepend p l).program a).segment pc ∧
        ((launch p rows cols l).program a).next pc f.mem = ((prepend p l).program a).next pc f.mem := by
      rcases who with rfl | ⟨i,rfl⟩
      · have ne : pc ≠ .copyAcquire := fun eq => early rfl (eq ▸ atPC)
        cases pc <;> simp [launch,decode_none (roleOf_copy r),roleOf_copy] at ne ⊢
      · simp only [launch,decode_none (roleOf_send r i),roleOf_send,and_self]
    have moved := step.segment (l := launch p rows cols l) (s := f) (mem := m)
      atPC (code.trans same.1.symm) own access success
    rw [same.2] at moved
    refine ⟨moved,fun _ ne => Function.update_of_ne ne _ _,?_⟩
    intro _
    dsimp only
    rw [Function.update_self]
    cases ((prepend p l).program a).next pc f.mem <;> simp [Next.cursor]
  | fire atPC own group =>
    refine ⟨.fire atPC own (reprogram_group (launch p rows cols l).start
      (launch p rows cols l).program group),fun _ ne => Function.update_of_ne ne _ _,?_⟩
    rw [atPC]
    simp

private theorem replay {rs : List (Fin p.W)}
    (nd : rs.Nodup) (atCopy : ∀ t ∈ rs, f.pc (copyAgentOf t) = some (.ready .done))
    (run : Run (prepend p (Grid.launch p sms w)) f (rs.flatMap (rankChoices sms)) g) :
    Run (launch p rows cols (Grid.launch p sms w)) f (rs.flatMap (rankChoices sms)) g := by
  induction rs generalizing f with
  | nil => cases run; exact .nil _
  | cons r rs ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
    have sends {x : Config PC} {ys : Schedule}
        (parts : ∀ c ∈ ys, ∃ i : Fin p.W, c = .agent (sendAgentOf r i))
        (ready : ∀ t ∈ rs, x.pc (copyAgentOf t) = some (.ready .done))
        (path : Run (prepend p (Grid.launch p sms w)) x (ys ++ rs.flatMap (rankChoices sms)) g) :
        Run (launch p rows cols (Grid.launch p sms w)) x (ys ++ rs.flatMap (rankChoices sms)) g := by
      induction ys generalizing x with
      | nil => exact ih tail ready path
      | cons c ys cont =>
        obtain ⟨i,rfl⟩ := parts c List.mem_cons_self
        cases path with
        | cons mv rest =>
          obtain ⟨first,frame,_⟩ := replay_step (rows := rows) (cols := cols) (r := r)
            (.inr ⟨i,rfl⟩) (fun eq => (HostBarrier.sendAgent_ne_copyAgent _ _ _ eq).elim) mv
          refine .cons first (cont (fun _ h => parts _ (List.mem_cons_of_mem _ h)) ?_ rest)
          intro t ht
          exact (frame _ (HostBarrier.sendAgent_ne_copyAgent _ _ _).symm).trans (ready t ht)
    have start := atCopy r List.mem_cons_self
    simp only [List.flatMap_cons,rankChoices,List.cons_append] at run ⊢
    cases run with
    | cons mv rest =>
      obtain ⟨first,frame,next⟩ := replay_step (rows := rows) (cols := cols) (r := r)
        (.inl rfl) (by simp [start]) mv
      cases rest with
      | cons mv last =>
        obtain ⟨second,other,_⟩ := replay_step (rows := rows) (cols := cols) (r := r)
          (.inl rfl) (fun _ => next start) mv
        refine .cons first (.cons second (sends ?_ ?_ last))
        · intro c hc
          obtain ⟨i,_,hit⟩ := List.mem_flatMap.mp hc
          exact ⟨i,by simpa using hit⟩
        · intro t ht
          have ne : copyAgentOf t ≠ copyAgentOf r := by
            intro eq
            have e := rank_unique (sms := sms) (r := t) (t := r) (.inl rfl) (.inl eq)
            exact absent (e ▸ ht)
          rw [other _ ne,frame _ ne]
          exact atCopy _ (List.mem_cons_of_mem _ ht)

/-- A duplicate-free enumeration of all ranks stages every local send
buffer and commits all active sender acquires in the combined history.
The receiver workers have not yet run. -/
theorem sweep (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (pos : 0 < sms) (m : DistState)
    (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let l := launch p rows cols (Grid.launch p sms w)
    ∃ g, Run l (l.initial m) (rs.flatMap (rankChoices sms)) g ∧
      g.history = rs.flatMap (rankHistory p sms) ∧
      g.mem = stagedMem p w rs m ∧ g.pending = [] ∧
      g.pc = (fun a => if (decode p.W a).isSome then some (.ready .copyAcquire)
        else ((Grid.launch p sms w).initial m).pc a) := by
  intro l
  have free : ∀ q, ¬ InFlight (l.initial m).trace q := by
    rintro _ ⟨_,h,_⟩
    exact Nat.lt_irrefl 0 h
  have init (r : Fin p.W) : Prepared p sms (l.initial m) r := by
    refine ⟨?_,?_,fresh r⟩
    · simp only [Launch.initial,l,copy_start,Option.map_some]
    · intro pid active
      simp only [Launch.initial,l,launch,decode_none (roleOf_send r pid),
        (acquire_start (w := w) r pid active).1,Option.map_some]
  obtain ⟨g,run,hist,mem,pend,_,entry,frame⟩ := rank_sweep w rs nd free (fun r _ => init r)
  refine ⟨g,replay nd (fun r _ => (init r).copy) run,hist,mem,pend,?_⟩
  funext a
  by_cases ha : ∃ r : Fin p.W, Participates sms r a
  · obtain ⟨r,hr⟩ := ha
    rw [entry r (all r) a hr]
    have no : decode p.W a = none := by
      rcases hr with rfl | ⟨i,_,rfl⟩
      · exact decode_none (roleOf_copy r)
      · exact decode_none (roleOf_send r i)
    rw [no]
    rfl
  · rw [frame a (fun r _ h => ha ⟨r,h⟩)]
    simp only [Launch.initial,l,launch,untouched pos p w a (fun r h => ha ⟨r,h⟩)]
    cases decode p.W a <;> rfl

#axiomsClean replay_step
/--
info: Trust assumptions used by replay_step:
  none
-/
#guard_msgs in
#print_trust_assumptions replay_step

#axiomsClean replay
/--
info: Trust assumptions used by replay:
  none
-/
#guard_msgs in
#print_trust_assumptions replay

#axiomsClean sweep
/--
info: Trust assumptions used by sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
